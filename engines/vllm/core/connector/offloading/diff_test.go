package offloading

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engine"
	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"
)

// eosToken is tests/v1/core/utils.py:54@3b3ffc97, which the GPU mock samples last.
const eosToken = 50256

// pageSize is the page size the CPU chunk size is rounded up to: the scenarios state a KV page
// that is a multiple of 16 KiB (oracle/run_offloading.py kv_cache_config), so the chunk size and
// num_chunks are the same on a 4 KiB-page and a 16 KiB-page host.
const pageSize = 16384

// scenario is an offloading scenario (oracle/run_offloading.py).
type scenario struct {
	Config struct {
		MaxNumSeqs                int     `json:"max_num_seqs"`
		MaxNumBatchedTokens       int     `json:"max_num_batched_tokens"`
		BlockSize                 int     `json:"block_size"`
		NumBlocks                 int     `json:"num_blocks"`
		MaxModelLen               int     `json:"max_model_len"`
		LongPrefillTokenThreshold int     `json:"long_prefill_token_threshold"`
		Watermark                 float64 `json:"watermark"`
		EnablePrefixCaching       *bool   `json:"enable_prefix_caching"`
		EnableChunkedPrefill      *bool   `json:"enable_chunked_prefill"`
		SchedulingPolicy          string  `json:"scheduling_policy"`
		// TensorParallelSize is the engine's world size, the connector's num_workers.
		TensorParallelSize int `json:"tensor_parallel_size"`
		// The batch queue: async scheduling, pipeline parallelism and the model runner.
		AsyncScheduling      bool `json:"async_scheduling"`
		PipelineParallelSize int  `json:"pipeline_parallel_size"`
		UseV2ModelRunner     bool `json:"use_v2_model_runner"`
		// Speculative is the drafter, as tier 2 states it.
		Speculative *struct {
			Method    string `json:"method"`
			NumTokens int    `json:"num_speculative_tokens"`
			Draft     string `json:"draft"`
		} `json:"speculative"`
		KVPage struct {
			NumKVHeads int `json:"num_kv_heads"`
			HeadSize   int `json:"head_size"`
		} `json:"kv_page"`
		KVGroups []struct {
			Kind          string `json:"kind"`
			SlidingWindow int    `json:"sliding_window"`
			// Eagle marks the group as holding a drafter's layer, which oracle/run_offloading.py
			// marks is_draft. It changes no outcome: vLLM 7fb48d1567 removed EAGLE block dropping,
			// so the Go side reads no such mark.
			Eagle bool `json:"eagle"`
		} `json:"kv_groups"`
		// Mamba is the MambaSpec of every "mamba" KV group (oracle/run_offloading_mamba.py): the mode
		// is align, and the retention interval is vLLM's default 0 unless the scenario states one.
		Mamba struct {
			SpeculativeBlocks   int `json:"num_speculative_blocks"`
			CheckpointBlocks    int `json:"num_prefill_checkpoint_blocks"`
			CheckpointAlignment int `json:"prefill_checkpoint_alignment"`
		} `json:"mamba"`
		// PrefixCacheRetentionInterval is raw so that a stated null (None, dense retention) is told
		// from an absent key (vLLM's default 0 beside Mamba groups), as run_offloading_mamba.py's
		// cfg.get("prefix_cache_retention_interval", 0) tells them.
		PrefixCacheRetentionInterval json.RawMessage `json:"prefix_cache_retention_interval"`
		Transfer                     struct {
			LoadDelay  *int `json:"load_delay"`
			StoreDelay *int `json:"store_delay"`
		} `json:"transfer"`
		Connector struct {
			Name        string         `json:"name"`
			ExtraConfig map[string]any `json:"extra_config"`
		} `json:"connector"`
	} `json:"config"`
	Requests []scenarioReq `json:"requests"`
	MaxSteps int           `json:"max_steps"`
	// RecordAdmissionStats makes the oracle record each step's admissions: the PrefillStats of
	// the requests admitted and the prefix-cache and connector queries and hits counted.
	RecordAdmissionStats bool `json:"record_admission_stats"`
}

type cpuState struct {
	Chunks    [][]any `json:"chunks"`
	Free      int     `json:"free"`
	Evictable int     `json:"evictable"`
}

type offState struct {
	Loads       [][]any  `json:"loads"`
	Stores      [][]any  `json:"stores"`
	Flush       []int    `json:"flush"`
	Completed   []int    `json:"completed"`
	Jobs        []int    `json:"jobs"`
	PendingPush bool     `json:"pending_push"`
	CPU         cpuState `json:"cpu"`
}

type step struct {
	Step               int            `json:"step"`
	Idle               bool           `json:"idle,omitempty"`
	Scheduled          map[string]int `json:"scheduled"`
	Preempted          []string       `json:"preempted"`
	Finished           []string       `json:"finished"`
	Aborted            []string       `json:"aborted"`
	FreeBlocks         int            `json:"free_blocks"`
	Running            []string       `json:"running"`
	NumRunning         int            `json:"num_running"`
	NumWaiting         int            `json:"num_waiting"`
	KVUsage            float64        `json:"kv_usage"`
	Blocks             map[string]any `json:"blocks"`
	WaitingForRemoteKV []string       `json:"waiting_for_remote_kv"`
	RecvLanded         []string       `json:"recv_landed"`
	DelayFreed         []string       `json:"delay_freed"`
	KVHoldingWaiting   []string       `json:"kv_holding_waiting"`
	KVFetchStages      []int          `json:"kv_fetch_stages"`
	NumRequests        int            `json:"num_requests"`
	Offload            *offState      `json:"offload"`
	// SpecScheduled is the drafts each request verified this step, when any did; Processed and
	// QueueLen are the batch queue's (queued scenarios only).
	SpecScheduled map[string]int `json:"spec_scheduled,omitempty"`
	Processed     bool           `json:"processed,omitempty"`
	QueueLen      int            `json:"queue_len,omitempty"`
	// PrefillStats is [prompt tokens, local cached, external cached] of each request this step
	// admitted for the first time, running or parked on an asynchronous load; AdmissionStats is
	// what the step counted at its admissions: prefix [queries, hits] and connector
	// [queries, hits, hits by tier] (scenarios that set record_admission_stats only).
	PrefillStats   map[string][]int `json:"prefill_stats,omitempty"`
	AdmissionStats *admissionRecord `json:"admission_stats,omitempty"`
}

type finishRecord struct {
	Reason       string `json:"reason"`
	OutputTokens int    `json:"output_tokens"`
	Step         int    `json:"step"`
}

type trace struct {
	Provenance struct {
		Tier           int    `json:"tier"`
		VLLMVersion    string `json:"vllm_version"`
		VLLMCommit     string `json:"vllm_commit"`
		ScenarioSHA256 string `json:"scenario_sha256"`
		MockVersion    string `json:"mock_version"`
		CPUChunks      int    `json:"cpu_chunks"`
	} `json:"provenance"`
	Steps    []step                  `json:"steps"`
	Finished map[string]finishRecord `json:"finished"`
}

func intOr(v *int, def int) int {
	if v != nil {
		return *v
	}
	return def
}

// setup is a scenario's scheduler, connector and batch queue.
type setup struct {
	s      *sched.Scheduler
	conn   *Scheduler
	chunks int
	queue  int
	spec   sched.Spec
}

// configure is the scenario's scheduler and connector, as oracle/run_offloading.py builds vLLM's.
func configure(t *testing.T, sc scenario) setup {
	t.Helper()
	c := sc.Config
	caching, chunked := true, true
	if c.EnablePrefixCaching != nil {
		caching = *c.EnablePrefixCaching
	}
	if c.EnableChunkedPrefill != nil {
		chunked = *c.EnableChunkedPrefill
	}
	var spec sched.Spec
	if sp := c.Speculative; sp != nil {
		spec = sched.ResolveSpec(sched.SpecOptions{Method: sp.Method, NumTokens: sp.NumTokens, NextnPredictLayers: draftNextnLayers(t, sp.Draft), DraftModelType: draftModelType(t, sp.Draft)})
	}
	var layers []kv.Group
	var groups []Group
	hasMamba := false
	extra := max(0, spec.PrefillLookahead-1)
	for _, g := range c.KVGroups {
		switch g.Kind {
		case "full":
			layers = append(layers, kv.Group{Kind: kv.FullAttention})
			groups = append(groups, Group{BlockSize: c.BlockSize})
		case "sliding_window":
			layers = append(layers, kv.Group{Kind: kv.SlidingWindow, Window: g.SlidingWindow})
			groups = append(groups, Group{BlockSize: c.BlockSize, Window: g.SlidingWindow, ExtraRetained: extra})
		case "mamba":
			m := c.Mamba
			layers = append(layers, kv.Group{Kind: kv.Mamba, MambaCacheMode: "align", MambaSpeculativeBlocks: m.SpeculativeBlocks,
				MambaCheckpointBlocks: m.CheckpointBlocks, MambaCheckpointAlignment: m.CheckpointAlignment})
			groups = append(groups, Group{BlockSize: c.BlockSize, Mamba: true})
			hasMamba = true
		default:
			t.Fatalf("unknown KV cache group kind %q", g.Kind)
		}
	}
	if len(groups) == 0 {
		groups = []Group{{BlockSize: c.BlockSize}}
	}
	pp := max(c.PipelineParallelSize, 1)
	queue := 1
	if c.AsyncScheduling || pp > 1 {
		queue = engine.MaxConcurrentBatches(pp, c.AsyncScheduling)
	}
	retention := statedRetention(t, c.PrefixCacheRetentionInterval)
	if hasMamba && c.PrefixCacheRetentionInterval == nil {
		zero := 0
		retention = &zero
	}
	s, err := sched.New(sched.Config{RetentionInterval: retention, KVTransfer: true, // the connector this test installs (kv_transfer_config)
		MaxNumSeqs: c.MaxNumSeqs, MaxNumBatchedTokens: c.MaxNumBatchedTokens, BlockSize: c.BlockSize,
		NumBlocks: c.NumBlocks, MaxModelLen: c.MaxModelLen, LongPrefillTokenThreshold: c.LongPrefillTokenThreshold,
		EnableChunkedPrefill: chunked, Policy: sched.Policy(c.SchedulingPolicy), EnablePrefixCaching: caching,
		ReserveFullSequence: true, Watermark: c.Watermark, Spec: spec, KVGroups: resolve(layers, hasMamba),
		Async: c.AsyncScheduling, DecodeStagger: pp, MaxConcurrentBatches: queue, SkipIdleSteps: pp > 1, PipelineParallelSize: pp, PPMicrobatchMinTokens: 4096,
	})
	if err != nil {
		t.Fatal(err)
	}
	ex := c.Connector.ExtraConfig
	bpc := 1
	if v, ok := ex["blocks_per_chunk"].(float64); ok {
		bpc = int(v)
	}
	promptOnly := true
	if v, ok := ex["offload_prompt_only"].(bool); ok {
		promptOnly = v
	}
	cpuBytes, _ := ex["cpu_bytes_to_use"].(float64)
	heads, head := max(c.KVPage.NumKVHeads, 1), max(c.KVPage.HeadSize, 1)
	// A layer's page: K and V, float32, block_size tokens (AttentionSpec.page_size_bytes); one
	// layer per group, so the worker's bytes per block are the groups' pages
	// (worker_kv_bytes_per_block, offloading/config.py:160-181@3b3ffc97).
	perBlock := int64(2*c.BlockSize*heads*head*4) * int64(len(groups))
	// The world size, the connector's num_workers: tp x pp (ParallelConfig.world_size).
	workers := max(c.TensorParallelSize, 1) * pp
	chunks := NumChunks(int64(cpuBytes), perBlock, workers, bpc, pageSize)
	conn, err := New(Config{RetentionInterval: retention, Groups: groups, BlocksPerChunk: bpc, TokensPerHash: s.KV.HashBlockSize(), NumChunks: chunks,
		OffloadPromptOnly: promptOnly, PrefixCaching: caching, Workers: workers})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.SetConnector(conn, sched.ConnectorConfig{Consumer: true, Producer: true}); err != nil {
		t.Fatal(err)
	}
	return setup{s: s, conn: conn, chunks: chunks, queue: queue, spec: spec}
}

// worker is the worker mock of oracle/run_offloading.py (Worker): on a step's metadata, when the
// batch carrying it executes, the worker's protocol, and the jobs complete by then.
type worker struct {
	delay       func(id string, store bool) int
	unsubmitted []int
	completesAt map[int]int
	jobReq      map[int]string
	isLoad      map[int]bool
	workers     int
}

func (w *worker) execute(m Meta, step int) (sched.TransferOutcome, []int) {
	for _, j := range m.Loads {
		w.jobReq[j.ID], w.isLoad[j.ID] = j.Req, true
	}
	for _, j := range m.Stores {
		w.jobReq[j.ID] = j.Req
	}
	flush := map[int]bool{}
	for _, j := range m.Flush {
		flush[j] = true
	}
	var now []int
	for _, j := range m.Stores {
		if flush[j.ID] {
			w.unsubmitted = append(w.unsubmitted, j.ID)
		} else {
			now = append(now, j.ID)
		}
	}
	for _, j := range w.unsubmitted {
		w.completesAt[j] = step + w.delay(w.jobReq[j], true)
	}
	w.unsubmitted = nil
	for j := range flush {
		if _, ok := w.completesAt[j]; ok {
			w.completesAt[j] = step
		}
	}
	for _, j := range m.Loads {
		w.completesAt[j.ID] = step + w.delay(j.Req, false)
	}
	w.unsubmitted = append(w.unsubmitted, now...)
	var done []int
	for j, at := range w.completesAt {
		if at <= step {
			done = append(done, j)
		}
	}
	sort.Ints(done)
	recv := map[string]bool{}
	for _, j := range done {
		delete(w.completesAt, j)
		if w.isLoad[j] {
			recv[w.jobReq[j]] = true
		}
	}
	var o sched.TransferOutcome
	for id := range recv {
		o.FinishedRecving = append(o.FinishedRecving, id)
	}
	sort.Strings(o.FinishedRecving)
	if len(done) > 0 {
		cs := make([]Completion, len(done))
		for k, j := range done {
			cs[k] = Completion{Job: j, Workers: w.workers}
		}
		o.WorkerMeta = cs
	}
	return o, done
}

// sampler is the GPU mock: a sampling request's next assigned token, the last as EOS, plus the
// drafts the scenario's plan accepts at each verify step (at most the real drafts; every async
// placeholder counts as one).
type sampler struct {
	reqs     []scenarioReq
	byID     map[string]int
	sampled  map[string]int
	verified map[string]int
	async    bool
}

type scenarioReq = struct {
	ID          string  `json:"id"`
	ArrivalStep int     `json:"arrival_step"`
	Prompt      []int64 `json:"prompt"`
	Output      []int64 `json:"output"`
	MaxTokens   int     `json:"max_tokens"`
	Priority    int     `json:"priority"`
	AbortStep   *int    `json:"abort_step"`
	LoadDelay   *int    `json:"load_delay"`
	StoreDelay  *int    `json:"store_delay"`
	Accepted    []int   `json:"accepted"`
}

func (g *sampler) sample(id string, drafts []int64) []int64 {
	r := g.reqs[g.byID[id]]
	n := 1
	if len(drafts) > 0 {
		real := len(drafts)
		if !g.async {
			real = 0
			for _, d := range drafts {
				if d >= 0 {
					real++
				}
			}
		}
		v := g.verified[id]
		g.verified[id] = v + 1
		if v < len(r.Accepted) {
			n += min(r.Accepted[v], real)
		}
	}
	var out []int64
	for j := 0; j < n; j++ {
		k := g.sampled[id]
		if k >= len(r.Output)-1 {
			out = append(out, eosToken)
		} else {
			out = append(out, r.Output[k])
		}
		g.sampled[id] = k + 1
		if k >= len(r.Output)-1 {
			break
		}
	}
	return out
}

// run drives a scenario through core/sched with this package's connector, exactly as
// oracle/run_offloading.py drives vLLM's: the same GPU mock and the same worker mock, through
// core/engine's batch queue when more than one batch is in flight.
func run(t *testing.T, sc scenario) trace {
	t.Helper()
	c := sc.Config
	su := configure(t, sc)
	s, conn := su.s, su.conn
	reqs := sc.Requests
	sort.SliceStable(reqs, func(i, j int) bool {
		if reqs[i].ArrivalStep != reqs[j].ArrivalStep {
			return reqs[i].ArrivalStep < reqs[j].ArrivalStep
		}
		return reqs[i].ID < reqs[j].ID
	})
	byID := map[string]int{}
	for i, r := range reqs {
		byID[r.ID] = i
	}
	w := &worker{completesAt: map[int]int{}, jobReq: map[int]string{}, isLoad: map[int]bool{}, workers: conn.Workers(),
		delay: func(id string, store bool) int {
			r := reqs[byID[id]]
			if store {
				return intOr(r.StoreDelay, intOr(c.Transfer.StoreDelay, 1))
			}
			return intOr(r.LoadDelay, intOr(c.Transfer.LoadDelay, 1))
		}}
	g := &sampler{reqs: reqs, byID: byID, sampled: map[string]int{}, verified: map[string]int{}, async: c.AsyncScheduling}
	tr := trace{Finished: map[string]finishRecord{}}
	tr.Provenance.CPUChunks = su.chunks
	if su.queue > 1 {
		return runQueued(t, sc, su, w, g, reqs, tr)
	}
	maxSteps := sc.MaxSteps
	if maxSteps == 0 {
		maxSteps = 10000
	}
	next := 0
	for i := 0; i < maxSteps; i++ {
		next = addArrivals(t, s, reqs, next, i)
		if !s.HasRequests() {
			if next == len(reqs) {
				break
			}
			tr.Steps = append(tr.Steps, step{Step: i, Idle: true})
			continue
		}
		out := s.Schedule()
		meta := out.KVConnectorMetadata.(Meta)
		off := offRows(meta)
		var prefill map[string][]int
		var adm *admissionRecord
		if sc.RecordAdmissionStats {
			prefill, adm = admissionOf(s, conn, out)
		}
		o, done := w.execute(meta, i)
		off.Completed = append([]int{}, done...)
		mock := map[string][]int64{}
		spec := map[string]int{}
		for _, id := range out.Order {
			if s.Request(id).IsPrefillChunk {
				continue
			}
			if d := out.SpecDecode[id]; len(d) > 0 {
				spec[id] = len(d)
			}
			mock[id] = g.sample(id, out.SpecDecode[id])
		}
		aborts := abortsAt(reqs, i)
		if len(aborts) > 0 {
			s.Abort(aborts)
		}
		st := step{Step: i, Scheduled: out.Scheduled, Preempted: sortedStrings(out.Preempted), Aborted: append([]string{}, aborts...),
			PrefillStats: prefill, AdmissionStats: adm}
		if len(spec) > 0 {
			st.SpecScheduled = spec
		}
		var fin []string
		for _, f := range s.UpdateWith(out, mock, o) {
			fin = append(fin, f.ID)
			tr.Finished[f.ID] = finishOf(f, g.sampled[f.ID], i)
		}
		if su.spec.NumTokens > 0 && len(out.Scheduled) > 0 {
			// The drafter proposes K drafts for every request the step ran, as the oracle's mock
			// hands them over after update_from_output (EngineCore.post_step).
			drafts := map[string][]int64{}
			for id := range out.Scheduled {
				if s.Request(id) != nil {
					drafts[id] = make([]int64, su.spec.NumTokens)
				}
			}
			s.UpdateDrafts(drafts)
		}
		st.Finished = sortedStrings(fin)
		record(s, conn, &st, off)
		tr.Steps = append(tr.Steps, st)
	}
	return tr
}

// admissionRecord is a step's admission_stats.
type admissionRecord struct {
	Prefix    [2]int `json:"prefix"`
	Connector []any  `json:"connector"`
}

// admissionOf is what a schedule's admissions count, as the oracle records it (run_offloading.py
// prefill_stats and admission_stats): each non-preempted request that took a prefix lookup has
// PrefillStats [prompt, local, external] (scheduler.py:1336-1342@3b3ffc97), counts one prefix-cache
// query of its prompt and hit of its local part (:1637-1640), and, with a connector, one connector
// query of the prompt past the local hit and hit of the external tokens split by tier (:1605-1632).
func admissionOf(s *sched.Scheduler, conn *Scheduler, out sched.Output) (map[string][]int, *admissionRecord) {
	prefill := map[string][]int{}
	adm := &admissionRecord{}
	var cq, ch int
	tiers := map[string]any{}
	for id, local := range out.PrefixHit {
		r := s.Request(id)
		if r.NumPreemptions > 0 {
			continue
		}
		ext := out.PrefixExternal[id]
		prefill[id] = []int{r.NumTokens(), local, ext}
		if s.PrefixCaching() {
			adm.Prefix[0] += r.NumTokens()
			adm.Prefix[1] += local
		}
		if q := r.NumTokens() - local; q != 0 {
			cq += q
			ch += ext
			for src, n := range conn.ExternalHitSources(r, ext) {
				k := strings.ToLower(src)
				prev, _ := tiers[k].(int)
				tiers[k] = prev + n
			}
		}
	}
	adm.Connector = []any{cq, ch, tiers}
	return prefill, adm
}

func addArrivals(t *testing.T, s *sched.Scheduler, reqs []scenarioReq, next, i int) int {
	t.Helper()
	for next < len(reqs) && reqs[next].ArrivalStep <= i {
		r := reqs[next]
		mt := r.MaxTokens
		if mt == 0 {
			mt = 1 << 20
		}
		if err := s.Add(&sched.Request{ID: r.ID, Priority: r.Priority, ArrivalTime: float64(r.ArrivalStep),
			Prompt: r.Prompt, MaxTokens: mt, EOS: eosToken}); err != nil {
			t.Fatal(err)
		}
		next++
	}
	return next
}

func abortsAt(reqs []scenarioReq, i int) []string {
	var aborts []string
	for _, r := range reqs {
		if r.AbortStep != nil && *r.AbortStep == i {
			aborts = append(aborts, r.ID)
		}
	}
	sort.Strings(aborts)
	return aborts
}

func finishOf(f sched.Finished, sampled, i int) finishRecord {
	reason := map[sched.Status]string{sched.FinishedStopped: "stop", sched.FinishedLength: "length",
		sched.FinishedError: "error"}[f.Status]
	return finishRecord{reason, sampled, i}
}

func offRows(m Meta) *offState {
	off := &offState{Flush: append([]int{}, m.Flush...)}
	for _, j := range m.Loads {
		off.Loads = append(off.Loads, jobRow(j))
	}
	for _, j := range m.Stores {
		off.Stores = append(off.Stores, jobRow(j))
	}
	return off
}

// record is the step's state after its output, as oracle/run_offloading.py records it.
func record(s *sched.Scheduler, conn *Scheduler, st *step, off *offState) {
	nr, nw := s.Counts()
	st.FreeBlocks, st.Running, st.NumRunning, st.NumWaiting = s.KV.Pool.NumFree(), sortedStrings(s.Running()), nr, nw
	st.KVUsage, st.Blocks = s.KV.Pool.Usage(), map[string]any{}
	for _, id := range st.Running {
		if s.KV.NumGroups() == 1 {
			st.Blocks[id] = blockRows(s.KV.Blocks(id), false)
			continue
		}
		rows := []any{}
		for g := 0; g < s.KV.NumGroups(); g++ {
			rows = append(rows, blockRows(s.KV.GroupBlocks(g, id), true))
		}
		st.Blocks[id] = rows
	}
	st.WaitingForRemoteKV = sortedStrings(s.WaitingForRemoteKV())
	st.RecvLanded = sortedStrings(s.RecvLanded())
	st.DelayFreed = sortedStrings(s.DelayFreed())
	st.KVHoldingWaiting = sortedStrings(s.Holding())
	fc := s.FetchCounts()
	st.KVFetchStages = fc[:]
	st.NumRequests = s.NumRequests()
	off.Jobs = conn.Jobs()
	off.PendingPush = conn.HasPendingPushWork()
	cs, free, ev := conn.CPU()
	off.CPU = cpuState{Chunks: [][]any{}, Free: free, Evictable: ev}
	for _, ch := range cs {
		off.CPU.Chunks = append(off.CPU.Chunks, []any{fmt.Sprintf("%x/%d", ch.Key.HashPrefix(), ch.Key.Group()),
			float64(ch.ID), float64(ch.RefCnt)})
	}
	st.Offload = off
}

// queuedGPU is the GPU and worker mocks of oracle/run_offloading.py's QueuedGPU for core/engine's
// batch queue: the worker runs on a batch's metadata when the batch executes (StepBegin); the
// batch's tokens and the worker's report for it are its output, taken when it is applied.
type queuedGPU struct {
	s        *sched.Scheduler
	g        *sampler
	outcomes map[int]sched.TransferOutcome
	cur      *step
}

func (q *queuedGPU) Output(b engine.Batch) map[string][]int64 {
	out := map[string][]int64{}
	for _, id := range b.Samples {
		out[id] = q.g.sample(id, b.Out.SpecDecode[id])
	}
	return out
}

func (q *queuedGPU) Transfers(b engine.Batch) sched.TransferOutcome {
	o := q.outcomes[b.ID]
	delete(q.outcomes, b.ID)
	q.cur.Processed = true
	return o
}

// runQueued is oracle/run_offloading.py's run_queued: vLLM's step_with_batch_queue through
// core/engine's batch queue, one step per loop, then post_step.
func runQueued(t *testing.T, sc scenario, su setup, w *worker, g *sampler, reqs []scenarioReq, tr trace) trace {
	t.Helper()
	s, conn := su.s, su.conn
	var st step
	q := &queuedGPU{s: s, g: g, outcomes: map[int]sched.TransferOutcome{}, cur: &st}
	core := &engine.Core{Sched: s, QueueSize: su.queue, GPU: q}
	maxSteps := sc.MaxSteps
	if maxSteps == 0 {
		maxSteps = 10000
	}
	next := 0
	for i := 0; i < maxSteps; i++ {
		next = addArrivals(t, s, reqs, next, i)
		if !core.HasWork() && next == len(reqs) {
			break
		}
		st = step{Step: i, Scheduled: map[string]int{}, Preempted: []string{}}
		off := &offState{}
		aborts := abortsAt(reqs, i)
		if len(aborts) > 0 {
			core.Abort(aborts)
		}
		st.Aborted = append([]string{}, aborts...)
		var res engine.StepResult
		if core.HasWork() {
			var block bool
			res, block = core.StepBegin()
			if b := res.Scheduled; b != nil {
				st.Scheduled = b.Out.Scheduled
				st.Preempted = sortedStrings(b.Out.Preempted)
				for id, d := range b.Out.SpecDecode {
					if len(d) > 0 {
						if st.SpecScheduled == nil {
							st.SpecScheduled = map[string]int{}
						}
						st.SpecScheduled[id] = len(d)
					}
				}
				meta := b.Out.KVConnectorMetadata.(Meta)
				off = offRows(meta)
				o, done := w.execute(meta, i)
				off.Completed = append([]int{}, done...)
				q.outcomes[b.ID] = o
			}
			if block {
				res = core.StepEnd(res)
			}
			if su.spec.NumTokens > 0 && !sc.Config.AsyncScheduling && res.Executed && res.Scheduled != nil {
				drafts := map[string][]int64{}
				for id := range res.Scheduled.Out.Scheduled {
					if s.Request(id) != nil {
						drafts[id] = make([]int64, su.spec.NumTokens)
					}
				}
				s.UpdateDrafts(drafts)
			}
		} else {
			st.Idle = true
		}
		var fin []string
		for _, f := range res.Finished {
			fin = append(fin, f.ID)
			tr.Finished[f.ID] = finishOf(f, g.sampled[f.ID], i)
		}
		st.Finished = sortedStrings(fin)
		st.QueueLen = core.InFlight()
		record(s, conn, &st, off)
		tr.Steps = append(tr.Steps, st)
	}
	return tr
}

func jobRow(j Job) []any {
	return []any{float64(j.ID), j.Req, floats(j.CPU), []any{floats(j.GPU), floats(j.GroupSizes), floats(j.BlockIndices)}}
}

func floats(in []int) []any {
	out := make([]any, len(in))
	for i, v := range in {
		out[i] = float64(v)
	}
	return out
}

func blockRows(bs []*kv.Block, hybrid bool) []any {
	rows := []any{}
	for _, b := range bs {
		if hybrid && b.Null {
			rows = append(rows, []any{"null", float64(0)})
			continue
		}
		var h any
		if b.Hash != nil {
			h = hex.EncodeToString(b.Hash)
		}
		rows = append(rows, []any{h, float64(b.RefCnt)})
	}
	return rows
}

func sortedStrings(in []string) []string {
	out := append([]string{}, in...)
	sort.Strings(out)
	return out
}

// normalize makes a step comparable: nil and empty lists alike.
func normalize(v any) any {
	raw, _ := json.Marshal(v)
	var out any
	_ = json.Unmarshal(raw, &out)
	return scrub(out)
}

func scrub(v any) any {
	switch x := v.(type) {
	case nil:
		return []any{}
	case []any:
		for i := range x {
			x[i] = scrub(x[i])
		}
		return x
	case map[string]any:
		for k := range x {
			x[k] = scrub(x[k])
		}
		return x
	}
	return v
}

// earliestDivergence names the first step and field that differ.
func earliestDivergence(want, got trace) string {
	if want.Provenance.CPUChunks != got.Provenance.CPUChunks+0 {
		return fmt.Sprintf("CPU tier: oracle %d chunks, Go %d", want.Provenance.CPUChunks, got.Provenance.CPUChunks)
	}
	for i := 0; i < max(len(want.Steps), len(got.Steps)); i++ {
		if i >= len(want.Steps) {
			return fmt.Sprintf("step %d: Go ran a step the oracle did not (scheduled %v)", i, got.Steps[i].Scheduled)
		}
		if i >= len(got.Steps) {
			return fmt.Sprintf("step %d: the oracle ran a step Go did not (scheduled %v)", i, want.Steps[i].Scheduled)
		}
		if want.Steps[i].Idle || got.Steps[i].Idle {
			if want.Steps[i].Idle != got.Steps[i].Idle {
				return fmt.Sprintf("step %d: idle oracle %v, Go %v", i, want.Steps[i].Idle, got.Steps[i].Idle)
			}
			continue
		}
		w, g := normalize(want.Steps[i]).(map[string]any), normalize(got.Steps[i]).(map[string]any)
		keys := make([]string, 0, len(w))
		for k := range w {
			if k != "idle" {
				keys = append(keys, k)
			}
		}
		sort.Strings(keys)
		// Offloading decisions first: they explain the rest.
		sort.SliceStable(keys, func(a, b int) bool { return keys[a] == "offload" && keys[b] != "offload" })
		for _, k := range keys {
			if k == "offload" {
				wo, go_ := w[k].(map[string]any), g[k].(map[string]any)
				for _, f := range []string{"loads", "stores", "flush", "completed", "jobs", "pending_push", "cpu"} {
					if !reflect.DeepEqual(wo[f], go_[f]) {
						return fmt.Sprintf("step %d, offload.%s: oracle %v, Go %v", i, f, wo[f], go_[f])
					}
				}
				continue
			}
			if k == "kv_usage" {
				if fmt.Sprintf("%.12f", w[k]) != fmt.Sprintf("%.12f", g[k]) {
					return fmt.Sprintf("step %d, kv_usage: oracle %v, Go %v", i, w[k], g[k])
				}
				continue
			}
			if !reflect.DeepEqual(w[k], g[k]) {
				return fmt.Sprintf("step %d, field %s: oracle %v, Go %v", i, k, w[k], g[k])
			}
		}
	}
	if !reflect.DeepEqual(want.Finished, got.Finished) {
		return fmt.Sprintf("finished: oracle %v, Go %v", want.Finished, got.Finished)
	}
	return ""
}

func readJSON(t *testing.T, path string, v any) {
	t.Helper()
	raw, err := testgz.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, v); err != nil {
		t.Fatalf("%s: %v", path, err)
	}
}

// checkProvenance refuses a trace not produced from this exact scenario by the pinned vLLM
// release under the current mocks, at tier 4.
func checkProvenance(t *testing.T, scenarioPath string, tr trace) {
	t.Helper()
	raw, err := os.ReadFile(scenarioPath)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(raw)
	var mocks struct {
		Version string `json:"version"`
	}
	readJSON(t, "../../../oracle/mocks.json", &mocks)
	p := tr.Provenance
	for _, c := range []struct{ field, got, want string }{
		{"scenario_sha256", p.ScenarioSHA256, hex.EncodeToString(sum[:])},
		{"vllm_version", p.VLLMVersion, upstream.OracleWheelVersion},
		{"vllm_commit", p.VLLMCommit, upstream.OracleCommit},
		{"mock_version", p.MockVersion, mocks.Version},
	} {
		if c.got != c.want {
			t.Fatalf("trace for %s records %s %q, want %q: regenerate it with oracle/run_offloading.py",
				filepath.Base(scenarioPath), c.field, c.got, c.want)
		}
	}
	if p.Tier != 4 {
		t.Fatalf("trace for %s records tier %d, want 4", filepath.Base(scenarioPath), p.Tier)
	}
}

// TestOffloadingAgainstVLLM runs every OffloadingConnector scenario under
// oracle/scenarios/offloading through core/sched with this package's scheduler side, and compares
// each step with the trace vLLM 3b3ffc97's own Scheduler and OffloadingConnectorScheduler produced
// (testdata/golden). The target is zero mismatches.
func TestOffloadingAgainstVLLM(t *testing.T) {
	scenarios, err := filepath.Glob("../../../oracle/scenarios/offloading/offloading-*.json")
	if err != nil || len(scenarios) == 0 {
		t.Fatalf("no offloading scenarios (%v)", err)
	}
	for _, path := range scenarios {
		name := strings.TrimSuffix(filepath.Base(path), ".json")
		t.Run(name, func(t *testing.T) {
			var sc scenario
			readJSON(t, path, &sc)
			var want trace
			readJSON(t, filepath.Join("testdata", "golden", name+".json"), &want)
			checkProvenance(t, path, want)
			if d := earliestDivergence(want, run(t, sc)); d != "" {
				t.Fatalf("earliest divergence from vLLM 3b3ffc97: %s", d)
			}
		})
	}
}

// TestOffloadingFuzzCorpusAgainstVLLM is the seeded fuzz test: BLIS_VLLM_OFFLOAD_FUZZ_DIR names a
// directory of oracle/gen_offloading_fuzz.py scenarios with vLLM's trace for each
// (<name>.trace.json).
func TestOffloadingFuzzCorpusAgainstVLLM(t *testing.T) {
	dir := os.Getenv("BLIS_VLLM_OFFLOAD_FUZZ_DIR")
	if dir == "" {
		t.Skip("BLIS_VLLM_OFFLOAD_FUZZ_DIR is unset: the offloading fuzz corpus was NOT checked (CI's oracle job sets it)")
	}
	traces, err := testgz.Glob(filepath.Join(dir, "*.trace.json"))
	if err != nil || len(traces) == 0 {
		t.Fatalf("no traces in %s (%v)", dir, err)
	}
	mismatches := 0
	for _, tp := range traces {
		name := strings.TrimSuffix(filepath.Base(tp), ".trace.json")
		var sc scenario
		readJSON(t, filepath.Join(dir, name+".json"), &sc)
		var want trace
		readJSON(t, tp, &want)
		checkProvenance(t, filepath.Join(dir, name+".json"), want)
		if d := earliestDivergence(want, run(t, sc)); d != "" {
			mismatches++
			if mismatches <= 20 {
				t.Errorf("%s: earliest divergence from vLLM 3b3ffc97: %s", name, d)
			}
		}
	}
	t.Logf("offloading fuzz corpus: %d scenarios, %d mismatches", len(traces), mismatches)
	if mismatches > 0 {
		t.Fatalf("%d of %d fuzz scenarios differ from vLLM", mismatches, len(traces))
	}
}

// Check refuses each configuration the package does not model, and accepts the CPU tier through
// either spec.
func TestCheckRefusesWhatIsNotModelled(t *testing.T) {
	zero := 0
	for _, o := range []Options{{}, {SpecName: "CPUOffloadingSpec"}, {SpecName: "TieringOffloadingSpec", EvictionPolicy: "lru"}, {EvictionPolicy: "arc"}} {
		if err := Check(o); err != nil {
			t.Errorf("Check(%+v) = %v, want nil", o, err)
		}
	}
	for _, c := range []struct {
		o    Options
		want string
	}{
		{Options{SpecName: "Other"}, "spec_name"},
		{Options{SpecName: "TieringOffloadingSpec", SecondaryTiers: 1}, "issues/2621"},
		{Options{EvictionPolicy: "fifo"}, "lru and arc"},
		{Options{StoreThreshold: 2}, "store_threshold"},
		{Options{RetentionInterval: &zero}, "issues/2597"},
	} {
		if err := Check(c.o); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("Check(%+v) = %v, want an error naming %q", c.o, err, c.want)
		}
	}
}

// The connector states the batch queue and drafters as diff-tested (fuzz seeds 60000+), so the
// scheduler accepts it beside async scheduling, PP and a drafter; a KV cache group vLLM flags as a
// drafter's own (MTP, DeepSeek V4), whose volatile-chunk path is not diff-tested, is refused.
func TestCapabilitiesAndTheDrafterGroupRefusal(t *testing.T) {
	for _, cfg := range []sched.Config{
		{MaxNumSeqs: 2, MaxNumBatchedTokens: 32, BlockSize: 4, NumBlocks: 20, MaxModelLen: 64, MaxConcurrentBatches: 3,
			Async: true, DecodeStagger: 2},
		{MaxNumSeqs: 2, MaxNumBatchedTokens: 64, BlockSize: 4, NumBlocks: 20, MaxModelLen: 64, MaxConcurrentBatches: 2,
			Async: true, Spec: sched.ResolveSpec(sched.SpecOptions{Method: "dspark", NumTokens: 7})},
	} {
		s, err := sched.New(cfg)
		if err != nil {
			t.Fatal(err)
		}
		conn, _ := New(Config{Groups: []Group{{BlockSize: 4}}, TokensPerHash: 4, NumChunks: 4})
		if err := s.SetConnector(conn, sched.ConnectorConfig{Consumer: true, Producer: true}); err != nil {
			t.Errorf("SetConnector refused the OffloadingConnector beside %+v: %v", cfg, err)
		}
	}
	if _, err := New(Config{Groups: []Group{{BlockSize: 4}, {BlockSize: 8}}, TokensPerHash: 4, NumChunks: 4}); err != nil {
		t.Errorf("groups of several block sizes: %v, want built", err)
	}
}

// A drafter (EAGLE-3) on a scheduler with prefix caching keeps the hash lookahead its speculator
// config states beside a kv_transfer_config too (_resolve_num_hash_lookahead_tokens,
// vllm/config/vllm.py:757-766@3b3ffc97); the offloading connector is one, so the scenario
// must run. The seeded fuzz corpus draws EAGLE-3 scenarios from oracle/gen_offloading_fuzz.py.
func TestAnEagle3ScenarioWithPrefixCachingRunsBesideTheConnector(t *testing.T) {
	var sc scenario
	readJSON(t, "../../../oracle/scenarios/offloading/offloading-async.json", &sc)
	caching := true
	sc.Config.EnablePrefixCaching = &caching
	sc.Config.Speculative = &struct {
		Method    string `json:"method"`
		NumTokens int    `json:"num_speculative_tokens"`
		Draft     string `json:"draft"`
	}{Method: "eagle3", NumTokens: 2, Draft: "llama-eagle"}
	if tr := run(t, sc); len(tr.Steps) == 0 {
		t.Fatal("the scenario ran no step")
	}
}

// draftNextnLayers is an MTP drafter's num_nextn_predict_layers, read from its configuration-only
// checkpoint under oracle/drafts (0 for a scenario with no such drafter).
func draftNextnLayers(t *testing.T, draft string) int {
	t.Helper()
	if draft == "" {
		return 0
	}
	var cfg struct {
		Layers int `json:"num_nextn_predict_layers"`
	}
	readJSON(t, filepath.Join("..", "..", "..", "oracle", "drafts", draft, "config.json"), &cfg)
	return cfg.Layers
}

// resolve is the scenario's KV cache groups: a model with Mamba layers keeps each layer as its own
// group, as oracle/run_offloading_mamba.py builds them.
func resolve(layers []kv.Group, hasMamba bool) []kv.Group {
	if hasMamba {
		return layers
	}
	return kv.ResolveGroups(layers, false)
}

// draftModelType is a drafter checkpoint's model_type (oracle/drafts/<name>), "" for none: a
// minimax_m3_mtp drafter is single-module MTP whatever its module count
// (use_multi_module_mtp, vllm/config/speculative.py:2132-2146@3b3ffc97).
func draftModelType(t *testing.T, draft string) string {
	t.Helper()
	if draft == "" {
		return ""
	}
	var c struct {
		ModelType string `json:"model_type"`
	}
	readJSON(t, filepath.Join("..", "..", "..", "oracle", "drafts", draft, "config.json"), &c)
	return c.ModelType
}

// statedRetention is a scenario's prefix_cache_retention_interval: nil when absent or null (dense).
func statedRetention(t *testing.T, raw json.RawMessage) *int {
	t.Helper()
	if raw == nil || string(raw) == "null" {
		return nil
	}
	var n int
	if err := json.Unmarshal(raw, &n); err != nil {
		t.Fatalf("prefix_cache_retention_interval %s: %v", raw, err)
	}
	return &n
}
