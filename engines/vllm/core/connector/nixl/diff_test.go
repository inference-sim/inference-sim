package nixl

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

// scenario is a connector scenario (oracle/README.md, "Connector scenarios").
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
		// KVGroups are a hybrid model's KV cache groups, as tier 2 states them.
		KVGroups []struct {
			Kind          string `json:"kind"`
			SlidingWindow int    `json:"sliding_window"`
		} `json:"kv_groups"`
		// KVLayers are a model's attention layers as runs of one spec each, as tier 2 states them
		// (DeepSeek V4.1's windows with bounded replay, compressed caches and rings).
		KVLayers []kvLayerRun `json:"kv_layers"`
		// DisableHybridKVCacheManager promotes the windows to full attention before grouping
		// (unify_hybrid_kv_cache_specs), which leaves one group.
		DisableHybridKVCacheManager bool `json:"disable_hybrid_kv_cache_manager"`
		// AsyncScheduling and PipelineParallelSize put more than one batch in flight, as tier 3
		// states them: the engine is then core/engine's batch queue. UseV2ModelRunner is the
		// scenario's flag, which changes nothing: the pin has only the V2 model runner.
		AsyncScheduling      bool `json:"async_scheduling"`
		PipelineParallelSize int  `json:"pipeline_parallel_size"`
		UseV2ModelRunner     bool `json:"use_v2_model_runner"`
		// Speculative is the drafter, as tier 2 states it.
		Speculative *struct {
			Method    string `json:"method"`
			NumTokens int    `json:"num_speculative_tokens"`
			Draft     string `json:"draft"`
		} `json:"speculative"`
		Connector struct {
			Name                string         `json:"name"`
			KVRole              string         `json:"kv_role"`
			KVLoadFailurePolicy string         `json:"kv_load_failure_policy"`
			ExtraConfig         map[string]any `json:"extra_config"`
		} `json:"connector"`
	} `json:"config"`
	Requests []struct {
		ID            string  `json:"id"`
		ArrivalStep   int     `json:"arrival_step"`
		Prompt        []int64 `json:"prompt"`
		Output        []int64 `json:"output"`
		MaxTokens     int     `json:"max_tokens"`
		Priority      int     `json:"priority"`
		RemotePrefill bool    `json:"remote_prefill"`
		RemoteDecode  bool    `json:"remote_decode"`
		RecvDelay     int     `json:"recv_delay"`
		RecvFailed    bool    `json:"recv_failed"`
		InvalidBlocks []int   `json:"invalid_blocks"`
		SendDelay     int     `json:"send_delay"`
		// Accepted is the GPU mock's draft acceptance: drafts accepted at each verify step.
		Accepted []int `json:"accepted"`
		// AbortStep, when set, is the step the client aborts the request at.
		AbortStep *int `json:"abort_step"`
	} `json:"requests"`
	MaxSteps int `json:"max_steps"`
}

type step struct {
	Step int `json:"step"`
	// Idle, Processed and QueueLen are the batch queue's (queued scenarios only): a step with
	// no work, whether the step applied a batch's output, and the batches in flight after it.
	Idle       bool           `json:"idle"`
	Processed  bool           `json:"processed"`
	QueueLen   int            `json:"queue_len"`
	Scheduled  map[string]int `json:"scheduled"`
	Preempted  []string       `json:"preempted"`
	Finished   []string       `json:"finished"`
	FreeBlocks int            `json:"free_blocks"`
	Running    []string       `json:"running"`
	NumRunning int            `json:"num_running"`
	NumWaiting int            `json:"num_waiting"`
	KVUsage    float64        `json:"kv_usage"`
	// Blocks are each running request's blocks by content; with several KV cache groups, one
	// list per group (a null slot as ["null", 0]).
	Blocks map[string]any `json:"blocks"`
	// SpecScheduled is the drafts each request verified this step, when any did.
	SpecScheduled map[string]int `json:"spec_scheduled,omitempty"`
	// The connector-visible state.
	WaitingForRemoteKV []string `json:"waiting_for_remote_kv"`
	RecvLanded         []string `json:"recv_landed"`
	DelayFreed         []string `json:"delay_freed"`
	KVHoldingWaiting   []string `json:"kv_holding_waiting"`
	// PullBlocks are the blocks a decoder's worker is asked to read, per KV cache group, for
	// each pull planned this step; SentBlocks the blocks a finished prefill advertises. Recorded
	// for scenarios that state kv_layers.
	PullBlocks    map[string][]int `json:"pull_blocks,omitempty"`
	SentBlocks    map[string][]int `json:"sent_blocks,omitempty"`
	KVFetchStages []int            `json:"kv_fetch_stages"`
	NumRequests   int              `json:"num_requests"`
	Aborted       []string         `json:"aborted"`
	Transport     struct {
		Recving       []string `json:"recving"`
		Sending       []string `json:"sending"`
		Failed        []string `json:"failed"`
		InvalidBlocks int      `json:"invalid_blocks"`
	} `json:"transport"`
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
	} `json:"provenance"`
	Steps    []step                  `json:"steps"`
	Finished map[string]finishRecord `json:"finished"`
}

// run drives a connector scenario through core/sched with this package's NIXL scheduler,
// exactly as oracle/run_connector.py drives vLLM's: the same GPU mock and the same transport
// mock, step by step.
func run(t *testing.T, sc scenario) trace {
	t.Helper()
	c := sc.Config
	if c.Connector.Name != "NixlConnector" {
		t.Fatalf("connector %q: this test drives NixlConnector", c.Connector.Name)
	}
	caching, chunked := true, true
	if c.EnablePrefixCaching != nil {
		caching = *c.EnablePrefixCaching
	}
	if c.EnableChunkedPrefill != nil {
		chunked = *c.EnableChunkedPrefill
	}
	var spec sched.Spec
	if sp := c.Speculative; sp != nil {
		spec = sched.ResolveSpec(sched.SpecOptions{Method: sp.Method, NumTokens: sp.NumTokens,
			NextnPredictLayers: draftNextnLayers(t, sp.Draft), DraftModelType: draftModelType(t, sp.Draft)})
	}
	var layers []kv.Group
	var packed []kv.Group
	if len(c.KVLayers) > 0 {
		var err error
		packed, err = kv.GroupLayers(scenarioLayers(t, c.KVLayers), kv.GroupOptions{})
		if err != nil {
			t.Fatal(err)
		}
	}
	for _, g := range c.KVGroups {
		switch g.Kind {
		case "full":
			layers = append(layers, kv.Group{Kind: kv.FullAttention})
		case "sliding_window":
			layers = append(layers, kv.Group{Kind: kv.SlidingWindow, Window: g.SlidingWindow})
		default:
			t.Fatalf("unknown KV cache group kind %q", g.Kind)
		}
	}
	pp := max(c.PipelineParallelSize, 1)
	queue := 1
	if c.AsyncScheduling || pp > 1 {
		queue = engine.MaxConcurrentBatches(pp, c.AsyncScheduling)
	}
	s, err := sched.New(sched.Config{KVTransfer: true, // the connector this test installs (kv_transfer_config)
		MaxNumSeqs: c.MaxNumSeqs, MaxNumBatchedTokens: c.MaxNumBatchedTokens, BlockSize: c.BlockSize,
		NumBlocks: c.NumBlocks, MaxModelLen: c.MaxModelLen, LongPrefillTokenThreshold: c.LongPrefillTokenThreshold,
		EnableChunkedPrefill: chunked, Policy: sched.Policy(c.SchedulingPolicy), EnablePrefixCaching: caching,
		ReserveFullSequence: true, Watermark: c.Watermark, Spec: spec, KVGroups: kvGroups(packed, layers, c.DisableHybridKVCacheManager),
		Async: c.AsyncScheduling, DecodeStagger: pp, MaxConcurrentBatches: queue, SkipIdleSteps: pp > 1, PipelineParallelSize: pp, PPMicrobatchMinTokens: 4096,
	})
	if err != nil {
		t.Fatal(err)
	}
	role := c.Connector.KVRole
	if err := CheckWorker(pp, s.KV.NumGroups() > 1, role == "kv_consumer"); err != nil {
		t.Fatal(err)
	}
	ncfg := Default()
	ncfg.PrefillBackoff = Backoff(spec, false, s.KV.PrefixReplayTokens() > 0)
	ncfg.HashBlockSize, ncfg.HashLookahead = s.KV.HashBlockSize(), s.HashLookahead()
	for g := 0; g < s.KV.NumGroups(); g++ {
		grp := Group{BlockSize: s.KV.GroupBlockSize(g)}
		if gs := s.KV.GroupSpec(g); gs.Kind == kv.SlidingWindow || gs.Kind == kv.SlidingWindowMLA {
			grp.Window = gs.Window
		}
		ncfg.Groups = append(ncfg.Groups, grp)
	}
	if v, ok := c.Connector.ExtraConfig["kv_recompute_threshold"].(float64); ok {
		ncfg.RecomputeThreshold = int(v)
	}
	if v, ok := c.Connector.ExtraConfig["bidirectional_kv_xfer"].(bool); ok {
		ncfg.Bidirectional = v
	}
	conn := New(ncfg)
	if err := s.SetConnector(conn, sched.ConnectorConfig{RecomputeLoadFailures: c.Connector.KVLoadFailurePolicy == "recompute",
		Consumer: role == "kv_consumer" || role == "kv_both", Producer: role == "kv_producer" || role == "kv_both"}); err != nil {
		t.Fatal(err)
	}
	if queue > 1 {
		return runQueued(t, sc, s, conn, queue, spec)
	}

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
	sampled := map[string]int{}
	verifies := map[string]int{}
	finishedAt := map[string]int{}
	loadStarted := map[string]int{}
	// reported are the transfers the transport mock has reported: each once, in the first
	// output at or after its step (oracle/run_connector.py transport_report).
	reported := map[string]bool{}
	pullSeen := map[string]bool{}
	tr := trace{Finished: map[string]finishRecord{}}
	maxSteps := sc.MaxSteps
	if maxSteps == 0 {
		maxSteps = 10000
	}
	next := 0
	for i := 0; i < maxSteps; i++ {
		for next < len(reqs) && reqs[next].ArrivalStep <= i {
			r := reqs[next]
			mt := r.MaxTokens
			if mt == 0 {
				mt = 1 << 20
			}
			req := &sched.Request{ID: r.ID, Priority: r.Priority, ArrivalTime: float64(r.ArrivalStep),
				Prompt: r.Prompt, MaxTokens: mt, EOS: eosToken}
			switch {
			case r.RemotePrefill:
				req.Transfer = &sched.TransferParams{DoRemotePrefill: true, HasRemote: true,
					RemoteBlocks: (len(r.Prompt) + c.BlockSize - 1) / c.BlockSize}
			case r.RemoteDecode:
				req.Transfer = &sched.TransferParams{DoRemoteDecode: true}
			}
			if err := s.Add(req); err != nil {
				t.Fatal(err)
			}
			next++
		}
		if !s.HasRequests() && next == len(reqs) {
			break
		}
		out := s.Schedule()
		conn.BuildMeta()
		var pulls map[string][]int
		if len(c.KVLayers) > 0 {
			for _, r := range reqs {
				if counts, ok := conn.Pulled(r.ID); ok && !pullSeen[r.ID] {
					pullSeen[r.ID] = true
					if pulls == nil {
						pulls = map[string][]int{}
					}
					pulls[r.ID] = counts
				}
			}
		}
		for _, id := range s.WaitingForRemoteKV() {
			if _, ok := loadStarted[id]; !ok {
				loadStarted[id] = i
			}
		}
		// The GPU mock: one token, plus, when the step verifies drafts, the scenario's accepted
		// count for that verify step (at most the real drafts; a -1 placeholder is always
		// rejected), as oracle/run_connector.py samples them.
		mock := map[string][]int64{}
		specScheduled := map[string]int{}
		for id := range out.Scheduled {
			r := s.Request(id)
			if r.IsPrefillChunk {
				continue
			}
			n := 1
			if drafts := out.SpecDecode[id]; len(drafts) > 0 {
				specScheduled[id] = len(drafts)
				real := 0
				for _, d := range drafts {
					if d >= 0 {
						real++
					}
				}
				plan, v := reqs[byID[id]].Accepted, verifies[id]
				verifies[id] = v + 1
				if v < len(plan) {
					n += min(plan[v], real)
				}
			}
			o := reqs[byID[id]].Output
			for j := 0; j < n && sampled[id] < len(o); j++ {
				k := sampled[id]
				if k == len(o)-1 {
					mock[id] = append(mock[id], eosToken)
				} else {
					mock[id] = append(mock[id], o[k])
				}
				sampled[id] = k + 1
			}
		}
		// The transport mock: what the worker reports this step.
		var o sched.TransferOutcome
		var st step
		invalid := 0
		for _, r := range reqs {
			req := s.Request(r.ID)
			if req == nil {
				continue
			}
			// A pull lands at its step even if the request was aborted since (run_connector.py).
			if r.RemotePrefill && (req.Status == sched.WaitingForRemoteKVs || req.Status >= sched.FinishedStopped) {
				if started, ok := loadStarted[r.ID]; ok && !reported["recv/"+r.ID] && i >= started+r.RecvDelay {
					reported["recv/"+r.ID] = true
					o.FinishedRecving = append(o.FinishedRecving, r.ID)
					if r.RecvFailed {
						o.FailedRecving = append(o.FailedRecving, r.ID)
					}
					var pulled []int
					for _, b := range s.KV.Blocks(r.ID) {
						if b.Hash == nil && !b.Null {
							pulled = append(pulled, b.ID)
						}
					}
					for _, idx := range r.InvalidBlocks {
						if idx < len(pulled) {
							o.InvalidBlocks = append(o.InvalidBlocks, pulled[idx])
							invalid++
						}
					}
				}
			}
			if r.RemoteDecode && req.Status >= sched.FinishedStopped {
				if at, ok := finishedAt[r.ID]; ok && !reported["send/"+r.ID] && i >= at+max(r.SendDelay, 1) {
					reported["send/"+r.ID] = true
					o.FinishedSending = append(o.FinishedSending, r.ID)
				}
			}
		}
		// The worker's report order is undefined (vLLM receives sets); the transport mock fixes
		// it by request ID on both sides, since the scheduler frees blocks in that order.
		o.FinishedRecving = sortedStrings(o.FinishedRecving)
		o.FinishedSending = sortedStrings(o.FinishedSending)
		st.Transport.Recving = o.FinishedRecving
		st.Transport.Sending = o.FinishedSending
		st.Transport.Failed = sortedStrings(o.FailedRecving)
		st.Transport.InvalidBlocks = uniqueInts(o.InvalidBlocks)
		var aborts []string
		for _, r := range reqs {
			if r.AbortStep != nil && *r.AbortStep == i {
				aborts = append(aborts, r.ID)
			}
		}
		sort.Strings(aborts)
		if len(aborts) > 0 {
			// EngineCore applies aborts before update_from_output (vllm/v1/engine/core.py:733-738@3b3ffc97).
			s.Abort(aborts)
		}
		st.Aborted = aborts
		if st.Aborted == nil {
			st.Aborted = []string{}
		}
		var done []string
		fins := s.UpdateWith(out, mock, o)
		var sent map[string][]int
		if spec.NumTokens > 0 && len(out.Scheduled) > 0 {
			// The drafter proposes K drafts for every request the step ran, as the oracle's
			// mock hands them over after update_from_output (EngineCore.post_step).
			drafts := map[string][]int64{}
			for id := range out.Scheduled {
				if s.Request(id) != nil {
					drafts[id] = make([]int64, spec.NumTokens)
				}
			}
			s.UpdateDrafts(drafts)
		}
		if len(specScheduled) > 0 {
			st.SpecScheduled = specScheduled
		}
		for _, f := range fins {
			done = append(done, f.ID)
			if counts, ok := conn.Sent(f.ID); ok && len(c.KVLayers) > 0 {
				if sent == nil {
					sent = map[string][]int{}
				}
				sent[f.ID] = counts
			}
			if _, ok := finishedAt[f.ID]; !ok {
				finishedAt[f.ID] = i
			}
			reason := map[sched.Status]string{sched.FinishedStopped: "stop", sched.FinishedLength: "length",
				sched.FinishedError: "error"}[f.Status]
			tr.Finished[f.ID] = finishRecord{reason, sampled[f.ID], i}
		}
		nr, nw := s.Counts()
		st.Step, st.Scheduled, st.Preempted, st.Finished = i, out.Scheduled, sortedStrings(out.Preempted), sortedStrings(done)
		st.PullBlocks, st.SentBlocks = pulls, sent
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
		tr.Steps = append(tr.Steps, st)
	}
	return tr
}

// queuedGPU is the GPU and transport mock of oracle/run_connector.py's QueuedGPU for
// core/engine's batch queue: each request in a batch's Samples samples when the batch's output
// is asked for (the last assigned token as EOS, also past it), plus the drafts the plan accepts
// (every async placeholder counts as a real draft), and the transfers the worker finished ride
// on that output.
type queuedGPU struct {
	s           *sched.Scheduler
	reqs        map[string]int
	sc          *scenario
	step        *int
	sampled     map[string]int
	verified    map[string]int
	async       bool
	loadStarted map[string]int
	finishedAt  map[string]int
	reported    map[string]bool
	transport   *step
}

func (g *queuedGPU) Output(b engine.Batch) map[string][]int64 {
	out := map[string][]int64{}
	for _, id := range b.Samples {
		r := g.sc.Requests[g.reqs[id]]
		n := 1
		if drafts := b.Out.SpecDecode[id]; len(drafts) > 0 {
			real := len(drafts)
			if !g.async {
				real = 0
				for _, d := range drafts {
					if d >= 0 {
						real++
					}
				}
			}
			i := g.verified[id]
			g.verified[id] = i + 1
			if i < len(r.Accepted) {
				n += min(r.Accepted[i], real)
			}
		}
		for j := 0; j < n; j++ {
			k := g.sampled[id]
			if k >= len(r.Output)-1 {
				out[id] = append(out[id], eosToken)
			} else {
				out[id] = append(out[id], r.Output[k])
			}
			g.sampled[id] = k + 1
			if k >= len(r.Output)-1 {
				break
			}
		}
	}
	return out
}

func (g *queuedGPU) Transfers(engine.Batch) sched.TransferOutcome {
	o := transportReport(g.s, g.sc, *g.step, g.loadStarted, g.finishedAt, g.reported)
	g.transport.Processed = true
	setTransport(g.transport, o)
	return o
}

// transportReport is oracle/run_connector.py transport_report: each transfer reported once, in
// the first output applied at or after its step.
func transportReport(s *sched.Scheduler, sc *scenario, i int, loadStarted, finishedAt map[string]int,
	reported map[string]bool) sched.TransferOutcome {
	var o sched.TransferOutcome
	for _, r := range sc.Requests {
		req := s.Request(r.ID)
		if req == nil {
			continue
		}
		if r.RemotePrefill && (req.Status == sched.WaitingForRemoteKVs || req.Status >= sched.FinishedStopped) {
			if started, ok := loadStarted[r.ID]; ok && !reported["recv/"+r.ID] && i >= started+r.RecvDelay {
				reported["recv/"+r.ID] = true
				o.FinishedRecving = append(o.FinishedRecving, r.ID)
				if r.RecvFailed {
					o.FailedRecving = append(o.FailedRecving, r.ID)
				}
				var pulled []int
				for _, b := range s.KV.Blocks(r.ID) {
					if b.Hash == nil && !b.Null {
						pulled = append(pulled, b.ID)
					}
				}
				for _, idx := range r.InvalidBlocks {
					if idx < len(pulled) {
						o.InvalidBlocks = append(o.InvalidBlocks, pulled[idx])
					}
				}
			}
		}
		if r.RemoteDecode && req.Status >= sched.FinishedStopped {
			if at, ok := finishedAt[r.ID]; ok && !reported["send/"+r.ID] && i >= at+max(r.SendDelay, 1) {
				reported["send/"+r.ID] = true
				o.FinishedSending = append(o.FinishedSending, r.ID)
			}
		}
	}
	o.FinishedRecving = sortedStrings(o.FinishedRecving)
	o.FinishedSending = sortedStrings(o.FinishedSending)
	return o
}

func setTransport(st *step, o sched.TransferOutcome) {
	st.Transport.Recving = o.FinishedRecving
	st.Transport.Sending = o.FinishedSending
	st.Transport.Failed = sortedStrings(o.FailedRecving)
	st.Transport.InvalidBlocks = uniqueInts(o.InvalidBlocks)
}

// runQueued drives a scenario with more than one batch in flight through core/engine's batch
// queue (step_with_batch_queue), as oracle/run_connector.py run_queued drives vLLM's EngineCore:
// arrivals, the step's aborts queued for the next applied output, one engine step, then the
// drafter's proposals without async scheduling (post_step).
func runQueued(t *testing.T, sc scenario, s *sched.Scheduler, conn *Scheduler, queue int, spec sched.Spec) trace {
	t.Helper()
	c := sc.Config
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
	var i int
	var st step
	gpu := &queuedGPU{s: s, reqs: byID, sc: &sc, step: &i, sampled: map[string]int{}, verified: map[string]int{},
		async: c.AsyncScheduling, loadStarted: map[string]int{}, finishedAt: map[string]int{}, reported: map[string]bool{},
		transport: &st}
	core := &engine.Core{Sched: s, QueueSize: queue, GPU: gpu}
	tr := trace{Finished: map[string]finishRecord{}}
	maxSteps := sc.MaxSteps
	if maxSteps == 0 {
		maxSteps = 10000
	}
	next := 0
	for i = 0; i < maxSteps; i++ {
		for next < len(reqs) && reqs[next].ArrivalStep <= i {
			r := reqs[next]
			mt := r.MaxTokens
			if mt == 0 {
				mt = 1 << 20
			}
			req := &sched.Request{ID: r.ID, Priority: r.Priority, ArrivalTime: float64(r.ArrivalStep),
				Prompt: r.Prompt, MaxTokens: mt, EOS: eosToken}
			switch {
			case r.RemotePrefill:
				req.Transfer = &sched.TransferParams{DoRemotePrefill: true, HasRemote: true,
					RemoteBlocks: (len(r.Prompt) + c.BlockSize - 1) / c.BlockSize}
			case r.RemoteDecode:
				req.Transfer = &sched.TransferParams{DoRemoteDecode: true}
			}
			if err := s.Add(req); err != nil {
				t.Fatal(err)
			}
			next++
		}
		if !core.HasWork() && next == len(reqs) {
			break
		}
		st = step{Step: i, Scheduled: map[string]int{}, Preempted: []string{}}
		st.Transport.Recving, st.Transport.Sending, st.Transport.Failed = []string{}, []string{}, []string{}
		var aborts []string
		for _, r := range reqs {
			if r.AbortStep != nil && *r.AbortStep == i {
				aborts = append(aborts, r.ID)
			}
		}
		sort.Strings(aborts)
		if len(aborts) > 0 {
			core.Abort(aborts)
		}
		st.Aborted = nonNilStrings(aborts)
		var res engine.StepResult
		if core.HasWork() {
			var block bool
			res, block = core.StepBegin()
			// A pull starts when the batch that parks it executes (QueuedGPU.execute_model).
			for _, id := range s.WaitingForRemoteKV() {
				if _, ok := gpu.loadStarted[id]; !ok {
					gpu.loadStarted[id] = i
				}
			}
			if b := res.Scheduled; b != nil {
				st.Scheduled = nonNil(b.Out.Scheduled)
				st.Preempted = sortedStrings(b.Out.Preempted)
				for id, d := range b.Out.SpecDecode {
					if len(d) > 0 {
						if st.SpecScheduled == nil {
							st.SpecScheduled = map[string]int{}
						}
						st.SpecScheduled[id] = len(d)
					}
				}
			}
			if block {
				res = core.StepEnd(res)
			}
			if spec.NumTokens > 0 && !c.AsyncScheduling && res.Executed && res.Scheduled != nil {
				// EngineCore.post_step (core.py:765-772@3b3ffc97): the drafter's proposals for every
				// request the step's batch ran.
				drafts := map[string][]int64{}
				for id := range res.Scheduled.Out.Scheduled {
					if s.Request(id) != nil {
						drafts[id] = make([]int64, spec.NumTokens)
					}
				}
				s.UpdateDrafts(drafts)
			}
		} else {
			st.Idle = true
		}
		var done []string
		for _, f := range res.Finished {
			done = append(done, f.ID)
			if _, ok := gpu.finishedAt[f.ID]; !ok {
				gpu.finishedAt[f.ID] = i
			}
			reason := map[sched.Status]string{sched.FinishedStopped: "stop", sched.FinishedLength: "length",
				sched.FinishedError: "error"}[f.Status]
			tr.Finished[f.ID] = finishRecord{reason, gpu.sampled[f.ID], i}
		}
		st.Finished = sortedStrings(done)
		st.QueueLen = core.InFlight()
		recordState(s, &st)
		tr.Steps = append(tr.Steps, st)
	}
	_ = conn
	return tr
}

// recordState fills a step's KV and connector-visible state, as the oracle records it after
// each step (run_scheduler.py kv_state, run_connector.py connector_state_of).
func recordState(s *sched.Scheduler, st *step) {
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
}

// kvGroups is the scenario's KV cache groups: its layers' grouping, or its hybrid groups resolved.
func kvGroups(fromLayers, hybrid []kv.Group, disableHybrid bool) []kv.Group {
	if len(fromLayers) > 0 {
		return fromLayers
	}
	return kv.ResolveGroups(hybrid, disableHybrid)
}

// kvLayerRun is a run of attention layers of one spec in a scenario's "kv_layers" (core/sched's
// differential test states the same).
type kvLayerRun struct {
	Count          int    `json:"count"`
	Spec           string `json:"spec"`
	SlidingWindow  int    `json:"sliding_window"`
	NumKVHeads     int    `json:"num_kv_heads"`
	HeadSize       int    `json:"head_size"`
	BlockSize      int    `json:"block_size"`
	TokensPerState int    `json:"tokens_per_state"`
	StateBytes     int    `json:"state_bytes"`
	ElemBytes      int    `json:"elem_bytes"`
	Alignment      int    `json:"alignment"`
	BoundedReplay  bool   `json:"bounded_replay"`
}

// scenarioLayers is a scenario's kv_layers as core/kv's layers, with the oracle's element sizes
// (oracle/run_scheduler.py layer_specs): the attention specs' caches float32 unless a run states
// elem_bytes, DeepSeek V4's uint8 and one latent head.
func scenarioLayers(t *testing.T, runs []kvLayerRun) []kv.Layer {
	t.Helper()
	var layers []kv.Layer
	for _, r := range runs {
		spec, err := kv.ParseLayerSpec(r.Spec)
		if err != nil {
			t.Fatal(err)
		}
		heads, elem := r.NumKVHeads, r.ElemBytes
		if spec == kv.LayerMLA || spec == kv.LayerSlidingWindowMLA || spec == kv.LayerCircularBuffer {
			heads = 1
		} else if elem == 0 {
			elem = 4
		}
		for i := 0; i < r.Count; i++ {
			layers = append(layers, kv.Layer{Spec: spec, Window: r.SlidingWindow, KVHeads: heads, HeadSize: r.HeadSize,
				BlockSize: r.BlockSize, TokensPerState: r.TokensPerState, StateBytes: r.StateBytes,
				ElemBytes: elem, Alignment: r.Alignment, BoundedReplay: r.BoundedReplay})
		}
	}
	return layers
}

func nonNilStrings(s []string) []string {
	if s == nil {
		return []string{}
	}
	return s
}

// blockRows writes a request's blocks by content as the oracle does (run_scheduler.py
// kv_state): [hash or nil, ref count], and with several groups a null slot as ["null", 0].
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

// draftNextnLayers is a draft checkpoint's num_nextn_predict_layers (oracle/drafts), 0 for none.
func draftNextnLayers(t *testing.T, draft string) int {
	t.Helper()
	if draft == "" {
		return 0
	}
	var c struct {
		Layers int `json:"num_nextn_predict_layers"`
	}
	readJSON(t, filepath.Join("..", "..", "..", "oracle", "drafts", draft, "config.json"), &c)
	return c.Layers
}

func uniqueInts(in []int) int {
	seen := map[int]bool{}
	for _, v := range in {
		seen[v] = true
	}
	return len(seen)
}

func sortedStrings(in []string) []string {
	out := append([]string{}, in...)
	sort.Strings(out)
	return out
}

// earliestDivergence names the first step and field that differ (#2021 B8).
func earliestDivergence(want, got trace) string {
	for i := 0; i < max(len(want.Steps), len(got.Steps)); i++ {
		if i >= len(want.Steps) {
			return fmt.Sprintf("step %d: Go ran a step the oracle did not (scheduled %v)", i, got.Steps[i].Scheduled)
		}
		if i >= len(got.Steps) {
			return fmt.Sprintf("step %d: the oracle ran a step Go did not (scheduled %v)", i, want.Steps[i].Scheduled)
		}
		w, g := want.Steps[i], got.Steps[i]
		for _, f := range []struct {
			name string
			w, g any
		}{
			{"idle", w.Idle, g.Idle},
			{"processed", w.Processed, g.Processed},
			{"queue_len", w.QueueLen, g.QueueLen},
			{"scheduled", nonNil(w.Scheduled), nonNil(g.Scheduled)},
			{"preempted", sortedStrings(w.Preempted), sortedStrings(g.Preempted)},
			{"transport", w.Transport, g.Transport},
			{"aborted", sortedStrings(w.Aborted), sortedStrings(g.Aborted)},
			{"finished", sortedStrings(w.Finished), sortedStrings(g.Finished)},
			{"running", sortedStrings(w.Running), sortedStrings(g.Running)},
			{"num_running", w.NumRunning, g.NumRunning},
			{"num_waiting", w.NumWaiting, g.NumWaiting},
			{"waiting_for_remote_kv", sortedStrings(w.WaitingForRemoteKV), sortedStrings(g.WaitingForRemoteKV)},
			{"recv_landed", sortedStrings(w.RecvLanded), sortedStrings(g.RecvLanded)},
			{"delay_freed", sortedStrings(w.DelayFreed), sortedStrings(g.DelayFreed)},
			{"kv_holding_waiting", sortedStrings(w.KVHoldingWaiting), sortedStrings(g.KVHoldingWaiting)},
			{"kv_fetch_stages", w.KVFetchStages, g.KVFetchStages},
			{"num_requests", w.NumRequests, g.NumRequests},
			{"free_blocks", w.FreeBlocks, g.FreeBlocks},
			{"kv_usage", fmt.Sprintf("%.12f", w.KVUsage), fmt.Sprintf("%.12f", g.KVUsage)},
			{"spec_scheduled", nonNil(w.SpecScheduled), nonNil(g.SpecScheduled)},
			{"blocks", nonNilBlocks(w.Blocks), nonNilBlocks(g.Blocks)},
			{"pull_blocks", nonNilCounts(w.PullBlocks), nonNilCounts(g.PullBlocks)},
			{"sent_blocks", nonNilCounts(w.SentBlocks), nonNilCounts(g.SentBlocks)},
		} {
			if !reflect.DeepEqual(f.w, f.g) {
				return fmt.Sprintf("step %d, field %s: oracle %v, Go %v", i, f.name, f.w, f.g)
			}
		}
	}
	if !reflect.DeepEqual(want.Finished, got.Finished) {
		return fmt.Sprintf("finished: oracle %v, Go %v", want.Finished, got.Finished)
	}
	return ""
}

func nonNil(m map[string]int) map[string]int {
	if m == nil {
		return map[string]int{}
	}
	return m
}

func nonNilCounts(m map[string][]int) map[string][]int {
	out := map[string][]int{}
	for k, v := range m {
		out[k] = append([]int{}, v...)
	}
	return out
}

func nonNilBlocks(m map[string]any) map[string]any {
	if m == nil {
		return map[string]any{}
	}
	return m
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
			t.Fatalf("trace for %s records %s %q, want %q: regenerate it with oracle/run_connector.py",
				filepath.Base(scenarioPath), c.field, c.got, c.want)
		}
	}
	if p.Tier != 4 {
		t.Fatalf("trace for %s records tier %d, want 4", filepath.Base(scenarioPath), p.Tier)
	}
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

// TestNIXLAgainstVLLM runs every NIXL scenario under oracle/scenarios/connector through
// core/sched with this package's scheduler side, and compares each step with the trace vLLM
// 3b3ffc97's own Scheduler and NixlPullConnectorScheduler produced (testdata/golden). The
// target is zero mismatches.
func TestNIXLAgainstVLLM(t *testing.T) {
	scenarios, err := filepath.Glob("../../../oracle/scenarios/connector/nixl-*.json")
	if err != nil || len(scenarios) == 0 {
		t.Fatalf("no NIXL scenarios (%v)", err)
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

// TestNIXLFuzzCorpusAgainstVLLM is the seeded fuzz test for the NIXL connector:
// BLIS_VLLM_CONNECTOR_FUZZ_DIR names a directory of oracle/gen_connector_fuzz.py scenarios
// with vLLM's trace for each (<name>.trace.json).
func TestNIXLFuzzCorpusAgainstVLLM(t *testing.T) {
	dir := os.Getenv("BLIS_VLLM_CONNECTOR_FUZZ_DIR")
	if dir == "" {
		t.Skip("BLIS_VLLM_CONNECTOR_FUZZ_DIR is unset: the connector fuzz corpus was NOT checked (CI's oracle job sets it)")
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
			t.Errorf("%s: earliest divergence from vLLM 3b3ffc97: %s", name, d)
		}
	}
	t.Logf("connector fuzz corpus: %d scenarios, %d mismatches", len(traces), mismatches)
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
