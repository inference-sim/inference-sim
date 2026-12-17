package simplecpu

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

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"
)

// eosToken is tests/v1/core/utils.py:54@3b3ffc97, the token the GPU mock samples last.
const eosToken = 50256

// vLLM's defaults when the scenario leaves cpu_bytes_to_use / disk_capacity_bytes unstated
// (simple_cpu_offload_connector.py:56,148-149@3b3ffc97); the scenarios here state them.
const (
	defaultCPUCapacityBytes  int64 = 8 * (1 << 30)
	defaultDiskCapacityBytes int64 = 100 * (1 << 30)
)

// scenario is a SimpleCPUOffloadConnector scenario (oracle/run_simplecpu.py / gen_simplecpu_fuzz.py).
type scenario struct {
	Config struct {
		MaxNumSeqs          int    `json:"max_num_seqs"`
		MaxNumBatchedTokens int    `json:"max_num_batched_tokens"`
		BlockSize           int    `json:"block_size"`
		NumBlocks           int    `json:"num_blocks"`
		MaxModelLen         int    `json:"max_model_len"`
		SchedulingPolicy    string `json:"scheduling_policy"`
		TensorParallelSize  int    `json:"tensor_parallel_size"`
		KVPage              struct {
			NumKVHeads int `json:"num_kv_heads"`
			HeadSize   int `json:"head_size"`
		} `json:"kv_page"`
		Transfer struct {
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
}

type cpuState struct {
	Free   int     `json:"free"`
	Queue  []int   `json:"queue"`
	Cached [][]any `json:"cached"`
	Pinned [][]any `json:"pinned"`
}

type offState struct {
	LoadEvent      int      `json:"load_event"`
	LoadGPU        []int    `json:"load_gpu"`
	LoadCPU        []int    `json:"load_cpu"`
	StoreEvent     int      `json:"store_event"`
	StoreGPU       []int    `json:"store_gpu"`
	StoreCPU       []int    `json:"store_cpu"`
	NeedFlush      bool     `json:"need_flush"`
	CompletedStore []int    `json:"completed_stores"`
	Recv           []string `json:"recv"`
	PendingPush    bool     `json:"pending_push"`
	CPU            cpuState `json:"cpu"`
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
		CPUBlocks      int    `json:"cpu_blocks"`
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

// setup holds a scenario's scheduler, model and host pool.
type setup struct {
	s         *sched.Scheduler
	conn      *Connector
	host      *BlockPool
	cpuBlocks int
	world     int
}

// configure builds the scheduler and the SimpleCPUOffloadConnector model as oracle/run_simplecpu.py
// builds vLLM's, for one full-attention group and synchronous scheduling.
func configure(t *testing.T, sc scenario) setup {
	t.Helper()
	c := sc.Config
	s, err := sched.New(sched.Config{
		KVTransfer: true, MaxNumSeqs: c.MaxNumSeqs, MaxNumBatchedTokens: c.MaxNumBatchedTokens,
		BlockSize: c.BlockSize, NumBlocks: c.NumBlocks, MaxModelLen: c.MaxModelLen,
		EnableChunkedPrefill: true, Policy: sched.Policy(c.SchedulingPolicy), EnablePrefixCaching: true,
		ReserveFullSequence: true, KVGroups: kv.ResolveGroups([]kv.Group{{Kind: kv.FullAttention}}, false),
	})
	if err != nil {
		t.Fatal(err)
	}
	ex := c.Connector.ExtraConfig
	num := func(k string) int64 {
		if v, ok := ex[k].(float64); ok {
			return int64(v)
		}
		return 0
	}
	world := max(c.TensorParallelSize, 1)
	heads, head := max(c.KVPage.NumKVHeads, 1), max(c.KVPage.HeadSize, 1)
	perBlock := int64(2 * c.BlockSize * heads * head * 4) // K and V, float32
	gpuTotal := perBlock * int64(c.NumBlocks)
	cpuBytes := num("cpu_bytes_to_use")
	if cpuBytes <= 0 {
		cpuBytes = defaultCPUCapacityBytes
	}
	perRank := cpuBytes / int64(world)
	if r := num("cpu_bytes_to_use_per_rank"); r > 0 {
		perRank = r
	}
	backend, _ := ex["kv_offload_backend"].(string)
	capacity := perRank
	medium := MediumCPU
	if backend == "disk" {
		capacity = num("disk_capacity_bytes")
		if capacity <= 0 {
			capacity = defaultDiskCapacityBytes
		}
		medium = MediumStorage
	}
	var override *int
	if n := int(num("num_cpu_blocks")); n > 0 {
		override = &n
	}
	numCPU, err := DeriveNumCPUBlocks(c.NumBlocks, gpuTotal, capacity, nil, override)
	if err != nil {
		t.Fatal(err)
	}
	lazy, _ := ex["lazy_offload"].(bool)
	cfg := Config{BlockSize: s.BlockSize(), HashBlockSize: s.KV.HashBlockSize(), Lazy: lazy,
		WorldSize: world, NumCPUBlocks: numCPU, Medium: medium}
	if lazy {
		cfg.TargetFree = EstimateLazyTargetBlocks([]LazyGroup{{PrefixCacheable: true, BlockSize: c.BlockSize}}, c.MaxNumBatchedTokens)
	}
	host := NewBlockPool(numCPU)
	model := New(cfg, host, NewGPUBridge(s.KV.Pool))
	conn := NewConnector(s, model, s.KV.HashBlockSize())
	if err := s.SetConnector(conn, sched.ConnectorConfig{Consumer: true, Producer: true}); err != nil {
		t.Fatal(err)
	}
	return setup{s: s, conn: conn, host: host, cpuBlocks: numCPU, world: world}
}

// worker is the SimpleCPUOffloadWorker transport mock of oracle/run_simplecpu.py. A store event
// completes across world_size steps, one per-rank report of {event: 1} per step (the scheduler
// accumulates them until the count reaches world_size, manager.py:1068-1092@3b3ffc97); a
// need_flush step (handle_preemptions) syncs every prior in-flight transfer at once.
type worker struct {
	world      int
	loadDelay  func(reqs []string) int
	storeDelay int
	loads      []loadJob
	stores     []storeJob
	ev2reqs    map[int][]string
}

type loadJob struct {
	due, ev int
}

type storeJob struct {
	due, ev, remaining int
	flush              bool
}

func (w *worker) execute(m Meta, step int) (sched.TransferOutcome, []int, []string) {
	for ev, reqs := range m.LoadEventToReqs {
		w.ev2reqs[ev] = append([]string(nil), reqs...)
	}
	// handle_preemptions: a need_flush step syncs every PRIOR in-flight transfer now (before this
	// step's load/store are submitted) — loads land this step, stores deliver all remaining reports.
	if m.NeedFlush {
		for i := range w.loads {
			w.loads[i].due = step
		}
		for i := range w.stores {
			w.stores[i].flush = true
		}
	}
	if m.LoadEvent != InvalidJob {
		w.loads = append(w.loads, loadJob{step + w.loadDelay(w.ev2reqs[m.LoadEvent]), m.LoadEvent})
	}
	if m.StoreEvent != InvalidJob {
		w.stores = append(w.stores, storeJob{due: step + w.storeDelay, ev: m.StoreEvent, remaining: w.world})
	}
	// get_finished: a load lands once (by request id), not accumulated.
	recv := map[string]bool{}
	var keepL []loadJob
	for _, l := range w.loads {
		if l.due <= step {
			for _, r := range w.ev2reqs[l.ev] {
				recv[r] = true
			}
		} else {
			keepL = append(keepL, l)
		}
	}
	w.loads = keepL
	// build_connector_worker_meta: one per-rank report per step until world_size is reached; a
	// flushed store delivers all its remaining reports at once.
	completed := map[int]int{}
	var keepS []storeJob
	for _, s := range w.stores {
		switch {
		case s.flush:
			completed[s.ev] += s.remaining
		case s.due <= step:
			completed[s.ev]++
			s.remaining--
			s.due = step + 1
			if s.remaining > 0 {
				keepS = append(keepS, s)
			}
		default:
			keepS = append(keepS, s)
		}
	}
	w.stores = keepS
	var o sched.TransferOutcome
	for r := range recv {
		o.FinishedRecving = append(o.FinishedRecving, r)
	}
	sort.Strings(o.FinishedRecving)
	if len(completed) > 0 {
		o.WorkerMeta = completed
	}
	return o, sortedIntKeys(completed), o.FinishedRecving
}

// sampler is the GPU mock: a request's next assigned token, the last as EOS.
type sampler struct {
	byID    map[string]scenarioReq
	sampled map[string]int
}

func (g *sampler) sample(id string) []int64 {
	r := g.byID[id]
	k := g.sampled[id]
	if k >= len(r.Output) {
		return nil
	}
	g.sampled[id] = k + 1
	if k == len(r.Output)-1 {
		return []int64{eosToken}
	}
	return []int64{r.Output[k]}
}

func run(t *testing.T, sc scenario) trace {
	t.Helper()
	c := sc.Config
	su := configure(t, sc)
	s, conn := su.s, su.conn
	reqs := append([]scenarioReq(nil), sc.Requests...)
	sort.SliceStable(reqs, func(i, j int) bool {
		if reqs[i].ArrivalStep != reqs[j].ArrivalStep {
			return reqs[i].ArrivalStep < reqs[j].ArrivalStep
		}
		return reqs[i].ID < reqs[j].ID
	})
	byID := map[string]scenarioReq{}
	for _, r := range sc.Requests {
		byID[r.ID] = r
	}
	w := &worker{world: su.world, ev2reqs: map[int][]string{},
		storeDelay: intOr(c.Transfer.StoreDelay, 1),
		loadDelay: func(rs []string) int {
			for _, id := range rs {
				if r, ok := byID[id]; ok && r.LoadDelay != nil {
					return *r.LoadDelay
				}
			}
			return intOr(c.Transfer.LoadDelay, 1)
		}}
	g := &sampler{byID: byID, sampled: map[string]int{}}
	tr := trace{Finished: map[string]finishRecord{}}
	tr.Provenance.CPUBlocks = su.cpuBlocks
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
		o, completedStores, recv := w.execute(meta, i)
		mock := map[string][]int64{}
		for _, id := range out.Order {
			if s.Request(id).IsPrefillChunk {
				continue
			}
			mock[id] = g.sample(id)
		}
		aborts := abortsAt(reqs, i)
		if len(aborts) > 0 {
			s.Abort(aborts)
		}
		st := step{Step: i, Scheduled: out.Scheduled, Preempted: sortedStrings(out.Preempted),
			Aborted: append([]string{}, aborts...)}
		var fin []string
		for _, f := range s.UpdateWith(out, mock, o) {
			fin = append(fin, f.ID)
			tr.Finished[f.ID] = finishOf(f, g.sampled[f.ID], i)
		}
		st.Finished = sortedStrings(fin)
		record(s, conn, su.host, &st, meta, completedStores, recv, o)
		tr.Steps = append(tr.Steps, st)
	}
	return tr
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
		sched.FinishedError: "error", sched.FinishedAborted: "abort"}[f.Status]
	return finishRecord{reason, sampled, i}
}

// record fills a step's recorded state, as oracle/run_simplecpu.py records it.
func record(s *sched.Scheduler, conn *Connector, host *BlockPool, st *step, meta Meta,
	completedStores []int, recv []string, _ sched.TransferOutcome) {
	nr, nw := s.Counts()
	st.FreeBlocks, st.Running, st.NumRunning, st.NumWaiting = s.KV.Pool.NumFree(), sortedStrings(s.Running()), nr, nw
	st.KVUsage, st.Blocks = s.KV.Pool.Usage(), map[string]any{}
	for _, id := range st.Running {
		st.Blocks[id] = blockRows(s.KV.Blocks(id))
	}
	st.WaitingForRemoteKV = sortedStrings(s.WaitingForRemoteKV())
	st.RecvLanded = sortedStrings(s.RecvLanded())
	st.DelayFreed = sortedStrings(s.DelayFreed())
	st.KVHoldingWaiting = sortedStrings(s.Holding())
	fc := s.FetchCounts()
	st.KVFetchStages = fc[:]
	st.NumRequests = s.NumRequests()
	st.Offload = &offState{
		LoadEvent: meta.LoadEvent, LoadGPU: ints(meta.LoadGPU), LoadCPU: ints(meta.LoadCPU),
		StoreEvent: meta.StoreEvent, StoreGPU: ints(meta.StoreGPU), StoreCPU: ints(meta.StoreCPU),
		NeedFlush: meta.NeedFlush, CompletedStore: ints(completedStores), Recv: sortedStrings(recv),
		PendingPush: conn.HasPendingPushWork(), CPU: hostState(host),
	}
}

// hostState mirrors oracle/run_simplecpu.py cpu_state: the host BlockPool free count, free-queue
// order (eviction order), cached blocks by id, and pinned blocks by id.
func hostState(p *BlockPool) cpuState {
	cs := cpuState{Free: p.GetNumFreeBlocks(), Queue: p.freeQueueIDs(), Cached: [][]any{}, Pinned: [][]any{}}
	for _, b := range p.blocks {
		if b.isNull {
			continue
		}
		if b.hash != nil {
			cs.Cached = append(cs.Cached, []any{keyText(b.hash), b.ID, b.ref})
		}
		if b.ref > 0 {
			cs.Pinned = append(cs.Pinned, []any{b.ID, b.ref})
		}
	}
	sort.Slice(cs.Cached, func(i, j int) bool { return cs.Cached[i][1].(int) < cs.Cached[j][1].(int) })
	sort.Slice(cs.Pinned, func(i, j int) bool { return cs.Pinned[i][0].(int) < cs.Pinned[j][0].(int) })
	return cs
}

// keyText is a host block's key as the trace writes it: the bare hash's first 8 bytes in hex, then
// the group (always 0 for the single full-attention group). The oracle takes the first 8 bytes of
// the full BlockHashWithGroupId, whose prefix is the bare hash, so the two agree.
func keyText(hash []byte) string {
	n := len(hash)
	if n > 8 {
		n = 8
	}
	return hex.EncodeToString(hash[:n]) + "/0"
}

func blockRows(bs []*kv.Block) []any {
	rows := []any{}
	for _, b := range bs {
		var h any
		if b.Hash != nil {
			h = hex.EncodeToString(b.Hash)
		}
		rows = append(rows, []any{h, b.RefCnt})
	}
	return rows
}

func ints(in []int) []int {
	if in == nil {
		return []int{}
	}
	return in
}

func sortedStrings(in []string) []string {
	out := append([]string{}, in...)
	sort.Strings(out)
	return out
}

func sortedIntKeys(m map[int]int) []int {
	out := make([]int, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Ints(out)
	return out
}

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

func earliestDivergence(want, got trace) string {
	if want.Provenance.CPUBlocks != got.Provenance.CPUBlocks {
		return fmt.Sprintf("host pool: oracle %d blocks, Go %d", want.Provenance.CPUBlocks, got.Provenance.CPUBlocks)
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
		sort.SliceStable(keys, func(a, b int) bool { return keys[a] == "offload" && keys[b] != "offload" })
		for _, k := range keys {
			if k == "offload" {
				wo, go_ := w[k].(map[string]any), g[k].(map[string]any)
				for _, f := range []string{"load_event", "load_gpu", "load_cpu", "store_event", "store_gpu",
					"store_cpu", "need_flush", "completed_stores", "recv", "pending_push", "cpu"} {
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
			t.Fatalf("trace for %s records %s %q, want %q: regenerate it with oracle/run_simplecpu.py",
				filepath.Base(scenarioPath), c.field, c.got, c.want)
		}
	}
	if p.Tier != 4 {
		t.Fatalf("trace for %s records tier %d, want 4", filepath.Base(scenarioPath), p.Tier)
	}
}

// TestSimpleCPUAgainstVLLM runs every SimpleCPUOffloadConnector scenario under
// oracle/scenarios/simplecpu through core/sched with this package's scheduler-side model, and
// compares each step with the trace vLLM 3b3ffc97's own Scheduler and SimpleCPUOffloadScheduler
// produced (testdata/golden). The target is zero mismatches, for both the cpu and disk backends.
func TestSimpleCPUAgainstVLLM(t *testing.T) {
	scenarios, err := filepath.Glob("../../../oracle/scenarios/simplecpu/simplecpu-*.json")
	if err != nil || len(scenarios) == 0 {
		t.Fatalf("no simplecpu scenarios (%v)", err)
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
