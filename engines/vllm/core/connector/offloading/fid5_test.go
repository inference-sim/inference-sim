// Original to blis-vllm.

package offloading

import (
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	blisvllm "github.com/inference-sim/inference-sim/engines/vllm"

	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
)

// FID-5 (design §7.6): the offload framework's interfaces, OffloadingManager, OffloadingSpec and the
// CPU tier's CachePolicy, are checked at the interface itself. Each trace under
// testdata/golden-fid5 is vLLM's own calls and answers, either recorded while a real feature runs
// a scenario (recorded-*, oracle/run_kv_interfaces.py) or made by this repository's driver in
// orderings no feature makes (direct-*, oracle/drive_kv_interfaces.py, sequences in
// oracle/scenarios-fid5). The port receives the same calls in the same order, and every answer
// must be vLLM's.

type fid5Call struct {
	M    string                     `json:"m"`
	Args map[string]json.RawMessage `json:"args"`
	Ret  json.RawMessage            `json:"ret"`
}

type fid5Trace struct {
	Provenance map[string]any `json:"provenance"`
	Spec       []fid5Call     `json:"spec"`
	Manager    []fid5Call     `json:"manager"`
	Policy     []fid5Call     `json:"policy"`
	// PolicyKind and PolicyCapacity name the cache policy a policy-alone trace drove: "arc" with its
	// capacity (drive_kv_interfaces.py records them for ARC). Absent (empty/0) means the LRU policy,
	// which newLRU builds with no capacity.
	PolicyKind     string `json:"policy_kind"`
	PolicyCapacity int    `json:"policy_capacity"`
}

// pendingFID5 is testdata/golden-fid5/golden-fid5.pending.json: the traces wait for a named issue, for the
// release the build models now only.
type pendingFID5 struct {
	Release  string `json:"release"`
	WaitsFor string `json:"waits_for"`
	Why      string `json:"why"`
}

func loadFID5(t *testing.T) map[string]fid5Trace {
	t.Helper()
	dir := filepath.Join("testdata", "golden-fid5")
	if d := os.Getenv("BLIS_VLLM_FID5_DIR"); d != "" {
		// A directory of traces a local oracle run recorded, checked in place of the committed ones.
		dir = d
	}
	paths, err := testgz.Glob(filepath.Join(dir, "*.fid5.json"))
	if err != nil {
		t.Fatal(err)
	}
	if raw, err := testgz.ReadFile(filepath.Join("testdata", "golden-fid5.pending.json")); err == nil {
		var p pendingFID5
		if err := json.Unmarshal(raw, &p); err != nil {
			t.Fatalf("golden-fid5.pending.json: %v", err)
		}
		switch {
		case len(paths) > 0:
			t.Fatalf("testdata/golden-fid5 holds %d trace(s) and golden-fid5.pending.json: remove golden-fid5.pending.json", len(paths))
		case p.Release != blisvllm.Upstream.Tag:
			t.Fatalf("golden-fid5.pending.json defers the traces for %s, and the build models %s: record them (%s)",
				p.Release, blisvllm.Upstream.Tag, p.WaitsFor)
		case !strings.HasPrefix(p.WaitsFor, "https://github.com/inference-sim/blis-vllm/issues/"):
			t.Fatalf("golden-fid5.pending.json waits for %q, not a blis-vllm issue", p.WaitsFor)
		}
		// Reported, not passed: the FID-5 traces of this release are not committed (X16).
		t.Skipf("FID-5 offload interface traces pending for %s until %s: %s", p.Release, p.WaitsFor, p.Why)
	}
	out := map[string]fid5Trace{}
	for _, p := range paths {
		raw, err := testgz.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		var tr fid5Trace
		if err := json.Unmarshal(raw, &tr); err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		out[filepath.Base(p)] = tr
	}
	return out
}

// Both kinds of trace exist for each interface, so neither can silently be missing.
func TestEachOffloadInterfaceHasRecordedAndDirectTraces(t *testing.T) {
	have := map[string]bool{}
	for name, tr := range loadFID5(t) {
		kind := strings.SplitN(name, "-", 2)[0]
		for iface, calls := range map[string][]fid5Call{"spec": tr.Spec, "manager": tr.Manager, "policy": tr.Policy} {
			if len(calls) > 0 {
				have[kind+" "+iface] = true
			}
		}
	}
	for _, k := range []string{"recorded spec", "recorded manager", "recorded policy", "direct spec", "direct manager", "direct policy"} {
		if !have[k] {
			t.Errorf("no %s trace in testdata/golden-fid5", k)
		}
	}
}

func TestThePortAnswersEveryOffloadInterfaceCallAsVLLMDoes(t *testing.T) {
	for name, tr := range loadFID5(t) {
		t.Run(name, func(t *testing.T) {
			if v, _ := tr.Provenance["mock_version"].(string); v == "" {
				t.Error("the trace records no mock version")
			}
			tiering := false
			for _, c := range tr.Spec {
				tiering = tiering || arg[string](t, c, "spec") == "TieringOffloadingSpec"
			}
			built := replaySpec(t, tr.Spec)
			replayPolicy(t, tr)
			if len(tr.Manager) == 0 {
				return
			}
			if built == nil {
				t.Fatal("manager calls with no spec that built the manager")
			}
			if tiering {
				// A TieringOffloadingManager's get_stats adds its own tracker's series
				// (vllm/v1/kv_offload/tiering/manager.py:1848-1872@3b3ffc97), and its config_info a tier
				// label, so its manager calls are the tiering layer's to answer, not the CPU tier's.
				t.Skip("TieringOffloadingManager calls: replayed by core/connector/tiering against its manager with no secondary tiers over the CPU primary tier")
			}
			replayManager(t, *built, tr.Manager)
		})
	}
}

func arg[T any](t *testing.T, c fid5Call, k string) T {
	t.Helper()
	var v T
	raw, ok := c.Args[k]
	if !ok {
		t.Fatalf("%s: no argument %q", c.M, k)
	}
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatalf("%s %s: %v", c.M, k, err)
	}
	return v
}

func key(t *testing.T, h string) Key {
	t.Helper()
	b, err := hex.DecodeString(h)
	if err != nil {
		t.Fatal(err)
	}
	return Key(b)
}

func keys(t *testing.T, hs []string) []Key {
	out := make([]Key, len(hs))
	for i, h := range hs {
		out[i] = key(t, h)
	}
	return out
}

// parseKeySet parses a JSON array of hex keys into a membership set, for ARC's insertion-only and reused.
func parseKeySet(t *testing.T, raw json.RawMessage) map[Key]bool {
	t.Helper()
	var hs []string
	if err := json.Unmarshal(raw, &hs); err != nil {
		t.Fatal(err)
	}
	out := make(map[Key]bool, len(hs))
	for _, h := range hs {
		out[key(t, h)] = true
	}
	return out
}

func hexes(ks []Key) []string {
	out := make([]string, len(ks))
	for i, k := range ks {
		out[i] = hex.EncodeToString([]byte(k))
	}
	return out
}

// same compares the port's answer, as JSON, with vLLM's.
func same(t *testing.T, i int, c fid5Call, got any) {
	t.Helper()
	g, err := json.Marshal(got)
	if err != nil {
		t.Fatal(err)
	}
	var a, b any
	if err := json.Unmarshal(g, &a); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(c.Ret, &b); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(a, b) {
		t.Fatalf("call %d %s(%s): the port answers %s, vLLM %s", i, c.M, args(c), g, c.Ret)
	}
}

func args(c fid5Call) string {
	var parts []string
	for k, v := range c.Args {
		parts = append(parts, k+"="+string(v))
	}
	slices.Sort(parts)
	return strings.Join(parts, ", ")
}

// builtTier is what the last get_manager built, as the port sizes it.
type builtTier struct {
	numChunks int
	// info is the manager's config_info answer.
	info []map[string]any
}

// replaySpec checks each get_manager: the chunk count and chunk bytes the port sizes the CPU tier
// with (NumChunks, ChunkBytes), and that the manager is the CPU tier the port runs. It returns the
// last tier built, or nil with no spec call.
func replaySpec(t *testing.T, calls []fid5Call) *builtTier {
	var built *builtTier
	for i, c := range calls {
		spec := arg[string](t, c, "spec")
		copies := arg[int](t, c, "world_size")
		if arg[bool](t, c, "replicated_layout") {
			copies = 1
		}
		got := NumChunks(arg[int64](t, c, "cpu_bytes_to_use"), arg[int64](t, c, "worker_kv_bytes_per_block"), copies,
			arg[int](t, c, "blocks_per_chunk"), arg[int64](t, c, "alignment"))
		var ret struct {
			Manager         string `json:"manager"`
			NumChunks       int    `json:"num_chunks"`
			KVBytesPerChunk int64  `json:"kv_bytes_per_chunk"`
		}
		if err := json.Unmarshal(c.Ret, &ret); err != nil {
			t.Fatal(err)
		}
		if got != ret.NumChunks {
			t.Fatalf("spec call %d (%s): the port sizes %d chunks, vLLM %d", i, args(c), got, ret.NumChunks)
		}
		bytes := ChunkBytes(arg[int64](t, c, "worker_kv_bytes_per_block"), copies, arg[int](t, c, "blocks_per_chunk"),
			arg[int64](t, c, "alignment"))
		if bytes != ret.KVBytesPerChunk {
			t.Fatalf("spec call %d (%s): the port gives a chunk %d bytes, vLLM %d", i, args(c), bytes, ret.KVBytesPerChunk)
		}
		info := ConfigInfo(got, arg[int](t, c, "blocks_per_chunk"), bytes, arg[int](t, c, "max_model_len"),
			arg[[]OffloadGroup](t, c, "groups"))
		// The port runs both registered specs as its CPU tier (Check), TieringOffloadingSpec only with
		// no secondary tiers, over the LRU policy.
		if err := Check(Options{SpecName: spec, SecondaryTiers: arg[int](t, c, "secondary_tiers"),
			EvictionPolicy: arg[string](t, c, "eviction_policy")}); err != nil {
			t.Fatalf("spec call %d: vLLM ran a spec the port refuses: %v", i, err)
		}
		want := map[string]string{"CPUOffloadingSpec": "CPUOffloadingManager", "TieringOffloadingSpec": "TieringOffloadingManager"}[spec]
		if ret.Manager != want {
			t.Fatalf("spec call %d: %s built a %s, want %s", i, spec, ret.Manager, want)
		}
		built = &builtTier{numChunks: got, info: []map[string]any{info}}
	}
	return built
}

// cpuStatNames are the CPU tier's get_stats metrics (vllm/v1/kv_offload/cpu/common.py:12-26@3b3ffc97).
const (
	statUsage     = "vllm:kv_offload_cpu_cache_usage_perc"
	statWrite     = "vllm:kv_offload_cpu_cache_write_usage_perc"
	statRead      = "vllm:kv_offload_cpu_cache_read_usage_perc"
	statRetained  = "vllm:kv_offload_cpu_cache_retained_perc"
	statResident  = "vllm:kv_offload_cpu_cache_resident_perc"
	statAlloc     = "vllm:kv_offload_cpu_allocation_size"
	statEvictions = "vllm:kv_offload_cpu_chunk_evictions"
	statLifetime  = "vllm:kv_offload_cpu_chunk_lifetime_seconds"
	statIdle      = "vllm:kv_offload_cpu_chunk_idle_before_evict_seconds"
	statFirst     = "vllm:kv_offload_cpu_chunk_time_to_first_demand_seconds"
)

// fid5Contexts are the ReqContexts of a trace, by the name the trace gives each, with the request id
// each was recorded with and the token positions its calls read.
type fid5Contexts map[string]*reqAccess

func (cs fid5Contexts) get(t *testing.T, c fid5Call) *reqAccess {
	t.Helper()
	name := arg[string](t, c, "ctx")
	if cs[name] == nil {
		cs[name] = newReqAccess(arg[string](t, c, "req"))
	}
	a := cs[name]
	if raw, ok := c.Args["positions"]; ok {
		var pos map[string]int
		if err := json.Unmarshal(raw, &pos); err != nil {
			t.Fatal(err)
		}
		for h, p := range pos {
			a.positions[key(t, h)] = p
		}
	}
	return a
}

func replayManager(t *testing.T, built builtTier, calls []fid5Call) {
	m := newCPUManager(built.numChunks)
	ctxs := fid5Contexts{}
	for i, c := range calls {
		switch c.M {
		case "on_new_request":
			same(t, i, c, map[string]string{"policy": m.onNewRequest(ctxs.get(t, c))})
		case "lookup":
			same(t, i, c, [...]string{"MISS", "HIT", "HIT_PENDING"}[m.lookup(key(t, arg[string](t, c, "key")))])
		case "commit_hits":
			ks := keys(t, arg[[]string](t, c, "keys"))
			src, ok := m.commitHits(ks)
			if !ok {
				same(t, i, c, nil)
				break
			}
			got := map[string]string{}
			for _, k := range ks {
				got[hex.EncodeToString([]byte(k))] = src
			}
			same(t, i, c, got)
		case "prepare_load":
			same(t, i, c, m.prepareLoad(keys(t, arg[[]string](t, c, "keys")), ctxs.get(t, c), true))
		case "prepare_store":
			if tr := arg[string](t, c, "trigger"); tr != "ON_COMPUTE" {
				t.Fatalf("call %d: prepare_store with trigger %s is not replayed", i, tr)
			}
			out, ok := m.prepareStore(keys(t, arg[[]string](t, c, "keys")), ctxs.get(t, c), true)
			if !ok {
				same(t, i, c, nil)
				break
			}
			same(t, i, c, map[string]any{"keys_to_store": hexes(out.stored), "ids": append([]int{}, out.chunkIDs...),
				"evicted": hexes(out.evicted), "retry": hexes(out.retry)})
		case "on_step_end":
			var ts []struct {
				Ctx     string   `json:"ctx"`
				Req     string   `json:"req"`
				Keys    []string `json:"keys"`
				Success bool     `json:"success"`
				Trigger *string  `json:"trigger"`
			}
			if err := json.Unmarshal(c.Args["transfers"], &ts); err != nil {
				t.Fatal(err)
			}
			var in []transfer
			for _, x := range ts {
				in = append(in, transfer{keys: keys(t, x.Keys), store: x.Trigger != nil, success: x.Success})
			}
			compareStepEnd(t, i, c, m.onStepEnd(in))
		case "on_request_finished":
			m.requestFinished(ctxs.get(t, c))
			same(t, i, c, nil)
		case "on_schedule_end":
			// CPUOffloadingManager.on_schedule_end sweeps expired leases (none here) and answers False
			// (cpu/manager.py:608-611@3b3ffc97); the trace records its repr.
			same(t, i, c, "False")
		case "on_reset_flushed", "on_workers_ready", "shutdown":
			// OffloadingManager's defaults, which the CPU manager keeps: nothing to do
			// (vllm/v1/kv_offload/base.py@3b3ffc97).
			same(t, i, c, nil)
		case "reset_cache":
			m.resetCache()
			same(t, i, c, nil)
		case "config_info":
			same(t, i, c, built.info)
		default:
			t.Fatalf("call %d: OffloadingManager.%s is not replayed", i, c.M)
		}
	}
}

// compareStepEnd checks on_step_end's StepResult: no events (the port's CPU tier publishes none),
// not pending, and the stats.
func compareStepEnd(t *testing.T, i int, c fid5Call, st cpuStats) {
	t.Helper()
	var ret struct {
		Events  []any                     `json:"events"`
		Pending bool                      `json:"pending"`
		Stats   map[string]map[string]any `json:"stats"`
	}
	if err := json.Unmarshal(c.Ret, &ret); err != nil {
		t.Fatalf("call %d on_step_end: %v", i, err)
	}
	if len(ret.Events) != 0 || ret.Pending {
		t.Fatalf("call %d on_step_end: vLLM answers %s; the port publishes no events and is never pending", i, c.Ret)
	}
	want := map[string]map[string]any{statUsage: {"()": st.usage}, statWrite: {"()": st.write}, statRead: {"()": st.read},
		statRetained: {"()": st.retained}, statResident: {"()": st.resident}}
	if len(st.allocations) > 0 {
		var sizes []any
		for _, a := range st.allocations {
			sizes = append(sizes, float64(a))
		}
		want[statAlloc] = map[string]any{"()": sizes}
	}
	ev := map[string]any{}
	if st.chunks.evictionsUnused > 0 {
		ev["('false',)"] = float64(st.chunks.evictionsUnused)
	}
	if st.chunks.evictionsUsed > 0 {
		ev["('true',)"] = float64(st.chunks.evictionsUsed)
	}
	if len(ev) > 0 {
		want[statEvictions] = ev
	}
	for name, n := range map[string]int{statLifetime: st.chunks.lifetime, statIdle: st.chunks.idleBeforeEvict,
		statFirst: st.chunks.toFirst} {
		if n > 0 {
			want[name] = map[string]any{"()": map[string]any{"observations": float64(n)}}
		}
	}
	if !reflect.DeepEqual(ret.Stats, want) {
		g, _ := json.Marshal(want)
		t.Fatalf("call %d on_step_end stats: the port reports %s, vLLM %s", i, g, c.Ret)
	}
}

func replayPolicy(t *testing.T, tr fid5Trace) {
	calls := tr.Policy
	// A policy-alone trace names its policy; the manager's own policy calls (no policy_kind) are the
	// LRU the CPU manager runs. newARC needs the cache capacity the trace records; newLRU needs none.
	var p policy
	if tr.PolicyKind == "arc" {
		p = newARC(tr.PolicyCapacity)
	} else {
		p = newLRU()
	}
	ctxs := fid5Contexts{}
	for i, c := range calls {
		switch c.M {
		case "insert":
			ch := arg[struct {
				ID  int `json:"id"`
				Ref int `json:"ref"`
			}](t, c, "chunk")
			// The storing request ranks a key it positions (lru.py:207-219@3b3ffc97).
			p.insert(key(t, arg[string](t, c, "key")), &chunk{refCnt: ch.Ref, id: ch.ID}, ctxs.get(t, c))
			same(t, i, c, nil)
		case "on_request_access":
			p.onRequestAccess(keys(t, arg[[]string](t, c, "keys")), ctxs.get(t, c))
			same(t, i, c, nil)
		case "on_store_miss":
			// A no-op for the LRU policy (cpu/policies/base.py:92-100@3b3ffc97); ARC adapts its T1
			// target on a B1/B2 ghost hit. Either way the call returns nothing.
			p.onStoreMiss(keys(t, arg[[]string](t, c, "keys")), ctxs.get(t, c))
			same(t, i, c, nil)
		case "get":
			// The chunk's ref_cnt is the manager's to change, outside the policy; its slot is the
			// policy's answer.
			var want *struct {
				ID int `json:"id"`
			}
			if err := json.Unmarshal(c.Ret, &want); err != nil {
				t.Fatal(err)
			}
			got := p.get(key(t, arg[string](t, c, "key")))
			if (got == nil) != (want == nil) || (got != nil && got.id != want.ID) {
				t.Fatalf("call %d get(%s): the port answers %v, vLLM %s", i, args(c), got, c.Ret)
			}
		case "remove":
			p.remove(key(t, arg[string](t, c, "key")))
			same(t, i, c, nil)
		case "clear":
			p.clear()
			same(t, i, c, nil)
		case "mark_evictable":
			p.markEvictable(key(t, arg[string](t, c, "key")))
			same(t, i, c, nil)
		case "mark_non_evictable":
			p.markNonEvictable(key(t, arg[string](t, c, "key")))
			same(t, i, c, nil)
		case "on_retention_changed":
			p.onRetentionChanged(key(t, arg[string](t, c, "key")), arg[bool](t, c, "retained"))
			same(t, i, c, nil)
		case "on_request_finished":
			var groups [][]Key
			for _, g := range arg[[][]string](t, c, "groups") {
				groups = append(groups, keys(t, g))
			}
			// ARC traces record the insertion-only and reused sets (the recency-vs-frequency split);
			// the LRU policy's traces omit them and ignore them.
			var insOnly, reused map[Key]bool
			if raw, ok := c.Args["insertion_only"]; ok {
				insOnly = parseKeySet(t, raw)
			}
			if raw, ok := c.Args["reused"]; ok {
				reused = parseKeySet(t, raw)
			}
			p.onRequestFinished(groups, insOnly, reused, ctxs.get(t, c))
			same(t, i, c, nil)
		case "evict":
			prot := map[Key]bool{}
			for _, k := range keys(t, arg[[]string](t, c, "protected")) {
				prot[k] = true
			}
			out := p.evict(arg[int](t, c, "n"), prot)
			if out == nil {
				same(t, i, c, nil)
				break
			}
			got := []map[string]any{}
			for _, e := range out {
				got = append(got, map[string]any{"key": hex.EncodeToString([]byte(e.key)), "id": e.chunk.id})
			}
			same(t, i, c, got)
		default:
			t.Fatalf("call %d: CachePolicy.%s is not replayed", i, c.M)
		}
	}
}
