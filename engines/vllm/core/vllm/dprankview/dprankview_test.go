// Original to this repository: H1 of the DP external load-balancing RFC (inference-sim#2699).

package dprankview_test

import (
	"strings"
	"testing"

	vllm "github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm/dprankview"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"gopkg.in/yaml.v3"
)

// externalGroup builds a 4-rank vLLM data-parallel group under external load balancing through the
// public Factory, so this external test does not reach the vllm package's internal helpers.
func externalGroup(t *testing.T) *vllm.DPGroup {
	t.Helper()
	return externalGroupWith(t, "")
}

func externalGroupWith(t *testing.T, extra string) *vllm.DPGroup {
	t.Helper()
	cfg := "block_size: 4\nmax_num_seqs: 4\nmax_num_batched_tokens: 32\nmax_model_len: 256\nnum_gpu_blocks: 80\n" +
		"async_scheduling: false\npipeline_parallel_size: 1\ndata_parallel_size: 4\n" +
		"enable_prefix_caching: true\ndata_parallel_external_lb: true\n" + extra
	var n yaml.Node
	if err := yaml.Unmarshal([]byte(cfg), &n); err != nil {
		t.Fatal(err)
	}
	s := engine.Spec{Kind: vllm.Kind, UpstreamVersion: vllm.Version, Config: *n.Content[0]}
	e, err := vllm.Factory{Pricer: func(engine.Spec) (vllm.Pricer, error) { return vllm.FixedPricer(100), nil }}.New(s)
	if err != nil {
		t.Fatal(err)
	}
	g, ok := e.(*vllm.DPGroup)
	if !ok {
		t.Fatalf("engine is %T, want *vllm.DPGroup", e)
	}
	return g
}

func mkreq(id string, prompt int) engine.Request {
	r := engine.Request{ID: id, Prompt: make([]int32, prompt), Output: make([]int32, 2)}
	for i := range r.Prompt {
		r.Prompt[i] = int32(1000 + i)
	}
	for i := range r.Output {
		r.Output[i] = int32(9000 + i)
	}
	return r
}

// NewEndpointViews gives one engine per endpoint; Add routes to that endpoint's rank; only the
// leader (rank 0) steps the group, a member view schedules an empty batch; and each view's Snapshot
// reports only its own rank. This is the per-endpoint engine the host registers for external
// balancing.
func TestEndpointViewsArePerRankAndOnlyTheLeaderSteps(t *testing.T) {
	g := externalGroup(t)
	views := dprankview.NewEndpointViews(g)
	if len(views) != 4 {
		t.Fatalf("got %d views, want 4 (one per endpoint)", len(views))
	}

	// Work on endpoint 2 only.
	const held = 2
	if err := views[held].Add(mkreq("only-on-2", 40), 0); err != nil {
		t.Fatal(err)
	}

	// A member view schedules nothing of its own: the leader steps the group.
	if b, err := views[1].Schedule(0); err != nil || !b.Empty() {
		t.Errorf("member view (endpoint 1) scheduled %d reqs (err %v); a member must return an empty batch", len(b.Reqs), err)
	}

	// The leader view (endpoint 0) steps the whole group, so the request on rank 2 runs.
	b, err := views[0].Schedule(0)
	if err != nil {
		t.Fatal(err)
	}
	if b.Empty() {
		t.Fatal("the leader view scheduled nothing though rank 2 has work; the leader must step the group")
	}

	// Each view reports only its own rank: rank 2 has the request, the others are idle.
	for e, v := range views {
		st := v.(interface{ Snapshot() engine.State }).Snapshot()
		busy := st.Running + st.Waiting
		if e == held && busy == 0 {
			t.Errorf("endpoint %d holds the request but its snapshot is idle (running %d waiting %d)", e, st.Running, st.Waiting)
		}
		if e != held && busy != 0 {
			t.Errorf("endpoint %d served no request but its snapshot shows running %d waiting %d; a view must report only its own rank", e, st.Running, st.Waiting)
		}
	}
}

// The long prompt has a lookup but no first output yet. Each endpoint must read its
// own published samples, while the group sees the sum over ranks for each source.
func TestPublishedCounterMatchesRankAndGroupMetrics(t *testing.T) {
	g := externalGroup(t)
	views := dprankview.NewEndpointViews(g)
	if err := views[1].Add(mkreq("short", 16), 0); err != nil {
		t.Fatal(err)
	}
	if err := views[2].Add(mkreq("long", 40), 0); err != nil {
		t.Fatal(err)
	}
	b, err := g.Schedule(0)
	if err != nil {
		t.Fatal(err)
	}
	end := g.StepTime(b)
	if _, err := g.Complete(b.ID, engine.Outcome{}, end); err != nil {
		t.Fatal(err)
	}
	for i, e := range append(views, g) {
		q, ok := e.(interface{ PublishedCounter(string, string) float64 })
		if !ok {
			t.Fatalf("%T does not expose published counters", e)
		}
		m := e.Metrics(end)
		for _, c := range []struct {
			family, source string
			total          float64
		}{
			{"vllm:prefix_cache_queries", "", 56},
			{"vllm:prompt_tokens_by_source", "local_compute", 16},
			{"vllm:prompt_tokens_by_source", "local_cache_hit", 0},
		} {
			f, _ := m.Family(c.family)
			var want float64
			for _, s := range f.Samples {
				if s.Labels["source"] == c.source {
					want += s.Value
				}
			}
			if i == len(views) && want != c.total {
				t.Fatalf("group %s/%s = %v, want %v", c.family, c.source, want, c.total)
			}
			if got := q.PublishedCounter(c.family, c.source); got != want {
				t.Errorf("endpoint %d %s/%s = %v, Metrics publishes %v", i, c.family, c.source, got, want)
			}
		}
	}
}

// p2pGroup is externalGroup with a CPU tier and a p2p tier on every rank, the base port 5750.
func p2pGroup(t *testing.T) *vllm.DPGroup {
	t.Helper()
	cfg := "block_size: 16\nmax_num_seqs: 4\nmax_num_batched_tokens: 64\nmax_model_len: 256\nnum_gpu_blocks: 80\n" +
		"async_scheduling: false\npipeline_parallel_size: 1\ndata_parallel_size: 2\n" +
		"enable_prefix_caching: true\ndata_parallel_external_lb: true\n" +
		"placement: {hardware: H100, tensor: 1, ranks_per_node: 8, nodes: 1}\n" +
		"kv_offload: {connector: OffloadingConnector, spec: TieringOffloadingSpec, cpu_bytes: 819200, bytes_per_block: 4096, " +
		"secondary_tiers: [{type: p2p, port: 5750}]}\n"
	var n yaml.Node
	if err := yaml.Unmarshal([]byte(cfg), &n); err != nil {
		t.Fatal(err)
	}
	s := engine.Spec{Kind: vllm.Kind, UpstreamVersion: vllm.Version, Config: *n.Content[0]}
	e, err := vllm.Factory{Pricer: func(engine.Spec) (vllm.Pricer, error) { return vllm.FixedPricer(100), nil }}.New(s)
	if err != nil {
		t.Fatal(err)
	}
	return e.(*vllm.DPGroup)
}

// Under external balancing each rank is its own instance, so its view is a peer of its own
// (inference-sim#2926): it answers at its rank's address alone, and a host's SetPeerAddr moves that
// rank alone.
func TestEachViewAnswersAtItsRanksPeerAddress(t *testing.T) {
	views := dprankview.NewEndpointViews(p2pGroup(t))
	for k, want := range []string{"localhost:5750", "localhost:5751"} {
		p, ok := views[k].(engine.Peered)
		if !ok {
			t.Fatalf("view %d is not an engine.Peered", k)
		}
		if got := p.PeerAddr(); got != want {
			t.Errorf("view %d answers at %q, want rank %d's %q", k, got, k, want)
		}
		if _, multi := views[k].(engine.PeerAddressed); multi {
			t.Errorf("view %d answers at several addresses; it is one rank", k)
		}
	}
	set, ok := views[1].(interface{ SetPeerAddr(string) error })
	if !ok {
		t.Fatal("a view takes no address from its host")
	}
	if err := set.SetPeerAddr("node-1:7000"); err != nil {
		t.Fatal(err)
	}
	if a, b := views[0].(engine.Peered).PeerAddr(), views[1].(engine.Peered).PeerAddr(); a != "localhost:5750" || b != "node-1:7000" {
		t.Errorf("after view 1's SetPeerAddr the views answer at %q and %q, want localhost:5750 and node-1:7000", a, b)
	}
	m := engine.PeerMessage{From: "x:1", To: "localhost:5750", Seq: 1, Bytes: 2, Payload: []byte("{}")}
	if err := views[1].(engine.Peered).Deliver(m, 10); err == nil {
		t.Error("view 1 took a message addressed to rank 0")
	}
}

// TestEndpointViewsExposeTieringMetricsPerRank (#2621, review C): each per-rank endpoint view exposes
// its rank's tiering-manager series through OffloadTieringMetrics, forwarding to the group's
// RankOffloadTieringMetrics, so EngineMetricsAt serves each rank's kv_offload_tiering_* under data
// parallelism (with the rank's engine label) rather than none.
func TestEndpointViewsExposeTieringMetricsPerRank(t *testing.T) {
	g := p2pGroup(t)
	views := dprankview.NewEndpointViews(g)
	for r, v := range views {
		q, ok := v.(interface {
			OffloadTieringMetrics() []engine.Family
		})
		if !ok {
			t.Fatalf("endpoint view %d exposes no OffloadTieringMetrics; a DP endpoint must serve its rank's tiering series", r)
		}
		if got, want := len(q.OffloadTieringMetrics()), len(g.RankOffloadTieringMetrics(r)); got != want {
			t.Errorf("endpoint view %d OffloadTieringMetrics has %d families, its rank has %d: the view must forward its own rank's series", r, got, want)
		}
	}
}

func TestLoRAActivityStaysOnItsEndpoint(t *testing.T) {
	views := dprankview.NewEndpointViews(externalGroupWith(t, "max_loras: 1\nmax_cpu_loras: 8\n"))
	for i, name := range []string{"a", "b"} {
		r := mkreq(name, 16)
		r.Adapter = name
		if err := views[i].Add(r, 0); err != nil {
			t.Fatal(err)
		}
	}
	b, err := views[0].Schedule(0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := views[0].Complete(b.ID, engine.Outcome{}, 100); err != nil {
		t.Fatal(err)
	}
	for i, want := range []string{"a", "b", "", ""} {
		q, ok := views[i].(interface {
			AdapterBatchLimit() int
			PublishedLoRA() (string, int64, bool)
		})
		if !ok || q.AdapterBatchLimit() != 1 {
			t.Fatalf("rank %d: missing or wrong batch limit", i)
		}
		if names, at, ok := q.PublishedLoRA(); names != want || (want != "" && (!ok || at != 100)) {
			t.Errorf("rank %d: got %q at %d, published=%v, want %q", i, names, at, ok, want)
		}
	}
}

func TestExternalLoRAWithTwoAPIServers(t *testing.T) {
	g := externalGroupWith(t, "max_loras: 1\n")
	if err := g.SetFrontend(vllm.Frontend{APIServerCount: 2}); err != nil {
		t.Fatal(err)
	}
	views := dprankview.NewEndpointViews(g)
	r := mkreq("r", 16)
	r.Adapter = "a"
	if err := views[1].Add(r, 0); err != nil {
		t.Fatal(err)
	}
	b, err := views[0].Schedule(0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := views[0].Complete(b.ID, engine.Outcome{}, 100); err != nil {
		t.Fatal(err)
	}
	v := views[1].(interface {
		AdapterBatchLimit() int
		PublishedLoRA() (string, int64, bool)
		Assumptions() []string
	})
	if v.AdapterBatchLimit() != 0 {
		t.Error("unexpected LoRA gauge on an external endpoint with two API servers")
	}
	if names, _, ok := v.PublishedLoRA(); ok {
		t.Errorf("two API servers reported %q", names)
	}
	if !strings.Contains(strings.Join(v.Assumptions(), " "), "vllm:lora_requests_info") {
		t.Error("missing multiprocess LoRA assumption")
	}
}
