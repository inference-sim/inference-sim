package vllm

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"gopkg.in/yaml.v3"
)

// dpFSGroup builds a dp-2 vLLM group under external load balancing whose ranks each run a
// TieringOffloadingSpec fs tier, placed at prefillerAt.
func dpFSGroup(t *testing.T) *DPGroup {
	t.Helper()
	cfg := "block_size: 16\nmax_num_seqs: 4\nmax_num_batched_tokens: 64\nmax_model_len: 512\nnum_gpu_blocks: 64\n" +
		"async_scheduling: false\npipeline_parallel_size: 1\ndata_parallel_size: 2\n" +
		"enable_prefix_caching: true\ndata_parallel_external_lb: true\n" +
		"placement: {hardware: H100, tensor: 1, ranks_per_node: 8, nodes: 1}\n" + fsTier
	var n yaml.Node
	if err := yaml.Unmarshal([]byte(cfg), &n); err != nil {
		t.Fatal(err)
	}
	s := engine.Spec{Kind: Kind, UpstreamVersion: Version, Config: *n.Content[0]}
	e, err := Factory{Pricer: func(engine.Spec) (Pricer, error) { return FixedPricer(100), nil }}.New(s)
	if err != nil {
		t.Fatal(err)
	}
	g := e.(*DPGroup)
	if err := g.PlaceAt(prefillerAt); err != nil {
		t.Fatal(err)
	}
	return g
}

// TestDPRankOffloadTieringMetricsArePerRank (#2621, review C): under data parallelism each rank runs
// its own tiering manager, so the group exposes each rank's own series through RankOffloadTieringMetrics
// (which the per-rank dprankview endpoint forwards and EngineMetricsAt serves, with the rank's engine
// label). A reader promoting a shared prefix on rank 1 makes rank 1's series non-trivial, while rank 0,
// which ran nothing, exposes its own (empty) series -- not rank 1's -- proving the series is per rank
// rather than absent under DP, the bug this fix closes.
func TestDPRankOffloadTieringMetricsArePerRank(t *testing.T) {
	g := dpFSGroup(t)
	files := sharedFiles{}

	// A writer populates the shared fs tier, then a reader on rank 1 promotes the shared prefix.
	w := mustEngine(t, fsTier)
	w.ShareTierStorage(files.storage)
	a := req("a", 96, 2)
	if err := w.Add(a, 0); err != nil {
		t.Fatal(err)
	}
	runOne(t, w, 5)

	g.ranks[1].e.ShareTierStorage(files.storage)
	b := req("b", 0, 2)
	b.Prompt = append(append([]int32(nil), a.Prompt...), 7, 8, 9, 10)
	if err := g.ranks[1].e.Add(b, 0); err != nil {
		t.Fatal(err)
	}
	runTiers(t, g.ranks[1].e, nil)

	// Rank 1's own series, exposed per rank, is non-trivial where it promoted the shared prefix.
	rank1 := tieringFamilyTotals(g.RankOffloadTieringMetrics(1))
	for _, name := range []string{
		"vllm:kv_offload_tiering_chunk_queries",
		"vllm:kv_offload_tiering_chunk_hits",
		"vllm:kv_offload_tiering_read_bytes",
	} {
		if v, ok := rank1[name]; !ok || v <= 0 {
			t.Errorf("rank 1 %s = %v (present %v); its promotion of the shared prefix should make it non-trivial", name, v, ok)
		}
	}
	// Rank 0 ran nothing: it exposes its own (empty) series, none of rank 1's activity.
	if fams := g.RankOffloadTieringMetrics(0); len(fams) != 0 {
		t.Errorf("rank 0 ran nothing but exposes %d tiering families; each rank must expose only its own series", len(fams))
	}
}
