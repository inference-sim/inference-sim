// Original to blis-sglang.

package lower

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// SGLang serves MiniMax-M2.5 (MiniMaxM2ForCausalLM); it lowered as "architecture not lowered" before.
// Its resolution is the oracle's (config TestResolveAgainstSGLang, cases minimaxm25-*): TF32 matmul for
// the gate, the TRT-LLM MHA backend on 64-token pages on a Blackwell part and FlashAttention 3 on 1-token
// pages on a Hopper one, and the Triton fused-MoE runner for its block-fp8 experts, whose top-k is a
// launch of SGLang's own.
func TestMiniMaxM2LowersAndResolvesAsSGLangDoes(t *testing.T) {
	for _, tc := range []struct {
		chip, attention string
		page            int
	}{{"b200", "trtllm_mha", 64}, {"h200", "fa3", 1}} {
		d := pool(t, 8, "context_length: 32768\nmem_fraction_static: 0.85\n")
		d.Pools[0].Parallel.EnableExpertParallel = true
		in := PoolInput{Deployment: d, Model: catalogGraph(t, "minimax-m2.5"), Chip: chipFile(t, tc.chip)}
		res, err := Resolve(in)
		if err != nil {
			t.Fatalf("%s: %v", tc.chip, err)
		}
		a := res.Args
		if *a.AttentionBackend != tc.attention || int(*a.PageSize) != tc.page || a.EnableTf32Matmul == nil || !*a.EnableTf32Matmul {
			t.Errorf("%s: attention %q page %d tf32 %v", tc.chip, *a.AttentionBackend, *a.PageSize, a.EnableTf32Matmul)
		}
		low, err := Pool(in)
		if err != nil {
			t.Fatalf("%s: %v", tc.chip, err)
		}
		if low.Plan.MoE.Experts != plan.ExpertsTriton || low.Plan.MoE.Routing != plan.RoutingSeparate {
			t.Errorf("%s: experts %+v routing %q", tc.chip, low.Plan.MoE.Experts, low.Plan.MoE.Routing)
		}
	}
}

// MiniMax-M2's per-layer QK RMSNorm normalizes the q and k shards over the whole projected width, so each
// layer all-reduces their sums of squares over the attention-TP group before scaling (models/minimax_m2.py
// MiniMaxM2RMSNormTP, attn_tp_all_reduce: lines 365, 465, 490 at c4af57ff; vLLM's MiniMaxText01RMSNormTP
// is the same), a third collective a layer beside the attention's and the experts'. The graph stated none,
// so a step was priced short of it: the nightly's MiniMax-M2.5 decode ran 40 to 50 percent above the price.
// At tensor-parallel width 8 the collective runs; at width 1 it does not.
func TestMiniMaxM2QKNormAllReducesItsVarianceAcrossTheAttentionGroup(t *testing.T) {
	g := catalogGraph(t, "minimax-m2.5")
	found := false
	for _, k := range g.LayerKinds {
		for _, n := range k.Nodes {
			found = found || (n.Op == "AllReduce" && n.Role == "qk_norm_var")
		}
	}
	if !found {
		t.Fatal("the graph states no QK-norm all-reduce")
	}
	runs := func(tp int) bool {
		d := pool(t, tp, "context_length: 32768\nmem_fraction_static: 0.85\n")
		low, err := Pool(PoolInput{Deployment: d, Model: g, Chip: chipFile(t, "b200")})
		if err != nil {
			t.Fatal(err)
		}
		for _, r := range low.Plan.Collectives.Runs {
			if r.Role == "qk_norm_var" {
				return r.Runs
			}
		}
		t.Fatal("the plan states no decision for the QK-norm all-reduce")
		return false
	}
	if !runs(8) || runs(1) {
		t.Errorf("the QK-norm all-reduce runs at tp 8: %v, at tp 1: %v; want true, false", runs(8), runs(1))
	}
}
