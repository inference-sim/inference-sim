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
