// Original to blis-sglang.

package lower

import (
	"strings"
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
		page, tp, dp    int
	}{
		// TP8+EP8 and TP8+DP8+EP8+DPAttn, the two nightly launches (oracle cases minimaxm25-<chip>-tp8-ep8 and
		// minimaxm25-<chip>-tp8-ep8-dp8-attn). A deployment states the DP-attention launch as tp 1, dp 8.
		{"b200", "trtllm_mha", 64, 8, 1}, {"h200", "fa3", 1, 8, 1},
		{"b200", "trtllm_mha", 64, 1, 8}, {"h200", "fa3", 1, 1, 8},
	} {
		d := pool(t, tc.tp, "context_length: 32768\nmem_fraction_static: 0.85\n")
		d.Pools[0].Parallel.EnableExpertParallel, d.Pools[0].Parallel.DP = true, tc.dp
		in := PoolInput{Deployment: d, Model: catalogGraph(t, "minimax-m2.5"), Chip: chipFile(t, tc.chip)}
		res, err := Resolve(in)
		if err != nil {
			t.Fatalf("%s: %v", tc.chip, err)
		}
		a := res.Args
		if a.TpSize != 8 || a.EpSize != 8 || a.AttnDpSize != tc.dp || a.DpSize != 1 {
			t.Errorf("%s dp %d: tp_size %d ep_size %d attn_dp_size %d dp_size %d; want 8, 8, %d, 1",
				tc.chip, tc.dp, a.TpSize, a.EpSize, a.AttnDpSize, a.DpSize, tc.dp)
		}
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
		if c := low.Plan.Collectives; c.MoEGroupWidth != 8 {
			t.Errorf("%s dp %d: MoE group width %d, want the 8 expert-parallel ranks", tc.chip, tc.dp, c.MoEGroupWidth)
		}
		// Neither the attention backend nor SGLang's Triton experts is what the substrate prices: the
		// pool names both substitutions, so the Result does.
		named := map[string]string{}
		for _, n := range low.Notes {
			named[n.Name] = n.Value
		}
		if named["attention_backend"] != tc.attention || named["moe_runner_backend"] != "auto" {
			t.Errorf("%s dp %d: substitutions named %v; want attention_backend %q and moe_runner_backend auto",
				tc.chip, tc.dp, named, tc.attention)
		}
	}
}

// The ModelOpt FP4 checkpoint of the same architecture (minimax-m2.5-nvfp4) is not lowered: SGLang runs its
// experts on the routed FlashInfer TRT-LLM kernel on SM100 (model_overrides/minimax_m2.py:23-28), so the
// lowering refuses it by that cause, not as unquantized experts on an unlowered runner.
func TestMiniMaxM2ModelOptCheckpointIsRefusedByItsCause(t *testing.T) {
	d := pool(t, 8, "context_length: 32768\nmem_fraction_static: 0.85\n")
	d.Pools[0].Parallel.EnableExpertParallel = true
	_, err := Pool(PoolInput{Deployment: d, Model: catalogGraph(t, "minimax-m2.5-nvfp4"), Chip: chipFile(t, "b200")})
	if err == nil || !strings.Contains(err.Error(), "ModelOpt FP4 checkpoint of MiniMaxM2ForCausalLM") {
		t.Fatalf("got %v; want the ModelOpt FP4 refusal", err)
	}
}
