// Original to blis-sglang.

package lower

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// SGLang serves Mixtral (MixtralForCausalLM), Qwen3 MoE (Qwen3MoeForCausalLM) and dense Qwen3.5
// (Qwen3_5ForConditionalGeneration); each was refused as "architecture not lowered" before. Their
// resolution is the oracle's (config TestResolveAgainstSGLang, cases mixtral-*, qwen3moe-*, qwen35dense-*):
// the TRT-LLM MHA backend on 64-token pages on a Blackwell part and FlashAttention 3 on 1-token pages on a
// Hopper one; bf16 experts on SGLang's Triton fused MoE where the runner stays auto (Mixtral everywhere,
// Qwen3 MoE on SM90), and FlashInfer's TRT-LLM MoE with the expert selection inside the kernel where the
// Qwen3 family override picks it (Qwen3 MoE on SM100).
func TestMixtralAndQwen3MoELowerAsSGLangResolvesThem(t *testing.T) {
	for _, tc := range []struct {
		model, chip, attention, runner string
		page, tp                       int
		ep                             bool
		experts                        plan.KernelImpl
		routing                        plan.MoERouting
	}{
		{"mixtral-8x7b-v0.1", "b200", "trtllm_mha", "auto", 64, 2, false, plan.ExpertsTriton, plan.RoutingSeparate},
		{"mixtral-8x7b-v0.1", "h200", "fa3", "auto", 1, 2, true, plan.ExpertsTriton, plan.RoutingSeparate},
		{"qwen3-30b-a3b", "h200", "fa3", "auto", 1, 2, true, plan.ExpertsTriton, plan.RoutingSeparate},
		{"qwen3-30b-a3b", "b200", "trtllm_mha", "flashinfer_trtllm", 64, 2, true, plan.KernelImpl{}, plan.RoutingFused},
		{"qwen3-30b-a3b", "b200", "trtllm_mha", "flashinfer_trtllm", 64, 1, false, plan.KernelImpl{}, plan.RoutingFused},
	} {
		name := tc.model + "/" + tc.chip
		d := pool(t, tc.tp, "context_length: 32768\nmem_fraction_static: 0.85\n")
		d.Pools[0].Parallel.EnableExpertParallel = tc.ep
		in := PoolInput{Deployment: d, Model: catalogGraph(t, tc.model), Chip: chipFile(t, tc.chip)}
		res, err := Resolve(in)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		a := res.Args
		wantEP := 1
		if tc.ep {
			wantEP = tc.tp
		}
		if a.TpSize != tc.tp || a.EpSize != wantEP {
			t.Errorf("%s: tp_size %d ep_size %d; want %d, %d", name, a.TpSize, a.EpSize, tc.tp, wantEP)
		}
		if *a.AttentionBackend != tc.attention || int(*a.PageSize) != tc.page || a.MoeRunnerBackend != tc.runner {
			t.Errorf("%s: attention %q page %d runner %q; want %q, %d, %q", name, *a.AttentionBackend, *a.PageSize,
				a.MoeRunnerBackend, tc.attention, tc.page, tc.runner)
		}
		low, err := Pool(in)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if low.Plan.MoE.Experts != tc.experts || low.Plan.MoE.Routing != tc.routing {
			t.Errorf("%s: experts %+v routing %q; want %+v %q", name, low.Plan.MoE.Experts, low.Plan.MoE.Routing, tc.experts, tc.routing)
		}
		if tc.ep && low.Plan.Collectives.MoEGroupWidth != tc.tp {
			t.Errorf("%s: MoE group width %d, want the %d expert-parallel ranks", name, low.Plan.Collectives.MoEGroupWidth, tc.tp)
		}
		// SGLang's Triton experts on bf16 weights are priced by the bf16 ramp, which the pool names.
		if tc.experts == plan.ExpertsTriton {
			var reason string
			for _, n := range low.Notes {
				if n.Name == "moe_runner_backend" {
					reason = n.Reason
				}
			}
			if !strings.Contains(reason, "bf16") {
				t.Errorf("%s: moe_runner_backend substitution %q does not name the bf16 pricing", name, reason)
			}
		}
	}
}

// Dense Qwen3.5 (qwen3.8-27b) lowers: its Gated DeltaNet output is reduced over the tensor-parallel group
// at the stage boundary (Qwen3_5LinearDecoderLayer, models/qwen3_5.py:1149-1150, 1210@c4af57ff), as the MoE
// sibling's is, and it runs no routed experts.
func TestDenseQwen35Lowers(t *testing.T) {
	for _, chip := range []string{"b200", "h200"} {
		for _, tp := range []int{1, 2} {
			d := pool(t, tp, "context_length: 32768\nmem_fraction_static: 0.85\n")
			low, err := Pool(PoolInput{Deployment: d, Model: catalogGraph(t, "qwen3.8-27b"), Chip: chipFile(t, chip)})
			if err != nil {
				t.Fatalf("%s tp %d: %v", chip, tp, err)
			}
			if low.Plan.MoE.Experts != (plan.KernelImpl{}) {
				t.Errorf("%s tp %d: a dense model names an experts kernel %+v", chip, tp, low.Plan.MoE.Experts)
			}
		}
	}
}
