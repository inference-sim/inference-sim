// Original to blis-sglang.

package lower

import (
	"fmt"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// SGLang c4af57ff serves MiniMax-M3 (MiniMaxM3SparseForConditionalGeneration) in bf16 and MXFP8 on the H200
// and the B200 (the oracle's cases minimaxm3-*); BLIS refused the architecture. Each checkpoint now resolves to
// what SGLang resolves (FA3 on Hopper, FA4 on SM100, page size 128; Triton experts for bf16, DeepGEMM for MXFP8
// on SM100 and FlashInfer's TRT-LLM runner on Hopper) and lowers with SGLang's own top-k selecting the experts.
func TestMiniMaxM3LowersUnderTheBackendsSGLangResolves(t *testing.T) {
	for _, tc := range []struct {
		model, chip, attention, runner string
		experts                        plan.KernelImpl
	}{
		{"minimax-m3", "h200", "fa3", "triton", plan.ExpertsTriton},
		{"minimax-m3", "b200", "fa4", "triton", plan.ExpertsTriton},
		{"minimax-m3-mxfp8", "h200", "fa3", "flashinfer_trtllm", plan.KernelImpl{}},
		{"minimax-m3-mxfp8", "b200", "fa4", "deep_gemm", plan.KernelImpl{Library: "deep_gemm"}},
	} {
		in := PoolInput{Deployment: pool(t, 8, "mem_fraction_static: 0.85\ndisable_radix_cache: true\n"),
			Model: catalogGraph(t, tc.model), Chip: chipFile(t, tc.chip)}
		res, err := Resolve(in)
		if err != nil {
			t.Fatalf("%s on %s: %v", tc.model, tc.chip, err)
		}
		a := res.Args
		if a.AttentionBackend == nil || *a.AttentionBackend != tc.attention || a.PageSize == nil || *a.PageSize != 128 || a.MoeRunnerBackend != tc.runner {
			// Pointers print as addresses; state the values.
			attention, page := "<unset>", "<unset>"
			if a.AttentionBackend != nil {
				attention = *a.AttentionBackend
			}
			if a.PageSize != nil {
				page = fmt.Sprint(*a.PageSize)
			}
			t.Errorf("%s on %s: attention %s page %s runner %q, SGLang resolves %s, 128, %s", tc.model, tc.chip, attention, page, a.MoeRunnerBackend, tc.attention, tc.runner)
		}
		low, err := Pool(in)
		if err != nil {
			t.Fatalf("%s on %s: %v", tc.model, tc.chip, err)
		}
		if low.Plan.MoE.Experts != tc.experts || low.Plan.MoE.Routing != plan.RoutingSeparate {
			t.Errorf("%s on %s: experts %+v routing %q, want %+v with SGLang's own top-k", tc.model, tc.chip, low.Plan.MoE.Experts, low.Plan.MoE.Routing, tc.experts)
		}
	}
}
