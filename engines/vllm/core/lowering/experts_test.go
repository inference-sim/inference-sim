package lowering

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
)

// vLLM runs 128-block FP8 routed experts on SM90 with Triton's fused experts at
// expert-parallel width 1 and FlashInfer's CUTLASS experts above it, unless moe_backend says
// otherwise (fused_moe/oracle/fp8.py:85-136, 288-312, 476-490@3b3ffc97). The plan states the kernel it
// runs, with the build kernel_impls.json lists for the part; on another part or weight format it
// states none.
func TestThePlanStatesTheExpertsKernelVLLMRuns(t *testing.T) {
	tp4 := "tp: 4, pp: 1, dp: 1"
	ep4 := "tp: 1, pp: 1, dp: 4, enable_expert_parallel: true"
	for _, c := range []struct {
		model, chip, parallel, stated string
		want                          plan.KernelImpl
	}{
		{"minimax-m2.5", "h200", tp4, "", plan.ExpertsTriton},
		{"minimax-m2.5", "h200", tp4, "auto", plan.ExpertsTriton},
		{"minimax-m2.5", "h200", ep4, "", plan.ExpertsFlashInferCutlass},
		{"minimax-m2.5", "h200", ep4, "triton", plan.ExpertsTriton},
		{"minimax-m2.5", "h100", tp4, "Flashinfer-Cutlass", plan.ExpertsFlashInferCutlass},
		{"minimax-m2.5", "h200", tp4, "deep_gemm", plan.KernelImpl{Library: "deep_gemm"}},
		{"minimax-m2.5", "b200", tp4, "triton", plan.KernelImpl{}},
		{"gpt-oss-120b", "h200", tp4, "", plan.KernelImpl{}},
		// MXFP4 experts of the DeepSeek-V4 family on a compute-capability-10 part: the first backend of
		// select_deepseek_v4_mxfp4_moe_backend's priority list that part supports (oracle/mxfp4.py:501-526@3b3ffc97,
		// mxfp4.py:895-972@3b3ffc97). Hopper runs Marlin or Humming there, gpt-oss its own method, and a stated
		// moe_backend names another kernel.
		{"deepseek-v4-pro", "b200", tp4, "", plan.ExpertsFlashInferTRTLLMMXFP4},
		{"deepseek-v4-pro", "b300", tp4, "flashinfer_trtllm", plan.ExpertsFlashInferTRTLLMMXFP4},
		{"deepseek-v4-pro", "b300", tp4, "marlin", plan.KernelImpl{Library: "marlin"}},
		// MiniMax-M3's MXFP8 experts on a Blackwell part with a stated backend the registry has no ramp for:
		// carried by name, so the Result says the routed term is priced by its weight format.
		{"minimax-m3-mxfp8", "b200", tp4, "marlin", plan.KernelImpl{Library: "marlin"}},
		{"minimax-m3-mxfp8", "b300", tp4, "deep_gemm", plan.KernelImpl{Library: "deep_gemm"}},
		{"minimax-m3-mxfp8", "b200", tp4, "", plan.KernelImpl{}},
		{"minimax-m3-mxfp8", "b200", tp4, "flashinfer_trtllm", plan.KernelImpl{}},
		{"minimax-m3-mxfp8", "h200", tp4, "marlin", plan.KernelImpl{}},
		{"deepseek-v4-pro", "h200", tp4, "", plan.KernelImpl{}},
		{"gpt-oss-120b", "b200", tp4, "", plan.KernelImpl{}},
	} {
		l, err := tryLower(t, where{c.model, c.chip, c.parallel}, vllmsettings.Settings{MoEBackend: c.stated})
		if err != nil {
			t.Errorf("%s %s %s moe_backend %q: %v", c.model, c.chip, c.parallel, c.stated, err)
			continue
		}
		got := l.Plan.MoE.Experts
		if got.Variant != c.want.Variant || (c.want.Library != "" && got.Library != c.want.Library) {
			t.Errorf("%s %s %s moe_backend %q: experts %+v, want %+v", c.model, c.chip, c.parallel, c.stated, got, c.want)
		}
		// A kernel the release's table lists is stated with its build, the key its coefficients
		// are bound to (VAL-8); the others name no build.
		if c.want == plan.ExpertsFlashInferTRTLLMMXFP4 {
			// kernel_impls.json lists no sm_100a MoE build, so the kernel is stated without one.
			if got != c.want {
				t.Errorf("%s %s moe_backend %q: experts %+v, want %+v", c.model, c.chip, c.stated, got, c.want)
			}
			continue
		}
		if listed := c.want.Variant != ""; listed != (got.CodeHash != "" && got.Toolkit != "") {
			t.Errorf("%s %s moe_backend %q: experts %+v, want a build stated: %t", c.model, c.chip, c.stated, got, listed)
		}
	}
}
