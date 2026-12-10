// Original to blis-vllm.

package lowering

import "github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

// smallKernelPasses is vLLM's count of the passes over the hidden state, per prefill token and decoder layer, that
// the small kernels of a layer make beyond the graph's own nodes (plan.PrefillSmallKernelPasses), from the
// architecture class and the checkpoint's quant_method, the two strings that decide which code path the layer takes.
//
// Qwen3_5MoeForConditionalGeneration at 3b3ffc97: the shared expert is not the fused branch on CUDA (that is AITER,
// ROCm only: model_executor/layers/fused_moe/utils.py:67-94), so sigmoid(expert_gate(x)) * out is two passes
// (models/qwen3_moe.py:126-132) and the runner adds the shared and routed outputs
// (fused_moe/runner/moe_runner.py:839-849; only a transform that sets accumulates_residual, hy_v4_flash's alone,
// folds the add into its GEMM): five; per_token_group_quant_fp8
// (layers/quantization/utils/fp8_utils.py:659, 735) on the qkvz input, the shared gate_up, the MoE input and the
// output projection is about 4.8 (fp8 only); eight for the fused add-rms-norms and one for routing fills: fp8 19,
// NVFP4 (modelopt) 18, bf16 14. Any other architecture or method is not counted (0).
func smallKernelPasses(g *model.Graph) float64 {
	if g.Global.Architecture != "Qwen3_5MoeForConditionalGeneration" {
		return 0
	}
	switch g.Global.QuantMethod {
	case "":
		return 14
	case "fp8":
		return 19
	case "modelopt", "modelopt_mixed":
		return 18
	}
	return 0
}
