// Original to blis-sglang.

package lower

import "github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

// smallKernelPasses is SGLang's count of the passes over the hidden state, per prefill token and decoder layer, that
// the small kernels of a layer make beyond the graph's own nodes (plan.PrefillSmallKernelPasses), from the
// architecture class and the checkpoint's quant_method.
//
// Qwen3_5MoeForConditionalGeneration at c4af57ff93f3: the shared-expert gate and its combine are fused into three
// passes; with the fused add-rms-norms, the routing fills and, for fp8, the per-token-group activation quantisations,
// the totals per format are fp8 19, NVFP4 (modelopt) 18 and bf16 14. Any other architecture or method is not
// counted (0).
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
