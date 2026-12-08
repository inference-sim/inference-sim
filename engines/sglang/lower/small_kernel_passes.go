// Original to blis-sglang.

package lower

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// smallKernelPasses is SGLang's count of the passes over the hidden state, per prefill token and decoder layer, that
// the small kernels of a layer make beyond the graph's own nodes (plan.PrefillSmallKernelPasses), from the
// architecture class and the checkpoint's quant_method.
//
// Qwen3_5MoeForConditionalGeneration at c4af57ff93f3: the shared-expert gate and its combine are fused into three
// passes; with the fused add-rms-norms, the routing fills and, for fp8, the per-token-group activation quantisations,
// the totals per format are fp8 19, NVFP4 (modelopt) 18 and bf16 14. Any other architecture or method is not
// counted (0).
func smallKernelPasses(g *model.Graph, chip *hardware.Chip) float64 {
	if g.Global.Architecture == "GlmMoeDsaForCausalLM" && g.Global.QuantMethod == "fp8" {
		return glmDsaSmallKernelPasses(chip)
	}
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

// glmDsaSmallKernelPasses is the count for GlmMoeDsaForCausalLM at fp8 on the part's compute family. The count is read from the engine's kernel trace of one 8,192-token
// extend step (GLM-5.2-FP8, tp 8, the SGLang CI trace of each part): the norm, activation-quantisation, fill and copy kernels, 67 ms of the 87 ms the trace
// classes 'other' on an SM90 part (the rest is the indexer's torch top-k, 20 ms) and 28 ms of 103 on an SM100 part (the rest is the absorbed MLA batched matmul, 70 ms, and the
// fast top-k, 5 ms), divided by the time of one pass over the hidden state at the part's memory rate: 8,192 tokens x 6,144 hidden x 2 bytes x 78 layers. The SM90 stack launches
// 34 small kernels a layer and the SM100 stack 21, so the counts differ by family.
//
// Provenance of the traces, a named substitution: the SM90 trace is SGLang 5b76f55d900a (2026-06-30, CI run 28486414267) and the SM100 trace is b3570a453108 (2026-07-20, CI run
// 29709956426); the engine pin c4af57ff93f3 is 2026-11-25. The counts are measured on the closest traced builds, and the pin's own small-kernel set has not been checked; a trace at or
// after the pin replaces them.
func glmDsaSmallKernelPasses(chip *hardware.Chip) float64 {
	major, ok := chip.CapabilityMajor()
	switch {
	case !ok:
		return 0
	case major == 9:
		return 33
	case major >= 10:
		return 23
	}
	return 0
}
