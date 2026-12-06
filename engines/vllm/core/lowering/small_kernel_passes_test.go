package lowering

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
)

// vLLM states its own count for the architecture and quantization (19 for Qwen3.5-FP8, counted from vLLM's code: eight for the fused add-rms-norms, about
// five for the group quantisations, five for the unfused shared-expert gate multiply and add, one for the routing fills), and a model
// with no count carries none. Qwen3.6-35B-A3B is the same architecture class as Qwen3.5-397B, with the same layer
// structure, so it carries the bf16 count, 14.
func TestThePoolCarriesVLLMsOwnSmallKernelPassCount(t *testing.T) {
	tp8 := "tp: 8, pp: 1, dp: 1, enable_expert_parallel: true"
	for _, tc := range []struct {
		model string
		want  float64
	}{{"qwen3.5-397b-a17b-fp8", 19}, {"qwen3.5-397b-a17b-nvfp4", 18}, {"qwen3.6-35b-a3b", 14}, {"glm-5.2", 0}} {
		if got := lowered(t, where{tc.model, "h200", tp8}, vllmsettings.Settings{}).Plan.PrefillSmallKernelPasses; got != tc.want {
			t.Errorf("%s: plan %v, want %v", tc.model, got, tc.want)
		}
	}
}
