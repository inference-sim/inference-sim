package lowering

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
)

// vLLM carries its own count from the catalog (17 for Qwen3.5-FP8, SGLang's is 19: vLLM's fused code differs), and a model
// with no count carries none.
func TestThePoolCarriesVLLMsOwnCatalogCount(t *testing.T) {
	tp8 := "tp: 8, pp: 1, dp: 1, enable_expert_parallel: true"
	for _, tc := range []struct {
		model string
		want  float64
	}{{"qwen3.5-397b-a17b-fp8", 17}, {"qwen3.5-397b-a17b-nvfp4", 16}, {"glm-5.2", 0}} {
		if got := lowered(t, where{tc.model, "h200", tp8}, vllmsettings.Settings{}).Plan.PrefillSmallKernelPasses; got != tc.want {
			t.Errorf("%s: plan %v, want %v", tc.model, got, tc.want)
		}
	}
}
