package lowering

import (
	"testing"

	vllmsettings "github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
)

// A Qwen3.5 pool carries vLLM 0fda86a's own small-kernel pass count (13 beyond the counted four, from its code, not
// SGLang's 15); the linear-attention chunk kernels' measured time rides only on an h200; another architecture
// carries neither.
func TestQwen35CarriesVLLMsOwnSmallKernelPasses(t *testing.T) {
	tp8 := "tp: 8, pp: 1, dp: 1, enable_expert_parallel: true"
	for _, tc := range []struct {
		model, chip string
		passes, ns  float64
	}{
		{"qwen3.5-397b-a17b-fp8", "h200", 13, 26},
		{"qwen3.5-397b-a17b-fp8", "b200", 13, 0},
		{"glm-5.2", "h200", 0, 0},
	} {
		l := lowered(t, where{tc.model, tc.chip, tp8}, vllmsettings.Settings{})
		if l.Plan.PrefillSmallKernelPasses != tc.passes || l.Plan.PrefillRecurrentNanos != tc.ns {
			t.Errorf("%s on %s: passes %v, GDN ns %v, want %v and %v", tc.model, tc.chip,
				l.Plan.PrefillSmallKernelPasses, l.Plan.PrefillRecurrentNanos, tc.passes, tc.ns)
		}
	}
}
