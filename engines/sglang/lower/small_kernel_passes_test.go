package lower

import "testing"

// The pool carries the engine's count from the model graph's catalog data and from nowhere else: Qwen3.5-FP8 has 19 counted from
// SGLang's code, a model with no count none; a model needs no code edit (the nvfp4 and bf16 variants carry 18 and 14 in their
// graphs; SGLang does not lower them yet).
func TestThePoolCarriesTheCatalogsSmallKernelPassCount(t *testing.T) {
	for _, tc := range []struct {
		model string
		want  float64
	}{{"qwen3.5-397b-a17b-fp8", 19}, {"glm-5.2-fp8", 0}} {
		g := catalogGraph(t, tc.model)
		l, err := Pool(PoolInput{Deployment: pool(t, 8, "mem_fraction_static: 0.85\n"), Model: g, Chip: chipFile(t, "h200")})
		if err != nil {
			t.Fatalf("%s: %v", tc.model, err)
		}
		if got := l.Plan.PrefillSmallKernelPasses; got != tc.want || g.Global.SmallKernelPasses["sglang"] != tc.want {
			t.Errorf("%s: plan %v, graph %v, want %v", tc.model, got, g.Global.SmallKernelPasses["sglang"], tc.want)
		}
	}
}
