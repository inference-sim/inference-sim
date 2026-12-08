package lower

import "testing"

// The pool carries SGLang's count for the architecture and quantization: Qwen3.5-FP8 has 19 counted from SGLang's code, and a
// model of another architecture none (the nvfp4 and bf16 variants count 18 and 14; SGLang does not lower them yet).
func TestThePoolCarriesSGLangsSmallKernelPassCount(t *testing.T) {
	for _, tc := range []struct {
		model string
		want  float64
	}{{"qwen3.5-397b-a17b-fp8", 19}, {"glm-5.2-fp8", 0}} {
		g := catalogGraph(t, tc.model)
		l, err := Pool(PoolInput{Deployment: pool(t, 8, "mem_fraction_static: 0.85\n"), Model: g, Chip: chipFile(t, "h200")})
		if err != nil {
			t.Fatalf("%s: %v", tc.model, err)
		}
		if got := l.Plan.PrefillSmallKernelPasses; got != tc.want {
			t.Errorf("%s: plan %v, want %v", tc.model, got, tc.want)
		}
	}
}
