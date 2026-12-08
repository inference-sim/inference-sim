package lower

import "testing"

// The pool carries SGLang's count for the architecture and quantization: Qwen3.5-FP8 has 19 counted from SGLang's code, and a
// model of another architecture none (the nvfp4 and bf16 variants count 18 and 14; SGLang does not lower them yet).
func TestThePoolCarriesSGLangsSmallKernelPassCount(t *testing.T) {
	for _, tc := range []struct {
		model string
		want  float64
		chip  string
	}{{"qwen3.5-397b-a17b-fp8", 19, "h200"}, {"glm-5.2-fp8", 33, "h200"}, {"glm-5.2-fp8", 23, "b200"}} {
		g := catalogGraph(t, tc.model)
		l, err := Pool(PoolInput{Deployment: pool(t, 8, "mem_fraction_static: 0.85\n"), Model: g, Chip: chipFile(t, tc.chip)})
		if err != nil {
			t.Fatalf("%s: %v", tc.model, err)
		}
		if got := l.Plan.PrefillSmallKernelPasses; got != tc.want {
			t.Errorf("%s: plan %v, want %v", tc.model, got, tc.want)
		}
	}
}
