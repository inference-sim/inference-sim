package cmd

import (
	"path/filepath"
	"testing"
)

// The SGLang CI trace of one 8,192-token extend step of GLM-5.2-FP8 at tp 8 shows 67 ms of norm, activation-quantisation, fill and copy kernels on an h200 (87 ms
// classed other, less 20 ms of the indexer's torch top-k) and 28 ms on a b200 (103 ms less 70 ms of the absorbed MLA batched matmul and 5 ms of fast top-k). The cost model priced
// none of them. The step's elementwise class carries them now, within 15 percent.
func TestAGLMPrefillStepCarriesTheTracedSmallKernels(t *testing.T) {
	file := filepath.Join("..", "testdata", "bytegate", "scenarios", "sglang-glm5-h200-tp8.yaml")
	for _, c := range []struct {
		chip    string
		traceMS float64
	}{{"h200", 67}, {"b200", 28}} {
		_, cls := prefillStepClassFile(t, file, "", "glm-5.2-fp8", c.chip, 8, 8192)
		got := cls["elementwise"]
		t.Logf("%s: elementwise class %.1f ms, traced small kernels %.0f ms", c.chip, got, c.traceMS)
		if got < c.traceMS*0.85 || got > c.traceMS*1.15 {
			t.Errorf("%s: the step's elementwise class is %.1f ms, the trace's small kernels give %.0f ms (accepted within 15 percent)", c.chip, got, c.traceMS)
		}
	}
}
