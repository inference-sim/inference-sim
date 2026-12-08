package cmd

import (
	"path/filepath"
	"testing"
)

// The chunk kernels of a Qwen3.5 prefill layer take, on an h200 at tp 8 (8 value heads a rank), 297 us at 8,192 tokens and 137 us
// at 4,096 in the SGLang CI traces (45 gated-delta-rule layers; per-layer time of the FLA chunk kernels), and on a gb300 at tp 4
// (16 heads) 412 us at 8,192 tokens. The registry's form is fitted on AISimulate's table rows and never on these traces; the
// attention class of the step (45 recurrent layers plus 15 full-attention ones) holds them, to within 25 percent of the traced time
// plus the full-attention layers' 2.5 ms at 8,192 tokens and 1.3 ms at 4,096 (the cost model's own figure, checked apart).
func TestGDNChunkFormMatchesTheTracedChunkKernels(t *testing.T) {
	file := filepath.Join("..", "testdata", "bytegate", "scenarios", "sglang-glm5-h200-tp8.yaml")
	for _, tc := range []struct {
		chip       string
		tp, tokens int
		traceUS    float64
		fullAttnMS float64
	}{
		{"h200", 8, 8192, 297, 2.5},
		{"h200", 8, 4096, 137, 1.3},
		{"gb300", 4, 8192, 412, 2.5},
	} {
		_, cls := prefillStepClassFile(t, file, "", "qwen3.5-397b-a17b-fp8", tc.chip, tc.tp, tc.tokens)
		want := 45*tc.traceUS/1e3 + tc.fullAttnMS
		got := cls["other_attention"]
		t.Logf("%s tp%d %d tokens: attention class %.1f ms, traced chunk kernels + full attention %.1f ms", tc.chip, tc.tp, tc.tokens, got, want)
		if got < want*0.75 || got > want*1.25 {
			t.Errorf("%s tp%d %d tokens: the attention class is %.1f ms, the traced chunk kernels give %.1f ms (accepted within 25 percent)", tc.chip, tc.tp, tc.tokens, got, want)
		}
	}
}
