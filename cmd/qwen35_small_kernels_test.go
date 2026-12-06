package cmd

import (
	"math"
	"path/filepath"
	"testing"
)

// The small kernels of a Qwen3.5 prefill step are the engine's whole count (19 passes over the hidden state a token and layer
// for SGLang, counted from its code) less what the graph's own nodes price (about 5), moved at the chip's memory rate: so the
// same 8,192-token step costs in that class the ratio of the chips' memory bandwidths between an h200 and a b200 (4.8 and 8.0
// TB/s), plus the part the graph prices alone. This is a behavioural check on a chip and a size the constants were not taken
// from (the counts are from the SGLang code and, as a check only, the h200 trace; the b200 and the vLLM CI rows were not read).
func TestQwen35SmallKernelClassScalesWithTheChipsMemoryRate(t *testing.T) {
	file := filepath.Join("..", "testdata", "bytegate", "scenarios", "sglang-glm5-h200-tp8.yaml")
	_, h := prefillStepClassFile(t, file, "", "qwen3.5-397b-a17b-fp8", "h200", 8, 8192)
	_, b := prefillStepClassFile(t, file, "", "qwen3.5-397b-a17b-fp8", "b200", 8, 8192)
	t.Logf("elementwise class: h200 %.2f ms, b200 %.2f ms", h["elementwise"], b["elementwise"])
	if h["elementwise"] < 15 {
		t.Errorf("the small-kernel class is %.1f ms on an h200: the engine's 19 passes at 8,192 tokens over 60 layers are about 19 ms", h["elementwise"])
	}
	want := h["elementwise"] * 4.8 / 8.0
	if got := b["elementwise"]; math.Abs(got/want-1) > 0.15 {
		t.Errorf("the small-kernel class is %.1f ms on a b200, %.1f ms by the memory-rate ratio from the h200 (accepted within 15 percent)", got, want)
	}
}
