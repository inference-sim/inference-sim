package cmd

import (
	"path/filepath"
	"testing"
)

// The 8,192-token prefill step of Qwen3.5-397B-FP8 on an h200 at tp 8 under SGLang runs 157 ms in the CI trace's
// measured step (the nightly per-request slope); the trace's kernel classes, corrected by that step (a factor 1.17
// for the profiler), are 22.7 ms of small token-proportional kernels (fused add-rmsnorm, quantisation, gates,
// copies, fills) and 14.4 ms of linear-attention and attention kernels, against the cost model's 7.2 and 4.4
// before the terms. The step with the terms lands within 25 percent of the measured step, the small-kernel class
// carries at least 0.6 of the trace's, the attention class is within 30 percent of the trace's, and the launch
// cost stays under 5 percent of the step (the idle share of these traces is 2 to 6 percent).
func TestQwen35PrefillStepPricesTheSmallKernelsAndTheGDNChunks(t *testing.T) {
	file := filepath.Join("..", "testdata", "bytegate", "scenarios", "sglang-glm5-h200-tp8.yaml")
	total, cls := prefillStepClassFile(t, file, "", "qwen3.5-397b-a17b-fp8", "h200", 8, 8192)
	t.Logf("step %.1f ms, classes %v", total, cls)
	if total < 157*0.75 || total > 157*1.25 {
		t.Errorf("the 8,192-token prefill step is %.1f ms, the measured step is 157 ms (accepted within 25 percent)", total)
	}
	if got := cls["elementwise"]; got < 0.6*22.7 {
		t.Errorf("the small-kernel class is %.1f ms, the trace's is 22.7 ms (at least 0.6 of it)", got)
	}
	if got := cls["other_attention"]; got < 14.4*0.7 || got > 14.4*1.3 {
		t.Errorf("the attention class is %.1f ms, the trace's is 14.4 ms (accepted within 30 percent)", got)
	}
	if got := cls["uncovered_host"] / total; got >= 0.05 {
		t.Errorf("the launch and host class is %.1f percent of the step, over the 5 percent a per-launch cost may take", 100*got)
	}
}
