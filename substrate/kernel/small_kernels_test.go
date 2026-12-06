package latencykernel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// The engine's count of small-kernel passes is whole: the layer's own elementwise nodes carry their share and the rest is added, in
// a step with prefill tokens and in no other. The head prices the residual norms and the shared-expert nodes of Qwen3.5 at about
// 5.1 passes over the hidden state a token and layer (logged, measured from the step), not the engine's 19, so the term adds the difference.
func TestTheSmallKernelPassesAreTheEnginesWholeCountLessWhatTheGraphPrices(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := quantCase(t, d, "qwen3.5-397b-a17b-fp8", "h200")
	price := func(passes float64, b kernel.Batch) float64 {
		l := *in.Lowered
		l.Plan.PrefillSmallKernelPasses = passes
		x := in
		x.Lowered = &l
		return mustKernel(t, x).StepTime(b).NoOverlap.Seconds()
	}
	prefill := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 8192, Computed: 0, PromptLen: 8192}}}
	decode := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 1, Computed: 4096, PromptLen: 4096}, {Scheduled: 1, Computed: 8192, PromptLen: 8192}}}
	if a, b := price(0, decode), price(19, decode); a != b {
		t.Errorf("a decode-only step costs %v s without the count and %v s with it", a, b)
	}
	// A count below what the graph already prices adds nothing; a count above it adds the difference at the memory rate.
	base, low, whole := price(0, prefill), price(1, prefill), price(19, prefill)
	if low != base {
		t.Errorf("a count of 1 pass, below the graph's own bytes, moved the step from %v s to %v s", base, low)
	}
	if !(whole > base*1.02) {
		t.Errorf("a count of 19 passes costs %v s against %v s without it: it must raise a prefill step", whole, base)
	}
	// Linear in the count above the graph's own: the slope per pass, and the passes the graph already prices, are read off the step.
	hi, hi2 := price(200, prefill), price(100, prefill)
	slope := (hi - hi2) / 100
	priced := 100 - (hi2-base)/slope
	if priced < 2 || priced > 8 {
		t.Errorf("the graph's own elementwise nodes price %.2f passes a token and layer, want between 2 and 8", priced)
	}
	t.Logf("the head prices %.2f passes over the hidden state a prefill token and layer from the Qwen3.5 graph's own nodes (slope %.4f s a pass)", priced, slope)
	ten := price(10, prefill)
	t.Logf("8,192-token prefill step: %.4f s without the count, %.4f s at 10 passes, %.4f s at 19", base, ten, whole)
}
