package latencykernel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// The small kernels of a step with prefill tokens and the linear-attention chunk kernels' measured time are charged
// to a step that schedules prefill tokens, and to no other: a decode-only step costs what it did.
func TestTheSmallKernelPassesMoveOnlyAPrefillStep(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := quantCase(t, d, "qwen3.5-397b-a17b-fp8", "h200")
	price := func(passes, ns float64, b kernel.Batch) float64 {
		l := *in.Lowered
		l.Plan.PrefillSmallKernelPasses, l.Plan.PrefillRecurrentNanos = passes, ns
		x := in
		x.Lowered = &l
		return mustKernel(t, x).StepTime(b).NoOverlap.Seconds()
	}
	prefill := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 8192, Computed: 0, PromptLen: 8192}}}
	decode := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 1, Computed: 4096, PromptLen: 4096}, {Scheduled: 1, Computed: 8192, PromptLen: 8192}}}
	if a, b := price(0, 0, decode), price(15, 26, decode); a != b {
		t.Errorf("a decode-only step costs %v s without the terms and %v s with them", a, b)
	}
	base, small, both := price(0, 0, prefill), price(15, 0, prefill), price(15, 26, prefill)
	if !(small > base*1.02) || !(both > small*1.02) {
		t.Errorf("an 8,192-token prefill costs %v s without the terms, %v s with the passes, %v s with the GDN time too: each must raise it", base, small, both)
	}
}
