package latencykernel

import (
	"math"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// The head pad of FlashMLA's sparse kernels is the prefill kernel's: the decode terms read bytes and take no head
// factor, so a decode-only step costs what it did whatever the pad, and a step with prefill tokens costs more.
func TestDSAHeadPadIsPrefillOnly(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := quantCase(t, d, "glm-5.3", "h200")
	price := func(pad func(float64) float64, b kernel.Batch) float64 {
		k := mustKernel(t, in)
		k.dsaPad = pad
		return k.StepTime(b).NoOverlap.Seconds()
	}
	decode := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{
		{Scheduled: 1, Computed: 4096, PromptLen: 4096}, {Scheduled: 1, Computed: 8192, PromptLen: 8192}}}
	prefill := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 4096, Computed: 0, PromptLen: 4096}}}
	pad := func(h float64) float64 { return 128 }
	if a, b := price(nil, decode), price(pad, decode); a != b {
		t.Errorf("a decode-only step costs %v s unpadded and %v s with the pad: decode takes no head factor", a, b)
	}
	if a, b := price(nil, prefill), price(pad, prefill); !(b > a) {
		t.Errorf("a prefill step costs %v s unpadded and %v s with the pad: the pad must raise it (non-vacuity)", a, b)
	}
}

// PoolPlan.SparsePrefillGather moves a price: on a Blackwell part with an fp8 cache the gather form prices an
// 8,192-token prefill by the selected entries' bytes, not by its FLOPs.
func TestTheSparsePrefillGatherMovesTheStepPrice(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := withCacheCell(quantCase(t, d, "glm-5.2", "b200"), "fp8", 1, 0)
	price := func(gather bool) float64 {
		l := *in.Lowered
		l.Plan.SparsePrefillGather = gather
		x := in
		x.Lowered = &l
		return mustKernel(t, x).StepTime(kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{
			{Scheduled: 8192, Computed: 0, PromptLen: 8192}}}).NoOverlap.Seconds()
	}
	if a, b := price(true), price(false); math.Abs(a/b-1) < 0.02 {
		t.Errorf("an 8,192-token prefill costs %v s as a gather and %v s head-scaled: the gather form must move it", a, b)
	}
}

// PoolPlan.SparsePrefillHeadPad and both fields of a HeadPad step move a price: on SM90 under tensor parallelism a
// prefill step costs more when the plan pads a rank's heads, more again at a larger Heads, and the pad applies only
// to a rank whose own heads are below Below.
func TestTheSparsePrefillHeadPadMovesTheStepPrice(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := quantCase(t, d, "glm-5.3", "h200")
	price := func(pad []plan.HeadPad) float64 {
		l := *in.Lowered
		l.Plan.SparsePrefillHeadPad = pad
		x := in
		x.Lowered = &l
		return mustKernel(t, x).StepTime(kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{
			{Scheduled: 4096, Computed: 0, PromptLen: 4096}}}).NoOverlap.Seconds()
	}
	none := price(nil)
	at64 := price([]plan.HeadPad{{Heads: 64}})
	at128 := price([]plan.HeadPad{{Heads: 128}})
	below1 := price([]plan.HeadPad{{Below: 1, Heads: 128}})
	if !(at64 > none) || !(at128 > at64) {
		t.Errorf("prefill step: %v s unpadded, %v s at 64 heads, %v s at 128: each pad must raise it", none, at64, at128)
	}
	if below1 != none {
		t.Errorf("a step whose Below no rank is under (1 head) costs %v s, want the unpadded %v s", below1, none)
	}
}
