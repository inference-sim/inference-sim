package latencykernel

import (
	"math"
	"testing"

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

// PoolPlan.SparsePrefill (the engine's resolved sparse prefill backend) moves a price: on a Blackwell part with an fp8 cache
// under SGLang, trtllm is the gather and flashmla_sparse is not, so the step with prefill tokens differs.
func TestTheSparsePrefillBackendMovesTheStepPrice(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := withCacheCell(quantCase(t, d, "glm-5.2", "b200"), "fp8", 1, 0)
	if in.Scenario == nil || in.Scenario.Engine == nil {
		t.Skip("fixture states no engine")
	}
	e := *in.Scenario.Engine
	e.Kind = "sglang"
	sc := *in.Scenario
	sc.Engine = &e
	in.Scenario = &sc
	price := func(backend string) float64 {
		l := *in.Lowered
		l.Plan.SparsePrefill = backend
		x := in
		x.Lowered = &l
		return mustKernel(t, x).StepTime(kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{
			{Scheduled: 8192, Computed: 0, PromptLen: 8192}}}).NoOverlap.Seconds()
	}
	if a, b := price("trtllm"), price("flashmla_sparse"); math.Abs(a/b-1) < 0.02 {
		t.Errorf("an 8,192-token prefill costs %v s on trtllm and %v s on flashmla_sparse: the gather must price the trtllm kernel only", a, b)
	}
}
