package latencykernel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// X2: the cost model prices the plan it is given, and the scenario's engine kind is a label. Relabelling
// the engine of a DSA deployment, on the part where the sparse prefill is head-padded (SM90) and on the
// part where it is a gather (SM100), leaves every step price unchanged.
func TestTheEngineKindChangesNoSparsePrefillPrice(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	batches := map[string]kernel.Batch{
		"prefill": {DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 8192, Computed: 0, PromptLen: 8192}}},
		"mixed": {DecodeThreshold: 1, Reqs: []kernel.ReqShape{
			{Scheduled: 2048, Computed: 0, PromptLen: 2048}, {Scheduled: 1, Computed: 4096, PromptLen: 4096}}},
	}
	for _, c := range []struct{ model, chip string }{{"glm-5.3", "h200"}, {"glm-5.2", "b200"}} {
		in := withCacheCell(quantCase(t, d, c.model, c.chip), "fp8", 1, 0)
		if in.Scenario == nil || in.Scenario.Engine == nil {
			t.Fatalf("%s on %s: the fixture states no engine block to relabel", c.model, c.chip)
		}
		price := func(kind string, b kernel.Batch) float64 {
			e := *in.Scenario.Engine
			e.Kind = kind
			sc := *in.Scenario
			sc.Engine = &e
			x := in
			x.Scenario = &sc
			return mustKernel(t, x).StepTime(b).NoOverlap.Seconds()
		}
		for name, b := range batches {
			want := price("vllm", b)
			for _, kind := range []string{"sglang", "a-renamed-engine"} {
				if got := price(kind, b); got != want {
					t.Errorf("%s on %s, %s step: %v s labelled vllm and %v s labelled %s; the label must not move a price",
						c.model, c.chip, name, want, got, kind)
				}
			}
		}
	}
}
