package latencykernel

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// SUB-6, X3: which layers each pipeline stage holds is the engine's partition. The plan states the
// ranges, the cost model prices the stages it is given, and a plan whose stages are not
// consecutive ranges that cover the stack is refused.
func TestThePipelineStagesTheEngineStatesMoveThePriceAndAreChecked(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	const parallel = "tp: 2, pp: 2, dp: 1"
	// Pipeline parallelism compares the stages' KV pools, which needs the engine's memory fraction.
	util := func(l *plan.Lowered) { l.Plan.MemoryFraction = 0.9 }
	base := planCase(t, d, "llama-3.1-70b-instruct", "h200", 1, parallel, util)
	spans := base.Lowered.Plan.Stages
	if len(spans) != 2 {
		t.Fatalf("the fixture states %d stages, want 2", len(spans))
	}
	shifted := planCase(t, d, "llama-3.1-70b-instruct", "h200", 1, parallel, func(l *plan.Lowered) {
		util(l)
		l.Plan.Stages = []plan.LayerSpan{{Start: 0, End: spans[0].End - 10}, {Start: spans[0].End - 10, End: spans[1].End}}
	})
	if prices(t, base) == prices(t, shifted) {
		t.Error("moving ten layers from the first stage to the second left every price unchanged")
	}
	for name, st := range map[string][]plan.LayerSpan{
		"a gap":        {{Start: 0, End: 10}, {Start: 12, End: spans[1].End}},
		"too few":      {{Start: 0, End: spans[1].End}},
		"not covering": {{Start: 0, End: spans[0].End}, {Start: spans[0].End, End: spans[1].End - 1}},
	} {
		in := planCase(t, d, "llama-3.1-70b-instruct", "h200", 1, parallel, util)
		l := cloneLowered(*in.Lowered)
		l.Plan.Stages = st
		in.Lowered = &l
		if _, err := New(in); err == nil || !strings.Contains(err.Error(), "Plan.Stages") {
			t.Errorf("%s: a plan with stages %v was not refused by name: %v", name, st, err)
		}
	}
}
