package latencykernel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// SUB-15, SUB-6: how a model's nodes divide across the tensor-parallel ranks is the engine's
// statement (Plan.Sharding), not the graph's. The cost model prices the layout the plan states for a
// node: another layout, or a statement that names no node of the model, moves the price.
func TestTheLayoutThePlanStatesForANodeIsWhatTheCostModelDividesItBy(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	const parallel = "tp: 8, pp: 1, dp: 1"
	base := planCase(t, d, "deepseek-v4.1-flash", "h200", 1, parallel, nil)
	at := -1
	for i, l := range base.Lowered.Plan.Sharding {
		if l.Op == "GEMM" && l.TP == "replicated" {
			at = i
			break
		}
	}
	if at < 0 {
		t.Fatal("the fixture states no replicated GEMM")
	}
	was := prices(t, base)
	for name, edit := range map[string]func(*plan.NodeLayout){
		"TP":      func(l *plan.NodeLayout) { l.TP = "column" },
		"Section": func(l *plan.NodeLayout) { l.Section = "layer:nowhere" },
		"Op":      func(l *plan.NodeLayout) { l.Op = "Elementwise" },
		"Role":    func(l *plan.NodeLayout) { l.Role = "nothing" },
		"Index":   func(l *plan.NodeLayout) { l.Index += 7 },
	} {
		in := planCase(t, d, "deepseek-v4.1-flash", "h200", 1, parallel, nil)
		l := cloneLowered(*in.Lowered)
		edit(&l.Plan.Sharding[at])
		in.Lowered = &l
		if prices(t, in) == was {
			t.Errorf("%s: stating another value leaves every price unchanged", name)
		}
	}
}
