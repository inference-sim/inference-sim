package latencykernel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// SUB-6, X3: which ranks an MoE layer's dispatch spans, whether it runs, and whether it moves
// routed bytes are the engine's to state (Plan.Collectives). The cost model prices the plan and
// reads the scenario's parallel block for none of them, so the same pool under a plan that
// states another dispatch prices differently.
func TestTheMoEDispatchTheEngineStatesMovesThePrice(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	price := func(parallel string, f func(*plan.CollectivePlan)) string {
		return prices(t, planCase(t, d, "qwen3-30b-a3b", "h200", 2, parallel, func(l *plan.Lowered) {
			if f != nil {
				f(&l.Plan.Collectives)
			}
		}))
	}
	cases := []struct {
		what     string
		parallel string
		change   func(*plan.CollectivePlan)
	}{
		{"the group the dispatch spans", "tp: 2, pp: 1, dp: 8",
			func(c *plan.CollectivePlan) { c.MoEGroupWidth = 4; c.MoEDispatches = true }},
		{"whether the dispatch runs", "tp: 1, pp: 1, dp: 8, enable_expert_parallel: true",
			func(c *plan.CollectivePlan) { c.MoEGroupWidth, c.MoEDispatches = 8, false }},
		{"whether the dispatch moves routed bytes", "tp: 1, pp: 1, dp: 8, enable_expert_parallel: true",
			func(c *plan.CollectivePlan) { c.MoEDispatches = true; c.MoERoutedAll2All = !c.MoERoutedAll2All }},
	}
	for _, c := range cases {
		stated := func(f func(*plan.CollectivePlan)) func(*plan.CollectivePlan) { return f }
		base := price(c.parallel, stated(func(x *plan.CollectivePlan) { x.MoEGroupWidth, x.MoEDispatches = 8, true }))
		if got := price(c.parallel, c.change); got == base {
			t.Errorf("%s: the plan states another value (%s) and the price is unchanged", c.what, c.parallel)
		}
	}
}
