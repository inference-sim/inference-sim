package latencykernel

import (
	"math"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/price"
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

// SUB-6: whether the MoE kernel moves its dense dispatch and combine itself is the engine's to state
// (Plan.Collectives.MoEDispatchInKernel). Such a kernel launches no collective, so each phase is the
// same bytes at the expert group's measured rates with no collective's launch floor: the price drops
// by exactly the two floors where the floor binds (a small message), and a decode step costs less.
func TestAnInKernelDispatchPaysNoCollectiveFloor(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	open := func(inKernel bool) *Kernel {
		k, err := New(planCase(t, d, "qwen3-30b-a3b", "h200", 1, "tp: 1, pp: 1, dp: 8, enable_expert_parallel: true",
			func(l *plan.Lowered) {
				c := &l.Plan.Collectives
				c.MoEGroupWidth, c.MoEDispatches, c.MoERoutedAll2All, c.MoEDispatchInKernel = 8, true, false, inKernel
			}))
		if err != nil {
			t.Fatal(err)
		}
		return k
	}
	nccl, inKernel := open(false), open(true)
	ag := collKey{Op: model.OpAllGather, Group: price.GroupExpert}
	rs := collKey{Op: model.OpReduceScatter, Group: price.GroupExpert}
	floors := nccl.collectiveFloors[ag].Seconds() + nccl.collectiveFloors[rs].Seconds()
	if floors <= 0 {
		t.Fatalf("h200 states no all-gather or reduce-scatter floor for the expert group")
	}
	const bytes, funnel = 4096.0, 8.0
	want := 0.0
	for _, key := range []collKey{ag, rs} {
		want += price.CollectiveTime(bytes*funnel, nccl.collectiveTransitions[key], nccl.collectiveRates[key], 0)
	}
	if got := inKernel.agrsDispatchSeconds(bytes, funnel); math.Abs(got-want) > 1e-15 {
		t.Errorf("in-kernel dispatch %g s, want the floorless %g s", got, want)
	}
	if got, full := inKernel.agrsDispatchSeconds(bytes, funnel), nccl.agrsDispatchSeconds(bytes, funnel); math.Abs(full-got-floors) > 1e-12 {
		t.Errorf("a small dispatch dropped %g s in-kernel, want the two floors %g s", full-got, floors)
	}
	step := func(k *Kernel) time.Duration {
		return k.StepTime(kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 1, Computed: 4095, PromptLen: 4096}}}).NoOverlap
	}
	if a, b := step(inKernel), step(nccl); a >= b {
		t.Errorf("a decode step priced %v in-kernel, no less than %v with NCCL's floors", a, b)
	}
}
