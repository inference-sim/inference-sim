// Original to blis-sglang.

package lower

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// SGLang's split gives the remainder to the LAST stages (get_pp_indices, distributed/utils.py:137-148@c4af57ff);
// vLLM's to the stages before the last. 61 layers over 4 stages: 15, 15, 15, 16.
func TestPPStagesGiveTheRemainderToTheLastStages(t *testing.T) {
	cases := []struct {
		layers, pp int
		want       []plan.LayerSpan
	}{
		{61, 4, []plan.LayerSpan{{Start: 0, End: 15}, {Start: 15, End: 30}, {Start: 30, End: 45}, {Start: 45, End: 61}}},
		{24, 2, []plan.LayerSpan{{Start: 0, End: 12}, {Start: 12, End: 24}}},
		{7, 3, []plan.LayerSpan{{Start: 0, End: 2}, {Start: 2, End: 4}, {Start: 4, End: 7}}},
		{5, 4, []plan.LayerSpan{{Start: 0, End: 1}, {Start: 1, End: 2}, {Start: 2, End: 3}, {Start: 3, End: 5}}},
	}
	for _, c := range cases {
		got := ppStages(c.layers, c.pp)
		if len(got) != len(c.want) {
			t.Fatalf("%d layers, pp %d: %v, want %v", c.layers, c.pp, got, c.want)
		}
		for i := range got {
			if got[i] != c.want[i] {
				t.Errorf("%d layers, pp %d: stage %d holds %v, want %v", c.layers, c.pp, i, got[i], c.want[i])
			}
		}
	}
	if ppStages(24, 1) != nil {
		t.Errorf("pp 1 states stages")
	}
}

// A pp 2 pool lowers as SGLang runs it: the overlap schedule off, one batch in flight per stage, and
// the decoder layers split by get_pp_indices; at pp 1 the plan states no stages.
func TestAPipelinePoolLowersItsStages(t *testing.T) {
	g := graph(t, "deepseek-r1-0528")
	layers := len(g.Stack.Expand())
	d := pool(t, 8, "mem_fraction_static: 0.8\n")
	d.Pools[0].Parallel.PP = 2
	low, err := Pool(PoolInput{Deployment: d, Model: g, Chip: h200(t)})
	if err != nil {
		t.Fatal(err)
	}
	want := ppStages(layers, 2)
	if len(low.Plan.Stages) != 2 || low.Plan.Stages[0] != want[0] || low.Plan.Stages[1] != want[1] || low.Plan.Stages[1].End != layers {
		t.Errorf("stages %v, want %v over %d layers", low.Plan.Stages, want, layers)
	}
	if low.Plan.InFlight != 2 {
		t.Errorf("in flight %d, want 2 (one per stage; the overlap schedule is off under pp)", low.Plan.InFlight)
	}
	one, err := Pool(PoolInput{Deployment: pool(t, 8, "mem_fraction_static: 0.8\n"), Model: g, Chip: h200(t)})
	if err != nil {
		t.Fatal(err)
	}
	if len(one.Plan.Stages) != 0 {
		t.Errorf("pp 1 states stages %v", one.Plan.Stages)
	}
}
