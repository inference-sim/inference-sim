// Original to blis-sglang.

package sglang

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// tiedPricer prices every rank the same and labels its classes by rank, so which rank a step reports
// shows in the classes.
type tiedPricer struct{ dpCost }

func (*tiedPricer) StepTimesAcrossDP(ranks []engine.Batch) []engine.Duration {
	out := make([]engine.Duration, len(ranks))
	for i, b := range ranks {
		if len(b.Reqs) > 0 {
			out[i] = 500
		}
	}
	return out
}

func (c *tiedPricer) StepTimesClassesAcrossDP(ranks []engine.Batch) ([]engine.Duration, []map[string]int64) {
	times := c.StepTimesAcrossDP(ranks)
	classes := make([]map[string]int64, len(ranks))
	for i := range ranks {
		if times[i] > 0 {
			classes[i] = map[string]int64{"rank": int64(i)}
		}
	}
	return times, classes
}

// With two ranks tied for the slowest, the classes the step reports are those of the rank that sets its
// price: one function picks the rank for both.
func TestTiedRanksReportTheClassesOfTheRankThatSetsTheStep(t *testing.T) {
	g := dpGroup(t, 3, BalanceRoundRobin, &tiedPricer{})
	for _, id := range []string{"a", "b", "c"} {
		p := make([]int32, 40)
		for i := range p {
			p[i] = int32(len(id)*1000 + int(id[0])*100 + i)
		}
		if err := g.Add(engine.Request{ID: id, Prompt: p, Output: outputOf(2, 9)}, 0); err != nil {
			t.Fatal(err)
		}
	}
	b, err := g.Schedule(0)
	if err != nil || len(b.Reqs) != 3 {
		t.Fatalf("schedule: %v, %d requests", err, len(b.Reqs))
	}
	d, classes := g.StepTimeClasses(b)
	if d != g.StepTime(b) || d != 500 {
		t.Errorf("StepTimeClasses price %d, StepTime %d, want both 500", d, g.StepTime(b))
	}
	if classes["rank"] != 0 {
		t.Errorf("tied ranks: the classes are rank %d's, want rank 0's (the first of the tie)", classes["rank"])
	}
}
