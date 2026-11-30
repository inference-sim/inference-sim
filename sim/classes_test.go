package sim

import (
	"math"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

type classEngine struct {
	engine.Engine
	nanos map[string]int64
}

func (c classEngine) StepClassNanos(engine.Batch) map[string]int64 { return c.nanos }

// The ledger reports, per phase, each class's share of the executed steps' time, clipped to the interval, summing to one; an engine that states no classes leaves it empty.
func TestClassLedgerReportsSharesPerPhaseThatSumToOne(t *testing.T) {
	var l ClassLedger
	dec := engine.Batch{Reqs: []engine.Scheduled{{Tokens: 1, PromptLen: 10, Computed: 10}}}
	pre := engine.Batch{Reqs: []engine.Scheduled{{Tokens: 8, PromptLen: 8, Computed: 0}}}
	mix := engine.Batch{Reqs: []engine.Scheduled{{Tokens: 8, PromptLen: 8, Computed: 0}, {Tokens: 1, PromptLen: 10, Computed: 10}}}
	e := classEngine{nanos: map[string]int64{"dense_gemm": 600, "uncovered_host": 400}}
	l.Record(e, dec, 0, 1000)
	l.Record(e, dec, 1000, 2000)
	l.Record(classEngine{nanos: map[string]int64{"grouped_moe": 3, "collectives": 1}}, pre, 2000, 3000)
	l.Record(e, mix, 3000, 5000)
	l.Record(struct{ engine.Engine }{}, dec, 5000, 6000) // states no classes: not recorded
	got := l.Over(0, 6000)
	if len(got) != 3 {
		t.Fatalf("want decode, prefill and mixed, got %v", got)
	}
	for ph, sh := range got {
		var sum float64
		for _, s := range sh.Shares {
			sum += s
		}
		if math.Abs(sum-1) > 1e-12 {
			t.Errorf("%s: shares sum to %v", ph, sum)
		}
	}
	if d := got[PhaseDecode]; d.Steps != 2 || math.Abs(d.Seconds-0.002) > 1e-12 || math.Abs(d.Shares["uncovered_host"]-0.4) > 1e-12 {
		t.Errorf("decode: %+v", d)
	}
	if p := got[PhasePrefill]; math.Abs(p.Shares["grouped_moe"]-0.75) > 1e-12 {
		t.Errorf("prefill: %+v", p)
	}
	// clipped: only the second half of the mixed step lies in [4000, 5000)
	c := l.Over(4000, 5000)
	if m := c[PhaseMixed]; math.Abs(m.Steps-0.5) > 1e-12 || math.Abs(m.Seconds-0.001) > 1e-12 {
		t.Errorf("clipped mixed: %+v", m)
	}
	if len(l.Over(10000, 11000)) != 0 {
		t.Errorf("an interval with no step reports a phase")
	}
}
