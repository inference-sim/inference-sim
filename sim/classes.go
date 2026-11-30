// sim/classes.go: where the executed steps' time went, by kernel class (design section 9.5, VAL-16). The engine driver records each step it executes beside the busy ledger; an engine that states
// its steps' class times (engine.ClassTimed) is asked for each one, and the ledger reports, per phase (decode, prefill, mixed), each class's share of the steps' time over an interval.
package sim

import (
	"sort"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// The phases a step is reported in: its scheduled tokens are all decode, all prefill, or both.
const (
	PhaseDecode  = "decode"
	PhasePrefill = "prefill"
	PhaseMixed   = "mixed"
)

// ClassStep is one executed step: when it ran, its phase, and the time each class added to it.
type ClassStep struct {
	StartUs, EndUs int64
	Phase          string
	Nanos          map[string]int64
}

// ClassLedger is an instance's executed steps' class times, in the order the engine started them.
type ClassLedger struct {
	steps []ClassStep
	end   int64
	// names is the class names seen, in first-seen order, so the report lists them stably.
	names []string
	seen  map[string]bool
}

// PhaseOf is a batch's phase from its scheduled tokens (BusyOf).
func PhaseOf(b engine.Batch) string {
	pf, dc := BusyOf(b)
	switch {
	case pf > 0 && dc > 0:
		return PhaseMixed
	case pf > 0:
		return PhasePrefill
	}
	return PhaseDecode
}

// Record adds the step of batch b that ran from start to end, with the engine's class times for it. It is a no-op for an engine that states none, and it takes the same intervals the busy
// ledger takes.
func (l *ClassLedger) Record(eng engine.Engine, b engine.Batch, start, end int64) {
	c, ok := eng.(engine.ClassTimed)
	if !ok {
		return
	}
	start = max(start, l.end)
	if end <= start {
		return
	}
	nanos := c.StepClassNanos(b)
	if len(nanos) == 0 {
		return
	}
	if l.seen == nil {
		l.seen = map[string]bool{}
	}
	for k := range nanos {
		if !l.seen[k] {
			l.seen[k] = true
			l.names = append(l.names, k)
		}
	}
	l.steps = append(l.steps, ClassStep{StartUs: start, EndUs: end, Phase: PhaseOf(b), Nanos: nanos})
	l.end = end
}

// ClassShares is one phase's report: how many steps, how long they ran, and each class's share of that time.
type ClassShares struct {
	Steps   float64
	Seconds float64
	Shares  map[string]float64
}

// Over is the ledger's report over [startUs, endUs): each step is clipped to the interval and counted in proportion to the part inside, its time split over the classes in the proportions of the
// engine's class times (so the shares of a phase sum to one). A phase with no step is absent.
func (l *ClassLedger) Over(startUs, endUs int64) map[string]ClassShares {
	type acc struct {
		steps, seconds float64
		by             map[string]float64
	}
	got := map[string]*acc{}
	for _, s := range l.steps {
		a, z := max(s.StartUs, startUs), min(s.EndUs, endUs)
		if z <= a {
			continue
		}
		frac := float64(z-a) / float64(s.EndUs-s.StartUs)
		dur := float64(float64(z-a) * 1e-6) // float64(): no fused multiply-add into p.seconds, so every platform sums the same bits (X6)
		var total float64
		for _, v := range s.Nanos {
			total += float64(v)
		}
		if total <= 0 {
			continue
		}
		p := got[s.Phase]
		if p == nil {
			p = &acc{by: map[string]float64{}}
			got[s.Phase] = p
		}
		p.steps += frac
		p.seconds += dur
		for k, v := range s.Nanos {
			p.by[k] += dur * float64(v) / total
		}
	}
	out := map[string]ClassShares{}
	for ph, p := range got {
		sh := ClassShares{Steps: p.steps, Seconds: p.seconds, Shares: map[string]float64{}}
		keys := make([]string, 0, len(p.by))
		for k := range p.by {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			sh.Shares[k] = p.by[k] / p.seconds
		}
		out[ph] = sh
	}
	return out
}
