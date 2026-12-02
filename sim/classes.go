// sim/classes.go: where the executed steps' time went, by kernel class (design section 9.5, VAL-16). The engine driver records each step it executes beside the busy ledger; an engine that states
// its steps' class times (engine.ClassTimed) is asked for each one, and the ledger reports, per phase (decode, prefill, mixed), each class's share of the steps' time over an interval.
package sim

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// The phases a step is reported in: its scheduled tokens are all decode, all prefill, or both.
const (
	PhaseDecode  = "decode"
	PhasePrefill = "prefill"
	PhaseMixed   = "mixed"
)

// classStep is one executed step: when it ran, its phase, and where its class times start in the ledger's arrays; they end where the next step's start (or at the arrays' end).
type classStep struct {
	startUs, endUs int64
	off            uint32
	phase          uint8
}

// ClassLedger is an instance's executed steps' class times, in the order the engine started them. The times are kept as one run of (class, nanoseconds) pairs per step in two shared arrays, not
// a map per step, so a step costs a few words however long the run is.
type ClassLedger struct {
	steps []classStep
	ids   []uint16
	nanos []int64
	end   int64
	// names is the class names seen, in first-seen order, so the report lists them stably; index maps a name to its place.
	names []string
	index map[string]uint16
}

var phaseNames = [...]string{PhaseDecode, PhasePrefill, PhaseMixed}

func phaseIndex(ph string) uint8 {
	for i, n := range phaseNames {
		if n == ph {
			return uint8(i)
		}
	}
	panic("sim: unknown step phase " + ph)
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
	l.add(b, c.StepClassNanos(b), start, end)
}

// RecordNanos is Record for class times the caller already has, from the estimate that priced the step (engine.ClassPriced); nil or empty times record nothing.
func (l *ClassLedger) RecordNanos(b engine.Batch, nanos map[string]int64, start, end int64) {
	start = max(start, l.end)
	if end <= start {
		return
	}
	l.add(b, nanos, start, end)
}

func (l *ClassLedger) add(b engine.Batch, nanos map[string]int64, start, end int64) {
	if len(nanos) == 0 {
		return
	}
	if l.index == nil {
		l.index = map[string]uint16{}
	}
	l.steps = append(l.steps, classStep{startUs: start, endUs: end, off: uint32(len(l.ids)), phase: phaseIndex(PhaseOf(b))})
	for k, v := range nanos {
		id, seen := l.index[k]
		if !seen {
			id = uint16(len(l.names))
			l.index[k] = id
			l.names = append(l.names, k)
		}
		l.ids = append(l.ids, id)
		l.nanos = append(l.nanos, v)
	}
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
		by             []float64 // by class id
		has            []bool
	}
	var got [len(phaseNames)]*acc
	for i, s := range l.steps {
		a, z := max(s.startUs, startUs), min(s.endUs, endUs)
		if z <= a {
			continue
		}
		frac := float64(z-a) / float64(s.endUs-s.startUs)
		dur := float64(float64(z-a) * 1e-6) // float64(): no fused multiply-add into p.seconds, so every platform sums the same bits (X6)
		hi := len(l.ids)
		if i+1 < len(l.steps) {
			hi = int(l.steps[i+1].off)
		}
		ids, vals := l.ids[s.off:hi], l.nanos[s.off:hi]
		var total float64
		for _, v := range vals {
			total += float64(v)
		}
		if total <= 0 {
			continue
		}
		p := got[s.phase]
		if p == nil {
			p = &acc{by: make([]float64, len(l.names)), has: make([]bool, len(l.names))}
			got[s.phase] = p
		}
		p.steps += frac
		p.seconds += dur
		for j, id := range ids {
			p.has[id] = true
			p.by[id] += dur * float64(vals[j]) / total
		}
	}
	out := map[string]ClassShares{}
	for ph, p := range got {
		if p == nil {
			continue
		}
		sh := ClassShares{Steps: p.steps, Seconds: p.seconds, Shares: map[string]float64{}}
		for id, name := range l.names {
			if p.has[id] {
				sh.Shares[name] = p.by[id] / p.seconds
			}
		}
		out[phaseNames[ph]] = sh
	}
	return out
}
