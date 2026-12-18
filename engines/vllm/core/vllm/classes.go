// Original to blis-vllm.

package vllm

import "github.com/inference-sim/inference-sim/substrate/contracts/engine"

// ClassPricer is a Pricer that also states where a batch's time goes by kernel class (engine.ClassTimed).
type ClassPricer interface {
	StepClassNanos(b engine.Batch) map[string]int64
}

// StepClassNanos implements engine.ClassTimed; nil when the pricer states none. A data-parallel group states its classes at its slowest rank, like its time (its StepClassNanos below).
func (e *Engine) StepClassNanos(b engine.Batch) map[string]int64 {
	if p, ok := e.pricer.(ClassPricer); ok {
		return p.StepClassNanos(b)
	}
	return nil
}

// ClassStepPricer is a ClassPricer that prices a batch and states its class times from one estimate.
type ClassStepPricer interface {
	StepTimeClasses(b engine.Batch) (engine.Duration, map[string]int64)
}

// StepTimeClasses implements engine.ClassPriced: the step's price (StepTime) and its class times (StepClassNanos), from one estimate when the pricer can give both.
func (e *Engine) StepTimeClasses(b engine.Batch) (engine.Duration, map[string]int64) {
	if p, ok := e.pricer.(ClassStepPricer); ok {
		t, c := p.StepTimeClasses(b)
		return max(t, 1), c
	}
	return e.StepTime(b), e.StepClassNanos(b)
}

// DPClassPricer is a DPPricer that also states where each rank's time goes in a lockstep step.
type DPClassPricer interface {
	StepClassNanosAcrossDP(ranks []engine.Batch) []map[string]int64
}

// DPClassStepPricer is a DPClassPricer that prices a lockstep step and states each rank's class times from one estimate of each rank.
type DPClassStepPricer interface {
	StepTimesClassesAcrossDP(ranks []engine.Batch) ([]engine.Duration, []map[string]int64)
}

// StepTimeClasses implements engine.ClassPriced for the group: the step's price (StepTime) and its class times (StepClassNanos), from one estimate of each rank when the pricer can give both.
func (g *DPGroup) StepTimeClasses(b engine.Batch) (engine.Duration, map[string]int64) {
	p, ok := g.pricer.(DPClassStepPricer)
	if !ok {
		return g.StepTime(b), g.StepClassNanos(b)
	}
	times, ranks := p.StepTimesClassesAcrossDP(g.rankBatches(b))
	var worst engine.Duration
	for _, d := range times {
		worst = max(worst, d)
	}
	return max(worst, 1), slowestClasses(ranks)
}

// StepClassesAcrossDP states each rank's class times for one lockstep step, from one estimate
// of each rank when the pricer can give both (DPClassStepPricer), else each rank's alone
// (DPClassPricer); nil for a pricer that states none. kickGroup records each rank's own times
// on that rank's own ledger, beside the group's slowest-rank figure (StepTimeClasses).
func (g *DPGroup) StepClassesAcrossDP(b engine.Batch) []map[string]int64 {
	per := g.rankBatches(b)
	if p, ok := g.pricer.(DPClassStepPricer); ok {
		_, ranks := p.StepTimesClassesAcrossDP(per)
		return ranks
	}
	if p, ok := g.pricer.(DPClassPricer); ok {
		return p.StepClassNanosAcrossDP(per)
	}
	return nil
}

// StepClassNanos implements engine.ClassTimed for the group: the step takes the slowest rank's time, so its classes are the slowest rank's (the rank whose class times sum highest; the first
// of equals). nil when the pricer states none.
func (g *DPGroup) StepClassNanos(b engine.Batch) map[string]int64 {
	per := g.rankBatches(b)
	var ranks []map[string]int64
	if p, ok := g.pricer.(DPClassPricer); ok {
		ranks = p.StepClassNanosAcrossDP(per)
	} else if p, ok := g.pricer.(ClassPricer); ok {
		for _, rb := range per {
			if len(rb.Reqs) > 0 {
				ranks = append(ranks, p.StepClassNanos(rb))
			}
		}
	}
	return slowestClasses(ranks)
}

// slowestClasses is the class times of the rank whose class times sum highest; the first of equals.
func slowestClasses(ranks []map[string]int64) map[string]int64 {
	var best map[string]int64
	var bestSum int64
	for _, r := range ranks {
		var s int64
		for _, v := range r {
			s += v
		}
		if s > bestSum {
			best, bestSum = r, s
		}
	}
	return best
}
