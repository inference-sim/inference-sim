// Original to blis-vllm.

package vllm

import "github.com/inference-sim/inference-sim/substrate/contracts/engine"

// ClassPricer is a Pricer that also states where a batch's time goes by kernel class (engine.ClassTimed).
type ClassPricer interface {
	StepClassNanos(b engine.Batch) map[string]int64
}

// StepClassNanos implements engine.ClassTimed; nil when the pricer states none. A data-parallel group does not implement it: its step is the slowest rank's, and the group's classes are not yet stated.
func (e *Engine) StepClassNanos(b engine.Batch) map[string]int64 {
	if p, ok := e.pricer.(ClassPricer); ok {
		return p.StepClassNanos(b)
	}
	return nil
}

// DPClassPricer is a DPPricer that also states where each rank's time goes in a lockstep step.
type DPClassPricer interface {
	StepClassNanosAcrossDP(ranks []engine.Batch) []map[string]int64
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
