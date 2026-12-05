// Original to blis-sglang.

package sglang

import "github.com/inference-sim/inference-sim/substrate/contracts/engine"

// ClassPricer is a Pricer that also states where a batch's time goes by kernel class (engine.ClassTimed).
type ClassPricer interface {
	StepClassNanos(b engine.Batch) map[string]int64
}

// StepClassNanos implements engine.ClassTimed; nil when the pricer states none.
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
		if e.tier != nil {
			return max(t, e.StepTime(b)), c
		}
		return max(t, 1), c
	}
	return e.StepTime(b), e.StepClassNanos(b)
}
