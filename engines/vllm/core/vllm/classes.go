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
