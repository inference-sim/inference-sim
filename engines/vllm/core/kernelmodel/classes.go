// Original to blis-vllm.

package kernelmodel

import "github.com/inference-sim/inference-sim/substrate/contracts/kernel"

// ClassNanos is a step estimate's time by kernel class, in nanoseconds keyed by the class's name; nil when the estimate states none.
func ClassNanos(e kernel.StepEstimate) map[string]int64 {
	if len(e.PerClass) == 0 {
		return nil
	}
	out := make(map[string]int64, len(e.PerClass))
	for c, d := range e.PerClass {
		out[string(c)] = d.Nanoseconds()
	}
	return out
}

// StepTimeClassesOfStep is the batch's price (StepTimeOfStep) and where it goes by kernel class (StepClassNanosOfStep), from the one estimate.
func (m *Model) StepTimeClassesOfStep(reqs []ReqShape, skipDrafts bool) (int64, map[string]int64) {
	b := m.replay.tail(kernel.Batch{Reqs: reqs, DecodeThreshold: m.decodeThreshold, SMBudget: m.smBudget, SkipDrafts: skipDrafts})
	e := m.k.StepTime(b)
	return max(1, ticks(e.NoOverlap)), ClassNanos(e)
}

// StepClassNanosOfStep is where the time of the batch goes, by kernel class: the same batch StepTimeOfStep prices, its estimate's PerClass (design section 9.5). A pure function of the batch.
func (m *Model) StepClassNanosOfStep(reqs []ReqShape, skipDrafts bool) map[string]int64 {
	b := m.replay.tail(kernel.Batch{Reqs: reqs, DecodeThreshold: m.decodeThreshold, SMBudget: m.smBudget, SkipDrafts: skipDrafts})
	return ClassNanos(m.k.StepTime(b))
}
