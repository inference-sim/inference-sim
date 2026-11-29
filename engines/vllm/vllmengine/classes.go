// Original to blis-vllm.

package vllmengine

import "github.com/inference-sim/inference-sim/substrate/contracts/engine"

// StepClassNanos implements core/vllm.ClassPricer: where the batch's time goes by kernel class, from the same shapes StepTime priced.
func (k kernelPricer) StepClassNanos(b engine.Batch) map[string]int64 {
	return k.m.StepClassNanosOfStep(shapes(b), b.SkipDrafts)
}
