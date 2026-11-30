// Original to blis-vllm.

package vllmengine

import (
	"github.com/inference-sim/inference-sim/engines/vllm/core/kernelmodel"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// StepClassNanos implements core/vllm.ClassPricer: where the batch's time goes by kernel class, from the same shapes StepTime priced.
func (k kernelPricer) StepClassNanos(b engine.Batch) map[string]int64 {
	return k.m.StepClassNanosOfStep(shapes(b), b.SkipDrafts)
}

// StepClassNanosAcrossDP implements core/vllm.DPClassPricer: where each rank's time goes in one lockstep step, from the batches StepTimesAcrossDP prices.
func (k kernelPricer) StepClassNanosAcrossDP(ranks []engine.Batch) []map[string]int64 {
	in := make([][]kernelmodel.ReqShape, len(ranks))
	for i, b := range ranks {
		in[i] = shapes(b)
	}
	skip := len(ranks) > 0
	for _, b := range ranks {
		skip = skip && b.SkipDrafts
	}
	return k.m.StepClassNanosAcrossDPOfStep(in, skip)
}
