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

// StepTimeClasses implements core/vllm.ClassStepPricer: StepTime and StepClassNanos from the one estimate.
func (k kernelPricer) StepTimeClasses(b engine.Batch) (engine.Duration, map[string]int64) {
	t, c := k.m.StepTimeClassesOfStep(shapes(b), b.SkipDrafts)
	return engine.Duration(t), c
}

// StepTimesClassesAcrossDP implements core/vllm.DPClassStepPricer: StepTimesAcrossDP and StepClassNanosAcrossDP from the one estimate of each rank.
func (k kernelPricer) StepTimesClassesAcrossDP(ranks []engine.Batch) ([]engine.Duration, []map[string]int64) {
	in := make([][]kernelmodel.ReqShape, len(ranks))
	for i, b := range ranks {
		in[i] = shapes(b)
	}
	skip := len(ranks) > 0
	for _, b := range ranks {
		skip = skip && b.SkipDrafts
	}
	got, classes := k.m.StepTimesClassesAcrossDPOfStep(in, skip)
	out := make([]engine.Duration, len(got))
	for i, d := range got {
		out[i] = engine.Duration(d)
	}
	return out, classes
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
