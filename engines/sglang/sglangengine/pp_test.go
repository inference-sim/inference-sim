// Original to blis-sglang.

package sglangengine

import (
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
)

// stagedKernel prices a pass as two pipeline stages.
type stagedKernel struct {
	fakeKernel
	stages []time.Duration
}

func (k stagedKernel) StepTime(kernel.Batch) kernel.StepEstimate {
	e := kernel.StepEstimate{}
	for _, d := range k.stages {
		e.Stages = append(e.Stages, kernel.StageEstimate{NoOverlap: d, Overlap: d})
		e.NoOverlap += d
	}
	return e
}

// A pipeline-parallel pass is split by stage as the kernel prices each stage's layers, in stage order,
// and the stages sum to the pass's StepTime (engine.Pipelined); a kernel with no stages gives one entry.
func TestAPipelinePassSplitsByStageAndSumsToItsStepTime(t *testing.T) {
	pr := &pricer{k: stagedKernel{stages: []time.Duration{3 * time.Millisecond, 5*time.Millisecond + 700*time.Microsecond}}}
	b := decodes(4)
	st := pr.StageTimes(b)
	if len(st) != 2 || st[0] != 3000 || st[1] != 5700 {
		t.Fatalf("stage times %v, want [3000 5700]", st)
	}
	if sum := st[0] + st[1]; sum != pr.StepTime(b) {
		t.Errorf("stages sum to %d, StepTime is %d", sum, pr.StepTime(b))
	}
	one := (&pricer{k: stagedKernel{}}).StageTimes(b)
	if len(one) != 1 || one[0] != 1 {
		t.Errorf("a kernel with no stages: %v, want the one StepTime", one)
	}
	var _ engine.Pipelined = ppEngine{}
}
