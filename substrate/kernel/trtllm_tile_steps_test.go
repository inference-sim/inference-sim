package latencykernel

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// FlashInfer's TRT-LLM MXFP4 MoE steps up in time once each expert receives more than about 8 tokens, and again past
// about 200, where the kernel changes tile configuration (AISimulate's tables, every geometry; V4-Pro tp 8 on B200:
// 311 us at 512 tokens, 452 us at 768). The registry carries the two breaks and factors; a step's time below the first
// break must not move when they are removed and above it must be lower without them, by about the factor.
func withoutTileSteps(in Inputs) Inputs {
	out := make([]*coefficient.Set, len(in.Coefficients))
	for i, s := range in.Coefficients {
		c := *s
		c.Coefficients = nil
		for _, e := range s.Coefficients {
			if !strings.Contains(e.Name, "_tile_") {
				c.Coefficients = append(c.Coefficients, e)
			}
		}
		out[i] = &c
	}
	in.Coefficients = out
	return in
}

func TestTRTLLMMXFP4TileStepsRaiseTheTimeOncePastTheirBreaks(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	decode := func(n int) kernel.Batch {
		b := kernel.Batch{DecodeThreshold: 1}
		for range n {
			b.Reqs = append(b.Reqs, kernel.ReqShape{Scheduled: 1, Computed: 1024, PromptLen: 1024})
		}
		return b
	}
	for _, chip := range []string{"b200", "b300", "gb200-nvl72", "gb300"} {
		in := planCase(t, d, "deepseek-v4-pro", chip, 1, "tp: 4, pp: 1, dp: 1", func(l *plan.Lowered) {
			l.Plan.MoE.Experts = plan.ExpertsFlashInferTRTLLMMXFP4
			l.Plan.Batch.Requests = 2048
			l.Plan.Graphs.Ceiling = 2048
			l.Plan.Graphs.Buckets = []int{1, 8, 64, 256, 512, 1024, 2048}
			l.Plan.Graphs.Decode = plan.LaunchGraph
		})
		with, without := mustKernel(t, in), mustKernel(t, withoutTileSteps(in))
		// V4-Pro routes 6 of 384 experts: 8.5 tokens an expert is 544 tokens, 200 is 12,800.
		for _, c := range []struct {
			n    int
			past bool
		}{{64, false}, {256, false}, {1024, true}, {2048, true}} {
			a, b := with.StepTime(decode(c.n)).NoOverlap, without.StepTime(decode(c.n)).NoOverlap
			t.Logf("%s %d decode tokens: with steps %v, without %v", chip, c.n, a, b)
			if !c.past && a != b {
				t.Errorf("%s: %d tokens (below the first break) cost %v with the tile steps and %v without", chip, c.n, a, b)
			}
			if c.past && a <= b {
				t.Errorf("%s: %d tokens (past the first break) cost %v with the tile steps and %v without: the step is not priced", chip, c.n, a, b)
			}
		}
	}
}
