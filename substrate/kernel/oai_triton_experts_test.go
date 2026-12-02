package latencykernel

import (
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// gpt-oss's MXFP4 experts run vLLM's monolithic OpenAI Triton kernel on a Hopper part, which has its own ramp and
// per-layer floor in the registry (gemm_*_w4a16_mxfp4_grouped_oai_triton). A few-token decode step then pays each
// layer's measured floor that the Marlin ramp the experts were priced on before does not charge, so the step costs
// more than with the kernel unstated, and the price reads the kernel's own entries. Only where the plan states the
// kernel: a plan that states none, a part with no entry and a stated kernel the registry has no ramp for are priced as
// before, to the nanosecond.
func oaiStep(t *testing.T, d *load.Data, chip string, n int, impl plan.KernelImpl) (time.Duration, *Kernel) {
	t.Helper()
	k := mustKernel(t, planCase(t, d, "gpt-oss-120b", chip, 1, "tp: 4, pp: 1, dp: 1", func(l *plan.Lowered) {
		l.Plan.MoE.Experts = impl
		l.Plan.Batch.Requests = 128
		l.Plan.Graphs.Ceiling = 128
		l.Plan.Graphs.Buckets = []int{1, 2, 4, 8, 16, 32, 64, 128}
		l.Plan.Graphs.Decode = plan.LaunchGraph
	}))
	b := kernel.Batch{DecodeThreshold: 1}
	for range n {
		b.Reqs = append(b.Reqs, kernel.ReqShape{Scheduled: 1, Computed: 1024, PromptLen: 1024})
	}
	return k.StepTime(b).NoOverlap, k
}

func TestOAITritonExpertsMovePricesOnlyWhereTheyApply(t *testing.T) {
	d := mustEmbedded(t)
	// A part with no entry (and not Hopper): the stated kernel changes nothing.
	for _, n := range []int{1, 8} {
		a, _ := oaiStep(t, d, "b200", n, plan.ExpertsOAITritonMxfp4)
		b, _ := oaiStep(t, d, "b200", n, plan.KernelImpl{})
		if a != b {
			t.Errorf("b200, %d decodes: the OAI Triton kernel prices the step at %v, unstated at %v", n, a, b)
		}
	}
	// A kernel the registry has no ramp for is priced by the weight format, as unstated.
	other := plan.KernelImpl{Library: "deep_gemm", Variant: "grouped_experts"}
	a, _ := oaiStep(t, d, "h200", 4, other)
	b, _ := oaiStep(t, d, "h200", 4, plan.KernelImpl{})
	if a != b {
		t.Errorf("an unknown experts kernel prices the step at %v, unstated at %v", a, b)
	}
}

// The entry's absence leaves the price where it was: removing the family from a registry copy prices the stated kernel
// exactly as the unstated one, the Marlin ramp's price.
func TestOAITritonExpertsWithoutTheirEntriesArePricedAsBefore(t *testing.T) {
	dropped := mustEmbedded(t)
	set, err := dropped.CoefficientSet("cost-model-primitives")
	if err != nil {
		t.Fatal(err)
	}
	kept := set.Coefficients[:0]
	for _, e := range set.Coefficients {
		if !strings.HasSuffix(e.Name, "_w4a16_mxfp4_grouped_oai_triton") {
			kept = append(kept, e)
		}
	}
	if len(kept) == len(set.Coefficients) {
		t.Fatal("the registry carries no oai_triton entry to remove")
	}
	set.Coefficients = kept
	for _, n := range []int{1, 4, 64} {
		stated, _ := oaiStep(t, dropped, "h200", n, plan.ExpertsOAITritonMxfp4)
		unstated, _ := oaiStep(t, dropped, "h200", n, plan.KernelImpl{})
		if stated != unstated {
			t.Errorf("%d decodes with the entries absent: stated %v, unstated %v", n, stated, unstated)
		}
	}
}

// A step is never shorter with more decodes: the floor does not break the step price's monotonicity in the batch.
func TestOAITritonExpertsStepPriceIsMonotoneInTheBatch(t *testing.T) {
	d := mustEmbedded(t)
	for _, chip := range []string{"h100", "h200"} {
		var prev time.Duration
		for n := 1; n <= 128; n++ {
			cur, _ := oaiStep(t, d, chip, n, plan.ExpertsOAITritonMxfp4)
			if cur < prev {
				t.Fatalf("%s: %d decodes cost %v, fewer cost %v", chip, n, cur, prev)
			}
			prev = cur
		}
	}
}
