package latencykernel

import (
	"math"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// A gated-delta-rule layer's prefill on an engine that runs the FLA Triton chunk kernels takes, on an h200 at tensor-parallel width 8, 297 us a layer
// at 8,192 tokens and 137 us at 4,096 in the SGLang CI traces (the per-layer time of the chunk kernels of Qwen3.5-397B). The plan says which kernel the
// engine runs (PoolPlan.RecurrentPrefill); stated "triton" the layer is priced from the measured chunk form, and not stated it is priced as it was, so an
// engine that does not say keeps its prices.
func TestAGatedDeltaRulePrefillIsPricedFromTheChunkKernelsOnlyWhenTheEngineStatesThem(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	price := func(kernel string, tokens int) float64 {
		in := planCase(t, d, "qwen3.5-397b-a17b-fp8", "h200", 1, "tp: 8, pp: 1, dp: 1", nil)
		in.Lowered.Plan.RecurrentPrefill = plan.RecurrentPrefillKernel(kernel)
		k := mustKernel(t, in)
		for i := range k.plan.Layers {
			l := &k.plan.Layers[i]
			if l.RecurrentKind == "" {
				continue
			}
			return k.recurrentSeconds(l, &stepShape{prefillTokens: tokens}) * 1e6
		}
		t.Fatal("no recurrent layer in the plan")
		return 0
	}
	for _, c := range []struct {
		tokens  int
		traceUS float64
	}{{8192, 297}, {4096, 137}} {
		got, unstated := price("triton", c.tokens), price("", c.tokens)
		t.Logf("%d tokens: %.0f us stated, %.0f us unstated, traced %.0f us", c.tokens, got, unstated, c.traceUS)
		if math.Abs(got/c.traceUS-1) > 0.35 {
			t.Errorf("%d tokens: a layer's chunk kernels are priced at %.0f us; the CI traces give %.0f us (accepted within 35 percent: the trace times the chunk kernels alone, the priced layer carries its short convolution too)", c.tokens, got, c.traceUS)
		}
		if unstated >= got*0.8 {
			t.Errorf("%d tokens: an engine that does not state the kernel is priced at %.0f us, the same as one that states the Triton chunk kernels (%.0f us): the statement changes nothing", c.tokens, unstated, got)
		}
	}
}
