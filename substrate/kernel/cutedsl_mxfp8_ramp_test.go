package latencykernel

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// On a compute-capability-10 part a dense MXFP8 linear runs vLLM's FlashInfer CuteDSL kernel (first of
// _POSSIBLE_MXFP8_KERNELS, model_executor/kernels/linear/__init__.py:594-604@0fda86a3), which reaches about half
// the FP8 peak where the FP8 ramp (CUTLASS per-tensor FP8, 0.77 to 0.81) it was priced on reaches four fifths.
// These tests price MiniMax-M3 MXFP8 on the registry as committed and on the same registry with the CuteDSL
// entries removed, which is the FP8 ramp alone.

func isCuteDSLMXFP8(e coefficient.Entry) bool {
	return strings.HasSuffix(e.Name, "_mxfp8_cutedsl")
}

func withoutCuteDSLRamp(in Inputs) Inputs {
	out := make([]*coefficient.Set, len(in.Coefficients))
	for i, s := range in.Coefficients {
		c := *s
		c.Coefficients = nil
		for _, e := range s.Coefficients {
			if !isCuteDSLMXFP8(e) {
				c.Coefficients = append(c.Coefficients, e)
			}
		}
		out[i] = &c
	}
	in.Coefficients = out
	return in
}

func TestBlackwellDenseMXFP8PricesOnTheCuteDSLRampNotTheFP8Ramp(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	for _, chip := range []string{"b200", "b300"} {
		in := quantCase(t, d, "minimax-m3-mxfp8", chip)
		got, bound := mustKernel(t, in), mustKernel(t, withoutCuteDSLRamp(in))
		for _, n := range []int{512, 2048, 8192} {
			g, b := prefillSeconds(got, n), prefillSeconds(bound, n)
			t.Logf("%s prefill %d tokens: CuteDSL ramp %.4g s, FP8 ramp %.4g s, ratio %.3f", chip, n, g, b, g/b)
			if g <= b {
				t.Errorf("%s: a %d-token prefill costs %.4g s on the CuteDSL ramp and %.4g s on the FP8 ramp; the kernel reaches less of the peak, so it must cost more", chip, n, g, b)
			}
		}
		// A decode step is bound by the FP8 weight read, which the ramp does not touch.
		g, b := decodeSeconds(got, 4), decodeSeconds(bound, 4)
		if g < b*0.90 || g > b*1.10 {
			t.Errorf("%s: a 4-request decode step costs %.4g s on the CuteDSL ramp and %.4g s on the FP8 ramp; the weight read dominates, so they must agree within a tenth", chip, g, b)
		}
		for _, a := range got.assumptions {
			if strings.Contains(a.Name, "mxfp8_cutedsl") {
				t.Errorf("%s: the fitted CuteDSL ramp is recorded as an assumption: %+v", chip, a)
			}
		}
		named := false
		for _, a := range mustKernel(t, withoutCuteDSLRamp(in)).assumptions {
			named = named || strings.Contains(a.Name, "mxfp8_cutedsl")
		}
		if !named {
			t.Errorf("%s: pricing on the FP8 ramp for want of the CuteDSL entries is not named in the Result", chip)
		}
	}
}

// A part the registry has no CuteDSL rows for (the Grace Blackwell parts) prices MXFP8 on the FP8 ramp and says so.
func TestGraceBlackwellDenseMXFP8NamesTheFP8RampFallback(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	k := mustKernel(t, quantCase(t, d, "minimax-m3-mxfp8", "gb200-nvl72"))
	named := false
	for _, a := range k.assumptions {
		named = named || (strings.Contains(a.Name, "mxfp8_cutedsl") && strings.Contains(a.Scope, "fp8"))
	}
	if !named {
		t.Errorf("gb200-nvl72 MXFP8 priced on the FP8 ramp without naming it: %+v", k.assumptions)
	}
}
