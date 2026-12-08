package latencykernel

import (
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// Kimi-K2.5's int4 routed experts on a B200 run FlashInfer's TRT-LLM MxInt4 MoE under SGLang. AISimulate's
// table of that kernel times a tp-8 layer of Kimi's geometry (7168 / 2048, top-8 of 384) at 1.33 ms for 8,192
// tokens, 60 routed layers 80 ms; SGLang's CI trace of the 8,192-token extend step shows 83 ms of routed-expert
// kernels. A plan that names the kernel prices the routed experts of a prefill step within a third of that;
// priced as another int4 kernel (Triton's WNA16, on the Marlin ramp) they cost about twice as much.
func TestKimiInt4ExpertsStatedAsTRTLLMMxInt4MatchTheKernelTable(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	prefill := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 8192, Computed: 0, PromptLen: 8192}}}
	moe := func(experts plan.KernelImpl) time.Duration {
		k := mustKernel(t, planCase(t, d, "kimi-k2.5", "b200", 1, "tp: 8, pp: 1, dp: 1", func(l *plan.Lowered) {
			l.Plan.MoE.Experts = experts
		}))
		return k.StepTime(prefill).PerClass[kernel.ClassGroupedMoE]
	}
	stated, unstated := moe(plan.ExpertsFlashInferTRTLLMMxInt4), moe(plan.KernelImpl{})
	t.Logf("routed experts of one 8192-token prefill: %v stated, %v unstated", stated, unstated)
	if lo, hi := 56*time.Millisecond, 107*time.Millisecond; stated < lo || stated > hi {
		t.Errorf("the stated TRT-LLM MxInt4 experts cost %v for an 8,192-token prefill; the kernel table gives about 80 ms and the CI trace 83 ms (accepted %v to %v)", stated, lo, hi)
	}
}

// The ramp belongs to the kernel and to the int4 format: a plan that states another experts kernel is priced as before.
func TestTRTLLMMxInt4RampIsReadOnlyWhenTheKernelIsStated(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	prefill := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 2048, Computed: 0, PromptLen: 2048}}}
	step := func(experts plan.KernelImpl) time.Duration {
		return mustKernel(t, planCase(t, d, "kimi-k2.5", "b200", 1, "tp: 8, pp: 1, dp: 1", func(l *plan.Lowered) {
			l.Plan.MoE.Experts = experts
		})).StepTime(prefill).NoOverlap
	}
	if a, b := step(plan.KernelImpl{Library: "triton", Variant: "fused_moe_kernel_gptq_awq"}), step(plan.KernelImpl{}); a != b {
		t.Errorf("a stated Triton WNA16 kernel is priced %v, want the unstated %v", a, b)
	}
	if a, b := step(plan.ExpertsFlashInferTRTLLMMxInt4), step(plan.KernelImpl{}); a == b {
		t.Errorf("stating the TRT-LLM MxInt4 kernel moved nothing: %v", a)
	}
}

// The kernel's weight stream runs at a fitted fraction of the derated HBM rate (gemm_hbm_eff_*). It sets the
// low-token plateau: AISimulate's table has a tp-8 Kimi layer at 0.35 ms for 64 tokens, where nearly every
// expert is read, and the fitted ramp gives about 0.27 ms; at the full derated rate the memory half alone is
// about 0.15 ms. A step with the rate dropped therefore lands well under the table.
func TestTRTLLMMxInt4WeightStreamRateSetsTheLowTokenPlateau(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	small := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 64, Computed: 0, PromptLen: 64}}}
	in := planCase(t, d, "kimi-k2.5", "b200", 1, "tp: 8, pp: 1, dp: 1", func(l *plan.Lowered) {
		l.Plan.MoE.Experts = plan.ExpertsFlashInferTRTLLMMxInt4
	})
	moe := mustKernel(t, in).StepTime(small).PerClass[kernel.ClassGroupedMoE]
	full := mustKernel(t, scaleEntry(in, "gemm_hbm_eff_mxint4_grouped_trtllm", 1/0.55)).StepTime(small).PerClass[kernel.ClassGroupedMoE]
	t.Logf("60 routed layers at 64 tokens: %v at the fitted rate, %v at the full derated rate", moe, full)
	if lo, hi := 13*time.Millisecond, 21*time.Millisecond; moe < lo || moe > hi {
		t.Errorf("routed experts of a 64-token step cost %v; the kernel table gives 60 x 0.35 ms = 21 ms and the fit about 16 ms (accepted %v to %v)", moe, lo, hi)
	}
	if full >= moe*85/100 {
		t.Errorf("raising the weight-stream rate to the full derated rate moved the routed experts from %v to %v; the rate is not read", moe, full)
	}
}

// A fraction of the HBM rate is in (0, 1]: an entry above 1 is refused, not clamped.
func TestTRTLLMMxInt4RefusesAWeightStreamRateOutsideZeroToOne(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := planCase(t, d, "kimi-k2.5", "b200", 1, "tp: 8, pp: 1, dp: 1", func(l *plan.Lowered) {
		l.Plan.MoE.Experts = plan.ExpertsFlashInferTRTLLMMxInt4
	})
	for _, f := range []float64{1.01 / 0.55, 2 / 0.55} { // zero and negative values are refused earlier, by the document validator
		if _, err := New(scaleEntry(in, "gemm_hbm_eff_mxint4_grouped_trtllm", f)); err == nil || !strings.Contains(err.Error(), "gemm_hbm_eff_mxint4_grouped_trtllm") {
			t.Errorf("a weight-stream rate of %.3g x 0.55: err %v, want a refusal naming gemm_hbm_eff_mxint4_grouped_trtllm", f, err)
		}
	}
}
