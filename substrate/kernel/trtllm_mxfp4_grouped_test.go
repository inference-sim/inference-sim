package latencykernel

import (
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// DeepSeek-V4's MXFP4 routed experts on a data-center Blackwell part run FlashInfer's TRT-LLM routed MoE
// (SGLang flashinfer_mxfp4, vLLM TrtLlmMxfp4ExpertsModular). AISimulate's table of it times a tp-8
// DeepSeek-V4-Pro layer at 23 us for one token on B300 and 300 us from 64 tokens; the dense NVFP4 ramp the
// experts were priced on had no floor and priced the layer at 4 us for one token. A decode step whose plan
// states the kernel therefore costs more than the same step with the kernel unstated, by about a floor per
// MoE layer; a plan that states another experts kernel is priced as before.
func TestBlackwellMXFP4ExpertsCarryTheTRTLLMKernelsFloor(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	decode := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 1, Computed: 1024, PromptLen: 1024}}}
	step := func(chip string, experts plan.KernelImpl) (time.Duration, *Kernel) {
		k := mustKernel(t, planCase(t, d, "deepseek-v4-pro", chip, 1, "tp: 4, pp: 1, dp: 1", func(l *plan.Lowered) {
			l.Plan.MoE.Experts = experts
			l.Plan.Batch.Requests = 64
			l.Plan.Graphs.Ceiling = 64
			l.Plan.Graphs.Buckets = []int{1, 2, 4, 8, 16, 32, 64}
			l.Plan.Graphs.Decode = plan.LaunchGraph
		}))
		return k.StepTime(decode).NoOverlap, k
	}
	noted := func(k *Kernel) bool {
		for _, a := range k.assumptions {
			if strings.HasPrefix(a.Name, "gemm_eps_max_mxfp4_grouped_trtllm") || a.Name == "moe_experts_kernel" {
				return true
			}
		}
		return false
	}
	for _, chip := range []string{"b200", "b300", "gb200-nvl72", "gb300"} {
		stated, ks := step(chip, plan.ExpertsFlashInferTRTLLMMXFP4)
		def, _ := step(chip, plan.KernelImpl{})
		other, ko := step(chip, plan.KernelImpl{Library: "deep_gemm"})
		gain := stated - def
		t.Logf("%s one decode: %v with the TRT-LLM kernel stated, %v unstated (+%v, %d layers)", chip, stated, def, gain, ks.plan.TotalLayers)
		// V4-Pro has 61 layers, 58 of them routed; the floor is 22-25 us and the unstated price carries ~4 us of
		// weight read that the stated one carries too, so the gain is at least 15 us a layer over 40 layers.
		if min := 40 * 15 * time.Microsecond; gain < min {
			t.Errorf("%s: the stated TRT-LLM experts cost %v more than the unstated price; a floor of about 25us a MoE layer is at least %v", chip, gain, min)
		}
		if noted(ks) {
			t.Errorf("%s: the stated kernel is fitted, yet the Result records an assumption for it: %v", chip, ks.assumptions)
		}
		if other != def {
			t.Errorf("%s: a plan that states another experts kernel is priced %v, want the unstated price %v", chip, other, def)
		}
		if !noted(ko) {
			t.Errorf("%s: another stated experts kernel records no assumption", chip)
		}
	}
}

// The ramp is the kernel's, so a weight format other than MXFP4 does not read it: NVFP4 experts on the same
// part stated as this kernel keep their own price.
func TestTRTLLMMXFP4RampIsReadOnlyForMXFP4Experts(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	decode := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 1, Computed: 1024, PromptLen: 1024}}}
	step := func(experts plan.KernelImpl) time.Duration {
		return mustKernel(t, planCase(t, d, "deepseek-v4-pro-nvfp4", "b300", 1, "tp: 4, pp: 1, dp: 1", func(l *plan.Lowered) {
			l.Plan.MoE.Experts = experts
		})).StepTime(decode).NoOverlap
	}
	if a, b := step(plan.ExpertsFlashInferTRTLLMMXFP4), step(plan.KernelImpl{}); a != b {
		t.Errorf("NVFP4 experts stated as the MXFP4 kernel are priced %v, want the unstated %v", a, b)
	}
}
