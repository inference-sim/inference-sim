package latencykernel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// MiniMax-M2's gate is an fp32 GateLinear, whole on every rank (models/minimax_m2.py:110-117@3b3ffc97). Above the
// small-batch kernel vLLM runs it as bf16x3 on Hopper and Blackwell alike
// (vllm/model_executor/layers/fused_moe/router/gate_linear.py:361-376@3b3ffc97; the Hopper kernel came
// with vLLM 0076619a94, #61903, and before it a Hopper part ran F.linear on the fp32 weight, SGEMM on
// CUDA cores, about 12 ms for this step on H200). An 8,192-token prefill step's gate is 12.88 GFLOP a
// layer over 62 layers: a few milliseconds at a third of the BF16 peak. The gate's share of the step is
// the step less the same step on the graph without the router.
func TestFP32RouterGateRunsOnTheKernelVLLMPicks(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	prefill := kernel.Batch{Reqs: []kernel.ReqShape{{Scheduled: 8192, Computed: 0, PromptLen: 8192}}}
	decode := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 1, Computed: 4000, PromptLen: 4000}}}
	gate := func(chip string, b kernel.Batch) float64 {
		base := quantCase(t, d, "minimax-m2.5", chip)
		old := base
		old.Model = foldedMoE(t, base.Model)
		kNew, kOld := mustKernel(t, withoutDrafts(base)), mustKernel(t, withoutDrafts(old))
		n, o := kNew.StepTime(b), kOld.StepTime(b)
		return (n.PerResource[kernel.ResourceSM] - o.PerResource[kernel.ResourceSM]).Seconds() * 1e3
	}
	if h := gate("h200", prefill); h <= 0 || h > 6 {
		t.Errorf("the fp32 gate adds %.1f ms of compute to an 8,192-token prefill step on H200; bf16x3 is a few ms at most, SGEMM on CUDA cores 10-25 ms", h)
	}
	if b := gate("b200", prefill); b <= 0 || b > 2.5 {
		t.Errorf("the fp32 gate adds %.2f ms to the same step on B200; bf16x3 is a few ms at most", b)
	}
	if h := gate("h200", decode); h > 0.1 {
		t.Errorf("the fp32 gate adds %.3f ms of compute to a one-token decode step; the specialised kernel is weight-read bound", h)
	}
}
