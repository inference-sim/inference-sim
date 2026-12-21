package latencykernel

import (
	"fmt"
	"slices"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

func xpuPreflight(in Inputs) error {
	if in.Chip.EffectivePlatform() != "xpu" {
		return nil
	}
	p := in.Deployment.Pools[in.PoolIndex]
	pl, low := p.Parallel, in.Lowered.Plan
	if in.Scenario.Engine == nil || in.Scenario.Engine.Kind != "vllm" {
		return fmt.Errorf("B60 XPU supports only the vLLM engine")
	}
	if p.Role != deployment.RoleColocated || in.Deployment.StatesPDTransfer() {
		return fmt.Errorf("B60 XPU supports only aggregated deployments; P/D disaggregation is not supported")
	}
	if in.Chip.Name != "b60" ||
		(pl.TP != 1 && pl.TP != 2 && pl.TP != 4) || pl.PP != 1 || pl.DP != 1 || pl.PCP > 1 || pl.DCP > 1 ||
		low.Collectives.MoEDispatches || low.Collectives.SequenceParallelModel || in.Draft != nil ||
		in.Deployment.StatesOffload() {
		return fmt.Errorf("XPU pricing requires B60, TP 1/2/4, PP=DP=1, no expert or context parallelism, offload or draft")
	}
	if in.Model.Global.WeightDType != model.DTypeBF16 ||
		in.Model.Speculator != nil || in.Model.Encoder != nil {
		return fmt.Errorf("XPU pricing requires a dense BF16 decoder without a speculator or encoder")
	}
	if pl.TP > 1 && low.Collectives.AllReduce != plan.AllReduceXCCL {
		return fmt.Errorf("XPU tensor parallelism requires the engine to state the XCCL collective backend")
	}
	var unsupported string
	in.Model.EachNode(func(at string, n model.Node) {
		if n.WeightDType != "" && n.WeightDType != model.DTypeBF16 {
			unsupported = at
			return
		}
		switch n.Op {
		case model.OpGEMM, model.OpGather, model.OpElementwise, model.OpAllReduce:
		case model.OpAttention:
			if n.AttentionKind != model.AttentionGQA {
				unsupported = at
			}
		default:
			unsupported = at
		}
	})
	if unsupported != "" {
		return fmt.Errorf("XPU pricing has no primitive qualification for %s", unsupported)
	}
	if low.Graphs.Decode != plan.LaunchEager || low.Graphs.Other != plan.LaunchEager ||
		low.Cache.ElementBytes != 2 || low.WeightFormat != "bf16" ||
		(low.InFlight != 1 && low.InFlight != 2) ||
		low.Microbatch || low.Drafts.Enabled() {
		return fmt.Errorf("XPU pricing requires eager BF16 with in-flight 1/2, no microbatching or drafts")
	}
	if low.PageTokens <= 0 || low.Batch.Requests <= 0 || low.Batch.Tokens <= 0 || low.MaxContext <= 0 {
		return fmt.Errorf("XPU pricing requires positive KV page size, batch limits and context length")
	}
	return nil
}

func platformCoefficients(sets []*coefficient.Set, chip hardware.Chip) []*coefficient.Set {
	if chip.EffectivePlatform() != "xpu" {
		return sets
	}
	out := make([]*coefficient.Set, 0, len(sets))
	for _, s := range sets {
		copy := *s
		copy.Coefficients = nil
		for _, e := range s.Coefficients {
			if slices.Contains(e.Scope.Hardware, chip.Name) ||
				(len(e.Scope.Hardware) == 0 && len(e.Scope.Fabric) > 0) {
				copy.Coefficients = append(copy.Coefficients, e)
			}
		}
		out = append(out, &copy)
	}
	return out
}

func (k *Kernel) checkXPUStep(b kernel.Batch) {
	if k.chip.EffectivePlatform() == "xpu" && b.SMBudget != 0 {
		panic("XPU pricing cannot interpret a CUDA SM budget")
	}
}
