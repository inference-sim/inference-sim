package latencykernel

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// servedExperts is the format a routed-expert node is served in where the engine quantizes the
// experts when it loads them (plan.MoEPlan.ServedExperts): Ergo-bf16 under vLLM's
// --quantization online --quantization-config '{"moe":"mxfp8"}' holds and computes its routed
// experts as MXFP8, one E8M0 byte per 32 weights (_ONLINE_SHORTHANDS / QUANT_KEY_NAMES "mxfp8",
// vllm/config/quantization.py:44-75@3b3ffc97), and every other weight as stored. ok is false for any
// other node, or when the plan states none.
func servedExperts(f plan.ServedFormat, n model.Node) (model.DType, *model.WeightScale, bool) {
	if f.DType == "" || n.Op != model.OpGroupedGEMM || n.IsSharedExpert() || n.Aliases != "" {
		return "", nil, false
	}
	var s *model.WeightScale
	if f.ScaleElements > 0 {
		s = &model.WeightScale{Elements: f.ScaleElements, Bytes: f.ScaleBytes}
	}
	return model.DType(f.DType), s, true
}
