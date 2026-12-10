// Original to blis-vllm.
// Moved from blis-substrate's kernel/pipeline.go (ppIndices), where the cost model partitioned the
// layers itself.

package lowering

import "github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

// ppStages is get_pp_indices (vllm/distributed/utils.py:211-265@3b3ffc97) without
// VLLM_PP_LAYER_PARTITION, which a deployment cannot state: the layers [start, end) each pipeline
// stage holds. Every stage gets layers/pp layers, and the remainder goes to the stages from the
// second last backwards. Pipeline parallelism of one holds no stages.
func ppStages(layers, pp int) []plan.LayerSpan {
	if pp <= 1 {
		return nil
	}
	parts := make([]int, pp)
	for i := range parts {
		parts[i] = layers / pp
	}
	if rem := layers % pp; rem > 0 {
		for i := 2; i < rem+2; i++ {
			parts[pp-i]++
		}
	}
	out := make([]plan.LayerSpan, pp)
	start := 0
	for i, n := range parts {
		out[i] = plan.LayerSpan{Start: start, End: start + n}
		start += n
	}
	return out
}
