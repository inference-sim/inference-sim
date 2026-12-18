// Original to blis-vllm.

package lowering

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// roleQKNormWhole is the graph's QK norm whose weights span the whole projected width of q and k
// (the deriver's qk_norm_whole_rope), not one head.
const roleQKNormWhole = "qk_norm_whole_rope"

// qkNormVariancesBytesPerToken is what the reduction moves a token: the q and k variances, two fp32
// values ([T, 2] float32, flattened before tensor_model_parallel_all_reduce:
// model_executor/layers/minimax_rms_norm/rms_norm_tp.py:30-41@3b3ffc97).
const qkNormVariancesBytesPerToken = 2 * 4

// wholeWidthQKNormReductions is the all-reduce vLLM adds to each layer whose QK norm spans the whole
// width, at tp > 1 (MiniMaxText01RMSNormTP.forward_qkv: tp 1 normalizes locally, tp > 1 runs
// minimax_qk_norm_fusion, rms_norm_tp.py:393-420@3b3ffc97).
func wholeWidthQKNormReductions(kinds []model.LayerKind, tp int) []plan.AddedCollective {
	if tp <= 1 {
		return nil
	}
	var out []plan.AddedCollective
	for _, lk := range kinds {
		for _, n := range lk.Nodes {
			if n.Op == model.OpElementwise && n.Role == roleQKNormWhole {
				out = append(out, plan.AddedCollective{Section: plan.LayerSection(lk.ID), Op: string(model.OpAllReduce),
					BytesPerToken: qkNormVariancesBytesPerToken})
				break
			}
		}
	}
	return out
}
