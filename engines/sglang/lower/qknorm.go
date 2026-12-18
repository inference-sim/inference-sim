// Original to blis-sglang.

package lower

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// roleQKNormWhole is the graph's QK norm whose weights span the whole projected width of q and k
// (the deriver's qk_norm_whole_rope), not one head.
const roleQKNormWhole = "qk_norm_whole_rope"

// qkNormSumsBytesPerToken is what the reduction moves a token: the q and k sums of squares, two fp32
// values (rms_sumsq_serial's [B + B] float32 buffer, padded to a multiple of 4 values for the custom
// all-reduce: models/minimax_m2.py:202-220@c4af57ff; the padding is at most 3 values a step).
const qkNormSumsBytesPerToken = 2 * 4

// wholeWidthQKNormReductions is the all-reduce SGLang adds to each layer whose QK norm spans the whole
// width, where the attention is tensor-parallel. MiniMaxM2QKRMSNorm._forward_naive runs
// rms_sumsq_serial, attn_tp_all_reduce of the sums when attn_tp_size > 1, then rms_apply_serial
// (models/minimax_m2.py:461-474@c4af57ff), the path taken unless SGLANG_USE_FUSED_PARALLEL_QKNORM
// is set (:408; not modelled). Under attention data parallelism with one rank per attention group
// it runs no reduction.
func wholeWidthQKNormReductions(g *model.Graph, attnTP int) []plan.AddedCollective {
	if attnTP <= 1 {
		return nil
	}
	var out []plan.AddedCollective
	for _, lk := range g.LayerKinds {
		for _, n := range lk.Nodes {
			if n.Op == model.OpElementwise && n.Role == roleQKNormWhole {
				out = append(out, plan.AddedCollective{Section: plan.LayerSection(lk.ID), Op: string(model.OpAllReduce),
					BytesPerToken: qkNormSumsBytesPerToken})
				break
			}
		}
	}
	return out
}
