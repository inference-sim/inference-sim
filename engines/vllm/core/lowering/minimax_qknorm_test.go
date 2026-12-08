// Original to blis-vllm.

package lowering

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
)

// MiniMax-M2's per-layer QK norm normalizes q and k over their whole projected width (use_qk_norm,
// qk_norm_type per_layer; the graph's qk_norm_whole_rope). At tp > 1 vLLM reduces the per-token
// variances, two fp32 values a token, across the tensor-parallel group (MiniMaxText01RMSNormTP.forward_qkv, minimax_qk_norm_fusion:
// model_executor/layers/minimax_rms_norm/rms_norm_tp.py:209-252, 393-420@3b3ffc97); at tp 1 it does
// not. The lowering adds that all-reduce to the layer kind at tp 8 and none at tp 1. At most 2048 tokens vLLM fuses the
// reduction and the norm into one Lamport kernel, which the plan prices apart, so the lowering names
// that substitution wherever the reduction runs.
func TestMiniMaxM2QKNormReducesAcrossTheTensorParallelGroup(t *testing.T) {
	for _, c := range []struct {
		parallel string
		runs     bool
	}{{"tp: 8, pp: 1, dp: 1", true}, {"tp: 1, pp: 1, dp: 1", false}} {
		l := lowered(t, where{"minimax-m2.5", "h200", c.parallel}, vllmsettings.Settings{})
		added := l.Plan.Collectives.Added
		want := plan.AddedCollective{Section: plan.LayerSection("attn_moe"), Op: "AllReduce", BytesPerToken: 8}
		if c.runs != (len(added) == 1 && added[0] == want) || (!c.runs && len(added) != 0) {
			t.Errorf("%s: the lowering adds %+v; want %+v: %v", c.parallel, added, want, c.runs)
		}
		named := false
		for _, n := range l.Notes {
			named = named || n.Name == "qk_norm_allreduce_fusion"
		}
		if named != c.runs {
			t.Errorf("%s: the fused-kernel substitution is named %v, want %v", c.parallel, named, c.runs)
		}
	}
}
