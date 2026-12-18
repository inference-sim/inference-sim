// Original to this repository.

package latencykernel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// DeepEP v2 runs one dispatch path at the pin whatever the graph mode: non-expanded, no CPU
// sync, receive capacity bounded by the DP-wide padded token count
// (DeepEPV2PrepareAndFinalize, vllm/model_executor/layers/fused_moe/prepare_finalize/
// deepep_v2.py, and its construction in all2all_utils.py:297-322@3b3ffc97; vLLM 7c1a90d091
// removed the enforce_eager-chosen expanded path). So an eager deployment is priced by the
// measured CUDA-graphs-on flags (deepep_v2_graph), the path it runs, never deepep_v2_eager.
func TestDeepEPV2RunsOnePathInEveryGraphMode(t *testing.T) {
	for _, m := range []struct {
		name          string
		decode, other graphMode
	}{
		{"eager", graphModeEager, graphModeEager},
		{"full and piecewise", graphModeFull, graphModePiecewise},
		{"full decode only", graphModeFull, graphModeEager},
	} {
		k := &Kernel{graphDecode: m.decode, graphOther: m.other}
		k.low.MoE.Dispatch = plan.DispatchDeepEPV2
		if got := k.deepEPVariant(); got != "deepep_v2_graph" {
			t.Errorf("%s: DeepEP v2 variant %q, want deepep_v2_graph", m.name, got)
		}
	}
}
