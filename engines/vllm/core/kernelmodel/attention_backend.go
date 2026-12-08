// Original to blis-vllm.

package kernelmodel

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

	sim "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"
)

// attentionBackendPricedAs is the lowering's note for a stated attention backend that is not the one
// vLLM selects when none is stated, for some layer kind (core/lowering resolveAttentionBackends).
const attentionBackendPricedAs = "attention_backend_priced_as"

// attentionBackendSubstitution is the machine-readable form of that note: the layers run the stated
// backend, and the cost model prices them from the part's pooled attention pairs, which time vLLM's
// automatic selection, because no registry coefficient is keyed to the stated backend's kernels. A
// point priced so must not be graded as the stated deployment.
func attentionBackendSubstitution(low *plan.Lowered, stated string) *sim.Substitution {
	if low == nil {
		return nil
	}
	for _, n := range low.Notes {
		if n.Name == attentionBackendPricedAs {
			return &sim.Substitution{Setting: "attention_backend", Stated: stated, Priced: n.Value, Reason: n.Reason}
		}
	}
	return nil
}

// attentionBackendAssumptions is the same note as an assumption a reader sees.
func attentionBackendAssumptions(low *plan.Lowered) []string {
	if low == nil {
		return nil
	}
	var out []string
	for _, n := range low.Notes {
		if n.Name == attentionBackendPricedAs {
			out = append(out, "attention_backend: "+n.Value+": "+n.Reason)
		}
	}
	return out
}
