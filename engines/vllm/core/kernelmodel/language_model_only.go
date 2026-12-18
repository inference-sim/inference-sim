// Original to blis-vllm.

package kernelmodel

import (
	"strconv"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	sim "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"
)

// languageModelOnlyAssumptions is the rule for engine.language_model_only, which depends on the model.
//
// vLLM builds a MultiModalConfig only for a multimodal model (vllm/config/model.py:911-963@3b3ffc97,
// under supports_multimodal), so a text-only model is unaffected by the flag
// and every value is accepted. For a multimodal checkpoint, language_model_only true makes every
// modality's limit 0 (vllm/config/multimodal.py:730-734@3b3ffc97), and the model then wraps its
// vision tower and projector in no_init_weights with StageMissingLayer (_mark_tower_model,
// vllm/model_executor/models/interfaces.py:384-436@3b3ffc97; MiniMax-M3's vision_tower,
// vllm/models/minimax_m3/nvidia/model.py:1842@3b3ffc97; Kimi-K3's vision_tower and
// mm_projector, vllm/models/kimi_k3/nvidia/model.py:1800,1843@3b3ffc97): their weights are not loaded, and the
// scheduler gives the encoder no budget (vllm/v1/core/sched/scheduler.py:318-331@3b3ffc97).
//
// A catalog graph whose encoder section prices no tower (every tower of the source is listed under
// omitted, with the issue that tracks it; spec/model/encoder.go) holds the text decoder only, so the
// kernel's resident weights, KV blocks and step time are those of language_model_only true, with or
// without the key: true is accepted and changes no price. Unset or false is vLLM's default and keeps the
// tower resident, which the catalog does not price. Those runs are accepted, because refusing them would
// refuse every committed deployment of these models that does not state the key, and the substitution
// is recorded where the Result carries it: Provenance().Substitutions, a machine-readable entry naming the
// setting, what the deployment states and the mode that is priced, which a grade reads (the free text of
// EngineAssumptions reaches only the host's stderr). State language_model_only: true for the deployment
// the cost model prices.
func languageModelOnlySubstitution(g *model.Graph, e engineconfig.Engine, pp int) *sim.Substitution {
	if g == nil || (e.LanguageModelOnly != nil && *e.LanguageModelOnly) {
		return nil
	}
	stated := "unset"
	if e.LanguageModelOnly != nil {
		stated = "false"
	}
	if _, towered := g.ImageTower(); towered && pp > 1 {
		// vLLM builds the tower on the first pipeline stage only; the kernel prices a resident tower at
		// pipeline-parallel width 1 only (kernel/new.go refuses the other), so the lowering states none
		// (core/lowering/encoder.go) and the tower is the gap.
		return &sim.Substitution{Setting: "language_model_only", Stated: stated, Priced: "true",
			Reason: "vLLM keeps the vision tower resident on the first of the " + strconv.Itoa(pp) + " pipeline stages, and the " +
				"cost model prices a resident tower at pipeline-parallel width 1 only; the weights, KV blocks and step time are " +
				"those of language_model_only: true"}
	}
	// A graph with no encoder section is text-only, and one that prices a tower keeps it resident or
	// not as the key says (core/lowering/encoder.go): neither discloses anything.
	if g.Encoder == nil || g.PricesEncoder() {
		return nil
	}
	return &sim.Substitution{Setting: "language_model_only", Stated: stated, Priced: "true",
		Reason: g.Name + " is a multimodal checkpoint, so vLLM keeps its vision tower and projector resident and profiles the " +
			"encoder, which the catalog graph does not price (it holds the text decoder only); the weights, KV blocks and " +
			"step time are those of language_model_only: true"}
}

// languageModelOnlyAssumptions is the substitution as the human-readable assumption the host reports.
func languageModelOnlyAssumptions(g *model.Graph, e engineconfig.Engine, pp int) []string {
	s := languageModelOnlySubstitution(g, e, pp)
	if s == nil {
		return nil
	}
	return []string{s.Setting + " = " + s.Stated + ": " + s.Reason + ". State language_model_only: true for the deployment the cost model prices"}
}
