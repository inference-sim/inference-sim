package latencykernel_test

import (
	"testing"

	. "github.com/inference-sim/inference-sim/substrate/kernel"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// The kernel places the target's input embedding on the last pipeline stage too exactly when the
// plan says the engine builds it there (plan.DraftPolicy.TargetEmbedOnLastStage, which vLLM's
// spec_decode_needs_target_embed decides, vllm/model_executor/models/utils.py:959-972@3b3ffc97),
// and decides nothing from the method's name. LAW: with Mistral Large 4's DSpark drafter at pp 2,
// stating it adds the embedding's table to the last stage and leaves the first stage as it was.
func TestTheLastStageHoldsTheTargetEmbedWhereThePlanSays(t *testing.T) {
	spec := func(in Inputs) Inputs {
		editInputsEngine(&in, func(e *engineconfig.Engine) {
			e.Speculative = &engineconfig.Speculative{Method: "dspark", NumSpecTokens: 5}
		})
		return in
	}
	at := func(on bool) []int64 {
		k := buildEditingPlan(t, spec(ppMistral(t, 2)), func(l *plan.Lowered) {
			l.Plan.Drafts.TargetEmbedOnLastStage = on
		})
		var w []int64
		for _, s := range k.PipelineStageMemory() {
			w = append(w, s.Fixed.Weights)
		}
		return w
	}
	off, on := at(false), at(true)
	if on[0] != off[0] {
		t.Errorf("the first stage's weights moved with the last stage's embedding: %d B against %d B", on[0], off[0])
	}
	// The embedding is a vocab x hidden table, split over the tensor-parallel ranks (VocabParallelEmbedding).
	g := ppMistral(t, 1).Model.Global
	if want := int64(g.VocabSize) * int64(g.HiddenSize) * 2 / 8; on[1]-off[1] != want {
		t.Errorf("the target embedding adds %d B to the last stage, want its bf16 table over tp 8, %d B",
			on[1]-off[1], want)
	}
}
