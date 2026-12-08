package latencykernel_test

import "testing"

// vLLM a3309b3138 builds the input embedding only on the first pipeline stage and the final norm
// and LM head only on the last (PPMissingLayer elsewhere) for the model classes that still built
// them on every stage, gpt_oss.py and qwen3_moe.py among them
// (vllm/model_executor/models/gpt_oss.py:473-479, 489@3b3ffc97; qwen3_moe.py:461-466, 479@3b3ffc97). The kernel places them
// so for every model (liftPipelineMemory). LAW: the stages' weights sum to the single-stage
// model's at the same TP, so neither is held twice; and the first and last stages differ by the
// embedding and the head.
func TestPipelineStagesHoldTheEmbeddingAndHeadOnce(t *testing.T) {
	for _, name := range []string{"gpt-oss-120b", "qwen3-30b-a3b"} {
		whole := build(t, ppInputs(t, name, 1)).FixedBytes().Weights
		for _, pp := range []int{2, 3} {
			var sum int64
			for _, s := range build(t, ppInputs(t, name, pp)).PipelineStageMemory() {
				sum += s.Fixed.Weights
			}
			// The weights are summed in floating point per stage, so allow a few bytes a stage.
			if d := sum - whole; d > int64(pp) || d < -int64(pp) {
				t.Errorf("%s pp %d: stages hold %d B of weights between them, the whole model %d B (%+d)",
					name, pp, sum, whole, d)
			}
		}
	}
}
