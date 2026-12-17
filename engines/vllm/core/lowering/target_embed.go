// Original to blis-vllm.

package lowering

// targetEmbedOnLastStage is whether, under pipeline parallelism, the target builds its input
// embedding on the last stage too, for the drafter there: spec_decode_needs_target_embed, true
// when the speculator reads the target's hidden states and the drafter's class may reuse the
// target's embedding (has_own_embed_tokens, registry.py:1087), on the last of more than one stage
// (vllm/model_executor/models/utils.py:959-972@3b3ffc97). A target builds it there only where its
// model code asks that function; every other target builds it on the first stage alone.
//
// Every method BLIS lowers that drafts from the target's hidden states (eagle, eagle3, mtp,
// dflash, dspark) has uses_target_hidden_states (v1/worker/gpu/spec_decode/eagle/config.py:40@3b3ffc97,
// mtp/config.py:19@3b3ffc97, dflash/config.py:19@3b3ffc97, dspark/config.py:30@3b3ffc97); ngram, suffix and
// draft_model do not (speculator_config.py:47@3b3ffc97). Every EAGLE, DFlash and DSpark drafter class has
// has_own_embed_tokens, through SupportsEagleBase (interfaces.py:1619-1630@3b3ffc97) or its own
// body (deepseek_v41/nvidia/dspark.py:347@3b3ffc97, kimi_k3/nvidia/dspark_mla.py:448@3b3ffc97); an MTP
// drafter has it only where mtpMayUseTargetEmbed says.
func targetEmbedOnLastStage(arch, method string) bool {
	switch method {
	case "eagle", "eagle3", "dflash", "dspark":
	case "mtp":
		if !mtpMayUseTargetEmbed[arch] {
			return false
		}
	default:
		return false
	}
	return buildsTargetEmbedForDrafter[arch]
}

// buildsTargetEmbedForDrafter is the target architectures whose model code builds the input
// embedding on the last pipeline stage when spec_decode_needs_target_embed says so, at 3b3ffc97.
// The rest build it on the first stage alone (deepseek_v2.py:1398@3b3ffc97, deepseek_v41/nvidia/model.py:961@3b3ffc97,
// qwen4_exp/nvidia/model.py:528@3b3ffc97), or on every stage, or run no pipeline.
var buildsTargetEmbedForDrafter = map[string]bool{
	"DeepseekV4ForCausalLM":       true, // vllm/models/deepseek_v4/nvidia/model.py:893@3b3ffc97
	"Gemma3ForCausalLM":           true, // vllm/model_executor/models/gemma3.py:302@3b3ffc97
	"GptOssForCausalLM":           true, // gpt_oss.py:473@3b3ffc97
	"GraniteMoeHybridForCausalLM": true, // granitemoehybrid.py:348@3b3ffc97
	// KimiLinearModel, vllm/models/kimi_k3/nvidia/model.py:1074@3b3ffc97.
	"KimiK3ForConditionalGeneration":  true,
	"KimiK31ForConditionalGeneration": true,
	// LlamaModel, llama.py:380@3b3ffc97: Llama 4's text model, Mistral's and Muse Spark's are LlamaModels
	// (llama4.py:777@3b3ffc97, mistral.py:207@3b3ffc97, vllm/models/muse_spark/nvidia/model.py:1714@3b3ffc97).
	"Llama4ForConditionalGeneration":    true,
	"MistralForCausalLM":                true,
	"MuseSparkForConditionalGeneration": true,
	// The Transformers backend, transformers/base.py:537@3b3ffc97, which serves these three at 3b3ffc97
	// (registry.py:820, 831, 833@3b3ffc97).
	"LlamaForCausalLM":     true,
	"Qwen2ForCausalLM":     true,
	"SarvamMLAForCausalLM": true,
	// vllm/models/minimax_m3/nvidia/model.py:1436@3b3ffc97.
	"MiniMaxM3SparseForConditionalGeneration": true,
	"NemotronHForCausalLM":                    true, // nemotron_h.py:587@3b3ffc97
	// Mistral Large 4's text model, vllm/models/mistral/mistral_large4/nvidia/model.py:167@3b3ffc97
	// (transformers_utils/configs/mistral.py:40@3b3ffc97, pixtral.py:675@3b3ffc97).
	"PixtralForConditionalGeneration": true,
	// vllm/models/qwen3_5/nvidia/model.py:519@3b3ffc97.
	"Qwen3_5ForConditionalGeneration":    true,
	"Qwen3_5MoeForConditionalGeneration": true,
	"Qwen3ForCausalLM":                   true, // qwen3.py:345@3b3ffc97
	"Qwen3MoeForCausalLM":                true, // qwen3_moe.py:464@3b3ffc97
	"Qwen3NextForCausalLM":               true, // qwen3_next.py:692@3b3ffc97
	"Qwen3VLForConditionalGeneration":    true, // Qwen3LLMModel(Qwen3Model), qwen3_vl.py:1795@3b3ffc97
}

// mtpMayUseTargetEmbed is the target architectures whose MTP drafter class has
// has_own_embed_tokens at 3b3ffc97. The other MTP drafters (DeepSeekMTP, DeepseekV32MTP,
// Glm4MoeMTP, Glm5NextMTP, HYV3MTP, MiMoV2MTP, Qwen3_5MTP, Qwen4ExpMTP, KimiK3MTP) do not, so
// their target keeps the embedding on the first stage.
var mtpMayUseTargetEmbed = map[string]bool{
	"DeepseekV4ForCausalLM":                   true, // vllm/models/deepseek_v4/nvidia/mtp.py:300@3b3ffc97
	"MiniMaxM3SparseForConditionalGeneration": true, // vllm/models/minimax_m3/nvidia/mtp.py:146@3b3ffc97
	"NemotronHForCausalLM":                    true, // nemotron_h_mtp.py:347@3b3ffc97
}
