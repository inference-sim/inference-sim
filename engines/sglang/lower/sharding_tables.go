// Original to blis-sglang.
// Written once from the catalog graphs' own markings for the architectures this lowering serves (SUB-15:
// how an engine shards a model is the engine's), and held to them by testdata/graph-sharding/pre-strip.tsv.

package lower

import "github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

// decoderTP is how SGLang's model code shards each node, by op and role, "" where the graph states none
// and the consumer infers it; decoderTPByArch lists the architectures that differ.
var decoderTP = map[string]plan.TPLayout{
	"Attention/":                            "",
	"Attention/block_index_scores":          "replicated",
	"Elementwise/attn_output_gate":          "",
	"Elementwise/final_norm":                "",
	"Elementwise/input_norm":                "",
	"Elementwise/kv_a_layernorm":            "",
	"Elementwise/mtp_enorm":                 "",
	"Elementwise/mtp_hnorm":                 "",
	"Elementwise/mtp_pre_fc_norm_embedding": "",
	"Elementwise/mtp_pre_fc_norm_hidden":    "",
	"Elementwise/post_attn_norm":            "",
	"Elementwise/q_a_layernorm":             "",
	"Elementwise/qkv_a_layernorm":           "",
	"Elementwise/shared_act":                "sharded",
	"Elementwise/shared_gate_mul":           "replicated",
	"GEMM/index_wk_weights_proj":            "replicated",
	"GEMM/index_wq_b":                       "replicated",
	"GEMM/kv_b_proj":                        "",
	"GEMM/lm_head":                          "",
	"GEMM/mixer_out":                        "",
	"GEMM/mlp_down":                         "",
	"GEMM/mlp_gate_up":                      "",
	"GEMM/mtp_eh_proj":                      "replicated",
	"GEMM/mtp_fc":                           "column",
	"GEMM/o_proj":                           "",
	"GEMM/q_b_proj":                         "",
	"GEMM/qkv_a_proj":                       "replicated",
	"GEMM/qkv_proj":                         "",
	"GEMM/recurrent_in_proj_ba":             "column",
	"GEMM/recurrent_in_proj_qkvz":           "column",
	"GEMM/router":                           "replicated",
	"GEMM/shared_down":                      "row",
	"GEMM/shared_expert_gate":               "replicated",
	"GEMM/shared_gate_up":                   "column",
	"GroupedGEMM/experts":                   "",
	"RecurrentUpdate/":                      "",
}

// decoderTPByArch lists, for each architecture, the nodes whose layout differs from decoderTP's. The
// DeepSeek-V4 entries are SGLang's own model code (models/deepseek_v4.py@c4af57ff): the attention's
// projections are column- and row-parallel over the attention-TP group (wq_b, wo_a, wo_b), the
// low-rank down-projections, the compressor and the mHC mixing are replicated, and the layouts the
// graphs state are held by testdata/graph-sharding/pre-strip.tsv.
var decoderTPByArch = map[string]map[string]plan.TPLayout{
	// Qwen3.8 Flash Next (models/qwen4_exp.py@c4af57ff): the hyper-connection mixing around each
	// sublayer, the per-layer-embedding projections and the indexer's projection are ReplicatedLinear or plain
	// parameters; the attention's qkv projection is column-parallel, and the compressed indexer's block scores
	// state no layout.
	"Qwen4ExpForConditionalGeneration": {
		"Attention/block_index_scores":      "",
		"Elementwise/attn_hc_combine":       "replicated",
		"Elementwise/attn_hc_norm_mix":      "replicated",
		"Elementwise/final_hc_norm_mix":     "replicated",
		"Elementwise/mlp_hc_combine":        "replicated",
		"Elementwise/mlp_hc_norm_mix":       "replicated",
		"Elementwise/mtp_final_hc_norm_mix": "replicated",
		"Elementwise/mtp_pre_fc_norm":       "replicated",
		"Elementwise/ple_conv_io":           "replicated",
		"Elementwise/ple_inject":            "replicated",
		"Elementwise/ple_norms":             "replicated",
		"GEMM/attn_hc_down":                 "replicated",
		"GEMM/attn_hc_inject":               "replicated",
		"GEMM/attn_hc_up":                   "replicated",
		"GEMM/final_hc_down":                "replicated",
		"GEMM/final_hc_up":                  "replicated",
		"GEMM/indexer_qk_proj":              "replicated",
		"GEMM/mlp_hc_down":                  "replicated",
		"GEMM/mlp_hc_inject":                "replicated",
		"GEMM/mlp_hc_up":                    "replicated",
		"GEMM/mtp_final_hc_down":            "replicated",
		"GEMM/mtp_final_hc_up":              "replicated",
		"GEMM/ple_kv_proj":                  "replicated",
		"GEMM/qkv_proj":                     "column",
	},
	// Muse Spark (models/muse_spark.py@c4af57ff): the norms and the expert in/out projections around the routed
	// experts are replicated (pre_expert_proj and post_expert_proj are ReplicatedLinear, the experts split by
	// expert, not by width), the lm_head is vocabulary-parallel (ParallelLMHead).
	"MuseSparkForConditionalGeneration": {
		"Elementwise/final_norm":       "replicated",
		"Elementwise/input_norm":       "replicated",
		"Elementwise/post_attn_norm":   "replicated",
		"Elementwise/post_expert_norm": "replicated",
		"Elementwise/pre_expert_norm":  "replicated",
		"GEMM/lm_head":                 "column",
		"GEMM/routed_expert_down_proj": "replicated",
		"GEMM/routed_expert_up_proj":   "replicated",
	},
	// GLM-5.3 Flash: its DSA indexer is the DeepSeek one (layers/attention/dsa/dsa_indexer.py@c4af57ff: wq_b,
	// wk, weights_proj are ReplicatedLinear; the pooled-key compressor's ape and gate are plain parameters,
	// dsa_indexer_kpool.py:194-197) with a per-head gate projection and the key norm, all replicated. The
	// graphs state no layout for the MTP block's eh_proj.
	"Glm5NextForConditionalGeneration": {
		"Elementwise/index_k_norm":         "replicated",
		"Elementwise/index_kpool_compress": "replicated",
		"GEMM/index_head_gate_proj":        "replicated",
		"GEMM/index_kpool_compress_gate":   "replicated",
		"GEMM/mtp_eh_proj":                 "",
	},
	"DeepseekV4ForCausalLM": {
		"Elementwise/compressor_compress":             "replicated",
		"Elementwise/compressor_compress_store":       "replicated",
		"Elementwise/compressor_save_state":           "replicated",
		"Elementwise/compressor_store":                "replicated",
		"Elementwise/dspark_context_dummy_q_0":        "sharded",
		"Elementwise/dspark_context_dummy_q_1":        "sharded",
		"Elementwise/dspark_context_dummy_q_2":        "sharded",
		"Elementwise/dspark_context_kv_norm_0":        "replicated",
		"Elementwise/dspark_context_kv_norm_1":        "replicated",
		"Elementwise/dspark_context_kv_norm_2":        "replicated",
		"Elementwise/dspark_context_kv_rope_insert_0": "replicated",
		"Elementwise/dspark_context_kv_rope_insert_1": "replicated",
		"Elementwise/dspark_context_kv_rope_insert_2": "replicated",
		"Elementwise/dspark_hc_head_mix":              "replicated",
		"Elementwise/dspark_main_norm":                "replicated",
		"Elementwise/dspark_mhc_final_post":           "replicated",
		"Elementwise/hc_head_mix":                     "replicated",
		"Elementwise/index_compressor_compress_store": "replicated",
		"Elementwise/index_compressor_save_state":     "replicated",
		"Elementwise/index_logits_topk":               "replicated",
		"Elementwise/index_prefill_k_gather":          "replicated",
		"Elementwise/index_q_rope_quant":              "replicated",
		"Elementwise/mhc_attn_broadcast_pre":          "replicated",
		"Elementwise/mhc_attn_post_pre":               "replicated",
		"Elementwise/mhc_attn_pre":                    "replicated",
		"Elementwise/mhc_ffn_post_pre":                "replicated",
		"Elementwise/mhc_final_post":                  "replicated",
		"Elementwise/mtp_hc_head_mix":                 "replicated",
		"Elementwise/mtp_input_add":                   "replicated",
		"Elementwise/mtp_input_norm":                  "replicated",
		"Elementwise/mtp_mhc_post":                    "replicated",
		"Elementwise/o_inv_rope_quant":                "sharded",
		"Elementwise/prefill_dequant_gather":          "replicated",
		"Elementwise/q_rope_kv_insert":                "sharded",
		"Elementwise/qkv_a_layernorm":                 "replicated",
		"GEMM/compressor_fused_wkv_wgate":             "replicated",
		"GEMM/dspark_context_wkv":                     "replicated",
		"GEMM/dspark_hc_head_fn":                      "replicated",
		"GEMM/dspark_lm_head":                         "column",
		"GEMM/dspark_main_proj":                       "replicated",
		"GEMM/fused_wqa_wkv":                          "replicated",
		"GEMM/hc_attn_fn":                             "replicated",
		"GEMM/hc_attn_fn_broadcast":                   "replicated",
		"GEMM/hc_ffn_fn":                              "replicated",
		"GEMM/hc_head_fn":                             "replicated",
		"GEMM/index_compressor_fused_wkv_wgate":       "replicated",
		"GEMM/index_weights_proj":                     "replicated",
		"GEMM/lm_head":                                "column",
		"GEMM/markov_w2":                              "replicated",
		"GEMM/mtp_e_proj":                             "replicated",
		"GEMM/mtp_h_proj":                             "replicated",
		"GEMM/mtp_hc_head_fn":                         "replicated",
		"GEMM/mtp_lm_head":                            "column",
		"GEMM/wo_a":                                   "column",
		"GEMM/wo_b":                                   "row",
		"GEMM/wq_b":                                   "column",
	},
	"DeepseekV41ForCausalLM": {
		"Elementwise/candidate_block_scores":          "replicated",
		"Elementwise/candidate_mask":                  "replicated",
		"Elementwise/candidate_select":                "replicated",
		"Elementwise/compressor_pool_norm":            "replicated",
		"Elementwise/compressor_rope_quant_insert":    "replicated",
		"Elementwise/dspark_context_kv_norm_0":        "replicated",
		"Elementwise/dspark_context_kv_norm_1":        "replicated",
		"Elementwise/dspark_context_kv_norm_2":        "replicated",
		"Elementwise/dspark_context_kv_rope_insert_0": "replicated",
		"Elementwise/dspark_context_kv_rope_insert_1": "replicated",
		"Elementwise/dspark_context_kv_rope_insert_2": "replicated",
		"Elementwise/dspark_main_norm":                "replicated",
		"Elementwise/engram_gate":                     "replicated",
		"Elementwise/hc_collapse":                     "replicated",
		"Elementwise/index_k_norm_rope_store":         "replicated",
		"Elementwise/index_logits_topk":               "replicated",
		"Elementwise/index_prefill_k_gather":          "replicated",
		"Elementwise/index_q_rope_quant":              "replicated",
		"Elementwise/mhc_attn_broadcast_pre":          "replicated",
		"Elementwise/mhc_attn_post":                   "replicated",
		"Elementwise/mhc_attn_post_pre":               "replicated",
		"Elementwise/mhc_attn_pre":                    "replicated",
		"Elementwise/mhc_ffn_post_pre":                "replicated",
		"Elementwise/mhc_final_post":                  "replicated",
		"Elementwise/o_inv_rope":                      "sharded",
		"Elementwise/prefill_dequant_gather":          "replicated",
		"Elementwise/q_rope_kv_insert":                "replicated",
		"Elementwise/qkv_a_layernorm":                 "replicated",
		"GEMM/compressor_fused_wkv_wgate":             "replicated",
		"GEMM/dspark_context_fused_wqa_wkv_0":         "replicated",
		"GEMM/dspark_context_fused_wqa_wkv_1":         "replicated",
		"GEMM/dspark_context_fused_wqa_wkv_2":         "replicated",
		"GEMM/dspark_lm_head":                         "column",
		"GEMM/dspark_main_proj":                       "replicated",
		"GEMM/engram_wkv":                             "column",
		"GEMM/fused_wqa_wkv":                          "replicated",
		"GEMM/hc_attn_fn":                             "replicated",
		"GEMM/hc_attn_fn_broadcast":                   "replicated",
		"GEMM/hc_ffn_fn":                              "replicated",
		"GEMM/index_weights_proj":                     "replicated",
		"GEMM/index_wk":                               "replicated",
		"GEMM/lm_head":                                "column",
		"GEMM/markov_w2":                              "replicated",
		"GEMM/wo_a":                                   "column",
		"GEMM/wo_b":                                   "row",
		"GEMM/wq_b":                                   "column",
	},
}

// collectiveEmit is the condition under which each collective exists, by where it sits, whether its layer
// and the model run routed experts, op and role; collectiveEmitByArch lists the architectures that differ.
var collectiveEmit = map[string]emitCondition{
	"layer|false|false|AllReduce|attn_out":         "tensor_parallel",
	"layer|false|false|AllReduce|mlp_out":          "tensor_parallel",
	"layer|false|true|AllReduce|attn_out":          "tensor_parallel",
	"layer|false|true|AllReduce|mlp_out":           "tensor_parallel_unless_sp_moe",
	"layer|true|true|All2All|moe_dispatch_combine": "expert_parallel",
	"layer|true|true|AllGather|mtp_fc_out":         "tensor_parallel",
	"layer|true|true|AllReduce|attn_out":           "tensor_parallel",
	"layer|true|true|AllReduce|mixer_out":          "tensor_parallel",
	// MiniMax-M2's per-layer QK RMSNorm all-reduces the sum of squares over the attention-TP group
	// (models/minimax_m2.py:365, :465, :490@c4af57ff), like the layer's other attention collective.
	"layer|true|true|AllReduce|qk_norm_var": "tensor_parallel",
	"layer|true|true|AllReduce|mlp_out":     "tensor_parallel_unless_sp_moe",
}

var collectiveEmitByArch = map[string]map[string]emitCondition{
	// Qwen3.8 Flash Next: prefill sequence parallelism (layers/layernorm_sp.py, enable_layernorm_sp) turns each
	// sublayer's all-reduce into a reduce-scatter and an all-gather around the norm.
	"Qwen4ExpForConditionalGeneration": {
		"layer|true|true|AllGather|attn_in":       "sequence_parallel",
		"layer|true|true|AllGather|mlp_in":        "sequence_parallel",
		"layer|true|true|AllReduce|mixer_out":     "tensor_parallel_unless_sequence_parallel",
		"layer|true|true|AllReduce|mlp_out":       "tensor_parallel_unless_sequence_parallel",
		"layer|true|true|AllReduce|o_proj":        "tensor_parallel_unless_sequence_parallel",
		"layer|true|true|ReduceScatter|mixer_out": "sequence_parallel",
		"layer|true|true|ReduceScatter|mlp_out":   "sequence_parallel",
		"layer|true|true|ReduceScatter|o_proj":    "sequence_parallel",
	},
	// Muse Spark: the embedding is reduced over the tensor-parallel group (VocabParallelEmbedding); the routed
	// experts' output is reduced by tensor_model_parallel_all_reduce at the end of the layer's MoE
	// (muse_spark.py:744, :780): over the experts' group without a dispatch, and over the tensor-parallel group
	// when no expert parallelism splits them.
	"MuseSparkForConditionalGeneration": {
		"embedding|false|true|AllReduce|embed_out": "tensor_parallel",
		"layer|true|true|AllReduce|moe_combine":    "expert_parallel_without_dispatch",
		"layer|true|true|AllReduce|moe_route_rows": "tensor_parallel_without_expert_parallel",
	},
	// The delta-attention layers' output projection is row-parallel and reduces over the tensor-parallel
	// group (models/glm5_next.py Glm5NextLinearAttention); a dense layer of them runs no routed experts.
	"Glm5NextForConditionalGeneration": {
		"layer|false|true|AllReduce|mixer_out": "tensor_parallel",
	},
	"DeepseekV4ForCausalLM": {
		"embedding|false|true|AllReduce|embed_out":                   "tensor_parallel",
		"head|false|true|AllGather|head_in":                          "sequence_parallel",
		"layer|true|true|AllGather|attn_in":                          "sequence_parallel",
		"layer|true|true|AllGather|mtp_out":                          "sequence_parallel",
		"layer|true|true|AllReduce|attn_out":                         "tensor_parallel_unless_sequence_parallel",
		"layer|true|true|AllReduce|mlp_out":                          "tensor_parallel_unless_sequence_parallel",
		"layer|true|true|ReduceScatter|attn_out":                     "sequence_parallel",
		"speculator.embedding|false|true|AllReduce|dspark_embed_out": "tensor_parallel",
		"speculator.embedding|false|true|AllReduce|mtp_embed_out":    "tensor_parallel",
		"speculator.head|false|true|AllGather|dspark_head_in":        "sequence_parallel",
	},
	"DeepseekV41ForCausalLM": {
		"embedding|false|true|AllReduce|embed_out":                   "tensor_parallel",
		"head|false|true|AllGather|head_in":                          "sequence_parallel",
		"layer|true|true|AllGather|attn_in":                          "sequence_parallel",
		"layer|true|true|AllGather|engram_rows":                      "tensor_parallel_unless_sequence_parallel",
		"layer|true|true|AllGather|engram_rows_by_token":             "sequence_parallel",
		"layer|true|true|AllGather|engram_wkv_out":                   "tensor_parallel_unless_sequence_parallel",
		"layer|true|true|AllReduce|attn_out":                         "tensor_parallel_unless_sequence_parallel",
		"layer|true|true|AllReduce|mlp_out":                          "tensor_parallel_unless_sequence_parallel",
		"layer|true|true|ReduceScatter|attn_out":                     "sequence_parallel",
		"speculator.embedding|false|true|AllReduce|dspark_embed_out": "tensor_parallel",
		"speculator.head|false|true|AllGather|dspark_head_in":        "sequence_parallel",
	},
}
