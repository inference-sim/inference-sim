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
	// The EAGLE3 head (LlamaForCausalLMEagle3, models/llama_eagle3.py@c4af57ff) drafts over the target's
	// tensor-parallel group: its decoder layer is Llama's, tensor-parallel (:46-80), its fc that folds the target's
	// hidden states is a plain torch Linear, whole on every rank (:163-167), and its lm_head is a vocabulary-parallel
	// ParallelLMHead over draft_vocab_size (:309-314). Its norms run whole on every rank.
	"LlamaForCausalLMEagle3": {
		"Elementwise/eagle3_fc_norm":    "replicated",
		"Elementwise/eagle3_final_norm": "replicated",
		"Elementwise/final_norm":        "replicated",
		"Elementwise/hidden_norm":       "replicated",
		"Elementwise/input_norm":        "replicated",
		"Elementwise/post_attn_norm":    "replicated",
		"GEMM/eagle3_fc":                "replicated",
		"GEMM/eagle3_lm_head":           "column",
		"GEMM/lm_head":                  "column",
	},
	// Nemotron-H (models/nemotron_h.py@c4af57ff): the Mamba2 mixer's in_proj is column-parallel
	// (MergedColumnParallelLinear or ColumnParallelLinear, layers/attention/mamba/mamba.py:283-315) and
	// the shared expert's up_proj is a ColumnParallelLinear (NemotronHMLP, nemotron_h.py:126-133).
	// MiniMax-M3's indexer heads are a QKVParallelLinear over the index group (models/minimax_m3.py:859-870@
	// c4af57ff), so the block-index attention is split as the main attention is, which the consumer infers.
	"MiniMaxM3SparseForConditionalGeneration": {
		"Attention/block_index_scores": "",
	},
	"NemotronHForCausalLM": {
		"GEMM/recurrent_in_proj": "column",
		"GEMM/shared_up":         "column",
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
// drafterArchitectures are the architectures of separate drafter checkpoints this lowering shards (their rules are
// in decoderTPByArch and collectiveEmitByArch); a drafter of another architecture is refused by name.
var drafterArchitectures = map[string]bool{"LlamaForCausalLMEagle3": true}

var collectiveEmit = map[string]emitCondition{
	"layer|false|false|AllReduce|attn_out":         "tensor_parallel",
	"layer|false|false|AllReduce|mlp_out":          "tensor_parallel",
	"layer|false|false|AllReduce|mixer_out":        "tensor_parallel",
	"layer|false|false|AllGather|mtp_fc_out":       "tensor_parallel",
	"layer|false|true|AllReduce|attn_out":          "tensor_parallel",
	"layer|false|true|AllReduce|mlp_out":           "tensor_parallel_unless_sp_moe",
	"layer|true|true|All2All|moe_dispatch_combine": "expert_parallel",
	"layer|true|true|AllGather|mtp_fc_out":         "tensor_parallel",
	"layer|true|true|AllReduce|attn_out":           "tensor_parallel",
	"layer|true|true|AllReduce|mixer_out":          "tensor_parallel",
	"layer|true|true|AllReduce|mlp_out":            "tensor_parallel_unless_sp_moe",
}

var collectiveEmitByArch = map[string]map[string]emitCondition{
	// The EAGLE3 head's embedding is a VocabParallelEmbedding (models/llama_eagle3.py:144-148@c4af57ff), its rows
	// reduced over the tensor-parallel group; as a speculator it reads the target's table.
	"LlamaForCausalLMEagle3": {
		"embedding|false|false|AllReduce|embed_out":                   "tensor_parallel",
		"speculator.embedding|false|false|AllReduce|eagle3_embed_out": "tensor_parallel",
	},
	// GptOssForCausalLM builds a VocabParallelEmbedding with use_attn_tp_group=is_dp_attention_enabled()
	// (models/gpt_oss.py:664-669@c4af57ff): each rank looks up its vocabulary shard and the partial rows are
	// all-reduced across the attention group, which is the whole tensor-parallel group without attention data
	// parallelism. The plan's tensor-parallel width is that group's (Args), so the reduction runs where it is wider
	// than one rank, and the cost model shards the table and sizes the reduction over it.
	"GptOssForCausalLM": {
		"embedding|false|true|AllReduce|embed_out": "tensor_parallel",
	},
	// Nemotron-H's Mamba2 mixer builds its out_proj with reduce_results=False (NemotronHMambaDecoderLayer,
	// models/nemotron_h.py:624-650@c4af57ff; RowParallelLinear, layers/attention/mamba/mamba.py:424-434): its
	// partial sums are all-reduced over the tensor-parallel group after the mixer, in a layer without routed
	// experts of a model with them.
	// MiniMax-M3 builds a VocabParallelEmbedding over the attention group (models/minimax_m3.py:1905-1910@
	// c4af57ff): its partial rows are all-reduced as GPT-OSS's are.
	"MiniMaxM3SparseForConditionalGeneration": {
		"embedding|false|true|AllReduce|embed_out": "tensor_parallel",
	},
	"NemotronHForCausalLM": {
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
