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

var decoderTPByArch = map[string]map[string]plan.TPLayout{}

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
	"layer|true|true|AllReduce|mlp_out":            "tensor_parallel_unless_sp_moe",
}

// deepseekV4Emit is how SGLang's DeepseekV4 runs the collectives of its layers (models/deepseek_v4.py@c4af57ff):
// the attention output is a row-parallel projection whose all-reduce is deferred into the mHC post step
// (_project_wo_b, :3191-3214, defer_all_reduce=True on CUDA) and still runs over the attention tensor-parallel
// group; the sequence-parallel entry gather and exit reduce-scatter exist only when layernorm SP is on
// (layernorm_sp.py runs_sp: --enable-layernorm-sp, off by default, not accepted here), so they do not run.
// The NextN layer's mtp_out gather is the same sequence-parallel exit.
var deepseekV4Emit = map[string]emitCondition{
	"layer|true|true|AllGather|attn_in":            "sequence_parallel",
	"layer|true|true|ReduceScatter|attn_out":       "sequence_parallel",
	"layer|true|true|AllReduce|attn_out":           "tensor_parallel",
	"layer|true|true|All2All|moe_dispatch_combine": "expert_parallel",
	"layer|true|true|AllReduce|mlp_out":            "tensor_parallel_unless_sp_moe",
	"layer|true|true|AllGather|mtp_out":            "sequence_parallel",
	// The embedding is vocabulary-parallel over the tensor-parallel group (VocabParallelEmbedding with
	// enable_tp = not is_dp_attention_enabled(), deepseek_v4.py:3938-3944, deepseek_v4_nextn.py:69-74), whose
	// partial rows are all-reduced; the head's gather of the mHC streams is the sequence-parallel exit.
	"embedding|false|true|AllReduce|embed_out":                "tensor_parallel",
	"head|false|true|AllGather|head_in":                       "sequence_parallel",
	"speculator.embedding|false|true|AllReduce|mtp_embed_out": "tensor_parallel",
}

var collectiveEmitByArch = map[string]map[string]emitCondition{
	"DeepseekV4ForCausalLM": deepseekV4Emit,
}
