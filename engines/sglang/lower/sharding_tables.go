// Original to blis-sglang.
// Written once from the catalog graphs' own markings for the architectures this lowering serves (SUB-15:
// how an engine shards a model is the engine's), and held to them by testdata/graph-sharding/pre-strip.tsv.

package lower

import "github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

// decoderTP is how SGLang's model code shards each node, by op and role, "" where the graph states none
// and the consumer infers it; decoderTPByArch lists the architectures that differ.
var decoderTP = map[string]model.TPLayout{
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

var decoderTPByArch = map[string]map[string]model.TPLayout{}

// collectiveEmit is the condition under which each collective exists, by where it sits, whether its layer
// and the model run routed experts, op and role; collectiveEmitByArch lists the architectures that differ.
var collectiveEmit = map[string]model.EmitCondition{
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

var collectiveEmitByArch = map[string]map[string]model.EmitCondition{}
