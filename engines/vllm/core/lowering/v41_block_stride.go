// Original to blis-vllm.

package lowering

import (
	"strconv"

	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/pack"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// lowerV41BlockStride is the block-stride alignment DeepSeek-V4.1's KV pool rounds its block to:
// the lcm of its window spec's and its indexer spec's (pack.V41Strides), which vLLM folds into
// the block of a block-outermost pool (_get_kv_cache_bytes_per_block,
// vllm/v1/core/kv_cache_planning.py:436-453@3b3ffc97). The indexer's depends on how
// indexer_sparse_logits resolves unstated, which on SM100 turns on what the installed CUDA build
// ships; that is recorded as a note, so the run never decides it silently.
func lowerV41BlockStride(g *model.Graph, family int, record string, pl deployment.Parallelism,
	note func(name, value, reason string)) int {
	window, indexer, sparse := pack.V41Strides(g, family, record, pl.DCP, pl.PCP)
	if family == 10 {
		note("indexer_sparse_logits", strconv.FormatBool(sparse),
			"unstated, so it resolves as the engine resolves it on SM100 "+
				"(_indexer_sparse_logits_supported, vllm/model_executor/models/config.py:806-841@3b3ffc97), "+
				"which assumes the CUDA build ships DeepGEMM's sparse MQA kernels (DeepGEMM 2.8 or later, "+
				"has_deep_gemm_sparse_mqa, vllm/utils/deep_gemm.py:913-922@3b3ffc97) and DeepSelect "+
				"(has_deep_select, vllm/model_executor/kernels/attention/dsa/sparse_mqa_logits.py:46-52@3b3ffc97), "+
				"as vLLM's CUDA build does (CMakeLists.txt:1437-1439@3b3ffc97); without them it resolves "+
				"false, and the KV block is sized without the indexer's block-stride alignment")
	}
	align := max(window, 1)
	if indexer > 0 {
		align = lcmInt(align, indexer)
	}
	if align <= 1 {
		return 0
	}
	note("kv_block_stride_alignment", strconv.Itoa(align)+" B",
		"the lcm of the window spec's "+strconv.Itoa(window)+" B (whole rows of the window and compressed records, "+
			"vllm/models/deepseek_v41/attention.py:666-670@3b3ffc97) and the indexer spec's "+
			strconv.Itoa(indexer)+" B (attention.py:1395-1408@3b3ffc97; 0 is none), to which the "+
			"block-outermost pool rounds its block (vllm/v1/core/kv_cache_planning.py:436-453@3b3ffc97)")
	return align
}

func lcmInt(a, b int) int {
	x, y := a, b
	for y != 0 {
		x, y = y, x%y
	}
	return a / x * b
}
