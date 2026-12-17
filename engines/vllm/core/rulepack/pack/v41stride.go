// Original to blis-vllm.

package pack

import "github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

// DeepSeek-V4.1's KV cache specs state block-stride alignments, which vLLM folds into the
// bytes of one block of a block-outermost pool: the largest group's page sum rounded up to the
// least common multiple of every spec's get_block_stride_alignment()
// (_get_kv_cache_bytes_per_block, vllm/v1/core/kv_cache_planning.py:436-453@3b3ffc97). Two of
// V4.1's specs state one; every other spec states none (1).

// V41IndexerSparseLogits is how DeepSeek-V4.1's attention_config.indexer_sparse_logits resolves
// when it is unstated, as BLIS leaves it (DeepseekV4ForCausalLMConfig.verify_and_update_config,
// vllm/model_executor/models/config.py:952-962@3b3ffc97; _indexer_sparse_logits_supported,
// :806-841@3b3ffc97): off without candidate selection or under decode- or prefill-context
// parallelism; on on SM90; on SM100 when the top-k backend is auto (the default, which BLIS does
// not read otherwise), DeepGEMM's sparse MQA kernels and DeepSelect are built, the candidate block
// is a multiple of a sparse block size (pick_sparse_block_kv, 16 or 8;
// vllm/model_executor/kernels/attention/dsa/sparse_mqa_logits.py:43, 173-181@3b3ffc97) and
// DeepSelect takes the sparse logits layout (check_deep_select_layout, :55-73@3b3ffc97: a bf16
// row of candidateTopKBlocks x candidateBlock columns a multiple of 1024 B and below 2^23
// columns, an int32 top-k row a multiple of 32 B with index_topk at most 4096); off elsewhere.
//
// built is whether DeepGEMM's sparse MQA kernels and DeepSelect are present (has_deep_gemm_sparse_mqa,
// vllm/utils/deep_gemm.py:913-922@3b3ffc97; has_deep_select, sparse_mqa_logits.py:46-52@3b3ffc97), which
// the engine reads from the installed build and a deployment does not state; and the 1024 B and
// 32 B are DeepSelect's own requirement (get_deep_select_stride_requirement,
// vllm/model_executor/layers/indexer_topk.py:48-50@3b3ffc97), which its docstring states for SM100.
func V41IndexerSparseLogits(family, dcp, pcp, candidateBlock, candidateTopKBlocks, indexTopK int, built bool) bool {
	switch {
	case candidateBlock <= 0 || candidateTopKBlocks <= 0 || dcp > 1 || pcp > 1:
		return false
	case family == 9:
		return true
	case family != 10 || !built:
		return false
	case candidateBlock%16 != 0 && candidateBlock%8 != 0:
		return false
	}
	cols := candidateTopKBlocks * candidateBlock
	return cols < 1<<23 && cols*2%1024 == 0 && indexTopK <= 4096 && indexTopK*4%32 == 0
}

// V41BlockStrideAlignment is the block-stride alignment, in bytes, of DeepSeek-V4.1's
// sliding-window spec and of its indexer's key spec on an NVIDIA part of compute-capability
// family `family` (the major version), for the cache record that runs, the window and compressed
// records' bytes a token, and the resolved indexer_sparse_logits. Zero is none.
//
//   - The window spec: under a packed record (fp8_ds_mla, nvfp4_ds_mla) of V4.1's MXFP8
//     layout, which runs on SM100 and Ampere (_use_v41_mxfp8_kv_record,
//     vllm/models/deepseek_v41/attention.py:203-210@3b3ffc97), FlashMLA reads the interleaved
//     records as rows of the whole cache, so the block holds whole rows of both:
//     lcm(window bytes, compressed bytes) (packed_block_stride_alignment, attention.py:666-670@3b3ffc97;
//     DeepseekV4SWACache, vllm/v1/attention/backends/mla/sparse_swa.py:139-142@3b3ffc97).
//   - The indexer's key spec: with sparse logits on, off SM90 (and off ROCm's MXFP4 path, not an
//     NVIDIA one), DeepGEMM's paged sparse logits need a 256 B block stride, lcm'd with the page
//     alignment unless the record is the packed MXFP8 one: lcm(256, 1) under it, else
//     lcm(256, 576) for a packed record without it and lcm(256, 512) for a plain one
//     (DeepseekV4IndexerCache.get_kv_cache_config, attention.py:1376-1408@3b3ffc97).
func V41BlockStrideAlignment(family int, record string, windowBytes, compressedBytes int, sparseLogits bool) (window, indexer int) {
	packed := record == "fp8_ds_mla" || record == "nvfp4_ds_mla"
	mxfp8 := family == 10 || family == 8
	if packed && mxfp8 && windowBytes > 0 && compressedBytes > 0 {
		window = lcm(windowBytes, compressedBytes)
	}
	if sparseLogits && family != 9 {
		page := 512
		if packed && !mxfp8 {
			page = 576
		}
		if packed && mxfp8 {
			page = 1
		}
		indexer = lcm(256, page)
	}
	return window, indexer
}

func lcm(a, b int) int {
	x, y := a, b
	for y != 0 {
		x, y = y, x%y
	}
	return a / x * b
}

// V41CandidateTopKBlocks is DeepSeek-V4.1's candidate_topk_blocks, a config.json value the
// catalog graph does not state (substrate/catalog/models/deepseek-v4.1-flash/config.json:126,
// read by the model at vllm/models/deepseek_v41/nvidia/model.py:949-959@3b3ffc97); the latency
// kernel holds the same value for its candidate-block buffer (dsv41CandidateTopKBlocks).
const V41CandidateTopKBlocks = 2048

// V41SparseLogitsGraph is the indexer geometry of a DeepSeek-V4.1 graph that
// V41IndexerSparseLogits reads: the candidate block size, the width of the candidate_block_scores
// work (its context's tokens_per_entry), 0 for a graph that scores no candidate blocks, and the
// largest index_topk.
func V41SparseLogitsGraph(g *model.Graph) (candidateBlock, indexTopK int) {
	for _, lk := range g.LayerKinds {
		for _, n := range lk.Nodes {
			if n.Role == "candidate_block_scores" && n.Context != nil {
				candidateBlock = max(candidateBlock, n.Context.TokensPerEntry)
			}
			indexTopK = max(indexTopK, n.IndexTopK)
		}
	}
	return candidateBlock, indexTopK
}

// V41RecordBytes is the bytes a token of DeepSeek-V4.1's window record and of its compressed
// record under the cache record that runs: the first owned window cache's and the first owned
// compressed (kv) cache's entry bytes in the graph, resolved for the serving chip's family.
func V41RecordBytes(g *model.Graph, record string) (window, compressed int) {
	for _, lk := range g.LayerKinds {
		for _, n := range lk.Nodes {
			if n.Op != model.OpAttention || n.Role == "block_index_scores" {
				continue
			}
			for _, c := range n.Caches {
				switch {
				case !c.Owned:
				case c.Kind == model.CacheWindow && window == 0:
					window = c.EntryBytes(record)
				case c.Kind == model.CacheKV && compressed == 0:
					compressed = c.EntryBytes(record)
				}
			}
		}
	}
	return window, compressed
}

// V41Strides is V41BlockStrideAlignment for a DeepSeek-V4.1 graph resolved for the serving
// chip's family, with indexer_sparse_logits resolved as the engine resolves it unstated
// (V41IndexerSparseLogits), assuming the CUDA build ships DeepGEMM's sparse MQA kernels and
// DeepSelect, as vLLM's CUDA build does (CMakeLists.txt:1437-1439@3b3ffc97;
// cmake/external_projects/deepselect.cmake@3b3ffc97). sparse is that resolution; the lowering
// records the assumption on the run (lowering.lowerV41BlockStride).
func V41Strides(g *model.Graph, family int, record string, dcp, pcp int) (window, indexer int, sparse bool) {
	block, topk := V41SparseLogitsGraph(g)
	sparse = V41IndexerSparseLogits(family, dcp, pcp, block, V41CandidateTopKBlocks, topk, true)
	w, c := V41RecordBytes(g, record)
	window, indexer = V41BlockStrideAlignment(family, record, w, c, sparse)
	return window, indexer, sparse
}
