// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/models/qwen4_exp/nvidia/qsa.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also from vllm/models/qwen4_exp/nvidia/qsa_indexer.py and vllm/models/qwen4_exp/common/qsa_indexer.py at the same commit.

package kernelmodel

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
)

// sparseGQA is model.AttentionSparseGQA (blis-substrate#253). It is spelled here until this module
// pins a substrate that carries the constant; the schema's value is the string.
const sparseGQA model.AttentionKind = "sparse_gqa"

// Qwen4Exp's full-attention layers run Qwen4ExpQSAAttention on the QWEN4_EXP_QSA_TRITON backend
// (nvidia/qsa.py:369-410@3b3ffc97). This file holds what the engine decides about them that the graph
// does not: which settings the backend refuses, and the KV cache specs the layer registers.
// The wiring that calls these from kvLayersRead, planMamba's geometry check and the rules pack
// belongs to the files that hold those decisions (inference-sim/inference-sim#2650).

// Qwen4ExpArchitectures are the architecture strings whose layers are QSA.
var qwen4ExpArchitectures = map[string]bool{
	"Qwen4ExpForCausalLM": true, "Qwen4ExpForConditionalGeneration": true, "Qwen4ExpMTP": true,
}

func isQwen4Exp(arch string) bool { return qwen4ExpArchitectures[arch] }

// qsaSettings are the settings the QSA backend and layer read.
type qsaSettings struct {
	Arch       string
	TP, PP     int
	DCP, PCP   int
	BlockSize  int // 0: not stated, the engine's default applies
	CacheDType string
	// KVConnector is whether the deployment sets kv_transfer_config.
	KVConnector bool
	// EnableHCSP is --enable-hc-sp.
	EnableHCSP bool
	// IndexerKVDType is attention_config.indexer_kv_dtype; Capability the chip's compute
	// capability, major.minor ("" when the chip states none).
	IndexerKVDType, Capability string
}

// qsaKVDTypes are the main-cache dtypes the layer accepts for a Qwen4Exp architecture
// (qsa.py:745-767@3b3ffc97). nvfp4 is in the backend's list (:376-382) but the layer takes it only
// for Qwen4MoeForConditionalGeneration (:745-757; 4f086f584f, 937ab3837e), which is not a Qwen4Exp
// architecture.
var qsaKVDTypes = map[string]bool{"": true, "auto": true, "bfloat16": true, "fp8": true, "fp8_e4m3": true}

// checkQwen4Exp refuses what vLLM 3b3ffc97 refuses for a Qwen4Exp deployment, naming the
// source. It returns nil for any other architecture.
func checkQwen4Exp(s qsaSettings) error {
	if !isQwen4Exp(s.Arch) {
		return nil
	}
	const issue = "inference-sim/inference-sim#2650"
	switch {
	case s.DCP > 1:
		return fmt.Errorf("%s: decode context parallelism %d: the QSA backend refuses it (Qwen4ExpQSAFlashAttentionImpl "+
			"dcp_world_size check, qsa.py:434-437@3b3ffc97; the layer, qsa.py:770-777) (%s)", s.Arch, s.DCP, issue)
	case s.PCP > 1:
		return fmt.Errorf("%s: prefill context parallelism %d: the QSA layer refuses it (qsa.py:770-777@3b3ffc97) (%s)", s.Arch, s.PCP, issue)
	case s.KVConnector:
		return fmt.Errorf("%s: a KV connector: the QWEN4_EXP_QSA_TRITON backend reports supports_kv_connector False "+
			"(qsa.py:408-410@3b3ffc97) (%s)", s.Arch, issue)
	case s.CacheDType == "nvfp4":
		return fmt.Errorf("%s: cache_dtype nvfp4: the QSA layer takes an NVFP4 KV cache only for "+
			"Qwen4MoeForConditionalGeneration (qsa.py:745-757@3b3ffc97) (%s)", s.Arch, issue)
	case !qsaKVDTypes[s.CacheDType]:
		return fmt.Errorf("%s: cache_dtype %q: the QSA layer requires a BF16, FP8-e4m3 or NVFP4 main KV cache (qsa.py:758-767@3b3ffc97) (%s)",
			s.Arch, s.CacheDType, issue)
	case s.IndexerKVDType == "fp8" && !supportsFP8(s.Capability):
		return fmt.Errorf("%s: indexer_kv_dtype fp8 on compute capability %q: the QSA indexer's e4m3 kernels need SM89+ "+
			"(current_platform.supports_fp8, nvidia/qsa_indexer.py:171-177@3b3ffc97; c1c04896c1) (%s)", s.Arch, s.Capability, issue)
	case s.BlockSize != 0 && s.BlockSize%16 != 0:
		return fmt.Errorf("%s: block_size %d: the backend's kernel block sizes are MultipleOf(16) (qsa.py:392-394@3b3ffc97) (%s)",
			s.Arch, s.BlockSize, issue)
	case s.EnableHCSP && s.TP > 1 && s.PP > 1:
		// vLLM checks hc-sp only at tensor parallel above 1: at TP 1 the flag is inert.
		return fmt.Errorf("%s: --enable-hc-sp requires pipeline_parallel_size 1, got %d (config/model.py:1683-1690@3b3ffc97) (%s)",
			s.Arch, s.PP, issue)
	}
	return nil
}

// hcSequenceParallel is whether Qwen4Exp's hyper-connection sequence parallelism is on:
// tensor parallelism above 1 and either --enable-hc-sp or sequence-parallel MoE
// (is_hc_sequence_parallel_enabled, common/hyperconnection.py:41-46@3b3ffc97).
func hcSequenceParallel(tp int, enableHCSP, sequenceParallelMoE bool) bool {
	return tp > 1 && (enableHCSP || sequenceParallelMoE)
}

// qsaRingRows is the indexer's raw-key ring in rows: the open group's keys plus every row a
// speculative step stores before acceptance is known, rounded up to a power of two
// (QSARawKeyCache.get_block_size_alignment and get_kv_cache_config,
// common/qsa_indexer.py:939-961@3b3ffc97; 44693d5111 replaced whole groups of the ratio).
func qsaRingRows(ratio, numSpec int) int {
	return nextPowerOfTwo(ratio + numSpec)
}

// qsaIndexerBlockAlignment is the smallest kernel block QSAIndexerBackend reports with no spec:
// the least common multiple of every indexer cache's alignment, the compressed cache's ratio and
// the ring's rows (get_supported_kernel_block_sizes, common/qsa_indexer.py:828-844, :903-905,
// :939-941@3b3ffc97). It joins the backend LCM that _align_hybrid_block_size rounds the attention
// block to (vllm/platforms/interface.py:1165-1174, 1209-1211@3b3ffc97).
func qsaIndexerBlockAlignment(ratio, numSpec int) int {
	return int(lcm64(int64(ratio), int64(qsaRingRows(ratio, numSpec))))
}

// supportsFP8 is CudaPlatform.supports_fp8, has_device_capability(89)
// (vllm/platforms/cuda.py:629-630@3b3ffc97), for a capability written major.minor.
func supportsFP8(capability string) bool {
	var major, minor int
	if _, err := fmt.Sscanf(capability, "%d.%d", &major, &minor); err != nil {
		return false
	}
	return major*10+minor >= 89
}

// qwen4ExpAttentionRuns is the KV cache specs one QSA attention layer registers, in order: the
// main K/V cache (AttentionSpec, qsa.py:980-995@3b3ffc97), the indexer's raw-key ring
// (CircularBufferManager, common/qsa_indexer.py:943-961) and its compressed key cache
// (MLAAttentionSpec at tokens_per_state = ratio, :964-977). main is the layer's sparse_gqa node that holds the engine's KV
// and scorer its indexer's. blockSize is the engine's block_size; indexerDType is
// attention_config.indexer_kv_dtype ("auto" and "" resolve to bf16, nvidia/qsa_indexer.py:168-186
// @3b3ffc97); mrope says the model keeps exact int64 positions beside each ring row
// (QSARawKeyCache, common/qsa_indexer.py:908-924).
func qwen4ExpAttentionRuns(main, scorer model.Node, tp, blockSize, numSpec int, indexerDType string, mrope bool) ([]KVLayerRun, error) {
	if main.AttentionKind != sparseGQA || !main.ReadsEngineKV() {
		return nil, fmt.Errorf("qwen4exp: the main node is not a sparse_gqa node that holds the engine's KV")
	}
	if scorer.AttentionKind != sparseGQA || scorer.ReadsEngineKV() || scorer.CompressRatio < 1 {
		return nil, fmt.Errorf("qwen4exp: the scorer is not a sparse_gqa node without engine KV and with a compress_ratio")
	}
	var elem int
	switch indexerDType {
	case "", "auto", "bf16":
		elem = 2
	case "fp8":
		elem = 1
	default:
		return nil, fmt.Errorf("qwen4exp: indexer_kv_dtype %q: the QSA indexer supports only bf16 or fp8 (nvidia/qsa_indexer.py:179-186@3b3ffc97)", indexerDType)
	}
	ratio := scorer.CompressRatio
	if blockSize%ratio != 0 {
		return nil, fmt.Errorf("qwen4exp: block_size %d is not divisible by the compression ratio %d (common/qsa_indexer.py:870-873@3b3ffc97)", blockSize, ratio)
	}
	keyWidth := scorer.HeadDim
	ringWidth := keyWidth
	if mrope {
		// round_up(key, 4) bf16 slots, then 3 axes x 4 bf16 slots of int64 positions.
		ringWidth = (keyWidth+3)/4*4 + 3*4
	}
	return []KVLayerRun{
		{Count: 1, Spec: "full", NumKVHeads: max(main.NumKVHeads/max(tp, 1), 1), HeadSize: main.HeadDim},
		{Count: 1, Spec: "circular_buffer", NumKVHeads: 1, HeadSize: ringWidth, BlockSize: qsaRingRows(ratio, numSpec), ElemBytes: 2},
		{Count: 1, Spec: "mla", NumKVHeads: 1, HeadSize: keyWidth, BlockSize: blockSize, TokensPerState: ratio, ElemBytes: elem},
	}, nil
}

// hasSparseGQA is whether g has a sparse_gqa layer, whose indexer reads indexer_kv_dtype
// (QSAIndexer, nvidia/qsa_indexer.py:168-170@3b3ffc97).
func hasSparseGQA(g *model.Graph) bool {
	for _, k := range g.LayerKinds {
		for _, n := range k.Nodes {
			if n.Op == model.OpAttention && n.AttentionKind == sparseGQA {
				return true
			}
		}
	}
	return false
}

// qsaLayerRuns is the runs of the QSA layer whose main node is n in layer kind lk: nothing for the
// indexer's scorer, which registers its caches with its main node. The MTP module's layer (draft)
// has the same caches, marked as the drafter's. The main cache states its element size, the
// cache dtype's (qsa.py:856-867@3b3ffc97), as the ring's and the indexer's cache do, so the pool's page
// bytes are the specs' and none is taken from the memory model's, which counts the graph's
// stated caches at a width the TP split does not give (inference-sim/inference-sim#2491).
func qsaLayerRuns(g *model.Graph, id string, lk model.LayerKind, n model.Node, tp int, e engineconfig.Engine, draft bool) ([]KVLayerRun, error) {
	if !n.ReadsEngineKV() {
		return nil, nil
	}
	var scorer *model.Node
	for i := range lk.Nodes {
		if c := lk.Nodes[i]; c.Op == model.OpAttention && c.AttentionKind == sparseGQA && !c.ReadsEngineKV() {
			scorer = &lk.Nodes[i]
		}
	}
	if scorer == nil {
		return nil, fmt.Errorf("layer kind %s: a sparse_gqa attention node with no indexer scorer beside it", id)
	}
	numSpec := 0
	if e.Speculative != nil {
		numSpec = e.Speculative.NumSpecTokens
	}
	runs, err := qwen4ExpAttentionRuns(n, *scorer, tp, e.BlockSize, numSpec, e.IndexerKVDType, true)
	if err != nil {
		return nil, fmt.Errorf("layer kind %s: %w", id, err)
	}
	elem, err := attentionElemBytes(e.CacheDType, g)
	if err != nil {
		return nil, fmt.Errorf("layer kind %s: %w", id, err)
	}
	runs[0].ElemBytes = int(elem)
	for i := range runs {
		runs[i].Draft = draft
	}
	return runs, nil
}
