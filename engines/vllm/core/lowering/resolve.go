// Original to blis-vllm.
// Moved unchanged from blis-substrate's kernel (kernel/new.go,
// kernel/sparse_mla.go and kernel/draft.go at 00817b10798cbc00f560e51921c30c7084fa5e0c), when the
// engine-settings resolution left the cost model (inference-sim/inference-sim#2479).

package lowering

import (
	"fmt"
	"sort"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// attentionKinds is every attention kind a layer of the target stack reads the engine's
// cache with. A speculator's layers are not the target's, and a kind declared but not
// stacked runs nowhere.
func attentionKinds(g *model.Graph) map[model.AttentionKind]bool {
	byID := map[string]model.LayerKind{}
	for _, lk := range g.LayerKinds {
		byID[lk.ID] = lk
	}
	kinds := map[model.AttentionKind]bool{}
	for _, id := range g.Stack.Expand() {
		for _, n := range byID[id].Nodes {
			if n.ReadsEngineKV() {
				kinds[n.AttentionKind] = true
			}
		}
	}
	return kinds
}

// dsMLAStateBytes is the packed page cell, in bytes per token per layer, of the cache
// layouts that state their own size.
var dsMLAStateBytes = map[string]float64{"fp8_ds_mla": 656, "nvfp4_ds_mla": 352}

// latentAttention reports whether an attention kind keeps a latent (MLA) cache, which is
// what the engine's MLA attention implementations serve.
func latentAttention(kind model.AttentionKind) bool {
	return kind == model.AttentionMLA || kind == model.AttentionSparseMLA
}

// a100Parts are the catalog's A100 parts, by catalog key. vLLM's batch defaults
// exclude an A100 by its device name (EngineArgs.get_batch_defaults, vllm/engine/arg_utils.py:
// 3024-3123@3b3ffc97: the 70 GiB tier applies to a device not named A100, and at the pin not
// to a GB10, which the catalog does not carry), an identity the compute
// capability does not carry -- SM80 is every A100, and SM89 parts such as the L40S are not
// A100s but are not SM80 either -- so the parts are named exactly rather than matched by a
// substring of the name.
var a100Parts = map[string]bool{"a100-80": true, "a100-sxm": true}

// isA100 reports whether the chip is one of the catalog's A100 parts.
func isA100(chip hardware.Chip) bool { return a100Parts[chip.Name] }

// defaultMaxNumSeqs is vLLM's default sequence cap for a part in the
// OpenAI-API-server context (EngineArgs.get_batch_defaults, vllm/engine/arg_utils.py:
// 3024-3123@3b3ffc97): 1,024 on a part with at least 70 GiB that is not an A100, 256 otherwise.
func defaultMaxNumSeqs(chip hardware.Chip) int {
	if chip.MemoryGiB >= 70 && !isA100(chip) {
		return 1024
	}
	return 256
}

// defaultMaxNumBatchedTokens is vLLM's default token budget for a part, in the
// OpenAI-API-server usage context an llm-d deployment serves through
// (EngineArgs.get_batch_defaults, vllm/engine/arg_utils.py:3024-3123@3b3ffc97): 16,384 on a part
// with at least 160 GiB, 8,192 on one with at least 70 GiB that is not an A100, 2,048
// otherwise.
func defaultMaxNumBatchedTokens(chip hardware.Chip) int {
	switch {
	case chip.MemoryGiB >= 160:
		return 16384
	case chip.MemoryGiB >= 70 && !isA100(chip):
		return 8192
	}
	return 2048
}

// servedDType resolves the format the linear layers are served in.
//
// A quantization the kernel does not recognize is an error rather than a fallback to the
// checkpoint's width: silently serving a request for, say, awq at bf16 would report weight
// bytes and a compute peak that are both wrong, with nothing saying so.
//
// A checkpoint already stored in the format the value names is served as stored. vLLM reads a
// pre-quantized checkpoint's own method from its quantization_config and raises when the stated
// value differs (ModelConfig._verify_quantization, vllm/config/model.py:1475-1567@3b3ffc97), so a
// stated mxfp4 or modelopt_fp4 on gpt-oss-120b or Kimi-K2.5-NVFP4 names the method the checkpoint
// is loaded with and quantizes nothing further: their attention and heads stay BF16
// (Mxfp4Config gives every LinearBase UnquantizedLinearMethod; ModelOpt leaves its exclusions
// unquantized). The graph states that layout node by node, under a 16-bit global width. Taking the
// stated format as the served one priced the step's unshaped work (attention prefill, the dense
// ramp) at a four-bit compute peak the engine does not run it at.
func servedDType(g *model.Graph, quantization string) (model.DType, error) {
	checkpoint := g.Global.WeightDType
	d, err := statedDType(checkpoint, quantization)
	if err != nil || d == checkpoint {
		return d, err
	}
	if storesNode(g, d) {
		return checkpoint, nil
	}
	return d, nil
}

// storesNode reports whether any weight node of g states d as its own stored width.
func storesNode(g *model.Graph, d model.DType) bool {
	found := false
	g.EachNode(func(_ string, n model.Node) {
		if (n.Op == model.OpGEMM || n.Op == model.OpGroupedGEMM) && n.WeightDType == d {
			found = true
		}
	})
	return found
}

// statedDType is the format a quantization value names, the checkpoint's own where it names none.
func statedDType(checkpoint model.DType, quantization string) (model.DType, error) {
	switch quantization {
	case "":
		return checkpoint, nil
	case "fp8", "ptpc_fp8", "fbgemm_fp8", "modelopt":
		return model.DTypeFP8, nil
	case "modelopt_fp4", "nvfp4":
		return model.DTypeNVFP4, nil
	case "bitsandbytes", "awq", "awq_marlin", "gptq", "gptq_marlin", "compressed-tensors":
		// These are weight-only integer formats whose packed width depends on a
		// per-checkpoint bit count the flag does not carry. A checkpoint serving one of
		// them records the width in its own quantization_config, which the graph already
		// read, so the flag adds nothing and the graph governs.
		return checkpoint, nil
	}
	return "", fmt.Errorf(
		"quantization %q is not one this kernel prices; add it to servedDType with its "+
			"weight width rather than letting it fall through to %s",
		quantization, checkpoint)
}

// mxfp4ExpertsOnly reports whether a stated quantization is one of vLLM's MXFP4 methods, which
// quantize the routed experts and nothing else, on a checkpoint whose routed experts are stored in
// MXFP4. It returns vLLM's refusal for a stated MXFP4 method the checkpoint cannot be served with.
//
// At the pin both methods leave every linear layer unquantized: Mxfp4Config.get_quant_method returns
// UnquantizedLinearMethod for a LinearBase ("MXFP4 linear layer is not implemented",
// vllm/model_executor/layers/quantization/mxfp4.py:99-115@3b3ffc97) and an MXFP4 MoE method for the
// routed experts; GptOssMxfp4Config is that config with the GPT-OSS MoE method (:124-157). So the
// linear layers run at the checkpoint's own width, and the experts at the width the graph states for
// them. "gpt_oss_mxfp4" is the method GptOssMxfp4Config.override_quantization_method names for a
// GPT-OSS checkpoint whose quant_method is mxfp4 (:136-154), and the name vLLM logs as the engine's
// quantization; it is the checkpoint's own method only for model_type gpt_oss.
func mxfp4ExpertsOnly(g *model.Graph, quantization string) (bool, error) {
	if quantization != "mxfp4" && quantization != "gpt_oss_mxfp4" {
		return false, nil
	}
	if !routedExpertsIn(g, model.DTypeMXFP4) {
		return false, fmt.Errorf("quantization %q quantizes the routed experts as MXFP4, and %s stores no "+
			"routed experts in MXFP4, so vLLM cannot load it with this method "+
			"(vllm/model_executor/layers/quantization/mxfp4.py:99-157@3b3ffc97)", quantization, g.Name)
	}
	if quantization == "gpt_oss_mxfp4" && g.Global.Architecture != "GptOssForCausalLM" {
		return false, fmt.Errorf("quantization %q is the GPT-OSS checkpoints' method, and %s is a %s: vLLM "+
			"accepts it only for model_type gpt_oss (GptOssMxfp4Config.override_quantization_method, "+
			"vllm/model_executor/layers/quantization/mxfp4.py:136-154@3b3ffc97)",
			quantization, g.Name, g.Global.Architecture)
	}
	return true, nil
}

// routedExpertsIn reports whether every routed-expert GroupedGEMM of the graph stores its weights
// in d, and the graph has at least one.
func routedExpertsIn(g *model.Graph, d model.DType) bool {
	found := false
	for _, lk := range g.LayerKinds {
		for _, n := range lk.Nodes {
			if n.Op != model.OpGroupedGEMM || n.IsSharedExpert() {
				continue
			}
			w := n.WeightDType
			if w == "" {
				w = g.Global.WeightDType
			}
			if w != d {
				return false
			}
			found = true
		}
	}
	return found
}

// cacheDTypeBytes resolves the KV or state cache width.
//
// "auto" follows the model's COMPUTE dtype: vLLM sizes an auto cache at
// model_config.dtype (vllm/platforms/interface.py:1016-1017@3b3ffc97, vllm/utils/torch_utils.py:546-548@3b3ffc97),
// which is bf16 or fp16 whatever the weights are stored in. That is not the
// weight storage width on a quantized checkpoint, and the difference is not cosmetic. A
// W4A16 checkpoint -- Kimi-K2.5 is compressed-tensors int4 at group_size 32 -- stores
// weights at four bits and computes in bf16, so following the weight width gave a
// half-byte KV element and, once paged, a per-block figure of zero. An fp8-served model is
// the same case: its linears return out_dtype=x.dtype, so its activations and an auto
// cache stay bf16, and an earlier form that sized it at one byte halved its cache.
//
// WHAT THIS CANNOT SEE. "auto" is resolved against the checkpoint before it reaches the
// cache: a quantization config declaring a KV algorithm (a ModelOpt checkpoint with
// kv_cache_quant_algo) turns it into that dtype (resolve_kv_cache_dtype_string,
// vllm/utils/torch_utils.py:503-518), and DeepSeek-V4 turns it into fp8_ds_mla when its
// backend uses that layout (vllm/models/deepseek_v4/attention.py:113-126@3b3ffc97). (DeepSeek-V3.2
// keeps "auto" at the model dtype, vllm/model_executor/models/config.py:117-119@3b3ffc97, whatever the
// cache.py:127 docstring says.) The graph carries neither, so such a deployment should
// state its cache dtype; "auto" here is the model dtype.
func cacheDTypeBytes(declared string, fallback model.DType) float64 {
	switch declared {
	case "", "auto":
		// A weight format narrower than 16 bits is a storage width, not a compute width:
		// the model computes in bf16 (or fp16) and the cache follows that. A 16- or 32-bit
		// format is its own compute width and passes through.
		if fallback.Bytes() < 2 {
			return model.DTypeBF16.Bytes()
		}
		return fallback.Bytes()
	case "fp8", "fp8_e4m3", "fp8_e5m2", "fp8_inc", "fp8_ds_mla":
		return 1
	case "bfloat16", "float16":
		return 2
	case "nvfp4", "nvfp4_4over6":
		// Four-bit data plus an fp8 scale per 16 elements: head_size/2 + head_size/16
		// bytes a head (nvfp4_kv_cache_full_dim, vllm/utils/torch_utils.py:543-545).
		return 0.5 + 1.0/16
	case "nvfp4_ds_mla":
		// Its 352-byte cell is applied where it is served (dsMLAStateBytes); this is only
		// the per-element width a latent model never prices with.
		return 0.5
	case "float32":
		return 4
	}
	// checkCacheDTypes has refused every other name, so this is unreachable from New.
	return fallback.Bytes()
}

// The KV cache dtypes vLLM accepts (CacheDType, vllm/config/cache.py:44-68@3b3ffc97), split by
// whether this kernel prices them. The turboquant, octave, ultraquant, mxfp4_mla and per-token-head
// formats are real but
// carry per-token scales or packings whose page size this kernel does not compute
// (MLACommonBackend.customize_spec, mla_attention.py:2000-2012@3b3ffc97, for the per-token-head
// ones), so they are refused rather than priced at a width they do not have. Some of the
// priced ones are refused for a model as well (checkCacheDTypes).
var (
	pricedCacheDTypes = map[string]bool{
		"": true, "auto": true, "float16": true, "bfloat16": true, "fp8": true,
		"fp8_e4m3": true, "fp8_e5m2": true, "fp8_inc": true, "fp8_ds_mla": true,
		"nvfp4_ds_mla": true, "nvfp4": true, "nvfp4_4over6": true,
	}
	unpricedCacheDTypes = map[string]bool{
		"turboquant_k8v4": true, "turboquant_4bit_nc": true, "turboquant_k3v4_nc": true,
		"turboquant_3bit_nc": true, "int4_per_token_head": true,
		"int8_per_token_head": true, "fp8_per_token_head": true,
		// Added at the pin (vllm/config/cache.py:58-61, 67@3b3ffc97).
		"octave_k3v4": true, "octave_k3v3": true, "octave_k3v3_compact": true,
		"ultraquant_4bit": true, "mxfp4_mla": true,
	}
	// The recurrent state dtypes (MambaDType, vllm/config/cache.py:176@3b3ffc97).
	mambaCacheDTypes = map[string]bool{
		"": true, "auto": true, "float32": true, "float16": true, "bfloat16": true,
	}
)

// checkCacheDTypes refuses a cache dtype the engine does not accept, one it accepts that
// this kernel does not price, and one no backend serves for this model's attention kind:
//
//   - fp8_inc is listed by no CUDA attention backend (it appears only in
//     vllm/config/cache.py:51 and vllm/utils/torch_utils.py:54@3b3ffc97);
//   - fp8_ds_mla and nvfp4_ds_mla are listed only by the sparse-MLA backends;
//   - plain nvfp4 on a latent model is refused outright (validate_nvfp4_kv_cache_with_mla,
//     vllm/config/vllm.py:3874-3890@3b3ffc97).
//
// An unchecked name used to fall through to the weight width, which on an nvfp4-served
// model charged an unknown cache at half a byte.
//
// The question is asked of every kind the target stack holds, not of one kind standing for
// the model: a dtype must be served for each of them. An earlier form took the kind from
// the LAST-declared layer kind, so DeepSeek-V4.1-Flash, whose last declaration is a DSpark
// draft layer outside the target stack, was refused fp8_ds_mla as if it were plain MLA.
func checkCacheDTypes(cache, mamba string, kinds map[model.AttentionKind]bool) error {
	latent := false
	var notSparse model.AttentionKind
	for _, kind := range sortedKinds(kinds) {
		latent = latent || latentAttention(kind)
		if kind != model.AttentionSparseMLA && notSparse == "" {
			notSparse = kind
		}
	}
	switch {
	case cache == "fp8_inc":
		return fmt.Errorf("cache_dtype fp8_inc is served by no CUDA attention backend in " +
			"vLLM")
	case strings.HasSuffix(cache, "_ds_mla") && (len(kinds) == 0 || notSparse != ""):
		return fmt.Errorf("cache_dtype %q is served only by the sparse-MLA backends, and "+
			"this model's attention includes %s", cache, notSparse)
	case strings.HasPrefix(cache, "nvfp4") && !strings.HasSuffix(cache, "_ds_mla") &&
		latent:
		return fmt.Errorf("cache_dtype %q on a latent-attention model: vLLM "+
			"refuses plain nvfp4 with MLA (vllm/config/vllm.py:3874-3890@3b3ffc97)", cache)
	case unpricedCacheDTypes[cache]:
		return fmt.Errorf("cache_dtype %q is a vLLM format this kernel does not "+
			"price: its page carries scales or a packing the kernel does not size", cache)
	case !pricedCacheDTypes[cache]:
		return fmt.Errorf("cache_dtype %q is not a vLLM cache dtype "+
			"(vllm/config/cache.py:44-68@3b3ffc97); the engine refuses it", cache)
	case !mambaCacheDTypes[mamba]:
		return fmt.Errorf("mamba_cache_dtype %q is not a vLLM recurrent state "+
			"dtype (vllm/config/cache.py:176@3b3ffc97); the engine refuses it", mamba)
	}
	return nil
}

// sortedKinds returns a set's kinds in a fixed order, so a refusal names the same kind
// every time.
func sortedKinds(kinds map[model.AttentionKind]bool) []model.AttentionKind {
	out := make([]model.AttentionKind, 0, len(kinds))
	for kind := range kinds {
		out = append(out, kind)
	}
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

// dsaHeadDim is the head width that marks a DSA sparse-MLA layer: kv_lora_rank 512 plus
// qk_rope_head_dim 64.
const dsaHeadDim = 576

// dsaBlockSize is the kernel block every DSA deployment runs on CUDA, and the block size the
// engine picks when none is stated. The indexer's backend accepts exactly 64
// (DeepseekV32IndexerBackend.get_supported_kernel_block_sizes,
// vllm/v1/attention/backends/mla/indexer.py:240-241@3b3ffc97), and every sparse-MLA backend accepts 64,
// so with no stated size the platform picks 64 (update_block_size_for_backend,
// vllm/platforms/interface.py:797-828@3b3ffc97, through _preferred_block_size_for_backends,
// interface.py:729-794@3b3ffc97). A stated size must be a multiple of 64: a multiple runs 64-token kernel blocks
// inside it (select_common_block_size, vllm/v1/worker/utils.py:535-593@3b3ffc97), and anything else is
// refused -- at backend selection, where the size fails every candidate's
// supports_block_size (vllm/v1/attention/backend.py:135-151@3b3ffc97; "No valid attention backend",
// vllm/platforms/cuda.py:513-517@3b3ffc97), or, where a sparse backend takes it (32 on FlashInfer,
// SM100), at select_common_block_size, which the indexer fails ("No common block size").
const dsaBlockSize = 64

// isDSA reports whether a graph's attention is the DSA family's sparse MLA: some layer of
// its target stack reads the engine's cache with a 576-wide sparse-MLA head.
func isDSA(g *model.Graph) bool {
	if g == nil {
		return false
	}
	byID := map[string]model.LayerKind{}
	for _, lk := range g.LayerKinds {
		byID[lk.ID] = lk
	}
	for _, id := range g.Stack.Expand() {
		for _, n := range byID[id].Nodes {
			if n.ReadsEngineKV() &&
				n.AttentionKind == model.AttentionSparseMLA && n.HeadDim == dsaHeadDim {
				return true
			}
		}
	}
	return false
}

// nopeSparseMLA reports whether a graph's attention is a NoPE sparse MLA (kv_lora_rank 512 and no
// rope dimension, GLM-5.3-Flash) that is not the DeepSeek-V4 family: its layers read the engine's
// cache with a 512-wide sparse-MLA head, which vLLM hands the selector as head size 512
// (kv_lora_rank + qk_rope_head_dim), and which therefore selects FlashInfer's SM90 backend first.
func nopeSparseMLA(g *model.Graph, v4 bool) bool {
	if g == nil || v4 {
		return false
	}
	byID := map[string]model.LayerKind{}
	for _, lk := range g.LayerKinds {
		byID[lk.ID] = lk
	}
	for _, id := range g.Stack.Expand() {
		for _, n := range byID[id].Nodes {
			if n.ReadsEngineKV() && n.AttentionKind == model.AttentionSparseMLA &&
				n.KVLoRARank == 512 && n.QKRopeHeadDim == 0 {
				return true
			}
		}
	}
	return false
}

// deepseekV4Family reports whether a graph is DeepSeek-V4 or V4.1, whose attention runs on
// that family's own FlashMLA backends (vllm/models/deepseek_v4, deepseek_v41) rather than
// the DSA ones. By the architecture the graph names, and nothing else: a 512-wide sparse-MLA
// head is not the family's mark, since GLM-5.3-Flash's sparse layers have one too.
func deepseekV4Family(g *model.Graph) bool {
	switch g.Global.Architecture {
	case "DeepseekV4ForCausalLM", "DeepseekV41ForCausalLM":
		return true
	}
	return false
}

// v4BlockSize is the one kernel block a DeepSeek-V4-family model's sparse backends accept.
// DeepSeek-V4.1's run 64 on SM90 and 128 elsewhere (vllm/models/deepseek_v41/
// sparse_mla.py:115-117@3b3ffc97, vllm/v1/attention/backends/mla/indexer.py:319-325@3b3ffc97;
// the SM12x branch there names no part of the catalog); DeepSeek-V4's run 256 on every part,
// its indexer pages holding 64 rows of a 4:1 stream (vllm/models/deepseek_v4/
// sparse_mla.py:59-61@3b3ffc97, indexer.py:308-311@3b3ffc97). hopper is consulted only for V4.1.
func v4BlockSize(architecture string, hopper func() bool) int {
	if architecture != "DeepseekV41ForCausalLM" {
		return 256
	}
	if hopper() {
		return 64
	}
	return 128
}

// The sparse-MLA backends vLLM 3b3ffc97 lists for SM90 and SM100, by AttentionBackendEnum name
// (vllm/v1/attention/backends/registry.py:132-138@3b3ffc97 and the backend classes).
const (
	backendFlashAttnMLASparse    = "FLASH_ATTN_MLA_SPARSE"
	backendFlashAttnMLASparseFA4 = "FLASH_ATTN_MLA_SPARSE_FA4"
	backendFlashMLASparse        = "FLASHMLA_SPARSE"
	backendFlashInferMLASparse   = "FLASHINFER_MLA_SPARSE"
	backendFlashInferSM90        = "FLASHINFER_MLA_SPARSE_SM90"
)

// sparseMLABackendRequest is what backend selection reads.
type sparseMLABackendRequest struct {
	cache        string // the stated cache dtype; "" is "auto"
	headsPerRank int    // query heads per tensor-parallel rank
	// kvLoRARank and qkRopeHeadDim are the MLA layer's latent dimensions. vLLM hands the
	// selector head_size = kv_lora_rank + qk_rope_head_dim (MLAAttention, get_attn_backend,
	// vllm/model_executor/layers/attention/mla_attention.py:543-551@3b3ffc97), and the
	// backends read both from the model's config.
	kvLoRARank, qkRopeHeadDim int
	// indexTopK is the indexer's top-k (index_topk); 0 states none.
	indexTopK    int
	sm100        bool
	preHopper    bool // a part below compute capability 9.0 (see Kernel.preHopper)
	tp, dcp, pcp int
}

// fa4SparseHeads are the gathered query-head counts FA4 sparse MLA runs: 8 to 64 under DCP, and
// 128 too without it (FlashAttnMLASparseFA4Backend.supports_combination,
// vllm/v1/attention/backends/mla/flashattn_mla_sparse.py:336-347@3b3ffc97).
func fa4SparseHeads(gathered, dcp int) bool {
	switch gathered {
	case 8, 16, 32, 64:
		return true
	case 128:
		return dcp <= 1
	}
	return false
}

// sparseMLABackend returns the backend vLLM 3b3ffc97 runs a sparse-MLA layer on and the cache
// layout that backend allocates, or an error naming why the engine would not start.
//
// SELECTION is the platform's priority list, each candidate filtered by its own checks
// (CudaPlatform.get_valid_backends, vllm/platforms/cuda.py:419-459@3b3ffc97, and
// AttentionBackend.validate_configuration, vllm/v1/attention/backend.py:296-389@3b3ffc97: the
// kv-cache dtype, the head size, the compute capability, DCP and PCP support, then the
// backend's supports_combination). For a sparse-MLA layer the lists are
// (_get_backend_priorities, cuda.py:94-153@3b3ffc97; the dense MLA backends ahead of them reject
// a sparse layer):
//
//   - SM100: FlashInfer then FlashMLA-sparse for a quantized cache (is_quantized_kv_cache); for a
//     16-bit one, FA4 sparse, FlashInfer then FlashMLA-sparse when a rank holds at most 16 heads,
//     and FlashMLA-sparse then FlashInfer otherwise (:95-131).
//   - SM90 (and the SM8x parts, where no sparse backend passes its capability check):
//     FlashAttention's sparse MLA, FlashMLA-sparse, FlashInfer's SM90 sparse MLA; with a head size
//     of 512 (a NoPE latent, GLM-5.3-Flash: kv_lora_rank 512, qk_rope_head_dim 0) FlashInfer's
//     SM90 backend is tried first (:137-153).
//
// Each candidate is skipped where it does not take the layout:
//
//   - FlashAttention sparse (SM90): auto, float16, bfloat16; no DCP (its implementation keeps
//     supports_dcp False, and supports_combination refuses DCP); the model states index_topk
//     (flashattn_mla_sparse.py:43-47@3b3ffc97, flashattn_mla_sparse.py:86-121@3b3ffc97).
//   - FA4 sparse (SM100): auto, bfloat16; head size 576; index_topk a multiple of 128;
//     (kv_lora_rank, qk_rope_head_dim) == (512, 64); a gathered head count fa4SparseHeads takes;
//     and every check of FlashInfer's below (flashattn_mla_sparse.py:281-348@3b3ffc97).
//   - FlashMLA-sparse (SM90, SM100): auto, bfloat16, fp8_ds_mla, "fp8" as an alias for it,
//     nvfp4_ds_mla, the last on SM100 only; head size 576 or 512, and 512 only on SM90 for a NoPE
//     model with an auto, 16-bit or fp8_ds_mla cache; supports DCP (flashmla_sparse.py:184-296,
//     :803@3b3ffc97).
//   - FlashInfer (SM100): auto, float16, bfloat16, fp8, fp8_e4m3, nvfp4_ds_mla; head size 512 or
//     576; not PCP with DCP; a NoPE model only at kv_lora_rank 512; the model states index_topk
//     (flashinfer_mla_sparse.py:57-189@3b3ffc97); supports DCP (:794).
//   - FlashInfer SM90: auto, bfloat16, fp8, fp8_e4m3; head size 512 or 576; no DCP (its
//     implementation inherits supports_dcp False, vllm/v1/attention/backend.py:835@3b3ffc97);
//     kv_lora_rank 512 and qk_rope_head_dim 0 or 64 (flashinfer_mla_sparse_sm90.py:154-236@3b3ffc97).
//
// No candidate left is vLLM's ValueError "No valid attention backend found for <device> with
// <config>" (CudaPlatform.get_attn_backend_cls, cuda.py:513-517@3b3ffc97).
//
// LAYOUT. FlashMLA-sparse serves any quantized cache other than nvfp4_ds_mla as fp8_ds_mla
// (_canonicalize_sparse_mla_kv_cache_dtype, mla_attention.py:380-397@3b3ffc97), which is a
// 656-byte cell rather than the 576 bytes "fp8" would hold.
//
// THE CHOSEN BACKEND'S OWN CHECKS run after it is chosen, so they refuse the layout rather than
// pass it to another backend:
//
//   - FlashInfer runs an nvfp4_ds_mla cache on FlashInfer's prims_ts kernel only, which needs
//     (kv_lora_rank, qk_rope_head_dim) == (512, 64) (use_prims_ts and
//     _prims_ts_unsupported_reason, flashinfer_mla_sparse.py:507-565@3b3ffc97, called from
//     FlashInferMLASparseImpl.__init__, :863).
//   - FlashMLA-sparse's metadata builder (FlashMLASparseMetadataBuilder.__init__,
//     flashmla_sparse.py:434-525@3b3ffc97) refuses PCP with DCP on a cache that is not fp8_ds_mla,
//     and, under DCP on a quantized cache (QUANTIZED_DS_MLA_CACHE_FORMATS, :165-167), DCP without
//     PCP at 32 or more heads a rank (MIN_HEADS_FOR_BF16_PREFILL, :76; use_fp8_mixed_batch,
//     :97-104), and more than 128 gathered query heads (FP8_SPARSE_DECODE_MAX_HEADS, :94): heads x
//     dcp without PCP, heads x tp under PCP where dcp exceeds pcp, else heads. The 16-bit kernel
//     returns the log-sum-exp for every token and pads the gathered heads itself, so a 16-bit
//     cache meets none of these. The combine backend is not read.
//
// COVERAGE LIMITS: an "auto" cache is taken as 16-bit, which it is unless the checkpoint states
// a KV quantization -- a ModelOpt checkpoint's kv_cache_quant_algo turns "auto" into fp8_e4m3 or
// nvfp4 before any backend is chosen (MODELOPT_TO_VLLM_KV_CACHE_DTYPE_MAP and
// resolve_kv_cache_dtype_string, vllm/utils/torch_utils.py), and the graph does not record it.
// The installed kernels are assumed present: FlashAttention's MLA build for both FlashAttention
// backends (flash_attn_supports_mla, _fa4_cute_mla_available), FlashInfer for FA4 and both
// FlashInfer backends, FlashInfer 0.6.18 or later for the SM90 one (has_flashinfer_sm90_nope_mla),
// and FlashInfer's prims_ts decode for an nvfp4_ds_mla cache (has_flashinfer_prims_ts_sparse_mla,
// vllm/utils/flashinfer.py:509-528@3b3ffc97; inferred present from vLLM's pinned
// flashinfer-python 0.7.6.post1, requirements/cuda.txt@3b3ffc97, past the 0.7.3 the probe
// names). FlashInfer checks qk_nope_head_dim (128 or 192 with RoPE, 256 for a NoPE model), which
// the graph does not state: the catalog's DSA family (192) and GLM-5.3-Flash (256) satisfy it.
// HiSparse and micro-batching are off. The SM120 parts' backend has no part in the catalog.
func sparseMLABackend(r sparseMLABackendRequest) (backend, layout string, err error) {
	if r.preHopper {
		return "", "", fmt.Errorf("no sparse-MLA backend runs below compute capability 9.0 -- " +
			"each requires SM90, SM100 or SM120 -- so vLLM finds none for a sparse-MLA layer " +
			"on this part and refuses it at startup (\"No valid attention backend found\", " +
			"CudaPlatform.get_attn_backend_cls, vllm/platforms/cuda.py:513-517@3b3ffc97)")
	}
	cache := r.cache
	if cache == "" {
		cache = "auto"
	}
	quantized := strings.HasPrefix(cache, "fp8") || strings.HasPrefix(cache, "nvfp4") ||
		strings.HasSuffix(cache, "per_token_head")
	lists := func(dtypes ...string) bool {
		for _, d := range dtypes {
			if d == cache {
				return true
			}
		}
		return false
	}
	headSize := r.kvLoRARank + r.qkRopeHeadDim
	nope := r.qkRopeHeadDim == 0
	headSizeIn := func(sizes ...int) bool {
		for _, s := range sizes {
			if s == headSize {
				return true
			}
		}
		return false
	}
	pcpWithDCP := r.pcp > 1 && r.dcp > 1
	flashInfer := r.sm100 && lists("auto", "float16", "bfloat16", "fp8", "fp8_e4m3", "nvfp4_ds_mla") &&
		headSizeIn(512, 576) && !pcpWithDCP && (!nope || r.kvLoRARank == 512) && r.indexTopK > 0
	accepts := map[string]bool{
		backendFlashAttnMLASparse: !r.sm100 && r.dcp <= 1 && lists("auto", "float16", "bfloat16") &&
			r.indexTopK > 0,
		backendFlashAttnMLASparseFA4: flashInfer && lists("auto", "bfloat16") && headSize == 576 &&
			r.indexTopK%128 == 0 && r.kvLoRARank == 512 && r.qkRopeHeadDim == 64 &&
			fa4SparseHeads(r.headsPerRank*max(r.dcp, 1), r.dcp),
		backendFlashMLASparse: lists("auto", "bfloat16", "fp8_ds_mla", "fp8") && headSizeIn(512, 576) &&
			(headSize != 512 || !r.sm100 && nope && cache != "fp8") ||
			r.sm100 && cache == "nvfp4_ds_mla" && headSize == 576,
		backendFlashInferMLASparse: flashInfer,
		backendFlashInferSM90: !r.sm100 && r.dcp <= 1 && lists("auto", "bfloat16", "fp8", "fp8_e4m3") &&
			headSizeIn(512, 576) && r.kvLoRARank == 512 && (r.qkRopeHeadDim == 0 || r.qkRopeHeadDim == 64),
	}
	var order []string
	switch {
	case !r.sm100 && headSize == 512:
		order = []string{backendFlashInferSM90, backendFlashAttnMLASparse, backendFlashMLASparse}
	case !r.sm100:
		order = []string{backendFlashAttnMLASparse, backendFlashMLASparse, backendFlashInferSM90}
	case quantized:
		order = []string{backendFlashInferMLASparse, backendFlashMLASparse}
	case r.headsPerRank <= 16:
		order = []string{backendFlashAttnMLASparseFA4, backendFlashInferMLASparse, backendFlashMLASparse}
	default:
		order = []string{backendFlashMLASparse, backendFlashInferMLASparse}
	}
	for _, b := range order {
		if accepts[b] {
			backend = b
			break
		}
	}
	if backend == "" {
		return "", "", fmt.Errorf("no sparse-MLA backend takes a %q cache at head size %d with "+
			"dcp %d, pcp %d on this part (candidates %s), so vLLM refuses this layout at startup "+
			"(\"No valid attention backend found\", CudaPlatform.get_attn_backend_cls, "+
			"vllm/platforms/cuda.py:513-517@3b3ffc97)", cache, headSize, r.dcp, r.pcp, strings.Join(order, ", "))
	}
	layout = cache
	if backend == backendFlashInferMLASparse && cache == "nvfp4_ds_mla" && (r.kvLoRARank != 512 || r.qkRopeHeadDim != 64) {
		return "", "", fmt.Errorf("FLASHINFER_MLA_SPARSE cannot run the prims_ts kernel: (kv_lora_rank, "+
			"qk_rope_head_dim) (%d, %d) (needs (512, 64)), which vLLM raises at startup "+
			"(use_prims_ts, flashinfer_mla_sparse.py:507-565@3b3ffc97)", r.kvLoRARank, r.qkRopeHeadDim)
	}
	if backend == backendFlashMLASparse && quantized && cache != "nvfp4_ds_mla" {
		layout = "fp8_ds_mla"
	}
	if backend == backendFlashMLASparse && r.dcp > 1 {
		gathered := r.headsPerRank * r.dcp
		if r.pcp > 1 {
			gathered = r.headsPerRank
			if r.dcp > r.pcp {
				gathered = r.headsPerRank * r.tp
			}
		}
		// QUANTIZED_DS_MLA_CACHE_FORMATS (flashmla_sparse.py:165-167@3b3ffc97): what the builder
		// calls an fp8 cache.
		fp8 := layout == "fp8_ds_mla" || layout == "nvfp4_ds_mla"
		switch {
		case r.pcp > 1 && layout != "fp8_ds_mla":
			return "", "", fmt.Errorf("%s: PCP+DCP sparse prefill gathers the KV through the "+
				"fp8_ds_mla upconvert; got a %s cache, which vLLM raises at startup "+
				"(FlashMLASparseMetadataBuilder, flashmla_sparse.py:490-494@3b3ffc97)", backend, layout)
		case fp8 && r.pcp <= 1 && r.headsPerRank >= 32:
			return "", "", fmt.Errorf("%s: DCP for FlashMLA sparse is only supported on the "+
				"mixed-batch fp8 path (num_heads < 32), and this layout puts %d heads on a rank, "+
				"which vLLM raises at startup (FlashMLASparseMetadataBuilder, "+
				"flashmla_sparse.py:497-505@3b3ffc97)", backend, r.headsPerRank)
		case fp8 && gathered > 128:
			return "", "", fmt.Errorf("%s: DCP for FlashMLA sparse gathers %d query heads (%d per "+
				"rank); the fp8 sparse decode kernel runs at most 128, which vLLM raises at "+
				"startup (FlashMLASparseMetadataBuilder, flashmla_sparse.py:519-525@3b3ffc97)",
				backend, gathered, r.headsPerRank)
		}
	}
	return backend, layout, nil
}

// specMethod is a speculative method's name as vLLM runs it: every model-specific
// MTP name (deepseek_mtp, nemotron_h_mtp, ... -- MTPModelTypes, each ending in _mtp) is replaced
// with mtp (vllm/config/speculative.py:75-105, 1536-1540@3b3ffc97).
func specMethod(m string) string {
	if strings.HasSuffix(m, "_mtp") {
		return "mtp"
	}
	return m
}
