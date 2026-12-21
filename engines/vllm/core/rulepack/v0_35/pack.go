// Original to blis-vllm. It began as a copy of an earlier release's pack (moved from
// inference-sim/blis-schemas at c197a5ad5b2091f003ad2c3d016f3ef9738a6459);
// the earlier packs are gone, and git history has them and what moved between them.

// Package v0_35 is the rules pack for vLLM 0.35.0+3b3ffc977c2a (commit 3b3ffc97), the release
// blis-vllm executes (Version). source_test.go checks the data it transcribes against the engine
// source at 3b3ffc97.
//
// Each rule states, in its Because field, what breaks without it. That is not
// decoration: a reader deciding whether to waive a rule needs to know what the rule
// is protecting, and a CI job that waives rules by name needs the list to be
// self-describing.
package v0_35

import (
	"errors"
	"fmt"
	"github.com/inference-sim/inference-sim/substrate/contracts/check"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/pack"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"
)

// ArchGlmMoeDsa is the architecture name of GLM-5, 5.2, 5.2-fp8 and 5.3, the architectures[0] of
// their configuration: the key the cache-dtype hook is registered under
// (vllm/model_executor/models/config.py:2018@3b3ffc97).
const ArchGlmMoeDsa = "GlmMoeDsaForCausalLM"

// ArchPixtral is the architecture string Mistral-Large-4's checkpoints declare
// (PixtralForConditionalGeneration with a mistral_large_4 text model).
const ArchPixtral = "PixtralForConditionalGeneration"

// ArchGlm5NextCausal and ArchGlm5NextConditional are the two architectures GLM-5.3-Flash's
// cache-dtype hook is registered under (vllm/model_executor/models/config.py:2016-2017@3b3ffc97).
const (
	ArchGlm5NextCausal      = "Glm5NextForCausalLM"
	ArchGlm5NextConditional = "Glm5NextForConditionalGeneration"
)

// Version is the engine release this pack describes.
const Version = upstream.Version

// _FLASH_ENGRAM_ARCHITECTURES (vllm/config/engram.py:16-19@3b3ffc97).
var flashEngramArchitectures = set("HYV4FlashForCausalLM", "HYV4FlashVLForConditionalGeneration")

// IsFlashEngram includes the checkpoint name that the VL config rewrites
// (vllm/models/hy_v4_flash/configs.py:66-71,338-354@3b3ffc97).
func IsFlashEngram(arch string) bool {
	return arch == "HYV4FlashForConditionalGeneration" || flashEngramArchitectures[arch]
}

// CheckEngramSharing applies the model-specific restriction in
// vllm/config/engram.py:162-165@3b3ffc97 to both the rule check and the running pool.
func CheckEngramSharing(arch string, shared *bool) error {
	if shared != nil && *shared && IsFlashEngram(arch) {
		return errors.New("engram_config: Flash Engram does not support dp_shared_memory")
	}
	return nil
}

func set[T comparable](vs ...T) map[T]bool {
	m := make(map[T]bool, len(vs))
	for _, v := range vs {
		m[v] = true
	}
	return m
}

// mtpMethods is the engine's MTPModelTypes literal, in declaration order
// (vllm/config/speculative.py:76-106@3b3ffc97, step5_mtp, nemotron3_5_transcribe_mtp and
// nemotron_shortcut_mtp among them). Every name but
// mtp is accepted and rewritten to mtp with a deprecation warning
// (vllm/config/speculative.py), so each is a name a launch line may carry.
var mtpMethods = []string{"deepseek_mtp", "dots3_note_mtp", "mimo_mtp", "mimo_v2_mtp",
	"glm4_moe_mtp", "glm4_moe_lite_mtp", "glm_ocr_mtp", "ernie_mtp", "nemotron_h_mtp",
	"nemotron3_5_transcribe_mtp", "nemotron_shortcut_mtp", "exaone_moe_mtp", "exaone4_5_mtp", "qwen3_next_mtp", "qwen4_exp_mtp", "qwen3_5_mtp",
	"longcat_flash_mtp", "bailing_hybrid_v3_mtp", "minimax_m3_mtp", "bailing_hybrid_mtp",
	"mtp", "kimi_k3_mtp", "pangu_ultra_moe_mtp", "step3p5_mtp", "step5_mtp", "hy_v3_mtp", "hy_v4_mtp",
	"gemma4_mtp", "inkling_mtp", "glm5_next_mtp"}

// engramRefusesDBO are the architectures whose Engram layers vLLM refuses beside dual-batch
// overlap or microbatching (vllm/config/vllm.py:1607-1622@3b3ffc97; the two HY-V4-Flash ones came
// with 6841d5fd5a).
var engramRefusesDBO = set(enginefacts.ArchDeepseekV41, "HYV4FlashForCausalLM", "HYV4FlashVLForConditionalGeneration")

// servedArchitecture is the architecture vLLM serves a checkpoint's architecture as. A Hy4-flash
// checkpoint names HYV4FlashForConditionalGeneration, which vLLM's registry lacks; its config has a
// vision_config, so HYV4FlashConfig.from_dict builds a HYV4FlashVLConfig, which rewrites that name
// to HYV4FlashVLForConditionalGeneration (vllm/models/hy_v4_flash/configs.py:66-71,
// 338-354@3b3ffc97). Every other name is served as it is.
func servedArchitecture(arch string) string {
	if arch == "HYV4FlashForConditionalGeneration" {
		return "HYV4FlashVLForConditionalGeneration"
	}
	return arch
}

// mlaPrefillBackends are the in-tree members of the engine's MLAPrefillBackendEnum
// (vllm/v1/attention/backends/mla/prefill/registry.py:37-69@3b3ffc97). attention_config parses
// mla_prefill_backend by looking the upper-cased name up in it and refuses one it lacks
// (vllm/config/attention.py:320-326@3b3ffc97). A plugin can add a member under a new name
// (mla/prefill/registry.py:193-194@3b3ffc97), and vllm serve loads plugins while it builds its parser, before it parses
// the flag (vllm/engine/arg_utils.py:3340-3342@3b3ffc97), so a name outside this set may be a
// plugin's. CUSTOM is the member an out-of-tree backend can take instead.
var mlaPrefillBackends = []string{"FLASH_ATTN", "FLASHINFER", "TRTLLM_RAGGED", "TOKENSPEED_MLA",
	"ROCM_AITER_FA", "ROCM_AITER_FLYDSL_FP8", "CPU", "ZEN_CPU", "CUSTOM"}

// pythonIdentifier reports whether name could be a Python identifier, which
// MLAPrefillBackendEnum.register requires of a backend a plugin adds
// (vllm/v1/attention/backends/mla/prefill/registry.py:89-90@3b3ffc97). It is str.isidentifier for
// ASCII: a letter or an underscore, then letters, digits or underscores. A name with any non-ASCII
// character is taken to be one, since Python admits Unicode letters this check does not classify;
// that errs toward the warning, never refusing a name vLLM could serve.
func pythonIdentifier(name string) bool {
	if name == "" {
		return false
	}
	for i, r := range name {
		switch {
		case r > 0x7f:
			return true
		case r == '_', r >= 'A' && r <= 'Z', r >= 'a' && r <= 'z':
		case r >= '0' && r <= '9' && i > 0:
		default:
			return false
		}
	}
	return true
}

// Pack returns the rules pack for this version. It is a function rather than a
// package-level variable so a caller can hold two versions at once — useful when
// comparing what a scenario would mean across releases.
func Pack() *pack.Pack {
	p := &pack.Pack{
		Version: Version,

		// Transcribed from the engine's All2AllBackend literal (vllm/config/parallel.py:53-72
		// @3b3ffc97). Eighteen members, mooncake_ep among them (944ec109da). A name
		// outside this set is priced with the wrong volume basis.
		All2AllBackends: set("naive", "allgather_reducescatter", "pplx",
			"deepep_high_throughput", "deepep_low_latency", "deepep_v2",
			"flashinfer_all2allv", "flashinfer_nvlink_one_sided",
			"flashinfer_nvlink_two_sided", "mori_high_throughput",
			"mori_low_latency", "mori", "moonep", "nixl_ep", "mooncake_ep", "alltoall_batched",
			"passthrough", "auto"),
		// The subset for which the engine makes the MoE input sequence-parallel,
		// which replaces the layer's all-reduce with a reduce-scatter/all-gather
		// pair (use_sequence_parallel_moe, vllm/config/parallel.py:990-1009@3b3ffc97). mooncake_ep
		// joined it at the pin (944ec109da); moonep is not a member.
		SPMoEBackends: set("allgather_reducescatter", "deepep_high_throughput",
			"deepep_low_latency", "deepep_v2", "flashinfer_nvlink_one_sided",
			"mori_high_throughput", "mori_low_latency", "mori", "nixl_ep", "mooncake_ep", "passthrough"),

		// The engine exposes no allreduce-backend name; see v0_29. Unchanged.
		AllReduceBackends: set("custom", "nccl"),

		// Transcribed from the CUDAGraphMode enum, unchanged from v0.29.0.
		CUDAGraphModes: set("NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY",
			"FULL_AND_PIECEWISE"),

		// Transcribed from the CacheDType literal (vllm/config/cache.py:44-66@3b3ffc97):
		// twenty-two members, the ROCm octave dtypes octave_k3v4, octave_k3v3 and
		// octave_k3v3_compact among them. cache_dtype is CacheDType | str, a
		// name a plugin registers with register_kv_cache_dtype (:130); this pack accepts
		// the in-tree names only, so a registered one is refused by name.
		CacheDTypes: set("auto", "float16", "bfloat16", "fp8", "fp8_e4m3",
			"fp8_e5m2", "fp8_inc", "fp8_ds_mla", "nvfp4_ds_mla", "turboquant_k8v4",
			"turboquant_4bit_nc", "turboquant_k3v4_nc", "turboquant_3bit_nc",
			"octave_k3v4", "octave_k3v3", "octave_k3v3_compact", "ultraquant_4bit", "int4_per_token_head", "int8_per_token_head",
			"fp8_per_token_head", "nvfp4", "nvfp4_4over6", "mxfp4_mla"),

		DCPCommBackends: set("ag_rs", "a2a"),

		// The MambaDType literal: a recurrent state's cache dtype is checked against
		// this, not against CacheDTypes, which lacks float32.
		MambaDTypes: set("auto", "float32", "float16", "bfloat16"),

		// The InTreeMoEBackend literal of vllm/config/kernel.py (:128-156@3b3ffc97; the ROCm
		// aiter_triton_mxfp4_mxfp4, aiter_flydsl_mxfp4_bf16 and aiter_triton_mxfp8_mxfp8 among them;
		// 9172ffc42e renamed the literal, as an out-of-tree platform can add names through
		// Platform.get_moe_backends, which CUDA does not), and its MEGA_MOE_BACKENDS
		// (NATIVE_MEGA_MOE_BACKENDS | FLASHINFER_MOE_EP_BACKENDS).
		MoEBackends: set("auto", "triton", "batched_triton", "deep_gemm", "deep_gemm_mega_moe", "cutlass",
			"flashinfer_trtllm", "flashinfer_cutlass", "flashinfer_cutedsl", "flashinfer_moe_ep_cutedsl",
			"flashinfer_b12x", "b12x", "flashinfer_moe_ep_mega_deep_gemm",
			"marlin", "humming", "triton_unfused", "aiter", "aiter_mega_moe", "aiter_triton_mxfp4_bf16", "aiter_triton_mxfp4_mxfp4",
			"aiter_flydsl_mxfp4_bf16", "aiter_triton_mxfp8_mxfp8", "flydsl", "hpc", "emulation", "rdna3", "rdna3_int4_int8"),
		MegaMoEBackends: set("deep_gemm_mega_moe", "flashinfer_moe_ep_cutedsl",
			"flashinfer_moe_ep_mega_deep_gemm"),

		// DeepSeek-V4.1's _use_sequence_parallel on CUDA (vllm/models/deepseek_v41/nvidia/
		// model.py; the ROCm module's is always False, see SequenceParallelCondition):
		// enable_expert_parallel and tensor_parallel_size > 1 and (use_mega_moe or
		// data_parallel_size > 1). The head dropped the pipeline_parallel_size == 1 term.
		// DeepSeek-V4's (vllm/models/deepseek_v4/nvidia/model.py) keeps pipeline parallelism one
		// for the data-parallel route only: (use_mega_moe or (data_parallel_size > 1 and
		// pipeline_parallel_size == 1)).
		// The pages the attention backends of DeepSeek-V4 and V4.1 give the caches they own. V4.1's
		// sparse MLA, mega-attention and indexer backends accept only 64-token pages on SM90 and 128 on
		// SM100 (deepseek_v41/sparse_mla.py:117, 312-313@3b3ffc97, v1/attention/backends/mla/indexer.py:281-325@3b3ffc97),
		// and the engine gives every group the one page all of them accept, so the compressed and
		// indexer caches take 64 tokens on SM90 and 128 on SM100; the window ring takes 32-token blocks
		// on both (deepseek_v41/attention.py:661@3b3ffc97). Every packed record pads its page to the
		// decode kernel's 576 B TMA stride on SM90 (deepseek_v41/attention.py:625, 1380-1382@3b3ffc97)
		// and to 512 B on SM100 (deepseek_v41/attention.py:203-204@3b3ffc97). V4's compressed and indexer
		// caches take 256-token pages, FlashMLA's and the V4 indexer's, and its window ring 64-token ones
		// (deepseek_v4/attention.py:348-356@3b3ffc97; mla/sparse_swa.py:85-87@3b3ffc97), padded to 576 B
		// on both.
		CachePagingRules: map[string]pack.ArchPaging{
			enginefacts.ArchDeepseekV41: {Blocks: map[string]int{"compressed": 64, "index": 64, "swa": 32},
				BlocksByFamily: map[int]map[string]int{10: {"compressed": 128, "index": 128}},
				Alignment:      map[int]int{9: 576, 10: 512}},
			enginefacts.ArchDeepseekV4: {Blocks: map[string]int{"compressed": 256, "index": 256, "swa": 64},
				Alignment: map[int]int{9: 576, 10: 576}},
		},
		ModelSequenceParallelRules: map[string]pack.SequenceParallelCondition{
			enginefacts.ArchDeepseekV41: pack.SequenceParallelCondition{ExpertParallel: true,
				TensorParallelAboveOne: true, MegaMoEOrDataParallelAboveOne: true},
			enginefacts.ArchDeepseekV4: pack.SequenceParallelCondition{ExpertParallel: true,
				TensorParallelAboveOne: true, MegaMoEOrDataParallelAboveOne: true,
				DataParallelRouteNeedsPipelineParallelOne: true},
		},

		// DeepSeek-V4.1's packed layout rewrites auto and fp8 to its backend's record
		// (vllm/models/deepseek_v41/attention.py): mega attention's nvfp4_ds_mla where it
		// serves the layout -- SM100, tp dividing the 8 output groups -- and FlashMLA's
		// fp8_ds_mla otherwise. SM120 runs a plain-row FlashInfer cache, which no
		// resolution here describes.
		//
		// Known gap at the engine head: the SM100 default is mega attention only with no LoRA
		// configured (vllm/models/deepseek_v41/nvidia/model.py, "vllm_config.lora_config is None
		// and DeepseekV4MegaAttnAttention.is_available_for"); a LoRA deployment falls through to
		// FlashMLA, whose record is fp8_ds_mla. ResolveCacheDType is the substrate contract and
		// takes no LoRA argument, so a LoRA deployment of this architecture on SM100 resolves to
		// nvfp4_ds_mla here where the engine runs fp8_ds_mla. Ported from source; no oracle run.
		//
		// TPDivides 8 is DeepSeek-V4.1-Flash's configuration, o_groups 8 over 64 heads:
		// mega attention needs tp to divide both and to leave 8 heads per group
		// (flash_mla_mega_attn.py is_available_for), which every width dividing 8 does
		// here. The pack keys this by architecture, and a checkpoint of the same
		// architecture with another o_groups or head count would need its own entry.
		CacheDTypeResolutions: map[string]pack.CacheDTypeResolutions{
			enginefacts.ArchDeepseekV41: {
				{CapabilityFamily: 10, Requested: []string{"auto", "fp8"}, ResolvesTo: "nvfp4_ds_mla", TPDivides: 8},
				{CapabilityFamily: 10, Requested: []string{"auto", "fp8"}, ResolvesTo: "fp8_ds_mla"},
				{CapabilityFamily: 9, Requested: []string{"auto", "fp8"}, ResolvesTo: "fp8_ds_mla"},
			},
			// GlmMoeDsaForCausalLM.verify_and_update_config changes an unstated (auto) cache dtype to
			// fp8_e4m3 on CUDA capability family 100, SM10x (vllm/model_executor/models/config.py:190-202
			// @3b3ffc97; the hook is registered at :2018). A stated dtype,
			// fp8 included, is not "auto" and runs as stated. GLM-5, 5.2, 5.2-fp8 and 5.3 are this class.
			ArchGlmMoeDsa: {
				{CapabilityFamily: 10, Requested: []string{"auto"}, ResolvesTo: "fp8_e4m3"},
			},
			// Glm5NextModelConfig.verify_and_update_config (vllm/model_executor/models/config.py:211-226@3b3ffc97
			// @3b3ffc97): an "auto" cache dtype becomes plain "fp8" on CUDA capability family 100 for a
			// checkpoint that states index_topk, which every GLM-5.3-Flash checkpoint does.
			ArchGlm5NextCausal: {
				{CapabilityFamily: 10, Requested: []string{"auto"}, ResolvesTo: "fp8"},
			},
			ArchGlm5NextConditional: {
				{CapabilityFamily: 10, Requested: []string{"auto"}, ResolvesTo: "fp8"},
			},
			// MistralLarge4ForCausalLM.verify_and_update_config (vllm/model_executor/models/config.py:149-180
			// @3b3ffc97, reached through PixtralForConditionalGenerationConfig for a mistral_large_4 text
			// model): an "auto" cache dtype becomes fp8_ds_mla on CUDA when the checkpoint declares
			// fp8_kv_cache (both Mistral-Large-4 checkpoints do), on every compute capability; an explicit
			// `bfloat16` opts out and becomes "auto". Any other stated dtype runs as stated.
			ArchPixtral: {
				{CapabilityFamily: 9, Requested: []string{"auto"}, ResolvesTo: "fp8_ds_mla"},
				{CapabilityFamily: 10, Requested: []string{"auto"}, ResolvesTo: "fp8_ds_mla"},
				{CapabilityFamily: 9, Requested: []string{"bfloat16"}, ResolvesTo: "auto"},
				{CapabilityFamily: 10, Requested: []string{"bfloat16"}, ResolvesTo: "auto"},
			},
		},

		// attention_config.indexer_kv_dtype for the DeepSeek sparse indexer (V4 and V4.1): the literal
		// is vllm/config/attention.py:13@3b3ffc97, the accepted members and the default are
		// vllm/v1/attention/backends/mla/indexer.py:63, 66-69@3b3ffc97, and mxfp4 needs SM10x
		// (mla/indexer.py:103-108@3b3ffc97). The
		// table is compared with vLLM's own functions (oracle/indexer/oracle.py,
		// testdata/vllm_indexer_kv_dtype.json).
		DSAIndexer: &pack.DSAIndexerKVDTypes{
			Architectures: set(enginefacts.ArchDeepseekV4, enginefacts.ArchDeepseekV41),
			Literal:       []string{"auto", "bf16", "fp8", "mxfp4", "nvfp4"},
			Accepted:      []string{"fp8", "mxfp4"},
			Default:       "fp8",
			FP4:           "mxfp4",
			FP4Family:     10,
		},

		SchedulerPolicies: set("fcfs", "priority"),

		// The whole SpeculativeMethod literal of vllm/config/speculative.py with its
		// nested literals flattened: six named methods, the EAGLE family with its
		// twenty-seven multi-token-prediction names and dflash, ngram_gpu, and dspark.
		//
		// Membership is not the whole story for DeepSeek-V4.1: the engine refuses every
		// MTP-family method for it and serves dspark ("DeepSeek V4.1 has no classic-MTP
		// draft"), which the deepseek-v41-refuses-mtp rule enforces for a graph that
		// names its architecture.
		// The SpeculativeMethod literal has no medusa, mlp_speculator or custom_class
		// (vllm/config/speculative.py:75-121@3b3ffc97).
		SpeculativeMethods: set(append([]string{"ngram",
			"draft_model", "suffix", "eagle", "eagle3",
			"extract_hidden_states", "dflash", "dfly", "ngram_gpu", "dspark"},
			mtpMethods...)...),
		// Methods that leave async scheduling enabled: every accepted one. The V1 model runner,
		// whose async-scheduling incompatibilities named a speculative method, is removed;
		// vllm/config/vllm.py resolves async_scheduling without reading the speculative config,
		// so a method no longer moves the host term from hidden to exposed.
		AsyncCompatibleSpec: set(append([]string{"ngram",
			"draft_model", "suffix", "eagle", "eagle3",
			"extract_hidden_states", "dflash", "dfly", "ngram_gpu", "dspark"},
			mtpMethods...)...),

		// OffloadingSpecFactory's registrations (vllm/v1/kv_offload/factory.py:62-72@3b3ffc97);
		// FSOffloadingSpec, the GDS file-system spec, came at the pin (5446e33049).
		OffloadSpecs: set("CPUOffloadingSpec", "FSOffloadingSpec", "TieringOffloadingSpec"),

		// The QuantizationMethods literal: the previous release's without fp_quant, and with
		// inkling2, lut_b_moe, modelopt_int8, mxfp4_hadamard32, nvfp4_weight_only and w4afp8.
		Quantizations: set("awq", "auto_awq", "fp8", "fbgemm_fp8", "modelopt",
			"modelopt_fp4", "modelopt_mxfp8", "modelopt_mixed", "auto_gptq", "gptq",
			"gptq_marlin", "awq_marlin", "humming", "compressed-tensors", "experts_int8",
			"quark", "moe_wna16", "torchao", "inc", "mxfp4", "gpt_oss_mxfp4",
			"deepseek_v4_fp8", "online", "fp8_per_tensor", "fp8_per_block",
			"fp8_per_channel", "int8_per_channel_weight_only", "nvfp4_per_token", "mxfp8",
			"inkling2", "lut_b_moe", "modelopt_int8", "mxfp4_hadamard32", "nvfp4_weight_only", "w4afp8"),

		// The KVConnectorFactory registrations: v0.29.0's sixteen, HiSparseConnector,
		// UMBPStoreConnector and PrefillBenchConnector (c215ee6636).
		Connectors: set("DecodeBenchConnector", "ExampleConnector",
			"ExampleHiddenStatesConnector", "FlexKVConnectorV1", "HF3FSKVConnector",
			"HiSparseConnector", "LMCacheConnectorV1", "LMCacheMPConnector",
			"MoRIIOConnector", "MooncakeConnector", "MooncakeStoreConnector",
			"MultiConnector", "NixlConnector", "NixlPullConnector", "NixlPushConnector",
			"OffloadingConnector", "PrefillBenchConnector", "SimpleCPUOffloadConnector", "UMBPStoreConnector"),

		EvictionPolicies: set("lru", "arc"),

		CustomAllReduceWorldSizes: set(2, 4, 6, 8, 16),

		DefaultDBODecodeThreshold:  32,
		DefaultDBOPrefillThreshold: 512,

		TritonFetchPageBytes: 28 * 1024,
		TritonFetchSMs:       12,

		// CascadeAttnOptIn stays false: vLLM removed cascade attention, and disable_cascade_attn,
		// a deprecated no-op since, left ModelConfig (6875771693), so the flag no longer parses.

		// all2all_backend: All2AllBackend = "allgather_reducescatter" (vllm/config/parallel.py),
		// and the two accepted names it replaces with that one ("has been removed. Falling
		// back to 'allgather_reducescatter'").
		DefaultAll2AllBackend: "auto",
		AutoAll2AllBackend:    "allgather_reducescatter",
		// "auto" runs flashinfer_nvlink_one_sided on GB200/GB300/VR200 and a single HGX B200/B300
		// node with expert parallelism and a supported model (vLLM cf0a516f95, vLLM PR 54268):
		// _is_gb200_gb300_or_vr200 and _is_hgx_b200_or_b300 (vllm/config/parallel.py:75-102@3b3ffc97),
		// _ONE_SIDED_SUPPORTED_TOP_K (vllm/config/vllm.py:404@3b3ffc97); ResolveAll2AllBackend.
		OneSidedAll2All: &pack.OneSidedAll2All{
			Backend:             "flashinfer_nvlink_one_sided",
			RackCapabilityMajor: 10,
			HGXCapabilities:     []string{"10.0", "10.3"},
			SupportedTopK:       set(1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 22),
		},
		All2AllBackendRenames: map[string]string{
			"pplx": "allgather_reducescatter", "naive": "allgather_reducescatter",
			// A deprecated alias: the CUDA communicator runs it as flashinfer_nvlink_two_sided
			// (vllm/distributed/device_communicators/cuda_communicator.py:281-290@3b3ffc97).
			"flashinfer_all2allv": "flashinfer_nvlink_two_sided"},
		SelfCommunicatingMoEBackends: set("flashinfer_moe_ep_cutedsl", "flashinfer_moe_ep_mega_deep_gemm"),

		// _NGRAM_LAYER_FIELDS (vllm/config/engram.py:21-28@3b3ffc97; Qwen4MoeForConditionalGeneration
		// came with Qwen4 MoE, 937ab3837e), and EngramConfig.cpu_offload: bool = True.
		EngramArchitectures: set(enginefacts.ArchDeepseekV41, "Qwen4ExpForCausalLM",
			"Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration", "HYV4FlashForCausalLM",
			"HYV4FlashVLForConditionalGeneration"),
		EngramCPUOffloadDefault: true,

		// get_kv_cache_groups (vllm/v1/core/kv_cache_planning.py:943-1032@3b3ffc97): one group
		// when every layer can share a block table, else _get_packed_kv_cache_groups
		// (kv_cache_planning.py:776-897@3b3ffc97), whose is_state_bucket takes MambaManager and
		// CircularBufferManager buckets, and a sliding-window bucket when no repeat pattern is
		// fixed (kv_cache_planning.py:850-855@3b3ffc97); _get_kv_cache_bytes_per_block
		// (kv_cache_planning.py:436-453@3b3ffc97) rounds the widest group to the lcm of every
		// block_stride_alignment in a block-outermost layout.
		// The scheduler waives the cap when the request is the only running or waiting
		// one (vllm/v1/core/sched/scheduler.py:809-815, 3405-3408@3b3ffc97).
		LongPrefillExemptsLoneRequest: true,

		KVCachePacking: pack.KVCachePacking{Modeled: true, StateCacheBuckets: true,
			LoneWindowIsState: true, BlockStrideAlignment: true, StateRingFromSpecTokens: true},
	}
	p.Rules = ruleList(p)
	return p
}

func ruleList(p *pack.Pack) []pack.Rule {
	return []pack.Rule{
		{
			Name:    "all2all-backend-known",
			Because: "an unrecognized backend name would be priced with the default volume basis, which differs by a factor of top_k; an accepted name the engine replaces (pplx, naive) is priced as what runs, which the warning names",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					if e.All2AllBackend == "" {
						return
					}
					if !p.All2AllBackends[e.All2AllBackend] {
						out.RuleErrorf("all2all-backend-known",
							"%s.engine.all2all_backend: %q is not accepted by engine %s",
							at, e.All2AllBackend, p.Version)
					} else if to, ok := p.All2AllBackendRenames[e.All2AllBackend]; ok {
						out.RuleWarnf("all2all-backend-known",
							"%s.engine.all2all_backend: engine %s accepts %q but runs %q in its place; price that one",
							at, p.Version, e.All2AllBackend, to)
					}
				})
			},
		},
		{
			Name:    "allreduce-backend-known",
			Because: "the backend decides whether a reduction consumes SMs or the NIC, so an unknown name leaves the cost on no resource",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					if e.AllReduceBackend == "" {
						return
					}
					if !p.AllReduceBackends[e.AllReduceBackend] {
						out.RuleErrorf("allreduce-backend-known",
							"%s.engine.allreduce_backend: %q is not accepted by engine %s",
							at, e.AllReduceBackend, p.Version)
					}
				})
			},
		},
		{
			Name:    "enum-values-known",
			Because: "graph mode, cache dtype, mamba cache dtype and mode, MoE backend and scheduler policy each change a cost term, and the engine types each as a closed literal, refusing any other value",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					check := func(field, value string, allowed map[string]bool) {
						if value == "" || allowed[value] {
							return
						}
						out.RuleErrorf("enum-values-known",
							"%s.engine.%s: %q is not accepted by engine %s",
							at, field, value, p.Version)
					}
					// CompilationConfig upper-cases a string before it parses the mode
					// (vllm/config/compilation.py:1072-1078@3b3ffc97), so "full" is FULL.
					check("cudagraph_mode", strings.ToUpper(e.CUDAGraphMode), p.CUDAGraphModes)
					check("cache_dtype", e.CacheDType, p.CacheDTypes)
					check("mamba_cache_dtype", e.MambaCacheDType, p.MambaDTypes)
					check("mamba_ssm_cache_dtype", e.MambaSSMCacheDType, p.MambaDTypes)
					check("moe_backend", pack.NormalizeMoEBackend(e.MoEBackend), p.MoEBackends)
					check("scheduling_policy", e.SchedulingPolicy, p.SchedulerPolicies)
				})
			},
		},
		{
			Name:    "speculative-method-known",
			Because: "an unknown draft method cannot be priced, and the draft pass of an MoE target is a second MoE rather than a scalar multiplier",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					if e.Speculative == nil {
						return
					}
					if !p.SpeculativeMethods[e.Speculative.Method] {
						out.RuleErrorf("speculative-method-known",
							"%s.engine.speculative_config.method: %q is not accepted by engine %s",
							at, e.Speculative.Method, p.Version)
					}
				})
				if in.Model != nil && in.Model.Speculator != nil {
					if !p.SpeculativeMethods[in.Model.Speculator.Method] {
						out.RuleErrorf("speculative-method-known",
							"model.speculator.method: %q is not accepted by engine %s",
							in.Model.Speculator.Method, p.Version)
					}
				}
			},
		},
		{
			Name:    "dcp-comm-backend-known",
			Because: "the engine types this setting as a closed literal and refuses any other name at startup",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					if e.DCPCommBackend != "" && !p.DCPCommBackends[e.DCPCommBackend] {
						out.RuleErrorf("dcp-comm-backend-known",
							"%s.engine.dcp_comm_backend %q is not one engine %s accepts (%s)",
							at, e.DCPCommBackend, Version, strings.Join(sortedKeys(p.DCPCommBackends), ", "))
					}
				})
			},
		},
		{
			Name: "mla-prefill-backend-known",
			Because: "attention_config parses mla_prefill_backend by looking the upper-cased name up in " +
				"MLAPrefillBackendEnum and refuses one it lacks at startup (vllm/config/attention.py:320-326@3b3ffc97); " +
				"a name a plugin could register, which vllm serve does before it parses the flag, is a warning, and " +
				"one no plugin can register, because MLAPrefillBackendEnum.register refuses a name that is not a " +
				"Python identifier (vllm/v1/attention/backends/mla/prefill/registry.py:89-90@3b3ffc97), is an error",
			Check: func(in pack.Input, out *validate.Problems) {
				known := set(mlaPrefillBackends...)
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					name := strings.ToUpper(e.MLAPrefillBackend)
					switch {
					case e.MLAPrefillBackend == "" || known[name]:
					case !pythonIdentifier(name):
						out.RuleErrorf("mla-prefill-backend-known",
							"%s.engine.mla_prefill_backend %q is not a backend of engine %s (%s), and no plugin can "+
								"register it: a backend name must be a Python identifier, so vLLM refuses it at startup",
							at, e.MLAPrefillBackend, Version, strings.Join(sortedKeys(known), ", "))
					default:
						out.RuleWarnf("mla-prefill-backend-known",
							"%s.engine.mla_prefill_backend %q is not an in-tree backend of engine %s (%s); if a plugin "+
								"registers it this is expected, otherwise vLLM refuses it at startup: check the spelling",
							at, e.MLAPrefillBackend, Version, strings.Join(sortedKeys(known), ", "))
					}
				})
			},
		},
		{
			Name: "dcp-divides-tp",
			Because: "decode-context parallelism reuses the tensor-parallel ranks when prefill-context parallelism is off, " +
				"so the engine refuses a dcp that does not divide tp at startup; with prefill-context parallelism on, dcp " +
				"must be off, span the pcp axis, or span the whole tp x pcp block (vllm/config/parallel.py:766-775@3b3ffc97)",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachPool(in, func(at string, pool engineconfig.Pool) {
					pl := pool.Parallel
					tp, pcp, dcp := pl.TP, max(pl.PCP, 1), max(pl.DCP, 1)
					if tp < 1 || pl.PCP < 0 || pl.DCP < 0 {
						return // a malformed width is the field layer's to report
					}
					switch {
					case pcp == 1 && tp%dcp != 0:
						out.RuleErrorf("dcp-divides-tp",
							"%s.parallel: tp %d must be divisible by dcp %d; engine %s refuses it at startup", at, tp, dcp, Version)
					case pcp > 1 && dcp != 1 && dcp != pcp && dcp != tp*pcp:
						out.RuleErrorf("dcp-divides-tp",
							"%s.parallel: with pcp %d, dcp %d must be 1, %d or %d; engine %s refuses it at startup",
							at, pcp, dcp, pcp, tp*pcp, Version)
					}
				})
			},
		},
		{
			Name: "dcp-gqa-heads",
			Because: "for a model whose attention is not latent, a decode-context width above the prefill-context width needs " +
				"dcp to divide by pcp, the tensor width to exceed the model's KV heads, dcp // pcp not to exceed the tensor " +
				"width over the KV heads, and the query heads per KV head to divide by dcp // pcp; the engine refuses a layout " +
				"that breaks any at startup (ModelConfig.verify_with_parallel_config, vllm/config/model.py:1714-1786@3b3ffc97; " +
				"no model of the release declares supports_multi_kv_head_dcp, so no DCP group spans KV heads)",
			Check: func(in pack.Input, out *validate.Problems) {
				q, kv, ok := nonLatentHeads(in)
				if !ok {
					return
				}
				forEachPool(in, func(at string, pool engineconfig.Pool) {
					tp, pcp, dcp := pool.Parallel.TP, max(pool.Parallel.PCP, 1), max(pool.Parallel.DCP, 1)
					if dcp <= pcp || tp < 1 {
						return
					}
					dcpOverTP, replicas := dcp/pcp, tp/kv
					switch {
					case dcp%pcp != 0:
						out.RuleErrorf("dcp-gqa-heads",
							"%s.parallel: dcp_size=%d must be divisible by pcp_size=%d when dcp_size > pcp_size; engine %s "+
								"refuses it at startup", at, dcp, pcp, Version)
					case tp <= kv:
						out.RuleErrorf("dcp-gqa-heads",
							"%s.parallel: decode context parallelism for GQA/MQA requires tp (%d) to be greater than the model's "+
								"total number of KV heads (%d) when dcp (%d) > pcp (%d); engine %s refuses it at startup: increase "+
								"tp or reduce dcp", at, tp, kv, dcp, pcp, Version)
					case dcpOverTP > replicas:
						out.RuleErrorf("dcp-gqa-heads",
							"%s.parallel: dcp (%d) exceeds the maximum supported value (%d) for tp (%d), pcp (%d) and %d model "+
								"KV heads; engine %s refuses it at startup", at, dcp, replicas*pcp, tp, pcp, kv, Version)
					case (q/kv)%dcpOverTP != 0 && pcp == 1:
						out.RuleErrorf("dcp-gqa-heads",
							"%s.parallel: the model's number of query heads per KV head (%d) must be divisible by dcp (%d) for GQA/MQA; "+
								"engine %s refuses it at startup", at, q/kv, dcp, Version)
					case (q/kv)%dcpOverTP != 0:
						out.RuleErrorf("dcp-gqa-heads",
							"%s.parallel: the model's number of query heads per KV head (%d) must be divisible by dcp_size // "+
								"pcp_size (%d) for GQA/MQA; engine %s refuses it at startup", at, q/kv, dcpOverTP, Version)
					}
				})
			},
		},
		{
			Name: "tp-divides-attention-heads",
			Because: "the engine refuses a tensor width that does not divide the model's total attention heads " +
				"(ModelConfig.verify_with_parallel_config, vllm/config/model.py:1692-1698@3b3ffc97)",
			Check: func(in pack.Input, out *validate.Problems) {
				heads := totalAttentionHeads(in)
				if heads <= 0 {
					return
				}
				forEachPool(in, func(at string, pool engineconfig.Pool) {
					if tp := max(pool.Parallel.TP, 1); heads%tp != 0 {
						out.RuleErrorf("tp-divides-attention-heads",
							"%s.parallel: Total number of attention heads (%d) must be divisible by tensor parallel size (%d). "+
								"Engine %s refuses it at startup", at, heads, tp, Version)
					}
				})
			},
		},
		{
			Name: "expert-parallelism-needs-experts",
			Because: "the engine refuses expert parallelism on a model with no routed experts " +
				"(ModelConfig._verify_with_expert_parallelism, vllm/config/model.py:1656-1661 and :1701-1702@3b3ffc97)",
			Check: func(in pack.Input, out *validate.Problems) {
				if in.Model == nil || routesExperts(in.Model) {
					return
				}
				forEachPool(in, func(at string, pool engineconfig.Pool) {
					if pool.Parallel.EnableExpertParallel {
						out.RuleErrorf("expert-parallelism-needs-experts",
							"%s.parallel: Number of experts in the model must be greater than 0 when expert parallelism is enabled. "+
								"Engine %s refuses it at startup", at, Version)
					}
				})
			},
		},
		{
			Name: "dcp-window-groups",
			Because: "decode-context parallelism beside a sliding-window, chunked-local or circular-buffer KV group is not modelled: " +
				"vLLM asserts \"DCP not support sliding window attn now\" (single_type_kv_cache_manager.py:1168@3b3ffc97), and the " +
				"modelled commit runs such a group with dcp_sharded false, which no scheduler oracle scenario at either commit exercises " +
				"(oracle/scenarios/dcp holds full-attention and latent-attention groups only); the engine refuses it until it is " +
				"modelled (https://github.com/inference-sim/inference-sim/issues/2799)",
			Check: func(in pack.Input, out *validate.Problems) {
				kinds := windowedGroupKinds(in)
				if len(kinds) == 0 {
					return
				}
				forEachPool(in, func(at string, pool engineconfig.Pool) {
					if pool.Parallel.DCP > 1 {
						out.RuleErrorf("dcp-window-groups",
							"%s.parallel: decode_context_parallel_size %d beside the model's %s KV cache group is not modelled: no scheduler "+
								"oracle scenario runs a DCP width over such a group at engine %s, and the engine before it asserts "+
								"\"DCP not support sliding window attn now\"; set dcp to 1 "+
								"(https://github.com/inference-sim/inference-sim/issues/2799)",
							at, pool.Parallel.DCP, strings.Join(kinds, " and "), Version)
					}
				})
			},
		},
		{
			Name: "dcp-speculation",
			Because: "decode-context parallelism beside speculative decoding is not modelled: the modelled commit moved the " +
				"EAGLE and multi-token-prediction last-block drop from the managers into the KV cache coordinators " +
				"(use_eagle, num_prefill_lookahead, eagle_group_ids), and no scheduler oracle scenario at either commit " +
				"runs speculation under a DCP width; the engine refuses it until it is modelled " +
				"(https://github.com/inference-sim/inference-sim/issues/2290)",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachPool(in, func(at string, pool engineconfig.Pool) {
					if pool.Parallel.DCP > 1 && pool.Engine.Speculative != nil && pool.Engine.Speculative.Method != "" {
						out.RuleErrorf("dcp-speculation",
							"%s: decode_context_parallel_size %d beside speculative_config method %q is not modelled: no scheduler oracle "+
								"scenario runs speculation under a DCP width at engine %s; set dcp to 1 or remove speculative_config "+
								"(https://github.com/inference-sim/inference-sim/issues/2290)",
							at, pool.Parallel.DCP, pool.Engine.Speculative.Method, Version)
					}
				})
			},
		},
		{
			Name:    "cp-kv-cache-interleave-fits-block",
			Because: "with decode-context parallelism on and a stated cp_kv_cache_interleave_size, this release asserts at startup that block_size is at least, and divisible by, the size (vllm/config/vllm.py validate_block_size), so a layout breaking it does not start. A NIXL pull connector resolves the size to the block size itself only where the size is left unstated (adjust_dcp_kv_cache_interleave_size, _allow_auto_resolve_cp_interleave_size), so a stated size meets the assert under every connector; v0.29.0 skipped it under NIXL. The block size it checks is the smallest prefix-cacheable KV cache group's, which can be a model's own window-cache page size rather than the stated one",
			Check: func(in pack.Input, out *validate.Problems) {
				// Only where the assert is certain to run on the values stated:
				//   - a stated size turns the NIXL auto-resolution off, so no connector,
				//     NIXL or a MultiConnector hiding one included, changes the size the
				//     assert reads (an unstated size, which NIXL may resolve, returns below);
				//   - a hybrid model may have its block size re-aligned by the platform,
				//     and an unknown model may be hybrid, so the stated size is final only
				//     for a known model with no recurrent layer;
				//   - an unstated block size is chosen by the platform.
				if in.Model == nil || modelHasRecurrent(in) {
					return
				}
				forEachPool(in, func(at string, pool engineconfig.Pool) {
					e := pool.Engine
					size, stated := e.CPKVCacheInterleaveSize, e.BlockSize
					if pool.Parallel.DCP <= 1 || size < 1 || stated < 1 {
						return
					}
					// The assert reads the block size after the engine has replaced the
					// stated one with the smallest KV cache group's (vllm/v1/engine/core.py),
					// which a cache with its own page size lowers. One test covers both
					// halves of the assert: a size above the block leaves the block itself
					// as the remainder.
					blocks := effectiveBlocks(p, in.Model, stated, pool.Parallel.PCP)
					failing := 0
					for _, b := range blocks {
						if b%size != 0 {
							failing++
						}
					}
					switch {
					case failing == len(blocks):
						checked := fmt.Sprintf("block_size %d", blocks[0])
						if blocks[0] != stated {
							checked = fmt.Sprintf("block_size %d (the engine checks %d, not the stated %d)", blocks[0], blocks[0], stated)
						}
						out.RuleErrorf("cp-kv-cache-interleave-fits-block",
							"%s.engine: %s must be at least, and divisible by, cp_kv_cache_interleave_size %d when dcp is %d; engine %s refuses it at startup",
							at, checked, size, pool.Parallel.DCP, Version)
					case failing > 0:
						out.RuleWarnf("cp-kv-cache-interleave-fits-block",
							"%s.engine: cp_kv_cache_interleave_size %d fits some of the block sizes the engine may check, %v, and not others; which applies turns on whether the window cache takes part in prefix caching, so engine %s may refuse it at startup",
							at, size, blocks, Version)
					}
				})
			},
		},
		{
			Name:    "expert-divisibility-under-eplb",
			Because: "with load balancing on, the engine asserts that the expert-parallel width divides the physical expert count, so an indivisible layout does not start",
			Check: func(in pack.Input, out *validate.Problems) {
				if in.Model == nil {
					return
				}
				experts := totalExperts(in)
				if experts == 0 {
					return
				}
				forEachPool(in, func(at string, pool engineconfig.Pool) {
					e := pool.Engine
					// An unstated count is the engine's to fill in, and it fills in one that divides.
					if e.EPLB == nil || !e.EPLB.Enabled || e.EPLB.NumRedundantExperts == nil {
						return
					}
					ep := pool.Parallel.ExpertParallelWidth()
					if ep < 2 {
						return
					}
					redundant := *e.EPLB.NumRedundantExperts
					physical := experts + redundant
					if physical%ep != 0 {
						need := (ep - physical%ep) % ep
						out.RuleErrorf("expert-divisibility-under-eplb",
							"%s: %d experts plus %d redundant is %d, which expert-parallel width %d does not divide; %d more redundant experts would make it divide",
							at, experts, redundant, physical, ep, need)
					}
				})
			},
		},
		{
			Name:    "expert-imbalance-without-eplb",
			Because: "without load balancing an indivisible split is legal but uneven, and the resulting static imbalance is a step-time term rather than an error; a width larger than the expert count leaves ranks with no experts, which is an error",
			Check: func(in pack.Input, out *validate.Problems) {
				if in.Model == nil {
					return
				}
				experts := totalExperts(in)
				if experts == 0 {
					return
				}
				forEachPool(in, func(at string, pool engineconfig.Pool) {
					e := pool.Engine
					if e.EPLB != nil && e.EPLB.Enabled {
						return
					}
					ep := pool.Parallel.ExpertParallelWidth()
					if ep < 2 || experts%ep == 0 {
						return
					}
					base := experts / ep
					if base == 0 {
						out.RuleErrorf("expert-imbalance-without-eplb",
							"%s: expert-parallel width %d exceeds the model's %d experts, leaving ranks with none",
							at, ep, experts)
						return
					}
					out.RuleWarnf("expert-imbalance-without-eplb",
						"%s: %d experts over width %d leaves %d ranks with %d experts and the rest with %d, a %.2fx static imbalance the estimate must carry",
						at, experts, ep, experts%ep, base+1, base,
						float64(base+1)/float64(base))
				})
			},
		},
		{
			Name:    "custom-allreduce-reachable",
			Because: "the SM-consuming kernel supports only certain rank counts and only within one node absent multi-node NVLink, so a request outside those falls back to the NIC",
			Check: func(in pack.Input, out *validate.Problems) {
				// The node size is the cluster's resolved packaging (the scenario's, or the
				// chip's catalog entry's), not the scenario's field, which is zero where the
				// scenario leaves it to the catalog.
				gpusPerNode := 0
				if in.Packaging != nil {
					gpusPerNode = in.Packaging.GPUsPerNode
				}
				forEachPool(in, func(at string, pool engineconfig.Pool) {
					if pool.Engine.AllReduceBackend != "custom" {
						return
					}
					tp := pool.Parallel.TP
					if !p.CustomAllReduceWorldSizes[tp] {
						out.RuleWarnf("custom-allreduce-reachable",
							"%s: tp %d is not a supported world size for the custom all-reduce, so the engine will fall back to NCCL and the cost moves from SMs to the NIC",
							at, tp)
					}
					if gpusPerNode > 0 && tp > gpusPerNode {
						out.RuleWarnf("custom-allreduce-reachable",
							"%s: tp %d spans more than the %d GPUs in a node, so the custom all-reduce needs multi-node NVLink on every rank or it falls back to NCCL",
							at, tp, gpusPerNode)
					}
				})
			},
		},
		{
			Name:    "offload-spec-known",
			Because: "the spec decides whether a fetch consumes SMs or a copy engine, which is the only way the offload path enters step time",
			Check: func(in pack.Input, out *validate.Problems) {
				if in.Deployment == nil {
					return
				}
				for _, o := range in.Deployment.Offloads() {
					if s := o.Offload.Spec; s != "" && !p.OffloadSpecs[s] {
						out.RuleErrorf("offload-spec-known",
							"%s.spec: %q is not a registered spec in engine %s",
							o.At, s, p.Version)
					}
				}
			},
		},
		{
			Name:    "quantization-known",
			Because: "the served weight format sets weight-read bytes, compute peak and the GEMM efficiency envelope at once, so a misspelled in-tree method is priced against three wrong constants; it is a warning because the engine admits out-of-tree methods this set cannot enumerate",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					if e.Quantization == "" || p.Quantizations[e.Quantization] {
						return
					}
					out.RuleWarnf("quantization-known",
						"%s.engine.quantization: %q is not an in-tree method of engine %s; if it is an out-of-tree method this is expected, otherwise check the spelling. In-tree methods are %v",
						at, e.Quantization, p.Version, sortedKeys(p.Quantizations))
				})
			},
		},
		{
			Name:    "connector-known",
			Because: "the connector names the offload/PD-transfer implementation whose spec decides whether a fetch consumes SMs or a copy engine, so an unknown name leaves the transfer on no modeled resource; a warning because the KV connector registry is extensible out of tree",
			Check: func(in pack.Input, out *validate.Problems) {
				if in.Deployment == nil {
					return
				}
				check := func(field, value string) {
					if value == "" || p.Connectors[value] {
						return
					}
					out.RuleWarnf("connector-known",
						"%s: %q is not a connector registered in engine %s; if it is an out-of-tree connector this is expected, otherwise check the spelling. Registered connectors are %v",
						field, value, p.Version, sortedKeys(p.Connectors))
				}
				for _, o := range in.Deployment.Offloads() {
					check(o.At+".connector", o.Offload.Connector)
				}
				for _, t := range in.Deployment.PDTransfers() {
					check(t.At+".connector", t.PDTransfer.Connector)
				}
			},
		},
		{
			Name:    "eviction-policy-known",
			Because: "a supplied name the engine does not recognize does not silently fall back — CachePolicyFactory.get_cache_policy_cls raises ValueError at launch unless cache_policy_module_path names an out-of-tree policy; this rule catches that typo earlier, as a warning, while still permitting a real out-of-tree name the set cannot enumerate",
			Check: func(in pack.Input, out *validate.Problems) {
				if in.Deployment == nil {
					return
				}
				for _, o := range in.Deployment.Offloads() {
					ep := o.Offload.EvictionPolicy
					if ep == "" || p.EvictionPolicies[ep] {
						continue
					}
					out.RuleWarnf("eviction-policy-known",
						"%s.eviction_policy: %q is not an in-tree policy of engine %s; if it is an out-of-tree policy this is expected, otherwise check the spelling. In-tree policies are %v",
						o.At, ep, p.Version, sortedKeys(p.EvictionPolicies))
				}
			},
		},
		{
			Name:    "disable-cascade-attn-removed",
			Because: "this release has no disable_cascade_attn: the deprecated no-op left ModelConfig (6875771693) and the engine's argument parser has no --disable-cascade-attn, so a stated value does not start",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					if e.DisableCascadeAttn != nil {
						out.RuleErrorf("disable-cascade-attn-removed",
							"%s.engine.disable_cascade_attn: engine %s has no disable_cascade_attn; cascade attention was removed",
							at, p.Version)
					}
				})
			},
		},
		{
			Name:    "mamba-cache-mode-matches-model",
			Because: "this release has no mamba_cache_mode: Mamba prefix caching follows enable_prefix_caching (vllm/config/cache.py, #63830), and the engine's argument parser has no --mamba-cache-mode, so a stated mode does not start",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					if e.MambaCacheMode != "" {
						out.RuleErrorf("mamba-cache-mode-matches-model",
							"%s.engine.mamba_cache_mode %q: engine %s has no mamba_cache_mode; whether a recurrent layer's state is cached follows enable_prefix_caching",
							at, e.MambaCacheMode, p.Version)
					}
				})
			},
		},
		{
			Name:    "dbo-thresholds-stated-when-enabled",
			Because: "which threshold applies turns on batch uniformity, and an unstated threshold silently takes a default that differs by 16x between the two",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					if e.DBO == nil || !e.DBO.Enabled {
						return
					}
					if e.DBO.DecodeTokenThreshold == nil && e.DBO.PrefillTokenThreshold == nil {
						out.RuleWarnf("dbo-thresholds-stated-when-enabled",
							"%s.engine.dbo: enabled with no thresholds stated; engine %s defaults to %d for a uniform-decode batch and %d otherwise",
							at, p.Version, p.DefaultDBODecodeThreshold,
							p.DefaultDBOPrefillThreshold)
					}
				})
			},
		},
		{
			Name:    "dbo-thresholds-at-least-microbatches",
			Because: "with dual-batch overlap on, this release refuses a decode or prefill token threshold below its two microbatches at startup (vllm/config/parallel.py: \"must be at least the number of microbatches\")",
			Check: func(in pack.Input, out *validate.Problems) {
				const microbatches = 2 // num_ubatches is 2 whenever enable_dbo is set
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					if e.DBO == nil || !e.DBO.Enabled {
						return
					}
					// An unstated threshold takes the default, which passes; a stated 0 does
					// not. Negative values are a field error, reported before rules run.
					for _, f := range []struct {
						name string
						v    *int
					}{
						{"dbo_decode_token_threshold", e.DBO.DecodeTokenThreshold},
						{"dbo_prefill_token_threshold", e.DBO.PrefillTokenThreshold},
					} {
						if f.v != nil && *f.v < microbatches {
							out.RuleErrorf("dbo-thresholds-at-least-microbatches",
								"%s.engine.%s: %d is below the %d microbatches dual-batch overlap splits into; engine %s refuses it at startup",
								at, f.name, *f.v, microbatches, p.Version)
						}
					}
				})
			},
		},
		{
			Name: "qwen4-exp-qsa-backend",
			Because: "Qwen4Exp's full-attention layers run the QWEN4_EXP_QSA_TRITON backend, which refuses decode-context " +
				"parallelism (supports_dcp False, vllm/models/qwen4_exp/nvidia/qsa.py:725, :434-437@3b3ffc97) and, with the layer, " +
				"prefill-context parallelism (:771-777), reports supports_kv_connector False (:408-410), accepts only " +
				"MultipleOf(16) kernel block sizes (:392-394), and requires a BF16 or FP8-e4m3 main KV cache, NVFP4 being " +
				"for Qwen4MoeForConditionalGeneration only (:746-767); a graph that names no Qwen4Exp architecture is not checked",
			Check: func(in pack.Input, out *validate.Problems) {
				if in.Model == nil || !qwen4ExpArchitectures[in.Model.Global.Architecture] {
					return
				}
				// The pool's own connector or offload, else the deployment's.
				connectorAt := map[string]bool{}
				if in.Deployment != nil {
					for i := range in.Deployment.Pools {
						connectorAt[poolPath(i)] = in.Deployment.PoolPDTransfer(i) != nil || in.Deployment.PoolOffload(i) != nil
					}
				}
				forEachPool(in, func(at string, pool engineconfig.Pool) {
					connector := connectorAt[at]
					refuse := func(what string) {
						out.RuleErrorf("qwen4-exp-qsa-backend", "%s: %s; engine %s refuses it for %s (inference-sim/inference-sim#2650)",
							at, what, Version, in.Model.Global.Architecture)
					}
					if pool.Parallel.DCP > 1 {
						refuse("decode_context_parallel_size " + strconv.Itoa(pool.Parallel.DCP))
					}
					if pool.Parallel.PCP > 1 {
						refuse("prefill_context_parallel_size " + strconv.Itoa(pool.Parallel.PCP))
					}
					if connector {
						refuse("a KV connector (pd_transfer or offload)")
					}
					if b := pool.Engine.BlockSize; b != 0 && b%16 != 0 {
						refuse("block_size " + strconv.Itoa(b) + ", not a multiple of 16")
					}
					switch pool.Engine.CacheDType {
					case "", "auto", "bfloat16", "fp8", "fp8_e4m3":
					default:
						refuse("cache_dtype " + pool.Engine.CacheDType)
					}
				})
			},
		},
		{
			Name: "engram-excludes-dbo",
			Because: "this release refuses dual-batch overlap and microbatching at startup for a DeepseekV41ForCausalLM, HYV4FlashForCausalLM or HYV4FlashVLForConditionalGeneration with Engram layers (vllm/config/vllm.py:1607-1622@3b3ffc97: \"<architecture> Engram does not support DBO or microbatching\"); a graph with Engram lookups that names no architecture draws a warning, since the refusal turns on the architecture. " +
				"Qwen4Exp's Engram pool refuses it only with a peer group, which this rule does not read",
			Check: func(in pack.Input, out *validate.Problems) {
				if !modelHasEngram(in) {
					return
				}
				arch := servedArchitecture(in.Model.Global.Architecture)
				if arch != "" && !engramRefusesDBO[arch] {
					return
				}
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					if e.DBO == nil || !e.DBO.Enabled {
						return
					}
					if arch != "" {
						out.RuleErrorf("engram-excludes-dbo",
							"%s.engine.dbo: enabled on a %s with Engram lookups; engine %s refuses dual-batch overlap with Engram",
							at, arch, p.Version)
						return
					}
					out.RuleWarnf("engram-excludes-dbo",
						"%s.engine.dbo: enabled on a model with Engram lookups that names no architecture; engine %s refuses this for %v",
						at, p.Version, sortedKeys(engramRefusesDBO))
				})
			},
		},
		{
			Name:    "engram-config-valid",
			Because: "this release refuses an Engram config at startup on a model without Engram layers or of an architecture outside _NGRAM_LAYER_FIELDS, dp_shared_memory for Flash Engram, without cpu_offload or with one data-parallel rank, and use_thp without cpu_offload or with dp_shared_memory (vllm/config/engram.py); a graph with Engram lookups that names no architecture draws a warning, since the refusal turns on the architecture",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachPool(in, func(at string, pool engineconfig.Pool) {
					ec := pool.Engine.EngramConfig
					if ec == nil {
						return
					}
					if in.Model != nil {
						arch := servedArchitecture(in.Model.Global.Architecture)
						switch {
						case !modelHasEngram(in):
							out.RuleErrorf("engram-config-valid",
								"%s.engine.engram_config: the model has no Engram lookups; engine %s refuses an Engram config for it",
								at, p.Version)
						case arch != "" && !p.EngramArchitectures[arch] && !IsFlashEngram(arch):
							out.RuleErrorf("engram-config-valid",
								"%s.engine.engram_config: engine %s accepts an Engram config only for %v, not %s",
								at, p.Version, sortedKeys(p.EngramArchitectures), arch)
						case arch == "":
							out.RuleWarnf("engram-config-valid",
								"%s.engine.engram_config: the model names no architecture; engine %s accepts an Engram config only for %v",
								at, p.Version, sortedKeys(p.EngramArchitectures))
						}
						if err := CheckEngramSharing(arch, ec.DPSharedMemory); err != nil {
							out.RuleErrorf("engram-config-valid", "%s.engine.%v", at, err)
						}
					}
					offloadOff := ec.CPUOffload != nil && !*ec.CPUOffload
					shared := ec.DPSharedMemory != nil && *ec.DPSharedMemory
					if ec.UseTHP != nil && *ec.UseTHP && (offloadOff || shared) {
						out.RuleErrorf("engram-config-valid",
							"%s.engine.engram_config: use_thp requires cpu_offload and not dp_shared_memory; engine %s refuses it", at, p.Version)
					}
					if !shared {
						return
					}
					if offloadOff {
						out.RuleErrorf("engram-config-valid",
							"%s.engine.engram_config: dp_shared_memory requires cpu_offload; engine %s refuses it", at, p.Version)
					}
					if pool.Parallel.DP <= 1 {
						out.RuleErrorf("engram-config-valid",
							"%s.engine.engram_config: dp_shared_memory requires dp above 1, got %d; engine %s refuses it",
							at, pool.Parallel.DP, p.Version)
					}
				})
			},
		},
		{
			Name:    "cache-record-dtypes-known",
			Because: "a cache's per-dtype record is looked up by the cache dtype the engine runs, so an entry keyed by a name this release does not accept, or by auto, which always resolves to a concrete dtype, can never be read, and a misspelled nvfp4_ds_mla would leave its cache priced at the default record",
			Check: func(in pack.Input, out *validate.Problems) {
				if in.Model == nil {
					return
				}
				check := func(at string, records map[string]int) {
					for _, dt := range sortedIntKeys(records) {
						if dt == "auto" || !p.CacheDTypes[dt] {
							out.RuleErrorf("cache-record-dtypes-known",
								"model %s.bytes_by_cache_dtype: %q is not a cache dtype engine %s accepts",
								at, dt, p.Version)
						}
					}
				}
				in.Model.EachNode(func(at string, n model.Node) {
					for i, c := range n.Caches {
						check(fmt.Sprintf("%s.caches[%d]", at, i), c.BytesByCacheDType)
					}
				})
				for i, o := range in.Model.ArchOverrides {
					for j, c := range o.Caches {
						check(fmt.Sprintf("arch_overrides[%d].caches[%d]", i, j), c.BytesByCacheDType)
					}
				}
			},
		},
		{
			Name:    "engram-residency-default",
			Because: "a graph states where an Engram table lives when the deployment leaves cpu_offload alone, and this release's default is cpu_offload true, host memory (vllm/config/engram.py); a graph stating the other residency would price every such deployment against the wrong memory",
			Check: func(in pack.Input, out *validate.Problems) {
				if in.Model == nil {
					return
				}
				want := model.ResidencyDevice
				if p.EngramCPUOffloadDefault {
					want = model.ResidencyHost
				}
				in.Model.EachNode(func(at string, n model.Node) {
					if n.Op != model.OpGather || n.ResidencyControl != model.ResidencyEngramCPUOffload {
						return
					}
					if got := n.Residency.Effective(); got != want {
						out.RuleErrorf("engram-residency-default",
							"model %s.residency: %s, but under engine %s an Engram table defaults to %s",
							at, got, p.Version, want)
					}
				})
			},
		},
		{
			Name:    "deepseek-v41-refuses-mtp",
			Because: "this release refuses a multi-token-prediction draft for DeepSeek-V4.1 at startup: it rewrites every MTP-family method name to mtp, rewrites the V4.1 draft config to deepseek_mtp, and the MTP speculator then raises \"DeepSeek V4.1 has no classic-MTP draft\" (vllm/config/speculative.py, vllm/v1/worker/gpu/spec_decode/mtp/config.py:85-93@3b3ffc97 adapt_draft_model_config); dspark is the method it serves. A launch escapes only where the draft model's path (containing eagle-, eagle3, dflash or dspark) or its own configuration (a DSpark, DFlash, Medusa or MLP-speculator draft) selects another method first, which a deployment does not record",
			Check: func(in pack.Input, out *validate.Problems) {
				if in.Model == nil || in.Model.Global.Architecture != enginefacts.ArchDeepseekV41 {
					return
				}
				isMTP := map[string]bool{}
				for _, m := range mtpMethods {
					isMTP[m] = true
				}
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					if e.Speculative != nil && isMTP[e.Speculative.Method] {
						out.RuleErrorf("deepseek-v41-refuses-mtp",
							"%s.engine.speculative_config.method: %q on %s; engine %s refuses an MTP draft for it and serves dspark",
							at, e.Speculative.Method, enginefacts.ArchDeepseekV41, p.Version)
					}
				})
				if s := in.Model.Speculator; s != nil && isMTP[s.Method] {
					out.RuleErrorf("deepseek-v41-refuses-mtp",
						"model.speculator.method: %q on %s; engine %s refuses an MTP draft for it and serves dspark",
						s.Method, enginefacts.ArchDeepseekV41, p.Version)
				}
			},
		},
		{
			Name:    "max-model-len-within-context-window",
			Because: "this release refuses a stated max_model_len above the window it derives from the model configuration, unless the configuration's model_max_length admits it or VLLM_ALLOW_LONG_MAX_MODEL_LEN is set (vllm/config/model.py); a warning because the schema sees neither",
			Check: func(in pack.Input, out *validate.Problems) {
				if in.Model == nil {
					return
				}
				w, _, stated := engineconfig.MaxModelLenWindow(in.Model)
				if !stated {
					return
				}
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					if n, ok := e.MaxModelLen.Stated(); ok && n > w {
						if admits, _ := engineconfig.AdmitsMaxModelLen(in.Model, n); admits {
							return
						}
						out.RuleWarnf("max-model-len-within-context-window",
							"%s.engine.max_model_len %d exceeds the model's %d-token window; engine %s refuses it at startup unless model_max_length admits it or VLLM_ALLOW_LONG_MAX_MODEL_LEN is set",
							at, n, w, p.Version)
					}
				})
			},
		},
		{
			Name:    "moe-ep-backend-binds-passthrough",
			Because: "this release binds all2all_backend passthrough (no framework all-to-all) to the MoE backends that dispatch and combine themselves, the FlashInfer MoE-EP megakernels, and refuses at startup any other explicit all2all_backend beside one and passthrough beside any other MoE backend (vllm/config/kernel.py:224-257@3b3ffc97), so such a pool does not run; left at the default, the backend is rebound to passthrough, which prices no all-to-all",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					// The binding reads the backend after ParallelConfig has renamed the removed
					// pplx and naive to allgather_reducescatter (vllm/config/parallel.py _resolve_all2all_backend),
					// so those start beside an EP megakernel, as the default does.
					if msg := p.All2AllBindingRefusal(e.All2AllBackend, e.MoEBackend); msg != "" {
						out.RuleErrorf("moe-ep-backend-binds-passthrough", "%s.engine: engine %s refuses %s", at, p.Version, msg)
					}
				})
			},
		},
		{
			Name:    "flashinfer-mega-deep-gemm-model",
			Because: "this release refuses moe_backend flashinfer_moe_ep_mega_deep_gemm at startup for a model that is not DeepSeek-V4 or DeepSeek-V4.1 (validate_flashinfer_moe_ep_model, vllm/config/kernel.py:260-271@3b3ffc97, called from set_platform_defaults, :443-446), so such a pool does not run; a graph that names no architecture draws a warning, since the refusal turns on the architecture",
			Check: func(in pack.Input, out *validate.Problems) {
				if in.Model == nil {
					return
				}
				arch := in.Model.Global.Architecture
				// FLASHINFER_MOE_EP_ARCHITECTURES (kernel.py:212-218@3b3ffc97).
				if arch == "DeepseekV4ForCausalLM" || arch == "DeepSeekV4MTPModel" || arch == enginefacts.ArchDeepseekV41 {
					return
				}
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					if pack.NormalizeMoEBackend(e.MoEBackend) != "flashinfer_moe_ep_mega_deep_gemm" {
						return
					}
					if arch == "" {
						out.RuleWarnf("flashinfer-mega-deep-gemm-model",
							"%s.engine: moe_backend flashinfer_moe_ep_mega_deep_gemm on a model that names no architecture; engine %s refuses it for any model but DeepSeek-V4 and DeepSeek-V4.1",
							at, p.Version)
						return
					}
					out.RuleErrorf("flashinfer-mega-deep-gemm-model",
						"%s.engine: moe_backend flashinfer_moe_ep_mega_deep_gemm is only supported for DeepSeek-V4 models, and the model is %s; engine %s refuses it at startup",
						at, arch, p.Version)
				})
			},
		},
		{
			Name:    "eplb-needs-expert-parallelism",
			Because: "this release refuses expert-parallel load balancing at startup without enable_expert_parallel, and with tensor, prefill-context and data parallelism all 1, because the expert-parallel group spans their product (vllm/config/parallel.py, the EPLB checks before the DCP size check), so such a pool does not run; it also refuses a num_redundant_experts other than None or 0 without EPLB",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachPool(in, func(at string, pool engineconfig.Pool) {
					e, pl := pool.Engine, pool.Parallel
					on := e.EPLB != nil && e.EPLB.Enabled
					switch {
					case on && !pl.EnableExpertParallel:
						out.RuleErrorf("eplb-needs-expert-parallelism",
							"%s.engine.eplb: enable_eplb needs enable_expert_parallel; engine %s refuses it at startup",
							at, p.Version)
					case on && max(pl.TP, 1)*max(pl.PCP, 1)*max(pl.DP, 1) <= 1:
						out.RuleErrorf("eplb-needs-expert-parallelism",
							"%s.engine.eplb: enable_eplb needs tensor, prefill-context or data parallelism above 1 (tp %d, pcp %d, dp %d); engine %s refuses it at startup",
							at, pl.TP, pl.PCP, pl.DP, p.Version)
					case !on && e.EPLB != nil && e.EPLB.NumRedundantExperts != nil && *e.EPLB.NumRedundantExperts != 0:
						out.RuleErrorf("eplb-needs-expert-parallelism",
							"%s.engine.eplb: num_redundant_experts is %d but enable_eplb is off; engine %s refuses it at startup (enable EPLB or unset it)",
							at, *e.EPLB.NumRedundantExperts, p.Version)
					}
				})
			},
		},
		{
			Name:    "moonep-requirements",
			Because: "this release refuses the moonep all2all backend at startup for a quantized model, a model whose runtime dtype is not BF16, and with EPLB (vllm/config/vllm.py), so such a pool does not run; an FP16 checkpoint is a warning, since --dtype bfloat16 casts it and a deployment does not record the dtype; the refusal of a non-linear expert placement needs no check, because a deployment cannot state one and the default is linear",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					if e.All2AllBackend != "moonep" {
						return
					}
					// The engine checks the runtime dtype, and --dtype bfloat16 casts an FP16
					// checkpoint (vllm/config/model.py: "Casting between float16 and
					// bfloat16 is allowed"), which the deployment does not record.
					if in.Model != nil && in.Model.Global.WeightDType == model.DTypeFP16 {
						out.RuleWarnf("moonep-requirements",
							"%s.engine: all2all_backend moonep on an FP16 checkpoint; engine %s supports moonep for BF16 models only, so it starts only if served with --dtype bfloat16",
							at, p.Version)
					}
					if e.Quantization != "" {
						out.RuleErrorf("moonep-requirements",
							"%s.engine: all2all_backend moonep with quantization %q; engine %s supports moonep for unquantized BF16 models only",
							at, e.Quantization, p.Version)
					} else if dt, ok := modelQuantizedDType(in); ok {
						out.RuleErrorf("moonep-requirements",
							"%s.engine: all2all_backend moonep on a checkpoint stored in %s; engine %s supports moonep for unquantized BF16 models only",
							at, dt, p.Version)
					}
					if e.EPLB != nil && e.EPLB.Enabled {
						out.RuleErrorf("moonep-requirements",
							"%s.engine: all2all_backend moonep with EPLB enabled; engine %s does not support EPLB on moonep",
							at, p.Version)
					}
				})
			},
		},
		{
			Name:    "sequence-parallel-moe-implied",
			Because: "on this backend with tensor and data parallelism both above one, the engine makes the MoE input sequence-parallel, which replaces the layer's all-reduce with a different pair of collectives",
			Check: func(in pack.Input, out *validate.Problems) {
				// A model that decides its own sequence parallelism never consults the
				// engine-wide rule, so the rule says nothing about it.
				if in.Model != nil {
					if _, own := p.ModelSequenceParallelRules[in.Model.Global.Architecture]; own {
						return
					}
				}
				forEachPool(in, func(at string, pool engineconfig.Pool) {
					pl := pool.Parallel
					if !p.SequenceParallelMoE(pool.Engine.All2AllBackend, pl.EnableExpertParallel, pl.TP, pl.DP) {
						return
					}
					backend := p.EffectiveAll2AllBackend(pool.Engine.All2AllBackend)
					out.RuleWarnf("sequence-parallel-moe-implied",
						"%s: engine %s makes the MoE input sequence-parallel here (backend %q, tp %d, dp %d), so the model graph must emit a reduce-scatter and all-gather pair rather than an all-reduce",
						at, p.Version, backend, pl.TP, pl.DP)
				})
			},
		},
		{
			Name:    "data-parallel-load-balancing",
			Because: "this release refuses external data-parallel load balancing for a model without experts and hybrid without data_parallel_size_local, switches hybrid with one rank per node to external, and runs hybrid with every rank on one node as internal (vllm/engine/arg_utils.py create_engine_config); the mode decides which endpoints a router can choose between",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachPool(in, func(at string, pool engineconfig.Pool) {
					pl := pool.Parallel
					stated := pl.DataParallelLoadBalancing.Mode()
					if stated == deployment.DPLBInternal || pl.DP <= 1 {
						return
					}
					if stated == deployment.DPLBHybrid && pl.DPLocal < 1 {
						out.RuleErrorf("data-parallel-load-balancing",
							"%s.parallel: hybrid load balancing needs dp_local, the ranks on each node; engine %s refuses it without --data-parallel-size-local",
							at, p.Version)
						return
					}
					runs := p.ResolveDPLoadBalancing(pl)
					if runs != stated {
						out.RuleWarnf("data-parallel-load-balancing",
							"%s.parallel: hybrid load balancing with dp_local %d of dp %d runs as %s on engine %s",
							at, pl.DPLocal, pl.DP, runs, p.Version)
					}
					if runs == deployment.DPLBExternal && in.Model != nil && totalExperts(in) == 0 {
						out.RuleErrorf("data-parallel-load-balancing",
							"%s.parallel: external data-parallel load balancing on a model without experts; engine %s refuses it and asks for independent instances instead",
							at, p.Version)
					}
				})
			},
		},
		{
			Name:    "long-prefill-threshold-within-max-model-len",
			Because: "this release refuses at startup a long_prefill_token_threshold greater than max_model_len (vllm/config/scheduler.py verify_max_model_len)",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					n, ok := e.MaxModelLen.Stated()
					if ok && e.LongPrefillTokenThreshold > n {
						out.RuleErrorf("long-prefill-threshold-within-max-model-len",
							"%s.engine: long_prefill_token_threshold %d exceeds max_model_len %d; engine %s refuses it at startup",
							at, e.LongPrefillTokenThreshold, n, p.Version)
					}
				})
			},
		},
		{
			Name:    "cudagraph-capture-sizes",
			Because: "this release refuses a stated max_cudagraph_capture_size that is not the largest of the stated cudagraph_capture_sizes it keeps, caps the maximum at max_num_batched_tokens, drops sizes above it, and truncates a maximum off its capture stride to the largest size it generates (vllm/config/vllm.py _set_cudagraph_sizes); a step larger than the size that runs is executed eager, so the size that runs is the one to price",
			Check: func(in pack.Input, out *validate.Problems) {
				forEachEngine(in, func(at string, e engineconfig.Engine) {
					stated := e.MaxCUDAGraphCaptureSize != nil || e.CUDAGraphCaptureSizes != nil
					if !stated {
						return
					}
					if strings.EqualFold(e.CUDAGraphMode, "NONE") {
						out.RuleWarnf("cudagraph-capture-sizes",
							"%s.engine: cudagraph_mode NONE captures no graph, so engine %s ignores the stated capture sizes",
							at, p.Version)
						return
					}
					c, _, err := p.CUDAGraphCaptureSizes(enginefacts.CUDAGraphCaptureInput{Mode: strings.ToUpper(e.CUDAGraphMode),
						MaxCaptureSize: e.MaxCUDAGraphCaptureSize, CaptureSizes: e.CUDAGraphCaptureSizes,
						MaxNumBatchedTokens: e.MaxNumBatchedTokens})
					switch {
					case errors.Is(err, enginefacts.ErrCUDAGraphCaptureInconsistent):
						out.RuleErrorf("cudagraph-capture-sizes",
							"%s.engine: max_cudagraph_capture_size %d is not the largest of the cudagraph_capture_sizes engine %s keeps (%d); it refuses the pair at startup",
							at, *e.MaxCUDAGraphCaptureSize, p.Version, c.Max)
						return
					case err != nil:
						// max_num_batched_tokens is unstated, so the cap cannot be applied here.
						return
					}
					if c.Capped {
						out.RuleWarnf("cudagraph-capture-sizes",
							"%s.engine: max_cudagraph_capture_size %d exceeds max_num_batched_tokens %d; engine %s captures up to %d",
							at, *e.MaxCUDAGraphCaptureSize, e.MaxNumBatchedTokens, p.Version, c.Max)
					}
					if c.Truncated {
						out.RuleWarnf("cudagraph-capture-sizes",
							"%s.engine: max_cudagraph_capture_size %d is off the capture stride; engine %s truncates it to %d",
							at, *e.MaxCUDAGraphCaptureSize, p.Version, c.Max)
					}
					if len(c.Dropped) > 0 {
						out.RuleWarnf("cudagraph-capture-sizes",
							"%s.engine: cudagraph_capture_sizes %v exceed max_num_batched_tokens %d; engine %s drops them",
							at, c.Dropped, e.MaxNumBatchedTokens, p.Version)
					}
				})
			},
		},
	}
}

func forEachPool(in pack.Input, fn func(at string, pool engineconfig.Pool)) {
	if in.Deployment == nil {
		return
	}
	for i, pool := range in.Deployment.Pools {
		// A block that does not decode is the field layer's finding (Pack.CheckEngineBlock),
		// and rules read only well-formed documents, so it is not checked here.
		e, err := engineconfig.Decode(pool.Engine)
		if err != nil {
			continue
		}
		fn(poolPath(i), engineconfig.Pool{Pool: pool, Engine: e})
	}
}

func forEachEngine(in pack.Input, fn func(at string, e engineconfig.Engine)) {
	forEachPool(in, func(at string, pool engineconfig.Pool) { fn(at, pool.Engine) })
}

// sortedKeys returns a set's members in sorted order, for a membership diagnostic that
// enumerates the valid alternatives (#19 item 3): an error that names what IS accepted is
// self-correcting in one turn, where "check the spelling" leaves a generator to guess.
func sortedKeys(set map[string]bool) []string {
	out := make([]string, 0, len(set))
	for k := range set {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func poolPath(i int) string {
	return "pools[" + itoa(i) + "]"
}

func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	var b [20]byte
	n := len(b)
	for i > 0 {
		n--
		b[n] = byte('0' + i%10)
		i /= 10
	}
	return string(b[n:])
}

// totalExperts returns the largest expert count of any grouped-GEMM node the graph
// declares. Where layers differ it is the target's count, as for DeepSeek-V4.1, whose
// draft layers carry 128 experts beside the target's 384. A draft's own, smaller count
// is not checked.
func totalExperts(in pack.Input) int {
	if in.Model == nil {
		return 0
	}
	best := 0
	for _, lk := range in.Model.LayerKinds {
		for _, n := range lk.Nodes {
			if n.Experts > best {
				best = n.Experts
			}
		}
	}
	return best
}

func sortedIntKeys(m map[string]int) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// modelHasEngram reports whether the graph carries an Engram lookup: a gather whose
// residency the engine's Engram config controls. With the architecture, it is the
// schema's statement of the engine's test for the DBO refusal (a DeepseekV41ForCausalLM
// with engram_layer_ids); alone it is also true of other models EngramConfig governs.
func modelHasEngram(in pack.Input) bool {
	if in.Model == nil {
		return false
	}
	found := false
	in.Model.EachNode(func(_ string, n model.Node) {
		if n.Op == model.OpGather && n.ResidencyControl == model.ResidencyEngramCPUOffload {
			found = true
		}
	})
	return found
}

// modelQuantizedDType returns a sub-16-bit storage format the checkpoint uses, if any:
// such a checkpoint carries a quantization config, which sets the engine's quantization
// whether or not the deployment states one.
func modelQuantizedDType(in pack.Input) (model.DType, bool) {
	if in.Model == nil {
		return "", false
	}
	quantized := func(d model.DType) bool { return d != "" && d.Bytes() < 2 }
	if quantized(in.Model.Global.WeightDType) {
		return in.Model.Global.WeightDType, true
	}
	var found model.DType
	in.Model.EachNode(func(_ string, n model.Node) {
		if found == "" && quantized(n.WeightDType) {
			found = n.WeightDType
		}
	})
	return found, found != ""
}

// nonLatentHeads is the model's total query and KV head counts when every attention layer that reads
// the engine's KV cache is not latent (ModelConfig.use_mla false), the case the engine's
// grouped-query head rules under decode-context parallelism govern. ok is false for a model with a
// latent layer or none, or one that states no head counts.
// totalAttentionHeads is the model's total query heads, as vLLM's model_arch_config states them:
// the most query heads of an attention layer that holds the engine's KV. Zero for an unknown model.
func totalAttentionHeads(in pack.Input) int {
	if in.Model == nil {
		return 0
	}
	q := 0
	for _, lk := range in.Model.LayerKinds {
		for _, n := range lk.Nodes {
			if n.Op == model.OpAttention && n.ReadsEngineKV() {
				q = max(q, n.NumQHeads)
			}
		}
	}
	return q
}

// routesExperts says whether the model has routed experts (vLLM's is_moe).
func routesExperts(g *model.Graph) bool {
	for _, lk := range g.LayerKinds {
		for _, n := range lk.Nodes {
			if n.Experts > 0 && (n.Shared == nil || !*n.Shared) {
				return true
			}
		}
	}
	return false
}

func nonLatentHeads(in pack.Input) (q, kv int, ok bool) {
	if in.Model == nil {
		return 0, 0, false
	}
	for _, lk := range in.Model.LayerKinds {
		for _, n := range lk.Nodes {
			if !n.ReadsEngineKV() {
				continue
			}
			if n.AttentionKind == model.AttentionMLA || n.AttentionKind == model.AttentionSparseMLA {
				return 0, 0, false
			}
			q, kv = max(q, n.NumQHeads), max(kv, n.NumKVHeads)
		}
	}
	return q, kv, q > 0 && kv > 0
}

// windowedGroupKinds names the KV cache group kinds of the model that are not full or latent
// attention: a sliding-window attention layer or window cache, and a state ring (the circular
// buffer). A chunked-local group has no graph form in the catalog today, so none is named here. An
// unknown model names none: a rule that reads the model is silent where it is absent.
func windowedGroupKinds(in pack.Input) []string {
	if in.Model == nil {
		return nil
	}
	var window, ring bool
	for _, lk := range in.Model.LayerKinds {
		for _, n := range lk.Nodes {
			if n.Op != model.OpAttention {
				continue
			}
			if n.AttentionKind == model.AttentionSWA {
				window = true
			}
			for _, c := range n.Caches {
				switch c.Kind {
				case model.CacheWindow:
					window = true
				case model.CacheState:
					ring = true
				}
			}
		}
	}
	var out []string
	if window {
		out = append(out, "sliding-window")
	}
	if ring {
		out = append(out, "circular-buffer")
	}
	return out
}

func modelHasRecurrent(in pack.Input) bool {
	if in.Model == nil {
		return false
	}
	for _, lk := range in.Model.LayerKinds {
		for _, n := range lk.Nodes {
			if n.RecurrentKind != "" {
				return true
			}
		}
	}
	return false
}

// effectiveBlocks is the block size validate_block_size reads, as the set it may be. This
// release replaces the stated block size with the smallest page size among the KV cache
// groups that take part in prefix caching (vllm/v1/engine/core.py). A kv or index cache
// with its own page size always does; a state cache never does (a circular buffer opts out
// of prefix caching); a window cache does unless bounded replay is on
// (SlidingWindowManager.prefix_cacheable is "not bounded_replay"). Bounded replay is
// DeepSeek-V4.1's default (cache_config.swa_bounded_replay), turned off there with
// prefill-context parallelism and no prefix caching, and on ROCm off a CDNA 3 or 4
// (vllm/models/deepseek_v41/attention.py); the head has no runner gate left, Model Runner V1
// being removed. Under prefill-context parallelism it is taken to take part; otherwise either
// answer is possible. When no group participates the engine takes the minimum over all groups,
// which a model with only non-participating caches does not reach here (its KV and index
// caches participate).
func effectiveBlocks(p *pack.Pack, g *model.Graph, stated, pcp int) []int {
	// The rules see no chip, so the block is taken on every capability family the architecture's
	// paging states a page for (the base family 9 when it states none); a check that must hold fails
	// only if it fails on each of them.
	families := []int{9}
	if r, ok := p.CachePagingRules[g.Global.Architecture]; ok {
		if fs := r.Families(); len(fs) > 0 {
			families = fs
		}
	}
	var out []int
	for _, family := range families {
		for _, b := range effectiveBlocksOn(p, g, family, stated, pcp) {
			if !slices.Contains(out, b) {
				out = append(out, b)
			}
		}
	}
	return out
}

func effectiveBlocksOn(p *pack.Pack, g *model.Graph, family, stated, pcp int) []int {
	sure, window := stated, stated
	g.EachNode(func(_ string, n model.Node) {
		for _, c := range n.Caches {
			// The page a cache has is the backends' (CachePagingRules), which a graph does not state.
			if b, _, ok := p.Paging(g.Global.Architecture, family, c.Name); ok && c.Owned {
				c.BlockSize = b
			}
			if c.BlockSize < 1 {
				continue
			}
			switch c.Kind {
			case model.CacheKV, model.CacheIndex:
				sure = min(sure, c.BlockSize)
			case model.CacheWindow:
				if pcp > 1 {
					sure = min(sure, c.BlockSize)
				} else {
					window = min(window, c.BlockSize)
				}
			}
		}
	})
	if with := min(sure, window); with != sure {
		return []int{sure, with}
	}
	return []int{sure}
}

// qwen4ExpArchitectures are the architectures whose attention layers are QSA
// (vllm/models/qwen4_exp/__init__.py:16-24, vllm/model_executor/models/registry.py:116, 647, 790@3b3ffc97).
var qwen4ExpArchitectures = map[string]bool{
	"Qwen4ExpForCausalLM": true, "Qwen4ExpForConditionalGeneration": true, "Qwen4ExpMTP": true,
}
