# Original to blis-vllm.
"""Block-size oracle: what the vLLM checkout it is given resolves block_size to when a deployment states none.

The checkout is the commit internal/upstream pins (core/vllm/blocksize_table.json.gz) or, for the as-recorded
table the committed run evidence is compared with, the release it was recorded against
(core/vllm/blocksize_table_recorded.json.gz, v0.33.0 4ba787ec9959e566d3b587a796dff07673324da5). The table records
the checkout's commit. Line numbers below are the pin's, 3b3ffc977c2acdaebfd3b02ac61ad88584266408, except
in the strings the table records (NOT_RESOLVED and the DeepSeek-V4 note), which change only with the table.

For each combination of model, GPU compute capability and KV dtype, this builds the inputs each
attention layer hands vLLM's selector (the values come from the model's code, cited in LAYERS),
and runs vLLM's own selection and block-size code on a CPU:

  CudaPlatform.get_valid_backends       platforms/cuda.py:419-452   (priority list from :82)
  Platform._preferred_block_size_for_backends
                                        platforms/interface.py:728-794
  update_block_size_for_backend phase 1 platforms/interface.py:814-828, starting from
                                        CacheConfig.DEFAULT_BLOCK_SIZE (config/cache.py:185: 64 at the pin, 16 at v0.33.0)

Only the GPU, the compiled wheels and the facts a CPU cannot discover are replaced (stubs.py,
design FID-1). Each combination is run under every setting of those facts. It RESOLVES if the
size is the same under all of them, and is REFUSED, naming the fact, if it differs or if vLLM
finds no valid backend. Where ASSUMED_FACTS states a fact for a compute capability, with its
evidence, the size must be the same only over the settings that agree with it, and the
combination records the assumption it rests on (assumed_facts).

The model's hybrid and heterogeneous-dtype phases (interface.py:830-834 and :836-840) do not
apply to the models here: none is a hybrid model, and none sets kv_cache_dtype_skip_layers.

Usage:
    python3 -I oracle/blocksize/oracle.py <vllm checkout> table     print the table
    python3 -I oracle/blocksize/oracle.py <vllm checkout> json      print it as JSON (the Go test's input)
    python3 -I oracle/blocksize/oracle.py <vllm checkout> check <resolve.json[.gz]> [TABLE.tsv[.gz]]
                                                                  fail unless the committed table (gunzipped when it
                                                                  ends in .gz), and the readable TABLE.tsv.gz beside it
                                                                  when named, equal what it prints
"""
import gzip
import itertools
import json
import os
import subprocess
import sys
import types
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# A layer of a model: what get_attn_backend receives (v1/attention/selector.py:111-123).
#   head_size, num_heads, has_sink, has_sliding_window, use_mla, use_sparse
# cited at the model code that builds the layer, at the pin. The attention-building code of every modelled model
# (gpt_oss, minimax_m2, llama, gemma4, mla_attention) hands the selector the same inputs at the pin as at the earlier
# pins; the one quantization-dependent line on this path is Attention's checkpoint KV dtype (attention.py:308-311),
# which the base quantization config answers None for (quantization/base_config.py:273-275).
LAYERS = {
    # vllm/model_executor/models/gpt_oss.py: Attention(num_local_attention_heads, head_dim, ...,
    # per_layer_sliding_window=config.sliding_window on even layers, sinks=self.sinks) :176-191.
    # head_dim 64 and 64 query heads: config.json (catalog/models/gpt-oss-120b).
    "gpt-oss-120b": [
        dict(head_size=64, num_heads=64, num_kv_heads=8, has_sink=True, has_sliding_window=True),
        dict(head_size=64, num_heads=64, num_kv_heads=8, has_sink=True, has_sliding_window=False),
    ],
    # gpt-oss-20b is the same class and attention shape: its config.json (catalog/models/gpt-oss-20b)
    # states head_dim 64, 64 query heads, 8 KV heads and sliding_window 128 on alternating layers, as
    # gpt-oss-120b's does; the two differ only in layer and expert counts.
    "gpt-oss-20b": [
        dict(head_size=64, num_heads=64, num_kv_heads=8, has_sink=True, has_sliding_window=True),
        dict(head_size=64, num_heads=64, num_kv_heads=8, has_sink=True, has_sliding_window=False),
    ],
    # vllm/model_executor/models/minimax_m2.py:204-213 Attention(num_heads, head_dim, ...,
    # per_layer_sliding_window=attn_window_size); the layer is built at :270-282 with no window.
    "minimax-m2.5": [
        dict(head_size=128, num_heads=48, num_kv_heads=8, has_sink=False, has_sliding_window=False),
    ],
    # MiniMax-M2.5-NVFP4 (nvidia/MiniMax-M2.5-NVFP4) is the same class, MiniMaxM2ForCausalLM, with
    # the same attention shape: its config.json, fetched at the catalog's pinned revision and
    # checked against the catalog's SHA-256 (modelconfig.py), states 48 heads, 8 KV heads, head_dim
    # 128 and no sliding_window, layer_types or attn_window_size, as minimax-m2.5's does. Its
    # quantization_config excludes every model.layers.N.self_attn* module and declares
    # kv_cache_scheme {type: float, num_bits: 8}, which vLLM reads as kv_cache_quant_algo FP8
    # (modelopt.py:374-392), so the KV cache may be fp8 where the deployment states auto. The
    # selector's inputs are the layer's shape, bfloat16 and the KV dtype name, and the table runs
    # every KV dtype name: it is the same size under auto and fp8, so the checkpoint's KV scheme
    # changes no size.
    "minimax-m2.5-nvfp4": [
        dict(head_size=128, num_heads=48, num_kv_heads=8, has_sink=False, has_sliding_window=False),
    ],
    # MiniMax-M2.7 is the same class with the same attention shape (config.json: 48 heads, 8 KV
    # heads, head_dim 128, no sliding window).
    "minimax-m2.7": [
        dict(head_size=128, num_heads=48, num_kv_heads=8, has_sink=False, has_sliding_window=False),
    ],
    # vllm/model_executor/models/llama.py:158-219: head_dim = hidden_size // heads (8192 // 64 =
    # 128); config.json has no layer_types, so sliding_window stays None (:185-204).
    "llama-3.1-70b-instruct": [
        dict(head_size=128, num_heads=64, num_kv_heads=8, has_sink=False, has_sliding_window=False),
    ],
    # Llama-3.3-70B-Instruct (FP8 and FP4 checkpoints of nvidia/Llama-3.3-70B-Instruct-*) is the same class,
    # LlamaForCausalLM, with the same attention shape as Llama-3.1-70B: 64 heads, 8 KV heads, hidden 8192 so
    # head_dim 128, no sliding window or layer_types (their config.json, fetched at the catalog's pinned revision
    # and checked against the catalog's SHA-256, modelconfig.py). The quantization changes the weights and the
    # linear layers, not the attention layer the selector sees; the KV dtype names are run as for every model.
    "llama-3.3-70b-instruct-fp8": [
        dict(head_size=128, num_heads=64, num_kv_heads=8, has_sink=False, has_sliding_window=False),
    ],
    "llama-3.3-70b-instruct-fp4": [
        dict(head_size=128, num_heads=64, num_kv_heads=8, has_sink=False, has_sliding_window=False),
    ],
    # vllm/model_executor/models/granite.py:178-236: head_dim = hidden_size // heads (4096 // 32 = 128) when
    # the config states no head_dim; granite_layer_attn_params (:80-109) gives no window and no sink when the
    # config has no layer_types or attention_sinks, as granite-4.2-30b's config.json has neither.
    "granite-4.2-30b": [
        dict(head_size=128, num_heads=32, num_kv_heads=8, has_sink=False, has_sliding_window=False),
    ],
    # vllm/model_executor/models/granite.py:178-236: head_dim = hidden_size // heads (4096 // 32 = 128) when
    # the config states no head_dim; granite_layer_attn_params (:80-109) gives no window and no sink when the
    # config has no layer_types or attention_sinks, as granite-guardian-4.1-8b's config.json has neither.
    "granite-guardian-4.1-8b": [
        dict(head_size=128, num_heads=32, num_kv_heads=8, has_sink=False, has_sliding_window=False),
    ],
    # vllm/model_executor/models/granite4_vision.py:232-318: the language model is granite.py's GraniteModel
    # (Granite4VisionLLMModel), so its layers are the ones above, from text_config: head_dim 2560 // 40 = 64, and
    # no window or sink, as granite-vision-5.0-4b's text_config has no layer_types and no attention_sinks. The
    # SigLIP tower's attention reads no KV cache (siglip.py:260-497).
    "granite-vision-5.0-4b": [
        dict(head_size=64, num_heads=40, num_kv_heads=8, has_sink=False, has_sliding_window=False),
    ],
    # vllm/model_executor/layers/attention/mla_attention.py:506, 545-552:
    # head_size = kv_lora_rank + qk_rope_head_dim; get_attn_backend(..., use_mla=True,
    # use_sparse=False, num_heads=num_heads). DeepseekV3: 128 heads, kimi-k2.5: 64 (config.json).
    "deepseek-v3": [dict(head_size=576, num_heads=128, num_kv_heads=1, use_mla=True)],
    "kimi-k2.5": [dict(head_size=576, num_heads=64, num_kv_heads=1, use_mla=True)],
    # vllm/model_executor/models/gemma4.py:454-601, 708-717: each layer is built with its own
    # per_layer_config head_dim and num_key_value_heads, and the sliding layers pass the window
    # (per_layer_sliding_window, :601). config.json (catalog/models/gemma-4-*): the sliding layers
    # (layer_types sliding_attention) have head_dim 256 and num_key_value_heads, and the full layers
    # global_head_dim 512 and num_global_key_value_heads; num_kv_shared_layers is 0 and no layer
    # has a sink. The two layer kinds can select different backends (a backend may not take a head
    # size of 512), and both join the block pool, so both are run.
    "gemma-4-31b-it": [
        dict(head_size=256, num_heads=32, num_kv_heads=16, has_sink=False, has_sliding_window=True),
        dict(head_size=512, num_heads=32, num_kv_heads=4, has_sink=False, has_sliding_window=False),
    ],
    "gemma-4-26b-a4b-it": [
        dict(head_size=256, num_heads=16, num_kv_heads=8, has_sink=False, has_sliding_window=True),
        dict(head_size=512, num_heads=16, num_kv_heads=2, has_sink=False, has_sliding_window=False),
    ],
    # gemma-4-26b-a4b-it-fp8-dynamic (RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic) is the same architecture. Its
    # config.json (catalog/models/gemma-4-26b-a4b-it-fp8-dynamic, read from the catalog) differs from the
    # BF16 model's in two keys only: transformers_version, and a quantization_config (compressed-tensors,
    # FP8 weights, dynamic FP8 per-token activations, targets Linear, kv_cache_scheme null). Every attention
    # field above is equal. The layer builds its attention from per_layer_config (gemma4.py:454-601) and
    # never reads the quantization config, and get_attn_backend takes no weight-quantization argument
    # (v1/attention/selector.py:111-185): the linear layers' quantization changes the weights, not the
    # backend or block size. The KV dtype is not changed by it: Attention takes the quantization config's
    # kv_cache_scheme only when it is not None (layers/attention/attention.py:320-321), and it is null here,
    # so the table's KV dtype names are run as for every model.
    "gemma-4-26b-a4b-it-fp8-dynamic": [
        dict(head_size=256, num_heads=16, num_kv_heads=8, has_sink=False, has_sliding_window=True),
        dict(head_size=512, num_heads=16, num_kv_heads=2, has_sink=False, has_sliding_window=False),
    ],
    # vllm/models/beam/nvidia/attention.py:131-144: BeamAttention builds vLLM's Attention(num_heads, head_dim, ...,
    # num_kv_heads, per_layer_sliding_window=config.sliding_window on the layer_types "sliding_attention" layers and
    # None on the "full_attention" ones), with no sinks. config.json (catalog/models/beam-1.0-501b-a23b*): head_dim
    # 128, 48 heads, 8 KV heads, sliding_window 512; layer_types has both kinds. The FP8 (compressed-tensors) and
    # NVFP4 (modelopt) checkpoints state no kv_cache_scheme or kv_cache_quant_algo, so the KV dtype is the
    # deployment's, which the table runs over as for every model. These are the target's layers only: with a DFlash2
    # drafter vLLM sizes the blocks after it loads the drafter too (uniproc_executor.py:71-72), which DRAFTERS runs.
    "beam-1.0-501b-a23b": [
        dict(head_size=128, num_heads=48, num_kv_heads=8, has_sink=False, has_sliding_window=True),
        dict(head_size=128, num_heads=48, num_kv_heads=8, has_sink=False, has_sliding_window=False),
    ],
    "beam-1.0-501b-a23b-fp8": [
        dict(head_size=128, num_heads=48, num_kv_heads=8, has_sink=False, has_sliding_window=True),
        dict(head_size=128, num_heads=48, num_kv_heads=8, has_sink=False, has_sliding_window=False),
    ],
    "beam-1.0-501b-a23b-nvfp4": [
        dict(head_size=128, num_heads=48, num_kv_heads=8, has_sink=False, has_sliding_window=True),
        dict(head_size=128, num_heads=48, num_kv_heads=8, has_sink=False, has_sliding_window=False),
    ],
    # vllm/model_executor/models/laguna.py:249-462: LagunaAttention builds vLLM's Attention(num_heads, head_dim, ...,
    # num_kv_heads, per_layer_sliding_window=config.sliding_window on the layer_types "sliding_attention" layers and None
    # on the "full_attention" ones, sinks only when swa_attention_sink_enabled), with the layer's query-head count from
    # num_attention_heads_per_layer (LagunaDecoderLayer, :491-497). config.json (catalog/models/laguna-s-2.1): head_dim
    # 128, 8 KV heads, 48 query heads on the full layers and 72 on the sliding ones, sliding_window 512, no
    # swa_attention_sink_enabled. Laguna-S-2.1-NVFP4 (compressed-tensors, fetched at the catalog's pinned revision and
    # checked against the catalog's SHA-256, modelconfig.py) states the same attention fields and no kv_cache_scheme, so
    # Attention takes no checkpoint KV dtype (layers/attention/attention.py:320-321) and the table's KV dtype names are run
    # as for every model. With the DFlash drafter vLLM sizes the blocks after it loads the drafter too, which DRAFTERS runs.
    "laguna-s-2.1": [
        dict(head_size=128, num_heads=72, num_kv_heads=8, has_sink=False, has_sliding_window=True),
        dict(head_size=128, num_heads=48, num_kv_heads=8, has_sink=False, has_sliding_window=False),
    ],
    "laguna-s-2.1-nvfp4": [
        dict(head_size=128, num_heads=72, num_kv_heads=8, has_sink=False, has_sliding_window=True),
        dict(head_size=128, num_heads=48, num_kv_heads=8, has_sink=False, has_sliding_window=False),
    ],
    # vllm/model_executor/models/qwen3_moe.py:310-318: Qwen3MoeAttention builds vLLM's Attention(num_heads, head_dim,
    # scaling, num_kv_heads, ...) with no per_layer_sliding_window and no sinks, on every decoder layer (:360-372).
    # config.json (catalog/models/qwen3-coder-480b-a35b-instruct): 96 heads, 8 KV heads, head_dim 128,
    # sliding_window null and use_sliding_window false.
    "qwen3-coder-480b-a35b-instruct": [
        dict(head_size=128, num_heads=96, num_kv_heads=8, has_sink=False, has_sliding_window=False),
    ],
}

# Drafters whose layers join the selection with their targets'. vLLM sizes the blocks after it loads the target
# and the drafter (uniproc_executor.py:71-72, multiproc_executor.py:889-890), from every attention layer's
# backend (Platform._find_non_ssm_backends, platforms/interface.py:708-726). A row is run for each target, each
# stated draft attention backend (None is unstated) and adaptive verification off and on.
#
# beam-1.0-501b-a23b-dflash2 (method dflash): vllm/models/beam/nvidia/dflash2.py:103-111 builds vLLM's
# Attention(num_heads, head_dim, ..., num_kv_heads, per_layer_sliding_window=config.sliding_window) on every layer,
# with no sinks; :79-81 asserts each layer is sliding_attention and config.is_causal is false. config.json
# (catalog/models/beam-1.0-501b-a23b-dflash2): head_dim 128, 40 heads, 8 KV heads, sliding_window 4096, 5 layers.
# The per-rank head counts are total // tp (:73-74), as for the target. load_dflash_model builds the drafter with
# attention_config.use_non_causal = dflash_has_any_non_causal(draft config) and attention_config.backend =
# speculative_config.attention_backend (v1/worker/gpu/spec_decode/dflash/utils.py:24-33); the oracle runs
# dflash_has_any_non_causal (model_executor/models/qwen3_dflash.py:88-107) on the drafter's config.json. The
# drafter keeps the target's model_config (model_loader/utils.py:84-104 builds the model under the draft
# VllmConfig), and the target's cache dtype unless speculative_config.kv_cache_dtype is stated (:33-40), which
# core/vllm refuses. Under adaptive verification the selector sets use_adaptive_verification on every layer but a dspark_head one (v1/attention/selector.py:148-157),
# so on the target's layers and on the drafter's (set_model_tag "dflash_head", dflash/utils.py:44).
# A stated backend is checked alone and refused when invalid (CudaPlatform.get_attn_backend_cls,
# platforms/cuda.py:471-488); the oracle calls that method for it.
#
# laguna-s-2.1-dflash (method dflash): vllm/model_executor/models/laguna_dflash.py:105-121 builds a LagunaDecoderLayer per
# draft layer, whose LagunaAttention builds vLLM's Attention(num_heads, head_dim, ..., num_kv_heads,
# per_layer_sliding_window=config.sliding_window) on the sliding_attention layers (laguna.py:300-306, 411-421), with no
# sinks; _get_dflash_layer_types (:44-60) requires one layer type for every layer. Its config.json (pinned by sha256 in
# catalog/models/laguna-s-2.1-dflash, fetched and checked by modelconfig.py): head_dim 128, 72 heads, 8 KV heads,
# sliding_window 512, 6 layers, all sliding_attention, dflash_config.causal true, so dflash_has_any_non_causal is false.
DRAFTERS = {
    "laguna-s-2.1-dflash": dict(
        method="dflash",
        targets=["laguna-s-2.1", "laguna-s-2.1-nvfp4"],
        layers=[dict(head_size=128, num_heads=72, num_kv_heads=8, has_sink=False, has_sliding_window=True)],
    ),
    "beam-1.0-501b-a23b-dflash2": dict(
        method="dflash",
        targets=["beam-1.0-501b-a23b", "beam-1.0-501b-a23b-fp8", "beam-1.0-501b-a23b-nvfp4"],
        layers=[dict(head_size=128, num_heads=40, num_kv_heads=8, has_sink=False, has_sliding_window=True)],
    ),
}
# The draft attention backends run: unstated, and the one Beam's recipe states (speculative_config.attention_backend).
DRAFT_BACKENDS = [None, "FLASH_ATTN"]

# Model-level facts the selection reads from the model config (config/model.py:1918-1922, from
# transformers_utils/model_arch_config_convertor.py): is_mm_prefix_lm is true for a Gemma-4 model
# whose text config has use_bidirectional_attention "vision" (Gemma4ModelArchConfigConvertor,
# :819-825) unless the deployment is configuration-disabled for multimodal inputs
# (ModelConfig._supports_multimodal_for_mm_prefix, config/model.py:1082-1107: language_model_only, or every
# modality's limit 0 without enable_mm_embeds). The table is for the default, multimodal on;
# core/vllm.ResolveBlockSize refuses a pool that states either. rswa_window is None unless the
# config states it (model_arch_config_convertor.py:395-399, ModelArchConfigConvertorBase.rswa_window): no catalog model does.
MM_PREFIX_LM = {"gemma-4-31b-it": True, "gemma-4-26b-a4b-it": True, "gemma-4-26b-a4b-it-fp8-dynamic": True}

# DeepSeek-V4 (vllm/models/deepseek_v4) does not go through the selector. Its layers hand the platform
# their own backend classes (DeepseekV4Attention.get_attn_backend, attention.py:819 returns backend_cls;
# the SWA cache layer's swa_backend_cls, :354; the compressor, compressor.py:250; the indexer cache,
# attention.py:892), and update_block_size_for_backend takes the smallest size they all accept
# (Platform._preferred_block_size_for_backends, interface.py:728-794). The sizes the classes declare
# are read from the classes' source (the package cannot be imported on a CPU: it pulls in compiled
# ops), and the selection itself is vLLM's own code on vLLM's AttentionBackend. The FlashInfer sparse
# class declares the same sizes as the FlashMLA one beside it (nvidia/flashinfer_sparse.py:119-120
# versus sparse_mla.py:60-61); the oracle fails if they differ. The sparse MLA
# class takes compute capability major 9 or 10 (sparse_mla.py:95-96); the size is independent of the
# KV dtype and of the facts a CPU cannot discover, which enter the selector and not this path.
DSV4_MODELS = ["deepseek-v4-pro", "deepseek-v4-pro-0813", "deepseek-v4-pro-nvfp4"]

# Models not resolved, with the reason. A fixture of one of these keeps its block_size refused.
NOT_RESOLVED = {
    # vllm/models/minimax_m3/nvidia/model.py: the sparse-attention layers (MiniMaxM3SparseAttention,
    # :843) return their own MiniMaxM3SparseBackend from get_attn_backend (:1042), not the selector's;
    # the dense layers use Attention. Two backends share one block pool, and the sparse
    # backend's block size is 128 (common/sparse_attention.py:192-194). The oracle runs the
    # dense layers' selection only, so it cannot say which layers are sparse.
    "minimax-m3": "its sparse-attention layers pick MiniMaxM3SparseBackend directly "
                  "(vllm/models/minimax_m3/nvidia/model.py:1043), outside the selector",
    # DeepSeek-V4.1 (vllm/models/deepseek_v41) has its own backends (a 64- or 128-row indexer by
    # capability family, vllm/v1/attention/backends/mla/indexer.py:318-324, deepseek_v41/sparse_mla.py:116/:312); only DeepSeek-V4 is run (DSV4_MODELS).
    "deepseek-v4.1-flash": "DeepSeek-V4.1 layers use their own sparse MLA and indexer backends "
                           "(vllm/models/deepseek_v41), which the oracle does not run",
    "glm-5": "its sparse MLA layers need the indexer backends' sizes (use_sparse); not modelled here",
    "hy4-flash": "its layers use Hy4-flash's own sparse MLA and IndexPool caches, whose block size is the lcm of "
                 "the cache's, the pool page and the window ring "
                 "(vllm/models/hy_v4_flash/common/indexpool_cache.py:140-141); not modeled here",
    "qwen3.5-397b-a17b": "a hybrid model: its block size is aligned to the recurrent page "
                         "(platforms/interface.py:812-816, _align_hybrid_block_size :969)",
}

# The catalog's model directories, whose config.json files are the models' own. Set by
# BLIS_ORACLE_CATALOG. A derived-only model (its licence is not redistributable) has no config.json
# there: its file is fetched from the source and revision its model.yaml pins and checked against
# the SHA-256 recorded there (modelconfig.py), so that model needs network access to huggingface.co.
CATALOG = os.environ.get("BLIS_ORACLE_CATALOG", "")

# catalog/hardware/<gpu>.yaml ComputeCapability.
COMPUTE_CAPABILITY = {"h100": (9, 0), "h200": (9, 0), "b200": (10, 0), "b300": (10, 3),
                      "gb200-nvl72": (10, 0), "gb300": (10, 3)}
# fp8_e4m3, bfloat16 and float16 are names a deployment may state for the same KV cache as fp8 and
# auto (CacheDType, vllm/config/cache.py:39-59). Backends test the name against their own
# supported_kv_cache_dtypes (v1/attention/backend.py:61, :130-131), and a few list one name of a pair and
# not the other, so the oracle runs each name and the table says which resolve alike, rather than Go
# assuming an alias (inference-sim/inference-sim#2425).
KV_DTYPES = ["auto", "fp8", "fp8_e4m3", "bfloat16", "float16"]
# Facts the oracle assumes for a compute capability, with the evidence for each. A CPU cannot
# discover a fact, and a combination whose size depends on one is refused; an assumption lets it
# resolve over the settings that agree with the assumption. Every combination is still run under all
# 16 settings (by_facts), so the table shows what each setting gives, and a combination resolves by
# assumption only where the settings that agree with it all give one size. The assumption is not
# derived from the pinned tree; whoever runs vLLM from a build that lacks it is resolved wrongly.
# {(major, minor): {fact: (value, evidence)}}.
#
# fa4_available on compute capability 10.0 and 10.3 is the assumption the attention-backend oracle makes there
# (oracle/attnbackend/oracle.py ASSUMED), which core/lowering builds a stated drafter backend's layers with. Only
# the DRAFTERS rows with a stated FLASH_ATTN and an fp8 KV cache depend on it: with FA4 they resolve, and without
# it vLLM refuses the stated backend. No other row changes its size or status; gpt-oss-120b's backends on 10.x
# no longer list TRITON_ATTN, which only the settings with fa4_available=0 select.
_FA4_EVIDENCE = (
    "vLLM's CUDA build ships FlashAttention 4's CuTe-DSL implementation: requirements/cuda.txt:25-26 installs "
    "nvidia-cutlass-dsl for FA4, cmake/external_projects/vllm_flash_attn.cmake:84-97 installs flash_attn/cute "
    "as vllm.vllm_flash_attn.cute, and setup.py:1584-1587 builds the _vllm_fa4_cutedsl_C component on every CUDA "
    "build (all at 3b3ffc97). "
    "Whether FA4 imports on a given machine is decided in the external flash-attention repository, which is not in "
    "the pinned tree, so this is an assumption about vLLM's release images; the attention-backend oracle assumes "
    "it too (oracle/attnbackend/oracle.py ASSUMED)")
ASSUMED_FACTS = {
    (9, 0): {
        "fa3_available": (True, (
            "vLLM's official CUDA release images ship FlashAttention 3 on SM9x: the pinned docker/Dockerfile:282 builds "
            "for arch 9.0 (list '7.5 8.0 8.6 8.9 9.0 10.0 11.0 12.0') with CUDA 13.2.1 (:25), CMakeLists.txt:1919 "
            "includes the vllm_flash_attn project on every CUDA build, and FA3_AVAILABLE is true when _vllm_fa3_C imports "
            "(vllm_flash_attn/flash_attn_interface.py:23-29; at v0.33.0 the same facts are Dockerfile:273, CUDA 13.0.3, "
            "CMakeLists.txt:1576-1585, flash_attn_interface.py:20-28). The condition that builds _vllm_fa3_C is in the "
            "external flash-attention repository, which is not in the pinned tree, so this is an assumption about the "
            "images, not derived from the tree. The one recorded Kimi-K2.5 h200 run (vllm/vllm-openai:v0.22.0, KV auto, "
            "block_size 16; core/kernelmodel/testdata/recorded_block_sizes) is consistent with it, and rules out only "
            "fa3_available=0 with flashmla_built=1 (size 64)")),
    },
    (10, 0): {"fa4_available": (True, _FA4_EVIDENCE)},
    (10, 3): {"fa4_available": (True, _FA4_EVIDENCE)},
}
# The tensor-parallel widths each combination is run at. The per-rank head counts shrink with the
# width (num_heads // tp), and a backend may accept a head count at one width and not at another,
# so a combination resolves only if the size is the same at all of them. The table is valid only
# for a width up to the largest of these; core/vllm.MaxBlockSizeTP is that bound, and
# ResolveBlockSize refuses a wider pool.
TP_WIDTHS = list(range(1, 17))


def load_vllm(vllm_dir):
    warnings.simplefilter("ignore")
    commit = subprocess.run(["git", "-C", vllm_dir, "rev-parse", "HEAD"], check=True, capture_output=True,
                            text=True).stdout.strip()
    sys.path.insert(0, vllm_dir)
    import stubs

    stubs.install_early()
    import torch
    import vllm.platforms as P
    from vllm.platforms.cuda import CudaPlatform
    from vllm.platforms.interface import DeviceCapability

    class Sim(CudaPlatform):
        """vLLM's CUDA platform with the device capability supplied (platforms/cuda.py)."""

        cap = (9, 0)

        @classmethod
        def get_device_capability(cls, device_id=0):
            return DeviceCapability(*cls.cap)

    P._current_platform = Sim()
    stubs.install_late()
    stubs.patch_trtllm()
    from vllm.config import VllmConfig, set_current_vllm_config
    import vllm.v1.attention.backends.flashinfer as fb
    import vllm.utils.flashinfer as fi

    fb.can_use_trtllm_attention = fi.can_use_trtllm_attention
    fb.supports_trtllm_attention = fi.supports_trtllm_attention
    stubs.patch_flashmla()
    from vllm.config.cache import CacheConfig

    # update_block_size_for_backend starts the selection from CacheConfig.DEFAULT_BLOCK_SIZE
    # (platforms/interface.py), which the checkout states: 16 at v0.33.0, 64 at the pin.
    return types.SimpleNamespace(torch=torch, Sim=Sim, DeviceCapability=DeviceCapability, VllmConfig=VllmConfig,
                                 set_current_vllm_config=set_current_vllm_config, stubs=stubs,
                                 default_block_size=CacheConfig.DEFAULT_BLOCK_SIZE, commit=commit)


def hf_text_config(model):
    """The model's text config, as the backends' supports_combination read it (for example
    mla/flashinfer_mla.py:240-248, mla/tokenspeed_mla.py:157-166). It is the model's own
    config.json, from the catalog or, for a derived-only model, fetched at the pinned revision and
    verified by hash; an attribute the file does not state is absent, as it is
    in vLLM's PretrainedConfig."""
    import modelconfig
    c = json.loads(modelconfig.config_bytes(model, os.path.join(CATALOG, model)))
    return types.SimpleNamespace(**c.get("text_config", c))


def draft_non_causal(vllm_dir, drafter):
    """use_non_causal of the drafter's layers: vLLM's own dflash_has_any_non_causal on its config.json.
    The module cannot be imported on a CPU (it pulls in compiled ops), so the function, the helper it
    calls (_dflash_layer_causal) and the constant that helper reads are taken from its source and run."""
    import ast
    import modelconfig
    path = os.path.join(vllm_dir, "vllm/model_executor/models/qwen3_dflash.py")
    tree = ast.parse(open(path).read())
    want = {"_SLIDING_ATTENTION", "_dflash_layer_causal", "dflash_has_any_non_causal"}
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in want) or
            (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in want for t in n.targets))]
    if len(keep) != len(want):
        raise SystemExit("qwen3_dflash.py no longer defines %s at top level" % ", ".join(sorted(want)))
    for f in keep:
        if isinstance(f, ast.FunctionDef):
            for a in f.args.args:
                a.annotation = None  # the annotations name types the namespace does not hold
            f.returns = None
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), ns)
    c = json.loads(modelconfig.config_bytes(drafter, os.path.join(CATALOG, drafter)))
    return ns["dflash_has_any_non_causal"](types.SimpleNamespace(**c))


def resolve_once(v, model, cap, kv_dtype, facts, tp=1, spec=None):
    """vLLM's block size for one model on one capability under one setting of the facts, or
    (None, reason) when vLLM finds no valid backend for a layer. spec is None, or the drafter run with the
    target: (drafter, stated draft backend or None, adaptive verification, use_non_causal)."""
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm.utils.import_utils import resolve_obj_by_qualname

    v.stubs.FACTS.update(facts)
    v.Sim.cap = cap
    vc = v.VllmConfig()
    # Each layer is built with the per-rank head counts (gpt_oss.py:178-190 num_local_attention_heads,
    # mla_attention.py:523-530 num_local_heads); a KV head is replicated when tp exceeds them.
    def per_rank(L, **kw):
        return dict(L, num_heads=max(1, L["num_heads"] // tp), num_kv_heads=max(1, L["num_kv_heads"] // tp), **kw)
    adaptive = bool(spec and spec[2])
    layers = [per_rank(L, adaptive=adaptive) for L in LAYERS[model]]
    if spec:
        layers += [per_rank(L, adaptive=adaptive, non_causal=spec[3], backend=spec[1]) for L in DRAFTERS[spec[0]]["layers"]]
    # What the layer's backend consults from the config (flashinfer.py:544-552): the head counts.
    vc.model_config = types.SimpleNamespace(
        get_num_attention_heads=lambda pc: layers[0]["num_heads"],
        get_num_kv_heads=lambda pc: layers[0]["num_kv_heads"],
        get_head_size=lambda: layers[0]["head_size"],
        hf_text_config=hf_text_config(model),
        is_mm_prefix_lm=MM_PREFIX_LM.get(model, False), rswa_window=None, is_diffusion=False, is_hybrid=False,
    )
    # The KV dtype backends test in their validity checks (fa_utils.py:_fa4_hd256_fallback_reason).
    vc.cache_config.cache_dtype = kv_dtype
    # Phase 1 runs only when block_size is not user-specified (interface.py:775-799).
    backends = []
    names = []
    with v.set_current_vllm_config(vc):
        for L in layers:
            cfg = AttentionSelectorConfig(
                head_size=L["head_size"], dtype=v.torch.bfloat16, kv_cache_dtype=kv_dtype, block_size=None,
                use_mla=L.get("use_mla", False), has_sink=L.get("has_sink", False),
                use_sparse=L.get("use_sparse", False), has_sliding_window=L.get("has_sliding_window", False),
                use_non_causal=L.get("non_causal", False), use_adaptive_verification=L["adaptive"])
            if L.get("backend"):
                # A stated backend: vLLM's own check of it alone (platforms/cuda.py:471-488).
                try:
                    cls = resolve_obj_by_qualname(v.Sim.get_attn_backend_cls(
                        AttentionBackendEnum[L["backend"]], cfg, num_heads=L["num_heads"]))
                except ValueError as e:
                    return None, f"the stated draft backend is refused ({e})"
                name = cls.get_name()
            else:
                valid, invalid = v.Sim.get_valid_backends(v.DeviceCapability(*cap), cfg, num_heads=L["num_heads"])
                if not valid:
                    reasons = {k.name: r[1] for k, r in invalid.items()}
                    return None, f"no valid backend for a layer ({reasons})"
                sel = min(valid, key=lambda c: c.priority)
                cls, name = sel.backend_class, sel.backend.name
            if cls not in backends:
                backends.append(cls)
                names.append(name)
        size = v.Sim._preferred_block_size_for_backends(backends, v.default_block_size, vc)
    return (size, "/".join(names)), None


def run(vllm_dir):
    v = load_vllm(vllm_dir)
    fact_names = sorted(v.stubs.FACTS)
    rows = []
    caps = sorted(set(COMPUTE_CAPABILITY.values()))
    for model, cap, kv in itertools.product(sorted(LAYERS), caps, KV_DTYPES):
        rows.append(combination(v, fact_names, model, cap, kv))
    for drafter in sorted(DRAFTERS):
        d = DRAFTERS[drafter]
        non_causal = draft_non_causal(vllm_dir, drafter)
        for model, cap, kv, backend, adaptive in itertools.product(
                d["targets"], caps, KV_DTYPES, DRAFT_BACKENDS, [False, True]):
            rows.append(combination(v, fact_names, model, cap, kv, (drafter, backend, adaptive, non_causal)))
    rows.extend(dsv4_rows(v, fact_names, caps, vllm_dir))
    return v, fact_names, rows


def combination(v, fact_names, model, cap, kv, spec=None):
    """The row for one model (with its drafter when spec is given), capability and KV dtype."""
    gpu = "/".join(sorted(g for g, c in COMPUTE_CAPABILITY.items() if c == cap))
    results = {}
    for vals in itertools.product([False, True], repeat=len(fact_names)):
        facts = dict(zip(fact_names, vals))
        # The size must also be the same at every tensor-parallel width; a width that
        # changes it makes the combination depend on tp, and it is refused.
        per_tp = {tp: resolve_once(v, model, cap, kv, facts, tp, spec) for tp in TP_WIDTHS}
        outs = {tp: r[0] for tp, r in per_tp.items()}
        if any(o is None for o in outs.values()):
            results[tuple(vals)] = next((None, r[1]) for r in per_tp.values() if r[1])
        elif len({o[0] for o in outs.values()}) > 1:
            results[tuple(vals)] = (None, "the size depends on the tensor-parallel width: " +
                                    ", ".join(f"tp{t}={o[0]}" for t, o in sorted(outs.items())))
        else:
            results[tuple(vals)] = (outs[TP_WIDTHS[0]], None)
    # The settings that agree with what is assumed for this capability; all 16 when nothing is.
    assumed = ASSUMED_FACTS.get(cap, {})

    def agrees(vals):
        return all(dict(zip(fact_names, vals))[f] == want for f, (want, _) in assumed.items())

    kept = {k: r for k, r in results.items() if agrees(k)}
    sizes = {r[0][0] if r[0] else None for r in kept.values()}
    backends = sorted({r[0][1] for r in kept.values() if r[0]})
    # A combination rests on an assumption when the size differs over all 16 settings.
    every = {r[0][0] if r[0] else None for r in results.values()}
    assumed_facts = {f: ev for f, (_, ev) in assumed.items()} if len(sizes) == 1 and None not in sizes and len(every) > 1 else {}
    if None in sizes:
        first_err = next(r[1] for r in kept.values() if r[1])
        status, size = "refused", None
        note = first_err
    elif len(sizes) == 1:
        status, size, note = "resolved", sizes.pop(), ("the same under every setting of " + ", ".join(fact_names) +
                                                 (" that agrees with " + ", ".join(f"{f}={int(w)}" for f, (w, _) in sorted(assumed.items()))
                                                  if assumed_facts else "") +
                                                 " and at every tensor-parallel width in " + str(TP_WIDTHS) + " (valid up to tp %d only)" % max(TP_WIDTHS))
    else:
        status, size = "refused", None
        differs = []
        for i, f in enumerate(fact_names):
            for vals in itertools.product([False, True], repeat=len(fact_names)):
                if vals[i]:
                    continue
                other = list(vals)
                other[i] = True
                if not (agrees(vals) and agrees(other)):
                    continue
                a, b = results[tuple(vals)][0], results[tuple(other)][0]
                if a and b and a[0] != b[0]:
                    differs.append(f)
                    break
        note = "depends on " + ", ".join(sorted(set(differs)) or fact_names)
    row = dict(model=model, gpu=gpu, capability=f"{cap[0]}.{cap[1]}", kv_cache_dtype=kv, status=status,
               path="selector", block_size=size, backends=backends,
               assumed_facts=assumed_facts,
               by_facts={",".join(f"{n}={int(x)}" for n, x in zip(fact_names, k)): (r[0][0] if r[0] else None)
                         for k, r in results.items()},
               note=note)
    if spec:
        row["speculative"] = dict(method=DRAFTERS[spec[0]]["method"], draft_model=spec[0],
                                  attention_backend=spec[1], adaptive_verification=spec[2])
    return row


def declared_sizes(path, cls):
    """The kernel block sizes a backend class declares, read from its source: its own
    get_supported_kernel_block_sizes, else the nearest base class in the same file that has one.
    The modules cannot be imported on a CPU (the package pulls in compiled ops), so the declared
    list is read as a literal: ints, and MultipleOf(n)."""
    import ast
    from vllm.v1.attention.backend import MultipleOf
    tree = ast.parse(open(path).read())
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    name = cls
    while name in classes:
        for f in classes[name].body:
            if isinstance(f, ast.FunctionDef) and f.name == "get_supported_kernel_block_sizes":
                ret = f.body[-1].value
                if not isinstance(ret, ast.List):
                    raise SystemExit("%s.get_supported_kernel_block_sizes is not a list literal (%s)" % (cls, ast.dump(ret)))
                out = []
                for e in ret.elts:
                    if isinstance(e, ast.Constant):
                        out.append(e.value)
                    elif isinstance(e, ast.Call) and getattr(e.func, "id", "") == "MultipleOf":
                        out.append(MultipleOf(ast.literal_eval(e.args[0])))
                    else:
                        raise SystemExit("%s declares a size the oracle does not read: %s" % (cls, ast.dump(e)))
                return out
        bases = classes[name].bases
        name = bases[0].id if bases and isinstance(bases[0], ast.Name) else None
    raise SystemExit("no get_supported_kernel_block_sizes for %s in %s" % (cls, path))


def dsv4_backend_classes(vllm_dir):
    """The backend classes a DeepSeek-V4 model's layers hand the platform: vLLM's own AttentionBackend
    (its supports_block_size and get_preferred_block_size) with the sizes each declares in its source.
    The FlashInfer sparse class declares the same sizes as the FlashMLA one beside it; both are read."""
    from vllm.v1.attention.backend import AttentionBackend
    root = os.path.join(vllm_dir, "vllm")
    files = {
        "DeepseekV4FlashMLABackend": os.path.join(root, "models/deepseek_v4/sparse_mla.py"),
        "DeepseekV4FlashInferMLASparseBackend": os.path.join(root, "models/deepseek_v4/nvidia/flashinfer_sparse.py"),
        "DeepseekSparseSWABackend": os.path.join(root, "v1/attention/backends/mla/sparse_swa.py"),
        "CompressorBackend": os.path.join(root, "models/deepseek_v4/compressor.py"),
        "DeepseekV4IndexerBackend": os.path.join(root, "v1/attention/backends/mla/indexer.py"),
    }
    sizes = {c: declared_sizes(f, c) for c, f in files.items()}
    if sizes["DeepseekV4FlashInferMLASparseBackend"] != sizes["DeepseekV4FlashMLABackend"]:
        raise SystemExit("the FlashInfer sparse backend declares %r, not the FlashMLA backend's %r: the DeepSeek-V4 rows "
                         "no longer stand for both" % (sizes["DeepseekV4FlashInferMLASparseBackend"], sizes["DeepseekV4FlashMLABackend"]))
    out = []
    for c in ("DeepseekV4FlashMLABackend", "DeepseekSparseSWABackend", "CompressorBackend", "DeepseekV4IndexerBackend"):
        def make(c=c):
            decl = sizes[c]
            return type(c, (AttentionBackend,), dict(
                get_name=staticmethod(lambda c=c: c),
                get_supported_kernel_block_sizes=staticmethod(lambda kv_cache_spec=None, decl=decl: list(decl))))
        out.append(make())
    return out


def dsv4_rows(v, fact_names, caps, vllm_dir):
    from vllm.config import VllmConfig
    backends = dsv4_backend_classes(vllm_dir)
    rows = []
    for model, cap, kv in itertools.product(sorted(DSV4_MODELS), caps, KV_DTYPES):
        gpu = "/".join(sorted(g for g, c in COMPUTE_CAPABILITY.items() if c == cap))
        by = {",".join(f"{n}=0" if not x else f"{n}=1" for n, x in zip(fact_names, vals)): None
              for vals in itertools.product([False, True], repeat=len(fact_names))}
        if cap[0] not in (9, 10):
            rows.append(dict(model=model, gpu=gpu, capability=f"{cap[0]}.{cap[1]}", kv_cache_dtype=kv, status="refused",
                             path="layer_backends", block_size=None, backends=[], assumed_facts={}, by_facts=by,
                             note="DeepSeek-V4's sparse MLA backend takes compute capability major 9 or 10 only (sparse_mla.py:95-96)"))
            continue
        vc = VllmConfig()
        with v.set_current_vllm_config(vc):
            size = v.Sim._preferred_block_size_for_backends(backends, v.default_block_size, vc)
        rows.append(dict(model=model, gpu=gpu, capability=f"{cap[0]}.{cap[1]}", kv_cache_dtype=kv, status="resolved",
                         path="layer_backends", block_size=size, backends=sorted(b.get_name() for b in backends),
                         assumed_facts={}, by_facts={k: size for k in by},
                         note="the smallest size the DeepSeek-V4 layers' backends all accept (%s); it does not depend on the "
                              "facts or the KV dtype, and holds at every tensor-parallel width" % ", ".join(b.__name__ for b in backends)))
    return rows


def render_table(v, fact_names, rows):
    out = []
    out.append(f"# Block-size resolution oracle: vLLM {v.commit}, CacheConfig.DEFAULT_BLOCK_SIZE {v.default_block_size}")
    out.append("#")
    out.append("# Runs vLLM's own CudaPlatform.get_valid_backends and _preferred_block_size_for_backends on a CPU.")
    out.append("# Facts the CPU cannot discover. Each combination is run under every setting of them; it resolves")
    out.append("# only if the size is the same under all:")
    for f in fact_names:
        out.append(f"#   {f}: {v.stubs.FACT_DOC[f]}")
    out.append("# Assumed facts. A combination whose size depends on one is resolved over the settings that agree with it,")
    out.append("# and its assumed_facts (JSON) and its Source say so; the columns below still show all 16 settings.")
    for cap, facts in sorted(ASSUMED_FACTS.items()):
        for f, (want, ev) in sorted(facts.items()):
            out.append(f"#   compute capability {cap[0]}.{cap[1]}: {f}={int(want)}: {ev}")
    out.append("# Platform replacements (design FID-1). None decides a block size:")
    for what, why in v.stubs.REPLACEMENTS:
        out.append(f"#   {what}: {why}")
    out.append("# Tensor parallelism: every combination is run at tp in " + str(TP_WIDTHS) + " and resolves only if the size")
    out.append("# is the same at all of them. The table is valid for tp up to %d; a wider pool is refused (core/vllm.MaxBlockSizeTP)." % max(TP_WIDTHS))
    out.append("# Not resolved, whatever the GPU and dtype:")
    for m, why in sorted(NOT_RESOLVED.items()):
        out.append(f"#   {m}: {why}")
    out.append("#")
    hdr = ["model", "gpu", "cc", "kv_dtype", "backend(s)", "status", "size"] + [
        "[" + ",".join(f"{n}={int(x)}" for n, x in zip(fact_names, k)) + "]" for k in itertools.product([False, True], repeat=len(fact_names))]
    out.append("\t".join(hdr))
    for r in rows:
        sizes = [str(r["by_facts"][",".join(f"{n}={int(x)}" for n, x in zip(fact_names, k))]) for k in itertools.product([False, True], repeat=len(fact_names))]
        out.append("\t".join([row_name(r), r["gpu"], r["capability"], r["kv_cache_dtype"], "/".join(r["backends"]) or "-",
                              r["status"], str(r["block_size"]) if r["block_size"] else "-"] + sizes))
    for r in rows:
        if r["status"] == "refused":
            out.append(f"# refused: {row_name(r)} {r['gpu']} {r['kv_cache_dtype']}: {r['note']}")
    return "\n".join(out) + "\n"


def row_name(r):
    """The model column: the target, and for a speculative row its drafter, draft backend and verification."""
    s = r.get("speculative")
    if not s:
        return r["model"]
    return "%s+%s:%s[%s,%s]" % (r["model"], s["method"], s["draft_model"], s["attention_backend"] or "auto",
                                "adaptive" if s["adaptive_verification"] else "fixed")


def as_json(v, fact_names, rows):
    return json.dumps({
        "vllm": v.commit,
        "default_block_size": v.default_block_size,
        "facts": {f: v.stubs.FACT_DOC[f] for f in fact_names},
        "replacements": [{"what": a, "why": b} for a, b in v.stubs.REPLACEMENTS],
        "assumptions": {f"{cap[0]}.{cap[1]}": {f: {"value": want, "evidence": ev} for f, (want, ev) in facts.items()}
                        for cap, facts in ASSUMED_FACTS.items()},
        "not_resolved": NOT_RESOLVED,
        # Model-level facts the rows were run with (MM_PREFIX_LM): a pool that changes one is refused.
        "model_flags": {m: {"is_mm_prefix_lm": True} for m in sorted(MM_PREFIX_LM) if MM_PREFIX_LM[m]},
        # A speculative row also names its drafter (speculative); other rows carry no such key.
        "combinations": [{k: r[k] for k in ("model", "gpu", "capability", "kv_cache_dtype", "status", "path", "block_size", "backends", "assumed_facts", "by_facts", "note", "speculative") if k in r} for r in rows],
    }, indent=1, sort_keys=True) + "\n"


def main(argv):
    if len(argv) < 3 or argv[2] not in ("table", "json", "check"):
        print(__doc__)
        return 2
    v, fact_names, rows = run(argv[1])
    if argv[2] == "table":
        sys.stdout.write(render_table(v, fact_names, rows))
    elif argv[2] == "json":
        sys.stdout.write(as_json(v, fact_names, rows))
    else:
        for path, want in [(argv[3], as_json(v, fact_names, rows))] + (
                [(argv[4], render_table(v, fact_names, rows))] if len(argv) > 4 else []):
            got = gzip.decompress(open(path, "rb").read()).decode() if path.endswith(".gz") else open(path).read()
            if want != got:
                print(f"{path} differs from what the oracle prints; regenerate it")
                return 1
            print(f"{path}: current")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
