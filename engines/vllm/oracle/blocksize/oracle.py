# Original to blis-vllm.
"""Block-size oracle: what the vLLM checkout it is given resolves block_size to when a deployment states none.

The checkout is the commit internal/upstream pins (core/vllm/blocksize_table.json.gz) or, for the as-recorded
table the committed run evidence is compared with, the release it was recorded against
(core/vllm/blocksize_table_recorded.json.gz, v0.33.0 4ba787ec9959e566d3b587a796dff07673324da5). The table records
the checkout's commit. Line numbers below are the pin's, 3b3ffc977c2acdaebfd3b02ac61ad88584266408, except
in the strings the table records (NOT_RESOLVED and the DeepSeek-V4 note), which change only with the table.

For each catalog model of an architecture with a rule (ARCHITECTURES), this builds the inputs each attention
layer hands vLLM's selector (by that rule over its config.json) and the model's attention shape: those layers,
is_mm_prefix_lm and, for a latent model, the text-config fields the latent backends read (model_shape). The
table's rows are keyed by the shape, not the model, and each distinct shape is run once: the run reads nothing
of a model but its shape, so every model of that shape is answered by the row, and a new model of a known
shape needs no new row (core/vllm/blocksize.go; check-shapes holds Go's shape of each model to this one). For
each shape, GPU compute capability and KV dtype it runs vLLM's own selection and block-size code on a CPU:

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
    python3 -I oracle/blocksize/oracle.py <vllm checkout> check-shapes <go_shapes.json>
                                                                  fail unless the shape Go derives from each catalog
                                                                  model's graph (core/kernelmodel
                                                                  TestBlockSizeShapesOfTheCatalog) is the one this
                                                                  derives from its config.json
"""
import gzip
import itertools
import json
import os
import re
import subprocess
import sys
import types
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# A layer of a model: what get_attn_backend receives (v1/attention/selector.py:111-123).
#   head_size, num_heads, has_sink, has_sliding_window, use_mla, use_sparse
# The layers are not written per model: each model's come from the rule for its architecture (ARCHITECTURES),
# applied to its config.json (the catalog's, or for a derived-only model the file fetched at the revision its
# model.yaml pins and checked against the SHA-256 it records, modelconfig.py). Each rule restates what vLLM's model
# code for that architecture hands Attention, cited once at the pin (file:line@3b3ffc97). A model of a new
# architecture needs a rule; a model of a known one needs nothing (models()). The one quantization-dependent
# line on this path is Attention's checkpoint KV dtype (layers/attention/attention.py:308-311), which the base
# quantization config answers None for (quantization/base_config.py:273-275); the table runs every KV dtype name.
#
# Shared by every non-MLA rule: a layer's window is the per_layer_sliding_window its model code passes, else
# CacheConfig.sliding_window (layers/attention/attention.py:293-301@3b3ffc97), which EngineArgs sets to the text
# config's sliding_window only when the config has no layer_types or every layer is sliding_attention
# (engine/arg_utils.py:2341-2347@3b3ffc97); has_sliding_window is whether that window is set (attention.py:393), and
# has_sink whether the layer passes sinks (attention.py:373).


def _text(c):
    """The text config vLLM's language model is built from: text_config when the config nests one."""
    return c.get("text_config", c)


def _model_window(t):
    """CacheConfig.sliding_window (engine/arg_utils.py:2341-2347@3b3ffc97)."""
    lt = t.get("layer_types")
    return t.get("sliding_window") if lt is None or all(x == "sliding_attention" for x in lt) else None


def _layer(t, head_size, num_heads, num_kv_heads, per_layer_window, has_sink):
    window = per_layer_window if per_layer_window is not None else _model_window(t)
    return dict(head_size=head_size, num_heads=num_heads, num_kv_heads=num_kv_heads, has_sink=has_sink,
                has_sliding_window=window is not None)


def _is_sliding(t, i):
    lt = t.get("layer_types")
    return lt is not None and lt[i] == "sliding_attention"


def _gpt_oss(c):
    # vllm/model_executor/models/gpt_oss.py:111, :136, :180-191@3b3ffc97: head_dim from the config, sinks on every
    # layer (make_attention_sink), and the config's sliding_window on the even layers only (layer_idx % 2 == 0).
    t = _text(c)
    return [_layer(t, t["head_dim"], t["num_attention_heads"], t["num_key_value_heads"],
                   t.get("sliding_window") if i % 2 == 0 else None, True) for i in range(t["num_hidden_layers"])]


def _minimax_m2(c):
    # vllm/model_executor/models/minimax_m2.py:170, :204-213, :270-282@3b3ffc97: head_dim = config.head_dim or
    # hidden_size // heads; per_layer_sliding_window is attn_window_size, which the decoder layer never passes; no sinks.
    t = _text(c)
    hd = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
    return [_layer(t, hd, t["num_attention_heads"], t["num_key_value_heads"], None, False)
            for _ in range(t["num_hidden_layers"])]


def _transformers_backend(c):
    # LlamaForCausalLM is served by the Transformers backend at the pin (model_executor/models/registry.py:820@3b3ffc97,
    # TransformersForCausalLM). Its Attention per layer (model_executor/models/transformers/base.py:820-910@3b3ffc97):
    # head_size from the arch config (transformers_utils/model_arch_config_convertor.py:96-122@3b3ffc97: head_dim when
    # set and positive, else hidden_size // num_attention_heads), the config's sliding_window on a layer_types
    # "sliding_attention" layer, and sinks only when the attention module has them (a Llama attention has none). A
    # config with kv_lora_rank (MLA) or hidden_size_per_head takes another branch there, which no rule here covers.
    t = _text(c)
    if t.get("kv_lora_rank") is not None or t.get("hidden_size_per_head") is not None:
        raise SystemExit("the Transformers-backend rule does not cover a config with kv_lora_rank or hidden_size_per_head")
    hd = t.get("head_dim")
    hd = hd if hd is not None and hd > 0 else t["hidden_size"] // t["num_attention_heads"]
    kv = t.get("num_key_value_heads", t["num_attention_heads"])
    return [_layer(t, hd, t["num_attention_heads"], kv, t.get("sliding_window") if _is_sliding(t, i) else None, False)
            for i in range(t["num_hidden_layers"])]


def _granite(c):
    # vllm/model_executor/models/granite.py:80-110, :180-183, :206-234, :267-273@3b3ffc97: head_dim = config.head_dim,
    # else hidden_size // heads; KV heads num_key_value_heads (default the head count); granite_layer_attn_params gives
    # the sliding_window on a layer_types "sliding_attention" layer, and sinks per attention_sinks, defaulting to
    # whether the config has layer_types. Granite4VisionForConditionalGeneration's language model is this model on
    # text_config (granite4_vision.py:298, :532-535@3b3ffc97); its SigLIP tower reads no KV cache.
    t = _text(c)
    hd = t.get("head_dim")
    hd = hd if hd is not None else t["hidden_size"] // t["num_attention_heads"]
    kv = t.get("num_key_value_heads", t["num_attention_heads"])
    sink = t.get("attention_sinks", t.get("layer_types") is not None)
    return [_layer(t, hd, t["num_attention_heads"], kv, t.get("sliding_window") if _is_sliding(t, i) else None, sink)
            for i in range(t["num_hidden_layers"])]


def _deepseek_mla(c):
    # vllm/model_executor/models/deepseek_v2.py:1215-1256@3b3ffc97 builds DeepseekV2MLAAttention with
    # num_heads=config.num_attention_heads, whose MLAAttention (layers/attention/mla_attention.py:506, :513,
    # :545-553@3b3ffc97) has head_size kv_lora_rank + qk_rope_head_dim and one KV head, and calls get_attn_backend with
    # use_mla=True. KimiK25ForConditionalGeneration builds DeepseekV2ForCausalLM on text_config (kimi_k25.py:381-387).
    # A config with index_topk is the sparse (V3.2) path (deepseek_v2.py:1077, is_sparse) and one with a
    # sliding_window passes a window; neither is modelled here.
    t = _text(c)
    if "index_topk" in t or t.get("sliding_window") is not None:
        raise SystemExit("the DeepSeek MLA rule covers dense MLA without a window only")
    if t.get("model_type") == "deepseek" or not (t.get("qk_nope_head_dim") or t.get("qk_rope_head_dim")):
        raise SystemExit("the config is not MLA (deepseek_v2.py:1220-1222 use_mha)")
    return [dict(head_size=t["kv_lora_rank"] + t["qk_rope_head_dim"], num_heads=t["num_attention_heads"], num_kv_heads=1,
                 use_mla=True)]


def _gemma4(c):
    # vllm/model_executor/models/gemma4.py:492-499, :543, :593-611, :707-717@3b3ffc97: each layer is built with its
    # per_layer_config head_dim and num_key_value_heads, the config's sliding_window on a "sliding_attention" layer,
    # and no sinks. per_layer_config is the Transformers config's (not in vLLM's tree): the sliding layers take
    # head_dim and num_key_value_heads, the full layers global_head_dim and num_global_key_value_heads, so a config
    # without the global fields is refused rather than guessed. Both layer kinds join the block pool.
    t = _text(c)
    if t.get("global_head_dim") is None or t.get("num_global_key_value_heads") is None:
        raise SystemExit("the Gemma-4 rule needs global_head_dim and num_global_key_value_heads in the config")
    out = []
    for i in range(t["num_hidden_layers"]):
        s = _is_sliding(t, i)
        hd, kv = (t["head_dim"], t["num_key_value_heads"]) if s else (t["global_head_dim"], t["num_global_key_value_heads"])
        out.append(_layer(t, hd, t["num_attention_heads"], kv, t["sliding_window"] if s else None, False))
    return out


def _beam(c):
    # vllm/models/beam/nvidia/attention.py:58-67, :119, :133-144@3b3ffc97: BeamAttention builds Attention(num_heads,
    # head_dim = config.head_dim or hidden_size // heads, num_kv_heads, per_layer_sliding_window=config.sliding_window
    # on a layer_types "sliding_attention" layer and None on the others), with no sinks (model.py:94 on every layer).
    t = _text(c)
    hd = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
    return [_layer(t, hd, t["num_attention_heads"], t["num_key_value_heads"],
                   t["sliding_window"] if _is_sliding(t, i) else None, False) for i in range(t["num_hidden_layers"])]


def _beam_dflash2(c):
    # vllm/models/beam/nvidia/dflash2.py:66-74, :79-81, :103-111@3b3ffc97: Attention(num_heads, config.head_dim,
    # num_kv_heads, per_layer_sliding_window=config.sliding_window) on every layer, with no sinks; :79-81 asserts each
    # layer is sliding_attention and config.is_causal is false.
    t = _text(c)
    return [_layer(t, t["head_dim"], t["num_attention_heads"], t["num_key_value_heads"], t["sliding_window"], False)
            for _ in range(t["num_hidden_layers"])]


def _laguna(c):
    # vllm/model_executor/models/laguna.py:291, :300-306, :355-359, :411-421, :480-497@3b3ffc97: LagunaDecoderLayer
    # builds LagunaAttention with the layer's head count from num_attention_heads_per_layer (else
    # num_attention_heads), head_dim = config.head_dim or hidden_size // heads, the config's sliding_window on a
    # layer_types "sliding_attention" layer, and sinks on a sliding layer only when swa_attention_sink_enabled.
    # DFlashLagunaForCausalLM builds a LagunaDecoderLayer per draft layer on the draft config
    # (laguna_dflash.py:105-121@3b3ffc97), and _get_dflash_layer_types (:44-60) requires one layer type for all.
    t = _text(c)
    per = t.get("num_attention_heads_per_layer")
    out = []
    for i in range(t["num_hidden_layers"]):
        nh = per[i] if per is not None else t["num_attention_heads"]
        hd = t.get("head_dim") or t["hidden_size"] // nh
        s = _is_sliding(t, i)
        out.append(_layer(t, hd, nh, t["num_key_value_heads"], t["sliding_window"] if s else None,
                          bool(s and t.get("swa_attention_sink_enabled", False))))
    return out


def _qwen3_moe(c):
    # vllm/model_executor/models/qwen3_moe.py:280, :310-318, :360-372@3b3ffc97: Attention(num_heads, head_dim =
    # config.head_dim or hidden_size // heads, num_kv_heads) with no per_layer_sliding_window and no sinks.
    t = _text(c)
    hd = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
    return [_layer(t, hd, t["num_attention_heads"], t["num_key_value_heads"], None, False)
            for _ in range(t["num_hidden_layers"])]


def _gemma4_mm_prefix(c):
    # Gemma4ModelArchConfigConvertor.is_mm_prefix_lm (transformers_utils/model_arch_config_convertor.py:819-825@3b3ffc97):
    # the text config's use_bidirectional_attention is "vision".
    return _text(c).get("use_bidirectional_attention") == "vision"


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
LAYER_BACKENDS = "layer_backends"

# architectures[0] of a config.json -> (rule, is_mm_prefix_lm), or LAYER_BACKENDS for the DeepSeek-V4 path. The rule
# returns every layer's selector inputs; is_mm_prefix_lm is the model-level fact the selection reads
# (ModelConfig.is_mm_prefix_lm, config/model.py:1918-1922), None where the architecture's convertor answers False.
ARCHITECTURES = {
    "GptOssForCausalLM": (_gpt_oss, None),
    "MiniMaxM2ForCausalLM": (_minimax_m2, None),
    "LlamaForCausalLM": (_transformers_backend, None),
    "GraniteForCausalLM": (_granite, None),
    "Granite4VisionForConditionalGeneration": (_granite, None),
    "DeepseekV3ForCausalLM": (_deepseek_mla, None),
    "KimiK25ForConditionalGeneration": (_deepseek_mla, None),
    "Gemma4ForConditionalGeneration": (_gemma4, _gemma4_mm_prefix),
    "BeamForCausalLM": (_beam, None),
    "DFlash2BeamDraftModel": (_beam_dflash2, None),
    "LagunaForCausalLM": (_laguna, None),
    "DFlashLagunaForCausalLM": (_laguna, None),
    "Qwen3MoeForCausalLM": (_qwen3_moe, None),
    "DeepseekV4ForCausalLM": LAYER_BACKENDS,
}

# Drafters whose layers join the selection with their targets'. vLLM sizes the blocks after it loads the target
# and the drafter (uniproc_executor.py:71-72, multiproc_executor.py:889-890), from every attention layer's
# backend (Platform._find_non_ssm_backends, platforms/interface.py:708-726). A row is run for each target shape,
# each drafter's shape (its layers and use_non_causal), each stated draft attention backend (None is unstated) and
# adaptive verification off and on. The drafters are the catalog models of a DRAFTERS architecture that a model of
# models() lists under drafters: in its model.yaml, with the method DRAFTERS names; the drafter's layers come from
# its own config.json by its architecture's rule.
#
# load_dflash_model builds the drafter with attention_config.use_non_causal = dflash_has_any_non_causal(draft
# config) and attention_config.backend = speculative_config.attention_backend
# (v1/worker/gpu/spec_decode/dflash/utils.py:24-33); the oracle runs dflash_has_any_non_causal
# (model_executor/models/qwen3_dflash.py:88-107) on the drafter's config.json. The drafter keeps the target's
# model_config (model_loader/utils.py:84-104 builds the model under the draft VllmConfig), and the target's cache
# dtype unless speculative_config.kv_cache_dtype is stated (:33-40), which core/vllm refuses. Per-rank head counts
# are total // tp, as for the target. Under adaptive verification the selector sets use_adaptive_verification on
# every layer but a dspark_head one (v1/attention/selector.py:148-157), so on the target's layers and on the
# drafter's (set_model_tag "dflash_head", dflash/utils.py:44). A stated backend is checked alone and refused when
# invalid (CudaPlatform.get_attn_backend_cls, platforms/cuda.py:471-488); the oracle calls that method for it.
DRAFTERS = {
    "DFlashLagunaForCausalLM": "dflash",
    "DFlash2BeamDraftModel": "dflash",
}
# The draft attention backends run: unstated, and the one Beam's recipe states (speculative_config.attention_backend).
DRAFT_BACKENDS = [None, "FLASH_ATTN"]

# The model-level facts besides is_mm_prefix_lm (config/model.py:1918-1922, from
# transformers_utils/model_arch_config_convertor.py): is_mm_prefix_lm holds unless the deployment is
# configuration-disabled for multimodal inputs (ModelConfig._supports_multimodal_for_mm_prefix, config/model.py:1082-1107:
# language_model_only, or every modality's limit 0 without enable_mm_embeds). The table is for the default,
# multimodal on; core/vllm.ResolveBlockSize refuses a pool that states either. rswa_window is None unless the
# config states it (model_arch_config_convertor.py:395-399, ModelArchConfigConvertorBase.rswa_window): no model here does.


def _config(model):
    import modelconfig
    return json.loads(modelconfig.config_bytes(model, os.path.join(CATALOG, model)))


def _distinct(layers):
    """The distinct layer inputs, the sliding-window ones first, each kind in layer order. Only the set reaches
    the size (_preferred_block_size_for_backends); the order fixes the recorded backend names and which layer's
    head counts stand for the model (resolve_once)."""
    out = []
    for L in layers:
        if L not in out:
            out.append(L)
    return sorted(out, key=lambda L: not L.get("has_sliding_window", False))


def graph_architecture(model):
    """The architecture the catalog's graph.yaml records for the model (global.architecture), or None. It is read
    before the config.json, so a model of an architecture without a rule needs no fetch."""
    with open(os.path.join(CATALOG, model, "graph.yaml"), encoding="utf-8") as f:
        m = re.search(r"^  architecture: ([A-Za-z0-9_]+)$", f.read(), re.M)
    return m.group(1) if m else None


def models():
    """The catalog models the table is run for: every model whose graph records an architecture with a rule,
    the drafter architectures (DRAFTERS) aside."""
    out = []
    for m in sorted(os.listdir(CATALOG)):
        if os.path.isfile(os.path.join(CATALOG, m, "graph.yaml")):
            a = graph_architecture(m)
            if a in ARCHITECTURES and a not in DRAFTERS:
                out.append(m)
    return out


def model_rule(model):
    """(architecture, rule) for the model: its config.json's architectures[0], which must be the one its graph
    records, and the rule, (layers, mm_prefix) or LAYER_BACKENDS."""
    arch = (_config(model).get("architectures") or [None])[0]
    if arch not in ARCHITECTURES:
        raise SystemExit(f"{model}: no block-size rule for architecture {arch!r} (oracle/blocksize ARCHITECTURES)")
    if arch != graph_architecture(model):
        raise SystemExit(f"{model}: config.json states architecture {arch!r} and graph.yaml {graph_architecture(model)!r}")
    return arch, ARCHITECTURES[arch]


def _selector_layer(L):
    """One layer's selector inputs, every field stated (a latent layer has no sink and no window)."""
    return dict(head_size=int(L["head_size"]), num_heads=int(L["num_heads"]), num_kv_heads=int(L["num_kv_heads"]),
                has_sink=bool(L.get("has_sink", False)), has_sliding_window=bool(L.get("has_sliding_window", False)),
                use_mla=bool(L.get("use_mla", False)))


def model_layers(model):
    """The distinct selector inputs of the model's attention layers, by its architecture's rule."""
    _, rule = model_rule(model)
    if rule == LAYER_BACKENDS:
        raise SystemExit(f"{model} takes the layer-backends path, not the selector")
    return [_selector_layer(L) for L in _distinct(rule[0](_config(model)))]


# What the latent backends' validity checks read of the text config (mla/flashinfer_mla.py:240-248,
# mla/flashinfer_mla_sparse.py:165-188, mla/tokenspeed_mla.py:157-166): a latent model's shape states them, and the
# run hands the backends nothing else of the config (shape_text_config). The sparse backends also test for
# index_topk, which no latent model here states (_deepseek_mla refuses it).
MLA_DIMS = ("kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")


def model_shape(model):
    """The model's attention shape, the key of its rows: what the run reads of it. For a selector model, its
    distinct layers (model_layers), is_mm_prefix_lm when it holds, and for a latent model the MLA_DIMS of its text
    config; for a layer-backends model, its architecture. Besides MLA_DIMS the one text-config field a selected
    backend reads is attn_logit_softcapping (FlashInfer's _native_mm_prefix, flashinfer.py:146), which no rule
    models, so a config that sets it is refused."""
    arch, rule = model_rule(model)
    if rule == LAYER_BACKENDS:
        return {"layer_backends": arch}
    c = _config(model)
    t = _text(c)
    if t.get("attn_logit_softcapping"):
        raise SystemExit(f"{model}: its config sets attn_logit_softcapping, which the shape does not key on")
    shape = {"layers": model_layers(model)}
    if rule[1] and rule[1](c):
        shape["mm_prefix_lm"] = True
    if any(L["use_mla"] for L in shape["layers"]):
        if any(t.get(k) is None for k in MLA_DIMS):
            raise SystemExit(f"{model}: a latent model's config must state {', '.join(MLA_DIMS)}")
        shape["mla"] = {k: int(t[k]) for k in MLA_DIMS}
    return shape


def canonical(x):
    """A shape's identity: its JSON with sorted keys."""
    return json.dumps(x, sort_keys=True)


def derive():
    """What the table is run over, derived from the catalog: each model's shape, and the drafters with their
    method, layers and targets."""
    import modelconfig
    ms = models()
    shapes = {m: model_shape(m) for m in ms}
    drafters = {}
    for m in ms:
        for d in modelconfig.drafters(m, os.path.join(CATALOG, m)):
            if not os.path.isfile(os.path.join(CATALOG, d, "graph.yaml")) or graph_architecture(d) not in DRAFTERS:
                continue
            if d not in drafters:
                arch, _ = model_rule(d)
                drafters[d] = dict(method=DRAFTERS[arch], targets=[], layers=model_layers(d))
            drafters[d]["targets"].append(m)
    return types.SimpleNamespace(models=ms, shapes=shapes, drafters=drafters)


_DERIVED = None


def derived():
    global _DERIVED
    if _DERIVED is None:
        _DERIVED = derive()
    return _DERIVED

# Architectures not resolved, with the reason. A model of one of these keeps its block_size refused.
NOT_RESOLVED = {
    # vllm/models/minimax_m3/nvidia/model.py: the sparse-attention layers (MiniMaxM3SparseAttention,
    # :843) return their own MiniMaxM3SparseBackend from get_attn_backend (:1042), not the selector's;
    # the dense layers use Attention. Two backends share one block pool, and the sparse
    # backend's block size is 128 (common/sparse_attention.py:192-194). The oracle runs the
    # dense layers' selection only, so it cannot say which layers are sparse.
    "MiniMaxM3SparseForConditionalGeneration": "its sparse-attention layers pick MiniMaxM3SparseBackend directly "
                  "(vllm/models/minimax_m3/nvidia/model.py:1043), outside the selector",
    # DeepSeek-V4.1 (vllm/models/deepseek_v41) has its own backends (a 64- or 128-row indexer by
    # capability family, vllm/v1/attention/backends/mla/indexer.py:318-324, deepseek_v41/sparse_mla.py:116/:312); only DeepSeek-V4 is run (LAYER_BACKENDS).
    "DeepseekV41ForCausalLM": "DeepSeek-V4.1 layers use their own sparse MLA and indexer backends "
                           "(vllm/models/deepseek_v41), which the oracle does not run",
    "GlmMoeDsaForCausalLM": "its sparse MLA layers need the indexer backends' sizes (use_sparse); not modelled here",
    "HYV4FlashForConditionalGeneration": "its layers use Hy4-flash's own sparse MLA and IndexPool caches, whose block size is the lcm of "
                 "the cache's, the pool page and the window ring "
                 "(vllm/models/hy_v4_flash/common/indexpool_cache.py:140-141); not modeled here",
    "Qwen3_5MoeForConditionalGeneration": "a hybrid model: its block size is aligned to the recurrent page "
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


def shape_text_config(shape):
    """The text config the backends' supports_combination read (for example mla/flashinfer_mla.py:240-248,
    mla/tokenspeed_mla.py:157-166): the MLA_DIMS a latent shape states, and nothing else, so the row is a function
    of its shape alone. An attribute the shape does not state is absent, as it is in vLLM's PretrainedConfig."""
    return types.SimpleNamespace(**(shape.get("mla") or {}))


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


def resolve_once(v, shape, cap, kv_dtype, facts, tp=1, spec=None):
    """vLLM's block size for one shape on one capability under one setting of the facts, or
    (None, reason) when vLLM finds no valid backend for a layer. spec is None, or the drafter run with the
    target: (method, draft shape, stated draft backend or None, adaptive verification)."""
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
    adaptive = bool(spec and spec[3])
    layers = [per_rank(L, adaptive=adaptive) for L in shape["layers"]]
    if spec:
        layers += [per_rank(L, adaptive=adaptive, non_causal=spec[1]["non_causal"], backend=spec[2]) for L in spec[1]["layers"]]
    # What the layer's backend consults from the config (flashinfer.py:544-552): the head counts.
    vc.model_config = types.SimpleNamespace(
        get_num_attention_heads=lambda pc: layers[0]["num_heads"],
        get_num_kv_heads=lambda pc: layers[0]["num_kv_heads"],
        get_head_size=lambda: layers[0]["head_size"],
        hf_text_config=shape_text_config(shape),
        is_mm_prefix_lm=shape.get("mm_prefix_lm", False), rswa_window=None, is_diffusion=False, is_hybrid=False,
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
    d = derived()
    # Each distinct shape once: the run reads nothing of a model but its shape.
    selector = {canonical(s): s for s in d.shapes.values() if "layers" in s}
    for key, cap, kv in itertools.product(sorted(selector), caps, KV_DTYPES):
        rows.append(combination(v, fact_names, selector[key], cap, kv))
    specs = {}
    for drafter, dr in sorted(d.drafters.items()):
        ds = draft_shape(vllm_dir, drafter)
        for target in dr["targets"]:
            ts = d.shapes[target]
            if "layers" not in ts:
                raise SystemExit(f"{target} lists the drafter {drafter} but takes the layer-backends path")
            specs[canonical([ts, dr["method"], ds])] = (ts, dr["method"], ds)
    for key in sorted(specs):
        ts, method, ds = specs[key]
        for cap, kv, backend, adaptive in itertools.product(caps, KV_DTYPES, DRAFT_BACKENDS, [False, True]):
            rows.append(combination(v, fact_names, ts, cap, kv, (method, ds, backend, adaptive)))
    layer_backends = {canonical(s): s for s in d.shapes.values() if "layer_backends" in s}
    for key in sorted(layer_backends):
        rows.extend(dsv4_rows(v, fact_names, caps, vllm_dir, layer_backends[key]))
    return v, fact_names, rows


def draft_shape(vllm_dir, drafter):
    """The drafter's key in a speculative row: its layers, and use_non_causal as vLLM computes it."""
    return {"layers": model_layers(drafter), "non_causal": bool(draft_non_causal(vllm_dir, drafter))}


def combination(v, fact_names, shape, cap, kv, spec=None):
    """The row for one shape (with a drafter when spec is given), capability and KV dtype."""
    gpu = "/".join(sorted(g for g, c in COMPUTE_CAPABILITY.items() if c == cap))
    results = {}
    for vals in itertools.product([False, True], repeat=len(fact_names)):
        facts = dict(zip(fact_names, vals))
        # The size must also be the same at every tensor-parallel width; a width that
        # changes it makes the combination depend on tp, and it is refused.
        per_tp = {tp: resolve_once(v, shape, cap, kv, facts, tp, spec) for tp in TP_WIDTHS}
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
    row = dict(shape=shape, gpu=gpu, capability=f"{cap[0]}.{cap[1]}", kv_cache_dtype=kv, status=status,
               path="selector", block_size=size, backends=backends,
               assumed_facts=assumed_facts,
               by_facts={",".join(f"{n}={int(x)}" for n, x in zip(fact_names, k)): (r[0][0] if r[0] else None)
                         for k, r in results.items()},
               note=note)
    if spec:
        row["speculative"] = dict(method=spec[0], draft_shape=spec[1], attention_backend=spec[2],
                                  adaptive_verification=spec[3])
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


def dsv4_rows(v, fact_names, caps, vllm_dir, shape):
    from vllm.config import VllmConfig
    backends = dsv4_backend_classes(vllm_dir)
    rows = []
    for cap, kv in itertools.product(caps, KV_DTYPES):
        gpu = "/".join(sorted(g for g, c in COMPUTE_CAPABILITY.items() if c == cap))
        by = {",".join(f"{n}=0" if not x else f"{n}=1" for n, x in zip(fact_names, vals)): None
              for vals in itertools.product([False, True], repeat=len(fact_names))}
        if cap[0] not in (9, 10):
            rows.append(dict(shape=shape, gpu=gpu, capability=f"{cap[0]}.{cap[1]}", kv_cache_dtype=kv, status="refused",
                             path="layer_backends", block_size=None, backends=[], assumed_facts={}, by_facts=by,
                             note="DeepSeek-V4's sparse MLA backend takes compute capability major 9 or 10 only (sparse_mla.py:95-96)"))
            continue
        vc = VllmConfig()
        with v.set_current_vllm_config(vc):
            size = v.Sim._preferred_block_size_for_backends(backends, v.default_block_size, vc)
        rows.append(dict(shape=shape, gpu=gpu, capability=f"{cap[0]}.{cap[1]}", kv_cache_dtype=kv, status="resolved",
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
    out.append("# Rows are keyed by attention shape, the model column below: per layer h<head size>q<heads>k<KV heads>,")
    out.append("# +sink, +swa (a sliding window) and +mla (latent); then mm (is_mm_prefix_lm) and mla<kv_lora_rank>/<nope>/<rope>/<v>.")
    out.append("# Architectures with a rule: " + ", ".join(sorted(ARCHITECTURES)) + ".")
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


def layers_label(layers):
    return ",".join("h%dq%dk%d%s%s%s" % (L["head_size"], L["num_heads"], L["num_kv_heads"], "+sink" if L["has_sink"] else "",
                                       "+swa" if L["has_sliding_window"] else "", "+mla" if L["use_mla"] else "")
                    for L in layers)


def shape_label(shape):
    """A shape, readably: its layers, then mm and the MLA dims when stated; or its layer-backends architecture."""
    if "layer_backends" in shape:
        return "layer_backends:" + shape["layer_backends"]
    out = layers_label(shape["layers"])
    if shape.get("mm_prefix_lm"):
        out += "|mm"
    if shape.get("mla"):
        out += "|mla%d/%d/%d/%d" % tuple(shape["mla"][k] for k in MLA_DIMS)
    return out


def row_name(r):
    """The model column: the target shape, and for a speculative row its drafter's shape, draft backend and
    verification."""
    s = r.get("speculative")
    if not s:
        return shape_label(r["shape"])
    return "%s+%s:%s%s[%s,%s]" % (shape_label(r["shape"]), s["method"], layers_label(s["draft_shape"]["layers"]),
                                  "|noncausal" if s["draft_shape"]["non_causal"] else "",
                                  s["attention_backend"] or "auto", "adaptive" if s["adaptive_verification"] else "fixed")


def as_json(v, fact_names, rows):
    return json.dumps({
        "vllm": v.commit,
        "default_block_size": v.default_block_size,
        "facts": {f: v.stubs.FACT_DOC[f] for f in fact_names},
        "replacements": [{"what": a, "why": b} for a, b in v.stubs.REPLACEMENTS],
        "assumptions": {f"{cap[0]}.{cap[1]}": {f: {"value": want, "evidence": ev} for f, (want, ev) in facts.items()}
                        for cap, facts in ASSUMED_FACTS.items()},
        # Only a model of one of these reads a row (core/vllm readsRow).
        "architectures": sorted(ARCHITECTURES),
        "not_resolved": NOT_RESOLVED,
        # A speculative row also keys on its drafter (speculative); other rows carry no such key.
        "combinations": [{k: r[k] for k in ("shape", "gpu", "capability", "kv_cache_dtype", "status", "path", "block_size", "backends", "assumed_facts", "by_facts", "note", "speculative") if k in r} for r in rows],
    }, indent=1, sort_keys=True) + "\n"


def check_shapes(vllm_dir, path):
    """Fail unless Go's shape of each catalog model (from its graph) is the one model_shape derives from its
    config.json, for every model the table is run for and every drafter, and Go derives a shape for no other
    model of an architecture the table has rows for."""
    with open(path) as f:
        go = json.load(f)["models"]
    d = derived()
    bad = []
    for m in d.models:
        got = (go.get(m) or {}).get("shape")
        if got is None or canonical(got) != canonical(d.shapes[m]):
            bad.append(f"{m}: Go derives {canonical(got)}, the oracle {canonical(d.shapes[m])}")
    for m in sorted(d.drafters):
        want = draft_shape(vllm_dir, m)
        got = (go.get(m) or {}).get("draft_shape")
        if got is None or canonical(got) != canonical(want):
            bad.append(f"drafter {m}: Go derives {canonical(got)}, the oracle {canonical(want)}")
    for m, g in sorted(go.items()):
        a = g.get("architecture")
        if a in ARCHITECTURES and a not in DRAFTERS and m not in d.models:
            bad.append(f"{m}: Go reads it as {a}, which the oracle runs, but the oracle does not run it")
    for b in bad:
        print(b)
    if bad:
        return 1
    print(f"{path}: the shapes of {len(d.models)} models and {len(d.drafters)} drafters agree")
    return 0


def main(argv):
    if len(argv) < 3 or argv[2] not in ("table", "json", "check", "check-shapes"):
        print(__doc__)
        return 2
    if argv[2] == "check-shapes":
        return check_shapes(argv[1], argv[3])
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
