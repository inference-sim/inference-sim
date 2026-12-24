#!/usr/bin/env python3
"""Derive a BLIS ModelGraph from a vendor config.json.

    python3 scripts/derive_graph.py [ROOT] [--check] [--model NAME]

A ModelGraph expresses a model as a DAG of cost primitives, which is what a cost
model prices. The vendor config speaks one provider's dialect; this script performs
the translation once, mechanically, and writes the result beside the config with a
digest of the source. Committing the output rather than recomputing it means a reader
can inspect what a cost model will price, and the digest makes a drift between the
two detectable.

The translation is not a field rename. Three things make it a derivation:

  * A shape may not be stated. Depth is usually num_hidden_layers, but one shipped
    hybrid states no layer count at all: its depth is the length of a per-layer type
    vector. Head dimension is absent from nine of the committed configs because it is
    hidden_size over head count.
  * A node exists when it launches GPU work, not when a config field exists. An
    architecture-specific scalar that replaces a softmax scale rather than adding an
    operation contributes no node.
  * A collective node states what it moves and no condition: whether it runs depends on the
    parallelism a deployment chooses and on the engine, not on the model, so it is the engine's
    lowering to say (SUB-15).

With --check the script re-derives every graph and reports any that differs from what
is committed, without writing. That is the CI gate: a graph edited by hand, or a
config changed without re-deriving, fails.
"""

from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

DERIVER_VERSION = 1

# --- Dialect aliases ------------------------------------------------------------
# Each concept the graph needs, and the keys the committed configs use for it, in
# priority order. A concept absent from every alias is either derived (head
# dimension) or genuinely absent (a dense model has no expert count).
ALIASES: dict[str, tuple[str, ...]] = {
    "hidden_size": ("hidden_size", "d_model", "n_embd"),
    "num_layers": ("num_hidden_layers", "n_layer", "num_layers"),
    "num_q_heads": ("num_attention_heads", "n_head"),
    "num_kv_heads": ("num_key_value_heads", "num_kv_heads", "multi_query_group_num"),
    "head_dim": ("head_dim", "kv_channels"),
    "ffn_size": ("intermediate_size", "ffn_hidden_size"),
    "vocab_size": ("vocab_size",),
    "num_experts": ("num_local_experts", "n_routed_experts", "num_experts"),
    # top_k_experts is Gemma 4's spelling (vLLM passes it as top_k, gemma4.py:646-648).
    "top_k": ("num_experts_per_tok", "num_experts_per_token", "moe_topk", "top_k_experts"),
    "moe_ffn_size": ("moe_intermediate_size", "expert_intermediate_size", "expert_ffn_hidden_size"),
    "num_shared_experts": ("n_shared_experts", "num_shared_experts"),
    "shared_ffn_size": (
        "shared_expert_intermediate_size",
        "moe_shared_expert_intermediate_size",
    ),
    "sliding_window": ("sliding_window", "sliding_window_size"),
    "kv_lora_rank": ("kv_lora_rank",),
    "qk_rope_head_dim": ("qk_rope_head_dim",),
    "qk_nope_head_dim": ("qk_nope_head_dim",),
    "v_head_dim": ("v_head_dim",),
    "num_spec_tokens": ("num_nextn_predict_layers", "mtp_num_hidden_layers"),
    # routed_expert_hidden_size is Kimi's spelling of the same concept: its
    # KimiSparseMoeBlock projects hidden -> this width before routing, runs each expert
    # at K = this width, and projects back after (modeling_kimi_linear.py:776-832,
    # gated on `use_latent_moe = routed_expert_hidden_size is not None`). Reading only
    # the DeepSeek/Nemotron spelling left every Kimi expert priced at the full hidden
    # size, doubling its K.
    "moe_latent_size": ("moe_latent_size", "routed_expert_hidden_size"),
    "index_topk": ("index_topk",),
    "dtype": ("torch_dtype", "dtype"),
}

# Vendor dtype spellings to the graph's vocabulary. A format that changes only
# rounding is not a member: the graph records what changes a byte count or a rate.
DTYPES = {
    "bfloat16": "bf16",
    "bf16": "bf16",
    "float16": "fp16",
    "fp16": "fp16",
    "half": "fp16",
    "float32": "fp32",
    "fp32": "fp32",
    "float8_e4m3fn": "fp8",
    "fp8": "fp8",
    "nvfp4": "nvfp4",
    "mxfp4": "mxfp4",
    "int8": "int8",
}


class DeriveError(Exception):
    """A config this deriver cannot translate. Raised rather than guessed around: a
    graph derived from a misread config prices the wrong model, and a missing branch
    is a deriver gap to fix."""


def pick(cfg: dict[str, Any], concept: str) -> Any:
    """Return the first alias present for a concept, or None."""
    for key in ALIASES[concept]:
        if key in cfg and cfg[key] is not None:
            return cfg[key]
    return None


def require(cfg: dict[str, Any], concept: str, model: str) -> Any:
    val = pick(cfg, concept)
    if val is None:
        raise DeriveError(
            f"{model}: no key for {concept!r} among {ALIASES[concept]}; "
            f"the deriver needs a branch for this dialect"
        )
    return val


def require_key(cfg: dict[str, Any], key: str, model: str) -> Any:
    """Return a config key by its literal name, or raise.

    Distinct from `require`, which resolves a CONCEPT through the alias table. A field
    that only one family declares -- a GDN's head geometry, say -- has no cross-dialect
    concept to alias, so adding it to ALIASES would imply a generality it does not have.
    Reading it by name keeps the alias table a statement about shared concepts.
    """
    val = cfg.get(key)
    if val is None:
        raise DeriveError(
            f"{model}: config declares no {key!r}, which this architecture needs"
        )
    return val


def text_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Return the sub-object holding the language-model shapes.

    A multimodal config nests them under text_config beside a vision or audio tower.
    The graph prices the decoder, and records that it does so."""
    return raw.get("text_config", raw)


def raw_quant(cfg: dict[str, Any], model: str) -> dict[str, Any]:
    """The quantization block as seen from a config slice, or an empty mapping."""
    quant = cfg.get("quantization_config") or {}
    return quant if isinstance(quant, dict) else {}


# A role's dtype class, for a checkpoint that states its mixed-precision layout
# explicitly. The map is keyed by the tensor-name fragment the vendor uses and valued by
# the graph role it prices, so a width read from the checkpoint lands on the right node.
QUANT_ROLE_CLASSES = {
    "experts.": "routed_experts",
    "shared_experts.": "shared_experts",
    "mixer.in_proj": "recurrent_in",
    "mixer.out_proj": "recurrent_out",
}

# Vendor quant-algo spellings to the graph's dtype vocabulary.
QUANT_ALGOS = {
    "NVFP4": "nvfp4",
    "MXFP4": "mxfp4",
    "FP8": "fp8",
    # ModelOpt's block-wise weight-only FP8 (128 x 128 blocks, bf16 inverse scales): the weight
    # is stored at one byte, as Qwen3.8-Flash-Next-NVFP4 stores its MTP experts.
    "FP8_PB_WO": "fp8",
    "INT8": "int8",
    "INT4": "int4",
    # A W{weights}A{activations} spelling names both widths; the graph prices WEIGHT
    # bytes, so the W half is what it reads. nemotron-3.5-lightning-nvfp4 ships
    # W4A16_NVFP4 -- four-bit NVFP4 weights against bf16 activations -- which stores
    # the same bytes per parameter as the plain NVFP4 spelling.
    "W4A16_NVFP4": "nvfp4",
    "W4A16_MXFP4": "mxfp4",
    "W8A8_FP8": "fp8",
    "W8A16_INT8": "int8",
}


# The graph roles that price an attention module's weights, i.e. the ones a
# checkpoint's `self_attn` exclusion covers. Listed explicitly rather than matched on a
# substring so that adding a role is a deliberate act: a role missing from here keeps the
# global width, which is the conservative direction for a width override.
ATTENTION_WEIGHT_ROLES = (
    "qkv_proj", "qkv_a_proj", "kv_a_proj", "q_proj", "q_b_proj", "kv_b_proj", "o_proj",
    "index_wq_b", "index_wk_weights_proj", "index_head_gate_proj",
    "index_kpool_compress_gate",
    # DeepSeek-V4 and MiniMax-M3 name their indexer projections differently, because
    # their handlers build them rather than lightning_indexer. index_qk_proj is
    # MiniMax-M3's block-sparse scorer projection, which is a different mechanism from
    # the DSA lightning indexer and keeps its own shape.
    "index_wq_proj", "index_weights_proj", "index_compressor_fused_wkv_wgate",
    "index_qk_proj",
    # A linear-attention mixer is the layer's self_attn too, not a separate module:
    # vLLM builds Kimi-K3's KDA as `self.self_attn` with prefix "{...}.self_attn"
    # (kimi_k3/nvidia/model.py:888-891), so an ignore list naming self_attn covers these
    # projections exactly as it covers the latent ones.
    "kda_q_proj", "kda_k_proj", "kda_v_proj", "kda_b_proj",
    "kda_f_a_proj", "kda_f_b_proj", "kda_g_a_proj", "kda_g_b_proj", "kda_g_proj",
    "kda_o_proj",
    # Kimi-K3.1's DSA layer builds the output gate as a projection of its own, and packs
    # the A-projection with the indexer's wk and weights_proj into one GEMM.
    "mla_g_proj", "qkv_a_wk_weights_proj",
)


def compressed_tensors_skips_attention(cfg: dict[str, Any],
                                       raw: dict[str, Any]) -> bool:
    """Whether a compressed-tensors checkpoint leaves the attention modules alone.

    compressed-tensors states an `ignore` list of module names and `re:`-prefixed
    regexes, and both Kimi configs name `re:.*self_attn.*` -- so every MLA projection and
    the indexer stay at the declared base width while the routed experts carry the
    quantized one. kimi-k2.5's global width is int4 and kimi-k3's mxfp4, so pricing those
    projections globally charged 4 bits for tensors the runtime never quantizes.

    Deliberately narrow: this answers only "does the ignore list cover self_attn", which
    is the pattern both committed configs use. A checkpoint ignoring individual attention
    tensors would need its own reading rather than this one."""
    quant = raw.get("quantization_config") or cfg.get("quantization_config") or {}
    if not isinstance(quant, dict):
        return False
    if "compressed-tensors" not in str(quant.get("quant_method", "")).lower():
        return False
    for entry in quant.get("ignore") or ():
        text = str(entry)
        if not text.startswith("re:"):
            continue
        body = text[3:]
        # Only the blanket self_attn form is recognised. A narrower regex may cover some
        # attention tensors and not others, and guessing which would be worse than
        # leaving the global width in place.
        if body in (".*self_attn.*", r".*self_attn.*"):
            return True
    return False


def compressed_tensors_skips_shared_experts(cfg: dict[str, Any], raw: dict[str, Any]) -> bool:
    """Whether a compressed-tensors checkpoint leaves the shared experts unquantized: its
    `ignore` list names them with the blanket regex Kimi-K2.5 and K2.6 use,
    `re:.*shared_experts.*`. vLLM skips a module an ignore regex matches
    (should_ignore_layer in CompressedTensorsConfig.get_scheme_dict,
    quantization/compressed_tensors/compressed_tensors.py:1012-1015@v0.33.0), so the shared experts'
    MergedColumnParallelLinear and RowParallelLinear stay at the base width while the routed
    experts are int4. As narrow as compressed_tensors_skips_attention, for the same reason."""
    quant = raw.get("quantization_config") or cfg.get("quantization_config") or {}
    if not isinstance(quant, dict):
        return False
    if "compressed-tensors" not in str(quant.get("quant_method", "")).lower():
        return False
    return any(str(e) in ("re:.*shared_experts.*", "re:.*shared_expert.*")
               for e in quant.get("ignore") or ())


def mhc_mixing_bytes(cfg: dict[str, Any], raw: dict[str, Any], model: str,
                     hidden: int, hc_mult: int) -> int:
    """Bytes per token the mHC mixing moves, which hidden_size alone does not give.

    bytes_per_token is the Elementwise escape hatch for exactly this case: the schema
    documents it as "bytes touched per token, when it is not derivable from HiddenSize
    alone" (blis-schemas spec/model/graph.go). An ordinary RMSNorm IS derivable -- one
    hidden-wide read and write -- which is why every other Elementwise node in this
    catalog omits the field. mHC is not: it moves the whole hc_mult-stream residual
    bundle, and nothing in a ModelGraph carries hc_mult, so an omitted value would price
    this node as the ordinary norm it replaced.

    Counted from the shapes vLLM's reference kernel documents
    (model_executor/kernels/mhc/torch.py:60-78) for one fused post+pre, which is what
    both sides run in steady state: the attention side fuses the PREVIOUS layer's
    deferred hc_post with this layer's attention hc_pre, and the FFN side fuses its own
    (common/model.py:555-603). MHCFusedPostPreOp is documented as "equivalent to applying
    MHCPostOp and then MHCPreOp", so the two are summed:

      post: read x (hidden) + residual (hc_mult x hidden) + post_mix (hc_mult)
            + comb_mix (hc_mult^2), write residual (hc_mult x hidden)
      pre:  read residual (hc_mult x hidden), write post_mix (hc_mult)
            + comb_mix (hc_mult^2) + layer_input (hidden)

    The residual streams and layer_input are bf16 (the kernel asserts it); post_mix and
    comb_mix are fp32 (likewise). For the family this was first written for (GLM-5.3,
    common/model.py), two corners are deliberately not modelled, because a layer kind
    prices the common case and neither is it: layer 0's attention side runs a
    standalone pre rather than a fused post+pre, and the final layer materializes a
    trailing post, each one layer of 45. DeepSeek-V4 and V4.1 price both corners with
    their own nodes and use this figure for the fused boundary alone.

    The hc_sinkhorn_iters rounds iterate over the [mix_hc] logits, which at hc_mult 4 is
    24 fp32 values against 32 KiB of residual traffic, so they are not counted."""
    act = DTYPE_WIDTHS.get(base_dtype(cfg, raw, model))
    if act is None:
        raise DeriveError(
            f"{model}: mHC mixing needs the activation width to size its residual "
            f"traffic, and the base dtype has no byte width here")
    fp32 = DTYPE_WIDTHS["fp32"]
    bundle = hc_mult * hidden * act
    mixes = hc_mult * fp32 + hc_mult * hc_mult * fp32
    post = hidden * act + bundle + mixes + bundle
    pre = bundle + mixes + hidden * act
    return post + pre


def fp8_unquantized_roles(cfg: dict[str, Any], raw: dict[str, Any], model: str,
                          roles: dict[str, str]) -> dict[str, str]:
    """Map node role -> base width, for roles an fp8 checkpoint leaves unquantized.

    `modules_to_not_convert` names the tensor sets a quantization method SKIPS. The
    mxfp4/nvfp4 path already honours it by keeping the global width at the unquantized
    base and carrying the narrow width on the expert node (weight_dtype(), gemm_moe()),
    because there the quantized scope is the minority. An fp8 checkpoint is the mirror
    case: the routed experts dominate -- 288 experts x 3 matrices x 2048x4096 is 213x
    the rest of a layer -- so fp8 is the right global width and the EXCEPTIONS are what
    need carrying.

    GLM-5.3-Flash is the case in hand. It declares 1,509 exclusions, and the pinned
    safetensors headers agree with them exactly: every KDA projection, every indexer
    tensor and `lm_head` are BF16 while `q_a`/`q_b`/`kv_a`/`o_proj` and the experts are
    F8_E4M3. Pricing the BF16 tensors at one byte understates the weight traffic of all
    34 KDA layers and the head.

    `roles` maps a checkpoint module suffix to the graph role that prices it, and a role
    is returned when the list names that suffix anywhere. A graph role prices a layer
    kind rather than one tensor, so a suffix must be chosen to be unambiguous across the
    layers a kind covers -- see GLM5_NEXT_UNQUANTIZED on why `self_attn.o_proj` is safe
    here and `kv_b_proj` is omitted. This function does not verify that; the caller's
    table is what carries it.

    Returns an empty mapping for any checkpoint that declares no fp8 exclusions, which
    leaves every other model's nodes untouched."""
    quant = raw.get("quantization_config") or cfg.get("quantization_config") or {}
    if not isinstance(quant, dict) or not quant:
        return {}
    if "fp8" not in str(quant.get("quant_method", "")).lower():
        return {}
    # MiniMax-style checkpoints name the skipped modules in ignored_layers, which vLLM reads
    # the same way (modelopt.py:1215-1235@v0.32.0); a list in both is read from the first.
    excluded = quant.get("modules_to_not_convert") or quant.get("ignored_layers")
    if not excluded:
        return {}
    names = set(excluded)
    matched = {role for suffix, role in roles.items()
               if any(n == suffix or n.endswith("." + suffix) for n in names)}
    if not matched:
        return {}
    # Resolved only once a role actually matches. minimax-m2.5 declares an fp8 exclusion
    # list and NO dtype at all, so asking for the base width unconditionally would raise
    # for a model this function has nothing to say about.
    base = base_dtype(cfg, raw, model)
    return {role: base for role in matched}


def quantized_classes(cfg: dict[str, Any], model: str) -> dict[str, str]:
    """Map each role class to its stored width, from an explicit per-tensor map.

    A checkpoint that enumerates its quantized tensors states a LAYOUT, not a single
    width: nemotron-3-ultra-nvfp4 names 49,152 routed-expert matrices as NVFP4, 192
    Mamba and shared-expert matrices as FP8, and ignores 243 more -- attention, the
    latent projections, embeddings and the head -- which stay at the declared bf16 base.
    Collapsing that to one dominant width prices every ignored tensor at four bits.

    Returns an empty mapping where the config states no such map, which leaves the
    single-width path untouched for every other model."""
    quant = raw_quant(cfg, model)
    layers = quant.get("quantized_layers")
    if not isinstance(layers, dict) or not layers:
        return {}
    found: dict[str, set[str]] = {}
    for name, spec in layers.items():
        algo = spec.get("quant_algo") if isinstance(spec, dict) else spec
        width = QUANT_ALGOS.get(str(algo).upper())
        if width is None:
            raise DeriveError(
                f"{model}: quantized_layers names algo {algo!r}, which this deriver "
                f"does not map; add it to QUANT_ALGOS rather than letting the tensor "
                f"take a width the checkpoint does not state")
        # Longest fragment wins, so shared_experts does not match the experts rule.
        match = max((frag for frag in QUANT_ROLE_CLASSES if frag in name),
                    key=len, default=None)
        if match is None:
            continue
        found.setdefault(QUANT_ROLE_CLASSES[match], set()).add(width)
    # A map whose layers differ among themselves (Nemotron-3-Super-NVFP4: one layer's shared
    # down projection NVFP4 beside FP8 on the rest) has no width per class. An architecture in
    # MODELOPT_RAGGED_ARCHS places each module at the width the map gives it, layer by layer
    # (modelopt_place_widths), so no class width is read for it.
    if (any(len(w) > 1 for w in found.values())
            and (cfg.get("architectures") or [None])[0] in MODELOPT_RAGGED_ARCHS):
        return {}
    out = {}
    for role, widths in found.items():
        if len(widths) > 1:
            raise DeriveError(
                f"{model}: role class {role!r} is quantized at more than one width "
                f"{sorted(widths)}; a single node cannot price both")
        out[role] = widths.pop()
    return out


# Architectures whose handler places each node's width under a ModelOpt quant_algo
# checkpoint, reading the exclusion list per module (see weight_dtype()).
MODELOPT_PER_NODE_ARCHS = frozenset({
    "Inkling2ForConditionalGeneration",
    "MuseSparkForConditionalGeneration",
    # Beam's NVFP4 checkpoint quantizes its routed experts and lists every other module in
    # `ignore` (handler_beam, MODELOPT_MODULES).
    "BeamForCausalLM",
    "KimiK25ForConditionalGeneration",
    "MiniMaxM2ForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen4ExpForConditionalGeneration",
    "GlmMoeDsaForCausalLM",
    "Glm5NextForConditionalGeneration",
    "NemotronHForCausalLM",
})

# The per-node architectures whose MIXED_PRECISION checkpoints are placed from their
# quantized_layers map, each checked against a committed checkpoint (GLM-5.3-NVFP4,
# Qwen3.5-397B-A17B-NVFP4-V2). Another architecture's mixed block is still refused: its module
# names have not been read against a real map.
MODELOPT_MIXED_ARCHS = frozenset({"GlmMoeDsaForCausalLM", "Qwen3_5MoeForConditionalGeneration",
                                  "Qwen4ExpForConditionalGeneration",
                                  "PixtralForConditionalGeneration", "NemotronHForCausalLM"})

# The MIXED_PRECISION architectures whose checkpoints state a different width for the same role
# on different layers, so one layer kind has one node per outcome: the same module is FP8 on
# most layers and NVFP4, or left unquantized, on a few (nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-
# NVFP4 at ff433f54, quantized_layers). modelopt_place_widths gives each outcome its own kind and
# reports which layer takes which. Every other architecture refuses such a map, as its checkpoints
# have not been read for it.
MODELOPT_RAGGED_ARCHS = frozenset({"NemotronHForCausalLM"})

# The quant_method spellings vLLM v0.33.0 builds a ModelOpt config from for a mixed checkpoint:
# "modelopt", which ModelOptMixedPrecisionConfig.override_quantization_method turns into
# "modelopt_mixed" when quant_algo is MIXED_PRECISION (quantization/modelopt.py:1658-1664), and
# "modelopt_mixed" stated outright (the method_to_config table, quantization/__init__.py:166,
# and the override list config/model.py:1409). Qwen3.5-397B-A17B-NVFP4-V2 states the second.
MODELOPT_METHODS = frozenset({"modelopt", "modelopt_mixed"})


def modelopt_exclusions(quant: dict[str, Any]) -> list[str]:
    """The module patterns a ModelOpt checkpoint leaves unquantized, as vLLM reads them.

    From config.json vLLM takes `ignore`, else `exclude_modules`, and never
    modules_to_not_convert (ModelOptQuantConfigBase.from_config,
    model_executor/layers/quantization/modelopt.py:397-398@3b3ffc97;
    v0.32.0 reads only `ignore`, :354-355). A pattern ending in `*` not preceded by `.`
    also names the module itself (apply_vllm_mapper, :263-281@v0.32.0). The model's
    WeightsMapper renames are not applied here; a handler that reads these patterns
    states why its entries are untouched by them."""
    pats = quant.get("ignore", quant.get("exclude_modules", [])) or []
    if not isinstance(pats, list) or not all(isinstance(p, str) for p in pats):
        raise DeriveError(f"ModelOpt exclusion list {pats!r} is not a list of names")
    out = []
    for p in pats:
        if len(p) >= 2 and p[-1] == "*" and p[-2] != ".":
            out += [p[:-1], p[:-1] + ".*"]
        else:
            out.append(p)
    return out


def modelopt_excluded(prefix: str, patterns: list[str]) -> bool:
    """Whether vLLM's ModelOpt config leaves the module at `prefix` unquantized: a
    pattern equal to it, a SUBSTRING of it, or a wildcard matching it
    (is_layer_excluded, modelopt.py:187-220@v0.32.0, the same at :233-268@3b3ffc97). Substring,
    so "layers.1" excludes layers 10-19 as well as layer 1. The exact match through a
    fused module's shard names (is_layer_skipped) is not modelled."""
    return any(p == prefix or p in prefix or fnmatch.fnmatchcase(prefix, p)
               for p in patterns)


# The module names vLLM v0.32.0 builds for the architectures whose ModelOpt checkpoints this
# deriver places node by node, and the graph role each one prices. A ModelOpt exclusion
# pattern is matched against these names (is_layer_excluded), not against the names the
# checkpoint stores its tensors under: MiniMax-M2 stores its MoE under "block_sparse_moe"
# and vLLM builds it as "mlp" (minimax_m2.py:285-288), so a pattern naming
# "block_sparse_moe.gate" reaches no module vLLM has.
#
#   layer     the decoder layer's prefix, "{i}" the layer index;
#   head      the lm_head's prefix;
#   roles     graph role -> module path under the layer;
#   shared    module paths the experts node's shared experts add (their widths must agree
#             with the routed experts', or one node cannot price both);
#   prefix    the loader's orig_to_new_prefix renames, which ModelOpt applies to the
#             exclusion list (apply_vllm_mapper) as the loader applies it to tensor names;
#   stacked   the loader's orig_to_new_stacked renames (the same).
MODELOPT_MODULES: dict[str, dict[str, Any]] = {
    # The text decoder of a vision-language model is a DeepseekV2ForCausalLM under the
    # prefix "language_model" (kimi_k25.py:376-381@v0.32.0); the legacy NVFP4 spelling
    # "language_model.layers." is renamed to "language_model.model.layers." (:311-318). The
    # latent attention is one module (deepseek_v2.py:1052-1110), a dense layer's MLP is
    # "mlp" and a sparse layer's experts "mlp.experts" with the shared experts at
    # "mlp.shared_experts" (DeepseekV2MoE, :291-390). The router is a GateLinear built
    # without a quant config (:321-326), so it is not a node.
    "KimiK25ForConditionalGeneration": {
        "layer": "language_model.model.layers.{i}.",
        "head": "language_model.lm_head",
        "roles": {
            "qkv_a_proj": "self_attn.fused_qkv_a_proj",
            "q_a_proj": "self_attn.fused_qkv_a_proj",
            "kv_a_proj": "self_attn.kv_a_proj_with_mqa",
            "q_b_proj": "self_attn.q_b_proj",
            "q_proj": "self_attn.q_proj",
            "kv_b_proj": "self_attn.kv_b_proj",
            "o_proj": "self_attn.o_proj",
            "mlp_gate_up": "mlp.gate_up_proj",
            "mlp_down": "mlp.down_proj",
            "experts": "mlp.experts",
        },
        "shared": ("mlp.shared_experts.gate_up_proj", "mlp.shared_experts.down_proj"),
        "prefix": {"language_model.layers.": "language_model.model.layers."},
        "stacked": {},
    },
    # MiniMaxM2ForCausalLM: attention is self_attn.qkv_proj and o_proj, the MoE is built
    # as "mlp" (minimax_m2.py:249-288) whatever the checkpoint calls it, its experts a
    # FusedMoE at ".experts" and its router a GateLinear with no quant config (:110-117).
    "MiniMaxM2ForCausalLM": {
        "layer": "model.layers.{i}.",
        "head": "lm_head",
        "roles": {
            "qkv_proj": "self_attn.qkv_proj",
            "o_proj": "self_attn.o_proj",
            "experts": "mlp.experts",
        },
        "shared": (),
        "prefix": {},
        "stacked": {".q_proj": ".qkv_proj", ".k_proj": ".qkv_proj",
                    ".v_proj": ".qkv_proj"},
    },
    # BeamForCausalLM (vllm/models/beam/nvidia@3b3ffc97): the decoder layers are model.layers.{i}
    # (make_layers, model.py:267-275); the attention builds self_attn.qkv_proj and
    # self_attn.output_gate_proj, or one self_attn.qkv_gate_proj of the same four shards when
    # num_key_value_heads >= tp (attention.py:72-102), and self_attn.o_proj (:103-110); a dense
    # layer's MLP is mlp.gate_up_proj and mlp.down_proj (BeamMLP, moe.py:23-61), a sparse layer's
    # experts a FusedMoE at mlp.experts, and its router mlp.gate a GateLinear built with no quant
    # config (moe.py:75-86), so it is not a node; the head is lm_head (model.py:391-396). The
    # loader renames the checkpoint's self_attn.gate_proj to self_attn.output_gate_proj before
    # it stacks the other shards (orig_to_new_substr then orig_to_new_stacked, model.py:191-208;
    # WeightsMapper._map_name_with_shard, models/utils.py:118-139), which the order of `stacked`
    # keeps. Both qkv forms sit under self_attn, so an exclusion that names the attention reaches
    # whichever the engine builds.
    "BeamForCausalLM": {
        "layer": "model.layers.{i}.",
        "head": "lm_head",
        "roles": {
            "qkv_proj": "self_attn.qkv_proj",
            "g_proj": "self_attn.output_gate_proj",
            "o_proj": "self_attn.o_proj",
            "mlp_gate_up": "mlp.gate_up_proj",
            "mlp_down": "mlp.down_proj",
            "experts": "mlp.experts",
        },
        "shared": (),
        "prefix": {},
        "stacked": {".self_attn.gate_proj": ".self_attn.output_gate_proj",
                    ".q_proj": ".qkv_proj", ".k_proj": ".qkv_proj", ".v_proj": ".qkv_proj",
                    ".gate_proj": ".gate_up_proj", ".up_proj": ".gate_up_proj"},
    },
    # LlamaForCausalLM (vLLM v0.33.0 model_executor/models/llama.py): the decoder layers are
    # model.layers.{i} (:392, :498), the attention self_attn.qkv_proj and o_proj (:165-183), the
    # MLP mlp.gate_up_proj and down_proj (:95-110), the head lm_head (:503-507), and the loader
    # stacks q/k/v into qkv_proj and gate/up into gate_up_proj (packed_modules_mapping, :475-478).
    "LlamaForCausalLM": {
        "layer": "model.layers.{i}.",
        "head": "lm_head",
        "roles": {
            "qkv_proj": "self_attn.qkv_proj",
            "o_proj": "self_attn.o_proj",
            "mlp_gate_up": "mlp.gate_up_proj",
            "mlp_down": "mlp.down_proj",
        },
        "shared": (),
        "prefix": {},
        "stacked": {".q_proj": ".qkv_proj", ".k_proj": ".qkv_proj", ".v_proj": ".qkv_proj",
                    ".gate_proj": ".gate_up_proj", ".up_proj": ".gate_up_proj"},
    },
    # Qwen3.5-MoE (vLLM v0.33.0 model_executor/models/qwen3_5.py): the text decoder sits under
    # "language_model" and its layers under "language_model.model.layers" (the
    # Qwen3VLForConditionalGeneration mapper renames "model.language_model." to
    # "language_model.model." and "lm_head." to "language_model.lm_head.", qwen3_vl.py:1969-1974).
    # A full-attention layer's projections are self_attn.qkv_proj and o_proj; a Gated DeltaNet
    # layer's are linear_attn.in_proj_qkvz, in_proj_ba and out_proj (QwenGatedDeltaNetAttention,
    # layers/mamba/gdn/qwen_gdn_linear_attn.py:610-626, 675-683). The checkpoint stores the input
    # projections as in_proj_qkv, in_proj_z, in_proj_b and in_proj_a, which vLLM packs
    # (packed_modules_mapping, qwen3_5.py:481-484); v0.33.0 applies only the renaming half of the
    # mapper to a quantization config's lists (get_rename_mapper, models/utils.py:180-200), so an
    # exclusion names the shards and reaches the packed module by substring (is_layer_excluded,
    # modelopt.py:191-226), as modelopt_excluded matches. The routed experts are a FusedMoE at
    # mlp.experts and the shared expert a Qwen2MoeMLP at mlp.shared_expert (qwen3_next.py), which
    # vLLM fuses into the routed layer only under ROCm's AITER (resolve_layer_fused_shared_expert,
    # layers/fused_moe/utils.py:55-89), so on NVIDIA parts the two keep their own widths. The MTP
    # module is built under "mtp" (Qwen3_5MTP, qwen3_5_mtp.py:226-234; its layers at
    # mtp.layers.{i}, :122).
    # DeepSeek-V3 and R1 (DeepseekV3ForCausalLM, vLLM v0.33.0
    # model_executor/models/deepseek_v2.py): a DeepseekV2DecoderLayer at model.layers.{i} whose
    # latent attention is self_attn.fused_qkv_a_proj (q_a_proj and kv_a_proj_with_mqa fused when
    # q_lora_rank is set, :1052-1058, :1905-1912), q_b_proj, kv_b_proj and o_proj (:1083-1112); a
    # dense layer's MLP is mlp.gate_up_proj and mlp.down_proj (:261-276), a sparse layer's experts
    # mlp.experts with the shared experts at mlp.shared_experts (:360-380), and the router a
    # GateLinear (:321), not a node. The MTP layer is built at model.layers.{num_hidden_layers + k}
    # (deepseek_mtp.py:157-158, 245-246), its decoder block under that same prefix (:104-106) and
    # its eh_proj an nn.Linear there (:87).
    "DeepseekV3ForCausalLM": {
        "layer": "model.layers.{i}.",
        "draft_layer": "model.layers.{i}.",
        "draft_roles": {"mtp_eh_proj": "model.layers.{i}.eh_proj"},
        "head": "lm_head",
        "roles": {
            "qkv_a_proj": "self_attn.fused_qkv_a_proj",
            "q_b_proj": "self_attn.q_b_proj",
            "kv_b_proj": "self_attn.kv_b_proj",
            "o_proj": "self_attn.o_proj",
            "mlp_gate_up": "mlp.gate_up_proj",
            "mlp_down": "mlp.down_proj",
            "experts": "mlp.experts",
        },
        "shared": ("mlp.shared_experts.gate_up_proj", "mlp.shared_experts.down_proj"),
        "prefix": {},
        "stacked": {".gate_proj": ".gate_up_proj", ".up_proj": ".gate_up_proj"},
    },
    # GLM-5's DSA family (GlmMoeDsaForCausalLM, vLLM v0.33.0 vllm/models/deepseek_v32): a
    # DeepseekV32DecoderLayer at model.layers.{i} (nvidia/model.py:57-120, 224) whose attention
    # is self_attn.fused_qkv_a_proj, q_b_proj, kv_b_proj and o_proj with the indexer's wq_b and
    # wk_weights_proj under self_attn.indexer (attention.py:76-85, 187-269); a dense layer's
    # MLP is mlp.gate_up_proj and mlp.down_proj, a sparse layer's experts mlp.experts with the
    # shared experts at mlp.shared_experts (DeepseekV2MLP and DeepseekV2MoE,
    # model_executor/models/deepseek_v2.py:267-276, 371-399). The MTP layer is built at
    # model.layers.{num_hidden_layers + k} (mtp.py:175-184), its decoder layer under that same
    # prefix (:94-96).
    "GlmMoeDsaForCausalLM": {
        "layer": "model.layers.{i}.",
        "draft_layer": "model.layers.{i}.",
        "draft_roles": {"mtp_eh_proj": "model.layers.{i}.eh_proj"},
        "head": "lm_head",
        "roles": {
            "qkv_a_proj": "self_attn.fused_qkv_a_proj",
            "q_b_proj": "self_attn.q_b_proj",
            "kv_b_proj": "self_attn.kv_b_proj",
            "o_proj": "self_attn.o_proj",
            "index_wq_b": "self_attn.indexer.wq_b",
            "index_wk_weights_proj": "self_attn.indexer.wk_weights_proj",
            "mlp_gate_up": "mlp.gate_up_proj",
            "mlp_down": "mlp.down_proj",
            "experts": "mlp.experts",
        },
        "shared": ("mlp.shared_experts.gate_up_proj", "mlp.shared_experts.down_proj"),
        "prefix": {},
        "stacked": {".gate_proj": ".gate_up_proj", ".up_proj": ".gate_up_proj"},
    },
    # GLM-5.3-Flash (Glm5NextForConditionalGeneration, vLLM v0.33.0 vllm/models/glm5next): the
    # text decoder under "language_model" (common/model.py:1229), whose mapper renames
    # "model.language_model." to "language_model.model." and "lm_head." to
    # "language_model.lm_head." (the Glm4v convention, :1170-1175). A KDA layer's projections
    # are self_attn.in_proj_qkvbfg_a (q, k, v, b and the f and g down-projections fused),
    # f_b_proj, g_b_proj and o_proj (common/kda.py:253-319); a sparse-MLA layer's are
    # self_attn.fused_qkv_a_proj, q_b_proj, kv_b_proj and o_proj with the indexer's wq_b and
    # wk_weights_proj under self_attn.indexer (common/attention.py:234-244, 432-473, 527); the
    # MLP is mlp.gate_up_proj and mlp.down_proj, the experts mlp.experts and the shared experts
    # mlp.shared_experts (common/model.py:191-323). The hyper-connection mixers (hc_attn_fn,
    # hc_ffn_fn, :468-479), the indexer's FP32 head-gate copy of wk_weights_proj's rows and its
    # kpool gate (attention.py:219-226) are parameters, not linears, so no quantization reaches
    # them (None). The MTP layer is model.layers.{num_hidden_layers + k}: its eh_proj at that
    # prefix and its decoder layer under mtp_block (common/mtp.py:54, 284).
    "Glm5NextForConditionalGeneration": {
        "layer": "language_model.model.layers.{i}.",
        "draft_layer": "model.layers.{i}.mtp_block.",
        "draft_roles": {"mtp_eh_proj": "model.layers.{i}.eh_proj"},
        "head": "language_model.lm_head",
        "roles": {
            "hc_attn_fn": None, "hc_ffn_fn": None,
            "kda_q_proj": "self_attn.in_proj_qkvbfg_a", "kda_k_proj": "self_attn.in_proj_qkvbfg_a",
            "kda_v_proj": "self_attn.in_proj_qkvbfg_a", "kda_b_proj": "self_attn.in_proj_qkvbfg_a",
            "kda_f_a_proj": "self_attn.in_proj_qkvbfg_a", "kda_g_a_proj": "self_attn.in_proj_qkvbfg_a",
            "kda_f_b_proj": "self_attn.f_b_proj", "kda_g_b_proj": "self_attn.g_b_proj",
            "kda_o_proj": "self_attn.o_proj",
            "qkv_a_proj": "self_attn.fused_qkv_a_proj", "q_b_proj": "self_attn.q_b_proj",
            "kv_b_proj": "self_attn.kv_b_proj", "o_proj": "self_attn.o_proj",
            "index_wq_b": "self_attn.indexer.wq_b",
            "index_wk_weights_proj": "self_attn.indexer.wk_weights_proj",
            "index_head_gate_proj": None, "index_kpool_compress_gate": None,
            "mlp_gate_up": "mlp.gate_up_proj", "mlp_down": "mlp.down_proj",
            "experts": "mlp.experts",
        },
        "shared": ("mlp.shared_experts.gate_up_proj", "mlp.shared_experts.down_proj"),
        "prefix": {"model.language_model.": "language_model.model.",
                   "lm_head.": "language_model.lm_head.", "model.visual.": "visual."},
        "stacked": {".gate_proj": ".gate_up_proj", ".up_proj": ".gate_up_proj"},
    },
    # NemotronH (vLLM v0.33.0 model_executor/models/nemotron_h.py): the decoder layers at
    # model.layers.{i} (make_layers under the "model" prefix, :613-615 and :839), each layer's
    # work under "mixer" (:313, 356, 405, 526). A Mamba layer's projections are mixer.in_proj and
    # mixer.out_proj (MambaMixer2, layers/mamba/mamba_mixer2.py:359-371 and :498-505); an
    # attention layer's are mixer.qkv_proj and mixer.o_proj (NemotronHAttention, :459-475); a MoE
    # layer's routed experts are a FusedMoE at mixer.experts, its latent projections
    # mixer.fc1_latent_proj and mixer.fc2_latent_proj (ReplicatedLinear, :197-213) and its shared
    # expert a NemotronHMLP at mixer.shared_experts with up_proj and down_proj and no gate
    # (:92-125, 185-193). The router is a GateLinear built without a quant config (:158-165), so
    # it is not a node. The checkpoint's "backbone" is renamed "model" (hf_to_vllm_mapper,
    # :734-743); v0.33.0 applies only that renaming half to a quantization list
    # (get_rename_mapper, models/utils.py:180-200), so the stacked q/k/v renames are not applied,
    # and "mtp": None is dropped from it. The MTP module is NemotronHMTP, built under "mtp" with
    # its layers at mtp.layers.{i}, one per character of mtp_hybrid_override_pattern
    # (nemotron_h_mtp.py:257-288, 366-370), from the same checkpoint's quantization config
    # (get_draft_quant_config, models/utils.py:985-1007).
    "NemotronHForCausalLM": {
        "layer": "model.layers.{i}.",
        "draft_layer": "mtp.layers.{i}.",
        "head": "lm_head",
        "roles": {
            "recurrent_in_proj": "mixer.in_proj",
            "mixer_out": "mixer.out_proj",
            "qkv_proj": "mixer.qkv_proj",
            "o_proj": "mixer.o_proj",
            "routed_expert_down_proj": "mixer.fc1_latent_proj",
            "routed_expert_up_proj": "mixer.fc2_latent_proj",
            "experts": "mixer.experts",
        },
        "shared": ("mixer.shared_experts.up_proj", "mixer.shared_experts.down_proj"),
        "prefix": {"backbone": "model"},
        "stacked": {},
    },
    "Qwen3_5MoeForConditionalGeneration": {
        "layer": "language_model.model.layers.{i}.",
        "draft_layer": "mtp.layers.{i}.",
        "head": "language_model.lm_head",
        "roles": {
            "qkv_proj": "self_attn.qkv_proj",
            "o_proj": "self_attn.o_proj",
            "recurrent_in_proj_qkvz": "linear_attn.in_proj_qkvz",
            "recurrent_in_proj_ba": "linear_attn.in_proj_ba",
            "mixer_out": "linear_attn.out_proj",
            "experts": "mlp.experts",
            # vLLM builds mtp.fc unquantized under ModelOpt FP4 whatever the list says
            # (qwen3_5_mtp.py:89-97), so no quantization reaches it.
            "mtp_fc": None,
        },
        "shared": ("mlp.shared_expert.gate_up_proj", "mlp.shared_expert.down_proj"),
        "prefix": {"model.language_model.": "language_model.model.",
                   "lm_head.": "language_model.lm_head.", "model.visual.": "visual."},
        "stacked": {".q_proj": ".qkv_proj", ".k_proj": ".qkv_proj", ".v_proj": ".qkv_proj",
                    ".gate_proj": ".gate_up_proj", ".up_proj": ".gate_up_proj"},
    },
    # Qwen4ExpForConditionalGeneration is a Qwen3VL subclass, so the loader's renames are
    # Qwen3.5's. Its NVFP4 checkpoint quantizes the 48 decoder layers' routed experts at NVFP4, the
    # MTP layer's at block-wise FP8 and the n-gram table at FP8, and lists everything else in
    # `ignore` (attention, the DeltaNet projections, the hyper-connection projections, the router,
    # the shared expert and its gate, the embedding and the head). The shared expert is stacked
    # gate_up like Qwen3.5's (qwen4_exp/nvidia/model.py:253-261@v0.33.0 builds Qwen3Next's block).
    "Qwen4ExpForConditionalGeneration": {
        "layer": "language_model.model.layers.{i}.",
        "draft_layer": "mtp.layers.{i}.",
        "head": "language_model.lm_head",
        "roles": {
            "qkv_proj": "self_attn.qkv_proj",
            "indexer_qk_proj": "self_attn.indexer.index_qk_proj",
            "o_proj": "self_attn.o_proj",
            "recurrent_in_proj_qkvz": "linear_attn.in_proj_qkvz",
            "recurrent_in_proj_ba": "linear_attn.in_proj_ba",
            "mixer_out": "linear_attn.out_proj",
            "experts": "mlp.experts",
            "attn_hc_down": "attn_hyper_connection.input_mix_weight_down",
            "attn_hc_inject": "attn_hyper_connection.block_inject_weight",
            "attn_hc_up": "attn_hyper_connection.input_mix_weight_up",
            "mlp_hc_down": "mlp_hyper_connection.input_mix_weight_down",
            "mlp_hc_inject": "mlp_hyper_connection.block_inject_weight",
            "mlp_hc_up": "mlp_hyper_connection.input_mix_weight_up",
            "ple_kv_proj": "ple.kv_proj",
            # The MTP module's input stage and final mix: no list entry reaches them.
            "mtp_fc_embedding": None, "mtp_fc_hidden": None,
            "mtp_final_hc_down": None, "mtp_final_hc_up": None,
        },
        "shared": ("mlp.shared_expert.gate_up_proj", "mlp.shared_expert.down_proj"),
        "prefix": {"model.language_model.": "language_model.model.",
                   "lm_head": "language_model.lm_head", "model.visual.": "visual."},
        "stacked": {".q_proj": ".qkv_proj", ".k_proj": ".qkv_proj", ".v_proj": ".qkv_proj",
                    ".gate_proj": ".gate_up_proj", ".up_proj": ".gate_up_proj"},
    },
}


def expand_stack(stack: dict[str, Any]) -> list[str]:
    """The layer-kind id of every layer, in order."""
    return (list(stack.get("prologue", [])) + list(stack.get("pattern", []))
            * int(stack.get("repeat", 0)) + list(stack.get("epilogue", [])))


def modelopt_config_exclusions(quant: dict[str, Any], model: str) -> tuple[str, list[str]]:
    """The quant_algo and exclusion list vLLM v0.32.0 reads from a ModelOpt block that
    config.json carries, and a refusal for a block it would read differently.

    from_config takes the form with a "quantization" mapping (hf_quant_config.json's) from
    its exclude_modules, and the config.json form from `ignore` alone
    (ModelOptQuantConfigBase.from_config, modelopt.py:320-406@v0.32.0). A config.json block
    that names `exclude_modules` and no `ignore` therefore quantizes every module there,
    where a vLLM that also reads `exclude_modules` (modelopt.py:397-398@3b3ffc97) leaves the
    named ones alone: the same file prices two ways, so it is refused."""
    if "quantization" in quant:
        inner = quant["quantization"]
        if not isinstance(inner, dict):
            raise DeriveError(f"{model}: quantization_config.quantization is not a mapping")
        algo, listed = inner.get("quant_algo"), inner.get("exclude_modules", [])
    else:
        algo, listed = quant.get("quant_algo"), quant.get("ignore", [])
        if "exclude_modules" in quant and "ignore" not in quant:
            raise DeriveError(
                f"{model}: the ModelOpt block names exclude_modules and no `ignore`; "
                f"vLLM v0.32.0 reads `ignore` alone from config.json and so quantizes every "
                f"module, where a later vLLM reads exclude_modules too -- one file, two "
                f"layouts, so it is not priced")
    if not algo:
        raise DeriveError(f"{model}: the ModelOpt block states no quant_algo, which vLLM "
                          f"refuses")
    if not isinstance(listed, list) or not all(isinstance(p, str) for p in listed):
        raise DeriveError(f"{model}: ModelOpt exclusion list {listed!r} is not a list of "
                          f"names")
    return str(algo).upper(), listed


def modelopt_placed_width(raw: dict[str, Any], model: str, arch: str):
    """`width_of(prefix)`: the width a ModelOpt checkpoint stores the module vLLM names
    `prefix` at, or None where it stays unquantized.

    vLLM's rule (ModelOptQuantConfigBase.get_quant_method and is_layer_excluded,
    model_executor/layers/quantization/modelopt.py:191-262@v0.33.0): a module the exclusion
    list names stays unquantized. Under a uniform quant_algo every other linear and routed
    expert layer is quantized at it; NVFP4 and FP8 are placed this way. Under MIXED_PRECISION
    the algorithm is looked up per module in `quantized_layers`, and a module it does not
    name stays unquantized (ModelOptMixedPrecisionConfig, :1574-1890: _resolve_quant_algo
    and get_quant_method's "Layer not in quantized_layers -- leave unquantized")."""
    quant = raw.get("quantization_config") or {}
    method = str(quant.get("quant_method", "")).lower()
    if method not in MODELOPT_METHODS:
        raise DeriveError(f"{model}: quant_method {quant.get('quant_method')!r}; this "
                          f"handler reads ModelOpt's layout")
    algo, listed = modelopt_config_exclusions(quant, model)
    if method == "modelopt_mixed" and algo != "MIXED_PRECISION":
        raise DeriveError(f"{model}: quant_method modelopt_mixed with quant_algo {algo!r}; "
                          f"this deriver reads that method only as MIXED_PRECISION")
    spec = MODELOPT_MODULES[arch]

    def renamed(p):
        # The loader's renames reach a name in the order it applies them: stacked, then
        # prefix (WeightsMapper._map_name_with_shard).
        for old, new in spec["stacked"].items():
            if old in p:
                p = p.replace(old, new, 1)
        for old, new in spec["prefix"].items():
            if p.startswith(old):
                p = p.replace(old, new, 1)
        return p

    excluded = modelopt_exclusions({"ignore": [renamed(p) for p in listed]})
    if algo == "MIXED_PRECISION" and arch not in MODELOPT_MIXED_ARCHS:
        raise DeriveError(
            f"{model}: quant_algo MIXED_PRECISION picks the algorithm per layer from a "
            f"quantized_layers map, which this deriver places only for "
            f"{sorted(MODELOPT_MIXED_ARCHS)}")
    if algo == "MIXED_PRECISION":
        layers = quant.get("quantized_layers")
        if not isinstance(layers, dict) or not layers:
            raise DeriveError(f"{model}: MIXED_PRECISION with no quantized_layers map, which "
                              f"vLLM refuses")
        recipe = {}
        for key, info in layers.items():
            got = QUANT_ALGOS.get(str((info or {}).get("quant_algo", "")).upper())
            if got not in ("nvfp4", "fp8"):
                raise DeriveError(f"{model}: quantized_layers names {key} at "
                                  f"{(info or {}).get('quant_algo')!r}, which this deriver "
                                  f"does not place")
            # vLLM v0.33.0 applies the loader's prefix renames to this map as well as to the
            # exclusion list (ModelOptMixedPrecisionConfig.apply_vllm_mapper,
            # modelopt.py:1916-1919: `quantized_layers = hf_to_vllm_mapper.apply_dict(...)`), and
            # matches the keys through its own candidates below. NemotronH's "backbone" becomes
            # "model", so the map names the modules the model builds.
            if arch in MODELOPT_RAGGED_ARCHS:
                key = renamed(key)
            recipe[key] = got
        packed = quant.get("packed_modules_mapping") or {}
        # The model's packed_modules_mapping, which vLLM sets on the quant config: every
        # model's qkv_proj and gate_up_proj, and Qwen3.5's two DeltaNet input projections
        # (Qwen3_5ForConditionalGeneration, qwen3_5.py:481-484@v0.33.0).
        fused = {"qkv_proj": ("q_proj", "k_proj", "v_proj"), "gate_up_proj": ("gate_proj", "up_proj"),
                 "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"), "in_proj_ba": ("in_proj_b", "in_proj_a")}

        def one(found, prefix):
            if len(found) > 1:
                raise DeriveError(f"{model}: {prefix} fuses shards at {sorted(found)}, which "
                                  f"vLLM refuses")
            return found.pop() if found else None

        def candidates(prefix):
            # _quantized_layer_prefix_candidates (modelopt.py:1828-1842): the prefix, and
            # the language-model spelling swapped either way.
            out = [prefix]
            if prefix.endswith(".lm_head"):
                out.append("lm_head")
            for a, b in (("language_model.model.", "model.language_model."),
                         ("model.language_model.", "language_model.model.")):
                if prefix.startswith(a):
                    out.append(b + prefix[len(a):])
            return out

        def width_of(prefix):
            if modelopt_excluded(prefix, excluded):
                return None
            for c in candidates(prefix):
                got = lookup(c)
                if got:
                    return got
            return None

        def lookup(prefix):
            if prefix in recipe:                                   # direct
                return recipe[prefix]
            base, _, proj = prefix.rpartition(".")
            for shards in (packed.get(proj), fused.get(proj)):     # a fused module's shards
                if shards:
                    got = one({recipe[f"{base}.{n}"] for n in shards if f"{base}.{n}" in recipe}, prefix)
                    if got:
                        return got
            under = {w for k, w in recipe.items() if k.startswith(prefix + ".")}
            if under:                                              # a parent module
                return one(under, prefix)
            return None
        return width_of
    width = QUANT_ALGOS.get(algo)
    if width is None:
        raise DeriveError(f"{model}: ModelOpt quant_algo {algo!r} is not one this deriver "
                          f"maps")
    if width not in ("nvfp4", "fp8"):
        raise DeriveError(f"{model}: ModelOpt quant_algo {algo!r} is {width}; only the "
                          f"NVFP4 and FP8 layouts are placed node by node")
    groups = [(g or {}).get("weights") or {}
              for g in (quant.get("config_groups") or {}).values()]
    if width == "fp8":
        # quant_algo FP8 is ModelOptFp8Config: E4M3 weights with one F32 scale a tensor, on
        # every linear and routed expert layer the list does not exclude (LINEAR_ALGOS "FP8",
        # modelopt.py:143-145, and FusedMoEMethodCls ModelOptFp8MoEMethod, :725@v0.33.0). A
        # config_groups entry that states another weight width contradicts the algorithm.
        if any((w.get("num_bits"), w.get("type")) not in ((None, None), (8, "float"))
               for w in groups):
            raise DeriveError(f"{model}: quant_algo FP8 beside config_groups weights "
                              f"{sorted({(w.get('num_bits'), w.get('type')) for w in groups}, key=str)}, "
                              f"not 8-bit float")
        return lambda prefix: None if modelopt_excluded(prefix, excluded) else width
    # NVFP4 shares an FP8 scale over 16 elements; another group would store other bytes.
    if any(w.get("group_size") not in (None, 16) for w in groups):
        raise DeriveError(f"{model}: an NVFP4 weight group of "
                          f"{sorted({w.get('group_size') for w in groups})}, not 16")
    return lambda prefix: None if modelopt_excluded(prefix, excluded) else width


# The safetensors headers of the checkpoint being derived, tensor name -> {"dtype", "shape"},
# when its model.yaml pins them (SUB-15); set by derive() for one call and cleared after.
_HEADERS: dict[str, dict[str, Any]] | None = None

# vLLM's fused linears and the checkpoint tensors each one loads (the packed_modules_mapping of
# the model classes: deepseek_v2.py and deepseek_v32/attention.py, fused_qkv_a_proj and
# wk_weights_proj; every model's qkv_proj and gate_up_proj).
FUSED_SHARDS = {
    "fused_qkv_a_proj": ("q_a_proj", "kv_a_proj_with_mqa"),
    "wk_weights_proj": ("wk", "weights_proj"),
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
    # A Gated DeltaNet layer's input projections, which Qwen3.5 checkpoints store as four
    # tensors and Qwen3-Next checkpoints as the two packed ones (qwen3_5.py:481-484,
    # qwen3_next.py:825-834).
    "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
    "in_proj_ba": ("in_proj_b", "in_proj_a"),
    # Qwen4Exp's per-layer embedding projection: key_proj and value_proj load into kv_proj
    # (nvidia/ple_layer.py:112-120@v0.33.0).
    "kv_proj": ("key_proj", "value_proj"),
}


def header_module_widths(headers: dict[str, dict[str, Any]], model: str) -> dict[str, str | None]:
    """The stored width of every module the headers hold a weight for, None for one stored
    unquantized. Read from the tensors themselves (SUB-15): an NVFP4 weight is U8, two values a
    byte, with an F8_E4M3 weight_scale of one column per 16 values (ModelOpt's NVFP4 layout,
    ModelOptNvFp4LinearMethod.create_weights, modelopt.py@v0.33.0); an FP8 weight is F8_E4M3; a
    BF16, F16 or F32 weight is unquantized. Any other layout is refused, never guessed."""
    out: dict[str, str | None] = {}
    for name, t in headers.items():
        # A fused routed-expert tensor (gate_up_proj / down_proj of every expert in one tensor,
        # which Qwen3Next's FusedMoE loads without a .weight suffix) is the module `<...>.experts`.
        parent, _, leaf = name.rpartition(".")
        if parent.endswith(".experts") and leaf in ("gate_up_proj", "down_proj"):
            if t.get("dtype") not in ("BF16", "F16", "F32"):
                raise DeriveError(f"{model}: {name} is a fused expert tensor stored {t.get('dtype')}; "
                                  f"this deriver reads one only unquantized")
            out[parent] = None
            continue
        if not name.endswith(".weight"):
            continue
        module, dtype = name[:-len(".weight")], t.get("dtype")
        if dtype in ("BF16", "F16", "F32"):
            out[module] = None
        elif dtype == "F8_E4M3":
            out[module] = "fp8"
        elif dtype == "U8":
            scale = headers.get(module + ".weight_scale") or {}
            if scale.get("dtype") != "F8_E4M3":
                raise DeriveError(f"{model}: {name} is U8 with no F8_E4M3 weight_scale; this deriver "
                                  f"reads U8 only as NVFP4")
            cols, scols = t["shape"][-1], scale["shape"][-1]
            if not scols or 2 * cols != 16 * scols:
                raise DeriveError(f"{model}: {name} packs {2 * cols} values a row against "
                                  f"{scols} scales, not one scale per 16 (NVFP4)")
            out[module] = "nvfp4"
        else:
            raise DeriveError(f"{model}: {name} is stored {dtype}, a layout this deriver does "
                              f"not read")
    return out


def header_width_of(spec: dict[str, Any], model: str):
    """`width_of(prefix)` for the vLLM module `prefix`, answered from the pinned headers: the
    module's own weight, else the shards a fused module loads, else every module under it (a
    routed experts layer holds one weight per expert). A module the headers do not hold, or one
    whose parts are stored at two widths, is refused."""
    widths = {}
    for module, w in header_module_widths(_HEADERS or {}, model).items():
        for old, new in spec["prefix"].items():
            if module.startswith(old):
                module = new + module[len(old):]
                break
        widths[module] = w

    def uniform(found: set, prefix: str):
        if len(found) != 1:
            raise DeriveError(f"{model}: the headers store {prefix} at {sorted(map(str, found))}; "
                              f"one node cannot price both")
        return found.pop()

    def width_of(prefix):
        if prefix in widths:
            return widths[prefix]
        base, _, proj = prefix.rpartition(".")
        shards = FUSED_SHARDS.get(proj)
        if shards:
            names = [f"{base}.{n}" for n in shards]
            if all(n in widths for n in names):
                return uniform({widths[n] for n in names}, prefix)
        under = {w for m, w in widths.items() if m.startswith(prefix + ".")}
        if under:
            return uniform(under, prefix)
        raise DeriveError(f"{model}: the pinned headers hold no weight for {prefix}")
    return width_of


def modelopt_place_widths(kinds: list[dict[str, Any]], stack: dict[str, Any],
                          raw: dict[str, Any], model: str,
                          draft: tuple[str, list[int]] | None = None,
                          drafts: list[tuple[str, list[int]]] | None = None,
                          relabel: dict[int, str] | None = None) -> list[dict[str, Any]]:
    """Give each weight node of a ModelOpt checkpoint the width vLLM stores it at.

    The global width stays the base dtype and a quantized node carries the quantized one,
    as the node-by-node placement of Muse Spark does. Every layer a kind covers is asked,
    and a role the list quantizes on some of those layers and not on others is refused:
    one node cannot price both (a wildcard that excludes a role on some layers only needs
    a layer kind per outcome, which no committed checkpoint states).

    The shared expert's gate/up and down are GEMMs of their own (moe_block), asked at the
    modules `shared` names, so where the list quantizes the routed experts and leaves the
    shared ones alone (Qwen3.5-NVFP4 names `*.mlp.shared_expert.*`) each keeps its own width.
    The router and Qwen's shared-expert gate are GateLinear and ReplicatedLinear built with no
    quant config in every architecture listed here (MOE_FAMILIES), so no exclusion list
    reaches them: they keep the width moe_block gives them.

    Where the caller passes `relabel` (an architecture in MODELOPT_RAGGED_ARCHS, reading a
    MIXED_PRECISION map), a role stored at different widths on different layers of one kind is not
    refused: the kind is split, one kind per distinct outcome. The outcome the most layers share
    keeps the kind's id (the first such, on a tie); each other is named for how it differs,
    `<kind>__<role>_<width>`, a role left at the base width reading `base`. `relabel` is filled
    with the kind id of every decoder layer by index, which the caller turns into the stack.
    Without it, as for a uniform ModelOpt list, such a role is refused.

    `draft`, where given, is (kind id, module indices): a draft kind whose layers the engine
    builds under the architecture's draft_layer prefix at those indices, asked at those
    modules' names. `drafts` lists more than one, for a draft module whose layers are of
    different kinds (NemotronH's MTP: an attention layer, then a MoE layer)."""
    arch = architecture_of(raw, model)
    spec = MODELOPT_MODULES[arch]
    width_of = (header_width_of(spec, model) if _HEADERS is not None
                else modelopt_placed_width(raw, model, arch))
    if width_of(spec["head"]):
        raise DeriveError(f"{model}: the ModelOpt list leaves {spec['head']} quantized; "
                          f"the head is priced at the base width")
    layers_of: dict[str, list[tuple[str, int]]] = {}
    for i, kid in enumerate(expand_stack(stack)):
        layers_of.setdefault(kid, []).append((spec["layer"], i))
    draft_kinds = set()
    for kid, indices in ([draft] if draft else []) + list(drafts or []):
        if "draft_layer" not in spec:
            raise DeriveError(f"{model}: {arch} has no recorded vLLM prefix for its draft layers")
        layers_of[kid] = [(spec["draft_layer"], i) for i in indices]
        draft_kinds.add(kid)

    def name(fmt, i, path, kind, role):
        # A draft module the engine builds outside its draft layer's prefix names its own path.
        whole = spec.get("draft_roles", {}).get(role) if kind["id"] in draft_kinds else None
        return whole.format(i=i) if whole else fmt.format(i=i) + path

    def uniform(kind, role, paths, idx):
        answers = {p: {i: width_of(name(fmt, i, p, kind, role)) for fmt, i in idx} for p in paths}
        flat = {a for per in answers.values() for a in per.values()}
        if len(flat) != 1:
            where = {p: sorted(i for i, a in per.items() if a) for p, per in answers.items()}
            raise DeriveError(
                f"{model}: layer kind {kind['id']!r} runs {role!r} quantized on some "
                f"of its layers and not others (quantized layers by module: {where}); "
                f"one node cannot price both")
        return flat.pop()

    roles = dict(spec["roles"], router=None, shared_expert_gate=None)
    if spec["shared"]:
        # A gated shared expert fuses gate and up (shared_gate_up); NemotronH's is ungated (shared_up).
        up = "shared_gate_up" if spec["shared"][0].endswith("gate_up_proj") else "shared_up"
        roles.update({up: spec["shared"][0], "shared_down": spec["shared"][1]})

    def placed_nodes(kind, idx):
        """The kind's nodes at the widths the layers `idx` store them at; one width a node."""
        nodes = []
        for node in kind["nodes"]:
            role = node.get("role")
            if node["op"] not in ("GEMM", "GroupedGEMM") or not idx:
                nodes.append(node)
                continue
            known = role in roles or (kind["id"] in draft_kinds
                                      and role in spec.get("draft_roles", {}))
            if not known:
                raise DeriveError(f"{model}: {arch} has no recorded vLLM module for the "
                                  f"{role!r} node, so the ModelOpt list cannot place it")
            path = roles.get(role, "")
            if path is None:
                # A parameter rather than a linear: no quantization method reaches it.
                nodes.append(node)
                continue
            placed = uniform(kind, role, [path], idx)
            if placed:
                node = dict(node, weight_dtype=placed)
            nodes.append(node)
        return nodes

    ragged = relabel is not None
    if ragged and arch not in MODELOPT_RAGGED_ARCHS:
        raise DeriveError(f"{model}: {arch} is not read for a map that stores one role at "
                          f"different widths on different layers; only "
                          f"{sorted(MODELOPT_RAGGED_ARCHS)} are")
    out = []
    for kind in kinds:
        idx = layers_of.get(kind["id"], [])
        if not (ragged and idx and kind["id"] not in draft_kinds):
            out.append(dict(kind, nodes=placed_nodes(kind, idx)))
            continue
        # One outcome per distinct tuple of node widths among this kind's layers.
        by_outcome: dict[tuple, tuple[list, list[int]]] = {}
        for one in idx:
            nodes = placed_nodes(kind, [one])
            key = tuple(n.get("weight_dtype") for n in nodes)
            by_outcome.setdefault(key, (nodes, []))[1].append(one[1])
        # max() returns the first of equals, and by_outcome is in first-layer order.
        main = max(by_outcome, key=lambda k: len(by_outcome[k][1]))
        for key, (nodes, layers_at) in by_outcome.items():
            if key == main:
                kid = kind["id"]
            else:
                diff = [f"{n['role']}_{w or 'base'}" for n, w, m in zip(nodes, key, main) if w != m]
                kid = f"{kind['id']}__{'_'.join(diff)}"
            out.append(dict(kind, id=kid, nodes=nodes))
            for i in layers_at:
                relabel[i] = kid
    return out


# Kimi-K3 and K3.1 ship compressed-tensors `mxfp4-pack-quantized` and name every Linear as a
# target, but vLLM rewrites such a block to quant_method "mxfp4" before the model is built
# (KimiK3ForConditionalGenerationConfig, model_executor/models/config.py:414-446@v0.32.0), and
# the MXFP4 config quantizes a FusedMoE's routed experts only: every linear layer gets
# UnquantizedLinearMethod (Mxfp4Config.get_quant_method, quantization/mxfp4.py:91-113). So the
# attention and KDA projections, the dense MLP, the shared experts, the latent projections and
# the head are all BF16 in memory, which the checkpoints' safetensors headers also show: only
# the routed experts' w1/w2/w3 are stored as packed U8.
KIMI_K3_ARCHS = frozenset({"KimiK3ForConditionalGeneration",
                           "KimiK31ForConditionalGeneration"})


def kimi_k3_expert_width(cfg: dict[str, Any], raw: dict[str, Any], model: str) -> str:
    """The width of a Kimi-K3 family checkpoint's routed experts: MXFP4 where the block is
    the one vLLM rewrites to its MXFP4 config, a refusal where it is not (any other block
    stays a compressed-tensors config, which quantizes the linears its ignore list does not
    name, and this handler places no such width)."""
    quant = cfg.get("quantization_config") or raw.get("quantization_config") or {}
    if (str(quant.get("quant_method", "")).lower() != "compressed-tensors"
            or quant.get("format") != "mxfp4-pack-quantized"):
        raise DeriveError(
            f"{model}: the quantization block is not compressed-tensors "
            f"mxfp4-pack-quantized, the one vLLM rewrites to its experts-only MXFP4 config; "
            f"another block quantizes by its own ignore list, which this handler does not place")
    return "mxfp4"


def kimi_k3_place_widths(kinds: list[dict[str, Any]], cfg: dict[str, Any],
                         raw: dict[str, Any], model: str) -> list[dict[str, Any]]:
    """Give the routed experts their width.

    The shared experts are a KimiMLP built with the quant config (model.py:450-470) and so
    unquantized, where the routed experts' FusedMoE is MXFP4. moe_block states them as GEMMs
    of their own, which inherit the global width, the base (weight_dtype)."""
    width = kimi_k3_expert_width(cfg, raw, model)
    out = []
    for kind in kinds:
        nodes = [dict(node, weight_dtype=width)
                 if node.get("op") == "GroupedGEMM" and node.get("role") == "experts" else node
                 for node in kind["nodes"]]
        out.append(dict(kind, nodes=nodes, edges=chain(nodes)))
    return out


def weight_dtype(cfg: dict[str, Any], raw: dict[str, Any], model: str) -> str:
    """Return the graph's dtype name for the model's parameters.

    A quantization block overrides the base dtype: a checkpoint declaring bfloat16
    weights with an fp8 quantization config stores fp8, and pricing it at two bytes
    per parameter would overstate both occupancy and decode-time traffic."""
    quant = raw.get("quantization_config") or cfg.get("quantization_config") or {}
    if isinstance(quant, dict) and quant:
        # Kimi-K3's family quantizes its routed experts and nothing else, whatever the
        # block's Linear target says (see kimi_k3_expert_width); the experts carry the
        # narrow width and the global one is the base.
        if architecture_of(raw, model) in KIMI_K3_ARCHS:
            kimi_k3_expert_width(cfg, raw, model)
            return base_dtype(cfg, raw, model)
        # Ergo's mxfp4 and mxfp8 blocks quantize its routed experts and nothing else
        # (ergo_expert_width); the experts carry the narrow width and the global one is the base.
        if architecture_of(raw, model) == ERGO_ARCH:
            ergo_expert_width(cfg, raw, model)
            return base_dtype(cfg, raw, model)
        # Laguna's NVFP4 block targets routed experts (and, on Laguna-XS, the shared expert) by
        # regex and leaves every other linear at the base width (laguna_widths).
        if architecture_of(raw, model) == LAGUNA_ARCH:
            laguna_quant(raw, cfg, model)
            return base_dtype(cfg, raw, model)
        # MiniMax-M3's MIXED_PRECISION checkpoint: MXFP8 on every linear and NVFP4 on the
        # routed experts. Its linears are the global width and the experts carry the narrow
        # one (minimax_m3_mixed_precision), so this is answered before the generic map below,
        # which would read the same map as Nemotron's and make the global width the base.
        if architecture_of(raw, model) in MINIMAX_M3_ARCHS:
            mixed = minimax_m3_mixed_precision(cfg, raw, model)
            if mixed:
                return mixed["linear"]
        # A checkpoint that enumerates its quantized tensors states a layout rather than
        # a width. The base dtype stays global and the per-tensor widths ride on the
        # nodes they apply to, so the tensors the map IGNORES keep the base.
        if quantized_classes(cfg, model):
            return base_dtype(cfg, raw, model)
        fmt = str(quant.get("quant_method", "")).lower()
        if "nvfp4" in fmt or "modelopt_fp4" in fmt:
            return "nvfp4"
        # ModelOpt states its format as quant_algo beside quant_method "modelopt" and
        # quantizes every module its exclusion list does not name (modelopt_exclusions).
        # Which modules those are is a question about the architecture's module tree, so
        # one global width is right only where a handler answers it node by node
        # (MODELOPT_PER_NODE_ARCHS). Muse Spark's, Kimi-K2.5's and MiniMax-M2's do: the
        # global width is the base, and each node carries NVFP4 where the list leaves its
        # module quantized. Any other architecture is refused rather than priced at the
        # base throughout.
        if (fmt in MODELOPT_METHODS and str(quant.get("quant_algo", "")).upper() == "MIXED_PRECISION"
                and (raw.get("architectures") or [None])[0] in MODELOPT_MIXED_ARCHS):
            # Per module, from quantized_layers (modelopt_placed_width); the global width is
            # the base, as for a uniform layout.
            return base_dtype(cfg, raw, model)
        if fmt == "modelopt_mixed":
            raise DeriveError(f"{model}: quant_method modelopt_mixed picks the algorithm per "
                              f"layer from a quantized_layers map, which this deriver places "
                              f"only under MIXED_PRECISION for {sorted(MODELOPT_MIXED_ARCHS)}")
        if fmt == "modelopt" and quant.get("quant_algo"):
            algo = QUANT_ALGOS.get(str(quant["quant_algo"]).upper())
            if algo is None:
                raise DeriveError(f"{model}: ModelOpt quant_algo {quant['quant_algo']!r} "
                                  f"is not one this deriver maps")
            arch = (raw.get("architectures") or [None])[0]
            if arch not in MODELOPT_PER_NODE_ARCHS:
                raise DeriveError(
                    f"{model}: a ModelOpt {algo} checkpoint quantizes every module its "
                    f"exclusion list does not name; only a handler that places each "
                    f"node's width prices one, and {arch} has none")
            return base_dtype(cfg, raw, model)
        if "fp8" in fmt:
            return "fp8"
        # A mixed-precision block states a width per target set, and no single one is the
        # checkpoint's: glm-5.2-nvfp4-fp8 puts attention at FP8 and every MLP (the routed and
        # shared experts, the bulk of the weight) at NVFP4. The global is the MLP/expert width,
        # which the experts and the dense MLP inherit; the attention group's width rides on its
        # own nodes (ct_place_mixed_precision), which only handler_glm_moe_dsa calls. A block
        # whose architecture has no handler that places the other groups per node, or whose
        # groups do not name exactly one MLP/expert group, is refused rather than priced at a
        # guessed global.
        if str(quant.get("format", "")).lower() == "mixed-precision":
            if architecture_of(raw, model) != "GlmMoeDsaForCausalLM":
                raise DeriveError(
                    f"{model}: a mixed-precision compressed-tensors checkpoint, whose groups "
                    f"only handler_glm_moe_dsa places per node")
            groups = quant.get("config_groups") or {}
            mlp = [g for g in groups.values()
                   if any(ct_matches("model.layers.0.mlp.experts", str(t))
                          for t in (g or {}).get("targets") or ())]
            if len(mlp) != 1:
                raise DeriveError(
                    f"{model}: a mixed-precision checkpoint whose config_groups name "
                    f"{len(mlp)} MLP/expert groups, not one; the global width is ambiguous")
            return ct_group_width(mlp[0], model)[0]
        # A per-group block states the width per tensor set rather than once. The
        # dominant group decides the stored width: a checkpoint holding 49,152 tensors
        # at four bits and 192 at eight is a four-bit checkpoint, and pricing it at the
        # narrower group's minority width would overstate weight traffic.
        groups = quant.get("config_groups")
        if isinstance(groups, dict) and groups:
            widest = None
            for spec in groups.values():
                weights = (spec or {}).get("weights") or {}
                bits = weights.get("num_bits")
                count = len(spec.get("targets") or ())
                if bits is None:
                    continue
                if widest is None or count > widest[1]:
                    widest = (int(bits), count, weights.get("type"),
                              spec.get("format"), weights.get("group_size"))
            if widest is not None:
                bits, _, kind = widest[0], widest[1], widest[2]
                # Two 4-bit float formats ship in these checkpoints and they are not
                # interchangeable: NVFP4 shares an FP8 scale over 16 elements, MXFP4 an
                # E8M0 scale over 32. The format string distinguishes them; a 4-bit
                # float with no format named is ambiguous and raises.
                if bits == 4 and kind == "float":
                    fmt_name = str(widest[3] or quant.get("format") or "").lower()
                    if "mxfp4" in fmt_name:
                        return "mxfp4"
                    if "nvfp4" in fmt_name:
                        return "nvfp4"
                    if widest[4] == 16:
                        return "nvfp4"
                    if widest[4] == 32:
                        return "mxfp4"
                    raise DeriveError(
                        f"{model}: a 4-bit float weight group names no format and has "
                        f"group_size {widest[4]!r}; NVFP4 and MXFP4 cannot be told apart"
                    )
                if bits == 8 and kind == "float":
                    return "fp8"
                if bits == 8 and kind == "int":
                    return "int8"
                # A 4-bit INT group needs no format string to disambiguate, unlike the
                # 4-bit floats above: there is one integer grid, and the per-group scale
                # count follows group_size rather than being fixed by the format. Kimi-K2.5
                # ships this as num_bits 4, type "int", group_size 32.
                if bits == 4 and kind == "int":
                    return "int4"
                raise DeriveError(
                    f"{model}: a {bits}-bit {kind!r} weight group has no dtype in this "
                    f"schema's vocabulary"
                )
        weight_block = quant.get("weight_block_size")
        if fmt == "compressed-tensors" and weight_block:
            return "fp8"
        # A quant_method that names the format outright needs no group widths, because the
        # name fixes them: MXFP4 is 32-element groups with an E8M0 scale and NVFP4 is
        # 16-element with an FP8 scale, by definition of each format. gpt-oss declares
        # `quant_method: mxfp4` with no config_groups at all.
        #
        # Only these two are accepted by name. A method whose name does not fix a width --
        # "compressed-tensors" is the case in hand -- still needs its groups, which is why
        # this sits after that branch rather than before it.
        if fmt in ("mxfp4", "nvfp4"):
            # ...but only where it covers the whole checkpoint. modules_to_not_convert
            # names the tensor sets the method LEAVES ALONE, and gpt-oss excludes
            # self_attn, the router, the embeddings and lm_head -- so MXFP4 there is the
            # expert weights only, and returning it as the global width prices every
            # attention projection and the head at 4 bits instead of 16. The quantized
            # scope is carried on the expert node instead, the same way an expert_dtype
            # narrower than the global width is.
            if quant.get("modules_to_not_convert"):
                return base_dtype(cfg, raw, model)
            return fmt
        if fmt:
            raise DeriveError(
                f"{model}: quant_method {fmt!r} with no group widths; the deriver "
                f"cannot infer the stored width"
            )
    return base_dtype(cfg, raw, model)


# The width a partially-quantized checkpoint stores its UNQUANTIZED tensors in, for a
# config that states no dtype at all. gpt-oss is the case in hand: it declares neither
# torch_dtype nor dtype, and its quantization_config covers only the experts, so the
# non-expert width has to come from somewhere. OpenAI's model card and the InferenceX
# descriptor this catalog cites for the model both state BF16 for those tensors.
# Recorded per model rather than defaulted, because a default here would silently price
# every future dtype-less config at two bytes.
# Bytes per element, for the widths an activation tensor is stored in. Only the dtypes
# that can carry activations are listed: this sizes elementwise traffic, not weights, so
# the sub-byte quantized formats have no entry rather than a fractional one.
DTYPE_WIDTHS = {
    "fp32": 4,
    "bf16": 2,
    "fp16": 2,
    "fp8": 1,
}


UNQUANTIZED_BASE = {
    "gpt-oss-120b": "bf16",
    "gpt-oss-20b": "bf16",
    # MiniMax-M2.5 states no dtype; its safetensors headers (revision f710177d) store the
    # tensors its fp8 block leaves alone -- lm_head, embed_tokens and the norms -- BF16.
    "minimax-m2.5": "bf16",
    # Beam-1.0-501B-A23B and its FP8 checkpoint state no dtype. vLLM then takes the widest dtype
    # the safetensors headers hold (get_torch_dtype, transformers_utils/
    # model_arch_config_convertor.py:213-243@3b3ffc97: common_broadcastable_dtype of the
    # parameters' dtypes), F32 here, and serves an F32 model at the platform's preferred dtype,
    # bf16 on CUDA (_resolve_auto_dtype, config/model.py:2729-2730@3b3ffc97). The provider's API
    # record of each pinned revision counts the stored parameters: BF16 501,203,374,528 and F32
    # 64,237,824 (the routers and their score biases) at 26ffcbfd; BF16 1,556,910,528, F8_E4M3
    # 499,646,464,000 and F32 64,237,824 at a94a8140.
    "beam-1.0-501b-a23b": "bf16",
    "beam-1.0-501b-a23b-fp8": "bf16",
}

# The widths that are not a quantized format: a node stored at one of them is unquantized.
UNQUANTIZED_WIDTHS = frozenset({"bf16", "fp16", "fp32"})


def int_group_scale(cfg: dict[str, Any], raw: dict[str, Any],
                    model: str) -> dict[str, int] | None:
    """The resident scale of an integer group-quantized checkpoint, or None.

    An INT format fixes no scale layout (blis-schemas DType.IntrinsicScale), so a W4A16
    checkpoint's scales are resident only if the graph states them. compressed-tensors
    WNA16 allocates one scale per group_size weights in params_dtype, the model's BF16
    (w13_weight_scale / w2_weight_scale, compressed_tensors_moe_wna16.py:282-310 at
    v0.31.0). On Kimi-K2.5 at group 32 that is 1/16 B a parameter, 7.4 GiB a rank at TP8,
    which the KV pool otherwise absorbs."""
    quant = raw.get("quantization_config") or cfg.get("quantization_config") or {}
    if "compressed-tensors" not in str(quant.get("quant_method", "")).lower():
        return None
    groups = [(s or {}).get("weights") or {}
              for s in (quant.get("config_groups") or {}).values()]
    ints = [w for w in groups if w.get("type") == "int" and w.get("strategy") == "group"]
    if not ints:
        return None
    sizes = {int(w.get("group_size") or 0) for w in ints}
    if len(sizes) != 1 or min(sizes) < 1:
        raise DeriveError(f"{model}: integer weight groups state group sizes "
                          f"{sorted(sizes)}; one resident scale layout cannot hold them")
    return {"elements": sizes.pop(), "bytes": DTYPE_WIDTHS[base_dtype(cfg, raw, model)]}


def mxfp8_scale(cfg: dict[str, Any], raw: dict[str, Any], model: str) -> dict[str, int] | None:
    """The resident scale of an MXFP8 checkpoint, or None.

    MiniMax's `quant_method: mxfp8` checkpoints are read as ModelOpt MXFP8 (ModelOptMxFp8Config,
    vllm/model_executor/layers/quantization/modelopt.py:1215-1222@v0.32.0): E4M3 weights with a
    per-32-block E8M0 scale ("MXFP8: e4m3 weights with per-32-block e8m0 scales", :150;
    MXFP8_BLOCK_SIZE 32 and MXFP8_SCALE_DTYPE uint8, utils/mxfp8_utils.py:10-11). DType.Bytes
    is payload alone and fp8 defines no scale layout of its own, so without this the graph
    leaves out one byte in 32 of every fp8 weight, 3.1% (the checkpoint's `weight_scale_inv`
    tensors are U8 [rows, columns / 32]). A block other than 1 x 32 is refused, as is a scale
    layout the config does not state."""
    quant = raw.get("quantization_config") or cfg.get("quantization_config") or {}
    if (architecture_of(raw, model) in MINIMAX_M3_ARCHS
            and minimax_m3_mixed_precision(cfg, raw, model)):
        # Every linear of the mixed-precision checkpoint is MXFP8 (ModelOptMxFp8Config, the
        # method ModelOptMixedPrecisionConfig builds for the algorithm; its linear method
        # allocates a scale of input_size / MXFP8_BLOCK_SIZE per row, modelopt.py:2279-2326);
        # the pinned headers store them F8_E4M3 with a U8 scale of columns / 32.
        return {"elements": 32, "bytes": 1}
    if architecture_of(raw, model) == ERGO_ARCH:
        # Ergo's MXFP8 is its routed experts' alone, and the expert node states the scale
        # (ergo_expert_width); the global width is the bf16 base, which holds no scale.
        return None
    if str(quant.get("quant_method", "")).lower() != "mxfp8":
        return None
    block = quant.get("weight_block_size")
    if block != [1, 32]:
        raise DeriveError(f"{model}: an mxfp8 checkpoint states weight_block_size {block!r}; "
                          f"MXFP8 is a 1 x 32 block with one E8M0 scale byte")
    return {"elements": 32, "bytes": 1}


# Architectures whose block-FP8 scales are not the generic Fp8Config layout. DeepSeek-V4's own
# quantization config resolves the linear scales' dtype per checkpoint (is_scale_e8m0, UE8M0 for
# an FP4-expert checkpoint, float32 for an FP8-expert one, vllm/models/deepseek_v4/quant_config.py:
# 111-115@v0.33.0), and the V4 handlers state their own layout.
# Inkling-2's MXFP8 checkpoint (quant_method fp8, weight_block_size [1, 32], scale_fmt ue8m0) is read by
# its own loader (vllm/models/inkling2/nvidia/ops/mxfp8.py@3b3ffc97), and the handler places each layer's
# expert width from the pinned shard headers.
BLOCK_FP8_OWN_SCALE_ARCHS = frozenset({"DeepseekV4ForCausalLM", "DeepseekV41ForCausalLM",
                                       "Inkling2ForConditionalGeneration"})


def block_fp8_scale(cfg: dict[str, Any], raw: dict[str, Any], model: str) -> dict[str, int] | None:
    """The resident scale of a block-scaled FP8 checkpoint, or None.

    `quant_method: fp8` with a `weight_block_size` is vLLM's Fp8Config block path: each linear
    holds `weight_scale_inv`, one float32 per block, ceil(N / block_n) x ceil(K / block_k) of them
    (create_fp8_scale_parameter, utils/fp8_utils.py:1396-1425@v0.33.0, dtype float32 unless the
    config's is_scale_e8m0 says otherwise; fp8.py:322-339). With the 128 x 128 block that is
    16384 elements to a 4-byte scale. The kernel reads the element count to tell this layout
    from a per-tensor FP8 weight (inference-sim/inference-sim#2463). A block that is not square
    128 has no kernel form, so it is refused rather than priced as 128 x 128."""
    quant = raw.get("quantization_config") or cfg.get("quantization_config") or {}
    if str(quant.get("quant_method", "")).lower() == "compressed-tensors":
        # CompressedTensorsW8A8Fp8 with the BLOCK strategy allocates the same float32 scale per
        # block (create_fp8_scale_parameter with no scale_dtype, schemes/compressed_tensors_w8a8_fp8.py:
        # 100-149@3b3ffc97), so a group of 8-bit float weights in 128 x 128 blocks holds it too.
        groups = [((g or {}).get("weights") or {}) for g in (quant.get("config_groups") or {}).values()]
        if any((w.get("num_bits"), w.get("type"), w.get("strategy")) != (8, "float", "block") for w in groups):
            # A map that mixes block FP8 with another width (glm-5.2-nvfp4-fp8: attention at block
            # FP8, every MLP NVFP4) is not a block-FP8 checkpoint; its widths are placed per
            # module, and the global width is not fp8.
            return None
        for w in groups:
            if (w.get("num_bits"), w.get("type"), w.get("strategy")) == (8, "float", "block"):
                if w.get("block_structure") != [128, 128]:
                    raise DeriveError(f"{model}: block-FP8 block_structure {w.get('block_structure')!r}; "
                                      f"only the 128 x 128 block has a kernel form")
                return {"elements": 128 * 128, "bytes": 4}
        return None
    if str(quant.get("quant_method", "")).lower() != "fp8" or not quant.get("weight_block_size"):
        return None
    if architecture_of(raw, model) in BLOCK_FP8_OWN_SCALE_ARCHS:
        return None
    if quant.get("scale_fmt"):
        raise DeriveError(f"{model}: block-FP8 states scale_fmt {quant['scale_fmt']!r}; the "
                          f"generic Fp8Config path reads float32 scales, so another format is "
                          f"not priced here")
    block = quant["weight_block_size"]
    if block != [128, 128]:
        raise DeriveError(f"{model}: block-FP8 weight_block_size {block!r}; only the 128 x 128 "
                          f"block has a kernel form")
    return {"elements": 128 * 128, "bytes": 4}


def base_dtype(cfg: dict[str, Any], raw: dict[str, Any], model: str) -> str:
    """The parameter dtype the engines serve under dtype=auto, ignoring any quantization block."""
    declared = pick(cfg, "dtype") or pick(raw, "dtype")
    if declared is None:
        known = UNQUANTIZED_BASE.get(model)
        if known:
            return known
        raise DeriveError(f"{model}: no dtype declared")
    name = DTYPES.get(str(declared).lower())
    if name is None:
        raise DeriveError(f"{model}: unrecognized dtype {declared!r}")
    # A float32 checkpoint is served at 2 bytes under dtype=auto: vLLM downcasts it to the
    # platform's preferred dtype, bf16 on CUDA (_resolve_auto_dtype,
    # vllm/config/model.py:2728-2730@3b3ffc97), SGLang to fp16, the same width
    # (_get_and_verify_dtype, python/sglang/srt/configs/model_config.py:2566-2582@c4af57ff).
    # The bf16 label is vLLM's; an SGLang lowering of an fp32 checkpoint would need fp16.
    if name == "fp32":
        return "bf16"
    return name


def draft_aux_hidden_state_layers(hf: dict[str, Any], model: str, target_layers: int,
                                  states: int | None = None) -> list[int]:
    """The target layers a drafter reads, as the engine resolves them from its config.

    The ids are in the engine's capture convention, which the graph's
    speculator.aux_hidden_state_layers states: L is the state entering decoder layer L, 0
    the embedding output, the layer count the last layer's output. vLLM reads, in order,
    eagle_aux_hidden_state_layer_ids as-is; dflash_config.target_layer_ids plus one;
    dspark_target_layer_ids as-is for model_type deepseek_v41 and plus one otherwise; the
    dense-DSpark top-level target_layer_ids plus one; then dflash_config or eagle_config
    layer_ids as-is (get_eagle3_aux_layers_from_config,
    vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py:100-137@v0.32.0, unchanged at
    :49-86@3b3ffc97). A config naming none of them falls back to a per-model
    default, which no graph can read from a config, so that is refused.

    The engine sorts and deduplicates the ids (_set_aux_hidden_state_layers,
    model_executor/models/interfaces.py:1577-1578@v0.32.0); a repeat would leave the
    drafter's input projection, sized for one state per listed layer, a state short, so
    a repeat is refused rather than collapsed. `hf` is the drafter's config as the engine
    sees it, flattened; `states`, where given, is how many states the drafter consumes.
    The upper bound is checked here because the schema cannot check it on a drafter
    graph, which does not hold its target's layer count."""
    def entries(key, ids):
        out = []
        for i in ids:
            if isinstance(i, bool) or not isinstance(i, int):
                raise DeriveError(f"{model}: {key} entry {i!r} is not a layer id")
            out.append(i)
        return out

    ids: list[int] | None = None
    if hf.get("eagle_aux_hidden_state_layer_ids"):
        ids = entries("eagle_aux_hidden_state_layer_ids",
                      hf["eagle_aux_hidden_state_layer_ids"])
    dflash = hf.get("dflash_config")
    if not ids and isinstance(dflash, dict) and dflash:
        ids = [i + 1 for i in entries("dflash_config.target_layer_ids",
                                      dflash.get("target_layer_ids") or ())]
    if not ids and hf.get("dspark_target_layer_ids"):
        ds = entries("dspark_target_layer_ids", hf["dspark_target_layer_ids"])
        ids = ds if hf.get("model_type") == "deepseek_v41" else [i + 1 for i in ds]
    if not ids and hf.get("target_layer_ids"):
        ids = [i + 1 for i in entries("target_layer_ids", hf["target_layer_ids"])]
    if not ids:
        for name in ("dflash_config", "eagle_config"):
            sub = hf.get(name)
            if isinstance(sub, dict) and sub.get("layer_ids"):
                ids = entries(f"{name}.layer_ids", sub["layer_ids"])
                break
    if not ids:
        raise DeriveError(f"{model}: the drafter names no target layers to read; the "
                          f"engine would fall back to a per-model default")
    ids = sorted(ids)
    if len(set(ids)) != len(ids):
        raise DeriveError(f"{model}: aux hidden-state layers {ids} repeat a capture point; "
                          f"the ids must be strictly increasing")
    if ids[0] < 0 or ids[-1] > target_layers:
        raise DeriveError(f"{model}: aux hidden-state layers {ids} reach past the target's "
                          f"{target_layers} layers")
    if states is not None and len(ids) != states:
        raise DeriveError(f"{model}: the engine captures {len(ids)} states {ids}, and the "
                          f"drafter's input projection takes {states}")
    return ids


def head_dim(cfg: dict[str, Any], model: str) -> int:
    """Return the attention head dimension.

    Stated where the config says so. Derived as hidden over head count otherwise,
    which is what an engine does and what nine committed configs require."""
    stated = pick(cfg, "head_dim")
    if stated:
        return int(stated)
    hidden = int(require(cfg, "hidden_size", model))
    heads = int(require(cfg, "num_q_heads", model))
    if hidden % heads:
        raise DeriveError(
            f"{model}: hidden_size {hidden} is not divisible by {heads} heads and no "
            f"head_dim is stated"
        )
    return hidden // heads


# --- Node builders --------------------------------------------------------------
# Each returns one primitive with the shape parameters that primitive prices, and
# nothing else. A parameter a node's op does not price is rejected by the schema, so
# the builders keep the unions honest rather than relying on review.


def norm(role: str) -> dict[str, Any]:
    return {"op": "Elementwise", "role": role}


def gemm(role: str, n: int, k: int) -> dict[str, Any]:
    return {"op": "GEMM", "role": role, "n": int(n), "k": int(k)}


def attention(cfg: dict[str, Any], model: str, *, kind: str | None = None,
              window: int | None = None, compress_ratio: int | None = None,
              index_topk: int | None = None,
              latent_width: int | None = None) -> dict[str, Any]:
    """Build the attention node, choosing the kind from the config's own evidence.

    `latent_width` is the per-token cache width for a family that states it directly
    rather than as kv_lora_rank + rope. `compress_ratio` and `index_topk` are the two
    bounds a sparse latent read can carry, and a layer may carry both: the positions it
    reads are the union of its sliding window and its compressed stream, so `window`
    is not an alternative to either."""
    nq = int(require(cfg, "num_q_heads", model))
    lora = pick(cfg, "kv_lora_rank")

    if kind is None:
        if lora:
            # Every layer of a DSA model reads a top-k, including the ones that build no
            # indexer. vLLM constructs the shared MLA module with use_sparse=True on
            # every layer and passes the common topk_indices_buffer
            # (deepseek_v32/attention.py:202-218), which mla_attention.py:564-566 states
            # outright: "Sparse MLA reads top-k indices from a shared buffer. Pass it
            # explicitly so backbone 'skip' layers (indexer=None) still find it." So a
            # skipped layer omits the SCORING work, not the bounded read -- making it
            # plain mla would overprice its main KV read as unbounded.
            kind = "sparse_mla" if pick(cfg, "index_topk") else "mla"
        elif window:
            kind = "swa"
        else:
            kind = "gqa"

    node: dict[str, Any] = {"op": "Attention", "holds_engine_kv": True, "kind": kind, "n_q": nq}

    if latent_width is not None:
        # A family that states the per-token latent width inclusively, so there is no
        # lora rank to add a rope width to. DeepSeek-V4 is the case in hand: its
        # head_dim already contains qk_rope_head_dim, which is why the branch below
        # cannot size it.
        if kind not in ("mla", "sparse_mla"):
            raise DeriveError(
                f"{model}: a latent width was given for attention kind {kind!r}, which "
                f"stores no latent cache")
        node["n_kv"] = 1
        node["d_h"] = int(latent_width)
        node["qk_rope_head_dim"] = int(require(cfg, "qk_rope_head_dim", model))
        if window:
            node["window"] = int(window)
        if index_topk:
            node["index_topk"] = int(index_topk)
        if compress_ratio:
            node["compress_ratio"] = int(compress_ratio)
        # A window alone bounds a sparse read too: DeepSeek-V4.1's ratio-0 layers run
        # the sparse FlashMLA kernel over their window and nothing else
        # (deepseek_v41/nvidia/flashmla.py:218-246), which https://github.com/inference-sim/blis-schemas/issues/55 admits.
        if kind == "sparse_mla" and not (index_topk or compress_ratio or window):
            raise DeriveError(
                f"{model}: a sparse latent read bounded by no top-k selection, "
                f"compressed stream or window describes no real layer")
        return node

    if kind in ("mla", "sparse_mla"):
        # A latent cache holds one vector per token, so the engine pins the KV head
        # count to one whatever the config's num_key_value_heads says. The per-token
        # width is the latent rank plus the RoPE dimension, which is what the cache
        # stores and therefore what a cost model reads.
        nope = int(pick(cfg, "qk_nope_head_dim") or 0)
        rope = int(pick(cfg, "qk_rope_head_dim") or 0)
        # A NoPE variant states it: GLM-5.3-Flash sets mla_use_nope with
        # qk_rope_head_dim 0, so its latent cache holds the rank alone and the width
        # below is correct at rope == 0. Absent that declaration a zero is a missing
        # field rather than a stated one, and accepting it would silently understate
        # every per-token cache read, so the two cases are kept apart.
        if not rope and not cfg.get("mla_use_nope"):
            raise DeriveError(f"{model}: latent attention with no qk_rope_head_dim")
        node["n_kv"] = 1
        node["d_h"] = int(lora) + rope
        node["kv_lora_rank"] = int(lora)
        node["qk_rope_head_dim"] = rope
        if kind == "sparse_mla":
            node["index_topk"] = int(pick(cfg, "index_topk"))
        # nope is the query-side width; it does not enter the cache. It does set the width of the
        # multi-head form vLLM prefills a dense latent layer in (MLACommonImpl.forward_mha,
        # vllm/model_executor/layers/attention/mla_attention.py at v0.33.0): q and k are nope + rope
        # wide, v is v_head_dim wide, against the cache width d_h that decode's absorbed form runs
        # at. An mla node states both so a cost model prices prefill attention at them; sparse_mla
        # runs another kernel and states neither.
        if kind == "mla" and nope > 0:
            node["prefill_qk_head_dim"] = nope + rope
            node["prefill_v_head_dim"] = int(pick(cfg, "v_head_dim") or nope)
    else:
        # Read only here: a latent cache pins the head count to one above, and a latent config
        # may state none (Sarvam-105B's declares no num_key_value_heads).
        node["n_kv"] = int(require(cfg, "num_kv_heads", model))
        node["d_h"] = head_dim(cfg, model)
        if kind == "swa":
            if not window:
                raise DeriveError(f"{model}: sliding-window attention with no window")
            node["window"] = int(window)
    return node


def dense_mlp(cfg: dict[str, Any], model: str, hidden: int) -> list[dict[str, Any]]:
    """Two GEMMs for a gated MLP: the fused gate-and-up projection, then the down.

    The gate and up projections are one kernel in every engine that matters, so they
    are one node at twice the inner width rather than two nodes."""
    ffn = int(require(cfg, "ffn_size", model))
    return [
        gemm("mlp_gate_up", 2 * ffn, hidden),
        gemm("mlp_down", hidden, ffn),
    ]


# A checkpoint storing its routed experts at a different width from the rest states it in
# expert_dtype, and vLLM resolves that NAME rather than reading it as a dtype:
# models/deepseek_v4/quant_config.py documents "fp4" as MXFP4 experts with ue8m0 scales
# and "fp8" as FP8-block experts, the linear and attention layers being FP8 block either
# way. So this mapping is vLLM's, not an inference from the string.
EXPERT_DTYPES = {
    "fp4": "mxfp4",
    "fp8": "fp8",
}


def moe(cfg: dict[str, Any], model: str, hidden: int) -> dict[str, Any]:
    """Build the grouped-GEMM node for a routed expert layer."""
    experts = int(require(cfg, "num_experts", model))
    top_k = int(require(cfg, "top_k", model))
    inner = pick(cfg, "moe_ffn_size") or require(cfg, "ffn_size", model)
    node: dict[str, Any] = {
        "op": "GroupedGEMM",
        "shared": False,
        "role": "experts",
        "n": int(inner),
        "k": hidden,
        "experts": experts,
        "top_k": top_k,
    }
    # The expert width where the checkpoint states one, which is not always the global
    # weight dtype. DeepSeek-V4-Pro declares expert_dtype fp4 beside an fp8
    # quantization_config: pricing its 384 experts at the global width doubles them from
    # 720 GiB to 1,441 GiB, which puts 180 GiB per rank on a 141 GiB H200 and makes a
    # deployment InferenceX ran at tp=8 on 8 GPUs look impossible. An unrecognized value
    # raises rather than falling back to the global width: falling back is the bug.
    # A method that quantizes only part of the checkpoint leaves the global width at the
    # unquantized base, so the experts -- which ARE quantized -- carry the narrow width
    # here. The mirror of the expert_dtype case below: there the experts are narrower
    # than a global that is itself quantized; here they are the only narrow thing.
    quant = raw_quant(cfg, model)
    if quant:
        fmt = str(quant.get("quant_method", "")).lower()
        if fmt in ("mxfp4", "nvfp4") and quant.get("modules_to_not_convert"):
            node["weight_dtype"] = fmt
    classes = quantized_classes(cfg, model)
    if classes.get("routed_experts"):
        node["weight_dtype"] = classes["routed_experts"]

    expert_dtype = cfg.get("expert_dtype")
    if expert_dtype is not None:
        mapped = EXPERT_DTYPES.get(str(expert_dtype))
        if mapped is None:
            raise DeriveError(
                f"{model}: expert_dtype {expert_dtype!r} is not one this deriver maps; "
                f"add it to EXPERT_DTYPES with the width vLLM resolves it to rather "
                f"than letting the global dtype stand in"
            )
        if mapped != DTYPES.get(str(pick(cfg, "dtype") or "").lower()):
            node["weight_dtype"] = mapped

    latent = pick(cfg, "moe_latent_size")
    if latent:
        # A projection to a narrower space runs before the routed experts, so the
        # expert matmul's K is the latent width rather than the model's hidden size.
        # It changes the expert FLOP count and the dispatch volume together.
        node["latent_size"] = int(latent)
    return node


# How vLLM (at 3b3ffc97, its pin) builds each routed-MoE family's router and shared experts
# on NVIDIA parts, for moe_block. Every family's router is a GateLinear, a ReplicatedLinear
# (vllm/model_executor/layers/fused_moe/router/gate_linear.py:25-26@3b3ffc97): one GEMM of
# [experts x hidden], whole on every rank, launched by the model or by the MoE runner before
# routing. What differs is the width its weight is resident at:
#   "base"    built with no quant config and no params_dtype, so at the model dtype;
#   "fp32"    built with params_dtype float32;
#   "global"  given the model's quant config, so quantized as its linears are.
# `shared` is how the shared expert's MLP is built where the config states one: "gated" is
# a MergedColumnParallelLinear gate/up, a SiluAndMul and a RowParallelLinear down, "ungated"
# a ColumnParallelLinear up, the activation and the down (Nemotron-H's relu2). In every
# family it is passed to FusedMoE as `shared_experts` (or run beside it) with
# reduce_results=False, so its partial joins the routed experts' reduction; vLLM fuses it
# into the routed kernel only under ROCm AITER (resolve_layer_fused_shared_expert,
# layers/fused_moe/utils.py:67-164@3b3ffc97, which reads rocm_aiter_ops and returns False on
# CUDA), so on NVIDIA parts its GEMMs and activation are launches of their own. Whether it
# runs on the auxiliary stream beside the routed experts (SharedExperts,
# runner/shared_experts.py:120-140@3b3ffc97, below VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD)
# is scheduling, the engine's to state. `shared_gate` is Qwen's sigmoid expert gate, a
# ReplicatedLinear [1 x hidden] built with no quant config and applied to the shared expert's
# output (qwen3_next.py:215-221@3b3ffc97; on the Transformers backend, which now serves
# Qwen2-MoE, MoEBlockFuser.shared_expert_gate, transformers/fusers/moe.py:498-513@3b3ffc97).
# `router_counts_shared` is Inkling's gate, which scores the routed and the sink experts in
# one matrix. `implied_shared` is a shared expert the model class always builds although the
# config states no count, as (count, config key of its inner width).
#
# The routing selection itself (top-k, grouped top-k) is not a node: whether it is its own
# launch depends on the experts backend vLLM resolves (MoERunner hands router_logits to a
# monolithic TRT-LLM kernel, and runs router.select_experts first for a modular one or, under
# data parallelism with padded rows, for a monolithic kernel that takes precomputed routing,
# runner/moe_runner.py:647-692@3b3ffc97), which is lowering (SUB-15, X3) and stays in the
# GroupedGEMM primitive's launch count; inference-sim/inference-sim#2649 lowers it per backend.
MOE_FAMILIES: dict[str, dict[str, Any]] = {
    # Inkling2MoE: a GateLinear-style router at the model dtype, no shared expert (n_shared_experts 0).
    "Inkling2ForConditionalGeneration": {"router": "base", "shared": "gated"},
    # MistralLarge4MoE (vllm/models/mistral/nvidia/moe.py@3b3ffc97): the router is a
    # GateLinear(out_dtype=float32) built with no quant config, so its weight is at the model
    # dtype; the shared expert is a gated SiLU MLP of the routed expert's width.
    "PixtralForConditionalGeneration": {"router": "base", "shared": "gated"},
    # HYV3MoE (hy_v3.py@3b3ffc97): a ReplicatedLinear gate in float32, one gated-SiLU shared
    # expert of the routed expert's width (num_shared_experts 1).
    "HYV3ForCausalLM": {"router": "fp32", "shared": "gated"},
    # HYV4FlashMoE (vllm/models/hy_v4_flash/nvidia/moe.py@3b3ffc97) routes with hy_v4's
    # GateLinear, fp32 parameters and fp32 out (hy_v4 nvidia/moe.py:114-120), and runs one gated
    # SiLU shared expert (n_shared_experts 1) on the un-projected hidden states.
    "HYV4FlashForConditionalGeneration": {"router": "fp32", "shared": "gated"},
    # Glm4MoE (vllm/model_executor/models/glm4_moe.py@v0.33.0:141-147, 165-181): a GateLinear with
    # params_dtype and out_dtype float32, and n_shared_experts Glm4MoeMLPs of width
    # moe_intermediate_size (a gated SiLU MLP, folded into one MLP of n_shared x that width).
    "Glm4MoeForCausalLM": {"router": "fp32", "shared": "gated"},
    # LagunaMoE (vllm/model_executor/models/laguna.py@v0.33.0:100-229): a GateLinear built with no
    # quant config and no dtype override, so at the model dtype, and a gated-SiLU shared expert
    # (LagunaMLP) where shared_expert_intermediate_size is positive.
    "LagunaForCausalLM": {"router": "base", "shared": "gated"},
    # BeamSparseMoeBlock (vllm/models/beam/nvidia/moe.py:64-110@3b3ffc97): a GateLinear with
    # params_dtype and out_dtype float32 and no quant config, and no shared expert
    # (num_shared_experts 0, model.py:430).
    "BeamForCausalLM": {"router": "fp32", "shared": "gated"},
    # MiMoV2MoE (mimo_v2.py@3b3ffc97): a ReplicatedLinear gate at moe_router_dtype (handler_mimo_v2
    # states it), and no shared expert (n_shared_experts is null).
    "MiMoV2ForCausalLM": {"router": "base", "shared": "gated"},
    # DeepseekV2MoE (model_executor/models/deepseek_v2.py:320-326, 359-372). Kimi-K2.5's text
    # decoder is the same class (kimi_k25.py), and GLM-5's DSA family builds it too
    # (vllm/models/deepseek_v32/nvidia/model.py:98-104).
    "DeepseekV2ForCausalLM": {"router": "base", "shared": "gated"},
    "DeepseekV3ForCausalLM": {"router": "base", "shared": "gated"},
    # Sarvam-105B runs on the Transformers backend (registry.py:833@3b3ffc97): vLLM builds
    # Transformers' DeepseekV3MoE, whose router weight is an fp32 parameter
    # (DeepseekV3TopkRouter, models/deepseek_v3/modeling_deepseek_v3.py:119-157 at Transformers
    # v5.25.1, commit 377606c5730cb01c00c9e45b2a64849c94caac4e, the release vLLM tests with,
    # requirements/test/cuda.in:43@3b3ffc97). The MoE fuser rebuilds it as a GateLinear with
    # params_dtype the HF weight's dtype (transformers/fusers/moe.py:479-496@3b3ffc97), so the
    # router is resident and read at fp32. The shared expert is DeepseekV3MLP of
    # moe_intermediate_size x n_shared_experts, a gated SiLU MLP (modeling_deepseek_v3.py:
    # 103-116, 200-221), passed to the fused MoE as its shared experts (transformers/moe.py:
    # 476-489@3b3ffc97).
    "SarvamMLAForCausalLM": {"router": "fp32", "shared": "gated"},
    "KimiK25ForConditionalGeneration": {"router": "base", "shared": "gated"},
    "GlmMoeDsaForCausalLM": {"router": "base", "shared": "gated"},
    # Glm5NextMoE (vllm/models/glm5next/common/model.py:250-255, 283-297).
    "Glm5NextForConditionalGeneration": {"router": "base", "shared": "gated"},
    # KimiMoE (vllm/models/kimi_k3/nvidia/model.py:437-443, 450-470): the shared experts read
    # the un-projected hidden states (:681-689).
    "KimiK3ForConditionalGeneration": {"router": "base", "shared": "gated"},
    "KimiK31ForConditionalGeneration": {"router": "base", "shared": "gated"},
    # LongcatMoe (longcat_flash.py:152-239@3b3ffc97): a GateLinear in float32 over the routed and
    # the zero-computation experts together (LongcatRouter, :124-152), and no shared expert.
    "LongcatFlashNgramForCausalLM": {"router": "fp32", "shared": "gated",
                                     "router_counts_zero_experts": True},
    # MixtralMoE and GraniteMoeMoE pass the model's params_dtype (mixtral.py:111-116,
    # granitemoe.py:99-104); neither has a shared expert.
    "MixtralForCausalLM": {"router": "base", "shared": "gated"},
    "GraniteMoeForCausalLM": {"router": "base", "shared": "gated"},
    # Qwen3MoeSparseMoeBlock gives the gate the quant config (qwen3_moe.py:170-175) and builds
    # a shared expert with its sigmoid gate where the config states one (:183-201).
    "Qwen3MoeForCausalLM": {"router": "global", "shared": "gated", "shared_gate": True},
    # Qwen3NextSparseMoeBlock (qwen3_next.py:191-221), which Qwen3.5-MoE builds
    # (qwen3_5.py:173).
    "Qwen3_5MoeForConditionalGeneration": {"router": "base", "shared": "gated",
                                           "shared_gate": True},
    # Qwen4ExpSparseMoeBlock is Qwen3NextSparseMoeBlock (nvidia/model.py:253-261@v0.33.0).
    "Qwen4ExpForConditionalGeneration": {"router": "base", "shared": "gated", "shared_gate": True},
    # Llama4MoE always builds one shared expert, a LlamaMLP at config.intermediate_size
    # (llama4.py:100-116, 125).
    "Llama4ForConditionalGeneration": {"router": "base", "shared": "gated",
                                       "implied_shared": (1, "intermediate_size")},
    # GptOssMoE's router carries a bias, which holds no per-token weight read worth a node
    # (gpt_oss.py:382-388); no shared expert.
    "GptOssForCausalLM": {"router": "base", "shared": "gated"},
    "MiniMaxM2ForCausalLM": {"router": "fp32", "shared": "gated"},   # minimax_m2.py:110-117
    # MiniMaxM3MoE (vllm/models/minimax_m3/nvidia/model.py:232-249).
    "MiniMaxM3SparseForCausalLM": {"router": "fp32", "shared": "gated"},
    "MiniMaxM3SparseForConditionalGeneration": {"router": "fp32", "shared": "gated"},
    # NemotronHMoE: the gate asks for fp32 compute, which keeps bf16 weights wherever a
    # specialized router kernel runs (every Hopper and Blackwell part, gate_linear.py:83-93),
    # and the shared expert is a NemotronHMLP, up and down around relu2 (nemotron_h.py:91-130,
    # 159-165, 179-194).
    "NemotronHForCausalLM": {"router": "base", "shared": "ungated"},
    # InklingGate scores routed and sink experts together, [routed + shared, hidden] at the
    # model dtype; the sink experts are one stacked gate/up GEMM, the fused silu-mul epilogue
    # and one down GEMM, TP-split on the inner width (vllm/models/inkling/nvidia/moe.py:192-
    # 225, 279-341, 409-470).
    "InklingForConditionalGeneration": {"router": "base", "shared": "gated",
                                        "router_counts_shared": True},
}


def shared_expert_shape(cfg: dict[str, Any], model: str, routed_inner: int,
                        implied: tuple[int, str] | None = None) -> tuple[int, int] | None:
    """(count, inner width of one) of the layer's shared experts, or None where it has none.

    A config that states a shared-expert WIDTH but no count has one shared expert. The
    Qwen3.5 configs are the case in hand: they declare shared_expert_intermediate_size and
    no count, and vLLM builds one Qwen2MoeMLP at that width (qwen3_next.py:205-221)."""
    shared = pick(cfg, "num_shared_experts")
    inner = pick(cfg, "shared_ffn_size")
    if shared is None and inner:
        shared = 1
    if not shared and implied:
        shared, inner = implied[0], require_key(cfg, implied[1], model)
    if not shared:
        return None
    return int(shared), int(inner or routed_inner)


def moe_block(cfg: dict[str, Any], model: str, hidden: int, raw: dict[str, Any], *,
              family: str, routed_width: str | None = None,
              shared_width: str | None = None) -> list[dict[str, Any]]:
    """The routed expert layer as vLLM v0.33.0 launches it on NVIDIA parts: the router, the
    latent projections where it has them, the grouped GEMM, and the shared experts' MLP.

    A latent MoE is three pieces of work, not one. Kimi-K3's KimiSparseMoeBlock
    projects hidden -> latent, routes and runs the experts at the latent width, then
    projects latent -> hidden (modeling_kimi_linear.py:776-832); DeepSeek and Nemotron
    state the same structure as moe_latent_size. The two projections are dense GEMMs
    every token pays, so they are nodes rather than an implication of latent_size.

    The routing gate and the shared experts both run on the PRE-projection hidden states --
    vLLM gates before the down-projection and hands the shared experts the original hidden
    states (MoERunner.apply_routed_input_transform, runner/moe_runner.py:367-389) -- so
    neither is narrowed by the latent width.

    The router and the shared experts are nodes of their own, built as `family` (the
    architecture whose MoE class the handler prices, a MOE_FAMILIES key) builds them: each is
    a GEMM the engine launches, with its own width and tensor-parallel split. Folded into the routed
    node, as they were, the shared experts were priced inside the expert term with no launch
    and the router not at all."""
    arch, family = family, MOE_FAMILIES.get(family)
    if family is None:
        raise DeriveError(f"{model}: {arch} has no recorded router and shared-expert layout "
                          f"(MOE_FAMILIES); add it from the model class rather than guess")
    node = moe(cfg, model, hidden)
    # A handler that reads the checkpoint's own layout states the routed width, and the shared
    # expert's where it differs (MiniMax-M3.1: NVFP4 routed experts beside MXFP8 shared ones).
    if routed_width:
        node["weight_dtype"] = routed_width
    shape = shared_expert_shape(cfg, model, node["n"], family.get("implied_shared"))

    # Each width is asked only where a node sits at it: minimax-m2.5 declares no dtype, and its
    # router is fp32; and a quantization block this deriver refuses is refused by the handler's
    # own placement, with its own reason, before any global width is read.
    def base():
        return base_dtype(cfg, raw, model)
    router_width = {"base": base, "fp32": lambda: "fp32",
                    "global": lambda: weight_dtype(cfg, raw, model)}[family["router"]]()
    rows = node["experts"] + (shape[0] if shape and family.get("router_counts_shared") else 0)
    if family.get("router_counts_zero_experts"):
        # The zero-computation experts have a router logit and no weights.
        rows += int(require_key(cfg, "zero_expert_num", model))
    # Stated even where it equals the global width: the router is a class of its own, never
    # quantized with the linears in these families, so its width does not follow a global one.
    router = dict(gemm("router", rows, hidden), weight_dtype=router_width)
    nodes = [router]

    latent = node.get("latent_size")
    if latent:
        nodes.append(gemm("routed_expert_down_proj", int(latent), hidden))
    nodes.append(node)
    if latent:
        nodes.append(gemm("routed_expert_up_proj", hidden, int(latent)))
    if not shape:
        return nodes

    # The shared experts are linears built with the quant config, so they are stored as the
    # checkpoint's linears are, not as its routed experts: at the width a handler or an
    # explicit per-tensor map states for them, else the global one. nemotron-3-ultra-nvfp4
    # names them FP8 beside NVFP4 routed experts; Kimi-K2.5's ignore list leaves them BF16
    # beside INT4 routed experts.
    count, inner = shape
    width = shared_width or quantized_classes(cfg, model).get("shared_experts")
    if not width and compressed_tensors_skips_shared_experts(cfg, raw):
        width = base()
    act = DTYPE_WIDTHS["bf16"]
    gated = family["shared"] == "gated"
    up = (gemm("shared_gate_up", 2 * inner * count, hidden) if gated
          else gemm("shared_up", inner * count, hidden))
    down = gemm("shared_down", hidden, inner * count)
    for g in (up, down):
        if width:
            g["weight_dtype"] = width
    # The activation reads the up projection's output and writes the inner width, split with
    # the columns it reads (SiluAndMul, or relu2 for an ungated MLP).
    activation = {"op": "Elementwise", "role": "shared_act",
                  "bytes_per_token": ((2 if gated else 1) + 1) * inner * count * act}
    nodes += [up, activation, down]
    if family.get("shared_gate"):
        # sigmoid(shared_expert_gate(x)) * out: a [1 x hidden] GEMM whole on every rank, then
        # a multiply that reads and writes the rank's hidden-width partial.
        gate = dict(gemm("shared_expert_gate", 1, hidden), weight_dtype=base())
        nodes += [gate, {"op": "Elementwise", "role": "shared_gate_mul",
                         "bytes_per_token": 2 * hidden * act}]
    return nodes


# A collective's existence depends on the layout a deployment chooses and on the engine that runs
# it, so the graph states the node (what it moves) and no condition: which collectives run, and
# under which layouts, is the engine's lowering (SUB-15).
def collective(op: str, role: str) -> dict[str, Any]:
    return {"op": op, "role": role}


# The layer-kind id a handler uses for a draft module it prices itself. Reserved rather
# than conventional: derive() prefers it over mirroring a target layer, so a handler that
# defines it is stating that no target layer has the draft module's structure.
DRAFT_KIND_ID = "mtp_moe"
# The draft layer of a dense target (Qwen3.8-27B): its MLP is dense, so it is not the MoE draft layer
# that DRAFT_KIND_ID names, and it has an id of its own.
DENSE_DRAFT_KIND_ID = "mtp_dense"

# The architectures whose MTP layer is DeepSeekMultiTokenPredictorLayer's, with an enorm, an hnorm
# and an eh_proj ahead of its decoder block (see handler_moe's declare_draft).
DEEPSEEK_MTP_ARCHS = frozenset({"DeepseekV3ForCausalLM", "GlmMoeDsaForCausalLM", "HYV3ForCausalLM",
                                "Glm4MoeForCausalLM"})

# The MTP layers that end in a norm of their own before the head: HYV3MultiTokenPredictorLayer's
# final_layernorm, applied to the decoder block's output (vllm/model_executor/models/hy_v3_mtp.py
# @3b3ffc97:111-138), and Glm4MoeMultiTokenPredictorLayer's shared_head.norm
# (vllm/model_executor/models/glm4_moe_mtp.py@v0.33.0:60-80, 117-124).
MTP_FINAL_NORM_ARCHS = frozenset({"HYV3ForCausalLM", "Glm4MoeForCausalLM"})


# Architectures whose config states no tie_word_embeddings and whose model class ties the head to
# the embedding anyway, because the config class leaves transformers' PretrainedConfig default
# (true) alone. Every other architecture's absent key reads as untied.
TIED_BY_DEFAULT = frozenset({"OPTForCausalLM"})


# Architectures whose head width this deriver reads from the fp8 exclusion list. Keyed
# by architecture so adding a family is a deliberate act: five other fp8 configs exclude
# lm_head too (glm-5, glm-5.2-fp8, glm-5.3, minimax-m2.5, minimax-m2.7) and are correct
# to add here, but doing so re-derives their graphs, so they are not swept in as a side
# effect of this entry. Until they are, each understates its head by vocab x hidden bytes.
HEAD_UNQUANTIZED = {
    "Glm5NextForConditionalGeneration": {"lm_head": "lm_head"},
    # MiniMax-M3-MXFP8 lists lm_head in ignored_layers, and its header holds it BF16
    # ([200064, 6144]) beside the F8_E4M3 decoder tensors.
    "MiniMaxM3SparseForConditionalGeneration": {"lm_head": "lm_head"},
}


# Architectures whose LM head is placed by the rule vLLM v0.33.0 applies to the checkpoint's
# quantization method, whatever the exclusion list says (head_left_unquantized). Keyed by
# architecture, as HEAD_UNQUANTIZED is, so adding a family re-derives its graphs on purpose.
# The GLM DSA family (glm-5, glm-5.1-fp8, glm-5.2-fp8, glm-5.3) is among them. Not yet in:
# llama-4-scout-17b-16e-instruct-fp8-dynamic, whose ignore list also names every text layer's
# attention projections (inference-sim/inference-sim#2406, catalog lane).
HEAD_AT_BASE_ARCHS = frozenset({
    "DeepseekV3ForCausalLM",              # deepseek-v3, deepseek-r1-0528 (fp8)
    "GlmMoeDsaForCausalLM",               # glm-5, glm-5.1-fp8, glm-5.2-fp8, glm-5.3 (fp8)
    "KimiK25ForConditionalGeneration",    # kimi-k2.5, kimi-k2.6 (int4, lm_head ignored)
    "MiniMaxM2ForCausalLM",               # minimax-m2.5, minimax-m2.7 (fp8)
    "HYV3ForCausalLM",                    # hy3-fp8 (fp8, lm_head ignored)
    "MiMoV2ForCausalLM",                  # mimo-v2-flash (fp8, the head is not quantized)
    "Qwen3_5MoeForConditionalGeneration",  # qwen3.5-397b-a17b-fp8
    "LongcatFlashNgramForCausalLM",       # longcat-flash-lite-fp8 (fp8, lm_head ignored)
    "Qwen3_5ForConditionalGeneration",    # qwen3.8-27b-int4 (compressed-tensors int4, lm_head ignored)
    "NemotronHForCausalLM",               # nemotron-3-ultra-550b-a55b-fp8-block (block fp8, lm_head ignored)
    "Qwen3ForCausalLM",                   # qwen3-14b-fp8 (block fp8, the head is stored BF16)
})


# Architectures whose checkpoint stores a bias beside the projections named here, by graph role,
# and the config key that turns the attention ones on. gpt-oss-120b: a bias on the attention
# projections (attention_bias), on the router, and on every routed expert's gate_up and down
# projections (gpt_oss.py in vLLM; the checkpoint's gate_up_proj_bias and down_proj_bias). The
# bias is stored at the base width; how an engine converts or pads it is the engine's lowering
# (inference-sim/inference-sim#2408).
NODE_BIAS_ROLES = {
    # OPT's four linears carry a bias whenever enable_bias is true, its default, which
    # handler_opt refuses to see set false (opt.py:76-92, 121-135@3b3ffc97).
    "OPTForCausalLM": {"qkv_proj": None, "o_proj": None, "fc1": None, "fc2": None},
    "GptOssForCausalLM": {"qkv_proj": "attention_bias", "o_proj": "attention_bias",
                          "router": None, "experts": None},
    # GLM-4.6: Glm4MoeAttention builds qkv_proj with bias=config.attention_bias and o_proj with
    # bias=False (glm4_moe.py@v0.33.0:263-277).
    "Glm4MoeForCausalLM": {"qkv_proj": "attention_bias"},
}


def apply_node_biases(graph: dict[str, Any], cfg: dict[str, Any], raw: dict[str, Any],
                      arch: str, model: str) -> None:
    """State bias_dtype on the GEMM and GroupedGEMM nodes whose checkpoint carries a bias."""
    roles = NODE_BIAS_ROLES.get(arch)
    if not roles:
        return
    dtype = base_dtype(cfg, raw, model)
    for kind in graph["layer_kinds"]:
        for node in kind["nodes"]:
            if node.get("op") not in ("GEMM", "GroupedGEMM") or node.get("role") not in roles:
                continue
            key = roles[node["role"]]
            if key is None or cfg.get(key):
                node["bias_dtype"] = dtype


def ct_matches(name: str, entry: str) -> bool:
    """vLLM's compressed-tensors name match: the entry itself, or the regex after "re:"
    matched from the start of the name (is_equal_or_regex_match,
    compressed_tensors/utils.py@3b3ffc97)."""
    if entry.startswith("re:"):
        return re.match(entry[3:], name) is not None
    return name == entry


def ct_ignores(quant: dict[str, Any], name: str, model: str) -> bool:
    """Whether a compressed-tensors block leaves the vLLM module `name` unquantized by its
    `ignore` list. A fused module is ignored only when every shard is, and vLLM refuses one
    whose shards disagree (should_ignore_layer, compressed_tensors/utils.py:53-71@3b3ffc97)."""
    entries = [str(e) for e in quant.get("ignore") or ()]
    base, _, proj = name.rpartition(".")
    shards = [f"{base}.{s}" for s in FUSED_SHARDS.get(proj, ())] or [name]
    hits = [any(ct_matches(s, e) for e in entries) for s in shards]
    if any(hits) and not all(hits):
        raise DeriveError(f"{model}: the ignore list names some shards of {name} and not "
                          f"others, which vLLM refuses")
    return all(hits)


def ct_group_width(group: dict[str, Any], model: str) -> tuple[str, bool]:
    """The dtype a compressed-tensors config_group stores its weights at, and whether it
    carries a 128 x 128 block FP8 scale.

    The same bits/type/format vocabulary the single-width config_groups path reads
    (weight_dtype), factored so a mixed-precision checkpoint can resolve each group on its
    own rather than collapsing them to one dominant width."""
    weights = (group or {}).get("weights") or {}
    bits, kind = weights.get("num_bits"), weights.get("type")
    fmt = str(group.get("format") or "").lower()
    if bits == 8 and kind == "float":
        return "fp8", weights.get("block_structure") == [128, 128]
    if bits == 4 and kind == "float":
        if "mxfp4" in fmt:
            return "mxfp4", False
        if "nvfp4" in fmt:
            return "nvfp4", False
        gs = weights.get("group_size")
        if gs == 16:
            return "nvfp4", False
        if gs == 32:
            return "mxfp4", False
        raise DeriveError(f"{model}: a 4-bit float weight group names format {fmt!r} and "
                          f"group_size {gs!r}; NVFP4 and MXFP4 cannot be told apart")
    if bits == 8 and kind == "int":
        return "int8", False
    if bits == 4 and kind == "int":
        return "int4", False
    raise DeriveError(f"{model}: a {bits}-bit {kind!r} weight group has no dtype in this "
                      f"schema's vocabulary")


def ct_place_mixed_precision(kinds: list[dict[str, Any]], stack: dict[str, Any],
                             quant: dict[str, Any], cfg: dict[str, Any], raw: dict[str, Any],
                             model: str, draft: tuple[str, list[int]] | None = None
                             ) -> list[dict[str, Any]]:
    """Give each weight node of a mixed-precision compressed-tensors checkpoint the width its
    own config_group states, rather than one dominant group's.

    glm-5.2-nvfp4-fp8 puts attention (`re:.*self_attn\\..*`) at block-scaled FP8 and every MLP
    (`re:.*mlp\\..*`, the routed and shared experts and the dense MLP) at NVFP4. The global
    width is the MLP/expert one (weight_dtype), so those nodes inherit it; this stamps the
    attention nodes FP8 with their block scale, and the `ignore` list's modules (the whole MTP
    layer, `re:model.layers.78.*`) BF16. Each node is asked at the module name vLLM builds it
    under (spec['layer'] / spec['draft_layer'] + spec['roles']); a role the groups price two
    ways across a kind's layers is refused, since one node prices one width. Only a node that
    inherits the global is stamped: a width a handler already placed (the indexer's
    wk_weights_proj, the router, the head) is left as it stated it."""
    arch = architecture_of(raw, model)
    spec = MODELOPT_MODULES[arch]
    base = base_dtype(cfg, raw, model)
    g = weight_dtype(cfg, raw, model)
    groups = [(ct_group_width(grp, model), [str(t) for t in (grp.get("targets") or ())])
              for grp in (quant.get("config_groups") or {}).values()]
    layers_of: dict[str, list[tuple[str, int]]] = {}
    for i, kid in enumerate(expand_stack(stack)):
        layers_of.setdefault(kid, []).append((spec["layer"], i))
    if draft:
        kid, indices = draft
        layers_of[kid] = [(spec["draft_layer"], i) for i in indices]
    roles = dict(spec["roles"], router=None, shared_expert_gate=None)
    if spec["shared"]:
        up = "shared_gate_up" if spec["shared"][0].endswith("gate_up_proj") else "shared_up"
        roles.update({up: spec["shared"][0], "shared_down": spec["shared"][1]})

    def width_for(module: str) -> tuple[str, bool] | None:
        if ct_ignores(quant, module, model):
            return base, False
        for (w, blk), targets in groups:
            if any(ct_matches(module, t) for t in targets):
                return w, blk
        return None

    out = []
    for kind in kinds:
        idx = layers_of.get(kind["id"], [])
        nodes = []
        for node in kind["nodes"]:
            role = node.get("role")
            if (node["op"] not in ("GEMM", "GroupedGEMM") or not idx
                    or "weight_dtype" in node or role not in roles):
                nodes.append(node)
                continue
            path = roles.get(role)
            if path is None:
                nodes.append(node)
                continue
            answers = {width_for(fmt.format(i=i) + path) for fmt, i in idx}
            if len(answers) != 1:
                raise DeriveError(f"{model}: the config groups price {role!r} in layer kind "
                                  f"{kind['id']!r} two ways across its layers; one node cannot "
                                  f"price both")
            placed = answers.pop() or (base, False)
            if placed[0] != g:
                node = dict(node, weight_dtype=placed[0])
                if placed[1]:
                    node["weight_scale"] = dict(FP8_BLOCK_SCALE)
            nodes.append(node)
        out.append(dict(kind, nodes=nodes))
    return out


def head_left_unquantized(cfg: dict[str, Any], raw: dict[str, Any], model: str) -> bool:
    """Whether vLLM builds this quantized checkpoint's LM head unquantized.

    Fp8Config.get_quant_method quantizes a LinearBase or a routed-experts layer and returns
    None for anything else (quantization/fp8.py:179-228@3b3ffc97); ParallelLMHead is a
    VocabParallelEmbedding, so an fp8 checkpoint's head is built at the model dtype whatever
    its exclusion list says. compressed-tensors quantizes the head only where a scheme
    targets it (compressed_tensors/compressed_tensors.py:186-193): an ignore entry that names
    it, or no target that does, leaves it at the base width. Any other method is not read
    here, and the head keeps the global width."""
    quant = raw.get("quantization_config") or cfg.get("quantization_config") or {}
    method = str(quant.get("quant_method", "")).lower()
    if method == "fp8":
        return True
    if method == "compressed-tensors":
        names = ("lm_head", "language_model.lm_head")
        if any(ct_ignores(quant, n, model) for n in names):
            return True
        targets = [str(t) for g in (quant.get("config_groups") or {}).values()
                   for t in (g or {}).get("targets") or ()]
        return not any(ct_matches(n, t) for n in names for t in targets)
    return False


# GLM-5.3-Flash: checkpoint module suffix -> the graph role that prices it, for the
# tensors modules_to_not_convert names. Every entry was checked against the pinned
# safetensors headers (revision eb9eb208): the named tensors are BF16, and the ones
# deliberately absent -- q_a_proj, q_b_proj, kv_a_proj_with_mqa, the MLA o_proj, the
# routed and shared experts -- are F8_E4M3 and correctly take the global fp8 width.
#
# `self_attn.o_proj` maps to kda_o_proj rather than the MLA o_proj because the config
# excludes it on exactly the 34 linear_attention layers and on no sparse-attention layer;
# the two have distinct roles, so the suffix cannot cross over.
#
# kv_b_proj now has a node of its own, so the BF16 width the checkpoint states for it is
# finally expressible: the latent up-projection is BF16 while q_a/q_b/kv_a beside it are
# F8_E4M3, which a single fused qkv_proj could not represent at either width. The
# indexer's three projections are BF16 too, and vLLM passes quant_config=None for the
# fused wk_weights_proj outright.
# Projections a MODEL-SPECIFIC LOADER dequantizes at load time, so the resident
# parameter is the base width even though the checkpoint ships FP8 with scales.
#
# This is a different mechanism from modules_to_not_convert, and the distinction matters:
# those tensors are never quantized, while these are stored quantized and converted on
# the way in. glm5next's load_weights routes every weight and scale through
# _try_load_fp8_attn_proj before the normal loader (common/model.py:876-913), whose map
# covers q_a_proj, kv_a_proj_with_mqa, q_b_proj and o_proj (:1369-1374). Once both the
# FP8 weight and its weight_scale_inv have arrived it calls _dequant_fp8_block, produces
# BF16, and loads that into the unquantized parameter (:1415-1441). Its own docstring
# states the intent: "Dequantize FP8 q_a_proj / kv_a_proj_with_mqa / o_proj to BF16 on
# load ... the model holds them in BF16".
#
# q_a and kv_a both feed the fused A-projection, so the graph's single qkv_a_proj node
# takes the base width when EITHER is dequantized -- here both are.
#
# The guard the loader itself applies is `if target_s in params_dict: return False` --
# it declines where the model really did keep an FP8 parameter. So the rule is the
# resident parameter's width, and for this family the loader decides it.
GLM5_NEXT_LOADER_DEQUANTIZED = (
    "qkv_a_proj",
    "q_b_proj",
    "o_proj",
)


GLM5_NEXT_UNQUANTIZED = {
    "self_attn.q_proj": "kda_q_proj",
    "self_attn.k_proj": "kda_k_proj",
    "self_attn.v_proj": "kda_v_proj",
    "self_attn.b_proj": "kda_b_proj",
    "self_attn.f_a_proj": "kda_f_a_proj",
    "self_attn.f_b_proj": "kda_f_b_proj",
    "self_attn.g_a_proj": "kda_g_a_proj",
    "self_attn.g_b_proj": "kda_g_b_proj",
    "self_attn.o_proj": "kda_o_proj",
    "self_attn.kv_b_proj": "kv_b_proj",
    "self_attn.indexer.wq_b": "index_wq_b",
    "self_attn.indexer.wk": "index_wk_weights_proj",
    "self_attn.indexer.index_kpool_compress_gate": "index_kpool_compress_gate",
    "eh_proj": "mtp_eh_proj",
    "lm_head": "lm_head",
}


def compress(sequence: list[str]) -> dict[str, Any]:
    """Express a layer sequence as the smallest prologue, repeated pattern and epilogue.

    A literal 108-entry list and a pattern repeated four times describe the same stack, so
    the choice is about storage rather than meaning. Compression is worth doing for two
    reasons: a reader can see a hybrid's period at a glance where a literal list hides it,
    and a diff after a config change stays legible.

    It is NOT what makes step-time computation fast. A kernel collapses the stack to a
    per-kind layer count once at construction, so its per-step work is proportional to the
    number of distinct layer kinds -- three for the widest model here -- whichever way the
    sequence was spelled. Compression saves file size and reading effort, not cycles.

    The search prefers the fewest stored entries, and declines to store a prologue or
    epilogue longer than the pattern it surrounds: past that point the literal form is
    clearer than a split that technically compresses."""
    n = len(sequence)
    if n == 0:
        return {}
    best: tuple[int, int, list[str], int, list[str]] | None = None
    for head in range(0, n + 1):
        rest = sequence[head:]
        if not rest:
            continue
        for period in range(1, len(rest) // 2 + 1):
            repeats = len(rest) // period
            if repeats < 2:
                continue
            body = rest[:period]
            if body * repeats != rest[:period * repeats]:
                continue
            tail = rest[period * repeats:]
            stored = head + period + len(tail)
            # Fewest stored entries wins; the SHORTEST period breaks a tie, so a stack
            # whose true period is 1 is not spelled as a longer multiple of it.
            if best is None or (stored, period) < (best[0], len(best[2])):
                best = (stored, head, body, repeats, tail)
    if best is None or best[0] >= n:
        # No split stores less than the literal sequence, so state it literally. This is
        # also what enforces the docstring's readability rule: a prologue or epilogue so
        # long that the split stores no less than the sequence it describes is not a
        # compression worth reading, and the literal form is clearer.
        return {"prologue": list(sequence)}
    _, head, body, repeats, tail = best
    out: dict[str, Any] = {}
    if head:
        out["prologue"] = sequence[:head]
    out["pattern"] = body
    out["repeat"] = repeats
    if tail:
        out["epilogue"] = tail
    return out


def chain(nodes: list[dict[str, Any]]) -> list[list[int]]:
    """Return edges for a linear chain, which every layer in these architectures is."""
    return [[i, i + 1] for i in range(len(nodes) - 1)]


# How a family lays out its MLA latent stages, because vLLM does not do it one way and
# the differences are launches rather than labels. Keyed by the architecture string, and
# resolved through vLLM's own registry rather than by family resemblance:
#
#   "DeepseekV2ForCausalLM"      -> deepseek_v2.DeepseekV2Attention
#   "DeepseekV3ForCausalLM"      -> deepseek_v2.DeepseekV3ForCausalLM (same attention)
#   "GlmMoeDsaForCausalLM"       -> vllm.models.deepseek_v32  (registry.py:118)
#   "KimiK3ForConditionalGeneration" -> vllm.models.kimi_k3
#   "Glm5NextForConditionalGeneration" -> vllm.models.glm5next
#
# The attention CLASS matters, not the module. deepseek_v2.py defines two, and
# DeepseekV2DecoderLayer picks DeepseekV2MLAAttention whenever model_config.use_mla is
# true, falling back to DeepseekV2Attention otherwise (deepseek_v2.py:1286-1291). Every
# latent-cache model in this catalog takes the MLA class -- which the graphs themselves
# assert, since they price kind=mla with n_kv=1 -- so the MLA class is what to read.
#
# fused_a: one A-projection GEMM over [q_lora_rank, kv_lora_rank + rope].
#   DeepseekV2MLAAttention builds DeepSeekV2FusedQkvAProjLinear over exactly that
#   (deepseek_v2.py:1050-1057), as do KimiK3MergedQKVGateLinear and the deepseek_v32 and
#   glm5next paths. Only the non-MLA DeepseekV2Attention splits them (:493, :605), and
#   no model here takes that class.
# fused_norm: one norm over BOTH latents. kimi_k3 calls fused_q_kv_rmsnorm (mla.py:520)
#   and glm5next opts in with fuse_qkv_rmsnorm=True (glm5next/common/attention.py:604).
#   DeepseekV2MLAAttention does NOT opt in: it builds q_a_layernorm and kv_a_layernorm
#   separately (deepseek_v2.py:1081, 1097) and the wrapper never sets that flag, so the
#   DeepSeek and Kimi-K2.5 graphs keep two norm launches with one fused projection.
#
# replicated_a: the A-projections are replicated on every tensor-parallel rank, so each rank
#   holds their whole weight and does their whole work. vLLM builds the fused one as
#   DeepSeekV2FusedQkvAProjLinear, a MergedColumnParallelLinear with disable_tp=True
#   (model_executor/models/deepseek_v2.py:892-907@3b3ffc97), and the separate ones and the
#   KV A-projection without a q_lora_rank as ReplicatedLinear (:494, :518, :1059). Only the
#   up-projections after them (q_b_proj, kv_b_proj) split over the ranks. Stated for the
#   DeepSeek-V2 and V3 classes here; the GLM DSA, glm5next and Kimi-K3 paths build their
#   A-projections the same way (deepseek_v32/attention.py:247, glm5next/common/
#   attention.py:428, kimi_k3/nvidia/mla.py:241-251, whose gated form shards the gate), and
#   join this table with the re-derivation of their graphs (inference-sim/inference-sim#2461).
#
# An architecture absent here takes {fused_a: True, fused_norm: False}, which is what
# DeepseekV2MLAAttention does -- the shape every MLA family shares unless it opts into
# the norm fusion.
MLA_LAYOUTS = {
    "DeepseekV2ForCausalLM": {"fused_a": True, "fused_norm": False, "replicated_a": True},
    "DeepseekV3ForCausalLM": {"fused_a": True, "fused_norm": False, "replicated_a": True},
    # Sarvam-105B's attention is Transformers' DeepseekV3Attention with no q_lora_rank, which
    # the Transformers backend's MLA fuser rebuilds with the KV A-projection replicated and a
    # column-parallel q_proj, kv_b_proj and a row-parallel o_proj (transformers/fusers/mla.py:
    # 294-303@3b3ffc97), MLA because the latent width 576 is one MLA supports
    # (is_deepseek_mla, transformers_utils/model_arch_config_convertor.py:301-317@3b3ffc97), as
    # DeepSeek-V2-Lite's attention does. Documentation only for now: with no q_lora_rank the
    # default layout derives the same graph.
    "SarvamMLAForCausalLM": {"fused_a": True, "fused_norm": False, "replicated_a": True},
    # MistralLarge3ForCausalLM subclasses DeepseekV3ForCausalLM and adds only a weight-name
    # mapper (models/mistral_large_3.py@3b3ffc97), so it builds DeepseekV2MLAAttention.
    "MistralLarge3ForCausalLM": {"fused_a": True, "fused_norm": False, "replicated_a": True},
    # LongCat-Flash builds both of each layer's attentions as DeepseekV2MLAAttention
    # (vllm/model_executor/models/longcat_flash.py:237-255@3b3ffc97).
    "LongcatFlashNgramForCausalLM": {"fused_a": True, "fused_norm": False, "replicated_a": True},
    # fused_index_norm: deepseek_v32 calls fused_norm_rope ONCE per layer,
    # unconditionally on the shared code path, passing the q norm, the kv norm, the rope
    # cache AND the indexer's k-norm weight/bias/eps into that single launch
    # (deepseek_v32/attention.py:378-392). glm5next does not: it fuses the two latent
    # norms (fuse_qkv_rmsnorm=True, glm5next/common/attention.py:604) and runs
    # _fused_indexer_k_norm as its own call (:352). So this family launches one norm
    # kernel where glm5next launches two.
    "GlmMoeDsaForCausalLM": {"fused_a": True, "fused_norm": True,
                             "fused_index_norm": True},
    "DeepseekV4ForCausalLM": {"fused_a": True, "fused_norm": True},
    "KimiK3ForConditionalGeneration": {"fused_a": True, "fused_norm": True,
                                       "replicated_a": True},
    # K3.1's DSA layers fold the indexer's key norm into its cache insert (see
    # kimi_k31_dsa_attention), so its width joins the fused latent norm's.
    "KimiK31ForConditionalGeneration": {"fused_a": True, "fused_norm": True,
                                        "fused_index_norm": True},
    # kimi-k3's text_config names KimiLinearForCausalLM while the outer config names
    # KimiK3ForConditionalGeneration; both resolve to vllm.models.kimi_k3, so both map
    # here rather than relying on which view the lookup happens to read.
    "KimiLinearForCausalLM": {"fused_a": True, "fused_norm": True, "replicated_a": True},
    "Glm5NextForConditionalGeneration": {"fused_a": True, "fused_norm": True},
    # The K3 DSpark draft layer is Kimi-K3's own MultiHeadLatentAttention
    # (dspark_mla.py:73-92), so it fuses the two latent norms the same way.
    "K3DSparkModel": {"fused_a": True, "fused_norm": True, "replicated_a": True},
    # kimi-k2.5 takes the DeepseekV2MLAAttention shape: its text_config declares
    # DeepseekV3ForCausalLM, the registry sends that to deepseek_v2 (registry.py:90),
    # and KimiK25ForConditionalGeneration initializes its text decoder through
    # DeepseekV2ForCausalLM -- whose decoder layer selects the MLA class because its
    # kimi_k2 text type keeps use_mla true. So: fused projection, separate norms, by the
    # DeepseekV3ForCausalLM entry above.
}


# Architectures whose indexer recomputes the head gate as its own FP32 matmul, rather
# than slicing it out of the wk_weights_proj result. glm5next alone does this
# (common/attention.py:341-350); deepseek_v32 slices and reuses
# (deepseek_v32/attention.py:309-315).
# Architectures that build their whole MLA module -- latent projections and indexer
# alike -- with quant_config=None, so every one of those weights serves at the base
# width whatever the checkpoint's global. glm5next states it in the call:
# `quant_config=None,  # MLA projections are BF16 in checkpoint`
# (glm5next/common/model.py:394). deepseek_v32 passes the real quant_config to its
# indexer's wq_b and only forces None on wk_weights_proj (attention.py:71-86), so it is
# NOT in this set and keeps the narrower override.
MLA_MODULE_UNQUANTIZED = frozenset({
    "Glm5NextForConditionalGeneration",
})


def mla_module_unquantized(raw: dict[str, Any], cfg: dict[str, Any]) -> bool:
    """Whether this architecture builds its entire MLA module unquantized."""
    for arches in (raw.get("architectures"), cfg.get("architectures")):
        for arch in arches or ():
            if arch in MLA_MODULE_UNQUANTIZED:
                return True
    return False


HEAD_GATE_RECOMPUTED = frozenset({
    "Glm5NextForConditionalGeneration",
})


def recomputes_head_gate(raw: dict[str, Any], cfg: dict[str, Any]) -> bool:
    """Whether this architecture runs a separate FP32 head-gate matmul."""
    for arches in (raw.get("architectures"), cfg.get("architectures")):
        for arch in arches or ():
            if arch in HEAD_GATE_RECOMPUTED:
                return True
    return False


def mla_layout(raw: dict[str, Any], cfg: dict[str, Any]) -> dict[str, bool]:
    """The latent-stage layout for this checkpoint's architecture."""
    # The OUTER architecture wins where the two differ: it is what vLLM's registry is
    # keyed on, and it is the module that builds the attention. kimi-k3 declares
    # KimiK3ForConditionalGeneration outside and KimiLinearForCausalLM in its
    # text_config; kimi-k2.5 declares KimiK25ForConditionalGeneration outside and
    # DeepseekV3ForCausalLM inside, and there the INNER one is the text decoder vLLM
    # actually instantiates -- so both views are consulted and an entry for either
    # spelling resolves the same way.
    #
    # Every flag defaults off against the base shape, so an entry states only what it
    # differs in and a new flag cannot silently change a family that never declared it.
    base = {"fused_a": True, "fused_norm": False, "fused_index_norm": False,
            "replicated_a": False}
    for arches in (raw.get("architectures"), cfg.get("architectures")):
        for arch in arches or ():
            if arch in MLA_LAYOUTS:
                return {**base, **MLA_LAYOUTS[arch]}
    # The DeepseekV2MLAAttention shape, which is what an MLA family does unless it opts
    # into the norm fusion. A latent layer reaching this function already has a latent
    # cache, so the non-MLA class is not the right default for it.
    return base


def attention_block(cfg: dict[str, Any], model: str, hidden: int, *,
                    raw: dict[str, Any] | None = None,
                    kind: str | None = None,
                    window: int | None = None,
                    compress_ratio: int | None = None,
                    index_topk: int | None = None,
                    latent_width: int | None = None,
                    indexed: bool = True) -> list[dict[str, Any]]:
    """The nodes common to every attention layer: norm, QKV, attention, output, reduce."""
    nq = int(require(cfg, "num_q_heads", model))
    attn = attention(cfg, model, kind=kind, window=window,
                     compress_ratio=compress_ratio, index_topk=index_topk,
                     latent_width=latent_width)
    if latent_width is not None:
        # This family states one inclusive per-token width and no separate nope/v
        # widths, so the projections are sized from that width: a per-head query at the
        # full width, plus the one shared latent KV vector the cache stores. The rope
        # width is NOT added -- latent_width already contains it, which is the whole
        # point of its being inclusive, and adding it again would overstate the
        # projection by an eighth exactly as it would the cache.
        qkv_out = (nq + 1) * int(latent_width)
        o_in = nq * int(latent_width)
    elif attn["kind"] in ("mla", "sparse_mla"):
        # The latent path is a sequence of low-rank stages, not one fused projection,
        # and the config states every width it needs. Each stage below is a GEMM an
        # engine launches and a norm between the two it separates, so the whole chain is
        # returned rather than collapsed into a query-width stand-in.
        nope = int(pick(cfg, "qk_nope_head_dim") or 0)
        rope = int(pick(cfg, "qk_rope_head_dim") or 0)
        v = int(pick(cfg, "v_head_dim") or nope)
        kv_lora = int(pick(cfg, "kv_lora_rank") or 0)
        # q_lora_rank is read by its literal name: it is not a cross-dialect concept in
        # ALIASES, and its ABSENCE is meaningful here -- it selects the direct-q_proj
        # branch rather than defaulting a width.
        q_lora = int(cfg.get("q_lora_rank") or 0)
        qk_head = nope + rope
        if qk_head == 0 or v == 0:
            raise DeriveError(f"{model}: latent attention with no head widths to size "
                              f"its projections")
        if kv_lora == 0:
            raise DeriveError(f"{model}: latent attention with no kv_lora_rank to size "
                              f"its compressed KV stage")
        # A norm's traffic is derivable from hidden_size only when it runs at hidden
        # width. These do not: the q norm is q_lora_rank wide and the kv norm
        # kv_lora_rank, so each states its own traffic or it prices as a hidden-width
        # pass. RMSNorm accumulates in fp32 over a read and a write.
        # raw is needed for the activation width: two committed configs state their
        # dtype nowhere a text_config view can see, so guessing a default here would
        # silently halve or double the traffic on the stages below.
        if raw is None:
            raise DeriveError(
                f"{model}: the latent stages size their norm traffic from the declared "
                f"activation width, so this call must pass raw")
        act = DTYPE_WIDTHS[base_dtype(cfg, raw, model)]

        def latent_norm(role: str, width: int) -> dict[str, Any]:
            return dict(norm(role), bytes_per_token=2 * width * act)

        # Where the checkpoint's quantization skips the attention modules, these stages
        # store at the base width and the global one would misprice them. Both Kimi
        # configs do this: kimi-k2.5 is globally int4 and kimi-k3 mxfp4, and each names
        # `re:.*self_attn.*` in its compressed-tensors ignore list, so every projection
        # below stays unquantized at runtime.
        attn_width = (base_dtype(cfg, raw, model)
                      if compressed_tensors_skips_attention(cfg, raw) else None)

        def staged(node: dict[str, Any]) -> dict[str, Any]:
            if attn_width and node.get("role") in ATTENTION_WEIGHT_ROLES:
                return dict(node, weight_dtype=attn_width)
            return node

        layout = mla_layout(raw, cfg)

        def a_stage(node: dict[str, Any]) -> dict[str, Any]:
            # An A-projection reads the full hidden state and writes the latents every rank
            # needs whole; where the family replicates it, each rank holds all of it.
            return dict(node) if layout["replicated_a"] else node

        stages = []
        if q_lora:
            # A declared q_lora_rank makes the query low-rank too, and vLLM fuses the
            # two A-stages into one GEMM: DeepSeekV2FusedQkvAProjLinear over
            # [q_lora_rank, kv_lora_rank + qk_rope_head_dim] (glm5next attention.py
            # 464-469, the DeepSeek MLA path it shares). Priced as that one launch,
            # which is what a deployment runs; the checkpoint stores the halves
            # separately, and the weight bytes are identical either way.
            # An output gate rides in the SAME launch where the config declares one.
            # (Only a fused-A family can carry it: it is a shard of that projection.)
            # Kimi-K3 sets mla_use_output_gate, and vLLM then builds
            # KimiK3MergedQKVGateLinear in place of the plain fused A-projection, with
            # the gate as a third shard (kimi_k3/nvidia/mla.py:218-228). The forward
            # splits [qkv_a_rows, num_local_heads * v_head_dim] off the one result and
            # sigmoid-multiplies the attention output by it (mla.py:574-576, 621-622).
            # Those rows are part of this GEMM, so omitting them dropped both the
            # parameters and the work: for kimi-k3 that is 96 * 128 = 12,288 rows, which
            # makes the real launch (14,400, 7,168) rather than (2,112, 7,168).
            gate_rows = nq * v if cfg.get("mla_use_output_gate") else 0
            if layout["fused_a"]:
                # One A-projection over both latents, as DeepSeekV2FusedQkvAProjLinear
                # and KimiK3MergedQKVGateLinear build it.
                if gate_rows and layout["replicated_a"]:
                    # KimiK3MergedQKVGateLinear keeps the q_a and kv_a shards whole on every
                    # rank and splits the gate shard over them (layers/linear.py:1631-1669
                    # @3b3ffc97). One node has one split, so the latents are one node
                    # and the gate beside it, as the K3.1 handler states its own gate. vLLM
                    # runs them as one launch (the gate slice rides a side stream when the
                    # weights are unquantized, kimi_k3/nvidia/mla.py:235-241@3b3ffc97); the
                    # graph charges two.
                    stages.append(a_stage(gemm("qkv_a_proj", q_lora + kv_lora + rope, hidden)))
                    stages.append(gemm("mla_g_proj", gate_rows, hidden))
                else:
                    stages.append(a_stage(gemm("qkv_a_proj",
                                               q_lora + kv_lora + rope + gate_rows, hidden)))
            else:
                # The generic DeepseekV2Attention builds these separately
                # (deepseek_v2.py:493 q_a_proj, :605 kv_a_proj_with_mqa), which is two
                # launches rather than one. An output gate is a shard of a fused
                # projection, so a family without one cannot be carrying it.
                if gate_rows:
                    raise DeriveError(
                        f"{model}: mla_use_output_gate is set, but this architecture "
                        f"builds its A-projections separately, so there is no fused "
                        f"launch for the gate to be a shard of")
                stages.append(a_stage(gemm("q_a_proj", q_lora, hidden)))
                stages.append(a_stage(gemm("kv_a_proj", kv_lora + rope, hidden)))
            if layout["fused_norm"]:
                # One launch, not two. Kimi-K3 calls fused_q_kv_rmsnorm over both
                # latents (kimi_k3/nvidia/mla.py:520) and glm5next asks the shared MLA
                # module for the same with fuse_qkv_rmsnorm=True
                # (glm5next common/attention.py:604).
                #
                # Where the family ALSO folds the indexer's k-norm into that same call,
                # its width joins this node's traffic. deepseek_v32 passes index_k and
                # the indexer's norm weight/bias/eps into the one fused_norm_rope
                # (deepseek_v32/attention.py:378-392), and that kernel still reads,
                # normalises and writes index_k -- fusion removes a LAUNCH, not the HBM
                # traffic. Suppressing the separate index_k_norm node without adding its
                # width here would delete bytes the kernel really moves.
                # The folded width belongs only to layers that actually RUN the
                # indexer. A skipped layer takes the else at
                # deepseek_v32/attention.py:339-360 with has_indexer = False, and
                # fused_norm_rope substitutes dummies and skips the indexer program
                # under HAS_INDEXER -- so its norm moves the two latents alone. Gated on
                # the per-layer state rather than the architecture, because
                # attention_block() builds the skipped kinds too.
                norm_width = q_lora + kv_lora
                if layout["fused_index_norm"] and indexed:
                    norm_width += int(require_key(cfg, "index_head_dim", model))
                stages.append(latent_norm("qkv_a_layernorm", norm_width))
            else:
                # Two calls, in the order the generic forward makes them: q_a_layernorm
                # right after q_a_proj (deepseek_v2.py:598) and kv_a_layernorm after the
                # KV A-projection (:608).
                stages.append(latent_norm("q_a_layernorm", q_lora))
                stages.append(latent_norm("kv_a_layernorm", kv_lora))
            stages.append(gemm("q_b_proj", nq * qk_head, q_lora))
        else:
            # No q_lora_rank: vLLM takes the else branch and builds a direct q_proj at
            # full width, with only the KV side compressed (deepseek-v2-lite).
            stages.append(a_stage(gemm("kv_a_proj", kv_lora + rope, hidden)))
            # Only the KV side is compressed here, so there is one latent norm and
            # nothing to fuse it with.
            stages.append(latent_norm("kv_a_layernorm", kv_lora))
            stages.append(gemm("q_proj", nq * qk_head, hidden))
        # The up-projection of the cached latent into per-head nope + value widths. Read
        # on every decode step for every cached token, so its width is the one a fused
        # node hid most consequentially.
        stages.append(gemm("kv_b_proj", nq * (nope + v), kv_lora))
        post_attn = []
        if q_lora and cfg.get("mla_use_output_gate"):
            # The sigmoid-multiply itself, which runs on the attention output before
            # o_proj: read the output and the gate, write the product.
            post_attn.append(dict(norm("mla_output_gate"),
                                  bytes_per_token=3 * nq * v * act))
        return [
            norm("input_norm"),
            *[staged(n) for n in stages],
            attn,
            *post_attn,
            staged(gemm("o_proj", hidden, nq * v)),
            collective("AllReduce", "attn_out"),
        ]
    else:
        dh = attn["d_h"]
        qkv_out = (nq + 2 * attn["n_kv"]) * dh
        o_in = nq * dh
    # A config that states attn_output_gate (Qwen3-Next, Qwen3.5 and 3.6 state it true) has
    # Qwen3NextAttention project a gate beside the query: qkv_proj holds twice the query rows,
    # the two are split per head, and the attention output is multiplied by sigmoid(gate)
    # before o_proj (model_executor/models/qwen3_next.py:335-341, 455-500@3b3ffc97). The
    # multiply reads the output and the gate and writes the product.
    gated = cfg.get("attn_output_gate") is True
    if gated:
        qkv_out += nq * dh
    gate = [dict(norm("attn_output_gate"), bytes_per_token=3 * nq * dh *
                 DTYPE_WIDTHS[base_dtype(cfg, raw or cfg, model)])] if gated else []
    return [
        norm("input_norm"),
        gemm("qkv_proj", qkv_out, hidden),
        attn,
        *gate,
        gemm("o_proj", hidden, o_in),
        collective("AllReduce", "attn_out"),
    ]


def indexed_layers(cfg: dict[str, Any], model: str, layers: int) -> list[bool] | None:
    """Which layers actually build an indexer, or None where the family has no indexer.

    A DSA config does not necessarily index every layer. vLLM computes a per-layer
    `skip_topk` and constructs the indexer only when it is false
    (models/deepseek_v32/attention.py:166-200, where GlmMoeDsaForCausalLM is served):

        if index_topk_pattern is None:
            skip_topk = max(layer_id - index_skip_topk_offset + 1, 0) % index_topk_freq != 0
        elif 0 <= layer_id < len(index_topk_pattern):
            skip_topk = index_topk_pattern[layer_id] == "S"
        else:
            skip_topk = False

    The defaults matter: freq 1 and offset 2 make every layer indexed, which is why the
    families that declare neither field are unaffected. glm-5.2, glm-5.2-fp8 and glm-5.3
    declare freq 4 with offset 3 over 78 layers, which indexes 21 of them -- so charging
    all 78 for the scorer and its projections overprices that work by 78/21.

    Returns a per-layer list so a handler can key its layer kinds off it rather than
    collapsing indexing to one model-wide flag."""
    if not (pick(cfg, "index_topk") and cfg.get("index_n_heads") is not None):
        return None
    pattern = cfg.get("index_topk_pattern")
    if pattern is not None:
        if len(pattern) < layers:
            raise DeriveError(
                f"{model}: index_topk_pattern has {len(pattern)} entries for {layers} "
                f"layers; a layer past the end would silently take the indexed branch")
        unknown = set(pattern[:layers]) - {"S", "I"}
        if unknown:
            raise DeriveError(
                f"{model}: index_topk_pattern names {sorted(unknown)}; this deriver "
                f"reads 'S' as skipped and anything else as indexed, so an unexpected "
                f"code would be priced as indexed on a guess")
        return [pattern[i] != "S" for i in range(layers)]
    freq = int(cfg.get("index_topk_freq") or 1)
    offset = cfg.get("index_skip_topk_offset")
    offset = 2 if offset is None else int(offset)
    if freq < 1:
        raise DeriveError(
            f"{model}: index_topk_freq is {freq}; the modulus must be at least 1")
    return [max(i - offset + 1, 0) % freq == 0 for i in range(layers)]


def lightning_indexer(cfg: dict[str, Any], model: str, hidden: int,
                      nodes: list[dict[str, Any]],
                      raw: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Splice a DSA lightning indexer in front of the attention node.

    The indexer is what makes a sparse latent read sparse: it scores every cached
    position to select the top-k the attention then reads. That makes it the ONLY
    context-proportional term in such a layer -- measured at 3.53x over a 12x context
    increase where the attention it feeds moves 1.18x -- so it is its own node, with no
    window, rather than folded into a bounded attention.

    A graph recording index_topk without this node asserts a selection it does not
    charge for, which understates the dominant long-context cost. Shared by every family
    that ships the indexer rather than reimplemented per handler, which is how the
    GLM-5 family came to declare the full indexer spec and emit none of it."""
    index_heads = int(require_key(cfg, "index_n_heads", model))
    index_dim = int(require_key(cfg, "index_head_dim", model))
    kpool = int(cfg.get("index_kpool") or 0)
    q_lora = int(cfg.get("q_lora_rank") or 0)
    at = next(i for i, n in enumerate(nodes) if n.get("op") == "Attention")

    # One shape for every family that reaches this helper, because vLLM builds one:
    # GlmMoeDsaForCausalLM is served by the deepseek_v32 module (its __init__ aliases
    # GlmMoeDsaForCausalLM = DeepseekV32ForCausalLM), and that indexer
    # (models/deepseek_v32/attention.py:71-85) constructs exactly what glm5next's does
    # (models/glm5next/common/attention.py:265-282):
    #
    #   wq_b              q_lora_rank -> n_head * head_dim      (ReplicatedLinear)
    #   wk_weights_proj   hidden -> [head_dim, n_head]           (fused, ONE GEMM)
    #
    # The query stage reads the LATENT rank, not hidden. An earlier revision of this
    # helper emitted a single hidden-wide GEMM of n_head*head_dim + head_dim, which
    # overstated the projection work -- 2.3x on GLM-5.3-Flash -- and had the wrong k.
    if not q_lora:
        raise DeriveError(
            f"{model}: a lightning indexer projects its query from the latent rank, "
            f"and the config declares no q_lora_rank to size wq_b from")
    # wk_weights_proj is constructed with quant_config=None in both implementations
    # (deepseek_v32/attention.py:78-86, glm5next/common/attention.py:274-281), so it is
    # served unquantized whatever the checkpoint's global width. The fp8 GLM DSA graphs
    # would otherwise inherit fp8 for a matrix the runtime keeps at the base width.
    base = base_dtype(cfg, raw, model)
    # wk_weights_proj is built quant_config=None in BOTH implementations
    # (deepseek_v32/attention.py:78-86, glm5next/common/attention.py:274-281), so it
    # always takes the base width. wq_b takes it only where the whole module is
    # unquantized: deepseek_v32 hands wq_b the real quant_config.
    module_base = mla_module_unquantized(raw, cfg)
    wq_b = gemm("index_wq_b", index_heads * index_dim, q_lora)
    if module_base:
        wq_b = dict(wq_b, weight_dtype=base)
    projections = [
        wq_b,
        dict(gemm("index_wk_weights_proj", index_dim + index_heads, hidden),
             weight_dtype=base),
    ]
    # The FP32 head gate is glm5next's ALONE. Its forward keeps the first head_dim rows
    # of wk_weights_proj for K, then caches the remaining n_head rows transposed to FP32
    # and runs its own matmul against fp32 activations -- `weights =
    # torch.mm(hidden_states.float(), self._wp_fp32)` (glm5next/common/attention.py
    # 341-350) -- which is a second launch and a resident FP32 copy.
    #
    # deepseek_v32 does NOT: it slices index_weights straight out of the same GEMM's
    # result and hands it to fused_q (deepseek_v32/attention.py:309-315, 433-446), with
    # no FP32 copy and no second matmul. Emitting this node for that family would invent
    # an FP32 launch on every indexed glm-5* layer, so it is gated on the architecture
    # rather than on the presence of an indexer.
    if recomputes_head_gate(raw, cfg):
        projections.append(dict(gemm("index_head_gate_proj", index_heads, hidden),
                                weight_dtype="fp32"))
    if kpool > 1:
        if raw is None:
            raise DeriveError(
                f"{model}: the kpool compression pass sizes its traffic from the "
                f"declared activation width, so this call must pass raw")
        # The compression gate is BF16 in the checkpoint, and glm5next -- the only
        # family with a pooled indexer -- builds the module unquantized anyway.
        projections.append(dict(gemm("index_kpool_compress_gate", index_dim, hidden),
                                weight_dtype=base))
        # The compression kernel runs ONE PROGRAM PER POOL, not per token
        # (nvidia/ops/kpool_compress.py:165-245), so its figure is per-pool traffic
        # amortized over the index_kpool tokens that fill one pool -- bytes_per_token is
        # charged once per model token by a cost model.
        #
        # Per pool, read off the kernel: slot_score is loaded in BOTH passes (the
        # per-dim max for softmax stability, then the weighted sum), the FP32 APE row
        # likewise, slot_k once, and the result is one Hadamard-rotated fp8 vector plus
        # its fp32 scale.
        # Each tensor at its STORED width, not the width the kernel accumulates in.
        # slot_score is bf16: gate_score comes from F.linear over bf16 hidden states and
        # the bf16 compression gate, and the tail cache documents its own copy as the
        # "bf16 gate score" (common/attention.py:172). The Triton load casts to fp32 in
        # registers, which costs no HBM. Only the APE is genuinely fp32 in memory.
        act = DTYPE_WIDTHS[base_dtype(cfg, raw, model)]
        f32 = DTYPE_WIDTHS["fp32"]
        per_pool = (2 * kpool * index_dim * act       # slot_score, bf16, both passes
                    + 2 * kpool * index_dim * f32     # APE rows, fp32, both passes
                    + kpool * index_dim * act         # slot_k, bf16
                    + index_dim + f32)                # fp8 vector + its fp32 scale
        projections.append({
            "op": "Elementwise",
            "role": "index_kpool_compress",
            "bytes_per_token": per_pool // kpool,
        })
        # The APE's read traffic is already inside that figure. It is NOT emitted as a
        # node of its own: the only primitive that could carry its bytes is a GEMM, and
        # a GEMM means 2*n*k FLOPs per token plus a launch in the consuming kernel
        # (blis-latency-kernel internal/price/plan.go:266-269). The APE is a storage-only
        # [index_kpool, index_head_dim] fp32 table consumed inside the pooling kernel, so
        # a GEMM would invent 1,024 FLOPs/token and a launch per indexed layer -- a worse
        # error than the residency it would record. Representing resident parameter bytes
        # that carry no compute needs a schema primitive the ModelGraph does not have;
        # tracked rather than faked.
    # The indexer's k-norm is a node only where it is its OWN launch. deepseek_v32 folds
    # it into the same fused_norm_rope call as the two latent norms
    # (deepseek_v32/attention.py:378-392), so emitting it there would charge a
    # normalisation kernel that family does not launch -- the traffic is already in the
    # fused latent norm. glm5next runs _fused_indexer_k_norm separately (:352), so it
    # keeps its node.
    #
    # Where it is emitted, it reads and writes at the ACTIVATION width:
    # _fused_indexer_k_norm is `F.layer_norm(x.float(), ...).type_as(x)`
    # (glm5next/common/attention.py:55-59), so the fp32 cast is a temporary inside the
    # fused kernel and x is the bf16 output of the unquantized wk_weights_proj. Sizing
    # this from the accumulation dtype would double its HBM traffic.
    if not mla_layout(raw or {}, cfg).get("fused_index_norm"):
        projections.append(dict(norm("index_k_norm"),
                                bytes_per_token=2 * index_dim
                                * DTYPE_WIDTHS[base_dtype(cfg, raw, model)]))

    scorer = {
        "op": "Attention",
        "holds_engine_kv": False,
        "role": "block_index_scores",
        "kind": "gqa",
        "n_q": index_heads,
        "n_kv": 1,
        "d_h": index_dim,
    }
    if kpool > 1:
        # The scan is over POOLED candidates: one K state per index_kpool tokens, which
        # vLLM expresses as the cache spec's tokens_per_state and sizes as
        # max_model_len // index_kpool (common/attention.py:128-131, 314).
        #
        # index_topk is deliberately NOT set here. The scorer must score EVERY pooled
        # candidate in order to discover the top-k; the selection bounds the main MLA
        # read, which already carries index_topk. Setting it here would make the scorer
        # read only the answers it exists to find, and would cap the one
        # context-proportional term in the layer at a constant. DeepSeek-V4's
        # representation draws the same line: block_index_scores is unbounded and only
        # the downstream sparse MLA node carries the top-k.
        scorer["kind"] = "sparse_mla"
        scorer["compress_ratio"] = kpool
    # The whole indexer runs on every rank: neither implementation splits it across tensor
    # parallelism. wq_b is a ReplicatedLinear, wk_weights_proj a MergedColumnParallelLinear
    # with disable_tp=True, and the head gate, the kpool gate and the norms act on those
    # whole outputs (vllm/models/deepseek_v32/attention.py:73-87, which serves
    # GlmMoeDsaForCausalLM, and vllm/models/glm5next/common/attention.py:249-281, both
    # building wk_weights_proj in layers/sparse_attn_indexer.py:1832-1868, at 3b3ffc97;
    # n_head = config.index_n_heads, undivided), so the scorer computes all
    # index_n_heads heads a rank. Left at the default split, a TP8 rank was charged an eighth of its scoring,
    # the one term in the layer that grows with context.
    # The fused A-projection is replicated too: DeepSeekV2FusedQkvAProjLinear is a
    # MergedColumnParallelLinear with disable_tp=True (deepseek_v2.py:892-907; built at
    # deepseek_v32/attention.py:259, glm5next/common/attention.py:465 and, with disable_tp=True
    # spelled out, kimi_k3/nvidia/mla.py:243-253, at 3b3ffc97). Every rank reads and runs
    # all of it; left at the default it was charged an eighth of its weight and FLOPs at TP8.
    nodes = [dict(n) if n.get("role") == "qkv_a_proj" else n for n in nodes]
    return nodes[:at] + projections + [scorer] + nodes[at:]


# --- Architecture handlers ------------------------------------------------------
# One handler per family. A family whose layer sequence is uniform returns one layer
# kind and a repeat; a hybrid returns several kinds and the sequence that orders them.
# An architecture with no handler raises rather than falling back on a default, which
# is what keeps a misread config from becoming a plausible-looking graph.


def handler_dense(cfg, raw, model):
    """Llama, Mistral, Qwen2/3, Yi, CodeLlama: GQA attention and a dense MLP.

    A sliding window, where the config declares one, changes the attention kind: the
    per-token read is bounded by the window rather than by context length."""
    hidden = int(require(cfg, "hidden_size", model))
    window = pick(cfg, "sliding_window")
    # A declared window is inert unless the config also switches it on. Qwen2.5 ships
    # use_sliding_window: false with a window value present, and pricing it as
    # windowed would understate every layer's KV read.
    if window and cfg.get("use_sliding_window") is False:
        window = None
    nodes = attention_block(cfg, model, hidden, raw=raw, window=window)
    nodes += [norm("post_attn_norm")]
    nodes += dense_mlp(cfg, model, hidden)
    nodes += [collective("AllReduce", "mlp_out")]
    kind = {"id": "dense", "nodes": nodes, "edges": chain(nodes)}
    layers = int(require(cfg, "num_layers", model))
    return [kind], {"pattern": ["dense"], "repeat": layers}


# The per-layer attention keys of a Granite config that make its layers differ from one
# another: vLLM's granite_layer_attn_params reads layer_types (a sliding window on the layers
# it names), attention_sinks (per-head sink logits) and layer_rope_theta (a per-layer RoPE base)
# (vllm/model_executor/models/granite.py:80-109@3b3ffc97). handler_dense prices one uniform
# full-attention layer, so a config stating any of them is refused rather than mispriced.
GRANITE_PER_LAYER_KEYS = ("layer_types", "attention_sinks", "layer_rope_theta")


def handler_granite(cfg, raw, model):
    """Granite (GraniteForCausalLM): Llama's decoder, GQA attention and a SiLU-gated dense MLP,
    with four scalar multipliers (embedding, attention scale, residual branch, logits), none of
    which is a weight or a GEMM. vLLM's GraniteModel scales the embedding, each residual branch
    and the logits by a constant (granite.py:306, 311, 379, 447-452@3b3ffc97), elementwise work
    torch.compile fuses into the neighboring kernels, so the layer is handler_dense's.

    The head ties to the embedding exactly when the config's tie_word_embeddings says so
    (granite.py:444-445@3b3ffc97); transformers' GraniteConfig defaults it to false, the
    deriver's reading of an absent key. A sliding_window value alone is inert: vLLM reads it only
    on the layers layer_types names, which this handler refuses."""
    stated = [k for k in GRANITE_PER_LAYER_KEYS if cfg.get(k) is not None]
    if stated:
        raise DeriveError(f"{model}: the config states {stated}, per-layer attention this "
                          f"handler does not price (granite.py:80-109@3b3ffc97)")
    act = cfg.get("hidden_act", "silu")
    if act != "silu":
        # GraniteMLP raises on any other activation (granite.py:138-141@3b3ffc97).
        raise DeriveError(f"{model}: hidden_act is {act!r}; vLLM's GraniteMLP runs silu only")
    dense = {k: v for k, v in cfg.items() if k not in ALIASES["sliding_window"]}
    return handler_dense(dense, raw, model)


def handler_dense_placed(cfg, raw, model):
    """Llama, priced by handler_dense, with a ModelOpt checkpoint's widths placed node by
    node: NVIDIA's Llama-3.3-70B-Instruct FP8 and FP4 state their quantization only in
    hf_quant_config.json, which vLLM reads and the deriver does not, so their entries pin the
    shards' safetensors headers and the widths are read from those (SUB-15). A checkpoint
    that is not ModelOpt and pins no headers keeps handler_dense's graph."""
    return modelopt_placed(handler_dense(cfg, raw, model), raw, model)


def inkling_expert_widths(cfg: dict[str, Any], model: str, layers: int, first_sparse: int) -> list[str | None]:
    """The stored width of every sparse layer's routed experts (None for a dense layer), read
    from the pinned headers when the entry pins them (SUB-15), else the base width.

    Inkling-NVFP4's config.json states no quantization (its ModelOpt block is in
    hf_quant_config.json, which the engine reads and this deriver does not), so the tensors say.
    An NVFP4 expert weight is U8, two values a byte, with an F8_E4M3 `.scale` of one column per
    16 values; a BF16 one is the layer ModelOpt's exclusion list leaves out (layer 2 of the
    published checkpoint). Every other weight the headers hold must be BF16, the width the nodes
    outside the experts are priced at; another layout is refused, never guessed."""
    if _HEADERS is None:
        return [None if i < first_sparse else "base" for i in range(layers)]
    hidden = int(require(cfg, "hidden_size", model))
    experts = int(require(cfg, "num_experts", model))
    inner = int(pick(cfg, "moe_ffn_size") or require(cfg, "ffn_size", model))
    out: list[str | None] = []
    for i in range(layers):
        if i < first_sparse:
            out.append(None)
            continue
        pre = f"model.llm.layers.{i}.mlp.experts."
        w13, w2, s13, s2 = (_HEADERS.get(pre + k) for k in
                            ("w13_weight", "w2_weight", "w13_weight.scale", "w2_weight.scale"))
        if not (w13 and w2):
            raise DeriveError(f"{model}: the pinned headers hold no expert weights for layer {i}")
        if w13["dtype"] == "BF16" and w2["dtype"] == "BF16" and not (s13 or s2):
            width, packed, group = "base", 1, None
        elif (w13["dtype"], w2["dtype"]) == ("U8", "U8") and s13 and s2 \
                and (s13["dtype"], s2["dtype"]) == ("F8_E4M3", "F8_E4M3"):
            width, packed, group = "nvfp4", 2, 16
        else:
            raise DeriveError(f"{model}: layer {i} stores its experts as {w13['dtype']}/{w2['dtype']}"
                              f"{' with scales' if s13 else ''}, neither NVFP4 nor BF16")
        want = {"w13": (w13["shape"], [experts, hidden, 2 * inner // packed]),
                "w2": (w2["shape"], [experts, hidden, inner // packed])}
        if group:
            want["w13 scale"] = (s13["shape"], [experts, hidden, 2 * inner // group])
            want["w2 scale"] = (s2["shape"], [experts, hidden, inner // group])
        for what, (got, expect) in want.items():
            if got != expect:
                raise DeriveError(f"{model}: layer {i} {what} is {got}, not {expect}")
        out.append(width)
    # Outside the routed experts every weight is BF16 (the attention, the router, the shared
    # experts, the dense MLPs, the embeddings and the head): the nodes there take the base width.
    for name, t in _HEADERS.items():
        if t["dtype"] in ("BF16", "F32", "I64"):
            continue
        if not (".mlp.experts." in name and name.rsplit(".mlp.experts.", 1)[1].split(".")[0] in ("w13_weight", "w2_weight")):
            raise DeriveError(f"{model}: {name} is stored {t['dtype']}, outside the routed experts "
                              f"where every weight is BF16")
    return out


def inkling_layers(cfg, raw, model, layers, local, window, sparse_nodes, dense_nodes):
    """Inkling's layer kinds and sequence: attention (sliding-window or full) then a dense or a
    sparse MLP, the sparse one at the width its experts are stored.

    The first `dense_mlp_idx` layers have a dense MLP of `dense_intermediate_size`, the rest a
    routed one (transformers' InklingConfig, configuration_inkling.py:169-173 reads
    dense_mlp_idx into mlp_layer_types and dense_intermediate_size into intermediate_size). A
    sliding-window layer has its own head geometry, swa_num_attention_heads and
    swa_num_key_value_heads (modeling_inkling.py:195@transformers main), where a full layer
    reads num_attention_heads and num_key_value_heads."""
    dense_n = int(cfg.get("dense_mlp_idx") or 0)
    dense_ffn = cfg.get("dense_intermediate_size")
    if dense_n and not dense_ffn:
        raise DeriveError(f"{model}: dense_mlp_idx {dense_n} and no dense_intermediate_size")
    swa = {"num_attention_heads": cfg.get("swa_num_attention_heads", cfg.get("num_attention_heads")),
           "num_key_value_heads": cfg.get("swa_num_key_value_heads", cfg.get("num_key_value_heads")),
           "head_dim": cfg.get("swa_head_dim", cfg.get("head_dim"))}
    widths = inkling_expert_widths(cfg, model, layers, dense_n)
    made, kinds, sequence = {}, [], []
    for i in range(layers):
        is_local = i in local
        mlp = "dense" if i < dense_n else "moe"
        width = widths[i] if widths[i] not in (None, "base") else None
        kid = f"{'swa' if is_local else 'full'}_{mlp}" + (f"_{width}" if width else "")
        if kid not in made:
            over = swa if is_local else None
            if mlp == "dense":
                nodes = dense_nodes(win=window if is_local else None, over=over, ffn=int(dense_ffn))
            else:
                nodes = sparse_nodes(win=window if is_local else None, over=over, routed=width)
            made[kid] = {"id": kid, "nodes": nodes, "edges": chain(nodes)}
            kinds.append(made[kid])
        sequence.append(kid)
    return kinds, sequence


def llama4_layers(cfg, model, layers, sparse_nodes, dense_nodes):
    """Llama-4's decoder layers, each the pair (MLP kind, attention kind).

    MLP: vLLM builds layer i as Llama4MoE where interleave_moe_layer_step > 0 and
    (i + 1) % interleave_moe_layer_step == 0, and as a dense LlamaMLP of
    intermediate_size_mlp otherwise (Llama4DecoderLayer,
    vllm/model_executor/models/llama4.py:336-355@3b3ffc97). A stated moe_layers is not what
    vLLM reads, so one that disagrees with the step is refused rather than either priced.

    Attention: layer i is NoPE where no_rope_layers[i] == 0, and every other layer runs
    ChunkedLocalAttention over attention_chunk_size (llama4.py:182-184, 248-262@3b3ffc97).
    An empty or absent no_rope_layers takes transformers' default, NoPE on every
    no_rope_layer_interval-th layer (default 4), as an unset attention_chunk_size takes
    8192 (Llama4TextConfig, configuration_llama4.py:168-183 in transformers v5.19.0,
    b39d97c8, the release the oracle lock pins). The chunk bounds the read, not the
    cache: vLLM keeps every token's KV for these layers (see Node.AttentionChunk).
    """
    step = int(cfg.get("interleave_moe_layer_step", 1))
    moe = [step > 0 and (i + 1) % step == 0 for i in range(layers)]
    stated = cfg.get("moe_layers")
    if stated is not None and sorted(int(i) for i in stated) != [i for i in range(layers) if moe[i]]:
        raise DeriveError(
            f"{model}: moe_layers {stated} disagrees with interleave_moe_layer_step {step}, "
            f"which is what vLLM builds from (llama4.py:336-339@3b3ffc97)")
    interval = int(cfg.get("no_rope_layer_interval", 4))
    rope = cfg.get("no_rope_layers") or [int((i + 1) % interval != 0) for i in range(layers)]
    if len(rope) != layers:
        raise DeriveError(f"{model}: no_rope_layers has {len(rope)} entries for {layers} layers")
    chunk = cfg.get("attention_chunk_size", 8192)
    if chunk is not None and int(chunk) < 1:
        raise DeriveError(f"{model}: attention_chunk_size {chunk} is not a positive span")
    dense_ffn = int(require_key(cfg, "intermediate_size_mlp", model)) if not all(moe) else None

    def chunked(nodes):
        return [dict(n, attention_chunk=int(chunk)) if n.get("op") == "Attention" else n
                for n in nodes]

    kinds, sequence = [], []
    for i in range(layers):
        local = bool(rope[i]) and bool(chunk)
        kid = ("chunked" if local else "full") + ("_moe" if moe[i] else "_dense")
        sequence.append(kid)
        if kid in {k["id"] for k in kinds}:
            continue
        nodes = sparse_nodes() if moe[i] else dense_nodes(ffn=dense_ffn)
        nodes = chunked(nodes) if local else nodes
        kinds.append({"id": kid, "nodes": nodes, "edges": chain(nodes)})
    return kinds, compress(sequence)


def handler_moe(cfg, raw, model):
    """Mixtral, Qwen3-MoE, Llama-4, Granite-MoE, Inkling, DeepSeek-V2, GLM: attention
    plus a routed expert layer.

    Where a config alternates dense and sparse MLP layers, the dense ones become a
    prologue: the sequence has no repeating unit that includes them.

    Llama-4 interleaves on two axes of its own and is derived by llama4_layers.
    """
    hidden = int(require(cfg, "hidden_size", model))
    layers = int(require(cfg, "num_layers", model))

    window = pick(cfg, "sliding_window")
    if window and cfg.get("use_sliding_window") is False:
        window = None

    # A family in this group may ship a DSA lightning indexer: the GLM-5 generations
    # declare model_type glm_moe_dsa with a full index_n_heads/index_head_dim/index_topk
    # spec, and attention() reads the topk into kind=sparse_mla. The selection work is
    # a node of its own, and omitting it leaves the graph asserting a top-k it never
    # charges for -- which is what happened here across 78 layers per model.
    # ...but not necessarily on every layer. indexed_layers() expands the config's own
    # skip_topk rule, which for glm-5.2/5.2-fp8/5.3 indexes 21 of 78 layers. Keyed per
    # layer rather than per model: a single flag charged all 78 for a scorer that 57 of
    # them never build.
    index_map = indexed_layers(cfg, model, layers)
    indexed_any = index_map is not None and any(index_map)
    indexed_all = index_map is not None and all(index_map)
    # A layer kind must be uniform in whether it indexes, so a partially-indexed model
    # needs the distinction carried in the kind id.
    split_index = indexed_any and not indexed_all

    def attn_nodes(win=None, index=None, over=None):
        use = indexed_any if index is None else index
        n = attention_block(dict(cfg, **over) if over else cfg, model, hidden, raw=raw, window=win, indexed=use)
        n = lightning_indexer(cfg, model, hidden, n, raw) if use else n
        if indexed_any:
            # A DSA model's layers that skip the indexer still build the same fused A-projection,
            # whole on every rank (see lightning_indexer); a layer kind must not differ from its
            # indexed sibling in how that node is laid out.
            n = [dict(x) if x.get("role") == "qkv_a_proj" else x for x in n]
        return n

    def sparse_nodes(win=None, index=None, over=None, routed=None):
        n = attn_nodes(win, index, over)
        n += [norm("post_attn_norm"),
              *moe_block(cfg, model, hidden, raw, family=architecture_of(raw, model), routed_width=routed),
              collective("All2All", "moe_dispatch_combine"),
              collective("AllReduce", "mlp_out")]
        return n

    def dense_nodes(win=None, index=None, over=None, ffn=None):
        n = attn_nodes(win, index, over)
        n += [norm("post_attn_norm")] + dense_mlp(dict(cfg, intermediate_size=ffn) if ffn else cfg, model, hidden)
        n += [collective("AllReduce", "mlp_out")]
        return n

    def suffix(index: bool) -> str:
        """The kind-id suffix that keeps an indexed layer distinct from a skipped one."""
        if not split_index:
            return ""
        return "_indexed" if index else "_noindex"

    # The MTP module always builds an indexer, whatever the base skip rule says. vLLM
    # evaluates the draft at layer_id == num_hidden_layers and then constructs under
    # `if not skip_topk or is_mtp_layer` (deepseek_v32/attention.py:179-200), so the
    # is_mtp_layer term forces it even on a frequency-4 config whose layer 78 would skip.
    # Without a declared draft kind, derive()'s fallback mirrors the last DECLARED kind,
    # which on these configs is the unindexed one -- underpricing the draft indexer on
    # every speculative step.
    #
    # The DeepSeek family's MTP layer also runs its own input stage before the decoder block,
    # once a draft token: enorm over the token embedding, hnorm over the previous hidden state,
    # and eh_proj, an nn.Linear(2 x hidden -> hidden) over the two concatenated
    # (DeepSeekMultiTokenPredictorLayer, model_executor/models/deepseek_mtp.py:80-125@3b3ffc97;
    # GLM-5's in vllm/models/deepseek_v32/nvidia/mtp.py:72-75). It is a plain nn.Linear, built
    # with no quant config and no tensor-parallel split, so it is BF16 on every rank whatever the
    # checkpoint's quantization. A mirror of a decoder kind has none of it, so these families
    # always declare their draft kind.
    def declare_draft(kinds: list[dict[str, Any]]) -> None:
        if not int(pick(cfg, "num_spec_tokens") or 0):
            return
        eh = architecture_of(raw, model) in DEEPSEEK_MTP_ARCHS
        if not split_index and not eh:
            return
        nodes = sparse_nodes(window, True if split_index else None)
        if eh:
            base = base_dtype(cfg, raw, model)
            nodes = [norm("mtp_enorm"), norm("mtp_hnorm"),
                     dict(gemm("mtp_eh_proj", hidden, 2 * hidden), weight_dtype=base),
                     *nodes]
            if architecture_of(raw, model) in MTP_FINAL_NORM_ARCHS:
                nodes.append(norm("mtp_final_norm"))
        kinds.append({"id": DRAFT_KIND_ID, "nodes": nodes, "edges": chain(nodes)})


    if architecture_of(raw, model) == "Llama4ForConditionalGeneration":
        return llama4_layers(cfg, model, layers, sparse_nodes, dense_nodes)

    # A per-layer ATTENTION-kind vector, which is a different thing from the per-layer
    # MLP-type vector handled below: this one says which layers see a bounded window
    # while every layer keeps the same MLP. gpt-oss declares it as layer_types over
    # "sliding_attention" and "full_attention".
    #
    # Checked against the layer count rather than trusted: a vector of the wrong length
    # would silently price a different depth than the config states.
    attn_types = cfg.get("layer_types")
    if attn_types and window:
        if len(attn_types) != layers:
            raise DeriveError(
                f"{model}: layer_types has {len(attn_types)} entries for {layers} layers"
            )
        unknown = set(attn_types) - {"sliding_attention", "full_attention"}
        if unknown:
            raise DeriveError(
                f"{model}: layer_types names {sorted(unknown)}, which this handler cannot "
                f"price; add the kind rather than defaulting it to full attention"
            )
        if split_index:
            raise DeriveError(
                f"{model}: a per-layer attention-kind vector AND a partial indexer "
                f"pattern would make the layer kind a three-way product; no committed "
                f"config does both, so this handler refuses rather than pricing one "
                f"dimension and dropping the other")
        swa = sparse_nodes(win=window)
        full = sparse_nodes(win=None)
        kinds = [
            {"id": "swa_moe", "nodes": swa, "edges": chain(swa)},
            {"id": "full_moe", "nodes": full, "edges": chain(full)},
        ]
        sequence = ["swa_moe" if t == "sliding_attention" else "full_moe"
                    for t in attn_types]
        return kinds, compress(sequence)

    # Inkling interleaves sliding-window and full-attention layers on a declared
    # index list; every other member of this family is uniform in attention kind.
    local_ids = cfg.get("local_layer_ids")
    if local_ids and window:
        if split_index:
            raise DeriveError(
                f"{model}: a declared local-layer list AND a partial indexer pattern "
                f"would make the layer kind a three-way product; no committed config "
                f"does both, so this handler refuses rather than dropping one")
        local = set(int(i) for i in local_ids)
        if raw.get("architectures", [None])[0] != "InklingForConditionalGeneration":
            swa = sparse_nodes(win=window)
            full = sparse_nodes(win=None)
            kinds = [
                {"id": "swa_moe", "nodes": swa, "edges": chain(swa)},
                {"id": "full_moe", "nodes": full, "edges": chain(full)},
            ]
            return kinds, compress(["swa_moe" if i in local else "full_moe" for i in range(layers)])
        kinds, sequence = inkling_layers(cfg, raw, model, layers, local, window,
                                         sparse_nodes, dense_nodes)
        # Inkling's stage boundary carries hidden_states alone at the model dtype, not
        # vLLM's standard hidden_states + residual pair: the pending short-conv residual
        # add is applied before the send (make_empty_intermediate_tensors_factory(
        # ["hidden_states"]), inkling/nvidia/model.py:294-296, 354-359@v0.32.0; add_rmsnorm
        # allocates its output like the residual, nvidia/ops/norm.py:160-161).
        boundary = hidden * DTYPE_WIDTHS[base_dtype(cfg, raw, model)]
        return kinds, compress(sequence), {
            "global": {"pipeline_boundary_bytes_per_token": boundary}}

    # A per-layer MLP type vector marks which layers are sparse.
    mlp_types = cfg.get("mlp_layer_types")
    if mlp_types:
        if len(mlp_types) != layers:
            raise DeriveError(
                f"{model}: mlp_layer_types has {len(mlp_types)} entries for "
                f"{layers} layers"
            )
        # The kind of a layer is the pair (mlp type, does it index), because a skipped
        # layer builds no indexer at all. Only the combinations the sequence actually
        # uses are emitted.
        sequence = []
        for i, t in enumerate(mlp_types):
            idx = True if index_map is None else index_map[i]
            sequence.append(("attn_moe" if t == "sparse" else "attn_dense") + suffix(idx))
        kinds = []
        for mlp_t, builder in (("dense", dense_nodes), ("moe", sparse_nodes)):
            for idx in (True, False):
                kid = ("attn_moe" if mlp_t == "moe" else "attn_dense") + suffix(idx)
                if kid in {k["id"] for k in kinds} or kid not in set(sequence):
                    continue
                nodes = builder(window, idx)
                kinds.append({"id": kid, "nodes": nodes, "edges": chain(nodes)})
        declare_draft(kinds)
        # compress() finds the trailing uniform run itself, which is the common shape
        # here: a short dense prologue then sparse throughout.
        return kinds, compress(sequence)

    # A first_k_dense_replace count does the same job as a type vector.
    first_dense = int(cfg.get("first_k_dense_replace") or 0)
    if split_index:
        # A partially-indexed stack has no single repeated layer, so the sequence is
        # expanded per layer and compress() finds whatever period it really has.
        sequence = []
        for i in range(layers):
            base = "attn_dense" if i < first_dense else "attn_moe"
            sequence.append(base + suffix(index_map[i]))
        kinds = []
        for kid in dict.fromkeys(sequence):
            idx = kid.endswith("_indexed")
            builder = dense_nodes if kid.startswith("attn_dense") else sparse_nodes
            nodes = builder(window, idx)
            kinds.append({"id": kid, "nodes": nodes, "edges": chain(nodes)})
        declare_draft(kinds)
        return kinds, compress(sequence)
    sparse = sparse_nodes(window)
    kinds = [{"id": "attn_moe", "nodes": sparse, "edges": chain(sparse)}]
    if first_dense:
        dense = dense_nodes(window)
        kinds.insert(0, {"id": "attn_dense", "nodes": dense, "edges": chain(dense)})
        declare_draft(kinds)
        return kinds, {
            "prologue": ["attn_dense"] * first_dense,
            "pattern": ["attn_moe"],
            "repeat": layers - first_dense,
        }
    declare_draft(kinds)
    return kinds, {"pattern": ["attn_moe"], "repeat": layers}


def ngram_table_rows(cfg: dict[str, Any], model: str) -> tuple[list[int], int]:
    """Row counts of the n-gram embedding's tables, and the width of one row, as
    NgramEmbedding builds them (modeling_longcat_ngram.py:60-95 at the pinned revision of the
    checkpoint, vllm/model_executor/models/longcat_flash_ngram.py:58-114@3b3ffc97).

    There are k x (n - 1) tables, k = emb_split_num and n = emb_neighbor_num. Table i has
    int(m + 2i + 1) rows, m = ngram_vocab_size_ratio x vocab_size, so every table has a different
    prime-sized modulus; each is hidden_size / (k x (n - 1)) wide. The shard headers of
    LongCat-Flash-Lite-FP8 agree: embedders.0 is [10223617, 256], embedders.11 [10223639, 256]."""
    k = int(require_key(cfg, "emb_split_num", model))
    n = int(require_key(cfg, "emb_neighbor_num", model))
    ratio = require_key(cfg, "ngram_vocab_size_ratio", model)
    hidden = int(require(cfg, "hidden_size", model))
    vocab = int(require(cfg, "vocab_size", model))
    if k < 1 or n < 2:
        raise DeriveError(f"{model}: emb_split_num {k} and emb_neighbor_num {n} describe no n-gram "
                          f"tables (the model builds k x (n - 1) of them)")
    tables = k * (n - 1)
    if hidden % tables:
        raise DeriveError(f"{model}: hidden_size {hidden} is not a multiple of the {tables} n-gram "
                          f"tables, so their rows have no whole width")
    m = ratio * vocab
    return [int(m + 2 * i + 1) for i in range(tables)], hidden // tables


def handler_longcat_flash_ngram(cfg, raw, model):
    """LongCat-Flash-Lite (LongcatFlashNgramForCausalLM), as vLLM builds it
    (vllm/model_executor/models/longcat_flash_ngram.py and longcat_flash.py, @3b3ffc97).

    A layer is FlashDecoderLayer (longcat_flash.py:246-367): two MLA attentions and two dense
    MLPs, and one routed MoE that runs beside the first MLP on the first attention's output and
    joins the second MLP's output at the end of the layer (the shortcut connection):

        norm0, attn0, norm0', MoE(x) ----------------------------+
                           `-> mlp0, norm1, attn1, norm1', mlp1 --+-> add

    Both attentions are DeepseekV2MLAAttention, so each holds its own latent KV cache: a layer
    owns two, which the graph states (a layer states one cache for one attention otherwise).
    The MoE routes over n_routed_experts plus zero_expert_num zero-computation experts. A token
    that picks a zero-computation expert gets its hidden state back scaled by the router weight
    (zero_expert_type identity) and runs no expert for that slot, but vLLM remaps the slot to
    expert 0 with weight 0 and runs it through the grouped GEMM all the same
    (router/zero_expert_router.py:70-100@3b3ffc97), so the GEMM prices all moe_topk slots; the
    identity output is its own elementwise pass.

    The input embedding is the token embedding averaged with k x (n - 1) hashed n-gram
    embeddings, each projected from hidden_size / (k x (n - 1)) up to hidden_size by its own
    matrix (NgramEmbedding.embed_batched). vLLM packs the tables into one row-sharded lookup
    and the projections into one batched matmul; the graph states the same two nodes. The
    checkpoint's quantization block (fp8, 128 x 128 blocks) lists the embedding, every n-gram
    table and projection, the norms, the router and lm_head in ignored_layers, so those are
    stored at the base width, as the shard headers show (BF16 tables and projections, an FP32
    router [384, 3072]); the attention, dense MLP and expert linears are F8_E4M3.

    The checkpoint also ships a one-layer MTP module (model.mtp.*), which its config does not
    enable (no num_nextn_predict_layers), so it is not priced."""
    hidden = int(require(cfg, "hidden_size", model))
    layers = int(require(cfg, "num_layers", model))
    vocab = int(require(cfg, "vocab_size", model))
    nq = int(require(cfg, "num_q_heads", model))
    act = DTYPE_WIDTHS[base_dtype(cfg, raw, model)]
    base = base_dtype(cfg, raw, model)
    if cfg.get("zero_expert_type") != "identity":
        raise DeriveError(f"{model}: zero_expert_type {cfg.get('zero_expert_type')!r}; this handler "
                          f"prices the identity zero-computation expert only")
    if int(cfg.get("zero_expert_num") or 0) < 1:
        raise DeriveError(f"{model}: no zero_expert_num, which the router's logits and the "
                          f"identity pass are sized from")
    if cfg.get("hidden_act", "silu") != "silu":
        raise DeriveError(f"{model}: hidden_act {cfg.get('hidden_act')!r}; FlashMLP supports silu only")
    if cfg.get("attention_bias"):
        raise DeriveError(f"{model}: attention_bias is set, which the MLA projections do not carry")
    if "fp8" not in str(raw_quant(cfg, model).get("quant_method", "")).lower():
        raise DeriveError(f"{model}: this handler places widths for the fp8 checkpoint, whose "
                          f"ignored_layers keep the embeddings, router and head at the base width")
    if cfg.get("disable_quant_module"):
        raise DeriveError(f"{model}: disable_quant_module {cfg.get('disable_quant_module')!r} builds "
                          f"the named modules unquantized, which this handler does not place")
    # LongcatFlashConfig defaults the key/value head count to the query head count
    # (configuration_longcat_flash.py:187-188, transformers v4.57.6); MLA pins n_kv to one anyway.
    layer_cfg = dict(cfg, num_key_value_heads=cfg.get("num_key_value_heads") or nq)

    latent = int(require(cfg, "kv_lora_rank", model)) + int(require(cfg, "qk_rope_head_dim", model))
    entry = latent * act

    def tagged(nodes: list[dict[str, Any]], i: int) -> list[dict[str, Any]]:
        # The second attention and MLP repeat the first's roles, so each takes its index.
        return [dict(n, role=f"{n['role']}_{i}") if n.get("role") else n for n in nodes]

    def attn(i: int) -> list[dict[str, Any]]:
        nodes = attention_block(layer_cfg, model, hidden, raw=raw)
        for n in nodes:
            if n["op"] == "Attention":
                n["caches"] = [{"name": f"kv{i}", "kind": "kv", "owned": True,
                                "bytes_per_entry": entry,
                                "bytes_by_cache_dtype": {"fp8": entry // 2, "fp8_e4m3": entry // 2}}]
        return tagged(nodes, i)

    def mlp(i: int) -> list[dict[str, Any]]:
        return tagged([*dense_mlp(layer_cfg, model, hidden),
                       collective("AllReduce", "mlp_out")], i)

    moe_nodes = [*moe_block(layer_cfg, model, hidden, raw, family="LongcatFlashNgramForCausalLM"),
                 collective("All2All", "moe_dispatch_combine"),
                 collective("AllReduce", "mlp_out"),
                 # The identity experts' output: read the hidden state, write one hidden-width
                 # tensor, then add it to the experts' result (read two, write one).
                 dict(norm("zero_expert_identity"), bytes_per_token=5 * hidden * act)]
    nodes = [*attn(0), norm("post_attn_norm_0"), *moe_nodes, *mlp(0),
             *attn(1), norm("post_attn_norm_1"), *mlp(1),
             # The shortcut: the second MLP's output plus the MoE's, read two and write one.
             dict(norm("moe_shortcut_add"), bytes_per_token=3 * hidden * act)]
    kinds = [{"id": "flash_moe", "nodes": nodes, "edges": chain(nodes)}]

    # The input embedding: the word table, then the n-gram lookups, their projections and the
    # mean over the 1 + k x (n - 1) embeddings (all_h.mean(dim=0)).
    rows, width = ngram_table_rows(cfg, model)
    tables = len(rows)
    embedding = [
        {"op": "Gather", "role": "embed_tokens", "rows": vocab, "row_bytes": hidden * act,
         "rows_per_token": 1, "out_bytes_per_token": hidden * act, "shard": "rows"},
        collective("AllReduce", "embed_out"),
        {"op": "Gather", "role": "ngram_embedders", "rows": sum(rows), "row_bytes": width * act,
         "rows_per_token": tables, "out_bytes_per_token": tables * width * act, "shard": "rows"},
        dict(collective("AllReduce", "ngram_embed_out"),
             bytes_per_token=tables * width * act),
        # torch.bmm over the stacked projections: table i's [width, hidden] matrix on table i's
        # rows alone, which is a block-diagonal GEMM of tables x hidden outputs over one row.
        dict(gemm("ngram_post_projs", tables * hidden, width), weight_dtype=base),
        dict(norm("ngram_mean"), bytes_per_token=(tables + 2) * hidden * act),
    ]
    extras = {
        "global": {
            "architecture": raw["architectures"][0],
            # vLLM derives max_model_len from max_position_embeddings and applies no further
            # factor for rope_type yarn (config/model.py:2880-2901@3b3ffc97); the tokenizer's
            # model_max_length is read for pooling models only (:2147-2160).
            "context_window": int(require_key(cfg, "max_position_embeddings", model)),
        },
        "embedding": embedding,
    }
    return kinds, {"pattern": ["flash_moe"], "repeat": layers}, extras


def handler_opt(cfg, raw, model):
    """OPT (OPTForCausalLM), as transformers' modeling_opt.py (v4.57.6) and vLLM's
    opt.py (@3b3ffc97) build it: a decoder with learned absolute positions, multi-head attention
    with a bias on every projection, a ReLU MLP of two biased linears, and LayerNorm.

    do_layer_norm_before picks where the two norms sit. True (OPT-125m, 1.3b and up) normalizes
    the input of each sub-layer and ends in a final norm; False (OPT-350m) adds the sub-layer's
    output to its input and normalizes the sum, and has no final norm (opt.py:121-164, 252-263).

    word_embed_proj_dim narrower than hidden_size (OPT-350m: 512 against 1024) makes the word
    table 512 wide, with a replicated project_in (512 -> 1024) after the lookup and a replicated
    project_out (1024 -> 512) before the head, which then reads 512-wide states
    (opt.py:236-261, 288-308). The position table is hidden_size wide, replicated, and holds
    max_position_embeddings + 2 rows: the offset of 2 is OPT's own (opt.py:55-62). The head is
    the word table read again where tie_word_embeddings holds (opt.py:352-353), which
    OPTConfig leaves at the PretrainedConfig default, true."""
    hidden = int(require(cfg, "hidden_size", model))
    layers = int(require(cfg, "num_layers", model))
    vocab = int(require(cfg, "vocab_size", model))
    nq = int(require(cfg, "num_q_heads", model))
    ffn = int(require_key(cfg, "ffn_dim", model))
    positions = int(require_key(cfg, "max_position_embeddings", model))
    word = int(cfg.get("word_embed_proj_dim") or hidden)
    act = DTYPE_WIDTHS[base_dtype(cfg, raw, model)]
    pre_norm = bool(cfg.get("do_layer_norm_before", True))
    if cfg.get("enable_bias") is False:
        raise DeriveError(f"{model}: enable_bias is false; this handler states the bias every OPT "
                          f"projection of the committed checkpoints carries")
    if cfg.get("activation_function", "relu") != "relu":
        raise DeriveError(f"{model}: activation_function {cfg.get('activation_function')!r}; the MLP "
                          f"is priced as one ReLU pass")
    if cfg.get("_remove_final_layer_norm") and not pre_norm:
        raise DeriveError(f"{model}: _remove_final_layer_norm with a post-norm layer; the field "
                          f"only drops the final norm of a pre-norm one")
    if hidden % nq:
        raise DeriveError(f"{model}: hidden_size {hidden} is not a multiple of {nq} heads")
    tied = bool(cfg.get("tie_word_embeddings", True))
    # OPT is multi-head attention: a key/value head for every query head.
    layer_cfg = dict(cfg, num_key_value_heads=nq)

    attn = attention_block(layer_cfg, model, hidden, raw=raw)
    if attn[0].get("role") != "input_norm":
        raise DeriveError(f"{model}: the attention block no longer opens with its input norm")
    add = dict(norm("residual_add"), bytes_per_token=3 * hidden * act)
    mlp = [gemm("fc1", ffn, hidden),
           {"op": "Elementwise", "role": "mlp_act", "bytes_per_token": 2 * ffn * act},
           gemm("fc2", hidden, ffn),
           collective("AllReduce", "mlp_out")]
    if pre_norm:
        nodes = [norm("self_attn_layer_norm"), *attn[1:], add,
                 norm("final_layer_norm"), *mlp, dict(add, role="mlp_residual_add")]
    else:
        nodes = [*attn[1:], add, norm("self_attn_layer_norm"),
                 *mlp, dict(add, role="mlp_residual_add"), norm("final_layer_norm")]
    kinds = [{"id": "opt_layer", "nodes": nodes, "edges": chain(nodes)}]

    embedding = [
        {"op": "Gather", "role": "embed_tokens", "rows": vocab, "row_bytes": word * act,
         "rows_per_token": 1, "out_bytes_per_token": word * act, "shard": "rows"},
        dict(collective("AllReduce", "embed_out"), bytes_per_token=word * act),
        {"op": "Gather", "role": "embed_positions", "rows": positions + 2, "row_bytes": hidden * act,
         "rows_per_token": 1, "out_bytes_per_token": hidden * act, "shard": "replicated"},
    ]
    head = []
    if word != hidden:
        embedding.append(dict(gemm("project_in", hidden, word)))
        head.append(dict(gemm("project_out", word, hidden)))
    # The sum of the word and position embeddings: read two rows, write one.
    embedding.append(dict(norm("embed_add"), bytes_per_token=3 * hidden * act))
    if pre_norm and not cfg.get("_remove_final_layer_norm"):
        head.insert(0, norm("final_norm"))
    lm_head = dict(gemm("lm_head", vocab, word))
    if tied:
        lm_head["aliases"] = "embedding.embed_tokens"
    head.append(lm_head)
    extras = {"embedding": embedding, "head": head, "head_input_width": word,
              **unscaled_context_window(cfg, raw, model)}
    return kinds, {"pattern": ["opt_layer"], "repeat": layers}, extras


def handler_gpt_oss(cfg, raw, model):
    """GPT-OSS: the MoE handler's layers, with learned sinks on every attention, plus the token embedding.

    The checkpoint stores the token embedding at the base width (embedding.weight, bf16
    [vocab_size, hidden_size]); its MXFP4 quantization block covers the experts only. The graph
    states the lookup and the reduction of its rows, as the other handlers with a stated embedding
    do, so that an EAGLE3 head that reads the target's table (aliases `embedding.embed_tokens`)
    names a node of this graph. How a lowering shards the table, and whether the reduction runs,
    is the engine's.
    """
    kinds, sequence = handler_moe(cfg, raw, model)
    # Every attention layer holds learned sinks, one logit a query head (the checkpoint's
    # model.layers.N.self_attn.sinks, [num_attention_heads]); the config states no switch for them.
    for kind in kinds:
        for node in kind["nodes"]:
            if node["op"] == "Attention":
                node["sinks"] = True
    vocab = int(require(cfg, "vocab_size", model))
    hidden = int(require(cfg, "hidden_size", model))
    row = hidden * DTYPE_WIDTHS[base_dtype(cfg, raw, model)]
    return kinds, sequence, {"embedding": [
        {"op": "Gather", "role": "embed_tokens", "rows": vocab, "row_bytes": row,
         "rows_per_token": 1, "out_bytes_per_token": row, "shard": "rows"},
        collective("AllReduce", "embed_out")]}


def handler_minimax_m2(cfg, raw, model):
    """MiniMax-M2: GQA attention plus a routed expert layer on every layer.

    The config carries attn_type_list, a per-layer vector, and on the published M2.5
    weights every entry is the same. So the stack is uniform and handler_moe prices it
    exactly -- but the vector is checked rather than ignored, because a later variant that
    mixed attention kinds would otherwise be priced as though it did not.
    """
    types = cfg.get("attn_type_list")
    if types:
        layers = int(require(cfg, "num_layers", model))
        if len(types) != layers:
            raise DeriveError(
                f"{model}: attn_type_list has {len(types)} entries for {layers} layers"
            )
        if len(set(types)) != 1:
            raise DeriveError(
                f"{model}: attn_type_list mixes {sorted(set(types))}. This handler prices "
                f"a uniform stack; a mixed one needs its kinds named and priced rather "
                f"than collapsed to one"
            )
    result = handler_moe(cfg, raw, model)
    placed = modelopt_placed(result, raw, model)
    if raw.get("use_qk_norm"):
        qk_norm_type = raw.get("qk_norm_type", "per_layer")
        if qk_norm_type != "per_layer":
            raise DeriveError(f"{model}: qk_norm_type {qk_norm_type!r}; this handler derives the "
                              f"per_layer form only")
        # use_qk_norm with qk_norm_type per_layer: the checkpoint stores one q_norm weight of
        # num_attention_heads x head_dim and one k_norm weight of num_key_value_heads x head_dim per
        # layer, so each normalizes q or k over its whole projected width, not per head. One
        # Elementwise node, qk_norm_whole_rope, reads and writes q and k (the norm and the partial
        # rotary embedding, rotary_dim of head_dim). Its role says the norm spans the whole width;
        # what a layout that splits the heads must do about that is lowering, not a graph fact.
        nq = int(require(cfg, "num_q_heads", model))
        nkv = int(require(cfg, "num_kv_heads", model))
        dh = head_dim(cfg, model)
        act = DTYPE_WIDTHS[base_dtype(cfg, raw, model)]
        for kind in placed[0]:
            nodes = kind["nodes"]
            at = next((i for i, n in enumerate(nodes) if n.get("role") == "qkv_proj"), None)
            if at is None:
                raise DeriveError(f"{model}: layer kind {kind.get('id')!r} has no qkv_proj for its QK norm")
            nodes[at + 1:at + 1] = [
                dict(norm("qk_norm_whole_rope"), bytes_per_token=2 * (nq + nkv) * dh * act),
            ]
            kind["edges"] = chain(nodes)
    return placed


def handler_mimo_v2(cfg, raw, model):
    """MiMo-V2 (MiMoV2ForCausalLM, vLLM models/mimo_v2.py@3b3ffc97): 48 layers, each a full or a
    sliding-window attention over a dense or a routed-expert MLP.

    Two per-layer vectors give the layers, read as written and never as a period: hybrid_layer_pattern
    (0 full attention, 1 sliding window) and moe_layer_freq (0 dense MLP, 1 routed experts). The
    layer kinds are the combinations the vectors produce.

    The two attentions differ in more than the window. Full layers use num_key_value_heads and
    window layers swa_num_key_value_heads (4 and 8 in the committed checkpoint), at the same 64 query
    heads and qk head width, and both carry a value head narrower than the key head (v_head_dim 128
    against head_dim 192). The fused qkv projection therefore has (nq + nkv) x head_dim + nkv x v_head_dim
    rows rather than attention_block's (nq + 2 x nkv) x head_dim, o_proj reads nq x v_head_dim, and the
    cache entry is nkv x (head_dim + v_head_dim) x 2 bytes. Every o_proj is unquantized: the checkpoint
    lists each one under quantization_config.ignored_layers, and the MTP layer builds its o_proj with
    quant_config None (mimo_v2.py:295-302). The routed experts are stored MXFP4 (quantization_config.store_dtype) beside
    block-FP8 linears; the router is built at moe_router_dtype (default float32,
    mimo_v2.py:159-167).

    The config declares num_nextn_predict_layers 3, but the checkpoint holds one MTP layer
    (model_mtp.safetensors) and vLLM builds one (MiMoV2MultiTokenPredictor, num_mtp_layers = 1,
    mimo_v2_mtp.py:177; the speculative config pins n_predict to _MIMO_V2_PRO_NUM_MTP_LAYERS = 1,
    mimo_v2_mtp.py:53, config/speculative.py), so the speculator states one drafted token. Its layer is a sliding-window
    attention at the swa_* widths over a DENSE MLP (MiMoV2MTPLayer, mimo_v2_mtp.py:57-142), after the enorm, hnorm and eh_proj
    input stage and before a final norm.

    NOT PRICED, and each makes the cost model's prediction differ from the engine's: the learned attention
    sink bias of the window layers (add_swa_attention_sink_bias), attention_value_scale 0.707 and the
    partial rotary factor 0.334 (small elementwise work); the fused-qkv padding vLLM adds so the head
    count divides the tensor-parallel size (MiMoV2Attention); and the value width, which the graph's
    attention node cannot state apart from d_h, so the attention compute is priced at 192 where the
    value half runs at 128 (an overstatement of the value-side work; the cache bytes are exact).
    """
    hidden = int(require(cfg, "hidden_size", model))
    layers = int(require(cfg, "num_layers", model))
    full_pattern = raw.get("hybrid_layer_pattern")
    moe_freq = raw.get("moe_layer_freq")
    for name, vec in (("hybrid_layer_pattern", full_pattern), ("moe_layer_freq", moe_freq)):
        if not isinstance(vec, list) or len(vec) != layers:
            raise DeriveError(f"{model}: {name} must list one entry per layer ({layers}), got {vec!r}")
        if set(vec) - {0, 1}:
            raise DeriveError(f"{model}: {name} names {sorted(set(vec) - {0, 1})}; only 0 and 1 are defined "
                              f"(mimo_v2.py reads them as booleans)")
    nq = int(require(cfg, "num_q_heads", model))
    d_k = head_dim(cfg, model)
    d_v = int(raw.get("v_head_dim") or d_k)
    swa_nq = int(raw.get("swa_num_attention_heads") or nq)
    swa_dk = int(raw.get("swa_head_dim") or d_k)
    swa_dv = int(raw.get("swa_v_head_dim") or d_v)
    window = int(require_key(raw, "sliding_window_size", model))
    full_kv = int(require(cfg, "num_kv_heads", model))
    swa_kv = int(require_key(raw, "swa_num_key_value_heads", model))
    if (swa_nq, swa_dk, swa_dv) != (nq, d_k, d_v):
        raise DeriveError(f"{model}: the window layers' head widths differ from the full layers' "
                          f"({swa_nq}, {swa_dk}, {swa_dv} against {nq}, {d_k}, {d_v}); the kinds below share one set")
    base = base_dtype(cfg, raw, model)
    act = DTYPE_WIDTHS[base]

    def attn_nodes(full: bool) -> list[dict[str, Any]]:
        kv = full_kv if full else swa_kv
        entry = kv * (d_k + d_v) * act
        node: dict[str, Any] = {"op": "Attention", "holds_engine_kv": True,
                                "kind": "gqa" if full else "swa", "n_q": nq, "n_kv": kv, "d_h": d_k}
        if full:
            node["caches"] = [{"name": "kv", "kind": "kv", "owned": True, "bytes_per_entry": entry,
                               "bytes_by_cache_dtype": {"fp8": entry // 2, "fp8_e4m3": entry // 2}}]
        else:
            node["window"] = window
            node["caches"] = [{"name": "swa", "kind": "window", "owned": True, "bytes_per_entry": entry,
                               "window": window}]
        return [norm("input_norm"),
                gemm("qkv_proj", nq * d_k + kv * d_k + kv * d_v, hidden),
                node,
                dict(gemm("o_proj", hidden, nq * d_v), weight_dtype=base),
                collective("AllReduce", "attn_out")]

    router_dtype = DTYPES.get(str(raw.get("moe_router_dtype", "float32")).lower())
    if router_dtype is None:
        raise DeriveError(f"{model}: moe_router_dtype {raw.get('moe_router_dtype')!r} is not a width this "
                          f"deriver knows")
    store = (raw.get("quantization_config") or {}).get("store_dtype")
    routed = DTYPES.get(str(store).lower()) if store else None
    if store and routed is None:
        raise DeriveError(f"{model}: quantization_config.store_dtype {store!r} is not a width this deriver knows")

    def moe_nodes(full: bool) -> list[dict[str, Any]]:
        experts = moe_block(cfg, model, hidden, raw, family=architecture_of(raw, model), routed_width=routed)
        experts = [dict(n, weight_dtype=router_dtype) if n.get("role") == "router" else n for n in experts]
        return [*attn_nodes(full), norm("post_attn_norm"), *experts,
                collective("All2All", "moe_dispatch_combine"),
                collective("AllReduce", "mlp_out")]

    def dense_nodes(full: bool) -> list[dict[str, Any]]:
        return [*attn_nodes(full), norm("post_attn_norm"), *dense_mlp(cfg, model, hidden),
                collective("AllReduce", "mlp_out")]

    builders = {"full_dense": lambda: dense_nodes(True), "full_moe": lambda: moe_nodes(True),
                "swa_dense": lambda: dense_nodes(False), "swa_moe": lambda: moe_nodes(False)}
    sequence = [("full" if not full_pattern[i] else "swa") + ("_moe" if moe_freq[i] else "_dense")
                for i in range(layers)]
    kinds = []
    for kid in dict.fromkeys(sequence):
        nodes = builders[kid]()
        kinds.append({"id": kid, "nodes": nodes, "edges": chain(nodes)})

    extras: dict[str, Any] = {}
    if int(pick(cfg, "num_spec_tokens") or 0):
        draft = [norm("mtp_enorm"), norm("mtp_hnorm"),
                 dict(gemm("mtp_eh_proj", hidden, 2 * hidden), weight_dtype=base),
                 *attn_nodes(False), norm("post_attn_norm"), *dense_mlp(cfg, model, hidden),
                 collective("AllReduce", "mlp_out"),
                 norm("mtp_final_norm")]
        kinds.append({"id": DENSE_DRAFT_KIND_ID, "nodes": draft, "edges": chain(draft)})
        extras["speculator"] = {"method": speculative_method(architecture_of(raw, model), model),
                                "num_spec_tokens": 1,
                                "stack": {"pattern": [DENSE_DRAFT_KIND_ID], "repeat": 1}}
    return kinds, compress(sequence), extras


def modelopt_placed(result, raw, model, draft=None):
    """A handler result with the widths a ModelOpt checkpoint stores, or the result as it
    is for a checkpoint that is not ModelOpt. `draft` is modelopt_place_widths'. A checkpoint
    whose config.json states no quantization and whose model.yaml pins its shard headers is
    placed from those headers (SUB-15)."""
    quant = raw.get("quantization_config") or {}
    if _HEADERS is not None:
        if quant:
            raise DeriveError(f"{model}: the entry pins its headers and its config.json states a "
                              f"quantization; read one, so pin no headers")
        kinds = modelopt_place_widths(result[0], result[1], raw, model, draft=draft)
        return (kinds, *result[1:])
    if str(quant.get("quant_method", "")).lower() != "modelopt":
        return result
    kinds = modelopt_place_widths(result[0], result[1], raw, model, draft=draft)
    return (kinds, *result[1:])


def handler_glm5_next_placed(cfg, raw, model):
    """GLM-5.3-Flash, priced by handler_glm5_next, with a ModelOpt checkpoint's widths placed
    node by node; its MTP layer, the draft kind the handler declares, at the names vLLM
    builds it under (GLM-5.3-Flash-NVFP4 excludes model.layers.45* whole)."""
    result = handler_glm5_next(cfg, raw, model)
    layers = int(require(cfg, "num_layers", model))
    spec = int(pick(cfg, "num_spec_tokens") or 0)
    has_draft = any(k["id"] == DRAFT_KIND_ID for k in result[0])
    draft = (DRAFT_KIND_ID, list(range(layers, layers + spec))) if spec and has_draft else None
    return modelopt_placed(result, raw, model, draft=draft)


def handler_glm_moe_dsa(cfg, raw, model):
    """GLM-5's DSA family, priced by handler_moe, with a ModelOpt checkpoint's widths placed
    node by node. Its MTP layer, the draft kind handler_moe declares, is asked at the module
    names vLLM builds it under, model.layers.{num_hidden_layers + k}: GLM-5.2-NVFP4 excludes
    that layer whole (model.layers.78*), so it is bf16 beside the decoder's NVFP4 experts.
    DeepSeek-V3 and R1 build their MTP layer at the same names, so they are placed the same way:
    nvidia/DeepSeek-R1-0528-FP4-V2's headers store layer 61 BF16 beside NVFP4 experts."""
    result = handler_moe(cfg, raw, model)
    layers = int(require(cfg, "num_layers", model))
    spec = int(pick(cfg, "num_spec_tokens") or 0)
    placed = _HEADERS is not None or str(((raw.get("quantization_config") or {})
                                          .get("quant_method", ""))).lower() == "modelopt"
    if spec and placed and not any(k["id"] == DRAFT_KIND_ID for k in result[0]):
        # A family that indexes every layer declares no draft kind, and derive() would mirror the
        # last declared one, whose widths are the decoder's. The checkpoint can store its MTP layer
        # at another width (GLM-5-NVFP4's model.layers.78 is BF16), so the draft layer is declared
        # here as a copy of that kind and placed at its own module names.
        last = result[0][-1]
        result = ([*result[0], {"id": DRAFT_KIND_ID, "nodes": [dict(n) for n in last["nodes"]],
                                "edges": [list(e) for e in last["edges"]]}], *result[1:])
    has_draft = any(k["id"] == DRAFT_KIND_ID for k in result[0])
    draft = (DRAFT_KIND_ID, list(range(layers, layers + spec))) if spec and has_draft else None
    quant = raw.get("quantization_config") or cfg.get("quantization_config") or {}
    if (str(quant.get("quant_method", "")).lower() == "compressed-tensors"
            and str(quant.get("format", "")).lower() == "mixed-precision"):
        kinds = ct_place_mixed_precision(result[0], result[1], quant, cfg, raw, model, draft=draft)
        return (kinds, *result[1:])
    return modelopt_placed(result, raw, model, draft=draft)


def handler_kimi_k25(cfg, raw, model):
    """Kimi-K2.5: the DeepSeek family's latent attention and routed experts under a vision
    tower, priced by handler_moe, with a ModelOpt checkpoint's widths placed node by node, and
    a compressed-tensors checkpoint's dense MLP at the width its ignore list leaves it."""
    result = handler_moe(cfg, raw, model)
    quant = raw.get("quantization_config") or cfg.get("quantization_config") or {}
    if str(quant.get("quant_method", "")).lower() == "compressed-tensors":
        kinds = ct_place_dense_mlp(result[0], result[1], quant, cfg, raw, model,
                                   MODELOPT_MODULES["KimiK25ForConditionalGeneration"])
        result = (kinds, *result[1:])
    return modelopt_placed(result, raw, model)


def ct_place_dense_mlp(kinds: list[dict[str, Any]], stack: dict[str, Any], quant: dict[str, Any],
                       cfg: dict[str, Any], raw: dict[str, Any], model: str,
                       spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Give a dense MLP the base width where a compressed-tensors ignore list leaves it alone.

    Kimi-K2.5 and K2.6 ignore `re:.*mlp\\.(gate|up|gate_up|down)_proj.*`, which names the dense
    layer's mlp.gate_up_proj (both shards) and mlp.down_proj and no expert, so vLLM builds them
    with UnquantizedLinearMethod (should_ignore_layer, compressed_tensors/utils.py:53-71@
    3b3ffc97) while the routed experts are int4. Each layer a kind covers is asked at the
    module name vLLM builds (spec["layer"] and spec["roles"]); a role ignored on some of them
    and not on others is refused, since one node prices one width."""
    base = base_dtype(cfg, raw, model)
    layers_of: dict[str, list[int]] = {}
    for i, kid in enumerate(expand_stack(stack)):
        layers_of.setdefault(kid, []).append(i)
    out = []
    for kind in kinds:
        nodes = []
        for node in kind["nodes"]:
            role = node.get("role")
            if (node.get("op") == "GEMM" and role in ("mlp_gate_up", "mlp_down")
                    and "weight_dtype" not in node and layers_of.get(kind["id"])):
                found = {ct_ignores(quant, spec["layer"].format(i=i) + spec["roles"][role], model)
                         for i in layers_of[kind["id"]]}
                if len(found) != 1:
                    raise DeriveError(f"{model}: the ignore list leaves {role!r} unquantized on "
                                      f"some layers of {kind['id']!r} and not others")
                if found.pop():
                    node = dict(node, weight_dtype=base)
            nodes.append(node)
        out.append(dict(kind, nodes=nodes))
    return out


# DeepSeek-V4's KV record, the same on SM90 and SM100: 448 FP8 NoPE dims, 64 BF16 RoPE
# dims and eight bytes of UE8M0 scales, one per 64 NoPE dims plus a pad
# (deepseek_v4/attention.py:876-878; compressor.py:299-301). vLLM forces the cache
# dtype to fp8_ds_mla (attention.py:106-122), whose pages pad to FlashMLA's 576 B stride
# (attention.py:873; v1/attention/backends/mla/sparse_swa.py:84).
DSV4_KV_RECORD_BYTES = 584


def v4_expert_width(raw: dict[str, Any], cfg: dict[str, Any], by_expert_dtype: str,
                    model: str) -> tuple[str, str]:
    """The routed experts' stored width in a DeepSeek-V4 checkpoint.

    vLLM's DeepseekV4FP8Config.get_quant_method (models/deepseek_v4/quant_config.py:
    181-199@v0.32.0) picks the expert method from expert_dtype and, for expert_dtype "fp4",
    from quantization_config.moe_quant_algo: "NVFP4" gives ModelOptNvFp4FusedMoE (NVFP4,
    16-element groups), anything else Mxfp4MoEMethod. The linear and attention layers are
    FP8 block either way. So a ModelOpt NVFP4 export of the expert tensors states
    expert_dtype "fp4" beside moe_quant_algo "NVFP4", and reading expert_dtype alone prices
    its experts at MXFP4. An algorithm vLLM would read as MXFP4 but the config names
    otherwise is refused, as is NVFP4 on an expert_dtype vLLM does not dispatch it for.

    Returns the width of the main layers' experts and of the MTP draft's. The NVFP4 export
    leaves the MTP experts as the original checkpoint stores them: its `ignore` list names
    `mtp.*`, its `quantized_layers` map holds no `mtp` entry, and the header of
    nvidia/DeepSeek-V4-Pro-NVFP4 at 1449d1e6 stores `mtp.0.ffn.experts.0.w1.weight` as I8
    [3072, 3584] with an F8_E8M0 `scale` [3072, 224] (MXFP4, one scale per 32), where
    `layers.5.ffn.experts.0.w1.weight` is U8 with an F8_E4M3 `weight_scale` (NVFP4)."""
    quant = raw_quant(cfg, model) or raw_quant(raw, model)
    algo = str(quant.get("moe_quant_algo") or "").upper()
    if not algo:
        return by_expert_dtype, by_expert_dtype
    if algo != "NVFP4":
        raise DeriveError(f"{model}: moe_quant_algo {algo!r}; vLLM reads only NVFP4 here and "
                          f"would price anything else as MXFP4 experts, which this deriver "
                          f"does not assume")
    if str(cfg.get("expert_dtype")) != "fp4":
        raise DeriveError(f"{model}: moe_quant_algo NVFP4 with expert_dtype "
                          f"{cfg.get('expert_dtype')!r}; vLLM dispatches NVFP4 experts only "
                          f"for expert_dtype fp4")
    layers = quant.get("quantized_layers")
    if isinstance(layers, dict):
        algos = {str((v or {}).get("quant_algo", "")).upper() for v in layers.values()}
        if algos != {"NVFP4"}:
            raise DeriveError(f"{model}: quantized_layers names {sorted(algos)}, but the experts "
                              f"are priced at one width")
        mtp_quantized = any(str(k).startswith("mtp") for k in layers)
    else:
        mtp_quantized = not modelopt_excluded("mtp.0.ffn.experts", modelopt_exclusions(quant))
    return "nvfp4", ("nvfp4" if mtp_quantized else by_expert_dtype)


# The DSpark draft of a DeepSeek-V4 checkpoint (DSparkDeepseekV4ForCausalLM,
# models/deepseek_v4/nvidia/dspark.py@v0.32.0) builds `getattr(config, "n_mtp_layers", None)
# or 3` decoder layers (:110), and the config names no n_mtp_layers; the checkpoint's
# mtp.0 to mtp.2 are those three. Of the keys the config states, the draft reads
# dspark_target_layer_ids (:109), dspark_markov_rank (:173-178) and, through the shared
# speculator, dspark_block_size (config/speculative.py:1481-1490) and dspark_noise_token_id
# (v1/worker/gpu/spec_decode/utils.py:92-114).
V4_DSPARK_LAYERS = 3
V4_DSPARK_KEYS = ("dspark_block_size", "dspark_markov_rank", "dspark_noise_token_id",
                  "dspark_target_layer_ids")
# Keys the draft or its speculator reads when present, each changing what the draft is:
# the layer count (:110), a reduced draft vocabulary (:170-172), the confidence head
# (:180), the sampling anchor (dspark/speculator.py:49), a reduced-vocabulary top-k
# (:78), and the mask-token sources that take precedence over dspark_noise_token_id
# (utils.py:99-109). A config that states one is a draft this handler has not read.
V4_DSPARK_OVERRIDES = ("n_mtp_layers", "draft_vocab_size", "enable_confidence_head",
                       "sample_from_anchor", "dflash_config", "mask_token_id",
                       "pard_token", "ptd_token_id")


def handler_deepseek_v4(cfg, raw, model):
    """DeepSeek-V4: compressed sparse MLA at two ratios, each compressed layer with its
    own compressor and caches, an indexer on the ratio-4 layers, mHC on every
    sublayer, hash routing on the first num_hash_layers layers, and one MTP draft layer.

    Priced as vLLM v0.31.0 serves it on CUDA with default backends (FlashMLA, no
    mega-MoE). The attention class, the 584 B record and every resident width are the
    same on SM90 and SM100 (nvidia/model.py:1146-1177; attention.py:856-879), so the
    graph has no architecture overlay. One launch's figure differs: on SM100 the
    inverse-RoPE quant packs its scales as E8M0 rather than SM90's FP32 per 128
    (nvidia/ops/o_proj.py:19-32), under 1% of that launch. The kernels that do differ -- Marlin W4A16 experts on SM90,
    FlashInfer or DeepGEMM MXFP4 on SM100 (fused_moe/oracle/mxfp4.py:367-403) -- are
    the cost model's to price.

    Every layer, per vLLM's own reading of compress_ratios (attention.py:229-235):

      * every layer keeps its own 128-token sliding window of 584 B records in
        64-token pages (attention.py:345-352; sparse_swa.py:82-84);
      * ratio 4 (C4A): an overlapping compressor (2 x 512 wide, compressor.py:239-240)
        owns a compressed stream of one record per 4 tokens, and an
        indexer scores its own FP8 key stream -- one 132 B record per 4 tokens -- to
        select at most index_topk of them (attention.py:298-299, 1005-1031). The main
        read is the window plus that top-k (nvidia/flashmla.py:193-203);
      * ratio 128 (C128A): a compressor, no indexer, and a main read of the window plus
        EVERY compressed entry, (pos + 1) // 128 of them, which grows with context
        (sparse_mla.py:403-437);
      * the MTP layer, at id num_hidden_layers, takes ratio 1: its window alone, with
        no compressor, indexer or compressed cache (attention.py:232-235, 857-860).

    No cache is shared between layers: each compressed layer builds its own
    compressor, state cache and compressed cache under its own prefix
    (attention.py:356-374; compressor.py:153-154).

    What the graph cannot carry, recorded so a reader does not have to rediscover it:
      * FlashMLA pads each rank's heads to 64, or 128 above 64 (nvidia/flashmla.py:
        77-85): 16 heads per rank at TP 8 run as 64. The main read states no tp and
        the consumer applies it (https://github.com/inference-sim/blis-latency-kernel/issues/39). The Q RoPE +
        insert reads each rank's heads and writes the padded set, and every rank reads
        the whole KV row and writes the whole record. It is stated sharded, which is
        exact at TP 1, exact for the Q half at TP 2, and nearer than replicated above;
      * the indexer's short-context bypass: on a step that is not captured in a CUDA
        graph, while every request in the batch has at most index_topk compressed
        entries, vLLM skips the indexer's wq_b, its query quantization and the scoring
        and selects every entry (attention.py:1085-1107). Captured decode always runs
        the full path, which is what the graph prices;
      * the compressor state caches are sliding windows of coff x ratio tokens, which
        the schema's window kind cannot state on a node whose own window differs, so
        each is stated as the fixed rows a decoding request holds. That count is this
        deriver's reading, not a number vLLM states: vLLM bounds a sliding-window
        spec at cdiv(window - 1 + tokens in flight, block) + 1 pages
        (v1/kv_cache_interface.py:840-866) and reserves for its engine-wide
        max_in_flight_tokens (config/vllm.py:604-613), while a decoding request's own
        in-flight tokens are 1 + num_spec_tokens a step, twice that under async
        scheduling -- 2 or 4 at MTP's one draft token, which give the same pages for
        these windows. Their pages' 576 B padding, and the larger hold during chunked
        prefill, are not carried (https://github.com/inference-sim/blis-schemas/issues/59);
      * h_proj runs on all hc_mult streams of the MTP input, hc_mult rows per token
        (nvidia/mtp.py:185-187); a GEMM node states one (inference-sim/inference-sim#2469);
      * the shared expert's TP padding: without sequence parallelism its intermediate
        rounds up to whole 128-blocks per rank (nvidia/model.py:150-158), which is no
        padding at TP 8 (24 blocks) but 4,096 for 3,072 at TP 16. It depends on the TP
        width, so the consumer applies it;
      * the resident block scales of the FP8 linears: FP32 per 128 x 128 block on the
        DeepGEMM path (quantization/utils/fp8_utils.py:1085-1108), at most 0.025% of
        their bytes, and unverified on the FlashInfer path, so weight_scale is not
        stated;
      * resident tensors no GEMM or Gather prices: layer 0 keeps its (24, 28672)
        hc_attn_fn beside the summed broadcast matrix it multiplies by
        (nvidia/model.py:1229-1236, 1333-1348, 1821-1834), 2.75 MB, and the norms,
        biases, attention sinks, compressor ape tables and mHC scales, about 11 MB --
        some 0.002% of the weights together;
      * that the MTP layer's first pass each step runs over every token the target
        scheduled, not one row per request (v1/worker/gpu/spec_decode/autoregressive/
        speculator.py:311-327, 453-493): an autoregressive stack states only that it
        runs once per drafted token (https://github.com/inference-sim/blis-schemas/issues/60);
      * wo_a's input read: the grouped einsum reads all o_groups x 4,096 FP8 values a
        token (nvidia/ops/o_proj.py:89-95), where one GEMM node of k 4,096 states one
        group's; the FLOPs and weight bytes are exact;
      * work the target runs only with MTP enabled: the copy of the whole hc stream
        into the drafter's buffer (nvidia/model.py:1637-1639)
        (https://github.com/inference-sim/blis-schemas/issues/51);
      * prefill's gather of each request's window records into the BF16 workspace,
        about 1.6 KB per prefill token (nvidia/flashmla.py:340-349), and launches
        below any node's resolution: the decode top-k translation, the hash-route
        index cast and the compressor's RoPE table reads.
    """
    def whole(value, what):
        if type(value) is not int:
            raise DeriveError(f"{model}: {what} is {value!r}, not a whole number")
        return value

    def positive(key, *, concept=False, least=1):
        value = whole(require(cfg, key, model) if concept else require_key(cfg, key, model),
                      key)
        if value < least:
            raise DeriveError(f"{model}: {key} is {value}; this architecture needs at "
                              f"least {least}")
        return value

    hidden = positive("hidden_size", concept=True)
    layers = positive("num_layers", concept=True)
    base = base_dtype(cfg, raw, model)
    if base != "bf16":
        # The unquantized tensors are BF16 in this checkpoint, and the mHC kernels
        # assert BF16 residual streams (kernels/mhc/tilelang.py:855).
        raise DeriveError(f"{model}: V4's unquantized tensors and mHC residual are "
                          f"BF16; this config declares {base}")
    act = DTYPE_WIDTHS[base]
    fp32 = DTYPE_WIDTHS["fp32"]

    ratios = [whole(r, "a compress_ratios entry")
              for r in require_key(cfg, "compress_ratios", model)]
    spec_layers = whole(require(cfg, "num_spec_tokens", model), "num_nextn_predict_layers")
    if spec_layers not in (0, 1):
        # One MTP module, reused for every draft token, spec_step_idx % num_mtp_layers
        # (nvidia/mtp.py:267, 281; config/speculative.py:1487-1495).
        raise DeriveError(f"{model}: num_nextn_predict_layers is {spec_layers}; V4's "
                          f"MTP builds one draft layer")
    # A config that states any dspark_* key is a DSpark checkpoint: its mtp.* tensors are
    # DSpark stages (main_proj, markov_head, confidence_head) and carry no e_proj or h_proj,
    # so the MTP draft cannot load from them and the speculator is DSpark. Every key the
    # draft reads is stated, and any key it would read that is not, is refused.
    dspark_stated = sorted(k for k in cfg if k.startswith("dspark_"))
    dspark = bool(dspark_stated)
    if dspark:
        missing = [k for k in V4_DSPARK_KEYS if k not in cfg]
        unread = sorted(set(dspark_stated) - set(V4_DSPARK_KEYS))
        overriding = [k for k in V4_DSPARK_OVERRIDES if k in cfg]
        if missing:
            raise DeriveError(f"{model}: a DSpark draft needs {missing}, which the config "
                              f"does not state")
        if unread:
            raise DeriveError(f"{model}: the config states {unread}, which the DSpark draft "
                              f"reads and this handler does not")
        if overriding:
            raise DeriveError(f"{model}: the config states {overriding}, each of which "
                              f"changes the DSpark draft this handler prices")
    draft_stages = V4_DSPARK_LAYERS if dspark else spec_layers
    if len(ratios) != layers + draft_stages and (dspark or len(ratios) != layers):
        raise DeriveError(
            f"{model}: compress_ratios has {len(ratios)} entries for {layers} layers and "
            f"{draft_stages} draft layers")
    # The draft layers' entries are never read: any layer id at or past num_hidden_layers
    # takes ratio 1 (attention.py:232-235). A DSpark checkpoint states them as 0, and an
    # entry that says otherwise is a statement the engine ignores.
    if dspark and any(ratios[layers:]):
        raise DeriveError(f"{model}: compress_ratios gives the draft layers {ratios[layers:]}; "
                          f"the engine reads none of them and the published form is 0")
    ratios = ratios[:layers]
    unknown = sorted(set(ratios) - {4, 128})
    if unknown:
        # A ratio of 0 or 1 would be a window-only layer, which vLLM builds as max(1, r)
        # with no compressor; the published config has none, so one is a different
        # layout rather than a value to price.
        raise DeriveError(
            f"{model}: compress_ratios names {unknown}; V4's compressor accepts 4 and "
            f"128 (compressor.py:158)")
    hash_layers = whole(require_key(cfg, "num_hash_layers", model), "num_hash_layers")
    if not 0 <= hash_layers <= layers:
        raise DeriveError(f"{model}: num_hash_layers {hash_layers} is outside "
                          f"[0, {layers}]")

    q_heads = positive("num_q_heads", concept=True)
    total_dim = positive("head_dim", concept=True)
    rope = positive("qk_rope_head_dim", concept=True)
    q_lora = positive("q_lora_rank")
    o_lora = positive("o_lora_rank")
    o_groups = positive("o_groups")
    window = positive("sliding_window", concept=True)
    topk = positive("index_topk")
    index_heads = positive("index_n_heads")
    index_dim = positive("index_head_dim")
    hc_mult = positive("hc_mult")
    draft_block = markov = 0
    targets: list[int] = []
    if dspark:
        draft_block = positive("dspark_block_size")
        markov = positive("dspark_markov_rank")
        noise = whole(cfg["dspark_noise_token_id"], "dspark_noise_token_id")
        if not 0 <= noise < positive("vocab_size", concept=True):
            raise DeriveError(f"{model}: dspark_noise_token_id {noise} is outside the "
                              f"vocabulary")
        # main_proj takes one hidden-wide state per target layer, so the ids are checked
        # as layers of this stack, not just counted (dspark.py:109, 119-126).
        targets = [whole(i, "an entry of dspark_target_layer_ids")
                   for i in require_key(cfg, "dspark_target_layer_ids", model)]
        if (not targets or len(set(targets)) != len(targets)
                or any(not 0 <= i < layers for i in targets)):
            raise DeriveError(f"{model}: dspark_target_layer_ids {targets} must be distinct "
                              f"layers of the target's {layers}")
    if (q_heads * total_dim) % o_groups:
        raise DeriveError(
            f"{model}: o_groups {o_groups} does not divide {q_heads * total_dim}")
    if total_dim != 512 or rope != 64:
        # The 584 B record is laid out for exactly this (compressor.py:299-301).
        raise DeriveError(
            f"{model}: V4's KV record assumes head_dim 512 with rope 64; this config "
            f"states {total_dim} and {rope}")
    if index_dim != 128:
        # The indexer's compressor quantizes in one 128-block with one FP32 scale
        # (compressor.py:308-310).
        raise DeriveError(f"{model}: index_head_dim {index_dim}; V4's indexer cache "
                          f"is laid out for 128")

    record = DSV4_KV_RECORD_BYTES
    index_record = index_dim + index_dim // 128 * fp32      # attention.py:1010-1014
    bundle = hc_mult * hidden * act
    mixes = hc_mult * fp32 + hc_mult * hc_mult * fp32
    mix_hc = (2 + hc_mult) * hc_mult

    def fp32_gemm(role, n, k):
        node = gemm(role, n, k)
        node["weight_dtype"] = "fp32"
        return node

    def base_gemm(role, n, k):
        node = gemm(role, n, k)
        node["weight_dtype"] = base
        return node


    def residual_stream(*nodes):
        # Work on the residual stream. Under V4's own sequence parallelism that stream
        # is sharded by token before the first layer (sp_shard, nvidia/model.py:
        # 1571-1578), and only attention runs on the gathered rows, between its
        # all-gather and its reduce-scatter (:1385-1390). How the mode divides these
        # nodes is the engine's lowering, not a fact of the checkpoint (SUB-15), so the
        # graph states the nodes and nothing of the split.
        return list(nodes)

    def traffic(role, bytes_per_token):
        if bytes_per_token != int(bytes_per_token):
            raise DeriveError(f"{model}: {role} moves {bytes_per_token} B/token, which "
                              f"is not a whole number of bytes")
        node = norm(role)
        node["bytes_per_token"] = int(bytes_per_token)
        return node

    def per_entry(role, bytes_per_run, ratio, cache=None):
        # A launch that does its work once per compressed entry, on the token that
        # closes a group of `ratio` (compressor.py:413-420; fused_compress_quant_cache.py:
        # 201-202). With `cache` it writes one entry of it, whose record the consumer
        # adds from the cache.
        node = traffic(role, bytes_per_run)
        if cache:
            node["writes_cache"] = cache
        node["per_tokens"] = ratio
        return node

    def context_work(role, *, per, bytes_per_entry, reads_cache=None, tokens_per_entry=1,
                     phase=None):
        node = norm(role)
        work: dict[str, Any] = {}
        if reads_cache:
            work["reads_cache"] = reads_cache
        work["bytes_per_entry"] = int(bytes_per_entry)
        if tokens_per_entry > 1 and not reads_cache:
            work["tokens_per_entry"] = tokens_per_entry
        work["per"] = per
        if phase:
            work["phase"] = phase
        node["context"] = work
        return node

    # mHC: FP32 parameters (nvidia/model.py:1227-1271; checkpoint F32 [24, 28672]) and the
    # TileLang kernels, with the sublayer's RMSNorm fused into the pre's epilogue through
    # norm_weight (:1346, 1362, 1381, 1409), so no attn_norm / ffn_norm node exists.
    # Traffic is counted from the tensors each wrapper reads and writes
    # (kernels/mhc/tilelang.py): the residual streams and layer input BF16, the mixes
    # FP32. The projection onto hc_*_fn is its own GEMM node, which reads the bundle.
    mhc_post_bytes = hidden * act + bundle + mixes + bundle     # tilelang.py:791-811
    mhc_pre_bytes = bundle + mixes + hidden * act               # tilelang.py:542-652
    fused_mhc = mhc_mixing_bytes(cfg, raw, model, hidden, hc_mult)
    if fused_mhc != mhc_post_bytes + mhc_pre_bytes:
        raise DeriveError(f"{model}: mHC post + pre disagree with the fused figure")

    def mhc_boundary(side):
        # A post fused with the next pre (tilelang.py:814-982).
        return residual_stream(
            traffic(f"mhc_{side}_post_pre", fused_mhc),
            fp32_gemm(f"hc_{side}_fn", mix_hc, hc_mult * hidden))

    def broadcast_mhc():
        # Layer 0 on the first PP rank: the (T, hidden) embedding is read, and the
        # bundle, the mixes and the layer input written (tilelang.py:698-789), with the
        # projection over hc_attn_fn summed across its copies, (mix_hc, hidden) FP32
        # (nvidia/model.py:1821-1834).
        return residual_stream(
            traffic("mhc_attn_broadcast_pre", hidden * act + bundle + mixes + hidden * act),
            fp32_gemm("hc_attn_fn_broadcast", mix_hc, hidden))

    def mhc_head(prefix):
        # hc_head_fused_kernel_tilelang (tilelang.py:1041-1071), the TileLang kernel
        # hc_head_fuse_tilelang (tilelang_kernels.py:1021-1114): pass 1 projects
        # the bundle onto hc_head_fn (mixes kept in registers), pass 2 reads the bundle
        # again for the gated sum and writes one hidden row. The final RMSNorm is a
        # separate launch (nvidia/model.py:1641-1649).
        return [fp32_gemm(f"{prefix}hc_head_fn", hc_mult, hc_mult * hidden),
                traffic(f"{prefix}hc_head_mix", bundle + hidden * act)]

    def projections_in():
        return [
            # Under V4's sequence parallelism the attention input is all-gathered from
            # the token shards (nvidia/model.py:1385-1386).
            collective("AllGather", "attn_in"),
            # wq_a and wkv merged into one replicated FP8 GEMM (attention.py:248-255;
            # checkpoint F8 [1536, 7168] and [512, 7168]), then one launch norms both
            # latents (attention.py:528-535).
            gemm("fused_wqa_wkv", q_lora + total_dim, hidden),
            traffic("qkv_a_layernorm", 2 * (q_lora + total_dim) * act),
            gemm("wq_b", q_heads * total_dim, q_lora),
            # One launch: per-head RMSNorm and GPT-J RoPE over Q into the padded head
            # set, and RoPE, UE8M0 FP8 quantization and insertion of the token's KV
            # into the layer's window cache (attention.py:793-810).
            {**traffic("q_rope_kv_insert",
                       2 * q_heads * total_dim * act + total_dim * act),
             "writes_cache": "swa"},
        ]

    def projections_out():
        return [
            # Inverse RoPE and FP8 quantization of the attention output in groups of
            # 128, with an FP32 scale per group on SM90 (common/ops/
            # fused_inv_rope_fp8_quant.py:352-470; nvidia/ops/o_proj.py:19-32, 61-76).
            traffic("o_inv_rope_quant",
                    q_heads * total_dim * act + q_heads * total_dim
                    + q_heads * total_dim // 128 * fp32),
            # wo_a stays FP8: a grouped DeepGEMM fp8_einsum over o_groups
            # (nvidia/ops/o_proj.py:61-95; attention.py:267-276, is_bmm), unlike
            # V4.1's MXFP8 wo_a, which SM90 dequantizes.
            gemm("wo_a", o_groups * o_lora, q_heads * total_dim // o_groups),
            gemm("wo_b", hidden, o_groups * o_lora),
            # wo_b reduces unless V4's sequence parallelism is on, which turns the
            # reduction into a reduce-scatter (nvidia/model.py:1212-1213, 1389-1390).
            collective("AllReduce", "attn_out"),
            collective("ReduceScatter", "attn_out"),
        ]

    def state_rows(state_window, block):
        # The rows a decoding request holds of a sliding-window state: cdiv(window - 1
        # + tokens in flight, block) + 1 pages (v1/kv_cache_interface.py:840-866), with
        # 1 + num_spec_tokens tokens in flight, which for DSpark is its block
        # (config/speculative.py:1481-1490 defaults num_speculative_tokens to
        # dspark_block_size).
        in_flight = 1 + (draft_block if dspark else spec_layers)
        return (-(-(state_window - 1 + in_flight) // block) + 1) * block

    def compressor(ratio):
        # DeepseekCompressor (compressor.py:200-499): overlapping at ratio 4, coff 2.
        coff = 2 if ratio == 4 else 1
        width = coff * total_dim
        row = 2 * width * fp32                  # kv and score state, FP32
        state = {"name": "compressor_state", "kind": "state", "owned": True,
                 "bytes_per_entry": row,
                 # sliding window coff x ratio, blocks of 4 at ratio 4 and 8 at 128
                 # (compressor.py:157-173)
                 "entries": state_rows(coff * ratio, 4 if ratio == 4 else 8)}
        # Each closing token gathers coff x ratio state rows, kv and score at head_dim
        # each -- read from the Triton reference (fused_compress_quant_cache.py:
        # 205-247); CUDA runs the CuTeDSL kernels, which pool the same rows -- softmax-
        # pools them, and on CUDA
        # norms, ropes, quantizes and stores one record in one CuTeDSL launch at ratio 4
        # and two at ratio 128, through a head_dim FP32 latent
        # (nvidia/ops/sparse_attn_compress_cutedsl.py:2398-2485, 1425-1450).
        gathered = coff * ratio * 2 * total_dim * fp32
        nodes = [
            # fused wkv + wgate, BF16 and replicated (compressor.py:271-279; checkpoint
            # BF16 [coff x 512, 7168] each), with an FP32 output (attention.py:694-701)
            base_gemm("compressor_fused_wkv_wgate", 2 * width, hidden),
            # reads the FP32 kv and score and the ape row, writes one state row
            # (compressor.py:399-410)
            {**traffic("compressor_save_state", row + width * fp32),
             "writes_cache": "compressor_state"},
        ]
        if ratio == 4:
            nodes.append(per_entry("compressor_compress_store", gathered, ratio,
                                   cache="compressed"))
        else:
            nodes += [per_entry("compressor_compress", gathered + total_dim * fp32, ratio),
                      per_entry("compressor_store", total_dim * fp32, ratio,
                                cache="compressed")]
        return nodes, state

    def indexer():
        # The C4A indexer (attention.py:974-1130): its own overlapping compressor at
        # index_head_dim, writing 132 B FP8 keys, a replicated FP8 wq_b from the q
        # latent, a BF16 weights projection, and FP8 MQA logits over every key
        # (sparse_attn_indexer.py:726-736).
        width = 2 * index_dim
        row = 2 * width * fp32
        state = {"name": "index_compressor_state", "kind": "state", "owned": True,
                 "bytes_per_entry": row, "entries": state_rows(2 * 4, 4)}
        nodes = [
            gemm("index_wq_b", index_heads * index_dim, q_lora),
            base_gemm("index_weights_proj", index_heads, hidden),
            base_gemm("index_compressor_fused_wkv_wgate", 2 * width, hidden),
            {**traffic("index_compressor_save_state", row + width * fp32),
             "writes_cache": "index_compressor_state"},
            per_entry("index_compressor_compress_store",
                      2 * 4 * 2 * index_dim * fp32, 4, cache="index"),
            # BF16 q and weights in; FP8 q and FP32 weights out, the q scale folded into
            # the weights (common/ops/fused_indexer_q.py:547-680)
            traffic("index_q_rope_quant",
                    index_heads * index_dim * act + index_heads * act
                    + index_heads * index_dim + index_heads * fp32),
            {"op": "Attention", "holds_engine_kv": False, "role": "block_index_scores",
             "kind": "sparse_mla",
             "n_q": index_heads, "n_kv": 1, "d_h": index_dim, "compress_ratio": 4,
             "caches": [{"name": "index", "kind": "index", "owned": True,
                         "bytes_per_entry": index_record, "tokens_per_entry": 4}, state]},
            # The logits land as an FP32 row per query token over the scanned entries,
            # read back by the top-k (sparse_attn_indexer.py:583-626, 726-785).
            context_work("index_logits_topk", per="query_token", bytes_per_entry=2 * fp32,
                         tokens_per_entry=4),
            # Each prefill chunk gathers the request's whole key stream into a
            # workspace, one 132 B key written per entry read
            # (sparse_attn_indexer.py:515-528).
            context_work("index_prefill_k_gather", per="request",
                         bytes_per_entry=index_record, reads_cache="index",
                         phase="prefill"),
        ]
        return nodes

    def main_attention(ratio, extra_caches, read_window=None):
        node = attention(
            cfg, model,
            kind="sparse_mla",
            latent_width=total_dim,
            window=read_window or window,
            compress_ratio=ratio if ratio > 1 else None,
            index_topk=topk if ratio == 4 else None,
        )
        node["caches"] = [{"name": "swa", "kind": "window", "owned": True,
                           "bytes_per_entry": record, "window": window}]
        if ratio > 1:
            node["caches"].append({"name": "compressed", "kind": "kv", "owned": True,
                                   "bytes_per_entry": record, "tokens_per_entry": ratio})
        node["caches"] += extra_caches
        return node

    experts = positive("num_experts", concept=True)
    top_k = positive("top_k", concept=True)
    if top_k > experts:
        raise DeriveError(f"{model}: top_k {top_k} exceeds {experts} experts")
    shared = positive("num_shared_experts", concept=True)
    expert_width = EXPERT_DTYPES.get(str(cfg.get("expert_dtype")))
    if expert_width is None:
        raise DeriveError(f"{model}: expert_dtype {cfg.get('expert_dtype')!r} is not one "
                          f"this deriver maps")
    expert_width, draft_expert_width = v4_expert_width(raw, cfg, expert_width, model)
    vocab = positive("vocab_size", concept=True)

    def ffn(hashed, draft=False):
        nodes = [
            *mhc_boundary("ffn"),
            # The gate GEMM runs on every layer, hash layers included: the hash table
            # replaces only the expert choice, and the weights still come from the
            # logits (fused_moe/runner/moe_runner.py:903-910; fused_topk_bias_router.py:
            # 87-100). GateLinear is unquantized with FP32 logits (nvidia/model.py:
            # 850-856; checkpoint BF16 [384, 7168]).
            *residual_stream(base_gemm("router", experts, hidden)),
        ]
        if hashed:
            # tid2eid[input_ids]: top_k INT32 expert ids per token on the default path
            # (nvidia/model.py:866-880; the checkpoint stores I64 [129280, 6]).
            nodes += residual_stream({"op": "Gather", "role": "hash_route", "rows": vocab,
                                    "row_bytes": top_k * 4, "rows_per_token": 1,
                                    "out_bytes_per_token": top_k * 4})
        nodes += [
            # Mxfp4MoEMethod (deepseek_v4/quant_config.py:181-191; checkpoint packed FP4
            # with an E8M0 scale per 32)
            *residual_stream({"op": "GroupedGEMM", "shared": False, "role": "experts",
                            "n": positive("moe_ffn_size", concept=True), "k": hidden,
                            "experts": experts, "top_k": top_k,
                            "weight_dtype": draft_expert_width if draft else expert_width},
                           # The shared expert is a dense FP8 MLP, DeepseekV4MLP: a
                           # merged gate/up column-parallel linear and a row-parallel
                           # down, TP-split normally and whole on every rank over the
                           # token shard under V4's sequence parallelism
                           # (nvidia/model.py:132-175, 900-914). Expert parallelism
                           # does not place it; its output joins the routed experts'
                           # all-reduce (reduce_results False, :911).
                           gemm("shared_gate_up",
                                        2 * positive("moe_ffn_size", concept=True) * shared,
                                        hidden),
                           gemm("shared_down", hidden,
                                        positive("moe_ffn_size", concept=True) * shared)),
            collective("All2All", "moe_dispatch_combine"),
            # FusedMoE all-reduces shared + routed once unless sequence parallelism is
            # on (fused_moe/runner/moe_runner.py:506-512); V4 passes its own flag and
            # never reads the engine-wide use_sequence_parallel_moe.
            collective("AllReduce", "mlp_out"),
        ]
        return nodes

    def attention_block(ratio, read_window=None):
        nodes = projections_in()
        extra = []
        if ratio > 1:
            comp, state = compressor(ratio)
            nodes += comp
            extra.append(state)
        if ratio == 4:
            nodes += indexer()
        nodes.append(main_attention(ratio, extra, read_window))
        if ratio > 1:
            # Prefill dequantizes the request's whole compressed stream into a BF16
            # workspace, head_dim values per entry, once per chunk (nvidia/flashmla.py:
            # 324-337).
            nodes.append(context_work("prefill_dequant_gather", per="request",
                                      bytes_per_entry=total_dim * act,
                                      reads_cache="compressed", phase="prefill"))
        return nodes + projections_out()

    def layer_nodes(i):
        nodes = broadcast_mhc() if i == 0 else mhc_boundary("attn")
        nodes += attention_block(ratios[i])
        return nodes + ffn(i < hash_layers)

    def kind_id(i):
        name = f"csa{ratios[i]}"
        if i < hash_layers:
            name += "_hash"
        if i == 0:
            name += "_first"
        return name + "_moe"

    kinds, built, sequence = [], {}, []
    for i in range(layers):
        kid = kind_id(i)
        sequence.append(kid)
        nodes = layer_nodes(i)
        if kid in built:
            if nodes != built[kid]:
                raise DeriveError(f"{model}: layer {i} shares kind {kid} with an earlier "
                                  f"layer but builds different work")
            continue
        built[kid] = nodes
        kinds.append({"id": kid, "nodes": nodes, "edges": chain(nodes)})

    # BF16 embedding: the FP8 config gives an embedding no quant method
    # (quantization/fp8.py:177-208), so it is vocab-sharded and all-reduced before the
    # stream is sharded (nvidia/model.py:1455-1462, 1558-1578).
    embed = {"op": "Gather", "role": "embed_tokens", "rows": vocab,
             "row_bytes": hidden * act, "rows_per_token": 1,
             "out_bytes_per_token": hidden * act, "shard": "rows"}
    lm_head = base_gemm("lm_head", vocab, hidden)
    head = [
        *residual_stream(traffic("mhc_final_post", mhc_post_bytes)),
        # V4 gathers the whole hc stream before its learned hc_head, so the mixer and
        # the final norm run on every token on every rank (nvidia/model.py:1622-1649).
        {**collective("AllGather", "head_in"),
         "bytes_per_token": bundle},
        *mhc_head(""),
        norm("final_norm"),
        # ParallelLMHead with no quant_config (nvidia/model.py:1956-1960; checkpoint
        # head.weight BF16).
        lm_head,
    ]

    extras: dict[str, Any] = {
        "global": {
            "architecture": "DeepseekV4ForCausalLM",
            "context_window": positive("max_position_embeddings"),
            # A stage hands the next the hc_mult-stream bundle alone, (tokens, hc_mult,
            # hidden) at the activation dtype, and no residual: the streams ARE the
            # residual (make_empty_intermediate_tensors, nvidia/model.py:1406-1424@v0.32.0;
            # the send, :1501-1507). Sequence parallelism is off under PP
            # (_use_sequence_parallel, :1047-1058), so every boundary moves this much.
            "pipeline_boundary_bytes_per_token": bundle,
        },
        "embedding": [embed, collective("AllReduce", "embed_out")],
        "head": head,
    }

    if dspark:
        # The DSpark draft (DSparkDeepseekV4ForCausalLM, nvidia/dspark.py@v0.32.0): three
        # decoder layers at ids num_hidden_layers + i (:110, 134-143), the target's own layer
        # class at ratio 1, so a sliding window and no compressor or indexer
        # (attention.py:232-235), with the target's experts (384 routed, top 6) and mHC, and
        # no hash routing. It drafts dspark_block_size positions in ONE pass, and each query
        # reads its window plus the whole block, non-causally (v1/attention/backends/mla/
        # sparse_swa.py:552-566, 1250-1262).
        #
        # Before that pass the drafter projects the hidden states of dspark_target_layer_ids
        # through main_proj and main_norm (:119-127, 189-194), and one merged context_wkv_proj
        # projects the result to every draft layer's K (:146-155, 215-217); each layer then
        # norms it and inserts it into its window cache (:223-232, 285-349): the context
        # stack, over the target's scheduled tokens. The checkpoint stores wkv once, inside
        # each layer's fused_wqa_wkv; the loader yields it a second time into context_wkv_proj
        # (_duplicate_context_wkv_weights, :76-92), so those 3 x 512 x 7168 FP8 values are
        # resident twice, and the context node is not an alias.
        #
        # Unlike V4.1's drafter, which inserts without a query, _insert_context_kv allocates
        # a zeroed query of the rank's heads for every layer and passes it through the same
        # fused norm + RoPE + insert kernel as the main path (:302-349), so the context pass
        # also writes and re-reads head_dim x heads per rank per token per layer.
        #
        # After the pass: the mHC post, the gather under sequence parallelism, the learned
        # hc_head and the final norm (:257-279, 422-424), then the target's lm_head over every
        # block position (aliased; has_own_lm_head is False, :352-377). Then the Markov head
        # once per draft position over one row per request: an embedding of the previous
        # token and a (vocab, markov_rank) BF16 projection (qwen3_dspark.py:48-93), on its
        # full path because dspark_draft_topk is not stated. The confidence head
        # (proj [1, hidden + markov_rank]) is built but consulted only under adaptive
        # verification, which is off by default; it is resident and not priced.
        aux_layers = draft_aux_hidden_state_layers({**cfg, "model_type": "deepseek_v4"}, model,
                                                   layers, states=len(targets))
        draft_kinds = []
        for d in range(V4_DSPARK_LAYERS):
            if d == 0:
                # The embedding is repeated to hc_mult copies by a materializing expand
                # (:257), then the first draft layer's standalone pre takes the full
                # hc_attn_fn on that 3-D stream (nvidia/model.py:1202-1222), unlike target
                # layer 0, which projects with the matrix summed over its copies.
                nodes = residual_stream(
                    traffic("mhc_attn_broadcast_pre", hidden * act + bundle + mhc_pre_bytes),
                    fp32_gemm("hc_attn_fn", mix_hc, hc_mult * hidden))
            else:
                nodes = mhc_boundary("attn")
            nodes += attention_block(1, read_window=window + draft_block)
            nodes += ffn(False, draft=True)
            draft_kinds.append({"id": f"dspark_{d}", "nodes": nodes, "edges": chain(nodes)})
        kinds += draft_kinds
        context = [
            gemm("dspark_main_proj", hidden, hidden * len(targets)),
            norm("dspark_main_norm"),
            gemm("dspark_context_wkv", V4_DSPARK_LAYERS * total_dim, hidden),
        ]
        for d in range(V4_DSPARK_LAYERS):
            context += [
                traffic(f"dspark_context_kv_norm_{d}", 2 * total_dim * act),
                # The zeroed query: written by torch.zeros, then read and written by the
                # kernel as the main path's q_rope_kv_insert is (3 passes over the rank's
                # heads).
                traffic(f"dspark_context_dummy_q_{d}", 3 * q_heads * total_dim * act),
                # It writes draft layer d's window cache, which a node of this kind
                # cannot name, so the record is stated in its traffic.
                traffic(f"dspark_context_kv_rope_insert_{d}", total_dim * act + record),
            ]
        kinds.append({"id": "dspark_context", "nodes": context, "edges": chain(context)})
        extras["speculator"] = {
            # config/speculative.py:1432-1453@v0.32.0 resolves method "dspark" to the
            # DSparkDraftModel architecture for a deepseek_v4 target whose checkpoint ships
            # the stages under mtp.*. Its default draft length is dspark_block_size, not
            # num_nextn_predict_layers (:1481-1490).
            "method": "dspark",
            "num_spec_tokens": draft_block,
            "drafting": "parallel_block",
            # The drafter's own VocabParallelEmbedding, whose weights are the target's
            # (:113-118), all-reduces its block's tokens across TP.
            "embedding": [{**embed, "role": "dspark_embed_tokens",
                           "aliases": "embedding.embed_tokens"},
                          collective("AllReduce", "dspark_embed_out")],
            "stack": {"pattern": [k["id"] for k in draft_kinds], "repeat": 1},
            "context_stack": {"pattern": ["dspark_context"], "repeat": 1},
            "head": [
                *residual_stream(traffic("dspark_mhc_final_post", mhc_post_bytes)),
                {**collective("AllGather", "dspark_head_in"),
                 "bytes_per_token": bundle},
                *mhc_head("dspark_"),
                norm("dspark_final_norm"),
                {**gemm("dspark_lm_head", vocab, hidden),
                 "aliases": "head.lm_head"},
            ],
            "sequential_head": [
                {"op": "Gather", "role": "markov_w1", "rows": vocab,
                 "row_bytes": markov * act, "rows_per_token": 1,
                 "out_bytes_per_token": markov * act},
                base_gemm("markov_w2", vocab, markov),
            ],
            # The target captures idx + 1 in the ids, each the mean of the hc_mult streams
            # after the layer's mHC post (nvidia/model.py:1482-1490), one hidden-width
            # activation, the schema's default width.
            "aux_hidden_state_layers": aux_layers,
        }
    elif spec_layers:
        # DeepSeekV4MTP (nvidia/mtp.py:305-, built from the layer and predictor at
        # :83-302): the target's embedding and lm_head
        # (shared, v1/worker/gpu/spec_decode/eagle/utils.py:15-18, 38-118), separate FP8
        # e_proj and h_proj, its own hc_head, and one DeepseekV4DecoderLayer at
        # ratio 1 with a learned gate. Its first pass each step runs over every token
        # the target scheduled -- two per request in pure decode at one draft token --
        # and only its logits over one row per request
        # (spec_decode/autoregressive/speculator.py:277-278, 311-327, 453-493).
        draft = [
            # mask, enorm over the embedding and hnorm over the hc streams, before the
            # shard (nvidia/mtp.py:168-184; common/ops/fused_mtp_input_rmsnorm.py)
            traffic("mtp_input_norm", 2 * (hidden * act + bundle)),
            *residual_stream(
                gemm("mtp_e_proj", hidden, hidden),
                gemm("mtp_h_proj", hidden, hidden),
                # h_proj(previous) + e_proj(embeds).unsqueeze(-2) (nvidia/mtp.py:185-187)
                traffic("mtp_input_add", 2 * bundle + hidden * act),
                # a plain pre on the 3-D stream (nvidia/model.py:1350-1364)
                traffic("mhc_attn_pre", mhc_pre_bytes),
                fp32_gemm("hc_attn_fn", mix_hc, hc_mult * hidden)),
            *attention_block(1),
            *ffn(False, draft=True),
            *residual_stream(traffic("mtp_mhc_post", mhc_post_bytes)),
            # gathered back before the head under sequence parallelism (nvidia/mtp.py:
            # 206-209)
            {**collective("AllGather", "mtp_out"),
             "bytes_per_token": bundle},
        ]
        kinds.append({"id": "mtp", "nodes": draft, "edges": chain(draft)})
        extras["speculator"] = {
            # vLLM v0.31.0 rewrites every MTP-family name to "mtp"
            # (config/speculative.py:1135-1139); one draft token by default, from
            # n_predict = num_nextn_predict_layers (:696-707, 1483-1486).
            "method": "mtp",
            "num_spec_tokens": spec_layers,
            "embedding": [{**embed, "role": "mtp_embed_tokens",
                           "aliases": "embedding.embed_tokens"},
                          collective("AllReduce", "mtp_embed_out")],
            "stack": {"pattern": ["mtp"], "repeat": 1},
            # compute_logits over the sampled rows: hc_head, the shared head's norm, and
            # the target's lm_head (nvidia/mtp.py:276-302).
            "head": [*mhc_head("mtp_"), norm("mtp_final_norm"),
                     {**gemm("mtp_lm_head", vocab, hidden),
                      "aliases": "head.lm_head"}],
        }
    return kinds, compress(sequence), extras


# DeepSeek-V4.1's SM90 KV record, in bytes per cached entry: 448 FP8 NoPE dims, 64 BF16
# RoPE dims, seven UE8M0 scales (one per 64 NoPE dims) and a pad byte
# (deepseek_v41/common/ops/fused_compress_quant_cache.py:303-351). attention.py:503-508
# sizes both the sliding-window and the compressed record at 584 by default on every
# part but the SM100 family, where _use_v41_mxfp8_kv_record() (:119-126) switches to the
# MXFP8 record; an explicit nvfp4_ds_mla cache makes the compressed record 288 B
# (:506-508), and FlashMLA serves that only on SM100 (:513-517).
DSV41_SM90_KV_RECORD_BYTES = 584
# The indexer K cache entry is index_head_dim FP8 values plus one FP32 scale per 128
# of them: `index_head_dim + index_head_dim // 128 * 4` (attention.py:89-97). The
# MXFP4 layout is opt-in and raises on anything but SM100
# (v1/attention/backends/mla/indexer.py:58-73).
# MXFP8 weights' resident scale: the checkpoint's 32 x 32 UE8M0 blocks repeated to one
# byte per 32 elements of a row at load (model_executor/layers/quantization/modelopt.py:
# 2200-2248).
DSV41_MXFP8_RESIDENT_SCALE = {"elements": 32, "bytes": 1}


def dsv41_index_k_record_bytes(index_dim: int) -> int:
    return index_dim + index_dim // 128 * 4


def handler_deepseek_v41(cfg, raw, model):
    """DeepSeek-V4.1: V4's compressed sparse MLA, with the compressed cache and the
    indexer SHARED across layers, two engram n-gram layers, mHC on every sublayer, and
    a three-layer DSpark draft module.

    Priced as vLLM v0.31.0 serves it on SM90 (H200, the part the serving campaign in
    https://github.com/inference-sim/blis-catalog/issues/29 ran on), with no attention backend forced, as the base of
    capability family 9; `arch_overrides` states what family 10 (SM100) changes:

      * wo_a is MXFP8 in the checkpoint and BF16 resident on SM90. It is a batched
        matmul, whose only kernels are DeepGemmMxfp8BmmLinearKernel and the emulation
        kernel (model_executor/kernels/linear/__init__.py:895-900). The first is
        Blackwell-only (mxfp8/deep_gemm.py:34-35); the second dequantizes at load
        (mxfp8/emulation.py:31-50, with VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD defaulting
        True). On SM100 it stays FP8.
      * the KV record is 584 B on SM90 (DSV41_SM90_KV_RECORD_BYTES) in 576 B-aligned
        pages. SM100 writes a 528 B MXFP8 record in 512 B pages, and its default mega
        attention resolves an unstated or "fp8" cache dtype to nvfp4_ds_mla
        (attention.py:140-149; nvidia/flash_mla_mega_attn.py:193-197), whose
        compressed record is 288 B NVFP4 while the window keeps 528 B
        (attention.py:500-508). The overlay states both records; which cache dtype
        runs is the consumer's to resolve. The 132 B indexer record is the default on
        both.
      * FlashMLA is the SM90 attention class (nvidia/model.py:190-236); SM100 defaults
        to mega attention, which fuses Q RoPE, the attention and the inverse RoPE into
        one launch. The overlay changes widths and records, not launches, so SM100's
        fused launches are priced as SM90's separate ones.

    Every layer index below comes from the config's own vectors, which vLLM reads the
    same way (attention.py:294-338):

      * compress_ratios[i] is 0 (sliding window only), 1 (a full-length compressed
        stream, no pooling) or 2 (pairs pooled by a learned gate). vLLM rejects any
        other value (attention.py:300-311, compressor.py:192-197).
      * kv_source_layer_ids name the only layers that build a compressor and OWN a
        compressed cache. Every other compressed layer reads the cache of the nearest
        source at or below it, `max(s for s in kv_source_layers if s <= layer_id)`
        (attention.py:333-335), while still projecting its own 512-wide KV into its own
        sliding-window cache (attention.py:547-558). The checkpoint agrees: compressor
        tensors exist on layers 2, 8, 14 and 20 only.
      * index_source_layer_ids name the layers that build an indexer (attention.py:
        421-472). Those that are also KV sources own an indexer K cache and its wk /
        k_norm; the rest score their own queries against the nearest KV source's keys
        (attention.py:437-449), which the checkpoint confirms by carrying wk and k_norm
        on 2, 8, 14 and 20 alone. Every other compressed layer reads the top-k the last
        indexer wrote into the shared buffer (nvidia/flashmla.py:185-189).

    Each layer states the caches its main read and its scorer hold: its own window,
    and on compressed layers the stream (and the keys) it owns or borrows, owners with
    the page alignment and readers with the owner's record. A ratio-2 owner also holds
    the compressor's FP32 state ring. The main read states compress_ratio to name the
    stream its top-k positions come from, which its kv cache must match; it reads its
    window plus at most index_topk of them whatever the ratio (nvidia/flashmla.py:
    230-246; https://github.com/inference-sim/blis-latency-kernel/issues/32). The scorer scans ctx / ratio.

    The collectives follow V4.1's own sequence parallelism, `_use_sequence_parallel`
    (nvidia/model.py:239-247: PP 1, EP on, TP > 1, and a mega-MoE backend or DP > 1),
    never the engine-wide use_sequence_parallel_moe (config/parallel.py:719-736).
    Under it `wo_b` stops reducing and attention is all-gathered and reduce-scattered
    (nvidia/model.py:318-319, 579-586), FusedMoE skips its final all-reduce (fused_moe/
    runner/moe_runner.py:506-512), and the engram rows are gathered along tokens. The
    draft layers take the same flag (dspark.py:85). Work on the residual stream -- mHC,
    the engram injection, the MoE and the head before its gather -- runs under the mode on
    the rank's ceil(tokens / tp) rows, attention, its compressor and its indexer on all of
    them; which nodes divide, and how, is the engine's lowering (SUB-15), so the graph
    states none of it.

    What the graph cannot carry, recorded so a reader does not have to rediscover it:
      * FlashMLA pads each rank's query heads to 64 (nvidia/flashmla.py:66-74). When TP
        splits the heads (attention.py:276-284), a rank at TP 8 computes 64 heads where
        n_q / tp gives 8. That depends on the backend and the TP width rather than on
        the model, so the main read states no tp and the consumer applies it
        (https://github.com/inference-sim/blis-latency-kernel/issues/39);
      * SM100's fused all-reduce + mHC: at TP 4 without expert parallelism, where
        NVLink multicast is available, wo_b's and the MoE's reductions fold into the
        mHC boundary kernel (nvidia/model.py:318-328, 645-653; nvidia/ops/mhc.py:
        44-72), which an overlay cannot restate, so the graph keeps them as
        all-reduces;
      * the shared expert's TP padding: its intermediate rounds up to whole 32-wide
        blocks per rank (deepseek_v4/nvidia/model.py:150-158, under weight_block_size
        [32, 32]), none at TP 8 but 2,560 for 2,304 at TP 16, so the consumer applies
        it;
      * resident tensors no GEMM or Gather prices: the norms, attention sinks, gate
        biases and the engram gate's q and k weights, a few MB;
      * the SM100 page size of the compressed and indexer caches, 128 tokens where
        SM90's is 64: an architecture overlay restates a cache's record and alignment
        but not its block_size (inference-sim/inference-sim#2470);
      * the SM100 mega-attention launches (above), and the draft context's window
        insert, which writes a draft layer's cache from another kind and so states the
        SM90 record in its traffic rather than following the overlay;
      * the 68 B MXFP4 indexer record, opt-in through indexer_kv_dtype, which no
        deployment key carries (https://github.com/inference-sim/blis-schemas/issues/57);
      * work the target runs only when DSpark is enabled: the copy of the whole hc
        stream into the drafter's hidden buffer (nvidia/model.py:773-784, 975-980),
        the auxiliary writes at the dspark_target_layer_ids, and, under sequence
        parallelism, the head's gather of the whole hc stream and its pre-mix ahead of
        the collapse and norm, in place of the collapsed state after them (:976-990),
        and the all-gathers of the auxiliary states it reads (:944-946, 958-959). No
        emit condition names speculation (https://github.com/inference-sim/blis-schemas/issues/51);
      * prefill's gather of each layer's own window records into the BF16 workspace,
        query_len + min(prefix, window - 1) entries per request (nvidia/flashmla.py:
        315-325; sparse_swa.py:366-371), about 1.6 KB per prefill token a layer: it
        grows with the chunk, not the context, and no context field states that (the
        compressed part of the gather is prefill_dequant_gather). A per-request
        `context` read of `swa`, for the window part of the gather, is charged over
        the whole context (computed + scheduled), which on the last 8K chunk of a
        100K-token prompt states 12x the window-bounded gather
        (inference-sim/inference-sim#2379);
      * Engram's DP-sharded path: with DP > 1 and /dev/shm too small for the ~189 GiB
        of tables, they shard over TP x DP and the hashes and rows are exchanged over
        the engram DP group (nvidia/engram.py:104-159, 408-424, 490-496;
        distributed/parallel_state.py:2104-2128). The graph states the shared-memory
        case, one copy per node;
      * on SM100, qkv_a_layernorm writes an FP8 query with its scales when the query
        quantization fuses (attention.py:744-756), which the overlay cannot restate;
      * layer 0's (24, 20480) hc_attn_fn, which stays resident beside the summed
        broadcast matrix it multiplies by (nvidia/model.py:402-409, 1178-1191), 1.9 MB;
      * small per-token launches below any node's resolution: the decode top-k index
        translation (nvidia/flashmla.py:181-193), the top-k buffer clear
        (sparse_attn_indexer.py:479-480) and the engram n-gram hash (nvidia/model.py:
        842-879).
    """
    # Every count below is read as a whole number and checked against what it counts.
    # The config is the only source for these shapes, so a float, a bool, a zero or an
    # id outside the stack is a misread config rather than a value to round or drop.
    def whole(value, what):
        if type(value) is not int:
            raise DeriveError(f"{model}: {what} is {value!r}, not a whole number")
        return value

    def positive(key, *, concept=False, least=1):
        value = whole(require(cfg, key, model) if concept else require_key(cfg, key, model),
                      key)
        if value < least:
            raise DeriveError(f"{model}: {key} is {value}; this architecture needs at "
                              f"least {least}")
        return value

    def layer_ids(key, lo, hi, *, nonempty=False):
        ids = [whole(i, f"an entry of {key}") for i in require_key(cfg, key, model)]
        if len(set(ids)) != len(ids):
            raise DeriveError(f"{model}: {key} repeats a layer: {ids}")
        if any(not lo <= i < hi for i in ids):
            raise DeriveError(f"{model}: {key} names a layer outside [{lo}, {hi}): {ids}")
        if nonempty and not ids:
            raise DeriveError(f"{model}: {key} is empty")
        return sorted(ids)

    hidden = positive("hidden_size", concept=True)
    layers = positive("num_layers", concept=True)
    base = base_dtype(cfg, raw, model)
    if base != "bf16":
        # The tensors vLLM keeps unquantized are BF16 in this checkpoint, and the mHC
        # kernels assert BF16 residual streams (kernels/mhc/tilelang.py:342-358), so a
        # different declared dtype is a different model rather than a different width.
        raise DeriveError(f"{model}: V4.1's unquantized tensors and mHC residual are "
                          f"BF16; this config declares {base}")
    act = DTYPE_WIDTHS[base]
    fp32 = DTYPE_WIDTHS["fp32"]

    ratios = [whole(r, "a compress_ratios entry")
              for r in require_key(cfg, "compress_ratios", model)]
    # Zero draft layers is a checkpoint without DSpark: no speculator, and no dspark_*
    # field is read.
    spec_layers = whole(require(cfg, "num_spec_tokens", model), "num_nextn_predict_layers")
    if spec_layers < 0:
        raise DeriveError(f"{model}: num_nextn_predict_layers is {spec_layers}")
    if len(ratios) not in (layers, layers + spec_layers):
        raise DeriveError(
            f"{model}: compress_ratios has {len(ratios)} entries for {layers} layers and "
            f"{spec_layers} draft layers")
    # vLLM indexes the vector by layer id and gives any id past its end ratio 0
    # (attention.py:300-305), so the draft layers 40-42 read their own entries here.
    draft_ratios = [ratios[layers + i] if layers + i < len(ratios) else 0
                    for i in range(spec_layers)]
    ratios = ratios[:layers]
    unknown = sorted(set(ratios + draft_ratios) - {0, 1, 2})
    if unknown:
        raise DeriveError(
            f"{model}: compress_ratios names {unknown}; vLLM's V4.1 compressor accepts "
            f"0, 1 and 2 only (deepseek_v41/compressor.py:192-197)")
    if any(draft_ratios):
        raise DeriveError(
            f"{model}: a draft layer declares a compressed read, but a DSpark layer is "
            f"never a KV or index source (attention.py:322-324), so it has no stream to "
            f"read")

    kv_sources = layer_ids("kv_source_layer_ids", 0, layers)
    index_sources = layer_ids("index_source_layer_ids", 0, layers)
    # Layer 0 takes the broadcast branch, and the engram injection is the elif after
    # it (nvidia/model.py:485-522), so vLLM would silently never run an engram there;
    # and no draft layer is given an engram layout (dspark.py:122-132).
    engram_layers = set(layer_ids("engram_layer_ids", 1, layers))
    # vLLM finds a layer's table by its position in the config's own list,
    # engram_layout.layer_ids.index(layer_id) over tuple(config.engram_layer_ids)
    # (nvidia/model.py:296-305; common/engram.py:176-178), which need not be sorted.
    engram_order = [whole(i, "an entry of engram_layer_ids")
                    for i in require_key(cfg, "engram_layer_ids", model)]

    def kv_source_of(i):
        return max((s for s in kv_sources if s <= i), default=None)

    for s in kv_sources + index_sources:
        if ratios[s] == 0:
            raise DeriveError(
                f"{model}: source layer {s} has no compressed stream to own or index")
    for i, r in enumerate(ratios):
        if r == 0:
            continue
        src = kv_source_of(i)
        # vLLM does not check this; a reader layer whose source pools differently would
        # read a stream at a ratio it does not declare, which no node can price.
        if src is None or ratios[src] != r:
            raise DeriveError(
                f"{model}: layer {i} (ratio {r}) reads the compressed cache of layer "
                f"{src}, which declares ratio {None if src is None else ratios[src]}")
    for i, r in enumerate(ratios):
        # vLLM takes max() over the index sources at or below every compressed layer,
        # and max() over an empty set raises (attention.py:333-338).
        if r and not any(s <= i for s in index_sources):
            raise DeriveError(
                f"{model}: compressed layer {i} has no index source at or below it, "
                f"which vLLM rejects")
    for s in index_sources:
        # An index source that is not a KV source scores against its KV source's
        # indexer K cache, which exists only if that layer indexes too
        # (attention.py:437-449, NotImplementedError otherwise).
        if s not in kv_sources and kv_source_of(s) not in index_sources:
            raise DeriveError(
                f"{model}: index source {s} needs the keys of layer {kv_source_of(s)}, "
                f"which builds no indexer")

    q_heads = positive("num_q_heads", concept=True)
    total_dim = positive("head_dim", concept=True)
    rope = positive("qk_rope_head_dim", concept=True)
    q_lora = positive("q_lora_rank")
    o_lora = positive("o_lora_rank")
    o_groups = positive("o_groups")
    window = positive("sliding_window", concept=True)
    topk = positive("index_topk")
    index_heads = positive("index_n_heads")
    index_dim = positive("index_head_dim")
    hc_mult = positive("hc_mult")
    if (q_heads * total_dim) % o_groups:
        raise DeriveError(
            f"{model}: o_groups {o_groups} does not divide {q_heads * total_dim}")
    if total_dim != 512 or rope != 64:
        # compressor.py:210 asserts exactly this, and the 584 B record is laid out for
        # it, so another width is a different kernel rather than a different value.
        raise DeriveError(
            f"{model}: V4.1's compressor and KV record assume head_dim 512 with rope "
            f"64; this config states {total_dim} and {rope}")
    if index_dim % 128:
        # The FP8 indexer cache carries one FP32 scale per 128 values (attention.py:
        # 89-97); another width would leave a partial group no record describes.
        raise DeriveError(
            f"{model}: index_head_dim {index_dim} is not a multiple of 128")

    # The candidate source publishes the blocks later indexers mask to
    # (nvidia/model.py:662-675, attention.py:450-471); it must be an index source.
    # vLLM reads both fields with getattr defaults of -1 and 0 and turns candidate
    # selection off unless the source is a layer and the block count is positive
    # (nvidia/model.py:666-668).
    candidate_source = cfg.get("candidate_source_layer_id")
    if candidate_source is not None:
        candidate_source = whole(candidate_source, "candidate_source_layer_id")
        blocks = whole(cfg.get("candidate_topk_blocks", 0), "candidate_topk_blocks")
        if candidate_source < 0 or blocks <= 0:
            candidate_source = None
        elif candidate_source not in index_sources:
            raise DeriveError(f"{model}: candidate_source_layer_id {candidate_source} "
                              f"is not an index source")
    # One Engram table per engram layer, in the order engram_layer_ids lists them
    # (common/engram.py:167-202).
    engram_tables = []
    if engram_layers:
        n_cols = (positive("engram_max_ngram_size", least=2) - 1) * positive(
            "engram_n_heads")
        row_dim = positive("engram_head_dim")
        engram_tables = [whole(n, "an entry of engram_num_embeddings")
                         for n in require_key(cfg, "engram_num_embeddings", model)]
        if len(engram_tables) != len(engram_layers) or min(engram_tables) < 1:
            raise DeriveError(f"{model}: engram_num_embeddings {engram_tables} does not "
                              f"give one table per engram layer")
    # Read before any layer is built: the compressor ring is sized by it.
    block = positive("dspark_block_size") if spec_layers else 0

    record = DSV41_SM90_KV_RECORD_BYTES
    index_record = dsv41_index_k_record_bytes(index_dim)
    bundle = hc_mult * hidden * act
    mixes = hc_mult * fp32 + hc_mult * hc_mult * fp32
    mix_hc = (2 + hc_mult) * hc_mult

    def fp32_gemm(role, n, k):
        node = gemm(role, n, k)
        node["weight_dtype"] = "fp32"
        return node

    def base_gemm(role, n, k):
        node = gemm(role, n, k)
        node["weight_dtype"] = base
        return node


    def residual_stream(*nodes):
        # Work on the residual stream. Under V4.1's own sequence parallelism that stream
        # is sharded by token (sp_shard, nvidia/model.py:898-905) and only attention runs
        # on the gathered rows, between its all-gather and its reduce-scatter (:579-586).
        # How the mode divides these nodes is the engine's lowering (SUB-15), so the
        # graph states the nodes and nothing of the split.
        return list(nodes)

    def traffic(role, bytes_per_token):
        # Amortized figures divide by the pool ratio; a remainder would be a fraction of
        # a byte the schema's integer field cannot hold, so it raises rather than rounds.
        if bytes_per_token != int(bytes_per_token):
            raise DeriveError(f"{model}: {role} moves {bytes_per_token} B/token, which "
                              f"is not a whole number of bytes")
        node = norm(role)
        node["bytes_per_token"] = int(bytes_per_token)
        return node

    def store(role, bytes_per_run, cache, ratio=1):
        # A launch that writes one entry of its layer's `cache` each time it runs: the
        # record's own bytes are added by the consumer from the cache (and follow the
        # architecture overlay and the cache dtype), so bytes_per_token is the rest.
        node = traffic(role, bytes_per_run)
        node["writes_cache"] = cache
        if ratio > 1:
            node["per_tokens"] = ratio
        return node

    def context_work(role, *, per, bytes_per_entry, reads_cache=None, tokens_per_entry=1,
                     phase=None, decode_extent=None):
        node = norm(role)
        work: dict[str, Any] = {}
        if reads_cache:
            work["reads_cache"] = reads_cache
        work["bytes_per_entry"] = int(bytes_per_entry)
        if tokens_per_entry > 1 and not reads_cache:
            work["tokens_per_entry"] = tokens_per_entry
        work["per"] = per
        if phase:
            work["phase"] = phase
        if decode_extent:
            work["decode_extent"] = decode_extent
        node["context"] = work
        return node

    # Caches, from what each layer allocates (attention.py:503-512, 547-558, 1100-1134,
    # 1166-1195; compressor.py:146-163). A reader states its owner's record exactly and
    # finds the owner by name, as the nearest earlier layer that owns one -- vLLM's own
    # `max(s for s in kv_source_layers if s <= layer_id)` (attention.py:333-338).
    # How the engine pages these caches (the window ring's block, the records' padding) is the
    # engine's lowering of the model, not a fact of the checkpoint (SUB-15).
    def window_cache():
        return {"name": "swa", "kind": "window", "owned": True,
                "bytes_per_entry": record, "window": window}

    def compressed_cache(ratio, owned):
        cache = {"name": "compressed", "kind": "kv", "owned": owned,
                 "bytes_per_entry": record}
        if ratio > 1:
            cache["tokens_per_entry"] = ratio
        return cache

    def index_cache(ratio, owned):
        cache = {"name": "index", "kind": "index", "owned": owned,
                 "bytes_per_entry": index_record}
        if ratio > 1:
            cache["tokens_per_entry"] = ratio
        return cache

    def ring_cache():
        # A ratio-2 compressor's FP32 state ring: kv and score rows of head_dim each, in
        # blocks of max(8, the next power of two at or above num_speculative_tokens + 2)
        # rows (compressor.py:146-163, 230-238). At DSpark's 5 tokens and without
        # speculation alike that is 8.
        rows = max(8, 1 << ((block + 2 if spec_layers else 2) - 1).bit_length())
        return {"name": "compressor_ring", "kind": "state", "owned": True,
                "bytes_per_entry": 2 * total_dim * fp32, "entries": rows}

    # mHC. The parameters are FP32 (nvidia/model.py:400-444; the checkpoint agrees, F32
    # [24, 20480]) and on SM90 every boundary is TileLang's delayed fused post + pre
    # (nvidia/ops/mhc.py:305-322), because the overlap stream and Mega-mHC are
    # SM100-only (nvidia/ops/mhc.py:44-56, nvidia/ops/mega_mhc.py:17-28). The
    # sublayer's RMSNorm is fused into the epilogue -- norm_weight is passed in
    # (nvidia/model.py:503-604) -- so no attn_norm / ffn_norm node exists. Traffic is
    # mhc_mixing_bytes(): the post and the pre each as one pass, read against the
    # TileLang contract (kernels/mhc/tilelang.py:296-358: residual bf16 (T, hc, H),
    # post and comb mixes fp32; the 4 FP32 pre-mix values, 32 B a token, are not
    # counted). The pre's re-read of the updated residual happens on both paths the
    # kernel takes (tilelang.py:445-457). Within its fused token range (32 or fewer per
    # rank, tilelang_kernels.py:64-95) the projection is computed inside the post
    # kernel, so the hc_*_fn GEMM node's own bundle read does not happen there; above
    # it a separate GEMM reads the bundle as the node states. Neither has been
    # measured.
    #
    # Every rank holds the whole residual stream under plain TP, so mHC is replicated.
    # Every mHC launch and projection runs on the residual stream: replicated on each
    # rank, and on the rank's token shard under V4.1's sequence parallelism.
    fused_mhc = mhc_mixing_bytes(cfg, raw, model, hidden, hc_mult)
    mhc_post_bytes = hidden * act + bundle + mixes + bundle
    mhc_pre_bytes = bundle + mixes + hidden * act

    def mhc_boundary(side):
        return residual_stream(
            traffic(f"mhc_{side}_post_pre", fused_mhc),
            fp32_gemm(f"hc_{side}_fn", mix_hc, hc_mult * hidden))

    def final_mhc():
        # The final mHC post and the hc collapse run before the final norm
        # (nvidia/model.py:947-987); V4.1 has no learned hc_head (:982-986).
        return residual_stream(
            traffic("mhc_final_post", mhc_post_bytes),
            traffic("hc_collapse", bundle + hc_mult * fp32 + hidden * act))

    def broadcast_mhc(fn_width, fn_role):
        # The embedding is broadcast to hc_mult copies by a materializing expand (read
        # hidden, write the bundle), then a standalone pre. Target layer 0 projects with
        # hc_attn_fn summed over its copies, a (mix_hc, hidden) matrix
        # (nvidia/model.py:485-505, 1178-1191); the drafter repeats the copies itself
        # (dspark.py:226) and its first layer takes the full hc_attn_fn on the 3-D
        # stream (nvidia/model.py:506-521).
        return residual_stream(
            traffic("mhc_attn_broadcast_pre", hidden * act + bundle + mhc_pre_bytes),
            fp32_gemm(fn_role, mix_hc, fn_width))

    engram_rows = dict(zip(engram_order, engram_tables))

    def engram_block(i):
        # Engram replaces the fused boundary before its attention with a separate post,
        # the injection, and a separate pre (nvidia/model.py:522-552).
        #
        # The lookup gathers (max_ngram_size - 1) * engram_n_heads rows of engram_head_dim
        # FP8 values plus one UE8M0 scale per 32 from each layer's own table and writes
        # them to HBM as BF16 (common/engram.py:588-642, 959-966). The tables are pinned
        # host memory by default (config/engram.py:38-56, `cpu_offload: bool = True`),
        # split across TP by hash head (common/engram.py:663-676). wkv is an FP8
        # column-parallel GEMM from the flattened rows to (hc_mult + 1) hidden-wide
        # outputs (:928-937; checkpoint F8_E4M3 [25600, 6144]). The fused gate then reads
        # the bundle, the hc_mult keys and the value, and writes the bundle (:755-843).
        #
        # Without sequence parallelism each rank looks up its heads for every token, the
        # rows are all-gathered along heads, and wkv's output is all-gathered
        # (gather_output=True). With it the lookup still covers every token, before the
        # stream is sharded (nvidia/model.py:890-895), the rows are all-gathered along
        # tokens and cut to the rank's shard, and wkv is replicated over that shard with
        # no gather (common/engram.py:928-937, 977-1016), as is the gate.
        out = n_cols * row_dim * act
        return [
            *residual_stream(traffic("mhc_attn_post", mhc_post_bytes)),
            {"op": "Gather", "role": "engram_lookup", "rows": engram_rows[i],
             "row_bytes": row_dim + row_dim // 32, "rows_per_token": n_cols,
             "out_bytes_per_token": out, "residency": "host",
             "residency_control": "engram_cpu_offload", "shard": "heads"},
            {**collective("AllGather", "engram_rows"),
             "bytes_per_token": out},
            {**collective("AllGather", "engram_rows_by_token"),
             "bytes_per_token": out},
            *residual_stream(gemm("engram_wkv", (hc_mult + 1) * hidden,
                                        n_cols * row_dim)),
            {**collective("AllGather", "engram_wkv_out"),
             "bytes_per_token": (hc_mult + 1) * hidden * act},
            *residual_stream(
                traffic("engram_gate", bundle + bundle + hidden * act + bundle),
                traffic("mhc_attn_pre", mhc_pre_bytes),
                fp32_gemm("hc_attn_fn", mix_hc, hc_mult * hidden)),
        ]

    def projections_in():
        # attention.py:354-370. fused_wqa_wkv merges wq_a and wkv into one replicated
        # GEMM (`disable_tp=True`; the checkpoint ships them separately: F8 [1280, 5120]
        # and [512, 5120]); one fused_q_kv_rmsnorm launch norms both halves (:757-763),
        # at q_lora_rank and head_dim wide, on the replicated latents.
        return [
            # Under V4.1's own sequence parallelism the attention input is all-gathered
            # from the token shards (nvidia/model.py:579-580).
            collective("AllGather", "attn_in"),
            gemm("fused_wqa_wkv", q_lora + total_dim, hidden),
            traffic("qkv_a_layernorm", 2 * (q_lora + total_dim) * act),
            gemm("wq_b", q_heads * total_dim, q_lora),
            # One launch: GPT-J RoPE over Q and its pad to padded_heads, then RoPE, UE8M0
            # FP8 quantization and insertion of this token's KV into the layer's own
            # window cache (attention.py:1034-1048). Q is read and written at q_heads x
            # head_dim and the KV row read at head_dim; the record it writes is the
            # cache's. FlashMLA pads each rank's Q to 64 heads (nvidia/flashmla.py:
            # 66-74), so the Q write does not shrink with TP; replicated is the nearer
            # layout (https://github.com/inference-sim/blis-latency-kernel/issues/39).
            store("q_rope_kv_insert", 2 * q_heads * total_dim * act + total_dim * act,
                  "swa"),
        ]

    def projections_out():
        return [
            # The inverse RoPE over the attention output, unquantized on SM90. FlashMLA's
            # _o_proj is dsv41_o_proj, whose fused WO-A path is SM100-only, so it falls
            # through to deep_gemm_fp8_o_proj (deepseek_v41/nvidia/ops/o_proj.py:30-45,
            # 63-95), which runs fused_inv_rope_fp8_quant with quantize=False once wo_a is
            # BF16 (deepseek_v4/nvidia/ops/o_proj.py:61-77), over each rank's own heads.
            traffic("o_inv_rope", 2 * q_heads * total_dim * act),
            # Grouped: o_groups batched matmuls of (o_lora, heads*head_dim/o_groups),
            # split by group across TP. BF16 resident on SM90 (see the docstring), with
            # its E8M0 scales kept "for the dtype/ndim asserts" (mxfp8/emulation.py:
            # 36-50); FP8 on SM100, by the architecture overlay.
            {**base_gemm("wo_a", o_groups * o_lora,
                                 q_heads * total_dim // o_groups),
             "weight_scale": dict(DSV41_MXFP8_RESIDENT_SCALE)},
            gemm("wo_b", hidden, o_groups * o_lora),
            # wo_b reduces unless V4.1's own sequence parallelism is on, which turns its
            # reduction into a reduce-scatter (nvidia/model.py:318-319, 585-586).
            collective("AllReduce", "attn_out"),
            collective("ReduceScatter", "attn_out"),
        ]

    def compressor(ratio):
        # Owned by KV sources only (attention.py:565-575). A BF16 replicated GEMM with an
        # FP32 output (compressor.py:216-227, attention.py:916-921), wkv and wgate merged
        # where the ratio pools (no gate at ratio 1: the checkpoint has no wgate on layer
        # 20). fused_save_compress_norm (fused_compress_quant_cache.py:118-221) pools
        # each closed group into one BF16 latent, which rope_quant_insert then reads and
        # writes as one record of the compressed cache (:304-351), once per entry.
        #
        # The pool's traffic is the DECODE figure. At ratio 2 the request program also
        # rewrites the chunk's last rows into the FP32 state ring every step (:180-193,
        # ring capacity >= 8 rows, compressor.py:146-150), and a decode chunk is one
        # token, so every token reads its raw row and writes it to the ring, and a
        # group-closing token reads the previous row from the ring and the current one
        # raw before writing the latent. In prefill only a chunk's tail reaches the
        # ring, and the figure falls to one raw row plus the amortized latent. Ratio 1
        # keeps no ring (compressor.py:230-238).
        width = 2 * total_dim if ratio > 1 else total_dim
        raw_row = width * fp32
        if ratio > 1:
            pool = 2 * raw_row + (2 * raw_row + total_dim * act) / ratio
        else:
            pool = raw_row + total_dim * act
        return [
            base_gemm("compressor_fused_wkv_wgate", width, hidden),
            traffic("compressor_pool_norm", pool),
            store("compressor_rope_quant_insert", total_dim * act, "compressed", ratio),
        ]

    def indexer(i, ratio, owns_k):
        nodes = [
            # Replicated FP8 query projection from the q-LoRA latent, and the BF16
            # per-head weight projection from hidden (attention.py:1258-1271; checkpoint
            # F8 [4096, 1280] and BF16 [32, 5120]).
            gemm("index_wq_b", index_heads * index_dim, q_lora),
            base_gemm("index_weights_proj", index_heads, hidden),
            # RoPE and FP8 quantization of the index query. The FP8 path stores no q
            # scale: it is folded into the FP32 head weights it writes
            # (attention.py:1398-1407; deepseek_v4/common/ops/fused_indexer_q.py:
            # 669-727). Reads the BF16 query and weights, writes FP8 q and FP32 weights.
            traffic("index_q_rope_quant",
                    index_heads * index_dim * act + index_heads * act
                    + index_heads * index_dim + index_heads * fp32),
        ]
        if owns_k:
            # The key comes from the compressor's latent, not from hidden: a BF16
            # (index_head_dim, head_dim) GEMM, then one launch for k_norm, RoPE, FP8
            # quantization and the paged store (attention.py:1288-1298;
            # common/ops/indexer_k_store.py). The GEMM runs over every token's latent
            # row; only the store keeps the group-boundary rows (attention.py:
            # 1365-1372), so only the store runs once per entry.
            nodes += [
                base_gemm("index_wk", index_dim, total_dim),
                store("index_k_norm_rope_store", index_dim * act, "index", ratio),
            ]
        nodes.append({
            # The scoring pass scans every compressed position of its KV source to
            # discover the top-k, so it carries the compression bound and no top-k
            # (sparse_attn_indexer.py:585-626). Its heads are replicated.
            "op": "Attention", "holds_engine_kv": False, "role": "block_index_scores",
            "kind": "sparse_mla",
            "n_q": index_heads, "n_kv": 1, "d_h": index_dim, "compress_ratio": ratio, "caches": [index_cache(ratio, owns_k)],
        })
        # The scores land as an FP32 row per query token, written over the scanned
        # positions only (clean_logits=False) and read back by the top-k
        # (sparse_attn_indexer.py:583-626, 726-785).
        nodes.append(context_work("index_logits_topk", per="query_token",
                                  bytes_per_entry=2 * fp32, tokens_per_entry=ratio))
        # Each prefill chunk gathers the request's whole key stream out of the cache
        # into a workspace, one 132 B key written per entry it reads
        # (sparse_attn_indexer.py:515-528).
        nodes.append(context_work("index_prefill_k_gather", per="request",
                                  bytes_per_entry=index_record, reads_cache="index",
                                  phase="prefill"))
        if i == candidate_source:
            # The candidate source scores blocks of candidate_block_size positions from
            # its logits row and keeps the top candidate_topk_blocks
            # (kernels/attention/dsa/candidate_blocks.py:20-58, 392-445).
            nodes.append(context_work("candidate_select", per="query_token",
                                      bytes_per_entry=fp32, tokens_per_entry=ratio))
            # It writes one FP32 score per candidate block across the logits row's
            # whole width, max_model_len / ratio in decode, and top-k reads them all
            # back (candidate_blocks.py:400-445; sparse_attn_indexer.py:748-756).
            nodes.append(context_work(
                "candidate_block_scores", per="query_token", bytes_per_entry=2 * fp32,
                tokens_per_entry=ratio * positive("candidate_block_size"),
                decode_extent="max_model_len"))
        elif candidate_source is not None and i > candidate_source:
            # Later indexers mask their rows to those blocks with -inf stores across the
            # row's whole width, which in decode is max_model_len
            # (candidate_blocks.py:114-145, 448-480; sparse_attn_indexer.py:726-765).
            nodes.append(context_work("candidate_mask", per="query_token",
                                      bytes_per_entry=fp32, tokens_per_entry=ratio,
                                      decode_extent="max_model_len"))
        return nodes

    def main_attention(ratio, owns_stream, *, read_window=None):
        # Every layer reads its own last sliding_window positions; a compressed layer
        # adds at most index_topk positions of its source's compressed stream
        # (nvidia/flashmla.py:181-246) and a ratio-0 layer passes no extra cache (:242).
        # compress_ratio states the stream the top-k positions come from, which its kv
        # cache must match; the read itself is window + index_topk positions
        # (https://github.com/inference-sim/blis-latency-kernel/issues/32).
        node = attention(
            cfg, model,
            kind="sparse_mla",
            latent_width=total_dim,
            window=read_window or window,
            compress_ratio=ratio or None,
            index_topk=topk if ratio else None,
        )
        node["caches"] = [window_cache()]
        if ratio:
            node["caches"].append(compressed_cache(ratio, owns_stream))
            if owns_stream and ratio > 1:
                node["caches"].append(ring_cache())
        return node

    def routed_experts(experts, top_k):
        quant = raw.get("quantization_config") or {}
        mapped = EXPERT_DTYPES.get(str(quant.get("expert_dtype")))
        if mapped is None:
            raise DeriveError(
                f"{model}: quantization_config.expert_dtype "
                f"{quant.get('expert_dtype')!r} is not one this deriver maps")
        # Mxfp4MoEMethod (deepseek_v41/quant_config.py:211-228); gate and up fused, so
        # the node's N is the inner width and the consumer prices three matrices.
        return {"op": "GroupedGEMM", "shared": False, "role": "experts",
                "n": positive("moe_ffn_size", concept=True), "k": hidden,
                "experts": experts, "top_k": top_k,
                "weight_dtype": mapped}

    def ffn(experts, top_k):
        shared = positive("num_shared_experts", concept=True)
        routed_node = routed_experts(experts, top_k)
        return [
            *mhc_boundary("ffn"),
            # The whole MoE runs on the residual stream, so on the rank's token shard
            # under V4.1's sequence parallelism.
            # The router is an unquantized GateLinear with FP32 logits
            # (deepseek_v4/nvidia/model.py:850-856; checkpoint BF16 [384, 5120]).
            *residual_stream(base_gemm("router", experts, hidden),
                           routed_node),
            # The shared expert is MXFP8, the routed ones MXFP4
            # (deepseek_v4/nvidia/model.py:900-914 under
            # deepseek_v41/quant_config.py:188-210), so it is its own node at the global
            # width rather than a field of the routed one. It is a dense MLP, a merged
            # gate/up column-parallel linear and a row-parallel down, TP-split normally
            # and whole on every rank over the token shard under V4.1's sequence
            # parallelism (`disable_tp=is_sequence_parallel`, :164, :173); expert
            # parallelism does not place it.
            *residual_stream(
                gemm("shared_gate_up", 2 * routed_node["n"] * shared, hidden),
                gemm("shared_down", hidden, routed_node["n"] * shared)),
            collective("All2All", "moe_dispatch_combine"),
            # V4.1 passes its own sequence-parallel flag to the MoE (nvidia/model.py:
            # 324-327), and FusedMoE then skips its final reduction
            # (fused_moe/runner/moe_runner.py:506-512); it never reads the engine-wide
            # use_sequence_parallel_moe.
            collective("AllReduce", "mlp_out"),
        ]

    routed = positive("num_experts", concept=True)
    routed_top_k = positive("top_k", concept=True)
    if routed_top_k > routed:
        raise DeriveError(f"{model}: top_k {routed_top_k} exceeds {routed} experts")

    def layer_nodes(i):
        ratio = ratios[i]
        if i == 0:
            nodes = broadcast_mhc(hidden, "hc_attn_fn_broadcast")
        elif i in engram_layers:
            nodes = engram_block(i)
        else:
            nodes = mhc_boundary("attn")
        nodes += projections_in()
        if i in kv_sources:
            nodes += compressor(ratio)
        if i in index_sources:
            nodes += indexer(i, ratio, owns_k=i in kv_sources)
        nodes.append(main_attention(ratio, i in kv_sources))
        if ratio:
            # Prefill dequantizes the whole compressed stream it reads into a BF16
            # workspace before the sparse kernel, once per request chunk: each record
            # read, 512 BF16 values written (nvidia/flashmla.py:305-315). Readers run it
            # too, over their source's stream.
            nodes.append(context_work("prefill_dequant_gather", per="request",
                                      bytes_per_entry=total_dim * act,
                                      reads_cache="compressed", phase="prefill"))
        nodes += projections_out()
        nodes += ffn(routed, routed_top_k)
        return nodes

    def kind_id(i):
        ratio = ratios[i]
        name = f"csa{ratio}" if ratio else "swa"
        # Both roles are named independently: a KV source need not index, and an id
        # that folded the two would give such a layer an indexing source's nodes.
        if i in kv_sources:
            name += "_kvsrc"
        if i in index_sources:
            name += "_idx"
        if i == candidate_source:
            name += "_cand"
        elif candidate_source is not None and i in index_sources and i > candidate_source:
            name += "_mask"
        if i in engram_layers:
            # Each engram layer gathers from its own table, of its own size.
            name += f"_engram{i}"
        if i == 0:
            name += "_first"
        return name + "_moe"

    kinds, built, sequence = [], {}, []
    for i in range(layers):
        kid = kind_id(i)
        sequence.append(kid)
        nodes = layer_nodes(i)
        if kid in built:
            # A layer that reuses a kind must build exactly its nodes; an id that misses
            # a per-layer difference would otherwise price this layer as the first one.
            if nodes != built[kid]:
                raise DeriveError(f"{model}: layer {i} shares kind {kid} with an earlier "
                                  f"layer but builds different work")
            continue
        built[kid] = nodes
        kinds.append({"id": kid, "nodes": nodes, "edges": chain(nodes)})

    vocab = positive("vocab_size", concept=True)
    embed = {"op": "Gather", "role": "embed_tokens", "rows": vocab,
             "row_bytes": hidden * act, "rows_per_token": 1,
             "out_bytes_per_token": hidden * act, "shard": "rows"}
    lm_head = base_gemm("lm_head", vocab, hidden)

    # The DSpark draft module (nvidia/dspark.py): num_nextn_predict_layers decoder layers
    # at ids num_hidden_layers + i, each sliding-window only, with mHC and an MoE of
    # dspark_n_routed_experts at dspark_num_experts_per_tok (nvidia/model.py:118-145), and
    # no engram (no engram_layout is passed, dspark.py:122-132). It drafts
    # dspark_block_size tokens in ONE pass over that many positions per request
    # (v1/worker/gpu/spec_decode/dspark/speculator.py:1-23, 250-268), and each draft
    # query reads its window plus its whole block, non-causally (sparse_swa.py:
    # 1253-1258).
    #
    # Before that pass the drafter projects the hidden states of the
    # dspark_target_layer_ids through main_proj and main_norm (dspark.py:100-108,
    # 159-164), and each draft layer derives its context KV from that through its own
    # fused_wqa_wkv, kv_norm and a fused RoPE + insert (dspark.py:166-197, 252-275), over
    # the target's scheduled tokens: the context stack.
    #
    # After the pass: mHC post, hc collapse, the final norm and the target's lm_head over
    # every block position (aliased, dspark.py:279-282, 341-347). Then the Markov head
    # once per draft position, in order, over one row per request: an embedding of the
    # previous token and a (vocab, markov_rank) BF16 projection (speculator.py:156-199;
    # model_executor/models/qwen3_dspark.py:48-94), on its full path because
    # dspark_draft_topk is unset and defaults to None (config/speculative.py:1503-1515).
    # The bias add and sampling over each vocab-wide row are not priced. The confidence
    # head is built but consulted only under adaptive verification
    # (speculator.py:106-113), which is off by default (config/speculative.py:552).
    draft_kinds = []
    if spec_layers:
        # main_proj's input is one hidden-wide state per target layer, so the ids are
        # checked as layers of this stack, not just counted.
        targets = layer_ids("dspark_target_layer_ids", 0, layers, nonempty=True)
        # The capture points. The draft config is the target's, with model_type set to
        # deepseek_v41 where the target's is (config/speculative.py:1439-1447@v0.32.0),
        # and for that model_type vLLM takes the ids as-is: V4.1 reads the stream
        # entering each named layer (eagle3_utils.py:112-122). Each captured state is the
        # mean over the hc_mult bf16 streams, (tokens, hidden) -- one hidden-width
        # activation, which is the schema's default width, so none is stated
        # (mhc_shifted_post_pre's aux, nvidia/ops/mhc.py:260-264; tilelang.py:313-323;
        # previous_post.mean(dim=1), nvidia/model.py:541-542; _collapse, :1153-1157).
        # V4.1's decoder does not relay aux states over pipeline stages (it sets no
        # supports_aux_hidden_states_over_pp, and its boundary carries none,
        # nvidia/model.py:1052-1055), so DSpark runs without PP.
        spec_type = "deepseek_v41" if raw.get("model_type") == "deepseek_v41" else "deepseek_v4"
        aux_layers = draft_aux_hidden_state_layers({**cfg, "model_type": spec_type}, model,
                                                   layers, states=len(targets))
        draft_experts = positive("dspark_n_routed_experts")
        draft_top_k = positive("dspark_num_experts_per_tok")
        if draft_top_k > draft_experts:
            raise DeriveError(f"{model}: dspark_num_experts_per_tok {draft_top_k} "
                              f"exceeds {draft_experts} draft experts")
        markov = positive("dspark_markov_rank")
    for d in range(spec_layers):
        nodes = []
        if d == 0:
            nodes += broadcast_mhc(hc_mult * hidden, "hc_attn_fn")
        else:
            nodes += mhc_boundary("attn")
        nodes += projections_in()
        nodes.append(main_attention(draft_ratios[d], False, read_window=window + block))
        nodes += projections_out()
        nodes += ffn(draft_experts, draft_top_k)
        draft_kinds.append({"id": f"dspark_{d}", "nodes": nodes, "edges": chain(nodes)})
    kinds += draft_kinds
    if spec_layers:
        context = [gemm("dspark_main_proj", hidden, hidden * len(targets)),
                   norm("dspark_main_norm")]
        for d in range(spec_layers):
            context += [
                {**gemm(f"dspark_context_fused_wqa_wkv_{d}", q_lora + total_dim,
                                hidden),
                 "aliases": f"dspark_{d}.fused_wqa_wkv"},
                traffic(f"dspark_context_kv_norm_{d}", 2 * total_dim * act),
                # It writes draft layer d's window cache, which a node of this kind
                # cannot name, so the record is stated in its traffic.
                traffic(f"dspark_context_kv_rope_insert_{d}", total_dim * act + record),
            ]
        kinds.append({"id": "dspark_context", "nodes": context, "edges": chain(context)})

    head = [*final_mhc(), *residual_stream(norm("final_norm")),
            # Under V4.1's own sequence parallelism, and without a drafter's hidden
            # buffer, the collapsed and normalized state is all-gathered before the head
            # (nvidia/model.py:986-990).
            collective("AllGather", "head_in"),
            # ParallelLMHead is built with no quant_config (nvidia/model.py:1338-1342;
            # checkpoint head.weight BF16), so it is not the global FP8.
            lm_head]

    extras: dict[str, Any] = {
        "global": {
            "architecture": raw["architectures"][0],
            # The checkpoint's 32 x 32 UE8M0 blocks are expanded to 1 x 32 at load
            # (modelopt.py:2200-2248), so every MXFP8 weight holds one byte per 32.
            "weight_scale": dict(DSV41_MXFP8_RESIDENT_SCALE),
            # vLLM derives max_model_len from max_position_embeddings and applies no
            # further factor for rope_type yarn (config/model.py:2471-2570); the
            # tokenizer's model_max_length takes part through a min()
            # (config/model.py:2496-2501), and at 1,048,576 at the pinned revision it
            # equals max_position_embeddings, so it does not lower it.
            "context_window": positive("max_position_embeddings"),
            # A stage hands the next the hc_mult-stream bundle at the activation dtype and
            # the (tokens, hc_mult) fp32 pre-mix the next stage's first layer collapses
            # with, and no separate residual (make_empty_intermediate_tensors,
            # nvidia/model.py:885-910@v0.32.0; the send, :1052-1055). Sequence parallelism
            # is off under PP (_use_sequence_parallel, :246-256), so every boundary moves
            # this much.
            "pipeline_boundary_bytes_per_token": bundle + hc_mult * fp32,
        },
        # BF16, not FP8: vLLM passes the quant config, but it returns no method for an
        # embedding (quantization/fp8.py:177-209), so the table falls back to
        # UnquantizedEmbeddingMethod (vocab_parallel_embedding.py:314-317). Each rank
        # looks up its vocabulary shard and the partials are all-reduced
        # (vocab_parallel_embedding.py:518-563), before sp_shard (nvidia/model.py:828,
        # 904).
        "embedding": [embed, collective("AllReduce", "embed_out")],
        "head": head,
        "base_capability_families": [9],
        "arch_overrides": [{
            # SM100 and SM103 run the MXFP8 BMM natively (mxfp8/deep_gemm.py:34-35), and
            # store the 528 B MXFP8 record with 512 B pages (attention.py:125-126,
            # 500-512); under nvfp4_ds_mla the compressed record is 288 B NVFP4
            # (:506-508), which mega attention resolves an unstated cache dtype to
            # (nvidia/flash_mla_mega_attn.py:193-197). The index record keeps 132 B and
            # takes 512 B pages (:1174-1176).
            "capability_family": 10,
            "nodes": [{"role": "wo_a", "weight_dtype": "fp8"}],
            "caches": [
                {"name": "swa", "bytes_per_entry": 528},
                {"name": "compressed", "bytes_per_entry": 528,
                 "bytes_by_cache_dtype": {"nvfp4_ds_mla": 288}},
            ],
        }],
    }
    if spec_layers:
        extras["speculator"] = {
            # vLLM v0.31.0 names this method "dspark" and rejects "mtp" for deepseek_v41
            # (config/speculative.py:1358-1369). Its default draft length is
            # dspark_block_size, not num_nextn_predict_layers, which counts draft LAYERS
            # (:1475-1482; nvidia/dspark.py:87-91).
            "method": "dspark",
            "num_spec_tokens": block,
            "drafting": "parallel_block",
            # The drafter's own VocabParallelEmbedding, whose weights are the target's
            # (dspark.py:93-98), looks up its block's tokens and all-reduces them across TP
            # before the stream is sharded (dspark.py:205-215;
            # vocab_parallel_embedding.py:560-563), so the reduction runs in both modes.
            "embedding": [{**embed, "role": "dspark_embed_tokens",
                           "aliases": "embedding.embed_tokens"},
                          collective("AllReduce", "dspark_embed_out")],
            "stack": {"pattern": [k["id"] for k in draft_kinds], "repeat": 1},
            "context_stack": {"pattern": ["dspark_context"], "repeat": 1},
            "head": [
                *final_mhc(),
                # Under its sequence parallelism the drafter all-gathers its collapsed
                # state (dspark.py:247-248).
                collective("AllGather", "dspark_head_in"),
                norm("dspark_final_norm"),
                {**gemm("dspark_lm_head", vocab, hidden),
                 "aliases": "head.lm_head"},
            ],
            "sequential_head": [
                {"op": "Gather", "role": "markov_w1", "rows": vocab,
                 "row_bytes": markov * act, "rows_per_token": 1,
                 "out_bytes_per_token": markov * act},
                base_gemm("markov_w2", vocab, markov),
            ],
            "aux_hidden_state_layers": aux_layers,
        }
    # With no draft layers there is no speculator to state: derive()'s fallback reads
    # the same num_nextn_predict_layers and emits none at zero.
    return kinds, compress(sequence), extras


# What a MiniMax-M3.1 checkpoint leaves out of its MXFP8 quantization: the embedding, the head,
# the vision tower and projectors, and each routed layer's router. vLLM turns the config's
# `ignored_layers` into the ModelOpt exclusion list (ModelOptMxFp8Config.from_config,
# model_executor/layers/quantization/modelopt.py:1286-1318@v0.34.0rc0), and a module whose prefix
# matches is built unquantized; the router is an fp32 GateLinear in any case
# (models/minimax_m3/nvidia/model.py:529-538). A list that names anything else puts a module of
# the stack at a width this handler does not place, so it is refused, not priced as MXFP8.
MINIMAX_M3_UNQUANTIZED = frozenset({"lm_head", "model.embed_tokens", "vision_tower",
                                    "multi_modal_projector", "patch_merge_mlp"})


# The MiniMax-M3 architectures, which share one handler.
MINIMAX_M3_ARCHS = frozenset({"MiniMaxM3SparseForConditionalGeneration",
                              "MiniMaxM3SparseForCausalLM"})


def minimax_m3_mixed_precision(cfg: dict[str, Any], raw: dict[str, Any],
                               model: str) -> dict[str, str] | None:
    """The widths of a MiniMax-M3 ModelOpt MIXED_PRECISION checkpoint, read from its
    `quantized_layers` map, or None for a checkpoint that is not one.

    ModelOptMixedPrecisionConfig takes each module's algorithm from `quantized_layers`
    (_resolve_quant_algo, quantization/modelopt.py:1717-1811@v0.32.0): a linear whose prefix is
    listed gets that algorithm's method, one that is not listed gets UnquantizedLinearMethod
    (:1851-1854), and a RoutedExperts module is found by the first listed key under its prefix
    (:1754-1767). A fused projection takes the algorithm of its shards (qkv_proj of q, k and v;
    gate_up_proj of gate and up; :1734-1752, :1769-1795). So a width is placed only when the
    map states the same algorithm for every module of a class on every layer that has it, and
    the map holds exactly the modules the config's layers build; anything else is refused:

      * `linear`  q/k/v/o on every layer, the index_q and index_k projections on every
                  block-sparse layer (fused into qkv_proj with q, k and v, which therefore
                  decide their algorithm: the map must agree on all five), the dense MLP's
                  gate/up/down where a layer is dense, the shared expert's where it is routed;
                  all MXFP8 (group size 32, a 1 x 32 block; E8M0 scale);
      * `routed`  every expert's w1, w2 and w3 on every routed layer; all NVFP4, group size 16.

    The router, the embedding, the head and the towers are not listed and so are built
    unquantized. Reading the exclusion list adds nothing for this algorithm, but the two files
    vLLM may read state it differently (config.json is read for `ignore`, hf_quant_config.json
    for `exclude_modules`; :320-406), so a listed module that either list would exclude is
    refused: the same checkpoint would then price two ways.

    Returns {"linear": "fp8", "routed": "nvfp4"}: the global width and the experts' width."""
    quant = raw_quant(cfg, model) or raw_quant(raw, model)
    if str(quant.get("quant_method", "")).lower() != "modelopt":
        return None
    if str(quant.get("quant_algo") or "").upper() != "MIXED_PRECISION":
        return None
    layers_map = quant.get("quantized_layers")
    if not isinstance(layers_map, dict) or not layers_map:
        raise DeriveError(f"{model}: quant_algo MIXED_PRECISION with no quantized_layers map; "
                          f"vLLM refuses it (modelopt.py:1654-1658@v0.32.0)")
    if quant.get("kv_cache_quant_algo") or quant.get("kv_cache_scheme"):
        raise DeriveError(f"{model}: a quantized KV cache is read by the engine and not by "
                          f"this handler")
    layers = int(require(cfg, "num_layers", model))
    sparse = (cfg.get("sparse_attention_config") or {}).get("sparse_attention_freq")
    moe_freq = cfg.get("moe_layer_freq")
    if not sparse or not moe_freq or len(sparse) != layers or len(moe_freq) != layers:
        raise DeriveError(f"{model}: the layer vectors that say which modules a layer builds "
                          f"are missing or not {layers} long")
    experts = int(require(cfg, "num_experts", model))
    shared = int(pick(cfg, "num_shared_experts") or 0)
    expected: dict[str, str] = {}
    for i in range(layers):
        pre = f"language_model.model.layers.{i}."
        for r in ("q_proj", "k_proj", "v_proj", "o_proj"):
            expected[pre + "self_attn." + r] = "linear"
        if sparse[i] == 1:
            for r in ("index_q_proj", "index_k_proj"):
                expected[pre + "self_attn." + r] = "linear"
        if moe_freq[i] == 0:
            for r in ("gate_proj", "up_proj", "down_proj"):
                expected[pre + "mlp." + r] = "linear"
            continue
        if shared:
            for r in ("gate_proj", "up_proj", "down_proj"):
                expected[pre + "block_sparse_moe.shared_experts." + r] = "linear"
        for e in range(experts):
            for w in ("w1", "w2", "w3"):
                expected[f"{pre}block_sparse_moe.experts.{e}.{w}"] = "routed"
    missing, extra = sorted(set(expected) - set(layers_map)), sorted(set(layers_map) - set(expected))
    if missing or extra:
        raise DeriveError(
            f"{model}: quantized_layers is not the modules this handler places: "
            f"{len(missing)} missing (e.g. {missing[:2]}), {len(extra)} unplaced "
            f"(e.g. {extra[:2]}); a layout that differs across layers or roles needs a node "
            f"per outcome, which no checkpoint states")
    want = {"linear": ("MXFP8", None), "routed": ("NVFP4", 16)}
    for name, kind in sorted(expected.items()):
        spec = layers_map[name]
        algo = str(spec.get("quant_algo", "")).upper() if isinstance(spec, dict) else ""
        group = spec.get("group_size") if isinstance(spec, dict) else None
        extra_keys = set(spec) - {"quant_algo", "group_size"} if isinstance(spec, dict) else {"?"}
        if (algo, group) != want[kind] or extra_keys:
            raise DeriveError(
                f"{model}: {name} is stored as {spec!r}; this handler places {want[kind][0]}"
                f"{' group ' + str(want[kind][1]) if want[kind][1] else ''} for a {kind} module "
                f"and nothing else, so a mixed role is refused rather than priced at one width")
    excluded = (modelopt_exclusions({"ignore": quant.get("ignore") or []})
                + modelopt_exclusions({"ignore": quant.get("exclude_modules") or []}))
    hit = [n for n in expected if modelopt_excluded(n, excluded)]
    if hit:
        raise DeriveError(f"{model}: the exclusion list names {len(hit)} listed modules (e.g. "
                          f"{hit[:2]}); the two files vLLM reads would place them differently")
    return {"linear": "fp8", "routed": "nvfp4"}


def minimax_m3_routed_width(raw: dict[str, Any], cfg: dict[str, Any], moe_freq: list[int],
                            model: str) -> str | None:
    """The routed experts' stored width in a MiniMax-M3 checkpoint, when it is not the MXFP8 of
    the rest: NVFP4 for `moe_quant_algo` NVFP4, else None.

    ModelOptMxFp8Config builds a RoutedExperts module as CompressedTensorsW4A4Nvfp4MoEMethod
    when moe_quant_algo is NVFP4 and the module is not excluded (:1352-1382), and raises unless
    the format is nvfp4-pack-quantized and group_size 16 (:1294-1306). Every other linear is
    MXFP8. A kv_cache_quant_algo is a statement the engine reads (:1301) and this handler
    does not."""
    mixed = minimax_m3_mixed_precision(cfg, raw, model)
    if mixed:
        return mixed["routed"]
    quant = raw_quant(cfg, model) or raw_quant(raw, model)
    algo = str(quant.get("moe_quant_algo") or "").upper()
    if not algo:
        return None
    if str(quant.get("quant_method", "")).lower() != "mxfp8":
        raise DeriveError(f"{model}: moe_quant_algo {algo} beside quant_method "
                          f"{quant.get('quant_method')!r}; vLLM reads it for mxfp8 only")
    if (algo != "NVFP4" or quant.get("moe_quant_format") != "nvfp4-pack-quantized"
            or quant.get("group_size") != 16):
        raise DeriveError(f"{model}: moe_quant_algo {quant.get('moe_quant_algo')!r}, "
                          f"moe_quant_format {quant.get('moe_quant_format')!r}, group_size "
                          f"{quant.get('group_size')!r}; vLLM accepts NVFP4, nvfp4-pack-quantized "
                          f"and 16 only")
    if quant.get("kv_cache_quant_algo"):
        raise DeriveError(f"{model}: kv_cache_quant_algo {quant['kv_cache_quant_algo']!r} is read "
                          f"by the engine and not by this handler")
    ignored = quant.get("ignored_layers")
    want = MINIMAX_M3_UNQUANTIZED | {
        f"language_model.model.layers.{i}.block_sparse_moe.gate"
        for i, f in enumerate(moe_freq) if f}
    if not isinstance(ignored, list) or set(ignored) != want or len(ignored) != len(want):
        extra = sorted(set(ignored or ()) - want)
        absent = sorted(want - set(ignored or ()))
        raise DeriveError(f"{model}: ignored_layers is not the embedding, head, towers and "
                          f"routers this handler places (unplaced {extra[:3]}, missing "
                          f"{absent[:3]}); a module outside them is at a width it does not state")
    return "nvfp4"


def handler_minimax_m3(cfg, raw, model):
    """MiniMax-M3: block-sparse attention with a learned indexer, over a MoE stack whose
    first three layers are dense.

    Layer kinds, ordered by the config's two per-layer vectors, which the engine reads
    separately: `sparse_attention_config.sparse_attention_freq` gives each layer's attention
    (layer_types) and `moe_layer_freq` its MLP (mlp_layer_types; transformers'
    MiniMaxM3VLTextConfig.__post_init__, read by models/minimax_m3/nvidia/model.py:196-203@
    v0.34.0rc0). MiniMax-M3 states the same vector twice: a dense prologue of full attention
    and a dense MLP, then sparse attention under routed experts. MiniMax-M3.1-Flash decouples
    them: its first three layers run the block-sparse attention under a dense MLP, which is a
    third kind. A full-attention layer under routed experts is a fourth that no checkpoint
    states, and is refused rather than priced.

    The attention kind is `swa`. What the schema's SWA means is a per-token read
    bounded by something other than context length, and M3's bound is
    `sparse_topk_blocks * sparse_block_size` tokens. The bound is the part a KV-byte
    cost model reads, and the arithmetic is the same for a contiguous window as for
    scattered blocks. What is NOT the same is which positions those are: SWA reads the
    most recent window, M3 reads blocks chosen per query. That does not change the bytes
    read, so it does not change this node; it shows up as the indexer below.

    The indexer is its own Attention node rather than a term folded into the main one.
    It has its own projections on the published weights -- index_q_proj [512, 6144] and
    index_k_proj [128, 6144], i.e. `sparse_num_index_heads` heads of `sparse_index_dim`
    for the query and one such head for the key -- so it maintains a second, narrow KV
    cache and scores every block to pick the top k. Its read is bounded by context, not
    by the top-k, which is why it cannot ride inside a node whose read is bounded.

    The dense layers' MLP width is `dense_intermediate_size`, not `intermediate_size`.
    Both are declared and they differ by 4x; the published weights settle which is which
    (`layers.0.mlp.gate_proj` is [12288, 6144] where a routed expert's w1 is
    [3072, 6144]).
    """
    hidden = int(require(cfg, "hidden_size", model))
    layers = int(require(cfg, "num_layers", model))

    sparse = cfg.get("sparse_attention_config")
    if not sparse:
        raise DeriveError(
            f"{model}: no sparse_attention_config. This family's attention read is "
            f"bounded by a block top-k, and pricing it as dense GQA would overstate "
            f"every sparse layer's KV read"
        )
    if sparse.get("use_sparse_attention") is not True:
        raise DeriveError(
            f"{model}: sparse_attention_config present but use_sparse_attention is "
            f"{sparse.get('use_sparse_attention')!r}; a declared-but-off bound is a "
            f"different model and this handler will not guess which"
        )

    attn_freq = sparse.get("sparse_attention_freq")
    moe_freq = cfg.get("moe_layer_freq")
    if not attn_freq or not moe_freq:
        raise DeriveError(
            f"{model}: needs both sparse_attention_freq and moe_layer_freq to order "
            f"its layer kinds"
        )
    pairs = (("sparse_attention_freq", attn_freq),
             ("moe_layer_freq", moe_freq))
    for name, vec in pairs:
        if len(vec) != layers:
            raise DeriveError(
                f"{model}: {name} has {len(vec)} entries for {layers} layers"
            )
        unknown = set(vec) - {0, 1}
        if unknown:
            raise DeriveError(
                f"{model}: {name} names {sorted(unknown)}, which this "
                f"handler cannot price; add the kind rather than defaulting it"
            )
    attn_freq, moe_freq = list(attn_freq), list(moe_freq)
    # The index value and output projections exist only where the engine builds them, and it
    # builds none on a sparse layer (MiniMaxM3SparseAttention, nvidia/model.py:846-860); the
    # vector that disables them is read nowhere else, so it must say the same as the one
    # that makes a layer sparse.
    disabled = sparse.get("sparse_disable_index_value")
    if disabled is not None and list(disabled) != attn_freq:
        raise DeriveError(
            f"{model}: sparse_disable_index_value differs from sparse_attention_freq; the "
            f"engine builds no index value projection on a sparse layer, and this handler "
            f"prices none"
        )
    if any(a == 0 and m == 1 for a, m in zip(attn_freq, moe_freq)):
        raise DeriveError(
            f"{model}: a layer with full attention under routed experts; no published "
            f"MiniMax-M3 checkpoint has one, and this handler names no kind for it"
        )

    # A stated dense-prologue length and the MLP vector state the same fact. Read by
    # literal name: only this family declares it, so it has no cross-dialect concept.
    first_dense = cfg.get("first_k_dense_replace")
    if first_dense is not None:
        expected = [0] * int(first_dense) + [1] * (layers - int(first_dense))
        if expected != moe_freq:
            raise DeriveError(
                f"{model}: first_k_dense_replace {first_dense} disagrees with the "
                f"per-layer vector; the two state one fact and this handler will not "
                f"choose between them"
            )
    routed_width = minimax_m3_routed_width(raw, cfg, moe_freq, model)
    # The shared expert and every linear are MXFP8, which the graph's global width states.
    global_width = weight_dtype(cfg, raw, model)
    if routed_width and int(cfg.get("shared_intermediate_size", cfg["intermediate_size"])) != int(
            cfg["intermediate_size"]):
        # The shared expert is built at intermediate_size (nvidia/model.py:545-551).
        raise DeriveError(f"{model}: shared_intermediate_size differs from intermediate_size; "
                          f"vLLM sizes the shared expert by the second")

    topk_blocks = int(require_key(sparse, "sparse_topk_blocks", model))
    block = int(require_key(sparse, "sparse_block_size", model))
    index_heads = int(require_key(sparse, "sparse_num_index_heads", model))
    index_dim = int(require_key(sparse, "sparse_index_dim", model))
    local = int(sparse.get("sparse_local_block") or 0)
    init = int(sparse.get("sparse_init_block") or 0)
    # Every block the kernel is guaranteed to read: the top-k plus the always-resident
    # local and initial blocks. Counted in tokens because that is what a KV read costs.
    bound = (topk_blocks + local + init) * block

    dense_attn = attention_block(cfg, model, hidden, raw=raw)
    dense_ffn = int(require_key(cfg, "dense_intermediate_size", model))
    dense_mlp = [
        norm("post_attn_norm"),
        gemm("mlp_gate_up", 2 * dense_ffn, hidden),
        gemm("mlp_down", hidden, dense_ffn),
        collective("AllReduce", "mlp_out"),
    ]
    dense_nodes = dense_attn + dense_mlp

    sparse_attn = attention_block(cfg, model, hidden, raw=raw, kind="swa", window=bound)
    # The indexer scores the whole context to choose blocks, so its read is bounded by
    # context rather than by the top-k. It is placed BEFORE the bounded attention node,
    # which is the order it runs in: its scores pick the blocks that node then reads.
    #
    # The indexer's keys are a cache of their own, resident beside the main K/V and
    # growing with context: MiniMaxM3IndexerCache registers a key-only MLAAttentionSpec
    # of one head of sparse_index_dim per token (models/minimax_m3/common/indexer.py:
    # 102-153 at v0.31.0). Its dtype is attention_config.indexer_kv_dtype, which resolves
    # "auto" to bf16 whatever --kv-cache-dtype says (nvidia/model.py:501-505;
    # config/attention.py:83-87, 146-150), so the record is index_dim BF16 values under
    # every cache dtype. Left unstated, a consumer infers no cache for this node and the
    # pool comes out 1.5x too large at TP8 (45,312 B a token in the server's own
    # "Available KV cache memory" over "GPU KV cache size", against 30,720 of main K/V).
    #
    # The main K/V is NOT bounded either: vLLM registers a FullAttentionSpec for it
    # (nvidia/model.py:559-567), so only its READ is bounded by the top-k. It is left
    # inferred, as a GQA cache whose heads split over TP, which a stated entry (one
    # whole-layer record, never divided by TP) cannot express.
    indexer = {
        "op": "Attention",
        "holds_engine_kv": False,
        "role": "block_index_scores",
        "kind": "gqa",
        "n_q": index_heads,
        "n_kv": 1,
        "d_h": index_dim,
        "caches": [{"name": "index", "kind": "index", "owned": True,
                    "bytes_per_entry": index_dim * DTYPE_WIDTHS["bf16"]}],
    }
    at = next(i for i, n in enumerate(sparse_attn) if n.get("op") == "Attention")
    sparse_front = sparse_attn[:at] + [
        gemm("index_qk_proj", index_heads * index_dim + index_dim, hidden),
        indexer,
    ] + sparse_attn[at:]
    # moe_block states the router: an fp32 GateLinear, replicated, whatever the checkpoint's
    # width (nvidia/model.py:232-239@v0.33.0), and every MiniMax-M3 header stores it F32
    # [128, 6144] (MiniMax-M3 and -MXFP8 too: 44,826,624 weights over 57 layers).
    sparse_nodes = sparse_front + [
        norm("post_attn_norm"),
        # The shared expert's linears are MXFP8 like every other linear, the global width.
        *moe_block(cfg, model, hidden, raw, family="MiniMaxM3SparseForCausalLM",
                   routed_width=routed_width),
        collective("All2All", "moe_dispatch_combine"),
        collective("AllReduce", "mlp_out"),
    ]
    sparse_dense_nodes = sparse_front + dense_mlp

    built = {
        (0, 0): ("dense", dense_nodes),
        (1, 1): ("sparse_attn_moe", sparse_nodes),
        (1, 0): ("sparse_attn_dense", sparse_dense_nodes),
    }
    sequence = [built[(a, m)][0] for a, m in zip(attn_freq, moe_freq)]
    kinds = [{"id": kid, "nodes": nodes, "edges": chain(nodes)}
             for kid, nodes in built.values() if kid in sequence]
    kinds.sort(key=lambda k: sequence.index(k["id"]))
    # The token embedding is a VocabParallelEmbedding (models/minimax_m3/nvidia/model.py:817-822@
    # v0.32.0): each rank looks up its vocabulary shard and the partial rows are all-reduced
    # (vocab_parallel_embedding.py:522-563). It is stored at the checkpoint's base width in every
    # variant, MXFP8 and mixed-precision ones included: the exclusion list names
    # `model.embed_tokens`, so no quantization method reaches it. The graph states it so that a
    # drafter that reads the target's table (an EAGLE3 head aliases `embedding.embed_tokens`)
    # names a node of this graph, and so that the lookup and its reduction are priced as the
    # engine runs them.
    vocab = int(require(cfg, "vocab_size", model))
    row = hidden * DTYPE_WIDTHS[base_dtype(cfg, raw, model)]
    extras = {"embedding": [
        {"op": "Gather", "role": "embed_tokens", "rows": vocab, "row_bytes": row,
         "rows_per_token": 1, "out_bytes_per_token": row, "shard": "rows"},
        collective("AllReduce", "embed_out")]}
    if routed_width:
        # The ignored_layers list names lm_head, so it is stored at the base width and not
        # at the MXFP8 of the rest (checkpoint BF16 [200064, 6144]).
        extras["head"] = [norm("final_norm"),
                          {**gemm("lm_head", vocab, hidden),
                           "weight_dtype": base_dtype(cfg, raw, model)}]
    return kinds, compress(sequence), extras


# The keys a MiniMax-M3.1 DSpark draft config states that the engine reads, and the ones it states
# that it does not (models/minimax_m3/common/dspark.py, model_executor/models/qwen3_dspark.py and
# qwen3_dflash.py, config/speculative.py:1219-1233 at v0.34.0rc0). The engine promotes text_config
# to the draft's config, copies quantization_config onto it, and sets dflash_config.causal to
# False when the file does not state it, so every layer attends non-causally.
MINIMAX_DSPARK_KEYS = frozenset({
    "dspark_block_size", "dspark_markov_rank", "dspark_markov_head_type",
    "dspark_aux_gemm_precision", "dspark_noise_token_id", "dspark_use_dense_ffn",
    "dspark_ffn_hidden_size", "dspark_target_layer_ids", "dspark_config",
    "dspark_hybrid_context_fusion"})
# Keys that, present, change the draft: a reduced draft vocabulary and its id map, the
# reduced-vocabulary top-k, a draft that carries its own embedding or head, a causal or
# sink-biased or value-scaled attention, an interleaved RoPE, a rewritten window, and the
# sources of the mask token that outrank dspark_noise_token_id.
MINIMAX_DSPARK_OVERRIDES = frozenset({
    "draft_vocab_size", "dspark_draft_topk", "has_own_lm_head", "is_causal", "is_neox_style",
    "add_swa_attention_sink_bias", "attention_bias", "use_aux_hidden_state", "eagle_config",
    "eagle_aux_hidden_state_layer_ids", "mask_token_id", "target_hidden_size", "logit_scale",
    "sample_from_anchor", "use_swa"})


def handler_minimax_dspark(cfg, raw, model):
    """MiniMax-M3.1-Flash's DSpark drafter (DSparkMiniMaxDraftModel, models/minimax_m3/common/
    dspark.py@v0.34.0rc0), shipped in the target's repository under dspark/ and named by a
    deployment as its speculative draft model.

    The graph is the drafter, and states itself as the speculator a kernel prices beside the
    target: five dense MiniMax-M3 layers (Gemma norms, per-head QK norm, partial RoPE, a
    SwiGLU-OAI MLP of dspark_ffn_hidden_size), each sliding-window attention over
    sliding_window tokens, that draft dspark_block_size tokens in ONE pass. Its attention is
    non-causal because the engine sets dflash_config.causal to False when the file does not
    state it (config/speculative.py:1226-1227), so each query reads its window plus the block.

    Before the pass, the context stack runs over the target's scheduled tokens: the fc
    projection of one captured state per target layer (a BF16 replicated linear, named in
    the exclusion list), the hidden norm, and one MXFP8 projection of every layer's K and V
    (_make_mxfp8_context_kv_proj, qwen3_dflash.py:456-478), whose rows the loader reads from the
    layers' own k_proj and v_proj a second time, so they are resident twice; then each layer's
    K norm, RoPE and cache insert. After the pass: the final norm and the target's lm_head,
    which the checkpoint does not ship (has_own_lm_head is not set); then the Markov head once
    per draft position (DSparkMarkovHead, qwen3_dspark.py:48-93), both of whose weights are
    BF16 and replicated.

    NOT PRICED, each small: the drafter's token lookup, which reads the target's table; the
    confidence head (proj [1, hidden + markov_rank] with a bias), consulted under adaptive
    verification alone; the Gemma norms' weight vectors. THE HEAD IS THE TARGET'S: the
    graph states one lm_head, as every graph must, and so counts its 200064 x 6144 BF16 matrix
    as resident in the drafter, where the engine shares the target's. The schema has no way
    to alias a node of another graph."""
    def whole(v, key):
        if isinstance(v, bool) or not isinstance(v, int):
            raise DeriveError(f"{model}: {key} is {v!r}, not a whole number")
        return v

    def positive(key):
        v = whole(require_key(cfg, key, model), key)
        if v < 1:
            raise DeriveError(f"{model}: {key} is {v}; this architecture needs at least 1")
        return v

    hidden = whole(require(cfg, "hidden_size", model), "hidden_size")
    layers = whole(require(cfg, "num_layers", model), "num_hidden_layers")
    nq = whole(require(cfg, "num_q_heads", model), "num_attention_heads")
    nkv = whole(require(cfg, "num_kv_heads", model), "num_key_value_heads")
    dh = head_dim(cfg, model)
    vocab = whole(require(cfg, "vocab_size", model), "vocab_size")
    window = positive("sliding_window")
    block = positive("dspark_block_size")
    markov = positive("dspark_markov_rank")
    ffn = positive("dspark_ffn_hidden_size")

    stated = sorted(k for k in cfg if k.startswith("dspark_"))
    unread = sorted(set(stated) - MINIMAX_DSPARK_KEYS)
    if unread:
        raise DeriveError(f"{model}: the config states {unread}, which the DSpark draft reads "
                          f"and this handler does not")
    overriding = sorted(k for k in MINIMAX_DSPARK_OVERRIDES if cfg.get(k) is not None)
    if overriding:
        raise DeriveError(f"{model}: the config states {overriding}, each of which changes the "
                          f"DSpark draft this handler prices")
    if cfg.get("dspark_use_dense_ffn") is not True:
        raise DeriveError(f"{model}: dspark_use_dense_ffn is not true; the engine builds a dense "
                          f"draft MLP only (dspark.py:286-287)")
    # Stated in a nested block as well as flat: the two must agree, since the engine reads one.
    nested = cfg.get("dspark_config") or {}
    for flat, inner in (("dspark_markov_rank", "markov_rank"),
                        ("dspark_markov_head_type", "markov_head_type"),
                        ("dspark_noise_token_id", "mask_token_id"),
                        ("dspark_hybrid_context_fusion", "hybrid_context_fusion"),
                        ("dspark_aux_gemm_precision", "aux_gemm_precision"),
                        ("dspark_use_dense_ffn", "use_dense_ffn"),
                        ("dspark_ffn_hidden_size", "ffn_hidden_size")):
        if inner in nested and nested[inner] != cfg.get(flat):
            raise DeriveError(f"{model}: dspark_config.{inner} {nested[inner]!r} and {flat} "
                              f"{cfg.get(flat)!r} differ")
    if cfg.get("dspark_markov_head_type") != "vanilla":
        raise DeriveError(f"{model}: dspark_markov_head_type {cfg.get('dspark_markov_head_type')!r}; "
                          f"the engine builds one Markov head, whose weights are w1 and w2")
    if cfg.get("dspark_hybrid_context_fusion") not in (False, None):
        raise DeriveError(f"{model}: dspark_hybrid_context_fusion is on; the engine reads no such "
                          f"key and this handler prices the plain fc projection")
    if cfg.get("dspark_aux_gemm_precision") not in ("bf16", None):
        raise DeriveError(f"{model}: dspark_aux_gemm_precision {cfg.get('dspark_aux_gemm_precision')!r}; "
                          f"the fc projection is a BF16 linear in the checkpoint")

    dflash = cfg.get("dflash_config")
    if not isinstance(dflash, dict):
        raise DeriveError(f"{model}: no dflash_config; the engine reads the capture layers, the "
                          f"mask token and the window from it")
    if dflash.get("causal") is not None or dflash.get("use_swa") or dflash.get("attention_sink_bias") \
            or dflash.get("attention_value_scale") is not None or "swa_window_size" in dflash:
        raise DeriveError(f"{model}: dflash_config states {sorted(dflash)}; this handler reads "
                          f"target_layer_ids, mask_token_id, block_size, layer_types, sliding_window "
                          f"and num_target_layers, and prices the non-causal window the engine "
                          f"defaults to")
    targets = dflash.get("target_layer_ids")
    if cfg.get("dspark_target_layer_ids") != targets:
        raise DeriveError(f"{model}: dspark_target_layer_ids and dflash_config.target_layer_ids "
                          f"differ; the engine reads the second")
    if dflash.get("mask_token_id") != cfg.get("dspark_noise_token_id") or \
            not 0 <= whole(cfg["dspark_noise_token_id"], "dspark_noise_token_id") < vocab:
        raise DeriveError(f"{model}: the mask token is not dspark_noise_token_id within the "
                          f"vocabulary")
    if dflash.get("block_size", block) != block or dflash.get("sliding_window", window) != window:
        raise DeriveError(f"{model}: dflash_config block_size or sliding_window differs from the "
                          f"top-level one")
    if dflash.get("num_hidden_layers", layers) != layers:
        raise DeriveError(f"{model}: dflash_config.num_hidden_layers differs from the config's")
    target_layers = whole(dflash.get("num_target_layers"), "dflash_config.num_target_layers")
    # The capture points the engine resolves: dflash_config.target_layer_ids plus one
    # (eagle3_utils.py:100-137), the state entering each next layer. The fc takes one hidden-wide
    # state per id (qwen3_dflash.py:111-119).
    aux_layers = draft_aux_hidden_state_layers(cfg, model, target_layers, states=len(targets))
    layer_types = cfg.get("layer_types")
    if layer_types is not None and (set(layer_types) != {"sliding_attention"}
                                    or len(layer_types) != layers):
        raise DeriveError(f"{model}: layer_types {sorted(set(layer_types))}; every draft layer "
                          f"is sliding-window attention here")
    if layer_types is None or dflash.get("layer_types", layer_types) != layer_types:
        raise DeriveError(f"{model}: layer_types missing or differing from dflash_config's; a "
                          f"layer without a type is full attention in the engine")
    base = base_dtype(cfg, raw, model)
    act = DTYPE_WIDTHS[base]
    fp32 = DTYPE_WIDTHS["fp32"]
    if raw_quant(cfg, model) or raw_quant(raw, model):
        quant = raw_quant(cfg, model) or raw_quant(raw, model)
        if str(quant.get("quant_method", "")).lower() != "mxfp8":
            raise DeriveError(f"{model}: quant_method {quant.get('quant_method')!r}; this handler "
                              f"places MXFP8 linears and the excluded fc, Markov head and "
                              f"confidence head")
        want = {"language_model.model.dspark.fc", "language_model.model.dspark.markov_head."
                "markov_w1", "language_model.model.dspark.markov_head.markov_w2",
                "language_model.model.dspark.confidence_head.proj"}
        ignored = set(quant.get("ignored_layers") or ())
        # The target's own exclusions are copied into the draft's list (the router gates of the
        # target's routed layers, the embedding and head, the towers); none names a draft module.
        named = {x for x in ignored if ".dspark." in x}
        if named != want:
            raise DeriveError(f"{model}: ignored_layers names the draft modules {sorted(named)}; "
                              f"this handler places exactly {sorted(want)} unquantized")
        gates = {x for x in ignored if ".dspark." not in x}
        if any(not (x in MINIMAX_M3_UNQUANTIZED or x.endswith(".block_sparse_moe.gate"))
               for x in gates):
            raise DeriveError(f"{model}: ignored_layers names a module this handler does not "
                              f"place")

    def traffic(role, nbytes):
        node = dict(norm(role), bytes_per_token=int(nbytes))
        return node


    def bf16_gemm(role, n, k):
        node = gemm(role, n, k)
        node["weight_dtype"] = base
        return node

    attention = {"op": "Attention", "holds_engine_kv": True, "kind": "swa", "n_q": nq,
                 "n_kv": nkv, "d_h": dh, "window": window + block}
    layer = [
        norm("input_norm"),
        gemm("qkv_proj", (nq + 2 * nkv) * dh, hidden),
        # The fused per-head QK norm, partial RoPE and cache insert over q, k and v.
        traffic("qk_norm_rope_insert", 2 * (nq + 2 * nkv) * dh * act),
        attention,
        gemm("o_proj", hidden, nq * dh),
        collective("AllReduce", "attn_out"),
        norm("post_attn_norm"),
        gemm("mlp_gate_up", 2 * ffn, hidden),
        gemm("mlp_down", hidden, ffn),
        collective("AllReduce", "mlp_out"),
    ]
    context = [
        bf16_gemm("dspark_fc", hidden, hidden * len(targets)),
        traffic("dspark_hidden_norm", 2 * hidden * act),
        gemm("dspark_context_kv", layers * 2 * nkv * dh, hidden),
    ]
    for d in range(layers):
        # The K norm, RoPE and the cache insert over the projected K and V.
        context.append(traffic(f"dspark_context_kv_insert_{d}", 2 * 2 * nkv * dh * act))
    kinds = [{"id": "dspark_layer", "nodes": layer, "edges": chain(layer)},
             {"id": "dspark_context", "nodes": context, "edges": chain(context)}]
    head = [traffic("final_norm", 2 * hidden * act),
            bf16_gemm("lm_head", vocab, hidden)]
    extras = {
        "global": {"architecture": raw["architectures"][0]},
        "head": head,
        "speculator": {
            "method": "dspark",
            "num_spec_tokens": block,
            "drafting": "parallel_block",
            # The checkpoint ships no lm_head, and the engine loads a head into the draft
            # only when the weights hold one (has_own_lm_head): the draft reads the target's.
            "shares_target_head": True,
            "stack": {"pattern": ["dspark_layer"], "repeat": layers},
            "context_stack": {"pattern": ["dspark_context"], "repeat": 1},
            "head": [traffic("dspark_final_norm", 2 * hidden * act),
                     {**gemm("dspark_lm_head", vocab, hidden),
                      "aliases": "head.lm_head"}],
            "sequential_head": [
                {"op": "Gather", "role": "markov_w1", "rows": vocab,
                 "row_bytes": markov * act, "rows_per_token": 1,
                 "out_bytes_per_token": markov * act},
                bf16_gemm("markov_w2", vocab, markov),
            ],
            "aux_hidden_state_layers": aux_layers,
        },
    }
    return kinds, {"pattern": ["dspark_layer"], "repeat": layers}, extras


# The checkpoint tensors each DeltaNet input projection loads, packed or as Qwen3.5 stores them.
GDN_IN_PROJ_SHARDS = {
    "recurrent_in_proj_qkvz": ("in_proj_qkvz", ("in_proj_qkv", "in_proj_z")),
    "recurrent_in_proj_ba": ("in_proj_ba", ("in_proj_b", "in_proj_a")),
}

# The module path, under the MTP layer prefix mtp.layers.{i}, that each draft node's role is
# built at (Qwen3_5MultiTokenPredictor, qwen3_5_mtp.py:122, 226-234). Used to ask a
# compressed-tensors `ignore` list whether it leaves a draft projection unquantized; mtp.fc is
# placed inline at its own name and the router is a GateLinear with no quant config, so neither
# is listed here.
QWEN3_5_MTP_MODULES = {
    "qkv_proj": "self_attn.qkv_proj",
    "o_proj": "self_attn.o_proj",
    "mlp_gate_up": "mlp.gate_up_proj",
    "mlp_down": "mlp.down_proj",
    "recurrent_in_proj_qkvz": "linear_attn.in_proj_qkvz",
    "recurrent_in_proj_ba": "linear_attn.in_proj_ba",
    "mixer_out": "linear_attn.out_proj",
    "experts": "mlp.experts",
    "shared_gate_up": "mlp.shared_expert.gate_up_proj",
    "shared_down": "mlp.shared_expert.down_proj",
}


def gdn_in_proj_unconverted(cfg: dict[str, Any], raw: dict[str, Any], model: str, role: str,
                            layers: list[int]) -> str | None:
    """The base width, where the checkpoint leaves a DeltaNet input projection unconverted
    on every DeltaNet layer; None where it converts it on every one.

    Qwen3.5-397B-A17B-FP8 names in_proj_b and in_proj_a (and conv1d) in modules_to_not_convert
    on all 45 DeltaNet layers and leaves in_proj_qkv and in_proj_z to the fp8 block format, so
    in_proj_ba stays bf16 beside an fp8 in_proj_qkvz. Qwen3.8-27B-INT4 does the same through a
    compressed-tensors `ignore` list, which names in_proj_b and in_proj_a on every Gated
    DeltaNet layer and leaves in_proj_qkv and in_proj_z to the int4 Linear group. vLLM skips a
    packed module whose shards are all listed and refuses one whose shards are listed in part
    (is_layer_skipped, model_executor/layers/quantization/utils/quant_utils.py:619-690@v0.33.0,
    which fp8.py:154-167 reads from modules_to_not_convert and compressed_tensors reads from
    `ignore`); a projection skipped on some layers and not others would need two nodes, and is
    refused too."""
    quant = raw.get("quantization_config") or cfg.get("quantization_config") or {}
    if not isinstance(quant, dict):
        return None
    method = str(quant.get("quant_method", "")).lower()
    if "fp8" in method:
        names = quant.get("modules_to_not_convert") or quant.get("ignored_layers") or []
    elif method == "compressed-tensors":
        names = quant.get("ignore") or []
    else:
        return None
    packed, shards = GDN_IN_PROJ_SHARDS[role]

    def listed(i, tensor):
        tail = f"layers.{i}.linear_attn.{tensor}"
        return any(n == tail or n.endswith("." + tail) for n in names)

    skipped = set()
    for i in layers:
        if listed(i, packed):
            skipped.add(True)
            continue
        hit = {listed(i, t) for t in shards}
        if len(hit) > 1:
            raise DeriveError(f"{model}: layer {i} leaves part of linear_attn.{packed} "
                              f"unconverted ({shards}); vLLM refuses a packed module whose "
                              f"shards differ in precision")
        skipped |= hit
    if len(skipped) > 1:
        raise DeriveError(f"{model}: linear_attn.{packed} is fp8 on some DeltaNet layers and "
                          f"unconverted on others; one node cannot price both")
    return base_dtype(cfg, raw, model) if skipped == {True} else None


def handler_qwen3_5_moe(cfg, raw, model):
    """Qwen3.5-MoE, priced by _handler_qwen3_5 with a routed expert MLP on every layer."""
    return _handler_qwen3_5(cfg, raw, model, dense=False)


def handler_qwen3_5_dense(cfg, raw, model):
    """The dense Qwen3.5 (Qwen3_5ForConditionalGeneration, Qwen3.8-27B): the same Gated DeltaNet
    and full-attention layers as the MoE, with a dense gate/up/down MLP on every layer
    (Qwen3_5DecoderLayer builds a Qwen3NextMLP when the config declares no experts,
    qwen3_5.py:173-182@v0.33.0). A config that declares experts is the MoE class and is refused here."""
    if cfg.get("num_experts") or cfg.get("num_local_experts"):
        raise DeriveError(f"{model}: a dense Qwen3.5 declares no experts")
    return _handler_qwen3_5(cfg, raw, model, dense=True)


def _handler_qwen3_5(cfg, raw, model, dense):
    """Qwen3.5: a Gated DeltaNet linear-attention layer on most layers, full attention
    on every fourth, and a routed expert MLP with a shared expert on all of them.

    The full-attention positions come from the declared layer_types vector rather than
    from full_attention_interval. Both are present and they agree, but the vector is the
    ground truth: an interval is a generator for the common case and the vector is what the
    model was built with, so a variant that broke the period would still be priced right.

    The GDN state shape follows vLLM's own calculator
    (`MambaStateShapeCalculator.gated_delta_net_state_shape`): a convolutional state of
    width `2*k_heads*k_dim + v_heads*v_dim` over `conv_kernel - 1` positions, and a
    temporal state of `v_heads * v_dim * k_dim`. The graph records the temporal state's
    per-head geometry, which is what a cost model reads; the convolution's width rides in
    intermediate_size.
    """
    hidden = int(require(cfg, "hidden_size", model))
    layers = int(require(cfg, "num_layers", model))

    types = cfg.get("layer_types")
    if not types:
        raise DeriveError(
            f"{model}: no layer_types vector. This family mixes linear and full attention "
            f"per layer, and full_attention_interval alone would be a guess at which"
        )
    if len(types) != layers:
        raise DeriveError(
            f"{model}: layer_types has {len(types)} entries for {layers} layers"
        )
    unknown = set(types) - {"linear_attention", "full_attention"}
    if unknown:
        raise DeriveError(
            f"{model}: layer_types names {sorted(unknown)}, which this handler cannot "
            f"price; add the kind rather than defaulting it"
        )

    # The vector and the stated interval must agree. They are two statements of the same
    # fact, and a config where they disagree is one this handler should not guess at.
    interval = int(cfg.get("full_attention_interval") or 0)
    if interval:
        expected = ["full_attention" if (i + 1) % interval == 0 else "linear_attention"
                    for i in range(layers)]
        if expected != list(types):
            raise DeriveError(
                f"{model}: layer_types disagrees with full_attention_interval "
                f"{interval}; the two state the same fact and this handler will not "
                f"choose between them"
            )

    k_heads = int(require_key(cfg, "linear_num_key_heads", model))
    v_heads = int(require_key(cfg, "linear_num_value_heads", model))
    k_dim = int(require_key(cfg, "linear_key_head_dim", model))
    v_dim = int(require_key(cfg, "linear_value_head_dim", model))
    conv = int(require_key(cfg, "linear_conv_kernel_dim", model))

    def with_moe(mixer):
        n = list(mixer)
        if dense:
            n += [norm("post_attn_norm"), *dense_mlp(cfg, model, hidden),
                  collective("AllReduce", "mlp_out")]
            return n
        n += [norm("post_attn_norm"),
              *moe_block(cfg, model, hidden, raw, family="Qwen3_5MoeForConditionalGeneration"),
              collective("All2All", "moe_dispatch_combine"),
              collective("AllReduce", "mlp_out")]
        return n

    # The input projections, as vLLM v0.33.0 builds them for this layout
    # (QwenGatedDeltaNetAttention with gqa_interleaved_layout=False, qwen3_5.py:150-155):
    # in_proj_qkvz is a MergedColumnParallelLinear of [key_dim, key_dim, value_dim, value_dim]
    # over hidden, and in_proj_ba one of [num_v_heads] * 2 (qwen_gdn_linear_attn.py:803-851),
    # both called on the layer input before the convolution and the delta rule (forward_cuda,
    # :1134-1148). Both split their output across ranks (column), except that on CUDA vLLM
    # replicates in_proj_ba under an AWQ, GPTQ or INC config, whose Marlin kernel needs 64
    # output columns a rank (maybe_disable_tp, :853-871; the configs a checkpoint's
    # quant_method selects, auto_awq.py:263-286, auto_gptq.py:214-233, inc/inc.py:361-368).
    # The depthwise conv1d (conv_dim x conv_kernel, :596-602) is not a GEMM and stays with the
    # RecurrentUpdate node, as A_log and dt_bias do.
    key_dim, value_dim = k_heads * k_dim, v_heads * v_dim
    quant = raw.get("quantization_config") or {}
    method = str(quant.get("quant_method", "")).lower()
    in_proj = [
        dict(gemm("recurrent_in_proj_qkvz", 2 * key_dim + 2 * value_dim, hidden)),
        gemm("recurrent_in_proj_ba", 2 * v_heads, hidden),
    ]
    gdn_layers = [i for i, t in enumerate(types) if t == "linear_attention"]
    for node in in_proj:
        kept = gdn_in_proj_unconverted(cfg, raw, model, node["role"], gdn_layers)
        if kept:
            node["weight_dtype"] = kept

    gdn_mixer = [
        norm("input_norm"),
        *in_proj,
        {
            "op": "RecurrentUpdate",
            "recurrent_kind": "gdn",
            "n_heads": v_heads,
            "state_size": k_dim,
            "conv_kernel": conv,
            # The convolution's width, which is what the conv state spans.
            "intermediate_size": 2 * k_heads * k_dim + v_heads * v_dim,
            "state_dtype": DTYPES.get(
                str(cfg.get("mamba_ssm_dtype", "float32")).lower(), "fp32"),
        },
        gemm("mixer_out", hidden, v_heads * v_dim),
        collective("AllReduce", "mixer_out"),
    ]
    gdn = with_moe(gdn_mixer)
    full = with_moe(attention_block(cfg, model, hidden, raw=raw))
    gdn_id, attn_id = ("gdn_dense", "attn_dense") if dense else ("gdn_moe", "attn_moe")
    kinds = [
        {"id": gdn_id, "nodes": gdn, "edges": chain(gdn)},
        {"id": attn_id, "nodes": full, "edges": chain(full)},
    ]
    sequence = [attn_id if t == "full_attention" else gdn_id for t in types]
    stack = compress(sequence)
    # The MTP module (Qwen3_5MultiTokenPredictor, model_executor/models/qwen3_5_mtp.py:64-148
    # @3b3ffc97) runs, once a draft token, an input stage before its full-attention MoE layer:
    # pre_fc_norm_embedding over the token embedding, pre_fc_norm_hidden over the previous
    # hidden state, and fc, a ColumnParallelLinear(2 x hidden -> hidden, gather_output) over the
    # two concatenated, whose gather is an all-gather of its output. fc is BF16 in every committed
    # checkpoint: the FP8 one names mtp.fc in modules_to_not_convert, the bf16 ones are
    # unquantized, and vLLM forces it unquantized under ModelOpt FP4 whatever the list says
    # (:87-95). So the draft kind is declared, with that stage, rather than mirrored from attn_moe;
    # under ModelOpt it is also placed at its own module names, since the list can leave it at
    # another width than the decoder's (Qwen3.5-NVFP4 excludes mtp.layers.0* whole).
    mtp = int(pick(cfg, "num_spec_tokens") or 0)
    draft_id = DENSE_DRAFT_KIND_ID if dense else DRAFT_KIND_ID
    if mtp:
        lead = [norm("mtp_pre_fc_norm_embedding"), norm("mtp_pre_fc_norm_hidden"),
                dict(gemm("mtp_fc", hidden, 2 * hidden), weight_dtype=base_dtype(cfg, raw, model)),
                collective("AllGather", "mtp_fc_out")]
        draft = lead + [dict(n) for n in full]
        # A compressed-tensors `ignore` list that names the whole MTP module leaves every
        # draft linear unquantized, not only fc: Qwen3.8-27B-INT4 names `re:^mtp.*`, so every
        # projection the draft copies from the decoder is BF16 in memory beside the int4
        # decoder. Each draft node is asked at the module name vLLM builds it under
        # (mtp.layers.0.<path>); a role the list leaves quantized keeps the decoder's width.
        quant = raw.get("quantization_config") or {}
        if str(quant.get("quant_method", "")).lower() == "compressed-tensors":
            base = base_dtype(cfg, raw, model)
            for node in draft:
                if node.get("op") not in ("GEMM", "GroupedGEMM") or "weight_dtype" in node:
                    continue
                path = QWEN3_5_MTP_MODULES.get(node.get("role"))
                if path and ct_ignores(quant, "mtp.layers.0." + path, model):
                    node["weight_dtype"] = base
        kinds.append({"id": draft_id, "nodes": draft, "edges": chain(draft)})
    quant = raw.get("quantization_config") or {}
    if str(quant.get("quant_method", "")).lower() not in MODELOPT_METHODS:
        return kinds, stack
    kinds = modelopt_place_widths(kinds, stack, raw, model,
                                  draft=(draft_id, list(range(mtp))) if mtp else None)
    return kinds, stack


def handler_qwen4_exp(cfg, raw, model):
    """Qwen3.8-Flash-Next (Qwen4ExpForConditionalGeneration), as vLLM v0.33.0 builds it
    (vllm/models/qwen4_exp/nvidia/model.py).

    Every layer is a GatedResidual (hyper-connection) around its mixer and around its MoE
    (nvidia/model.py:263-279, nvidia/hyperconnection.py): a grouped norm over the hc_count
    streams, a low-rank down projection, an inject projection to hc_count, an up projection back
    to the streams, and a combine. The mixer is Gated DeltaNet on three layers in four and QSA
    (sparse GQA with an indexer) on the fourth. Layer ple_layer_ids[0] - 1 also runs the
    per-layer embedding branch (model.py:210, ple_layer.py). The MoE is Qwen3Next's sparse block
    with a shared expert and its gate. The MTP module is one QSA layer behind an embedding mix.

    The graph states the checkpoint's tensors. Which of them vLLM packs (the down and inject
    projections into one launch, Q, K, V and the indexer into one) is lowering, and the engine's.
    Hyper-connection work on the residual is Elementwise traffic with its bytes stated, like
    the mHC nodes of the DeepSeek handlers.
    """
    hidden = int(require(cfg, "hidden_size", model))
    layers = int(require(cfg, "num_layers", model))
    types = cfg.get("layer_types")
    if not types or len(types) != layers:
        raise DeriveError(f"{model}: layer_types must state one entry for each of {layers} layers")
    unknown = set(types) - {"linear_attention", "full_attention"}
    if unknown:
        raise DeriveError(f"{model}: layer_types names {sorted(unknown)}, which this handler cannot price")
    hc = int(require_key(cfg, "hc_count", model))
    lowrank = int(require_key(cfg, "hc_lowrank", model))
    act = DTYPE_WIDTHS[base_dtype(cfg, raw, model)]
    base = base_dtype(cfg, raw, model)
    quant = raw.get("quantization_config") or raw_quant(cfg, model)
    fp8 = "fp8" in str(quant.get("quant_method", "")).lower()

    nq = int(require(cfg, "num_q_heads", model))
    nkv = int(require(cfg, "num_kv_heads", model))
    head = int(require(cfg, "head_dim", model))
    topk = int(require_key(cfg, "indexer_budget", model))
    ratio = int(require_key(cfg, "indexer_compress_ratio", model))
    i_heads = int(require_key(cfg, "indexer_n_heads", model))
    i_kv = int(require_key(cfg, "indexer_kv_heads", model))
    i_dim = int(require_key(cfg, "indexer_head_dim", model))
    k_heads = int(require_key(cfg, "linear_num_key_heads", model))
    v_heads = int(require_key(cfg, "linear_num_value_heads", model))
    k_dim = int(require_key(cfg, "linear_key_head_dim", model))
    v_dim = int(require_key(cfg, "linear_value_head_dim", model))
    conv = int(require_key(cfg, "linear_conv_kernel_dim", model))
    mtp = int(pick(cfg, "num_spec_tokens") or 0)
    if cfg.get("output_gate_type") != "sigmoid":
        raise DeriveError(f"{model}: output_gate_type {cfg.get('output_gate_type')!r}; the Q projection's "
                          f"gate rows are priced for the sigmoid gate only")
    streams = hc * hidden

    def replicated(node):
        # The hyper-connection projections are ReplicatedLinear / disable_tp. Whether the
        # engine runs them on a token shard under its sequence parallelism is its lowering.
        return dict(node)

    def traffic(role, nbytes):
        return replicated(dict(norm(role), bytes_per_token=int(nbytes)))

    def hc_mix(tag):
        return [
            traffic(f"{tag}_hc_norm_mix", (streams + hidden) * act),
            replicated(gemm(f"{tag}_hc_down", lowrank, streams)),
            replicated(gemm(f"{tag}_hc_inject", hc, streams)),
            replicated(gemm(f"{tag}_hc_up", streams, lowrank)),
        ]

    def hc_combine(tag):
        return [traffic(f"{tag}_hc_combine", (2 * streams + hidden) * act)]

    def mixer_out(role, n, k):
        # Under the engine's hyper-connection sequence parallelism the mixer's reduction is a
        # reduce-scatter and its input an all-gather (model.py:323, 336), not an all-reduce.
        return [gemm(role, n, k),
                collective("AllReduce", role),
                collective("ReduceScatter", role)]

    key_dim, value_dim = k_heads * k_dim, v_heads * v_dim
    # The input projections are the Qwen3.5 handler's (QwenGatedDeltaNetAttention, the same class):
    # in_proj_ba is replicated under the quantization methods that need 64 output columns a rank,
    # and an fp8 checkpoint that leaves a projection unconverted states its base width.
    in_proj = [dict(gemm("recurrent_in_proj_qkvz", 2 * key_dim + 2 * value_dim, hidden)),
               gemm("recurrent_in_proj_ba", 2 * v_heads, hidden)]
    gdn_layers = [i for i, t in enumerate(types) if t == "linear_attention"]
    for node in in_proj:
        kept = gdn_in_proj_unconverted(cfg, raw, model, node["role"], gdn_layers)
        if kept:
            node["weight_dtype"] = kept
    gdn = [
        *in_proj,
        {"op": "RecurrentUpdate", "recurrent_kind": "gdn", "n_heads": v_heads, "state_size": k_dim,
         "conv_kernel": conv, "intermediate_size": 2 * key_dim + value_dim,
         "state_dtype": DTYPES.get(str(cfg.get("mamba_ssm_dtype", "float32")).lower(), "fp32")},
        *mixer_out("mixer_out", hidden, value_dim),
    ]

    # QSA: Q with its output gate, K, V (Qwen4ExpQSAQKVIndexerLinear packs them with the
    # indexer's, qsa.py:67-135), the indexer's Q/K projection (replicated), the indexer's
    # scorer over its compressed key cache, and sparse attention over the selected tokens.
    kv_entry = 2 * nkv * head * act
    ring_rows = -(-(ratio + mtp) // ratio) * ratio
    ring_entry = (-(-i_dim // 4) * 4 + 3 * 4) * 2       # bf16 key + exact int64 mrope positions
    qsa = [
        dict(gemm("qkv_proj", (2 * nq + 2 * nkv) * head, hidden)),
        dict(gemm("indexer_qk_proj", (i_heads + i_kv) * i_dim, hidden)),
        dict(norm("qk_norm_rope"), bytes_per_token=2 * (nq + nkv) * head * act),
        {"op": "Attention", "role": "block_index_scores", "holds_engine_kv": False, "kind": "sparse_gqa",
         "n_q": i_heads, "n_kv": i_kv, "d_h": i_dim, "compress_ratio": ratio,
         "caches": [
             {"name": "index", "kind": "index", "owned": True, "bytes_per_entry": i_dim * act,
              "tokens_per_entry": ratio},
             {"name": "key_ring", "kind": "state", "owned": True, "bytes_per_entry": ring_entry,
              "entries": ring_rows},
         ]},
        {"op": "Attention", "holds_engine_kv": True, "kind": "sparse_gqa", "n_q": nq, "n_kv": nkv,
         "d_h": head, "index_topk": topk,
         "caches": [{"name": "kv", "kind": "kv", "owned": True, "bytes_per_entry": kv_entry,
                     "bytes_by_cache_dtype": {"fp8": kv_entry // 2, "fp8_e4m3": kv_entry // 2}}]},
        *mixer_out("o_proj", hidden, nq * head),
    ]

    # The per-layer embedding branch (ple_layer.py:81-224): an n-gram embedding whose table sits
    # in pinned host memory by default (config/engram.py: cpu_offload True), a projection of its
    # output to the streams and the hidden size, grouped norms, and a dilated depthwise
    # convolution with per-request state.
    ple_ids = [int(i) - 1 for i in cfg.get("ple_layer_ids") or []]
    ple_nodes: list[dict[str, Any]] = []
    if ple_ids:
        if len(ple_ids) != 1:
            raise DeriveError(f"{model}: {len(ple_ids)} per-layer embedding layers; this handler "
                              f"prices one")
        shards = int(require_key(cfg, "split_ngram_parts", model))
        dilation = int(require_key(cfg, "ngram_size", model))
        embed_dim = int(require_key(cfg, "ple_embed_dim", model))
        ple_conv = int(require_key(cfg, "ple_conv_kernel_size", model))
        rows_per_shard, row_width, stored = ngram_shard_shape(model, ple_ids[0], shards)
        ngram_heads = embed_dim // row_width
        ple_nodes = [
            {"op": "Gather", "role": "ple_ngram_embedding", "rows": shards * rows_per_shard,
             "row_bytes": row_width * stored, "rows_per_token": ngram_heads,
             "out_bytes_per_token": ngram_heads * row_width * act, "residency": "host",
             "residency_control": "engram_cpu_offload"},
            replicated(gemm("ple_kv_proj", streams + hidden, embed_dim)),
            traffic("ple_norms", 3 * streams * act * 2),
            {"op": "RecurrentUpdate", "recurrent_kind": "short_conv", "role": "ple_conv",
             "conv_kernel": ple_conv, "conv_dilation": dilation, "intermediate_size": streams,
             "state_dtype": base},
            traffic("ple_conv_io", 2 * streams * act * 2),
            traffic("ple_inject", 3 * streams * act),
        ]

    def moe():
        return [*moe_block(cfg, model, hidden, raw, family="Qwen4ExpForConditionalGeneration",
                           shared_width=base if fp8 else None),
                collective("All2All", "moe_dispatch_combine")]

    def layer(mixer, extra=()):
        nodes = [*extra, *hc_mix("attn"), collective("AllGather", "attn_in"),
                 *mixer, *hc_combine("attn"), *hc_mix("mlp"),
                 collective("AllGather", "mlp_in"), *moe(),
                 collective("AllReduce", "mlp_out"),
                 collective("ReduceScatter", "mlp_out"), *hc_combine("mlp")]
        return nodes

    kinds_nodes = {"gdn_moe": layer(gdn), "attn_moe": layer(qsa)}
    sequence = []
    for i, t in enumerate(types):
        if i in ple_ids:
            if t != "linear_attention":
                raise DeriveError(f"{model}: the per-layer embedding layer {i} is {t}; this handler "
                                  f"prices it on a Gated DeltaNet layer")
            kinds_nodes["gdn_moe_ple"] = layer(gdn, extra=ple_nodes)
            sequence.append("gdn_moe_ple")
        else:
            sequence.append("attn_moe" if t == "full_attention" else "gdn_moe")
    final_hc = [traffic("final_hc_norm_mix", (streams + hidden) * act),
                replicated(gemm("final_hc_down", lowrank, streams)),
                replicated(gemm("final_hc_up", streams, lowrank))]
    if mtp:
        # The MTP module (nvidia/mtp.py:172-380): the embedding and the hidden state are normed and
        # projected (fc_hidden is shared across the hc streams), then one QSA layer and a final mix.
        draft = [traffic("mtp_pre_fc_norm", (hidden + streams) * act),
                 gemm("mtp_fc_embedding", hidden, hidden), gemm("mtp_fc_hidden", hidden, hidden),
                 *layer(qsa), *[dict(n, role="mtp_" + n["role"]) for n in final_hc]]
        kinds_nodes[DRAFT_KIND_ID] = draft
    if fp8:
        # Only the routed experts are fp8 in the checkpoint (modules_to_not_convert names the
        # rest), so every other linear is stored at the base width.
        for nodes in kinds_nodes.values():
            for n in nodes:
                if n["op"] == "GEMM":
                    n.setdefault("weight_dtype", base)
        for n in final_hc:
            if n["op"] == "GEMM":
                n.setdefault("weight_dtype", base)
    kinds = [{"id": k, "nodes": v, "edges": chain(v)} for k, v in kinds_nodes.items()]
    stack = compress(sequence)
    if str(quant.get("quant_method", "")).lower() in MODELOPT_METHODS:
        # A ModelOpt checkpoint: each node's width from the quantization map (the experts at NVFP4
        # on the decoder layers and FP8 on the MTP layer; the rest unquantized).
        kinds = modelopt_place_widths(kinds, stack, raw, model,
                                      draft=(DRAFT_KIND_ID, list(range(mtp))) if mtp else None)
    lm_head = gemm("lm_head", int(require(cfg, "vocab_size", model)), hidden)
    if fp8:
        lm_head["weight_dtype"] = base
    extras = {"head": [*final_hc, norm("final_norm"), lm_head]}
    return kinds, stack, extras


def ngram_shard_shape(model: str, layer: int, shards: int) -> tuple[int, int, int]:
    """Rows, width and stored bytes per element of one shard of the per-layer n-gram embedding,
    from the checkpoint's header (an FP8 checkpoint stores the table at one byte).

    The table is split into split_ngram_parts shards of equal shape; the row count is a padded
    prime-modulus figure vLLM computes at load, so it is read from the tensor, not derived."""
    if _HEADERS is None:
        raise DeriveError(f"{model}: the n-gram embedding's row count is in the shard headers, "
                          f"and none were supplied")
    name = f"model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_0.weight"
    t = _HEADERS.get(name)
    if t is None or len(t.get("shape", [])) != 2:
        raise DeriveError(f"{model}: no header for {name}")
    last = f"model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{shards - 1}.weight"
    if _HEADERS.get(last, {}).get("shape") != t["shape"]:
        raise DeriveError(f"{model}: the n-gram embedding has fewer than {shards} equal shards")
    stored = {"BF16": 2, "F16": 2, "F8_E4M3": 1}.get(str(t.get("dtype")))
    if stored is None:
        raise DeriveError(f"{model}: the n-gram embedding is stored as {t.get('dtype')}, which has no recorded width")
    return int(t["shape"][0]), int(t["shape"][1]), stored


def unscaled_context_window(cfg: dict[str, Any], raw: dict[str, Any], model: str) -> dict[str, Any]:
    """The `global.context_window` of a model whose config scales no RoPE.

    vLLM derives max_model_len from max_position_embeddings (config/model.py
    _get_and_verify_max_len); a config that scales its RoPE would shorten or lengthen it, so
    this refuses one (the top-level and the text config are both read, as vLLM reads the
    rope parameters of either). Used by the families none of whose committed configs scales
    its RoPE."""
    for where in (raw, raw.get("text_config") or {}):
        if where.get("rope_scaling") or where.get("rope_parameters"):
            raise DeriveError(f"{model}: the config scales its RoPE, so max_model_len is not "
                              f"max_position_embeddings")
    positions = require_key(cfg, "max_position_embeddings", model)
    if isinstance(positions, bool) or int(positions) != positions or positions < 1:
        raise DeriveError(f"{model}: max_position_embeddings is {positions!r}, not a positive "
                          f"whole number")
    return {"global": {"context_window": int(positions)}}


# NemotronH's layer characters (hybrid_override_pattern, mtp_hybrid_override_pattern): M
# state-space, * attention, - MLP, E MoE.
NEMOTRON_H_CHARS = {"M": "mamba", "*": "attention", "-": "mlp", "E": "moe"}


def nemotron_h_vector(vector: Any, model: str, what: str) -> list[str]:
    """A NemotronH layer vector as kind names, from either spelling: the list form
    (layers_block_type, mtp_layers_block_type) or the character form."""
    if isinstance(vector, str):
        try:
            return [NEMOTRON_H_CHARS[c] for c in vector]
        except KeyError as exc:
            raise DeriveError(f"{model}: unknown layer character {exc} in {what}") from exc
    return list(vector)


def handler_nemotron_h(cfg, raw, model):
    """NemotronH: a declared per-layer vector over state-space, MoE and attention
    layers, with no repeating unit and -- on one variant -- no stated layer count.

    Depth is the vector's length. The MoE entries are MLP layers rather than separate
    transformer blocks, which is why the vector is longer than a reader expecting
    num_hidden_layers would guess.

    The MTP module is its own stack, one layer per entry of mtp_layers_block_type or
    mtp_hybrid_override_pattern (vLLM v0.33.0 NemotronHMultiTokenPredictor,
    nemotron_h_mtp.py:251-288), built from the same quantization config at the module names
    mtp.layers.{i}. Every committed quantized NemotronH checkpoint leaves it unquantized
    (`mtp*` in its exclusion list, and no mtp key in a quantized_layers map), so its layers
    can be stored at another width than the decoder's. Each is a layer kind of its own where
    its nodes differ from the decoder kind of the same type, and the decoder kind where they
    do not."""
    catalogue, vector = nemotron_h_kinds(cfg, raw, model)
    used = list(dict.fromkeys(vector))
    kinds = [catalogue[n] for n in used]
    stack = compress(list(vector))
    window = unscaled_context_window(cfg, raw, model)
    quant = raw.get("quantization_config") or {}
    method = str(quant.get("quant_method", "")).lower()
    algo = str(quant.get("quant_algo", "")).upper()
    uniform = method == "modelopt" and algo != "MIXED_PRECISION"
    # A MIXED_PRECISION map names each quantized module by layer; modelopt_place_widths reads it
    # module by module and splits a layer kind whose layers are stored at different widths.
    # A map whose classes are each stored at one width keeps the class placement of
    # nemotron_h_kinds; only one that is not, which quantized_classes leaves empty, is read here.
    mixed = (method in MODELOPT_METHODS and algo == "MIXED_PRECISION" and bool(quant.get("quantized_layers"))
             and not quantized_classes(cfg, model))
    if mixed:
        relabel: dict[int, str] = {}
        kinds = modelopt_place_widths(kinds, stack, raw, model, relabel=relabel)
        vector = [relabel[i] for i in range(len(vector))]
        stack = compress(vector)

    spec = int(pick(cfg, "num_spec_tokens") or 0)
    mtp_vector = cfg.get("mtp_layers_block_type") or cfg.get("mtp_hybrid_override_pattern")
    if spec and not mtp_vector:
        raise DeriveError(f"{model}: num_nextn_predict_layers {spec} and no MTP layer pattern "
                          f"(mtp_layers_block_type or mtp_hybrid_override_pattern)")
    if not spec:
        if uniform:
            kinds = modelopt_place_widths(kinds, stack, raw, model)
        return kinds, stack, window
    mtp = nemotron_h_vector(mtp_vector, model, "the MTP layer pattern")
    unknown = sorted(set(mtp) - set(catalogue))
    if unknown:
        raise DeriveError(f"{model}: the MTP layer pattern names {unknown}, which this "
                          f"handler cannot price")

    # The draft layers' own kinds, before placement. A uniform ModelOpt list is asked at their
    # module names. A quantized_layers map quantizes only the modules it names, and leaves
    # every other one unquantized (ModelOptMixedPrecisionConfig.get_quant_method,
    # modelopt.py:1844-1915@v0.33.0); a map that names an MTP module is not one this handler
    # has read, so it is refused.
    draft_ids = {t: f"mtp_{t}" for t in mtp}

    def copy_of(kind, kid):
        return dict(kind, id=kid, nodes=[dict(n) for n in kind["nodes"]],
                    edges=[list(e) for e in kind["edges"]])

    if uniform:
        drafts = [(draft_ids[t], [i for i, u in enumerate(mtp) if u == t]) for t in dict.fromkeys(mtp)]
        draft_kinds = [copy_of(catalogue[t], draft_ids[t]) for t in dict.fromkeys(mtp)]
        placed = modelopt_place_widths(kinds + draft_kinds, stack, raw, model, drafts=drafts)
        kinds, mtp_kinds = placed[:len(kinds)], {k["id"]: k for k in placed[len(kinds):]}
    elif quant.get("quantized_layers"):
        if any(str(k).startswith("mtp.") for k in quant["quantized_layers"]):
            raise DeriveError(f"{model}: quantized_layers names MTP modules, whose placement "
                              f"this handler does not read")
        plain = {k: v for k, v in cfg.items() if k != "quantization_config"}
        unquantized, _ = nemotron_h_kinds(plain, plain, model)
        mtp_kinds = {draft_ids[t]: copy_of(unquantized[t], draft_ids[t]) for t in mtp}
    else:
        mtp_kinds = {draft_ids[t]: copy_of(catalogue[t], draft_ids[t]) for t in mtp}

    by_id = {k["id"]: k for k in kinds}
    pattern = []
    for t in mtp:
        own = mtp_kinds[draft_ids[t]]
        if t in by_id and own["nodes"] == by_id[t]["nodes"]:
            pattern.append(t)
            continue
        if own["id"] not in {k["id"] for k in kinds}:
            kinds.append(own)
        pattern.append(own["id"])
    return kinds, stack, {**window, "speculator": {
        "method": speculative_method(architecture_of(raw, model), model),
        "num_spec_tokens": spec,
        "stack": {"pattern": pattern, "repeat": 1},
    }}


def nemotron_h_kinds(cfg, raw, model):
    """NemotronH's layer kinds by type name, and the layer vector, at the widths a
    quantized_layers map states (the uniform ModelOpt placement is the caller's)."""
    hidden = int(require(cfg, "hidden_size", model))
    vector = cfg.get("layers_block_type") or cfg.get("hybrid_override_pattern")
    if not vector:
        raise DeriveError(f"{model}: no layers_block_type or hybrid_override_pattern")
    vector = nemotron_h_vector(vector, model, "the layer vector")

    stated = pick(cfg, "num_layers")
    if stated is not None and int(stated) != len(vector):
        raise DeriveError(
            f"{model}: num_hidden_layers {stated} disagrees with a {len(vector)}-entry "
            f"layer vector"
        )

    heads = int(cfg["mamba_num_heads"])
    inner = heads * int(cfg["mamba_head_dim"])
    groups = int(cfg.get("n_groups") or cfg.get("mamba_n_groups") or 1)
    state = int(cfg["ssm_state_size"])
    # The input projection, as vLLM v0.33.0's MambaMixer2 builds it for NemotronH
    # (nemotron_h.py:390-405): one linear over hidden whose output is the gate z and x
    # (intermediate_size each), B and C (n_groups x ssm_state_size each) and dt (one per
    # head), a MergedColumnParallelLinear split by output column across ranks
    # (layers/mamba/mamba_mixer2.py:346-371). Where tp does not divide n_groups vLLM takes
    # n_groups == 1 only and gives every rank the whole group's B and C (:333-341, 373-401), a
    # replication the column split here does not state; every committed NemotronH checkpoint
    # has n_groups 8. The depthwise conv1d (conv_dim x conv_kernel, built with no quant
    # config, :347-357) is not a GEMM and stays with the RecurrentUpdate node, as A, D and
    # dt_bias do.
    in_proj = dict(gemm("recurrent_in_proj", 2 * inner + 2 * groups * state + heads, hidden))
    out_proj = gemm("mixer_out", hidden, inner)
    mamba = [
        norm("input_norm"),
        in_proj,
        {
            "op": "RecurrentUpdate",
            "recurrent_kind": "mamba2",
            "n_heads": heads,
            "state_size": state,
            "n_groups": groups,
            "conv_kernel": int(cfg["conv_kernel"]),
            "intermediate_size": inner,
            "state_dtype": DTYPES.get(
                str(cfg.get("mamba_ssm_cache_dtype", "float32")).lower(), "fp32"),
        },
        out_proj,
        collective("AllReduce", "mixer_out"),
    ]
    # The recurrent mixer's projections where the checkpoint states their width. The
    # nvfp4 variants store both at FP8 while their routed experts are NVFP4, so they
    # cannot take the global width either way round. A map lists every quantized module,
    # and one it leaves out stays at the base (ModelOptMixedPrecisionConfig,
    # modelopt.py@v0.33.0), so a projection listed on some Mamba layers and not others
    # states two widths for one node and is refused.
    classes = quantized_classes(cfg, model)
    listed = raw_quant(cfg, model).get("quantized_layers") or {}
    mamba_layers = [i for i, name in enumerate(vector) if name == "mamba"]
    for cls, node, module in (("recurrent_in", in_proj, "mixer.in_proj"),
                              ("recurrent_out", out_proj, "mixer.out_proj")):
        if not classes.get(cls):
            continue
        missing = [i for i in mamba_layers
                   if not any(k == f"layers.{i}.{module}" or k.endswith(f".layers.{i}.{module}")
                                  for k in listed)]
        if missing:
            raise DeriveError(f"{model}: quantized_layers names {module} at "
                              f"{classes[cls]} on some Mamba layers and not on layers "
                              f"{missing[:8]}; one node cannot price both")
        node["weight_dtype"] = classes[cls]
    moe_nodes = [
        norm("input_norm"),
        *moe_block(cfg, model, hidden, raw, family="NemotronHForCausalLM"),
        collective("All2All", "moe_dispatch_combine"),
        collective("AllReduce", "mlp_out"),
    ]
    attn = attention_block(cfg, model, hidden, raw=raw)
    mlp = [norm("input_norm")] + dense_mlp(cfg, model, hidden) + [
        collective("AllReduce", "mlp_out")]

    catalogue = {
        "mamba": {"id": "mamba", "nodes": mamba, "edges": chain(mamba)},
        "moe": {"id": "moe", "nodes": moe_nodes, "edges": chain(moe_nodes)},
        "attention": {"id": "attention", "nodes": attn, "edges": chain(attn)},
        "mlp": {"id": "mlp", "nodes": mlp, "edges": chain(mlp)},
    }
    for name in vector:
        if name not in catalogue:
            raise DeriveError(f"{model}: unknown layer type {name!r}")
    return catalogue, vector


def kimi_k3_dsa_layers(cfg: dict[str, Any], raw: dict[str, Any], model: str,
                       full_set: set[int], offset: int) -> set[int]:
    """The layers (1-based, as vLLM's is_dsa_layer reads them) that run DSA, or the empty set.

    Only Kimi-K3.1 has the path: KimiK3DSAAttention replaces a layer's latent attention where
    `layer_idx + 1` is in dsa_config.dsa_layers (kimi_k3/nvidia/model.py:754-755 and
    KimiLinearConfig.is_dsa_layer at vllm-project/vllm v0.34.0rc0). A v0.32.0 architecture that
    carries a dsa_config would have it ignored, so it is refused. The indexer is built on every
    DSA layer (index_topk_freq other than 1 raises in vLLM, dsa.py:602-608), its key norm is the
    fused LayerNorm and insert only with no indexer RoPE, and DSA is a variant of the latent
    layer, so a layer that is not latent cannot be one."""
    dsa = cfg.get("dsa_config")
    if not dsa:
        return set()
    arch = architecture_of(raw, model)
    if arch != "KimiK31ForConditionalGeneration":
        raise DeriveError(f"{model}: {arch} declares a dsa_config, which no vLLM path of that "
                          f"architecture reads")
    for key, want in (("index_topk_freq", 1), ("index_rope_dim", 0)):
        if int(dsa.get(key, want)) != want:
            raise DeriveError(f"{model}: dsa_config.{key} is {dsa.get(key)!r}; vLLM serves "
                              f"{want} only (the fused indexer priced here)")
    if dsa.get("index_k_norm_type") != "layernorm":
        raise DeriveError(f"{model}: dsa_config.index_k_norm_type is "
                          f"{dsa.get('index_k_norm_type')!r}; the priced indexer folds a "
                          f"LayerNorm into its key insert")
    layers = set(int(i) for i in dsa.get("dsa_layers") or ())
    if not layers or not {i - 1 + offset for i in layers} <= full_set or 0 in layers:
        raise DeriveError(f"{model}: dsa_layers {sorted(layers)} are not latent-attention "
                          f"layers of full_attn_layers {sorted(full_set)}")
    return layers


def kimi_k31_dsa_attention(cfg: dict[str, Any], raw: dict[str, Any], model: str,
                           hidden: int) -> list[dict[str, Any]]:
    """The attention nodes of a Kimi-K3.1 DSA layer (KimiK3DSAAttention, dsa.py).

    The latent projections are the dense layer's, with two differences. The output gate is a
    column-parallel g_proj of its own (dsa.py:549-555) where the dense layer folds its rows
    into the fused A-projection (KimiK3MergedQKVGateLinear); and a DSA layer's indexer scores
    every cached token and selects index_topk of them, so the attention reads a bounded set.
    The indexer is the deepseek_v32 one the GLM DSA graphs already price: wq_index from the
    latent query rank, a merged unquantized wk and weights_proj from the hidden state
    (dsa.py:150-166), and a LayerNorm key norm folded into the key insert (_fused_k_insert,
    dsa.py:295-318), so it is no launch of its own and its width joins the latent norms'.

    Which projections run replicated. vLLM builds `fused_qkv_a_proj` as a
    MergedColumnParallelLinear with disable_tp=True (dsa.py:469-475), `wq_index` as a
    ReplicatedLinear (:150-156) and `wkv_index` (wk and weights_proj) as a
    MergedColumnParallelLinear with disable_tp=True (:159-166): every rank holds and runs all
    three whole. The cost model does not infer that (it shards a GEMM whose k equals the hidden
    size by its output width, and any other by its reduction), so each states `tp: replicated`.
    The output gate `g_proj`, `q_b_proj`, `kv_b_proj` and `o_proj` are column- and row-parallel
    and keep the inference.

    The fused forward. pack_projections (dsa.py:688-734) concatenates `[q_a | kv_a | wk |
    weights_proj]` into one weight and `[q_b | wq_index]` into another, and `_fused_attention`
    runs each as one GEMM (:760-765, :814); the gate is a third, its own launch (:736-758). The A
    group is all replicated, so the graph states it as ONE replicated node of the summed
    width, the launch the engine makes. The Q group mixes a column-parallel part (q_b, a tp-th
    of its rows on a rank) with a replicated one (wq_index, all rows), which no single node can
    say, so it stays two nodes: the graph prices one launch more than the engine for it on each
    DSA layer (same weights, same bytes). The gate's overlap with the front end on a second
    stream for a small batch (_GATE_MULTI_STREAM_TOKEN_THRESHOLD, :744-757) is not priced
    either; the graph serialises it.

    The fused forward runs only where every packed linear is unquantized, nothing is
    offloaded, the weights are not pre-processed, and the cache is fp8_ds_mla; the other
    configurations run the wrapper forward with these projections as separate launches. The
    handler states the first and refuses a checkpoint that quantises any of the four linears;
    a deployment that offloads weights is the consumer's to refuse, and fp8_ds_mla is what the
    Kimi-K3 config verifier sets (dsa.py:627-631)."""
    dsa = cfg["dsa_config"]
    flat = dict(cfg, index_topk=int(dsa["index_topk"]),
                index_n_heads=int(dsa["index_num_heads"]),
                index_head_dim=int(dsa["index_head_dim"]))
    nodes = attention_block(flat, model, hidden, raw=raw)
    gate_rows = (int(require(flat, "num_q_heads", model)) * int(pick(flat, "v_head_dim"))
                 if flat.get("mla_use_output_gate") else 0)
    at = next(i for i, n in enumerate(nodes) if n.get("role") == "qkv_a_proj")
    if gate_rows:
        a = dict(nodes[at], n=nodes[at]["n"] - gate_rows)
        gate = gemm("mla_g_proj", gate_rows, hidden)
        if "weight_dtype" in a:
            gate["weight_dtype"] = a["weight_dtype"]
        nodes[at:at + 1] = [a, gate]
    nodes = lightning_indexer(flat, model, hidden, nodes, raw)

    def one(role: str) -> int:
        found = [i for i, n in enumerate(nodes) if n.get("role") == role]
        if len(found) != 1:
            raise DeriveError(f"{model}: the DSA layer has {len(found)} {role} nodes, not one")
        return found[0]

    base = base_dtype(cfg, raw, model)
    packed = {r: nodes[one(r)] for r in ("qkv_a_proj", "index_wk_weights_proj", "q_b_proj",
                                         "index_wq_b")}
    served = weight_dtype(cfg, raw, model)   # what a node that states no width inherits
    quantised = sorted(r for r, n in packed.items() if n.get("weight_dtype", served) != base)
    if quantised or base not in ("bf16", "fp16"):
        raise DeriveError(
            f"{model}: {quantised or sorted(packed)} are not served unquantized at {base}; vLLM "
            f"packs the DSA projections into one GEMM each only when every one is "
            f"(KimiK3DSAAttention.pack_projections, dsa.py:688-734) and otherwise runs them as "
            f"separate launches, which this handler does not price")
    wk = nodes.pop(one("index_wk_weights_proj"))
    wq = nodes.pop(one("index_wq_b"))
    a = nodes[one("qkv_a_proj")]
    a.update(role="qkv_a_wk_weights_proj", n=a["n"] + wk["n"])
    nodes.insert(one("q_b_proj") + 1, wq)
    return nodes


def handler_kimi_k3(cfg, raw, model):
    """Kimi-K3: linear attention on most layers, latent attention on a declared list,
    and a dense MLP on the leading layers.

    The full-attention layer indices are given explicitly rather than by a period, so
    the sequence is built from that list.

    first_k_dense_replace makes the leading layers dense: KimiDecoderLayer builds a
    KimiSparseMoeBlock only when `layer_idx >= first_k_dense_replace`, and otherwise a
    KimiMLP at the config's own intermediate_size rather than moe_intermediate_size
    (modeling_kimi_linear.py:893-900). Pricing layer 0 as routed charges 896 experts
    for a layer that runs one dense MLP."""
    hidden = int(require(cfg, "hidden_size", model))
    layers = int(require(cfg, "num_layers", model))
    linear = cfg.get("linear_attn_config") or {}
    full = linear.get("full_attn_layers")
    if not full:
        raise DeriveError(f"{model}: no linear_attn_config.full_attn_layers")

    def with_moe(mixer_nodes):
        n = list(mixer_nodes)
        n += [norm("post_attn_norm"),
              *moe_block(cfg, model, hidden, raw, family="KimiK3ForConditionalGeneration"),
              collective("All2All", "moe_dispatch_combine"),
              collective("AllReduce", "mlp_out")]
        return n

    def with_dense(mixer_nodes):
        n = list(mixer_nodes)
        n += [norm("post_attn_norm"), *dense_mlp(cfg, model, hidden),
              collective("AllReduce", "mlp_out")]
        return n

    # The KDA mixer's dense projections. RecurrentUpdate carries no N or K, so it
    # cannot account for these weights: without them the layer had no producer GEMM at
    # all for the reduction that follows it, dropping 443,580,416 parameters per layer
    # over 69 KDA layers (about 30.6B) and their FLOPs with them.
    #
    # Shapes from the pinned KimiDeltaAttention (modeling_kimi_linear.py:495-541). Q, K
    # and V are three separate Linears rather than one fused projection, each followed
    # by its own ShortConvolution; the decay path bottlenecks through head_dim; beta is
    # one scalar per head; and the output gate is a single dense g_proj here because
    # this config sets use_full_rank_gate (the low-rank g_a/g_b pair is the default).
    kda_heads = int(linear.get("num_heads") or require(cfg, "num_q_heads", model))
    kda_dim = int(linear.get("head_dim") or head_dim(cfg, model))
    kda_inner = kda_heads * kda_dim
    kda_proj = [
        gemm("kda_q_proj", kda_inner, hidden),
        gemm("kda_k_proj", kda_inner, hidden),
        gemm("kda_v_proj", kda_inner, hidden),
        # The decay gate, low-rank through head_dim.
        gemm("kda_f_a_proj", kda_dim, hidden),
        gemm("kda_f_b_proj", kda_inner, kda_dim),
        # One beta scalar per head.
        gemm("kda_b_proj", kda_heads, hidden),
    ]
    if linear.get("use_full_rank_gate"):
        kda_proj.append(gemm("kda_g_proj", kda_inner, hidden))
    else:
        kda_proj += [
            gemm("kda_g_a_proj", kda_dim, hidden),
            gemm("kda_g_b_proj", kda_inner, kda_dim),
        ]
    kda_mixer = [
        norm("input_norm"),
        *kda_proj,
        {
            "op": "RecurrentUpdate",
            "recurrent_kind": "kda",
            "n_heads": kda_heads,
            "state_size": kda_dim,
            "conv_kernel": int(linear.get("short_conv_kernel_size") or 0) or None,
            "state_dtype": "fp32",
        },
        gemm("kda_o_proj", hidden, kda_inner),
        collective("AllReduce", "mixer_out"),
    ]
    # conv_kernel is omitted rather than zeroed where the config states none.
    kda_mixer = [n if n.get("conv_kernel") is not None or n.get("op") != "RecurrentUpdate"
                 else {k: v for k, v in n.items() if k != "conv_kernel"}
                 for n in kda_mixer]
    # The KDA mixer IS this layer's self_attn (vllm kimi_k3/nvidia/model.py:888-891), so
    # a compressed-tensors ignore list naming self_attn leaves these projections at the
    # base width just as it does the latent ones. kimi-k3's global width is mxfp4, so
    # without this every KDA projection prices at four bits for tensors the runtime
    # never quantizes.
    if compressed_tensors_skips_attention(cfg, raw):
        base = base_dtype(cfg, raw, model)
        kda_mixer = [dict(n, weight_dtype=base)
                     if n.get("role") in ATTENTION_WEIGHT_ROLES else n
                     for n in kda_mixer]
    full_set = set(int(i) for i in full)
    # The published list is 1-based against a 1-indexed layer numbering; a 0-based
    # reading would shift every attention layer by one. Detected rather than assumed:
    # a 0-based list would contain 0.
    offset = 1 if 0 not in full_set else 0
    dsa_set = kimi_k3_dsa_layers(cfg, raw, model, full_set, offset)
    latent = lambda: attention_block(cfg, model, hidden, raw=raw, indexed=False)
    mixers = {"kda": lambda: kda_mixer, "mla": latent}
    if dsa_set:
        mixers["dsa"] = lambda: kimi_k31_dsa_attention(cfg, raw, model, hidden)
    kinds = []
    first_dense = int(cfg.get("first_k_dense_replace") or 0)
    for mixer, nodes in mixers.items():
        moe = with_moe(nodes())
        kinds.append({"id": f"{mixer}_moe", "nodes": moe, "edges": chain(moe)})
    for mixer, nodes in mixers.items() if first_dense else ():
        dense = with_dense(nodes())
        kinds.append({"id": f"{mixer}_dense", "nodes": dense, "edges": chain(dense)})
    # The mixer and the MLP vary independently: which layers are attention comes from
    # the declared list (and which of those are sparse from dsa_layers), and which are
    # dense from first_k_dense_replace.
    sequence = []
    for i in range(layers):
        if (i + offset) not in full_set:
            mixer = "kda"
        else:
            mixer = "dsa" if (i + 1) in dsa_set else "mla"
        sequence.append(f"{mixer}_dense" if i < first_dense else f"{mixer}_moe")
    # A kind no layer uses would be a node a reader has to account for and no step runs.
    kinds = [k for k in kinds if k["id"] in set(sequence)]
    # A deployment that states no max_model_len is served at the window vLLM derives from the
    # configuration; the graph states it because nothing else the simulator holds does.
    return (kimi_k3_place_widths(kinds, cfg, raw, model), compress(sequence),
            unscaled_context_window(cfg, raw, model))


def handler_glm5_next(cfg, raw, model):
    """GLM-5.3-Flash: KDA on most layers, sparse latent attention on the rest, and a
    dense MLP prologue, with the composition stated by two per-layer vectors.

    Three things differ from handler_kimi_k3, which this otherwise mirrors.

    The layer sequence comes from `layer_types` and `mlp_layer_types` rather than from
    `full_attn_layers` plus `first_k_dense_replace`. Both vectors are length
    num_hidden_layers and they vary independently, so the kind of a layer is the pair:
    34 `linear_attention` against 11 `deepseek_sparse_attention`, and 3 `dense` MLPs
    before 42 `sparse` ones. Reading either vector as a period would misplace layers --
    the attention layers sit at every fourth index, which no single period expresses
    once the dense prologue is also in play.

    The attention layers are `deepseek_sparse_attention`, so they carry a lightning
    indexer. The config declares the full spec (`index_n_heads` 32, `index_head_dim`
    128, `index_topk` 2048) and `lightning_indexer()` emits it. Without that node the
    graph would record a top-k selection it never charges for, which is the omission
    that helper's docstring records against this family.

    `num_nextn_predict_layers` is 1 rather than kimi-k3's 0, so the model carries one
    MTP module. That reaches the graph through the `num_spec_tokens` alias, as it does
    for the DeepSeek-V3 family, rather than through a node here: an MTP module runs as
    its own forward pass, not as part of a base layer.

    That draft module is sparse-MLA plus MoE -- layer 45 carries `self_attn.indexer.*`,
    `kv_a_layernorm` and `kv_b_proj` and none of layer 44's KDA projections (`A_log`,
    `k_conv1d`, `dt_bias`) -- but it is NOT a copy of any target layer, so this handler
    prices it as DRAFT_KIND_ID rather than letting derive()'s fallback mirror one. It
    runs its own embedding-mixing prefix (`enorm`, `hnorm`, an `eh_proj` over the
    concatenated pair) and the `shared_head` norm, and it carries no mHC.

    Leaving it to the fallback was the earlier behaviour and was wrong twice over. The
    fallback mirrors the last DECLARED kind -- insertion order, not sequence position --
    which lands on `mla_moe` here only by the order the kinds below happen to be built
    in; this model's last base LAYER is `kda_moe`, so the positional reading of that
    fallback would have priced the draft pass as KDA. And even landing on `mla_moe`, a
    mirrored target layer pays none of the prefix above, which is 33,554,432 parameters
    of `eh_proj` on every speculative step.

    The published repo is multimodal and ships a `vision_config`. Only the text path is
    priced, as for the other multimodal entries: the vision tower runs once per image,
    not per decode step, and the deployments this catalog serves are text."""
    hidden = int(require(cfg, "hidden_size", model))
    layers = int(require(cfg, "num_layers", model))

    mixer_types = cfg.get("layer_types")
    if not mixer_types:
        raise DeriveError(f"{model}: no layer_types vector")
    if len(mixer_types) != layers:
        raise DeriveError(
            f"{model}: layer_types has {len(mixer_types)} entries for {layers} layers"
        )
    mlp_types = cfg.get("mlp_layer_types")
    if not mlp_types:
        raise DeriveError(f"{model}: no mlp_layer_types vector")
    if len(mlp_types) != layers:
        raise DeriveError(
            f"{model}: mlp_layer_types has {len(mlp_types)} entries for {layers} layers"
        )

    linear = cfg.get("linear_attn_config") or {}
    if not linear:
        raise DeriveError(f"{model}: no linear_attn_config")

    # Manifold hyper-connections. The config states `mhc: true` with hc_mult 4, and vLLM
    # builds, per base layer, a learned mixing around BOTH the attention and the FFN
    # (common/model.py:439-493): two [mix_hc, hc_mult*hidden] matrices where
    # mix_hc = (2 + n) * n, plus a pre/post/comb elementwise pass over the n residual
    # streams with hc_sinkhorn_iters normalisation rounds. The pinned headers confirm
    # the shapes exactly: hc_attn_fn and hc_ffn_fn are both [24, 16384] at n = 4.
    #
    # Gated on the `mhc` flag, NOT on hc_mult alone. deepseek-v4-pro declares hc_mult 4
    # and hc_sinkhorn_iters 20 but no `mhc` key, and vLLM reads `self.mhc` to decide --
    # so keying off hc_mult would invent mixing nodes for a model whose config never
    # switches it on.
    use_mhc = bool(cfg.get("mhc"))
    hc_mult = int(cfg.get("hc_mult") or 0)
    sinkhorn = int(cfg.get("hc_sinkhorn_iters") or 0)
    if use_mhc and hc_mult < 2:
        raise DeriveError(
            f"{model}: mhc is set but hc_mult is {hc_mult or 'absent'}; the mixing is "
            f"over hc_mult residual streams and needs at least two")
    if use_mhc and sinkhorn < 1:
        raise DeriveError(
            f"{model}: mhc is set but hc_sinkhorn_iters is {sinkhorn or 'absent'}; the "
            f"normalisation rounds are per-token work and a count is required")
    mhc_mix = (2 + hc_mult) * hc_mult if use_mhc else 0
    mhc_width = hc_mult * hidden if use_mhc else 0
    # Resolved only when the mixing exists, so a future config in this family that
    # declares no dtype cannot fail here for a width it never uses.
    # The mixing matrices are FP32 AT RUNTIME, whatever the checkpoint stores. vLLM
    # allocates both as `nn.Parameter(torch.empty(mix_hc, d_model, dtype=torch.float32))`
    # (glm5next/common/model.py:454-463) and the kernel asserts it --
    # `assert fn.dtype == torch.float32` (model_executor/kernels/mhc/torch.py:82) -- so
    # a load-time upcast must occur for the graph to run at all. The pinned checkpoint
    # stores them BF16, which is why this is an override rather than the base width:
    # pricing the stored width halves the bytes the kernel actually reads, across both
    # matrices of all 45 layers.
    #
    # This is the one place in this handler where the resident width and the stored width
    # differ. Everywhere else the checkpoint is authoritative, because an absent
    # quant_config cannot dequantize a tensor that ships with weight_scale_inv.
    mhc_weight_dtype = "fp32" if use_mhc else None
    mhc_bytes = mhc_mixing_bytes(cfg, raw, model, hidden, hc_mult) if use_mhc else 0

    def mhc(nodes):
        """Replace each of a base layer's two norms with the mHC mixing that subsumes it.

        vLLM runs one mixing op per side, and each one FUSES the norm it replaces: the
        attention side calls hc_pre (or hc_fused_post_pre) with
        `norm_weight=self.input_layernorm.weight`, and the FFN side calls
        hc_fused_post_pre with `norm_weight=self.post_attention_layernorm.weight`
        (common/model.py:556-603). So the mixing stands IN PLACE OF each norm rather
        than in addition to it -- emitting both would charge the layer two normalisation
        passes it does not run.

        Each side is a [mix_hc, hc_mult*hidden] projection plus the mixing pass over the
        hc_mult residual streams. The projections are BF16 in the checkpoint, which the
        global fp8 width would otherwise understate.

        Each mixing node carries bytes_per_token, which every other Elementwise node in
        this catalog omits. Those are ordinary norms, whose traffic a cost model derives
        from hidden_size; this one moves the hc_mult-stream residual bundle, and no field
        of a ModelGraph carries hc_mult -- so an omitted value would price the mixing as
        the single-stream norm it replaced. See mhc_mixing_bytes().

        Returns the nodes untouched for any config that does not declare mhc, which is
        every other model in the catalog."""
        if not use_mhc:
            return nodes
        out = []
        replaced = set()
        for n in nodes:
            role = n.get("role")
            if role == "input_norm":
                out.append(dict(gemm("hc_attn_fn", mhc_mix, mhc_width),
                                weight_dtype=mhc_weight_dtype))
                out.append(dict(norm("hc_attn_mix"), bytes_per_token=mhc_bytes))
                replaced.add(role)
            elif role == "post_attn_norm":
                out.append(dict(gemm("hc_ffn_fn", mhc_mix, mhc_width),
                                weight_dtype=mhc_weight_dtype))
                out.append(dict(norm("hc_ffn_mix"), bytes_per_token=mhc_bytes))
                replaced.add(role)
            else:
                out.append(n)
        if replaced != {"input_norm", "post_attn_norm"}:
            raise DeriveError(
                f"{model}: mHC fuses the norm on each side, and this layer does not "
                f"have both to replace (found {sorted(replaced)})")
        return out

    def with_moe(mixer_nodes):
        n = list(mixer_nodes)
        n += [norm("post_attn_norm"),
              *moe_block(cfg, model, hidden, raw, family="Glm5NextForConditionalGeneration"),
              collective("All2All", "moe_dispatch_combine"),
              collective("AllReduce", "mlp_out")]
        return n

    def with_dense(mixer_nodes):
        n = list(mixer_nodes)
        n += [norm("post_attn_norm"), *dense_mlp(cfg, model, hidden),
              collective("AllReduce", "mlp_out")]
        return n

    # The KDA mixer's dense projections, as for kimi-k3: RecurrentUpdate carries no N
    # or K, so without these the layer has no producer GEMM for the reduction after it.
    # This config states no use_full_rank_gate, so the low-rank g_a/g_b pair applies.
    kda_heads = int(linear.get("num_heads") or require(cfg, "num_q_heads", model))
    kda_dim = int(linear.get("head_dim") or head_dim(cfg, model))
    kda_inner = kda_heads * kda_dim
    kda_proj = [
        gemm("kda_q_proj", kda_inner, hidden),
        gemm("kda_k_proj", kda_inner, hidden),
        gemm("kda_v_proj", kda_inner, hidden),
        gemm("kda_f_a_proj", kda_dim, hidden),
        gemm("kda_f_b_proj", kda_inner, kda_dim),
        gemm("kda_b_proj", kda_heads, hidden),
    ]
    if linear.get("use_full_rank_gate"):
        kda_proj.append(gemm("kda_g_proj", kda_inner, hidden))
    else:
        kda_proj += [
            gemm("kda_g_a_proj", kda_dim, hidden),
            gemm("kda_g_b_proj", kda_inner, kda_dim),
        ]
    conv = int(linear.get("short_conv_kernel_size") or 0)
    recurrent = {
        "op": "RecurrentUpdate",
        "recurrent_kind": "kda",
        "n_heads": kda_heads,
        "state_size": kda_dim,
        "state_dtype": "fp32",
    }
    if conv:
        recurrent["conv_kernel"] = conv
    kda_mixer = [
        norm("input_norm"),
        *kda_proj,
        recurrent,
        gemm("kda_o_proj", hidden, kda_inner),
        collective("AllReduce", "mixer_out"),
    ]
    # The sparse-attention layers are latent attention fronted by the indexer.
    mla_mixer = lightning_indexer(cfg, model, hidden,
                                  attention_block(cfg, model, hidden, raw=raw), raw)

    builders = {
        ("kda", "moe"): lambda: with_moe(kda_mixer),
        ("kda", "dense"): lambda: with_dense(kda_mixer),
        ("mla", "moe"): lambda: with_moe(mla_mixer),
        ("mla", "dense"): lambda: with_dense(mla_mixer),
    }
    sequence = []
    for mixer_t, mlp_t in zip(mixer_types, mlp_types):
        if mixer_t == "linear_attention":
            mixer = "kda"
        elif mixer_t == "deepseek_sparse_attention":
            mixer = "mla"
        else:
            raise DeriveError(f"{model}: unknown layer_types entry {mixer_t!r}")
        if mlp_t not in ("sparse", "dense"):
            raise DeriveError(f"{model}: unknown mlp_layer_types entry {mlp_t!r}")
        mlp = "moe" if mlp_t == "sparse" else "dense"
        sequence.append(f"{mixer}_{mlp}")

    # The widths this fp8 checkpoint leaves unquantized, per graph role. Read from
    # modules_to_not_convert rather than assumed: the config names every KDA projection
    # and every indexer tensor, and the pinned safetensors headers agree.
    unquant = fp8_unquantized_roles(cfg, raw, model, GLM5_NEXT_UNQUANTIZED)

    # Two separate reasons a GEMM here holds base-width parameters, and they are not the
    # same mechanism. modules_to_not_convert names tensors the quantizer SKIPS, so they
    # were never quantized. GLM5_NEXT_LOADER_DEQUANTIZED names tensors the checkpoint
    # ships quantized and this model's own loader converts on the way in. Both end at
    # the base width in HBM, which is what the graph prices; keeping them distinct is
    # what keeps each one's evidence checkable.
    loader_base = base_dtype(cfg, raw, model)

    def priced(nodes):
        """Stamp the base width on the GEMMs whose resident parameters are not quantized.

        Only a GEMM or GroupedGEMM may carry a per-node weight_dtype -- a norm holds no
        parameters -- so a role naming anything else would be a mistake here."""
        for n in nodes:
            role = n.get("role")
            width = unquant.get(role)
            if width is None and role in GLM5_NEXT_LOADER_DEQUANTIZED:
                width = loader_base
            if width is None:
                continue
            if n["op"] not in ("GEMM", "GroupedGEMM"):
                raise DeriveError(
                    f"{model}: role {role!r} holds base-width parameters but is a "
                    f"{n['op']}, which holds no parameters to width")
            n["weight_dtype"] = width
        return nodes

    kinds = []
    for key, build in builders.items():
        kid = f"{key[0]}_{key[1]}"
        if kid not in set(sequence):
            continue
        nodes = mhc(priced(build()))
        kinds.append({"id": kid, "nodes": nodes, "edges": chain(nodes)})

    # The MTP module. vLLM builds it as a sparse-MLA + MoE decoder layer (the layer_idx
    # past num_hidden_layers selects the DSA branch, common/mtp.py:78-88) fronted by its
    # own embedding-mixing prefix, and the pinned checkpoint's layer 45 matches: an
    # `eh_proj` of [4096, 8192], `enorm`, `hnorm`, and the `shared_head.norm` before
    # logits. It carries NO hc_* tensors, which vLLM states as `if self.mhc and not
    # is_mtp_layer` (common/model.py:439) -- so the draft layer gets no mHC nodes.
    #
    # Declared as DRAFT_KIND_ID rather than left to derive()'s fallback: that fallback
    # mirrors a TARGET layer, and no target layer carries this prefix. Before this the
    # draft stack reused mla_moe and so paid neither the eh_proj nor the three norms on
    # every speculative step.
    if int(pick(cfg, "num_spec_tokens") or 0) > 0:
        if ("mla", "moe") not in builders:
            raise DeriveError(
                f"{model}: an MTP module is declared but no sparse-MLA MoE layer was "
                f"built for it to mirror")
        draft = priced([
            norm("mtp_enorm"),
            norm("mtp_hnorm"),
            # Concatenated [previous hidden, token embedding] -> hidden. BF16 in the
            # checkpoint, which modules_to_not_convert also names.
            gemm("mtp_eh_proj", hidden, 2 * hidden),
            *builders[("mla", "moe")](),
            norm("mtp_shared_head_norm"),
        ])
        kinds.append({"id": DRAFT_KIND_ID, "nodes": draft, "edges": chain(draft)})

    return kinds, compress(sequence)


# --- Hy4-flash ----------------------------------------------------------------------

# The two architecture names Hy4-flash goes by. The checkpoint states the first; vLLM's own
# config class rewrites it to the second before the registry is read (configs.py:66-71,
# 338-354@3b3ffc97), and SGLang registers the first itself (models/hunyuan_v4_flash.py:1528
# @c4af57ff). The graph records the checkpoint's name (SUB-15).
HY_V4_FLASH_ARCH = "HYV4FlashForConditionalGeneration"


def handler_hy_v4_flash(cfg, raw, model):
    """Hy4-flash (Tencent Hunyuan 4 Flash): gated MLA with learned sinks on every layer,
    a compressed indexer on the sparse layers, latent MoE, iHC residual streams and
    Engram lookups, read off vLLM's hy_v4_flash and hy_v4 packages at 3b3ffc97.

    Layer composition. `layer_types` (equivalently `swa_pattern`) names each layer's
    attention: `deepseek_sparse_attention` layers read the top-k positions a compressed
    indexer selects; `sliding_attention` layers read the last sliding_window positions
    through the same sparse latent kernel (FlashWindowIndexer), with
    swa_num_attention_heads query heads rather than num_attention_heads
    (nvidia/attention.py:38-245). `mlp_layer_types` names the MLP: one dense prologue,
    then the routed layers. The Engram layers are 1-based `engram_layer_ids`
    (nvidia/model.py:153-164); each has its own hash tables, so each is its own kind.

    Attention (nvidia/attention.py). fused_qkv_a_proj is one replicated GEMM to
    [q_lora_rank, kv_lora_rank + rope]; q_a_layernorm and kv_a_layernorm norm the two
    halves; q_b_proj and kv_b_proj are column parallel; the elementwise output gate is a
    column-parallel linear_gate over the hidden states and a fused sigmoid multiply;
    o_proj is row parallel and its all-reduce feeds the sandwich norm (post_proj_norm).

    Compressed indexer (nvidia/compressed_indexer.py:33-90). Three replicated
    projections (query from the q latent, head weights and the token key from hidden),
    the token-key norm, an FP32 merged value/gate projection over each key and an FP32
    intra-group position table pooling `compressed_indexer_compress_ratio` keys into one,
    then a scoring scan over the pooled keys. The scan is unbounded and the main read
    carries index_topk, as for the other pooled indexers.

    iHC (hy_v4 nvidia/hc.py, model.py:200-237). Two boundaries a layer, each one fused
    post+pre op over hc_mult residual streams that also applies the norm it stands in
    for. The projection is [2 * hc_mult, hc_mult * hidden] in FP32: a post gate and a
    pre gate a stream, with no stream-mixing matrix and no Sinkhorn rounds, which is
    what separates it from mHC. The head collapses the streams with its own FP32
    [hc_mult, hc_mult * hidden] projection, fused with the final norm.

    Engram (common/engram.py:340-455). Before the attention boundary of an Engram layer
    the model gathers (engram_max_ngram_size - 1) * engram_n_head_per_ngram rows, one a
    hash head, from that layer's tables; each head's rows are
    engram_n_embed_per_ngram / engram_n_head_per_ngram wide. The tables split across TP
    by hash head, so the projection to (hc_mult + 1) hidden-wide outputs is split on its
    input and all-reduced, then a gated update rewrites the stream bundle.

    Not in the graph, each a corner a layer kind does not price: the vision tower (the
    text path only, as for the other multimodal entries), the dfly drafter the config
    describes (no speculator is stated), the standalone iHC post that precedes an Engram
    layer's lookup and layer 0's standalone pre, the compressed indexer's tail cache and
    two-stage group selection, and the MRoPE section split."""
    if raw.get("model_type") != "hy_v4_flash":
        raise DeriveError(f"{model}: {HY_V4_FLASH_ARCH} with model_type "
                          f"{raw.get('model_type')!r}, not hy_v4_flash")
    if not raw.get("vision_config"):
        # Without a vision tower vLLM keeps HYV4FlashForCausalLM (configs.py:66-71), a
        # checkpoint this handler has not read.
        raise DeriveError(f"{model}: {HY_V4_FLASH_ARCH} with no vision_config")
    if not cfg.get("enable_ihc"):
        raise DeriveError(f"{model}: enable_ihc is off, a layout this handler has not read")
    if not cfg.get("gated_mla") or cfg.get("gating_type") != "elementwise":
        raise DeriveError(f"{model}: only the elementwise-gated MLA is read here")
    if not cfg.get("sandwich_norm"):
        raise DeriveError(f"{model}: sandwich_norm is off, a layout this handler has not read")

    hidden = int(require(cfg, "hidden_size", model))
    layers = int(require(cfg, "num_layers", model))
    act = DTYPE_WIDTHS[base_dtype(cfg, raw, model)]
    fp32 = DTYPE_WIDTHS["fp32"]

    attn_types = cfg.get("layer_types") or []
    mlp_types = cfg.get("mlp_layer_types") or []
    if len(attn_types) != layers or len(mlp_types) != layers:
        raise DeriveError(f"{model}: layer_types and mlp_layer_types must each have "
                          f"{layers} entries")

    hc = int(require_key(cfg, "hc_mult", model))
    if hc < 2:
        raise DeriveError(f"{model}: iHC needs at least two residual streams, not {hc}")
    bundle = hc * hidden * act

    def traffic(role, nbytes):
        return {"op": "Elementwise", "role": role, "bytes_per_token": int(nbytes)}

    def fp32_gemm(role, n, k):
        return dict(gemm(role, n, k), weight_dtype="fp32")

    # One fused post+pre boundary (ops.hy_v4_ihc_boundary): read the sub-block output,
    # the bundle and the FP32 post gates; write the bundle, the next post gates and the
    # normed sub-block input. The projection's own read of the bundle is the GEMM's.
    boundary_bytes = hidden * act + bundle + hc * fp32 + bundle + hc * fp32 + hidden * act

    def boundary(side):
        return [fp32_gemm(f"hc_{side}_fn", 2 * hc, hc * hidden),
                traffic(f"hc_{side}_mix", boundary_bytes)]

    # Attention geometry. Both kinds share the latent ranks and the per-head widths; only
    # the query head count differs (configs.py: swa_* mirror the dsa widths here).
    q_lora = int(require_key(cfg, "q_lora_rank", model))
    kv_lora = int(require(cfg, "kv_lora_rank", model))
    rope = int(require(cfg, "qk_rope_head_dim", model))
    nope = int(require(cfg, "qk_nope_head_dim", model))
    v_dim = int(require(cfg, "v_head_dim", model))
    for key, want in (("swa_qk_rope_head_dim", rope), ("swa_qk_nope_head_dim", nope),
                      ("swa_v_head_dim", v_dim)):
        if int(cfg.get(key, want)) != want:
            raise DeriveError(f"{model}: {key} differs from the sparse layers', which "
                              f"this handler does not price")
    heads = {"dsa": int(require(cfg, "num_q_heads", model)),
             "swa": int(require_key(cfg, "swa_num_attention_heads", model))}
    window = int(require(cfg, "sliding_window", model))
    topk = int(require(cfg, "index_topk", model))

    def indexer():
        n_idx = int(require_key(cfg, "compressed_indexer_num_attention_heads", model))
        d_idx = int(require_key(cfg, "compressed_indexer_head_dim", model))
        ratio = int(require_key(cfg, "compressed_indexer_compress_ratio", model))
        # Per pooled group of `ratio` keys, amortized a token: the FP32 value and gate
        # projection written and read back, the FP32 position table read, the bf16 key
        # read and the pooled key written. Counted from the module's shapes; the pooling
        # kernel itself has not been read.
        pool = (d_idx * act + 2 * 2 * d_idx * fp32 + d_idx * fp32
                + (d_idx * act) // ratio)
        return [
            gemm("index_wq_b", n_idx * d_idx, q_lora),
            gemm("index_weights_proj", n_idx, hidden),
            gemm("index_wk", d_idx, hidden),
            traffic("index_k_norm", 2 * d_idx * act),
            fp32_gemm("index_kpool_compress_gate", 2 * d_idx, d_idx),
            traffic("index_kpool_compress", pool),
            {"op": "Attention", "holds_engine_kv": False, "role": "block_index_scores",
             "kind": "sparse_mla", "n_q": n_idx, "n_kv": 1, "d_h": d_idx,
             "compress_ratio": ratio},
        ]

    def attention_side(kind):
        h = heads[kind]
        main = {"op": "Attention", "holds_engine_kv": True, "kind": "sparse_mla",
                "n_q": h, "n_kv": 1, "d_h": kv_lora + rope, "kv_lora_rank": kv_lora,
                "qk_rope_head_dim": rope, "sinks": True}
        if kind == "dsa":
            main["index_topk"] = topk
        else:
            main["window"] = window
        nodes = [
            *boundary("attn"),
            gemm("qkv_a_proj", q_lora + kv_lora + rope, hidden),
            norm("q_a_layernorm"),
            norm("kv_a_layernorm"),
            gemm("q_b_proj", h * (nope + rope), q_lora),
            *(indexer() if kind == "dsa" else []),
            gemm("kv_b_proj", h * (nope + v_dim), kv_lora),
            main,
            gemm("mla_g_proj", h * v_dim, hidden),
            # sigmoid(gate) * out: read both, write the product.
            traffic("mla_output_gate", 3 * h * v_dim * act),
            gemm("o_proj", hidden, h * v_dim),
            collective("AllReduce", "attn_out"),
        ]
        if not (kind == "dsa" and cfg.get("dsa_skip_attn_post_norm")):
            nodes.append(norm("post_attn_norm"))
        return nodes

    def mlp_side(kind):
        nodes = boundary("ffn")
        if kind == "dense":
            nodes += [*dense_mlp(cfg, model, hidden), collective("AllReduce", "mlp_out")]
        else:
            nodes += [*moe_block(cfg, model, hidden, raw, family=HY_V4_FLASH_ARCH),
                      collective("All2All", "moe_dispatch_combine"),
                      collective("AllReduce", "mlp_out")]
        return nodes + [norm("post_ffn_norm")]

    # Engram. The ids are 1-based: layer i (0-based) carries one where i + 1 is listed.
    engram_ids = [int(i) for i in cfg.get("engram_layer_ids") or []]
    tables = cfg.get("engram_layer_head_vocab_sizes") or {}
    if engram_ids:
        ngram = int(require_key(cfg, "engram_max_ngram_size", model))
        per_ngram = int(require_key(cfg, "engram_n_head_per_ngram", model))
        width = int(require_key(cfg, "engram_n_embed_per_ngram", model))
        if width % per_ngram:
            raise DeriveError(f"{model}: engram_n_embed_per_ngram {width} does not split "
                              f"into {per_ngram} heads")
        row_dim = width // per_ngram
        n_heads = (ngram - 1) * per_ngram
        # The tables are FP8 with UE8M0 scales only under engram_fp8_embedding.
        if cfg.get("engram_fp8_embedding"):
            raise DeriveError(f"{model}: FP8 Engram tables are not read here")
        row_bytes = row_dim * act

    def engram_side(layer_id):
        sizes = tables.get(str(layer_id))
        flat = [int(v) for group in (sizes or []) for v in group]
        if len(flat) != n_heads:
            raise DeriveError(f"{model}: Engram layer {layer_id} states {len(flat)} hash "
                              f"tables for {n_heads} heads")
        out = n_heads * row_bytes
        return [
            {"op": "Gather", "role": "engram_lookup", "rows": sum(flat),
             "row_bytes": row_bytes, "rows_per_token": n_heads,
             "out_bytes_per_token": out, "residency": "host",
             "residency_control": "engram_cpu_offload", "shard": "heads"},
            gemm("engram_wkv", (hc + 1) * hidden, n_heads * row_dim),
            {**collective("AllReduce", "engram_wkv_out"),
             "bytes_per_token": (hc + 1) * hidden * act},
            traffic("engram_gate", bundle + (hc + 1) * hidden * act + bundle),
        ]

    kinds, sequence, seen = [], [], set()
    for i, (a, m) in enumerate(zip(attn_types, mlp_types)):
        attn = {"deepseek_sparse_attention": "dsa", "sliding_attention": "swa"}.get(a)
        if attn is None:
            raise DeriveError(f"{model}: unknown layer_types entry {a!r}")
        if m not in ("dense", "sparse"):
            raise DeriveError(f"{model}: unknown mlp_layer_types entry {m!r}")
        mlp = "dense" if m == "dense" else "moe"
        kid = f"{attn}_{mlp}"
        engram = (i + 1) in engram_ids
        if engram:
            kid += f"_engram{i + 1}"
        sequence.append(kid)
        if kid in seen:
            continue
        seen.add(kid)
        nodes = [*(engram_side(i + 1) if engram else []), *attention_side(attn),
                 *mlp_side(mlp)]
        kinds.append({"id": kid, "nodes": nodes, "edges": chain(nodes)})
    missing = sorted(set(engram_ids) - set(range(1, layers + 1)))
    if missing:
        raise DeriveError(f"{model}: engram_layer_ids {missing} name no layer")

    vocab = int(require(cfg, "vocab_size", model))
    # The head collapses the streams and applies the final norm in one boundary op
    # (hc.py:294-330, model.py:172): read the last output, the bundle and its post gates,
    # write the normed hidden state. enable_lm_head_fp32 widens the logits, not the head's
    # weights, which stay at the model dtype (hy_v4 nvidia/model.py:709-717).
    head = [
        fp32_gemm("hc_head_fn", hc, hc * hidden),
        traffic("hc_head_mix", hidden * act + bundle + hc * fp32 + hidden * act),
        gemm("lm_head", vocab, hidden),
    ]
    return kinds, compress(sequence), {"head": head}


# --- Muse Spark -------------------------------------------------------------------
# Every fact below is read from vLLM's Muse Spark model code at the pin, 3b3ffc97
# (3b3ffc977c2acdaebfd3b02ac61ad88584266408): bare model.py is
# vllm/models/muse_spark/nvidia/model.py, common/ and muse_moe_runner.py are under
# vllm/models/muse_spark/, and every line cited without a commit is at 3b3ffc97. The code
# was first read when it was merged, and each citation was re-read at the
# pin: the classes lost their "1x" (MuseSpark1xAttention is MuseSparkAttention), the target
# layers share their RoPE tables, and the rest is unchanged or lowering.
MUSE_SPARK_SOURCE = "vllm/models/muse_spark/nvidia/model.py@3b3ffc97"

# Per token, a fused residual boundary reads the branch (activation width) and the fp32
# residual stream, writes the stream back and the normalized activation for the next
# block: post-norm, residual add and pre-norm in one pass (norm_residual_then_norm,
# model.py:1578-1667). The stream is carried in fp32 (residual_dtype, model.py:1545).
def _muse_boundary_bytes(hidden: int, act: int) -> int:
    fp32 = DTYPE_WIDTHS["fp32"]
    return hidden * act + 2 * hidden * fp32 + hidden * act


def handler_muse_spark(cfg, raw, model):
    """Muse Spark: GQA with a hybrid sliding-window/full pattern, an MoE on every layer
    whose experts run at a narrower latent width, and an fp32 residual stream.

    The layer (MuseSparkDecoderLayer and its attention and MoE, model.py@3b3ffc97):

      * attention: a fused [Q, K, V, O-gate] projection of 2 (nq + nkv) d_h rows
        (MuseSparkQKVOGateParallelLinear, common/layers.py:340-370), QK-norm and RoPE
        fused with the KV-cache insert (model.py:1300-1355), GQA over a 2048-token window
        on the sliding layers and the whole context on the full ones (layer_types,
        model.py:1226-1235), the per-head output norm fused with its sigmoid gate
        (model.py:1383-1405), the row-parallel o_proj and its TP all-reduce (fused into
        the next boundary's norm for at most 48 tokens, model.py:175, 1617-1645, a
        lowering that keeps its bytes);
      * the MoE (MuseSparkMoE, model.py:407-1061): an fp32 router over the hidden state
        before the squeeze (GateLinear with fp32 params and fp32 input, :467-474), the
        replicated pooler hidden -> moe_hidden_size and its norm, 256 experts at top-8
        whose GEMMs run at the latent width (latent_size), the post-expert finalize
        (a per-route RMSNorm, then the fp32 weighted sum, muse_moe_runner.py:185-355),
        and the replicated unpooler back to hidden. No shared expert.
      * the reductions an MoE layer runs depend on the mode, so each states its own
        condition. Under tensor parallelism without expert parallelism the experts'
        GEMM2 rows are partial sums and RMS is not linear in them, so the top_k
        per-route rows are all-reduced BEFORE the norm (needs_pre_norm_all_reduce,
        common/moe.py:151-157; muse_moe_runner.py:313-315). Under expert parallelism
        with every token on every rank (no dispatch: dp 1, no sequence parallelism),
        each rank's combined latent output is partial over its experts and is
        all-reduced once (_create_all_reduce, muse_moe_runner.py:225-240). With a
        dispatch (data parallelism), the all-to-all moves it. The unpooler's output is
        replicated, so nothing reduces at hidden width after the MoE.
      * RoPE: every rotating target layer takes its cos/sin table from get_rope, which
        returns one fp32 table per theta (model.py:1202-1211), so the graph states the
        tables once, resident only, beside the embedding (see rope_tables).

    The NVFP4 checkpoint (ModelOpt, quant_algo NVFP4, group 16) leaves the attention,
    lm_head and the experts of layers 0 and 61 at BF16 by its exclude_modules, the list
    vLLM reads; the pooler, unpooler and router are built unquantized. Layers 0 and 61
    are kinds of their own.

    The pooler and unpooler are replicated GEMMs. That the engine splits their output
    columns over TP on SM100 for a small step is its lowering, not a fact of the checkpoint,
    and the engine states it in the plan.

    KNOWN GAPS, recorded rather than priced:
      * Under PP the residual stream is not fused across layers (fuse_across_layers is
        pp == 1, model.py:1745): every layer's output runs norm_then_gated_residual
        (model.py:1946-1947) and the next layer's input norm runs on its own, one extra
        fp32 stream pass, hidden x 4 B a token a layer, against the fused boundary priced
        here. No emit condition names pipeline parallelism, so it is not priced (about
        +9% of a layer's elementwise traffic under PP).
      * The token-embedding norm (tok_embeddings_norm, model.py:1898-1900) reads the bf16
        lookup and writes the fp32 stream, hidden x (2 + 4) B a token, and layer 0's input
        norm then runs on its own (model.py:1584-1588), hidden x (4 + 2) B, where the
        layer kind prices the fused boundary, hidden x (2 + 8 + 2) B. The two offset
        exactly in bytes; one launch is unpriced.
      * The fp32 router input for 16 < tokens <= 128 (wants_fp32_router_input,
        model.py:747-754, 1614-1618) is on only where torch allows TF32 matmuls
        (model.py:462), which VLLM_FLOAT32_MATMUL_PRECISION's default "highest" does
        not; no node can scope bytes to a token range, so it is not priced.
      * Under EP the finalize reads only the rank's local routes (the finalize masks
        remote experts, muse_moe_runner.py:365-367), where post_expert_norm charges
        every rank all top_k rows; no node scales its bytes by the expert-parallel width.
      * The native finalize (_finalize_chunk, muse_moe_runner.py:471-477) materialises an
        fp32 (tokens x top_k x moe_hidden_size) intermediate, in chunks of at most 32M
        elements (_FINALIZE_CHUNK_ELEMS, muse_moe_runner.py:182, 356-372); it runs only on
        Blackwell at TP > 1 above 8192 tokens or where FlashInfer's TP finalize is
        unavailable.
      * The final logit soft-cap (final_logit_softcapping) runs on the sampled rows'
        vocabulary-wide logits, which no node of a head can scope to sampled rows, so it
        is not priced.
      * Under sequence-parallel MoE the gathered unpooler output (model.py:1053-1055) is
        not stated; Muse runs data parallelism only on Blackwell's TRT-LLM experts.
    """
    def whole(v, key):
        if isinstance(v, bool) or int(v) != v:
            raise DeriveError(f"{model}: {key} is {v!r}, not a whole number")
        return int(v)

    hidden = whole(require(cfg, "hidden_size", model), "hidden_size")
    layers = whole(require(cfg, "num_layers", model), "num_hidden_layers")
    nq = whole(require(cfg, "num_q_heads", model), "num_attention_heads")
    nkv = whole(require(cfg, "num_kv_heads", model), "num_key_value_heads")
    dh = head_dim(cfg, model)
    vocab = whole(require(cfg, "vocab_size", model), "vocab_size")
    experts = whole(require(cfg, "num_experts", model), "num_local_experts")
    top_k = whole(require(cfg, "top_k", model), "num_experts_per_tok")
    inner = whole(require_key(cfg, "moe_intermediate_size", model), "moe_intermediate_size")
    latent = whole(require_key(cfg, "moe_hidden_size", model), "moe_hidden_size")
    window = pick(cfg, "sliding_window")
    if top_k > experts:
        raise DeriveError(f"{model}: top-{top_k} routing over {experts} experts")
    if int(pick(cfg, "num_shared_experts") or 0):
        raise DeriveError(f"{model}: a shared expert, which this architecture's MoE never "
                          f"builds (model.py:407-511)")
    if not 0 < latent <= hidden:
        raise DeriveError(f"{model}: moe_hidden_size {latent} is not a narrowing of "
                          f"hidden_size {hidden}")
    attn_types = require_key(cfg, "layer_types", model)
    mlp_types = require_key(cfg, "mlp_layer_types", model)
    for key, vec in (("layer_types", attn_types), ("mlp_layer_types", mlp_types)):
        if len(vec) != layers:
            raise DeriveError(f"{model}: {key} has {len(vec)} entries for {layers} layers")
    unknown = set(attn_types) - {"sliding_attention", "full_attention"}
    if unknown:
        raise DeriveError(f"{model}: layer_types names {sorted(unknown)}")
    if set(mlp_types) != {"sparse"}:
        raise DeriveError(f"{model}: mlp_layer_types {sorted(set(mlp_types))}; every Muse "
                          f"Spark layer is an MoE, and a dense one is not priced here")
    if "sliding_attention" in attn_types and not window:
        raise DeriveError(f"{model}: sliding layers with no sliding_window")

    base = base_dtype(cfg, raw, model)
    act = DTYPE_WIDTHS[base]
    fp32 = DTYPE_WIDTHS["fp32"]

    # Which layers rotate (layer_rope_theta > 0, model.py:1087-1091@3b3ffc97), and so which
    # RoPE tables the target holds. A rotating target layer asks get_rope for an fp32 table
    # keyed by its theta (MuseSparkAttention, model.py:1202-1211@3b3ffc97), and get_rope
    # returns one table per key (_ROPE_DICT, rotary_embedding/__init__.py:27, 61-71@3b3ffc97),
    # so the target holds one table per distinct positive theta, not one a layer. A config
    # that states no vector rotates every layer at its single rope_theta; a vector of the
    # wrong length is refused.
    rope_theta = cfg.get("layer_rope_theta")
    if rope_theta is not None and len(rope_theta) != layers:
        raise DeriveError(f"{model}: layer_rope_theta has {len(rope_theta)} entries for {layers} layers")
    rope_tables = len({float(th) for th in rope_theta if th > 0}) if rope_theta is not None else 1
    max_positions = whole(require_key(cfg, "max_position_embeddings", model), "max_position_embeddings")

    # Which layers' experts the checkpoint quantizes. A layer the exclusion list names
    # keeps the base width; the rest carry the method's.
    quant = raw.get("quantization_config") or {}
    expert_fmt = None
    bf16_experts: set[int] = set()
    if quant:
        if str(quant.get("quant_method", "")).lower() != "modelopt":
            raise DeriveError(f"{model}: quant_method {quant.get('quant_method')!r}; this "
                              f"handler reads ModelOpt's layout")
        expert_fmt = QUANT_ALGOS.get(str(quant.get("quant_algo", "")).upper())
        if expert_fmt is None:
            raise DeriveError(f"{model}: quant_algo {quant.get('quant_algo')!r}")
        # The list vLLM reads (exclude_modules here), matched as vLLM matches it, against
        # the module names vLLM builds: MuseSparkForCausalLM's "model.layers.{i}" with
        # the MoE at ".feed_forward" (model.py:1501-1506) and its FusedMoE at ".experts"
        # (:672-680). The checkpoint's legacy modules_to_not_convert is not read. The
        # Omni WeightsMapper, which vLLM applies to the list (model_loader/utils.py:384),
        # rewrites only "model.language_model." and "model.layers.N.mlp..." spellings
        # (common/omni.py:44-76@3b3ffc97), which the committed list does not use.
        excluded = modelopt_exclusions(quant)
        bf16_experts = {i for i in range(layers) if modelopt_excluded(
            f"model.layers.{i}.feed_forward.experts", excluded)}
        # The attention projections and lm_head take the quant config and are quantized
        # unless the list names them (model.py:1179-1197; LlamaForCausalLM's
        # ParallelLMHead), and this handler prices them at the base width, so a list that
        # leaves them quantized is a layout it does not price. The router and the
        # pooler/unpooler are built without a quant config (model.py:467-474, 498-511).
        for what, where in (("attention", "model.layers.{}.self_attn.qkv_proj"),
                            ("attention", "model.layers.{}.self_attn.o_proj")):
            left = [i for i in range(layers)
                    if not modelopt_excluded(where.format(i), excluded)]
            if left:
                raise DeriveError(f"{model}: the ModelOpt list leaves {what} quantized on "
                                  f"layers {left}; this handler prices it at the base")
        if not modelopt_excluded("lm_head", excluded):
            raise DeriveError(f"{model}: the ModelOpt list leaves lm_head quantized; this "
                              f"handler prices it at the base")

    def gemm_at(role, n, k, dtype=None):
        node = gemm(role, n, k)
        if dtype:
            node["weight_dtype"] = dtype
        return node

    def traffic(role, nbytes):
        node = dict(norm(role), bytes_per_token=int(nbytes))
        return node

    def attention_nodes(win):
        # The target always projects Q, K, V and the output gate in one fused linear that
        # slices by head group and cannot replicate a KV head (use_o_gate is True off the
        # drafter, model.py:1094; MuseSparkQKVOGateParallelLinear asserts
        # total_num_kv_heads % tp_size == 0, common/layers.py:369-372@3b3ffc97).
        attn = {"op": "Attention", "holds_engine_kv": True, "kind": "swa" if win else "gqa", "n_q": nq,
                "n_kv": nkv, "d_h": dh, "kv_heads_not_replicated": True}
        if win:
            attn["window"] = int(win)
        # Unquantized in both checkpoints: ModelOpt excludes self_attn, so the attention
        # GEMMs carry the base width explicitly where the global width is the base anyway.
        return [
            traffic("input_norm", _muse_boundary_bytes(hidden, act)),
            gemm_at("qkv_gate_proj", 2 * (nq + nkv) * dh, hidden),
            # QK-norm and RoPE read and write Q and K once, fused with the cache insert,
            # whose record the attention's cache accounts for.
            traffic("qk_norm_rope", 2 * (nq + nkv) * dh * act),
            attn,
            # The per-head output norm and its sigmoid gate: read the output and the gate,
            # write the gated output.
            traffic("o_norm_gate", 3 * nq * dh * act),
            gemm_at("o_proj", hidden, nq * dh),
            collective("AllReduce", "attn_out"),
        ]

    def moe_nodes(expert_dtype):
        node = {"op": "GroupedGEMM", "shared": False, "role": "experts", "n": inner, "k": hidden,
                "experts": experts, "top_k": top_k, "latent_size": latent}
        if expert_dtype and expert_dtype != base:
            node["weight_dtype"] = expert_dtype
        rows = top_k * latent * act
        return [
            traffic("post_attn_norm", _muse_boundary_bytes(hidden, act)),
            gemm_at("router", experts, hidden, dtype="fp32"),
            # The pooler: the catalog's name for the projection into a latent MoE.
            gemm_at("routed_expert_down_proj", latent, hidden),
            traffic("pre_expert_norm", 2 * latent * act),
            node,
            collective("All2All", "moe_dispatch_combine"),
            dict(collective("AllReduce", "moe_route_rows"),
                 bytes_per_token=rows),
            # The finalize: read each route's row, norm and weight it, and write the sum.
            # It accumulates in fp32 but stores its output buffer's dtype
            # (fused_post_expert_finalize, layers/fused_moe/post_expert_norm.py:134-136@3b3ffc97;
            # the NVIDIA runner calls it, muse_spark/nvidia/muse_moe_runner.py:329), and that
            # buffer is allocated like the GEMM2 rows, at the activation width (_run_post_gemm2_hook,
            # model_executor/layers/fused_moe/modular_kernel.py:638-643@3b3ffc97).
            traffic("post_expert_norm", rows + latent * act),
            dict(collective("AllReduce", "moe_combine"),
                 bytes_per_token=latent * act),
            # The unpooler, back out of it.
            gemm_at("routed_expert_up_proj", hidden, latent),
        ]

    kinds, sequence, seen = [], [], set()
    for i, t in enumerate(attn_types):
        win = window if t == "sliding_attention" else None
        dtype = base if i in bf16_experts else expert_fmt
        kid = ("swa" if win else "full") + "_moe" + (
            "_" + base if expert_fmt and i in bf16_experts else "")
        sequence.append(kid)
        if kid in seen:
            continue
        seen.add(kid)
        nodes = attention_nodes(win) + moe_nodes(dtype)
        kinds.append({"id": kid, "nodes": nodes, "edges": chain(nodes)})

    embed = {"op": "Gather", "role": "embed_tokens", "rows": vocab,
             "row_bytes": hidden * act, "rows_per_token": 1,
             "out_bytes_per_token": hidden * act, "shard": "rows"}
    head = [traffic("final_norm", _muse_boundary_bytes(hidden, act)),
            gemm_at("lm_head", vocab, hidden)]
    extras = {
        "global": {
            "architecture": raw["architectures"][0],
            # max_position_embeddings with no RoPE scaling factor (rope_type default), so
            # vLLM's derived max_model_len is that value.
            "context_window": whole(require_key(cfg, "max_position_embeddings", model),
                                    "max_position_embeddings"),
            # What a pipeline stage hands the next: the fp32 residual stream alone, with
            # the residual folded into it and no separate residual tensor
            # (_make_empty_intermediate_tensors, model.py:1875-1886; the send carries
            # hidden_states and any captured aux states only, :1959-1966).
            "pipeline_boundary_bytes_per_token": hidden * fp32,
        },
        # A vocabulary-parallel lookup whose partials are all-reduced, then the target's
        # shared RoPE tables: fp32, head_dim wide (cos and sin halves), one row a position,
        # replicated, 1,048,576 x 64 x 4 B = 256 MiB each, one node holding every distinct
        # theta's table. The fused QK-norm and RoPE kernel that indexes them is the
        # qk_norm_rope node's, so they are resident only, stated once here for every
        # rotating layer, because a layer-kind node must launch work of its own.
        "embedding": [embed, collective("AllReduce", "embed_out")] + ([
            {"op": "Gather", "role": "rope_cos_sin_cache", "rows": rope_tables * max_positions,
             "row_bytes": dh * fp32, "resident_only": True}] if rope_tables else []),
        "head": head,
    }
    return kinds, compress(sequence), extras


def handler_muse_spark_dspark(cfg, raw, model):
    """Muse Spark's DSpark drafter, a checkpoint of its own (MuseSparkDSparkModel,
    vllm/models/muse_spark/nvidia/dspark.py@3b3ffc97), which a deployment names as its
    speculative draft_model.

    The graph is the drafter, and states itself as the speculator a kernel prices beside
    the target: num_hidden_layers dense Muse layers, each sliding-window only
    (global_attn_cfg, model.py:1226-1233@3b3ffc97), that draft block_size tokens in ONE pass;
    before it, the context stack over the target's scheduled tokens (the fc projection of
    the target's hidden states at target_layer_ids and its norm, then each layer's
    pre-norm and K/V projection and cache insert, _project_muse_context_kv and
    precompute_and_store_context_kv, dspark.py:205-250); after it, the final norm and the
    drafter's own lm_head (has_own_lm_head, dspark.py:281, 305-309); then the Markov head once
    per draft position (DSparkMarkovHead, qwen3_dspark.py:48-94), both of whose weights
    are replicated.

    NOT PRICED, each small: the drafter's token embedding, which it does not load and so
    reads from the target's table (load_weights drops model.embed_tokens, dspark.py:
    360-368); the confidence head, which adaptive verification alone consults; the
    output soft-cap. The context K/V projection reads a slice of each layer's
    qkv_gate_proj rows, which a separate node cannot alias at a different shape, so those
    rows' bytes are resident twice: 2 nkv d_h hidden per layer, 21 MiB a rank at TP8."""
    def whole(v, key):
        if isinstance(v, bool) or int(v) != v:
            raise DeriveError(f"{model}: {key} is {v!r}, not a whole number")
        return int(v)

    hidden = whole(require(cfg, "hidden_size", model), "hidden_size")
    layers = whole(require(cfg, "num_layers", model), "num_hidden_layers")
    nq = whole(require(cfg, "num_q_heads", model), "num_attention_heads")
    nkv = whole(require(cfg, "num_kv_heads", model), "num_key_value_heads")
    dh = head_dim(cfg, model)
    vocab = whole(require(cfg, "vocab_size", model), "vocab_size")
    # The draft MLP's width is intermediate_size_mlp, which vLLM's config computes from
    # the multiplier and does not read from the file (int(ffn_dim_multiplier *
    # hidden_size), configs/muse_spark.py:252@3b3ffc97, default multiplier 1.0 at :116;
    # LlamaMLP(intermediate_size=config.intermediate_size_mlp), model.py:1509-1515@3b3ffc97).
    mult = cfg.get("ffn_dim_multiplier", 1.0)
    if isinstance(mult, bool) or not isinstance(mult, (int, float)) or mult <= 0:
        raise DeriveError(f"{model}: ffn_dim_multiplier is {mult!r}")
    ffn = int(mult * hidden)
    window = whole(require(cfg, "sliding_window", model), "sliding_window")
    block = whole(require_key(cfg, "block_size", model), "block_size")
    markov = whole(require_key(cfg, "markov_rank", model), "markov_rank")
    targets = require_key(cfg, "target_layer_ids", model)
    target_hidden = whole(require_key(cfg, "target_hidden_size", model), "target_hidden_size")
    target_layers = whole(require_key(cfg, "target_num_hidden_layers", model),
                          "target_num_hidden_layers")
    if (cfg.get("moe") or {}).get("is_enabled"):
        raise DeriveError(f"{model}: an MoE drafter; this handler prices the dense one")
    if not targets or any(not 0 <= int(t) < target_layers for t in targets):
        raise DeriveError(f"{model}: target_layer_ids {targets} outside the target's "
                          f"{target_layers} layers")
    # The capture points the engine resolves for this drafter. Its config states the ids
    # twice, in dflash_config and at the top level, and vLLM reads dflash_config first and
    # adds one: target_layer_ids 13, 29, 45, 57, 61 are captured as 14, 30, 46, 58, 62, the
    # last being the final layer's output (eagle3_utils.py:107-111@v0.32.0). The drafter
    # concatenates one state per top-level id into its fc (nvidia/dspark.py:184, 202@3b3ffc97), so
    # the engine must capture exactly that many.
    aux_layers = draft_aux_hidden_state_layers(cfg, model, target_layers,
                                               states=len(targets))
    if set(cfg.get("layer_types") or ["sliding_attention"]) != {"sliding_attention"}:
        raise DeriveError(f"{model}: a full-attention draft layer")
    base = base_dtype(cfg, raw, model)
    act = DTYPE_WIDTHS[base]
    fp32 = DTYPE_WIDTHS["fp32"]

    def traffic(role, nbytes):
        node = dict(norm(role), bytes_per_token=int(nbytes))
        return node


    # A draft layer's attention projects through the fused [Q, K, V, O-gate] linear when its
    # configuration turns the output gate on (use_o_gate = config.use_attn_o_gate on the
    # drafter, nvidia/model.py:1094@3b3ffc97), which cannot replicate a KV head across ranks
    # (MuseSparkQKVOGateParallelLinear, common/layers.py:369-372@3b3ffc97); the qkv_gate_proj and
    # o_norm_gate nodes below price that gate, so the handler requires it.
    if not cfg.get("use_attn_o_gate", False):
        raise DeriveError(f"{model}: use_attn_o_gate is off, so the draft layers run the plain "
                          f"QKV projection and no output gate, which this handler does not price")
    attention = {"op": "Attention", "holds_engine_kv": True, "kind": "swa", "n_q": nq, "n_kv": nkv, "d_h": dh,
                 "window": window, "kv_heads_not_replicated": True}

    # Each draft layer builds its own RotaryEmbedding, in every engine build (the draft path keeps
    # it where vLLM PR 65206 shares the target's, MuseSparkAttention, model.py:1212-1224@3b3ffc97): a
    # cos/sin table of max_position_embeddings rows by head_dim values, fp32 when the config
    # computes the outer product in fp32 and the activation width otherwise, replicated and
    # resident (inference-sim/blis-substrate#378). A draft layer that skips RoPE
    # (every_n_layers_nope) is not priced here.
    rope_table = []
    if cfg.get("use_rope", True):
        if cfg.get("every_n_layers_nope") is not None:
            raise DeriveError(f"{model}: every_n_layers_nope; a draft layer without RoPE is not "
                              f"priced here")
        rope_width = fp32 if cfg.get("rope_use_fp32_in_outer_product", False) else act
        rope_table = [{"op": "Gather", "role": "rope_cos_sin_cache",
                       "rows": whole(require_key(cfg, "max_position_embeddings", model),
                                     "max_position_embeddings"),
                       "row_bytes": dh * rope_width, "resident_only": True}]

    layer = [
        traffic("input_norm", _muse_boundary_bytes(hidden, act)),
        gemm("qkv_gate_proj", 2 * (nq + nkv) * dh, hidden),
        traffic("qk_norm_rope", 2 * (nq + nkv) * dh * act),
        *rope_table,
        attention,
        traffic("o_norm_gate", 3 * nq * dh * act),
        gemm("o_proj", hidden, nq * dh),
        collective("AllReduce", "attn_out"),
        traffic("post_attn_norm", _muse_boundary_bytes(hidden, act)),
        gemm("mlp_gate_up", 2 * ffn, hidden),
        gemm("mlp_down", hidden, ffn),
        collective("AllReduce", "mlp_out"),
    ]
    context = [
        gemm("dspark_fc", hidden, target_hidden * len(targets)),
        traffic("dspark_hidden_norm", 2 * hidden * act),
    ]
    for d in range(layers):
        context += [
            traffic(f"dspark_context_norm_{d}", 2 * hidden * act),
            gemm(f"dspark_context_kv_{d}", 2 * nkv * dh, hidden),
            # The K norm, RoPE and the cache insert over the projected K and V.
            traffic(f"dspark_context_kv_insert_{d}", 2 * 2 * nkv * dh * act),
        ]
    kinds = [{"id": "dspark_layer", "nodes": layer, "edges": chain(layer)},
             {"id": "dspark_context", "nodes": context, "edges": chain(context)}]
    head = [traffic("final_norm", hidden * fp32 + hidden * act),
            gemm("lm_head", vocab, hidden)]
    extras = {
        "global": {"architecture": raw["architectures"][0]},
        "head": head,
        "speculator": {
            "method": "dspark",
            "num_spec_tokens": block,
            "drafting": "parallel_block",
            "stack": {"pattern": ["dspark_layer"], "repeat": layers},
            "context_stack": {"pattern": ["dspark_context"], "repeat": 1},
            "head": [traffic("dspark_final_norm", hidden * fp32 + hidden * act),
                     {**gemm("dspark_lm_head", vocab, hidden),
                      "aliases": "head.lm_head"}],
            "sequential_head": [
                {"op": "Gather", "role": "markov_w1", "rows": vocab,
                 "row_bytes": markov * act, "rows_per_token": 1,
                 "out_bytes_per_token": markov * act},
                gemm("markov_w2", vocab, markov),
            ],
            "aux_hidden_state_layers": aux_layers,
            # Each captured state is the target's fp32 residual stream, not one bf16
            # activation: the target keeps the stream in fp32 (residual_dtype,
            # nvidia/model.py:1743@3b3ffc97) and, at a capture point, appends either the stream
            # itself or norm_then_gated_residual of it (model.py:1948-1957), which returns
            # the stream's dtype (common/layers.py:276-286, 300-323; the fused kernel
            # allocates its output like the stream, common/ops/fused_rmsnorm.py:322-323).
            "aux_hidden_state_bytes_per_token": target_hidden * fp32,
        },
    }
    return kinds, {"pattern": ["dspark_layer"], "repeat": layers}, extras


# Draft tokens per block for a K3 DSpark drafter whose configuration states none. The engine
# takes num_speculative_tokens from the deployment and, where it gives none, from the draft
# config's block_size or dspark_block_size (config/speculative.py:1481-1488@v0.32.0), and
# Inferact/Kimi-K3-DSpark's config.json names neither. Its model card, at the pinned revision,
# says the draft is "drafting 7 tokens in a single parallel pass" and reports acceptance "with
# 7 speculative tokens"; that is recorded here per drafter, with the card as its source, rather
# than defaulted. A deployment that sets another count prices that many positions.
K3_DSPARK_BLOCKS = {
    "kimi-k3-dspark": 7,
}


def handler_k3_dspark(cfg, raw, model):
    """The dense MLA DSpark drafter of the Kimi-K3 family (K3DSparkModel,
    vllm/models/kimi_k3/nvidia/dspark_mla.py@v0.32.0; unchanged in structure at v0.34.0rc0),
    a checkpoint of its own that a deployment names as its speculative draft_model.

    The graph is the drafter, stated as the speculator a kernel prices beside the target.
    num_hidden_layers dense layers, each Kimi-K3's own latent attention (MultiHeadLatentAttention
    with no output gate, no NoPE and no QK norm, the three things K3DSparkConfig refuses) and
    a KimiMLP, draft a block of num_spec_tokens positions per request in ONE parallel pass
    (anchor-as-first: N query tokens, not 1 + N). Before it, the context stack runs over every
    token the target schedules: context_proj of the target's hidden states at target_layer_ids
    (a ReplicatedLinear over one state per captured layer, :150-157), its norm, and the
    cross-layer context_kv_proj, one GEMM of [kv_lora_rank + qk_rope_head_dim] rows per draft
    layer (disable_tp, :175-187) followed by the K norm, RoPE and the cache insert
    (_precompute_fused_context_kv, :263-372). After it come the final norm, the target's lm_head
    and, once per draft position, the Markov head (DSparkMarkovHead, qwen3_dspark.py:48-94).

    The captured states are the config's target_layer_ids plus one, in the engine's convention
    (get_eagle3_aux_layers_from_config, eagle3_utils.py:100-137, the dense-DSpark branch).

    NOT PRICED, each small or outside the graph:
      * the token embedding and the lm_head, which the drafter does not load and shares with
        the target (has_own_lm_head False, load_dspark_model aliases them; the mapper drops
        embed_tokens and lm_head from the checkpoint, :435-447). The graph states an lm_head
        because a drafter graph is validated as a model, and its speculator says
        shares_target_head, so withDrafter keeps the head as an alias of the target's and the
        table is resident once; the token embedding is not priced;
      * the confidence head (`proj`, input hidden_size + markov_rank), loaded and consulted by
        adaptive verification alone;
      * the context K/V projection's weights are the layers' kv_a_proj_with_mqa rows loaded a
        second time (_duplicate_context_kv_weights, :39-58): resident twice, which one node
        cannot alias at a different shape."""
    def whole(v, key):
        if isinstance(v, bool) or int(v) != v:
            raise DeriveError(f"{model}: {key} is {v!r}, not a whole number")
        return int(v)

    hidden = whole(require(cfg, "hidden_size", model), "hidden_size")
    layers = whole(require(cfg, "num_layers", model), "num_hidden_layers")
    vocab = whole(require(cfg, "vocab_size", model), "vocab_size")
    markov = whole(require_key(cfg, "markov_rank", model), "markov_rank")
    targets = require_key(cfg, "target_layer_ids", model)
    target_hidden = whole(require_key(cfg, "target_hidden_size", model), "target_hidden_size")
    target_layers = whole(require_key(cfg, "target_num_hidden_layers", model),
                          "target_num_hidden_layers")
    kv_lora = whole(require(cfg, "kv_lora_rank", model), "kv_lora_rank")
    rope = whole(require(cfg, "qk_rope_head_dim", model), "qk_rope_head_dim")
    # K3DSparkConfig raises for each of these (configs/k3_dspark.py:33-72@v0.32.0).
    for key in ("mla_use_nope", "mla_use_output_gate", "mla_use_qk_norm", "dspark_bonus_anchor"):
        if cfg.get(key):
            raise DeriveError(f"{model}: {key} is set; vLLM's MLA DSpark does not support it")
    if not cfg.get("q_lora_rank"):
        raise DeriveError(f"{model}: no q_lora_rank; vLLM's MLA DSpark does not support it")
    if int(cfg.get("draft_vocab_size") or vocab) != vocab:
        raise DeriveError(f"{model}: draft_vocab_size differs from vocab_size, which vLLM's "
                          f"MLA DSpark refuses when it shares the target's lm_head")
    if whole(cfg.get("num_target_layers", -1), "num_target_layers") != len(targets):
        raise DeriveError(f"{model}: num_target_layers {cfg.get('num_target_layers')} for "
                          f"{len(targets)} target_layer_ids; vLLM refuses the mismatch")
    # Not read by the draft model, so a config that turns one on describes another drafter.
    if int(cfg.get("n_routed_experts") or 0):
        raise DeriveError(f"{model}: routed experts in a drafter this handler prices as dense")
    if cfg.get("hidden_act", "silu") != "silu":
        raise DeriveError(f"{model}: hidden_act {cfg.get('hidden_act')!r}; the draft's KimiMLP "
                          f"is built without the SiTU betas")
    if cfg.get("sliding_window") or cfg.get("use_sliding_window") or set(
            cfg.get("layer_types") or ["full_attention"]) != {"full_attention"}:
        raise DeriveError(f"{model}: a sliding-window draft layer, which this handler does not "
                          f"price")
    if cfg.get("sample_from_anchor", True) is not True:
        raise DeriveError(f"{model}: sample_from_anchor is off, so the block takes 1 + N query "
                          f"tokens, which this handler does not price")
    if cfg.get("markov_head_type", "vanilla") != "vanilla":
        raise DeriveError(f"{model}: markov_head_type {cfg.get('markov_head_type')!r}; only the "
                          f"vanilla DSparkMarkovHead is built")
    block = cfg.get("block_size", cfg.get("dspark_block_size", K3_DSPARK_BLOCKS.get(model)))
    if block is None:
        raise DeriveError(f"{model}: the configuration states no block_size, and K3_DSPARK_BLOCKS "
                          f"records none for this drafter")
    block = whole(block, "block_size")
    if not targets or any(not 0 <= int(t) < target_layers for t in targets):
        raise DeriveError(f"{model}: target_layer_ids {targets} outside the target's "
                          f"{target_layers} layers")
    aux_layers = draft_aux_hidden_state_layers(cfg, model, target_layers, states=len(targets))
    base = base_dtype(cfg, raw, model)
    act = DTYPE_WIDTHS[base]

    def traffic(role, nbytes):
        node = dict(norm(role), bytes_per_token=int(nbytes))
        return node


    layer = attention_block(cfg, model, hidden, raw=raw)
    layer += [norm("post_attn_norm"), *dense_mlp(cfg, model, hidden),
              collective("AllReduce", "mlp_out")]
    # One KV-only GEMM over the five layers' latents, then, per token and layer, the K norm
    # (read and write kv_lora_rank), RoPE on the rope dims (read and write), and the insert of
    # the normed latent and rope (read) into the cache (its own bytes are the cache's).
    latent_bytes = layers * (2 * kv_lora + 2 * rope + (kv_lora + rope)) * act
    context = [
        gemm("dspark_fc", hidden, target_hidden * len(targets)),
        traffic("dspark_hidden_norm", 2 * hidden * act),
        gemm("dspark_context_kv", layers * (kv_lora + rope), hidden),
        traffic("dspark_context_kv_insert", latent_bytes),
    ]
    kinds = [{"id": "dspark_layer", "nodes": layer, "edges": chain(layer)},
             {"id": "dspark_context", "nodes": context, "edges": chain(context)}]
    head = [norm("final_norm"), gemm("lm_head", vocab, hidden)]
    extras = {
        "global": {"architecture": raw["architectures"][0]},
        "head": head,
        "speculator": {
            "method": "dspark",
            "num_spec_tokens": block,
            "drafting": "parallel_block",
            # The checkpoint ships no lm_head, and the engine loads a head into the draft
            # only when the weights hold one (has_own_lm_head): the draft reads the target's.
            "shares_target_head": True,
            "stack": {"pattern": ["dspark_layer"], "repeat": layers},
            "context_stack": {"pattern": ["dspark_context"], "repeat": 1},
            "head": [norm("dspark_final_norm"),
                     {**gemm("dspark_lm_head", vocab, hidden),
                      "aliases": "head.lm_head"}],
            "sequential_head": [
                {"op": "Gather", "role": "markov_w1", "rows": vocab,
                 "row_bytes": markov * act, "rows_per_token": 1,
                 "out_bytes_per_token": markov * act},
                gemm("markov_w2", vocab, markov),
            ],
            "aux_hidden_state_layers": aux_layers,
        },
    }
    return kinds, {"pattern": ["dspark_layer"], "repeat": layers}, extras


# The target an EAGLE3 drafter checkpoint is served with, for a drafter whose configuration
# names no capture layers. The engine then asks the TARGET model for its default
# (get_eagle3_aux_layers_from_config returns None, and the target's
# SupportsEagle3.get_eagle3_default_aux_hidden_state_layers answers: layers
# (2, n // 2, n - 3) of its n decoder layers, vllm/model_executor/models/interfaces.py:
# 1712-1733@v0.32.0; MiniMaxM3SparseForCausalLM does not override it, minimax_m3/nvidia/
# model.py:1042@v0.32.0, which records captures as idx + 1, :909-911). The default depends on
# the target's depth, which a drafter's configuration does not state, so it is recorded per
# drafter here rather than defaulted, with the catalog targets whose depth it is. A test holds
# the depth to each target's committed configuration.
EAGLE3_TARGETS = {
    "minimax-m3-eagle3": {"targets": ["minimax-m3", "minimax-m3-mxfp8", "minimax-m3-nvfp4"],
                          "layers": 60},
    "minimax-m3-eagle3-gqa": {"targets": ["minimax-m3", "minimax-m3-mxfp8", "minimax-m3-nvfp4"],
                              "layers": 60},
}


# The dflash_config keys a DFlash2 drafter's configuration may state, each read by the engine's
# DFlash2 model (vLLM model_executor/models/qwen3_dflash2.py@3b3ffc97 and the
# qwen3_dflash.py it extends) and by this handler, or read by the engine and not changing what is
# priced (final_logit_softcapping and output_multiplier scale the candidate logits;
# input_embedding_scale scales the embedding output). attention_mode is the exception: vLLM
# at 3b3ffc97 does not read it and builds GQA attention whatever it says; the handler reads it only to
# refuse an MLA drafter, whose weights that GQA attention could not load. Any other key changes the draft: causal,
# use_swa, swa_window_size, attention_sink_bias and attention_value_scale change the attention
# (_resolve_layer_attention and DFlashQwen3DecoderLayer, qwen3_dflash.py:88-99, 139-189,
# 351-380), and
# a key the engine does not know may be one a later release reads. Each is refused.
DFLASH2_KEYS = frozenset({
    "attention_mode", "block_size", "conv_group_size", "conv_kernel_size",
    "final_logit_softcapping", "input_embedding_scale", "mask_token_id", "output_multiplier",
    "selector_rank", "selector_top_k", "target_layer_ids",
})

# The bytes a token of one captured target state, for a DFlash2 drafter whose target captures
# more than one hidden-width activation. The drafter's configuration does not name its target,
# so this is recorded per drafter entry, with the target's code as the source. Muse Spark keeps
# its residual stream in fp32 (residual_dtype = torch.float32,
# vllm/models/muse_spark/nvidia/model.py:1531@v0.33.0) and appends that stream at each capture
# point (:1705-1722), 4 x hidden_size bytes; its DSpark drafter states the same.
DFLASH2_TARGET_STATE_BYTES = {
    "muse-spark-open-dflash2": ("fp32", 8192),
}


def handler_dflash2(cfg, raw, model):
    """A DFlash2 drafter (architecture DFlash2DraftModel, served by DFlash2Qwen3ForCausalLM,
    vLLM v0.33.0 model_executor/models/qwen3_dflash2.py, registry.py:666), a checkpoint of its
    own that a deployment names as its speculative draft model with method dflash.

    The graph is the drafter, and states itself as the speculator a kernel prices beside the
    target. num_hidden_layers DFlash layers (DFlash2Qwen3DecoderLayer, qwen3_dflash2.py:
    229-287): the input norm; the attention-side grouped convolution's prepare, whose
    kernel_projection is a replicated linear of 2 x conv_kernel_size x (hidden /
    conv_group_size) rows (DFlashGroupedConv, :170-227), and the convolution over the block;
    the Qwen3 attention, a fused QKV projection, per-head Q and K norms and RoPE, the
    attention and o_proj (DFlashQwen3Attention, qwen3_dflash.py:159-296); the convolution's
    finish; the post-attention norm and the MLP's convolution prepare; the SwiGLU MLP of
    intermediate_size (Qwen2MLP); the MLP convolution's finish. The stack runs ONCE a step over
    the block (parallel drafting, config/speculative.py:1581-1582). Every layer is
    sliding-window attention over sliding_window tokens; a configuration whose is_causal is
    false makes it non-causal (_dflash_layer_causal, qwen3_dflash.py:62-73), so each query
    reads its window plus the whole query block: the bonus token and the deployment's
    num_speculative_tokens mask tokens (DFlash2's convolution block, qwen3_dflash2.py:250-256).
    The graph states that span at the checkpoint's dflash_config.block_size, the block it was
    trained on; a deployment drafting another count reads a span that differs by the difference.

    Before the pass, the context stack runs over the target's scheduled tokens: the fc
    projection of one captured state per target_layer_ids entry (a replicated linear,
    _get_dflash_fc_input_size, qwen3_dflash.py:84-95), the hidden norm, ONE projection of every
    layer's K and V (the layers' K and V rows concatenated after loading, _build_context_kv_buffers,
    qwen3_dflash.py:505-534, so those rows are resident twice), and each layer's K norm, RoPE and
    cache insert (precompute_and_store_context_kv, :633-708). After the pass: the final norm and
    the target's lm_head over the block, then the candidate selector (CandidateSelector,
    qwen3_dflash2.py:314-358): a replicated projection of the hidden state to selector_rank, and
    the predecessor and successor codebook rows of the selector_top_k candidates a position.

    NOT PRICED, each small: the token lookup, which reads the target's table (the checkpoint
    ships no embed_tokens); the convolutions' base kernels and the norms' weight vectors; the
    edge scores, top_k x top_k x selector_rank multiply-adds a position, and the walk over them.
    THE HEAD IS THE TARGET'S: the checkpoint ships no lm_head (has_own_lm_head is not set), so the
    graph states one lm_head, as every graph must, aliased to the target's.

    attention_mode mla (an MLA DFlash2 drafter) is refused: v0.33.0's DFlash attention builds a
    QKV projection over head_dim and has no latent-attention path, and SGLang v0.5.23's
    (python/sglang/srt/models/dflash.py DFlashAttention) has none either, so neither pinned
    engine runs such a checkpoint (inference-sim/inference-sim#2447, inference-sim/inference-sim#2400)."""
    def whole(v, key):
        if isinstance(v, bool) or not isinstance(v, int):
            raise DeriveError(f"{model}: {key} is {v!r}, not a whole number")
        return v

    def positive(v, key):
        if whole(v, key) < 1:
            raise DeriveError(f"{model}: {key} is {v}; this architecture needs at least 1")
        return v

    draft = cfg.get("dflash_config")
    if not isinstance(draft, dict):
        raise DeriveError(f"{model}: no dflash_config; the engine reads the convolution, the "
                          f"selector and the capture layers from it")
    mode = draft.get("attention_mode", "gqa")
    if mode != "gqa":
        raise DeriveError(f"{model}: dflash_config.attention_mode is {mode!r}, an MLA DFlash "
                          f"drafter, which neither pinned engine supports: vLLM's DFlash "
                          f"attention is GQA only (qwen3_dflash.py:192-331@3b3ffc97), and SGLang "
                          f"v0.5.23's is too (srt/models/dflash.py DFlashAttention@297e54fd); SGLang "
                          f"serves MLA drafts only after that release "
                          f"(inference-sim/inference-sim#2447, inference-sim/inference-sim#2400)")
    unread = sorted(set(draft) - DFLASH2_KEYS)
    if unread:
        raise DeriveError(f"{model}: dflash_config states {unread}, which this handler does not "
                          f"read; each changes the draft the engine builds")
    # vLLM reads sample_from_anchor from dflash_config (refused above as an unread key) or, absent
    # there, from the top level of the config (DFlashSpeculatorConfig.sample_from_anchor,
    # vllm/v1/worker/gpu/spec_decode/dflash/config.py:72-102@3b3ffc97). True is the anchor-first
    # layout, K query rows a request (num_query_tokens, :104-107); the graph and the engine's plan
    # state the fill-in layout, the bonus token and K mask tokens, K + 1 rows. So only an absent or
    # false top-level value is the draft priced here.
    if "sample_from_anchor" in cfg and cfg["sample_from_anchor"] is not False:
        raise DeriveError(f"{model}: sample_from_anchor is {cfg['sample_from_anchor']!r}; vLLM then "
                          f"drafts anchor-first, K query rows a request rather than the fill-in "
                          f"block's K + 1 (dflash/config.py:72-107@3b3ffc97), which this handler "
                          f"does not price")
    hidden = whole(require(cfg, "hidden_size", model), "hidden_size")
    layers = positive(require(cfg, "num_layers", model), "num_hidden_layers")
    nq = whole(require(cfg, "num_q_heads", model), "num_attention_heads")
    nkv = whole(require(cfg, "num_kv_heads", model), "num_key_value_heads")
    dh = head_dim(cfg, model)
    vocab = whole(require(cfg, "vocab_size", model), "vocab_size")
    ffn = positive(require(cfg, "ffn_size", model), "intermediate_size")
    if cfg.get("draft_vocab_size", vocab) != vocab:
        raise DeriveError(f"{model}: draft_vocab_size differs from vocab_size; the engine then maps "
                          f"draft ids to target ids, which this handler does not price")
    if cfg.get("attention_bias"):
        raise DeriveError(f"{model}: attention_bias is set; this handler prices bias-free projections")
    taps = positive(draft.get("conv_kernel_size"), "dflash_config.conv_kernel_size")
    group = positive(draft.get("conv_group_size"), "dflash_config.conv_group_size")
    if hidden % group:
        raise DeriveError(f"{model}: conv_group_size {group} does not divide hidden_size {hidden}, "
                          f"which the engine refuses (qwen3_dflash2.py:182-185)")
    rank = positive(draft.get("selector_rank"), "dflash_config.selector_rank")
    top_k = positive(draft.get("selector_top_k"), "dflash_config.selector_top_k")
    block = positive(draft.get("block_size"), "dflash_config.block_size")
    if not 0 <= whole(draft.get("mask_token_id"), "dflash_config.mask_token_id") < vocab:
        raise DeriveError(f"{model}: the mask token is outside the vocabulary")
    layer_types = cfg.get("layer_types")
    if layer_types is None or len(layer_types) != layers or set(layer_types) != {"sliding_attention"}:
        raise DeriveError(f"{model}: layer_types {layer_types!r}; this handler prices a draft whose "
                          f"every layer is sliding-window attention")
    window = positive(require(cfg, "sliding_window", model), "sliding_window")
    if cfg.get("is_causal") is not False:
        raise DeriveError(f"{model}: is_causal is {cfg.get('is_causal')!r}; this handler prices the "
                          f"non-causal draft, whose queries read the whole block")
    target_layers = whole(require_key(cfg, "num_target_layers", model), "num_target_layers")
    targets = draft.get("target_layer_ids") or ()
    target_hidden = whole(cfg.get("target_hidden_size") or hidden, "target_hidden_size")
    aux_layers = draft_aux_hidden_state_layers(cfg, model, target_layers, states=len(targets))
    base = base_dtype(cfg, raw, model)
    if raw_quant(cfg, model) or raw_quant(raw, model):
        raise DeriveError(f"{model}: a quantized DFlash2 checkpoint; this handler prices the "
                          f"unquantized one")
    act = DTYPE_WIDTHS[base]
    groups = hidden // group

    def traffic(role, nbytes):
        node = dict(norm(role), bytes_per_token=int(nbytes))
        return node


    def conv(side):
        # One kernel projection a convolution, then its taps over the block, read and written
        # at hidden width (_grouped_conv, qwen3_dflash2.py:144-167).
        return [gemm(f"{side}_conv_kernel_projection", 2 * taps * groups, hidden),
                traffic(f"{side}_conv_prepare", 2 * hidden * act)]

    attention = {"op": "Attention", "holds_engine_kv": True, "kind": "swa", "n_q": nq,
                 "n_kv": nkv, "d_h": dh, "window": window + block}
    layer = [
        norm("input_norm"),
        *conv("attention"),
        gemm("qkv_proj", (nq + 2 * nkv) * dh, hidden),
        # The per-head Q and K norms and RoPE over q and k.
        traffic("qk_norm_rope", 2 * (nq + nkv) * dh * act),
        attention,
        gemm("o_proj", hidden, nq * dh),
        collective("AllReduce", "attn_out"),
        traffic("attention_conv_finish", 2 * hidden * act),
        norm("post_attn_norm"),
        *conv("mlp"),
        gemm("mlp_gate_up", 2 * ffn, hidden),
        gemm("mlp_down", hidden, ffn),
        collective("AllReduce", "mlp_out"),
        traffic("mlp_conv_finish", 2 * hidden * act),
    ]
    context = [
        gemm("dflash_fc", hidden, target_hidden * len(targets)),
        traffic("dflash_hidden_norm", 2 * hidden * act),
        gemm("dflash_context_kv", layers * 2 * nkv * dh, hidden),
    ]
    for d in range(layers):
        # The K norm, RoPE and the cache insert over the projected K and V.
        context.append(traffic(f"dflash_context_kv_insert_{d}", 2 * 2 * nkv * dh * act))
    kinds = [{"id": "dflash_layer", "nodes": layer, "edges": chain(layer)},
             {"id": "dflash_context", "nodes": context, "edges": chain(context)}]
    head = [traffic("final_norm", 2 * hidden * act),
            gemm("lm_head", vocab, hidden)]
    speculator = {
        # dflash has no default draft length (config/speculative.py:1614-1618 refuses a
        # deployment that states none), so the graph states 1, the least a deployment can.
        "method": "dflash",
        "num_spec_tokens": 1,
        "drafting": "parallel_block",
        "shares_target_head": True,
        "stack": {"pattern": ["dflash_layer"], "repeat": layers},
        "context_stack": {"pattern": ["dflash_context"], "repeat": 1},
        "head": [traffic("dflash_final_norm", 2 * hidden * act),
                 {**gemm("dflash_lm_head", vocab, hidden),
                  "aliases": "head.lm_head"},
                 gemm("selector_hidden_projection", rank, hidden),
                 {"op": "Gather", "role": "selector_codebooks", "rows": 2 * vocab,
                  "row_bytes": rank * act, "rows_per_token": 2 * top_k,
                  "out_bytes_per_token": 2 * top_k * rank * act}],
        "aux_hidden_state_layers": aux_layers,
    }
    wider = DFLASH2_TARGET_STATE_BYTES.get(model)
    if wider:
        dtype, width = wider
        if width != target_hidden:
            raise DeriveError(f"{model}: the recorded target width {width} is not the fc's "
                              f"{target_hidden}")
        speculator["aux_hidden_state_bytes_per_token"] = width * DTYPE_WIDTHS[dtype]
    extras = {"global": {"architecture": raw["architectures"][0]}, "head": head,
              "speculator": speculator}
    return kinds, {"pattern": ["dflash_layer"], "repeat": layers}, extras


def eagle3_default_aux_layers(layers: int) -> list[int]:
    """The capture layers vLLM's SupportsEagle3 default gives a target of `layers` layers."""
    return sorted({2, layers // 2, layers - 3})


def handler_llama_eagle3(cfg, raw, model):
    """An EAGLE3 drafter on the Llama architecture (LlamaForCausalLMEagle3,
    vllm/model_executor/models/llama_eagle3.py@v0.32.0), a checkpoint of its own that a
    deployment names as its speculative draft_model.

    The drafter has its own token embedding and its own lm_head (both are loaded when the
    checkpoint holds them, load_weights :411-470, and Inferact/MiniMax-M3-EAGLE3 holds both,
    from its safetensors header). It reads one hidden state per captured target layer
    (num_aux_hidden_states, else the length of eagle_config.eagle_aux_hidden_state_layer_ids,
    else 3, :210-216); each is normalised by its own RMSNorm when fc_norm is set (:230-243,
    combine_hidden_states :395-413) and the concatenation is projected to hidden_size by a
    replicated fc. Its one decoder layer takes the token embedding and that projected state
    side by side: the embedding through input_layernorm, the state through hidden_norm, and
    qkv_proj reads their concatenation, 2 x hidden_size wide (:79-92, :111-120). Attention is
    full, the MLP gated; the final norm and the lm_head follow (:251-253, :322-349).

    NOT PRICED: the first draft pass runs the layer over a row count the engine decides (every
    token the target scheduled, or one per request); the schema states that work as the
    context stack only for the fc projection. The engine states the count in the pool's plan
    (plan.DraftPolicy.FirstPassRows and PassRequests) and the kernel refuses a deployment that
    speculates through this drafter without it (draft_passes_unstated; https://github.com/inference-sim/blis-schemas/issues/60). The
    vocabulary mapping a drafter with
    draft_vocab_size != vocab_size carries (draft_id_to_target_id) is refused rather than
    priced as free."""
    def whole(v, key):
        if isinstance(v, bool) or int(v) != v:
            raise DeriveError(f"{model}: {key} is {v!r}, not a whole number")
        return int(v)

    hidden = whole(require(cfg, "hidden_size", model), "hidden_size")
    layers = whole(require(cfg, "num_layers", model), "num_hidden_layers")
    nq = whole(require(cfg, "num_q_heads", model), "num_attention_heads")
    nkv = whole(require(cfg, "num_kv_heads", model), "num_key_value_heads")
    dh = head_dim(cfg, model)
    ffn = whole(require(cfg, "ffn_size", model), "intermediate_size")
    vocab = whole(require(cfg, "vocab_size", model), "vocab_size")
    if layers != 1:
        raise DeriveError(f"{model}: {layers} draft layers; this handler prices the one-layer "
                          f"EAGLE3 drafter (layers after the first read only the hidden state)")
    # A drafter that predicts over a reduced vocabulary (draft_vocab_size < vocab_size) stores an lm_head of
    # that width ([draft_vocab_size, hidden_size]) and a d2t tensor that maps each drafted id back to the
    # target's (one index per drafted token, no node of its own). Its embedding is the target's, over the
    # full vocabulary. A drafter with no reduced vocabulary shares the target's head as before.
    draft_vocab = whole(cfg.get("draft_vocab_size", vocab), "draft_vocab_size")
    if not 0 < draft_vocab <= vocab:
        raise DeriveError(f"{model}: draft_vocab_size {draft_vocab} is outside (0, vocab_size {vocab}]")
    if cfg.get("sliding_window") or cfg.get("use_sliding_window"):
        raise DeriveError(f"{model}: a sliding-window EAGLE3 layer; this handler prices full attention")
    if cfg.get("attention_bias"):
        raise DeriveError(f"{model}: attention_bias is on, so the qkv projection carries a bias "
                          f"this handler does not price")
    if cfg.get("norm_before_fc") or (cfg.get("eagle_config") or {}).get("norm_before_fc"):
        raise DeriveError(f"{model}: norm_before_fc adds an RMSNorm over the concatenated states "
                          f"that this handler does not price")
    eagle = cfg.get("eagle_config") or {}
    if eagle.get("use_aux_hidden_state") is False:
        raise DeriveError(f"{model}: use_aux_hidden_state is off, so the drafter has no fc")
    ids = eagle.get("eagle_aux_hidden_state_layer_ids")
    states = cfg.get("num_aux_hidden_states") or (len(ids) if ids else 3)
    target_hidden = whole(cfg.get("target_hidden_size", hidden), "target_hidden_size")
    if cfg.get("eagle_aux_hidden_state_layer_ids") or eagle.get("eagle_aux_hidden_state_layer_ids") \
            or cfg.get("dflash_config") or eagle.get("layer_ids"):
        aux = draft_aux_hidden_state_layers({**cfg, **eagle}, model, 10**9, states=states)
    else:
        target = EAGLE3_TARGETS.get(model)
        if target is None:
            raise DeriveError(f"{model}: the drafter names no target layers to read and no "
                              f"target is recorded for it in EAGLE3_TARGETS, so the engine's "
                              f"default for the target cannot be resolved")
        aux = eagle3_default_aux_layers(target["layers"])
        if len(aux) != states:
            raise DeriveError(f"{model}: the target's default captures {len(aux)} states {aux} "
                              f"and the drafter's input projection takes {states}")
    base = base_dtype(cfg, raw, model)
    act = DTYPE_WIDTHS[base]
    fc_in = target_hidden * states

    def traffic(role, nbytes):
        node = dict(norm(role), bytes_per_token=int(nbytes))
        return node


    attn = {"op": "Attention", "holds_engine_kv": True, "kind": "gqa", "n_q": nq, "n_kv": nkv, "d_h": dh}
    layer = [
        traffic("input_norm", 2 * hidden * act),
        traffic("hidden_norm", 2 * hidden * act),
        gemm("qkv_proj", (nq + 2 * nkv) * dh, 2 * hidden),
        attn,
        gemm("o_proj", hidden, nq * dh),
        collective("AllReduce", "attn_out"),
        traffic("post_attn_norm", 2 * hidden * act),
        gemm("mlp_gate_up", 2 * ffn, hidden),
        gemm("mlp_down", hidden, ffn),
        collective("AllReduce", "mlp_out"),
    ]
    context = []
    if cfg.get("fc_norm"):
        # One RMSNorm per captured state, over target_hidden_size each.
        context.append(traffic("eagle3_fc_norm", 2 * fc_in * act))
    context.append(gemm("eagle3_fc", hidden, fc_in))
    kinds = [{"id": "eagle3_layer", "nodes": layer, "edges": chain(layer)},
             {"id": "eagle3_context", "nodes": context, "edges": chain(context)}]
    embed = [{"op": "Gather", "role": "embed_tokens", "rows": vocab, "row_bytes": hidden * act,
              "rows_per_token": 1, "out_bytes_per_token": hidden * act, "shard": "rows"},
             collective("AllReduce", "embed_out")]
    head = [traffic("final_norm", 2 * hidden * act),
            gemm("lm_head", draft_vocab, hidden)]
    spec_embed = [dict(embed[0], role="eagle3_embed_tokens", aliases="embedding.embed_tokens"),
                  collective("AllReduce", "eagle3_embed_out")]
    head_node = {**gemm("eagle3_lm_head", draft_vocab, hidden)}
    if draft_vocab == vocab:
        head_node["aliases"] = "head.lm_head"
    extras = {
        "global": {"architecture": raw["architectures"][0]},
        "embedding": embed,
        "head": head,
        "head_vocab_size": draft_vocab,
        "speculator": {
            "method": "eagle3",
            # One token per pass: the drafter runs autoregressively, once per drafted token,
            # and the deployment's num_speculative_tokens says how many passes.
            "num_spec_tokens": 1,
            "embedding": spec_embed,
            "stack": {"pattern": ["eagle3_layer"], "repeat": layers},
            "context_stack": {"pattern": ["eagle3_context"], "repeat": 1},
            "head": [traffic("eagle3_final_norm", 2 * hidden * act), head_node],
            "aux_hidden_state_layers": aux,
        },
    }
    return kinds, {"pattern": ["eagle3_layer"], "repeat": layers}, extras


# --- Gemma 4 --------------------------------------------------------------------
# Every citation below is vllm-project/vllm v0.33.0 unless it says otherwise. vLLM builds
# Gemma4ForConditionalGeneration's text decoder as Gemma4ForCausalLM over text_config
# (model_executor/models/gemma4_mm.py:1144-1150); the vision and audio towers are not
# priced, which the graph records as modality text_decoder_of_multimodal.
GEMMA4_LAYER_TYPES = ("sliding_attention", "full_attention")

# The open issue each refused Gemma 4 feature cites (X28).
GEMMA4_GAP = "inference-sim/inference-sim#2471"


def gemma4_layer_shapes(cfg: dict[str, Any], model: str) -> list[tuple[str, int, int]]:
    """(layer type, KV heads, head dim) for every decoder layer, as vLLM sizes it.

    vLLM reads each layer's head_dim and num_key_value_heads from per_layer_config
    (models/gemma4.py:577-580), which transformers fills for the full-attention layers only:
    head_dim = global_head_dim, and num_key_value_heads = num_global_key_value_heads where
    attention_k_eq_v is set (configuration_gemma4.py:210-222 in transformers 5.20.2, the
    version vLLM v0.33.0's requirements admit). A sliding layer keeps the top-level
    head_dim and num_key_value_heads."""
    layers = int(require(cfg, "num_layers", model))
    types = require_key(cfg, "layer_types", model)
    if len(types) != layers:
        raise DeriveError(f"{model}: layer_types has {len(types)} entries for {layers} layers")
    unknown = sorted(set(types) - set(GEMMA4_LAYER_TYPES))
    if unknown:
        raise DeriveError(f"{model}: layer_types names {unknown}; a Gemma 4 layer is "
                          f"sliding_attention or full_attention")
    sliding_dh = int(require_key(cfg, "head_dim", model))
    sliding_kv = int(require(cfg, "num_kv_heads", model))
    full_dh = int(require_key(cfg, "global_head_dim", model))
    full_kv = sliding_kv
    if cfg.get("attention_k_eq_v") and cfg.get("num_global_key_value_heads") is not None:
        full_kv = int(cfg["num_global_key_value_heads"])
    return [(t, full_kv, full_dh) if t == "full_attention" else (t, sliding_kv, sliding_dh)
            for t in types]


def gemma4_refuse_unpriced(cfg: dict[str, Any], model: str) -> None:
    """Refuse the Gemma 4 features no node of this handler prices (GEMMA4_GAP)."""
    if int(cfg.get("hidden_size_per_layer_input") or 0) > 0:
        # A second vocabulary table, a model-level projection, and a gate, projection and
        # norm in every layer (gemma4.py:673-706, 1014-1067).
        raise DeriveError(f"{model}: hidden_size_per_layer_input "
                          f"{cfg['hidden_size_per_layer_input']} builds per-layer embeddings, "
                          f"which this handler does not price ({GEMMA4_GAP})")
    if int(cfg.get("num_kv_shared_layers") or 0) > 0:
        # The last layers project Q only and read an earlier layer's cache
        # (gemma4.py:403-418, 471-492); with use_double_wide_mlp their MLP doubles (:595-607).
        raise DeriveError(f"{model}: num_kv_shared_layers {cfg['num_kv_shared_layers']} "
                          f"shares KV caches across layers, which this handler does not "
                          f"price ({GEMMA4_GAP})")
    if cfg.get("attn_logit_softcapping") is not None:
        # Passed to the attention kernel (gemma4.py:591); the graph has no field for it.
        raise DeriveError(f"{model}: attn_logit_softcapping is set, which the attention "
                          f"node cannot state ({GEMMA4_GAP})")
    if cfg.get("use_bidirectional_attention") == "all":
        # transformers halves the sliding window under it (configuration_gemma4.py:185-188).
        raise DeriveError(f"{model}: use_bidirectional_attention 'all' makes every token "
                          f"bidirectional and halves the window ({GEMMA4_GAP})")


def gemma4_linear_widths(cfg: dict[str, Any], raw: dict[str, Any], model: str):
    """`quantized(ckpt_module, vllm_module)` -> True where vLLM runs that linear quantized.

    An unquantized checkpoint quantizes nothing. A compressed-tensors checkpoint is read
    as vLLM reads it: every LinearBase takes the group's scheme unless the ignore list
    names it (compressed_tensors.py:159-182; should_ignore_layer, utils.py:53-70), and a
    `Linear` target also covers the routed experts (_add_fused_moe_to_target_scheme_map,
    compressed_tensors.py:221-232). Only one shape is accepted: one group of 8-bit float
    weights over `Linear`, per channel or per tensor. Anything else is refused.

    An ignore entry is a module name or a `re:` regex (re.match). vLLM maps exact names to
    its own module names (apply_vllm_mapper, compressed_tensors.py:129-157) and matches
    regexes against its names unmapped, so each answer is checked on both names, and a
    regex that answers differently for the two is refused."""
    quant = raw_quant(raw, model) or raw_quant(cfg, model)
    if not quant:
        return lambda ckpt, vllm: False
    if str(quant.get("quant_method", "")).lower() != "compressed-tensors":
        raise DeriveError(f"{model}: quant_method {quant.get('quant_method')!r}; this handler "
                          f"reads only compressed-tensors")
    groups = list((quant.get("config_groups") or {}).values())
    weights = [(g or {}).get("weights") or {} for g in groups]
    if (len(groups) != 1 or (groups[0] or {}).get("targets") != ["Linear"]
            or weights[0].get("num_bits") != 8 or weights[0].get("type") != "float"
            or weights[0].get("strategy") not in ("channel", "tensor")):
        raise DeriveError(f"{model}: a compressed-tensors layout other than one group of "
                          f"8-bit float weights over Linear, per channel or tensor")
    names, regexes = set(), []
    for entry in quant.get("ignore") or ():
        text = str(entry)
        if text.startswith("re:"):
            regexes.append(re.compile(text[3:]))
        else:
            names.add(text)

    def quantized(ckpt: str, vllm: str) -> bool:
        for r in regexes:
            if bool(r.match(ckpt)) != bool(r.match(vllm)):
                raise DeriveError(f"{model}: ignore regex {r.pattern!r} matches {ckpt} and "
                                  f"{vllm} differently; vLLM reads it against its own names")
        return not (ckpt in names or any(r.match(ckpt) for r in regexes))
    return quantized


def handler_gemma4(cfg, raw, model):
    """Gemma 4's text decoder: interleaved sliding-window and full-attention layers, a dense
    MLP in every layer, and on the MoE checkpoints routed experts beside it.

    Attention (gemma4.py:365-557). One QKVParallelLinear over the layer's own head dim and
    KV heads (:420-431). On a full-attention layer with attention_k_eq_v the checkpoint ships
    k_proj only, and vLLM loads it into both the K and the V shard (_gemma4_layer_weights_
    mapper, :86-127), so the projection it builds, holds and runs is (n_q + 2 n_kv) d_h wide
    on every layer; the graph prices that. V is then normed without a weight and not rotated
    while K is (:536-553), so the two cached tensors differ and the cache holds both. Q, K
    and V are RMS-normed and Q and K rotated, read and written once. A sliding layer is
    bounded by sliding_window (:449-451, 509).

    Feed-forward (:595-671, 719-776). The dense Gemma4MLP (:256-286) runs on every layer
    behind pre_feedforward_layernorm. Where num_experts is set -- vLLM keys the MoE block on
    it, not on enable_moe_block (:630) -- a Gemma4Router (an unweighted norm, two scales and
    a replicated GateLinear built with no quantization config, :289-362) and
    FusedMoEFactory(num_experts, top_k_experts, moe_intermediate_size) (:636-656) run on the
    same residual, each output with its own norm, and the two sums are added. Both reduce
    their outputs under tensor parallelism (RowParallelLinear; FusedMoEFactory
    reduce_results=True, fused_moe/layer.py:124).

    The head is tied to the embedding (:1447-1454): lm_head aliases embed_tokens, so the
    table is held once and read at its own width.

    Not priced: the embedding normalizer multiply (:1089-1098) and the per-layer
    layer_scalar multiply (:708-709, 774), one hidden-width pass each that the compiled
    graph fuses into the neighbouring norm; the final logit soft-cap (:1456-1459), which no
    head node can scope to the sampled rows; RoPE's partial rotary factor on the full
    layers, which changes no byte count. use_bidirectional_attention 'vision' makes image
    tokens bidirectional only (gemma4.py:511-517), which a text workload never has.
    """
    gemma4_refuse_unpriced(cfg, model)
    hidden = int(require(cfg, "hidden_size", model))
    nq = int(require(cfg, "num_q_heads", model))
    ffn = int(require(cfg, "ffn_size", model))
    vocab = int(require(cfg, "vocab_size", model))
    base = base_dtype(cfg, raw, model)
    act = DTYPE_WIDTHS[base]
    shapes = gemma4_layer_shapes(cfg, model)
    window = pick(cfg, "sliding_window")
    if any(t == "sliding_attention" for t, _, _ in shapes) and not window:
        raise DeriveError(f"{model}: sliding_attention layers with no sliding_window")

    experts = cfg.get("num_experts")
    if bool(experts) != bool(cfg.get("enable_moe_block")):
        raise DeriveError(f"{model}: enable_moe_block {cfg.get('enable_moe_block')!r} with "
                          f"num_experts {experts!r}; vLLM builds the MoE block on num_experts "
                          f"alone (gemma4.py:630), and the two disagree")
    moe = None
    if experts:
        top_k = int(require(cfg, "top_k", model))
        inner = int(require(cfg, "moe_ffn_size", model))
        if not 0 < top_k <= int(experts):
            raise DeriveError(f"{model}: top-{top_k} routing over {experts} experts")
        moe = (int(experts), top_k, inner)

    global_width = weight_dtype(cfg, raw, model)
    quantized = gemma4_linear_widths(cfg, raw, model)

    def layer_width(i: int, shards: tuple[str, ...], fused: str) -> str:
        """The width vLLM holds module `fused` of layer i at, from its checkpoint shards."""
        ckpt = f"model.language_model.layers.{i}."
        vllm = f"language_model.model.layers.{i}."
        found = {quantized(ckpt + s, vllm + s) for s in shards}
        if len(found) != 1:
            # vLLM refuses a fused linear whose shards differ (utils.py:62-66).
            raise DeriveError(f"{model}: the ignore list splits layer {i}'s {fused} "
                              f"{list(shards)}; vLLM requires one scheme for the fused module")
        return global_width if found.pop() else base

    def width_set(node: dict[str, Any], width: str) -> dict[str, Any]:
        return dict(node, weight_dtype=width) if width != global_width else node

    roles = {
        "qkv_proj": lambda i, kv_eq: (("self_attn.q_proj", "self_attn.k_proj")
                                      if kv_eq else ("self_attn.q_proj", "self_attn.k_proj",
                                                     "self_attn.v_proj")),
        "o_proj": lambda i, kv_eq: ("self_attn.o_proj",),
        "mlp_gate_up": lambda i, kv_eq: ("mlp.gate_proj", "mlp.up_proj"),
        "mlp_down": lambda i, kv_eq: ("mlp.down_proj",),
    }
    if moe:
        # vLLM asks expert 0's three projections and applies the answer to every expert
        # (CompressedTensorsMoEMethod.get_moe_method, compressed_tensors_moe.py:36-58).
        roles["experts"] = lambda i, kv_eq: tuple(f"experts.0.{p}" for p in
                                                  ("gate_proj", "up_proj", "down_proj"))

    k_eq_v = bool(cfg.get("attention_k_eq_v"))
    kind_of = {"sliding_attention": "swa", "full_attention": "full"}
    suffix = "_moe" if moe else "_dense"
    sequence = [kind_of[t] + suffix for t, _, _ in shapes]

    def widths_for(kid: str, kv_eq: bool) -> dict[str, str]:
        layers = [i for i, k in enumerate(sequence) if k == kid]
        out = {}
        for role, shards_of in roles.items():
            got = {layer_width(i, shards_of(i, kv_eq), role) for i in layers}
            if len(got) != 1:
                raise DeriveError(f"{model}: layer kind {kid!r} holds {role} at "
                                  f"{sorted(got)} on different layers; one node cannot "
                                  f"price both")
            out[role] = got.pop()
        if moe:
            for i in layers:
                ckpt = f"model.language_model.layers.{i}.router.proj"
                if quantized(ckpt, f"language_model.model.layers.{i}.router.proj"):
                    raise DeriveError(
                        f"{model}: the quantization config leaves {ckpt} quantized, and vLLM "
                        f"builds the router as a GateLinear with no quantization config "
                        f"(gemma4.py:325-331); the checkpoint would store a width vLLM does "
                        f"not run")
                def expert(e: int) -> set[bool]:
                    return {quantized(f"model.language_model.layers.{i}.experts.{e}.{p}",
                                      f"language_model.model.layers.{i}.experts.{e}.{p}")
                            for p in ("gate_proj", "up_proj", "down_proj")}
                first = expert(0)
                for e in range(1, moe[0]):
                    if expert(e) != first:
                        raise DeriveError(
                            f"{model}: layer {i} expert {e} is quantized differently from "
                            f"expert 0, whose scheme vLLM applies to every expert "
                            f"(compressed_tensors_moe.py:36-58)")
        return out

    def traffic(role: str, nbytes: int) -> dict[str, Any]:
        return dict(norm(role), bytes_per_token=int(nbytes))

    def layer(kid: str, kv: int, dh: int, win: int | None, kv_eq: bool) -> dict[str, Any]:
        w = widths_for(kid, kv_eq)
        attn: dict[str, Any] = {"op": "Attention", "holds_engine_kv": True,
                                "kind": "swa" if win else "gqa", "n_q": nq, "n_kv": kv,
                                "d_h": dh}
        if win:
            attn["window"] = int(win)
        nodes = [
            norm("input_norm"),
            width_set(gemm("qkv_proj", (nq + 2 * kv) * dh, hidden), w["qkv_proj"]),
            # q_norm, k_norm, the weightless v_norm and RoPE: read and write Q, K and V.
            traffic("qkv_norm_rope", 2 * (nq + 2 * kv) * dh * act),
            attn,
            width_set(gemm("o_proj", hidden, nq * dh), w["o_proj"]),
            collective("AllReduce", "attn_out"),
            norm("post_attn_norm"),
            norm("pre_ffn_norm"),
            width_set(gemm("mlp_gate_up", 2 * ffn, hidden), w["mlp_gate_up"]),
            width_set(gemm("mlp_down", hidden, ffn), w["mlp_down"]),
            collective("AllReduce", "mlp_out"),
        ]
        if moe:
            n_exp, top_k, inner = moe
            experts_node = {"op": "GroupedGEMM", "shared": False, "role": "experts",
                            "n": inner, "k": hidden, "experts": n_exp, "top_k": top_k}
            nodes += [
                norm("post_mlp_norm"),
                # RMSNorm with no weight, then the root-size and per-dimension scales.
                norm("router_norm"),
                width_set({**gemm("router", n_exp, hidden),}, base),
                norm("pre_experts_norm"),
                width_set(experts_node, w["experts"]),
                collective("All2All", "moe_dispatch_combine"),
                collective("AllReduce", "moe_out"),
                norm("post_experts_norm"),
            ]
        nodes.append(norm("post_ffn_norm"))
        return {"id": kid, "nodes": nodes, "edges": chain(nodes)}

    kinds = []
    for t, kv, dh in shapes:
        kid = kind_of[t] + suffix
        if kid in {k["id"] for k in kinds}:
            continue
        sliding = t == "sliding_attention"
        kinds.append(layer(kid, kv, dh, int(window) if sliding else None,
                           k_eq_v and not sliding))

    row = hidden * act
    embedding = [
        {"op": "Gather", "role": "embed_tokens", "rows": vocab, "row_bytes": row,
         "rows_per_token": 1, "out_bytes_per_token": row, "shard": "rows"},
        collective("AllReduce", "embed_out"),
    ]
    if cfg.get("tie_word_embeddings", raw.get("tie_word_embeddings")) is False:
        raise DeriveError(f"{model}: an untied Gemma 4 head, which no committed checkpoint "
                          f"states; this handler prices the tied one")
    head = [norm("final_norm"),
            {**gemm("lm_head", vocab, hidden), "aliases": "embedding.embed_tokens"}]
    return kinds, compress(sequence), {"embedding": embedding, "head": head}


LAGUNA_ARCH = "LagunaForCausalLM"


def laguna_quant(raw: dict[str, Any], cfg: dict[str, Any], model: str) -> dict[str, Any] | None:
    """The checkpoint's quantization block where it is the one this handler places, or None for an
    unquantized checkpoint.

    Only compressed-tensors `nvfp4-pack-quantized` groups (4-bit float weights, 16-element groups)
    are placed: each module's width is then decided by vLLM's own rule, the ignore list first and
    the group's targets second (CompressedTensorsConfig.get_scheme_dict,
    quantization/compressed_tensors/compressed_tensors.py:998-1031@v0.33.0). Any other block is
    refused rather than priced at one width."""
    quant = raw_quant(cfg, model) or raw_quant(raw, model)
    if not quant:
        return None
    if str(quant.get("quant_method", "")).lower() != "compressed-tensors":
        raise DeriveError(f"{model}: quant_method {quant.get('quant_method')!r}; the Laguna "
                          f"handler places only compressed-tensors groups")
    groups = list((quant.get("config_groups") or {}).values())
    if not groups:
        raise DeriveError(f"{model}: a compressed-tensors block with no config_groups")
    for g in groups:
        w = (g or {}).get("weights") or {}
        if ((g or {}).get("format") != "nvfp4-pack-quantized" or w.get("num_bits") != 4
                or w.get("type") != "float" or w.get("group_size") != 16):
            raise DeriveError(f"{model}: a compressed-tensors group other than NVFP4 "
                              f"(nvfp4-pack-quantized, 4-bit float, groups of 16): {g!r}")
    return quant


def laguna_is_nvfp4(quant: dict[str, Any], names: tuple[str, ...], model: str) -> bool:
    """Whether vLLM builds a Laguna module with the NVFP4 scheme. `names` are the checkpoint names of
    the module's shards (one for a plain linear, q/k/v for the fused qkv_proj): the module is
    unquantized when the ignore list names it, quantized when a group's target matches it, and a
    fused module whose shards disagree is refused, as vLLM refuses it (should_ignore_layer,
    compressed_tensors/utils.py:53-71@v0.33.0)."""
    entries = [str(e) for e in quant.get("ignore") or ()]
    targets = [str(t) for g in quant["config_groups"].values() for t in (g or {}).get("targets") or ()]
    found = set()
    for n in names:
        if any(ct_matches(n, e) for e in entries):
            found.add(False)
        else:
            found.add(any(t == "Linear" or ct_matches(n, t) for t in targets))
    if len(found) != 1:
        raise DeriveError(f"{model}: the quantization block treats the shards {list(names)} of one "
                          f"fused module differently, which vLLM refuses")
    return found.pop()


def laguna_layer_plan(cfg: dict[str, Any], raw: dict[str, Any], model: str) -> list[dict[str, Any]]:
    """Each decoder layer's shape and stored widths, read per layer and never from a period.

    LagunaDecoderLayer (vllm/model_executor/models/laguna.py@v0.33.0:546-640) takes the layer's
    attention kind from layer_types, its query-head count from num_attention_heads_per_layer
    (key/value heads are the config's one value), and its MLP kind from mlp_layer_types, which
    must agree with the transformers rule (a layer is sparse unless listed in mlp_only_layers or
    skipped by decoder_sparse_step, modeling_laguna.py in the checkpoint's repository)."""
    layers = int(require(cfg, "num_layers", model))
    base = base_dtype(cfg, raw, model)
    quant = laguna_quant(raw, cfg, model)

    def vector(key: str, allowed: set[str] | None = None) -> list[Any]:
        vec = cfg.get(key)
        if not isinstance(vec, list) or len(vec) != layers:
            raise DeriveError(f"{model}: {key} must list one entry per layer ({layers}), got "
                              f"{None if not isinstance(vec, list) else len(vec)}")
        if allowed is not None and set(vec) - allowed:
            raise DeriveError(f"{model}: {key} names {sorted(set(vec) - allowed)}, which this "
                              f"handler does not price")
        return vec

    attn_types = vector("layer_types", {"full_attention", "sliding_attention"})
    mlp_types = vector("mlp_layer_types", {"dense", "sparse"})
    heads = (vector("num_attention_heads_per_layer") if cfg.get("num_attention_heads_per_layer")
             is not None else [int(require(cfg, "num_q_heads", model))] * layers)
    window = pick(cfg, "sliding_window")
    if "sliding_attention" in attn_types and not window:
        raise DeriveError(f"{model}: sliding_attention layers with no sliding_window")
    if cfg.get("swa_attention_sink_enabled"):
        raise DeriveError(f"{model}: swa_attention_sink_enabled adds a learned sink to every window "
                          f"layer's attention, which the attention node cannot state")
    # The transformers rule for which layers are sparse, checked against the stated vector.
    experts = int(pick(cfg, "num_experts") or 0)
    step = int(cfg.get("decoder_sparse_step") or 1)
    only = set(cfg.get("mlp_only_layers") or ())
    rule = ["sparse" if i not in only and experts > 0 and (i + 1) % step == 0 else "dense"
            for i in range(layers)]
    if rule != mlp_types:
        raise DeriveError(f"{model}: mlp_layer_types disagrees with mlp_only_layers {sorted(only)} and "
                          f"decoder_sparse_step {step}; vLLM reads the first and transformers the "
                          f"second, so the checkpoint is not one model")
    # The gate: vLLM and transformers disagree on gating=True (per-head against per-element), so
    # only the two unambiguous spellings are accepted.
    gating = cfg.get("gating")
    if gating not in ("per-head", "per-element", False):
        raise DeriveError(f"{model}: gating {gating!r}; vLLM reads True as per-head and transformers "
                          f"as per-element, so only 'per-head', 'per-element' and false are priced")
    types = cfg.get("gating_types")
    if types is not None:
        spelled = {"per-head": "per_head", "per-element": "per_element"}.get(gating)
        if (not isinstance(types, list) or len(types) != layers
                or set(types) != ({spelled} if spelled else set())):
            raise DeriveError(f"{model}: gating_types does not repeat gating {gating!r} on every "
                              f"layer; neither implementation reads it, so a differing entry would "
                              f"go unpriced")
    hd = head_dim(cfg, model)

    def nvfp4(layer: int, *shards: str) -> bool:
        if quant is None:
            return False
        return laguna_is_nvfp4(quant, tuple(f"model.layers.{layer}.{s}" for s in shards), model)

    plan = []
    for i in range(layers):
        nq = int(heads[i])
        plan.append({
            "attn": attn_types[i], "heads": nq, "mlp": mlp_types[i],
            "gate_rows": 0 if not gating else nq if gating == "per-head" else nq * hd,
            "qkv": nvfp4(i, "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
            "o": nvfp4(i, "self_attn.o_proj"),
            "g": nvfp4(i, "self_attn.g_proj") if gating else False,
            "dense": nvfp4(i, "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
                     if mlp_types[i] == "dense" else False,
            # vLLM asks expert 0's three projections and applies the answer to every expert
            # (CompressedTensorsMoEMethod.get_moe_method, compressed_tensors_moe.py:28-58).
            "experts": nvfp4(i, *(f"mlp.experts.0.{p}" for p in ("gate_proj", "up_proj", "down_proj")))
                       if mlp_types[i] == "sparse" else False,
            "shared": nvfp4(i, *(f"mlp.shared_expert.{p}" for p in ("gate_proj", "up_proj", "down_proj")))
                      if mlp_types[i] == "sparse" else False,
            "base": base,
        })
    return plan


def handler_laguna(cfg, raw, model):
    """Laguna (LagunaForCausalLM, vllm/model_executor/models/laguna.py@v0.33.0; the checkpoint's own
    modeling_laguna.py and configuration_laguna.py agree where noted).

    Every layer is attention then an MLP. Attention is grouped-query at head_dim over a per-layer
    query-head count (num_attention_heads_per_layer: Laguna-S 48 on the full layers and 72 on the
    window ones, XS 48 and 64) and the config's key/value heads, with a per-head RMS q/k norm, and
    its output multiplied by softplus(g_proj(x)) before o_proj, g_proj a separate unfused linear of
    one row per head (gating "per-head") or per channel ("per-element"). A layer whose layer_types
    entry is sliding_attention reads sliding_window tokens, the others the whole context. The MLP is
    dense (intermediate_size) where mlp_layer_types says dense, else sigmoid-routed top-k experts of
    moe_intermediate_size beside one shared expert of shared_expert_intermediate_size.

    Widths follow the quantization block module by module (laguna_layer_plan): the NVFP4 group
    targets the routed experts, and on Laguna-XS the shared expert too; the ignore list leaves the
    attention projections, g_proj, the router, the head, the dense layer and (Laguna-S) the shared
    expert and the last eight layers' routed experts at the base width. So the layer kinds are the
    combinations the vectors produce, named for what differs.

    NOT PRICED: the q/k norm, softplus gate multiply, RoPE (partial_rotary_factor 0.5 on the full
    layers, YaRN) and the router's optional logit soft-cap (moe_router_logit_softcapping, 0 in both
    checkpoints), all small elementwise work; and the KV-cache scheme the block states (fp8 on
    Laguna-XS), which is the engine's cache dtype and so lowering.
    """
    hidden = int(require(cfg, "hidden_size", model))
    window = int(pick(cfg, "sliding_window") or 0)
    plan = laguna_layer_plan(cfg, raw, model)
    base = base_dtype(cfg, raw, model)
    arch = architecture_of(raw, model)

    def wd(node: dict[str, Any], quantized: bool) -> dict[str, Any]:
        return dict(node, weight_dtype="nvfp4" if quantized else base)

    def nodes_of(spec: dict[str, Any]) -> list[dict[str, Any]]:
        layer_cfg = dict(cfg, num_attention_heads=spec["heads"])
        win = window if spec["attn"] == "sliding_attention" else None
        attn = attention_block(layer_cfg, model, hidden, raw=raw, window=win)
        out = []
        for n in attn:
            if n.get("role") == "qkv_proj":
                out.append(wd(n, spec["qkv"]))
                if spec["gate_rows"]:
                    out.append(wd(dict(gemm("g_proj", spec["gate_rows"], hidden)),
                                  spec["g"]))
            elif n.get("role") == "o_proj":
                out.append(wd(n, spec["o"]))
            else:
                out.append(n)
        out.append(norm("post_attn_norm"))
        if spec["mlp"] == "dense":
            gu, dn = dense_mlp(cfg, model, hidden)
            out += [wd(gu, spec["dense"]), wd(dn, spec["dense"])]
        else:
            out += moe_block(cfg, model, hidden, raw, family=arch,
                             routed_width="nvfp4" if spec["experts"] else base,
                             shared_width="nvfp4" if spec["shared"] else base)
            out.append(collective("All2All", "moe_dispatch_combine"))
        out.append(collective("AllReduce", "mlp_out"))
        return out

    # Layers with equal specs share a kind. Everything but the expert width and the head count is
    # named by attention kind and MLP kind; those two are added to the id only where a model
    # holds more than one value for the same attention/MLP pair.
    keys = [tuple(sorted(spec.items())) for spec in plan]
    distinct = list(dict.fromkeys(keys))
    def stem(spec):
        return f"{'swa' if spec['attn'] == 'sliding_attention' else 'full'}_" \
               f"{'moe' if spec['mlp'] == 'sparse' else 'dense'}"
    by_stem: dict[str, list[dict[str, Any]]] = {}
    for k in distinct:
        by_stem.setdefault(stem(dict(k)), []).append(dict(k))
    ids: dict[tuple, str] = {}
    for st, specs in by_stem.items():
        for spec in specs:
            tag = st
            if len({s["heads"] for s in specs}) > 1:
                tag += f"_{spec['heads']}h"
            if len({s["experts"] for s in specs}) > 1:
                tag += "_nvfp4" if spec["experts"] else "_bf16"
            if tag in ids.values():
                raise DeriveError(f"{model}: layers of one kind differ in a stored width this handler "
                                  f"does not name in the kind id ({tag})")
            ids[tuple(sorted(spec.items()))] = tag
    kinds = []
    for k in distinct:
        nodes = nodes_of(dict(k))
        kinds.append({"id": ids[k], "nodes": nodes, "edges": chain(nodes)})
    return kinds, compress([ids[k] for k in keys])


# Architectures a checkpoint is known to use that have no handler yet, each with the open issue
# that adds one; the refusal for such an architecture cites the issue (X28) instead of leaving a
# user to guess whether the gap is known. Empty now: the architectures that were listed here (the dense
# Qwen3_5ForConditionalGeneration, HYV3ForCausalLM and MiMoV2ForCausalLM) each have a handler and
# an entry (qwen3.8-27b, hy3-fp8, mimo-v2-flash). An entry is added with the issue that closes it
# and removed with the handler.
UNHANDLED_ARCHITECTURE_ISSUES: dict[str, str] = {}


def inkling2_expert_widths(cfg: dict[str, Any], model: str, layers: int,
                           hidden: int) -> list[tuple[str, dict[str, int] | None]]:
    """Each decoder layer's stored routed-expert width, read from the pinned headers (SUB-15).

    Inkling-2-Small's config.json states one ModelOpt algorithm, NVFP4, and its checkpoint
    stores the last layers' experts as MXFP8 (Inkling2 declares the choice per layer,
    vllm/models/inkling2/nvidia/model.py:172-174), which only the tensors say. An NVFP4 expert
    weight is U8 with an F8_E4M3 scale per 16 values, an MXFP8 one F8_E4M3 with a U8 scale per
    32; any other layout, or a shape the config does not give, is refused."""
    if _HEADERS is None:
        raise DeriveError(f"{model}: the experts' stored width is in the shard headers, and the "
                          f"entry pins none")
    experts = int(require(cfg, "num_experts", model))
    inner = int(require(cfg, "ffn_size", model))
    out = []
    for i in range(layers):
        pre = f"model.llm.layers.{i}.mlp.experts."
        w13, w2 = _HEADERS.get(pre + "w13_weight"), _HEADERS.get(pre + "w2_weight")
        s13, s2 = _HEADERS.get(pre + "w13_weight_scale"), _HEADERS.get(pre + "w2_weight_scale")
        if not (w13 and w2 and s13 and s2):
            raise DeriveError(f"{model}: the pinned headers hold no expert weights for layer {i}")
        if w13["dtype"] == "U8" and s13["dtype"] == "F8_E4M3":
            width, group, packed = "nvfp4", 16, 2
        elif w13["dtype"] == "F8_E4M3" and s13["dtype"] == "U8":
            width, group, packed = "mxfp8", 32, 1
        else:
            raise DeriveError(f"{model}: layer {i} stores its experts as {w13['dtype']} with "
                              f"{s13['dtype']} scales, neither NVFP4 nor MXFP8")
        want = {"w13": (w13["shape"], [experts, 2 * inner, hidden // packed]),
                "w2": (w2["shape"], [experts, hidden, inner // packed]),
                "w13 scale": (s13["shape"], [experts, 2 * inner, hidden // group]),
                "w2 scale": (s2["shape"], [experts, hidden, inner // group])}
        for what, (got, expect) in want.items():
            if got != expect:
                raise DeriveError(f"{model}: layer {i} {what} is {got}, not {expect}")
        out.append((width, {"elements": 32, "bytes": 1} if width == "mxfp8" else None))
    return out


def handler_inkling2(cfg, raw, model):
    """Inkling-2-Small (Inkling2ForConditionalGeneration, vllm/models/inkling2/nvidia/
    model.py, attention.py, dspark.py@3b3ffc97).

    Every layer is attention then a routed MoE with no shared expert, each followed by a
    4-tap short convolution of the residual stream, and each reading its input as a mix of
    the residual blocks completed so far (block attention residuals, n_layers_per_attn_res_block
    = 6). Eight layers (every sixth, from the sixth) attend over the whole context; the rest
    over sliding_window_size tokens. A full layer projects its query side, its keys and its
    values from three separate norms of the mix, and its k/v short convolutions take dynamic
    taps (a [heads x 4] GEMM per side); a local layer fuses all six projections in one GEMM.

    PRICED AS: relative-position-bias attention as plain swa / gqa attention (the 16-wide
    rel logits, rel_logits_proj and the clips are not priced); the dynamic-tap convolution as
    the static one plus its tap GEMM; the attn-res mix as bytes moved, at the stack-mean number
    of completed blocks read, 4.5. NOT PRICED, each small: embed_norm, the layer-0 mix the
    checkpoint omits (attn_queries has 47 entries), the gate/up softcaps inside the experts, the
    route-scale multiply. The DSpark drafter draws block_size = 8 positions (the anchor and 7
    masks) in one pass and the engine requires num_speculative_tokens = 7, so a pass is priced
    at the 8 positions it computes against 7 drafted tokens."""
    def whole(v, key):
        if isinstance(v, bool) or int(v) != v:
            raise DeriveError(f"{model}: {key} is {v!r}, not a whole number")
        return int(v)

    hidden = whole(require(cfg, "hidden_size", model), "hidden_size")
    layers = whole(require(cfg, "num_layers", model), "num_hidden_layers")
    nq = whole(require(cfg, "num_q_heads", model), "num_attention_heads")
    nkv = whole(require(cfg, "num_kv_heads", model), "num_key_value_heads")
    dh = head_dim(cfg, model)
    vocab = whole(require(cfg, "vocab_size", model), "vocab_size")
    d_rel = whole(require_key(cfg, "d_rel", model), "d_rel")
    window = whole(require(cfg, "sliding_window", model), "sliding_window_size")
    conv = whole(require_key(cfg, "sconv_kernel_size", model), "sconv_kernel_size")
    per_block = whole(require_key(cfg, "n_layers_per_attn_res_block", model),
                      "n_layers_per_attn_res_block")
    local = set(require_key(cfg, "local_layer_ids", model))
    if (cfg.get("swa_head_dim"), cfg.get("swa_num_attention_heads"),
            cfg.get("swa_num_key_value_heads")) != (dh, nq, nkv):
        raise DeriveError(f"{model}: the sliding-window layers' head geometry differs from the "
                          f"full layers'; this handler prices one")
    if any(not 0 <= i < layers for i in local):
        raise DeriveError(f"{model}: local_layer_ids outside the {layers} layers")
    if cfg.get("q_bias") or cfg.get("o_bias"):
        raise DeriveError(f"{model}: a biased attention projection, which this handler does not price")
    if int(pick(cfg, "shared_ffn_size") or 0) or int(cfg.get("n_shared_experts") or 0):
        raise DeriveError(f"{model}: shared experts, which this handler does not price")
    if cfg.get("tie_word_embeddings"):
        raise DeriveError(f"{model}: a tied head; Inkling2 has a separate unembed")
    base = base_dtype(cfg, raw, model)
    act = DTYPE_WIDTHS[base]

    # Attention tensors the headers hold are checked against the geometry the nodes are
    # sized from, and at the base width: the experts are the only quantized weights.
    if _HEADERS is not None:
        shapes = {"attn.wq_du.weight": [nq * dh, hidden], "attn.wk_dv.weight": [nkv * dh, hidden],
                  "attn.wv_dv.weight": [nkv * dh, hidden], "attn.wr_du.weight": [nq * d_rel, hidden],
                  "attn.gate_attn.weight": [nq * dh, hidden], "attn.attn_sink_proj.weight": [nq, hidden],
                  "attn.wo_ud.weight": [hidden, nq * dh], "mlp.gate.weight": [
                      int(require(cfg, "num_experts", model)), hidden]}
        for i in range(layers):
            for leaf, shape in shapes.items():
                t = _HEADERS.get(f"model.llm.layers.{i}.{leaf}")
                if not t or t["shape"] != shape or t["dtype"] != "BF16":
                    raise DeriveError(f"{model}: layer {i} {leaf} is {t}, not BF16 {shape}")
        un = _HEADERS.get("model.llm.unembed.weight")
        if not un or un["shape"] != [vocab, hidden] or un["dtype"] != "BF16":
            raise DeriveError(f"{model}: unembed is {un}, not BF16 {[vocab, hidden]}")
    widths = inkling2_expert_widths(cfg, model, layers, hidden)

    def traffic(role, nbytes):
        return dict(norm(role), bytes_per_token=int(nbytes))


    # A mix reads the completed blocks and the running one: layer i has i // per_block
    # completed, so the stack mean over the layers is what the one node per kind states.
    mean_reads = sum(i // per_block + 1 for i in range(layers)) / layers
    mix_bytes = round((mean_reads + 1) * hidden * act)

    def sconv(role, size):
        return {"op": "RecurrentUpdate", "recurrent_kind": "short_conv", "role": role,
                "conv_kernel": conv, "intermediate_size": size, "state_dtype": base}

    def mlp(width, scale):
        experts = moe_block(cfg, model, hidden, raw, family="Inkling2ForConditionalGeneration",
                            routed_width="fp8" if width == "mxfp8" else width)
        if scale:
            for n in experts:
                if n.get("role") == "experts":
                    n["weight_scale"] = dict(scale)
        return [traffic("mlp_attn_res_mix", mix_bytes), *experts,
                collective("All2All", "moe_dispatch_combine"),
                collective("AllReduce", "mlp_out"),
                sconv("mlp_sconv", hidden)]

    def attention_node(is_local):
        node = {"op": "Attention", "holds_engine_kv": True, "kind": "swa" if is_local else "gqa",
                "n_q": nq, "n_kv": nkv, "d_h": dh, "kv_heads_not_replicated": True}
        if is_local:
            node["window"] = window
        return node

    def layer(is_local, width, scale):
        prep = traffic("qk_rel_prep", 2 * (nq * dh + nq * d_rel + nkv * dh) * act)
        if is_local:
            front = [traffic("attn_res_mix", mix_bytes),
                     gemm("qkvr_gate_sink_proj", (2 * nq * dh) + nq * d_rel + nq + 2 * nkv * dh, hidden),
                     sconv("k_sconv", nkv * dh), sconv("v_sconv", nkv * dh)]
        else:
            front = [traffic("attn_res_mix", mix_bytes), traffic("input_norms", 3 * 2 * hidden * act),
                     gemm("q_gate_sink_proj", (2 * nq * dh) + nq * d_rel + nq, hidden),
                     gemm("k_proj", nkv * dh, hidden), gemm("v_proj", nkv * dh, hidden),
                     gemm("k_tap_proj", 4 * nkv, hidden), gemm("v_tap_proj", 4 * nkv, hidden),
                     sconv("k_sconv", nkv * dh), sconv("v_sconv", nkv * dh)]
        nodes = [*front, prep, attention_node(is_local),
                 traffic("attn_gate_sink", 3 * nq * dh * act),
                 gemm("wo_ud", hidden, nq * dh),
                 collective("AllReduce", "attn_out"),
                 sconv("attn_sconv", hidden), *mlp(width, scale)]
        return nodes

    kinds, sequence, made = [], [], {}
    for i in range(layers):
        is_local = i in local
        width, scale = widths[i]
        kid = f"{'swa' if is_local else 'full'}_{width}"
        if kid not in made:
            nodes = layer(is_local, width, scale)
            made[kid] = {"id": kid, "nodes": nodes, "edges": chain(nodes)}
            kinds.append(made[kid])
        sequence.append(kid)

    head = [traffic("output_attn_res_mix", round((layers // per_block + 2) * hidden * act)),
            traffic("final_norm", 2 * hidden * act),
            gemm("lm_head", vocab, hidden),
            traffic("logit_softcap", 2 * vocab * act)]

    draft = raw.get("mtp_config") or {}
    if not draft:
        return kinds, compress(sequence), {"global": {"architecture": raw["architectures"][0]},
                                           "head": head}
    d_layers = whole(require(draft, "num_layers", model), "mtp_config.num_hidden_layers")
    d_hidden = whole(require(draft, "hidden_size", model), "mtp_config.hidden_size")
    d_ffn = whole(require(draft, "ffn_size", model), "mtp_config.intermediate_size")
    d_nq = whole(require(draft, "num_q_heads", model), "mtp_config.num_attention_heads")
    d_nkv = whole(require(draft, "num_kv_heads", model), "mtp_config.num_key_value_heads")
    d_dh = head_dim(draft, model)
    d_window = whole(require_key(draft, "sliding_window_size", model), "mtp_config.sliding_window_size")
    block = whole(require_key(draft, "block_size", model), "mtp_config.block_size")
    markov = whole(require_key(draft, "markov_rank", model), "mtp_config.markov_rank")
    targets = [whole(t, "target_layer_ids") for t in require_key(draft, "target_layer_ids", model)]
    d_local = set(require_key(draft, "local_layer_ids", model))
    if d_hidden != hidden or d_nq != nq or d_nkv != nkv or d_dh != dh:
        raise DeriveError(f"{model}: the drafter's geometry differs from the target's")
    if (draft.get("markov_head_type") != "rnn_hidden" or draft.get("q_bias") or draft.get("o_bias")
            or sorted(targets) != targets or len(set(targets)) != len(targets)
            or any(not 0 < t <= layers for t in targets)):
        raise DeriveError(f"{model}: an mtp_config this handler does not price")

    def d_layer(is_local):
        attn = {"op": "Attention", "holds_engine_kv": True, "kind": "swa" if is_local else "gqa",
                "n_q": nq, "n_kv": nkv, "d_h": dh, "kv_heads_not_replicated": True}
        if is_local:
            attn["window"] = d_window
        nodes = [traffic("input_norm", 2 * hidden * act),
                 gemm("qkv_proj", (nq + 2 * nkv) * dh, hidden),
                 traffic("qk_norm_rope", 2 * (nq + nkv) * dh * act),
                 attn,
                 gemm("o_proj", hidden, nq * dh),
                 collective("AllReduce", "attn_out"),
                 traffic("post_attn_norm", 3 * hidden * act),
                 gemm("mlp_gate_up", 2 * d_ffn, hidden),
                 gemm("mlp_down", hidden, d_ffn),
                 collective("AllReduce", "mlp_out")]
        return nodes

    d_sequence, d_kinds = [], []
    for i in range(d_layers):
        kid = "dspark_swa" if i in d_local else "dspark_full"
        if kid not in {k["id"] for k in d_kinds}:
            nodes = d_layer(i in d_local)
            d_kinds.append({"id": kid, "nodes": nodes, "edges": chain(nodes)})
        d_sequence.append(kid)
    ctx_nodes = [traffic("dspark_context_norm", 2 * hidden * act),
                 gemm("dspark_context_kv", 2 * nkv * dh, hidden),
                 traffic("dspark_context_kv_insert", 2 * 2 * nkv * dh * act)]
    mix = [traffic("dspark_target_mix", (len(targets) + d_layers) * hidden * act)]
    d_kinds += [{"id": "dspark_context", "nodes": ctx_nodes, "edges": chain(ctx_nodes)},
                {"id": "dspark_context_mix", "nodes": mix, "edges": []}]
    extras = {
        "global": {"architecture": raw["architectures"][0]},
        "head": head,
        "speculator": {
            "method": "dspark",
            "num_spec_tokens": block - 1,
            "drafting": "parallel_block",
            "stack": compress(d_sequence),
            "context_stack": {"prologue": ["dspark_context_mix"], "pattern": ["dspark_context"],
                              "repeat": d_layers},
            "head": [traffic("dspark_final_norm", 2 * hidden * act),
                     {**gemm("dspark_lm_head", vocab, hidden),
                      "aliases": "head.lm_head"},
                     gemm("markov_hidden_proj", 3 * markov, 2 * hidden)],
            "sequential_head": [
                {"op": "Gather", "role": "markov_w1", "rows": vocab, "row_bytes": markov * act,
                 "rows_per_token": 1, "out_bytes_per_token": markov * act},
                gemm("markov_rnn_proj", 3 * markov, 2 * markov),
                gemm("markov_fold", vocab, markov),
            ],
            "aux_hidden_state_layers": targets,
        },
    }
    result_kinds = kinds + d_kinds
    return result_kinds, compress(sequence), extras


# The block-FP8 scale of a 128 x 128 weight block: one float32 each (block_fp8_scale).
FP8_BLOCK_SCALE = {"elements": 128 * 128, "bytes": 4}


def mistral_large4_quant_classes(raw: dict[str, Any], model: str, layers: int, first_dense: int,
                                 indexed: list[bool]) -> dict[str, str]:
    """The width each module class is stored at, from the checkpoint's own quantization block.

    Block FP8 (params `quantization`, remapped by params_to_hf to vLLM's fp8 config) quantizes
    every linear the engine builds with the quant config and the routed experts with them. The
    NVFP4 checkpoint is ModelOpt MIXED_PRECISION: an explicit `quantized_layers` map, parsed here
    strictly. It must name exactly the modules the architecture has -- experts NVFP4, and
    attention wq/wo, the indexer's wq_b, the dense MLP and the shared experts FP8_PB_WO
    (block-scaled FP8 weights) -- so a module the map adds or drops is refused rather than priced
    at a guessed width. Modules in neither map (kv_a, kv_b, the indexer's wk_weights_proj, the
    router, the head, the embedding) are BF16."""
    quant = raw.get("quantization_config") or {}
    method = str(quant.get("quant_method", "")).lower()
    if method == "fp8":
        return {"experts": "fp8", "attn": "fp8", "indexer": "fp8", "dense": "fp8", "shared": "fp8"}
    if method == "modelopt" and str(quant.get("quant_algo", "")).upper() == "MIXED_PRECISION":
        if quant.get("group_size") != 16 or quant.get("ignore"):
            raise DeriveError(f"{model}: a ModelOpt block with group_size {quant.get('group_size')!r} "
                              f"and ignore {quant.get('ignore')!r}, not group_size 16 and an empty "
                              f"ignore list")
        unread = sorted(set(quant) - {"quant_method", "quant_algo", "group_size", "ignore",
                                      "quantized_layers"})
        if unread:
            raise DeriveError(f"{model}: ModelOpt quantization states {unread}, which the deriver "
                              f"has not read")
        fp8, fp4 = {"quant_algo": "FP8_PB_WO"}, {"group_size": 16, "quant_algo": "NVFP4"}
        expected: dict[str, Any] = {}
        for i in range(layers):
            expected[f"layers.{i}.attention.wq"] = fp8
            expected[f"layers.{i}.attention.wo"] = fp8
            if indexed[i]:
                expected[f"layers.{i}.attention.indexer.wq_b"] = fp8
            if i < first_dense:
                for w in ("w1", "w2", "w3"):
                    expected[f"layers.{i}.feed_forward.{w}"] = fp8
            else:
                expected[f"layers.{i}.experts"] = fp4
                for w in ("w1", "w2", "w3"):
                    expected[f"layers.{i}.shared_experts.{w}"] = fp8
        stated = quant.get("quantized_layers")
        if stated != expected:
            gone = sorted(set(expected) - set(stated or {}))[:3]
            extra = sorted(set(stated or {}) - set(expected))[:3]
            raise DeriveError(f"{model}: quantized_layers differs from the modules this architecture "
                              f"builds (missing e.g. {gone}, unexpected e.g. {extra}, or an algorithm "
                              f"other than the expected one)")
        return {"experts": "nvfp4", "attn": "fp8", "indexer": "fp8", "dense": "fp8", "shared": "fp8"}
    raise DeriveError(f"{model}: quantization {method!r} is not one the Mistral-Large-4 handler places")


def handler_mistral_large4(cfg, raw, model):
    if cfg.get("model_type") == "deepseek_v3":
        return handler_mistral_large3(cfg, raw, model)
    return _handler_mistral_large4(cfg, raw, model)


# The vLLM modules Mistral-Large-3 builds (MistralLarge3ForCausalLM is a DeepseekV3ForCausalLM,
# models/mistral_large_3.py@3b3ffc97, whose hf_to_vllm_mapper renames the checkpoint's
# layers.{i}.attention.wq_a to model.layers.{i}.self_attn.q_a_proj and so on), by the graph role
# each prices. The fused A-projection is deepseek_v2's fused_qkv_a_proj over q_a_proj and
# kv_a_proj_with_mqa (deepseek_v2.py:1052-1058), the dense MLP and shared experts a fused
# gate_up_proj over gate_proj and up_proj, and the routed experts one FusedMoE at mlp.experts.
MISTRAL_LARGE3_MODULES = {
    "qkv_a_proj": "model.layers.{i}.self_attn.fused_qkv_a_proj",
    "q_b_proj": "model.layers.{i}.self_attn.q_b_proj",
    "kv_b_proj": "model.layers.{i}.self_attn.kv_b_proj",
    "o_proj": "model.layers.{i}.self_attn.o_proj",
    "mlp_gate_up": "model.layers.{i}.mlp.gate_up_proj",
    "mlp_down": "model.layers.{i}.mlp.down_proj",
    "shared_gate_up": "model.layers.{i}.mlp.shared_experts.gate_up_proj",
    "shared_down": "model.layers.{i}.mlp.shared_experts.down_proj",
    "experts": "model.layers.{i}.mlp.experts",
}


def mistral_large3_scheme(quant: dict[str, Any], model: str) -> str:
    """The width the checkpoint's one compressed-tensors scheme stores a quantized linear at.

    Accepted: one group targeting Linear, either block FP8 (8-bit float weights in 128 x 128
    blocks, dynamic 128-group activations: the FP8_BLOCK group of the repo) or NVFP4 (4-bit
    float weights in groups of 16). Anything else is a layout this handler has not read."""
    groups = quant.get("config_groups") or {}
    if (str(quant.get("quant_method", "")).lower() != "compressed-tensors" or len(groups) != 1
            or quant.get("sparsity_config") or quant.get("kv_cache_scheme")):
        raise DeriveError(f"{model}: a quantization block other than one compressed-tensors group "
                          f"with no sparsity and no quantized KV cache, which the Mistral-Large-3 "
                          f"handler does not place")
    group = next(iter(groups.values()))
    w = group.get("weights") or {}
    if group.get("targets") != ["Linear"] or group.get("output_activations") is not None \
            or w.get("symmetric") is not True or w.get("type") != "float":
        raise DeriveError(f"{model}: a compressed-tensors group that is not symmetric float weights "
                          f"over Linear with unquantized outputs")
    if (w.get("num_bits"), w.get("strategy"), w.get("block_structure")) == (8, "block", [128, 128]):
        return "fp8"
    if (w.get("num_bits"), w.get("strategy"), w.get("group_size"), group.get("format")) == (
            4, "tensor_group", 16, "nvfp4-pack-quantized"):
        return "nvfp4"
    raise DeriveError(f"{model}: compressed-tensors weights {w!r} are neither 128 x 128 block FP8 nor "
                      f"NVFP4 in groups of 16")


def handler_mistral_large3(cfg, raw, model):
    """Mistral-Large-3-675B-Instruct-2512 (PixtralForConditionalGeneration over
    MistralLarge3ForCausalLM, a DeepseekV3ForCausalLM: vllm/model_executor/models/mistral_large_3.py
    and deepseek_v2.py@3b3ffc97), block FP8 and NVFP4.

    Sixty-one DeepSeek-V3-style MLA layers: a low-rank query (q_lora_rank 1536), a 512-wide latent
    cache with a 64-wide rope part, three dense MLPs then routed MoE with one shared expert. It is
    priced by handler_moe, the DeepSeek-V3 layout, with the stored width of each module read from
    the checkpoint's compressed-tensors ignore list at the module names vLLM builds
    (MISTRAL_LARGE3_MODULES): a module the list names is BF16, any other linear and the routed
    experts carry the scheme's width. The router is a GateLinear built without a quantization
    config and the head is ignored, both BF16. The stored widths agree with the safetensors
    headers of both repos (the FP8 repo's q_a, kv_a, router, head and embedding are BF16, its other
    linears F8_E4M3 with a BF16 scale per 128 x 128 block that the engine holds as float32; the
    NVFP4 repo's attention is BF16 and its dense MLPs, shared and routed experts U8-packed FP4
    with an F8_E4M3 scale per 16).

    NOT PRICED: llama_4_scaling (a per-position scalar multiplied into q, deepseek_v2.py:445-454,
    1532-1543, a single elementwise pass over a tensor the attention already moves), yarn rotary
    scaling, the softmax router's renormalisation, and per-tensor global scales of NVFP4 experts
    (two float32 per expert matrix). The vision tower is the Pixtral one the Mistral-Large-4
    entries use (its tensors are BF16 in both repos and its modules are in both ignore lists)."""
    quant = raw.get("quantization_config") or {}
    quantized = mistral_large3_scheme(quant, model)
    if weight_dtype(cfg, raw, model) != quantized:
        raise DeriveError(f"{model}: the global width is {weight_dtype(cfg, raw, model)}, not "
                          f"the {quantized} the quantization block states")
    result = handler_moe(cfg, raw, model)
    kinds, stack = result[0], result[1]
    base = base_dtype(cfg, raw, model)
    layers_of: dict[str, list[int]] = {}
    for i, kid in enumerate(expand_stack(stack)):
        layers_of.setdefault(kid, []).append(i)
    placed = []
    for kind in kinds:
        nodes = []
        for node in kind["nodes"]:
            role = node.get("role")
            if node.get("op") in ("GEMM", "GroupedGEMM") and role != "router":
                if role not in MISTRAL_LARGE3_MODULES:
                    raise DeriveError(f"{model}: no recorded vLLM module for the {role!r} node")
                found = {ct_ignores(quant, MISTRAL_LARGE3_MODULES[role].format(i=i), model)
                         for i in layers_of.get(kind["id"], [])}
                if len(found) != 1:
                    raise DeriveError(f"{model}: the ignore list leaves {role!r} unquantized on "
                                      f"some layers of {kind['id']!r} and not others")
                if found.pop():
                    node = dict(node, weight_dtype=base)
            nodes.append(node)
        placed.append(dict(kind, nodes=nodes))
    if not ct_ignores(quant, "lm_head", model):
        raise DeriveError(f"{model}: the ignore list leaves lm_head quantized; it is priced at the "
                          f"base width")
    vocab = int(require(cfg, "vocab_size", model))
    hidden = int(require(cfg, "hidden_size", model))
    head = [norm("final_norm"), dict(gemm("lm_head", vocab, hidden), weight_dtype=base)]
    # The graph names the text model, MistralLarge3ForCausalLM, not the Pixtral wrapper the file's
    # vision encoder puts around it. The engine's per-architecture hooks are keyed by that name, and
    # the Pixtral hook that turns an unstated cache dtype into fp8_ds_mla is Mistral-Large-4's
    # (MistralLarge4ForCausalLM.verify_and_update_config, models/config.py:149-180@3b3ffc97, reached
    # for a mistral_large_4 text model only); a Large-3 checkpoint, which has no sparse indexer, is
    # not served that cache.
    extras = {"global": {"architecture": "MistralLarge3ForCausalLM",
                         "context_window": int(require_key(cfg, "max_position_embeddings", model))},
              "head": head}
    return placed, stack, extras


def _handler_mistral_large4(cfg, raw, model):
    """Mistral-Large-4-1T-A52B (PixtralForConditionalGeneration over MistralLarge4ForCausalLM,
    vllm/models/mistral/nvidia/{attention,indexer,mlp,moe}.py@3b3ffc97), FP8 and NVFP4.

    Every layer is sparse-MLA attention (top-k 2048 over a 576-wide latent cache) then an MLP:
    layer 0 dense, the rest routed MoE with one shared expert. Forty-four layers run a lightning
    indexer; the rest reuse the selection of an earlier one. Layers whose KV source is another
    layer compute no latent projection and own no cache, but still run their q, kv_b and o
    projections (kv_b_proj is per layer). A NoPE layer spends the rope width on the nope width.

    PRICED AS: the cache record of a layer is the fp8_ds_mla one (656 B per token, the checkpoint
    states fp8_kv_cache) on every layer, NoPE layers included; a reader of a shared KV cache
    binds to the NEAREST preceding owner (the model validator's rule), where the real source is
    named by kv_sharing -- the records are identical, so residency is the same. NOT PRICED:
    SSMax scaling, the tanh softmax gating, LeRoPE and yarn scaling (scalar work on tensors the
    attention already moves), the vision tower's patch ordering. use_ue8m0_for_qscales is ignored by
    the engine, which loads float32 scales. The DSpark drafter is a three-layer dense MLA stack with
    a sliding window, priced as causal; its own cache record is inferred, not read from the engine."""
    def whole(v, key):
        if isinstance(v, bool) or int(v) != v:
            raise DeriveError(f"{model}: {key} is {v!r}, not a whole number")
        return int(v)

    hidden = whole(require(cfg, "hidden_size", model), "dim")
    layers = whole(require(cfg, "num_layers", model), "n_layers")
    nq = whole(require(cfg, "num_q_heads", model), "n_heads")
    dh = head_dim(cfg, model)
    vocab = whole(require(cfg, "vocab_size", model), "vocab_size")
    lora = whole(require(cfg, "kv_lora_rank", model), "kv_lora_rank")
    rope = whole(require(cfg, "qk_rope_head_dim", model), "qk_rope_head_dim")
    nope_w = whole(require(cfg, "qk_nope_head_dim", model), "qk_nope_head_dim")
    v_dim = whole(require(cfg, "v_head_dim", model), "v_head_dim")
    first_dense = whole(require_key(cfg, "first_k_dense_replace", model), "first_k_dense_replace")
    max_pos = whole(require_key(cfg, "max_position_embeddings", model), "max_position_embeddings")
    index_heads = whole(require_key(cfg, "index_n_heads", model), "dsa.n_heads")
    index_dim = whole(require_key(cfg, "index_head_dim", model), "dsa.head_dim")
    if nope_w + rope != dh:
        raise DeriveError(f"{model}: qk_nope_head_dim + qk_rope_head_dim is not head_dim")
    flags = list(require_key(cfg, "nope_layer_flags", model))
    sources = list(require_key(cfg, "kv_source_layers", model))
    sharing = list(require_key(cfg, "index_sharing", model))
    if not (len(flags) == len(sources) == len(sharing) == layers):
        raise DeriveError(f"{model}: the NoPE, KV-source and indexer maps do not each name {layers} layers")
    for i, src in enumerate(sources):
        if not 0 <= src <= i or sources[src] != src or flags[src] != flags[i]:
            raise DeriveError(f"{model}: layer {i} takes its KV from layer {src}, which is not an "
                              f"earlier owner of the same attention shape")
    if sharing[0] != "full":
        raise DeriveError(f"{model}: layer 0 reuses an indexer selection nothing has made")
    if not cfg.get("fp8_kv_cache") or not cfg.get("fp8_indexer"):
        raise DeriveError(f"{model}: a checkpoint without fp8_kv_cache and fp8_indexer; the cache "
                          f"records below are the fp8 ones")
    indexed = [t == "full" for t in sharing]
    base = base_dtype(cfg, raw, model)
    act = DTYPE_WIDTHS[base]
    g = weight_dtype(cfg, raw, model)
    width = mistral_large4_quant_classes(raw, model, layers, first_dense, indexed)

    def put(node, w):
        """Say the node's stored width where it differs from the global one, with the block scale
        of an FP8 weight under a global width that is not itself FP8."""
        if w != g:
            node["weight_dtype"] = w
            if w == "fp8":
                node["weight_scale"] = dict(FP8_BLOCK_SCALE)
        return node

    def traffic(role, nbytes):
        return dict(norm(role), bytes_per_token=int(nbytes))

    # fp8_ds_mla: the latent in fp8, one float32 scale per 128 of it, the rope part in bf16;
    # "auto" (a bf16 cache) holds the whole 576-wide vector at two bytes.
    kv_record = lora + (lora // 128) * 4 + rope * 2
    kv_auto = (lora + rope) * DTYPE_WIDTHS["bf16"]
    index_record = index_dim + 4

    def attention_nodes(nope, owner, has_index):
        out = []
        if owner:
            out += [put(gemm("kv_a_proj", lora + (0 if nope else rope), hidden), "bf16"),
                    traffic("kv_a_layernorm", 2 * lora * act)]
        out += [put(gemm("q_proj", nq * dh, hidden), width["attn"]),
                put(gemm("kv_b_proj", nq * ((nope_w + rope if nope else nope_w) + v_dim), lora),
                    "bf16")]
        if has_index:
            out += [traffic("index_q_input_norm", 2 * hidden * act),
                    put(gemm("index_wq_b", index_heads * index_dim, hidden), width["indexer"]),
                    put(gemm("index_wk_weights_proj", index_dim + index_heads, hidden), "bf16"),
                    traffic("index_k_norm", 2 * index_dim * act),
                    {"op": "Attention", "holds_engine_kv": False, "role": "block_index_scores",
                     "kind": "gqa", "n_q": index_heads, "n_kv": 1, "d_h": index_dim,
                     "caches": [{"name": "index", "kind": "index", "owned": True,
                                 "bytes_per_entry": index_record}]}]
        attn = attention(cfg, model, kind="sparse_mla")
        attn["caches"] = [{"name": "kv", "kind": "kv", "owned": owner, "bytes_per_entry": kv_record,
                           "bytes_by_cache_dtype": {"auto": kv_auto}}]
        out += [attn,
                put(gemm("o_proj", hidden, nq * dh), width["attn"]),
                collective("AllReduce", "attn_out"),
                traffic("post_attn_norm", 3 * hidden * act)]
        return out

    def mlp_nodes(dense):
        if dense:
            gate_up, down = dense_mlp(cfg, model, hidden)
            return [put(gate_up, width["dense"]), put(down, width["dense"]),
                    collective("AllReduce", "mlp_out")]
        nodes = moe_block(cfg, model, hidden, raw, family="PixtralForConditionalGeneration",
                          routed_width=width["experts"] if width["experts"] != g else None,
                          shared_width=width["shared"] if width["shared"] != g else None)
        for n in nodes:
            if n.get("weight_dtype") == "fp8" and g != "fp8":
                n["weight_scale"] = dict(FP8_BLOCK_SCALE)
        return [*nodes, collective("All2All", "moe_dispatch_combine"),
                collective("AllReduce", "mlp_out")]

    kinds, sequence, made = [], [], {}
    for i in range(layers):
        dense = i < first_dense
        owner = sources[i] == i
        kid = (f"{'dense' if dense else 'moe'}_{'nope' if flags[i] else 'rope'}_"
               f"{'own' if owner else 'share'}_{'idx' if indexed[i] else 'sidx'}")
        if kid not in made:
            nodes = [traffic("input_norm", 2 * hidden * act),
                     *attention_nodes(flags[i], owner, indexed[i]), *mlp_nodes(dense)]
            made[kid] = {"id": kid, "nodes": nodes, "edges": chain(nodes)}
            kinds.append(made[kid])
        sequence.append(kid)

    embed = {"op": "Gather", "role": "embed_tokens", "rows": vocab, "row_bytes": hidden * act,
             "rows_per_token": 1, "out_bytes_per_token": hidden * act, "shard": "rows"}
    head = [traffic("final_norm", 2 * hidden * act),
            put(gemm("lm_head", vocab, hidden), "bf16")]
    extras: dict[str, Any] = {
        "global": {"architecture": raw["architectures"][0], "context_window": max_pos},
        "embedding": [embed, collective("AllReduce", "embed_out")],
        "head": head,
    }

    mtp = cfg.get("mtp_config") or {}
    if not mtp:
        return kinds, compress(sequence), extras
    d_layers = whole(require_key(mtp, "num_layers", model), "mtp.n_layers")
    depth = whole(require_key(mtp, "depth", model), "mtp.depth")
    markov = whole(require_key(mtp, "markov_rank", model), "mtp.dspark.markov_rank")
    windows = set(require_key(mtp, "ragged_attention", model))
    targets = [whole(t, "mtp.target_activation_layers")
               for t in require_key(mtp.get("dflash_config") or {}, "target_layer_ids", model)]
    if (mtp.get("head_type") != "rnn" or mtp.get("draft_input") != "position_specific"
            or mtp.get("norm_strategy") != "eagle" or len(windows) != 1 or min(windows) < 1
            or sorted(set(targets)) != targets or any(not 0 <= t < layers for t in targets)
            or depth < 2):
        raise DeriveError(f"{model}: an mtp block this handler does not price (rnn head, "
                          f"position-specific masks, eagle norm, one window, ascending targets)")
    window = windows.pop()
    aux = draft_aux_hidden_state_layers({"dflash_config": {"target_layer_ids": targets}}, model,
                                        layers, states=len(targets))

    # A draft layer is a dense MLA block of the target's geometry, BF16 in both checkpoints
    # (get_mistral_large_4_dspark_config clears the quantization config), its latent projection
    # present on every layer (the drafter owns its cache) and attending a sliding window.
    d_attn = attention(cfg, model, kind="mla")
    d_attn["window"] = window
    d_nodes = [traffic("input_norm", 2 * hidden * act),
               put(gemm("kv_a_proj", lora + rope, hidden), "bf16"),
               traffic("kv_a_layernorm", 2 * lora * act),
               put(gemm("q_proj", nq * dh, hidden), "bf16"),
               put(gemm("kv_b_proj", nq * (nope_w + v_dim), lora), "bf16"),
               d_attn,
               put(gemm("o_proj", hidden, nq * dh), "bf16"),
               collective("AllReduce", "attn_out"),
               traffic("post_attn_norm", 3 * hidden * act)]
    gate_up, down = dense_mlp(cfg, model, hidden)
    d_nodes += [put(gate_up, "bf16"), put(down, "bf16"),
                collective("AllReduce", "mlp_out")]
    mix = [put(gemm("dspark_target_projection", hidden, hidden * len(targets)), "bf16"),
           traffic("dspark_target_norm", 2 * hidden * act)]
    # The context pass derives each draft layer's latent KV from the target states with that
    # layer's own kv_a_proj, so its weights are the layer's (aliased) and the layers are kinds of
    # their own: an alias needs one weight to read, and a repeated kind holds several.
    ctx = []
    for d in range(d_layers):
        ctx += [dict(gemm(f"dspark_context_kv_a_{d}", lora + rope, hidden),
                     aliases=f"dspark_{d}.kv_a_proj"),
                traffic(f"dspark_context_kv_norm_{d}", 2 * lora * act),
                traffic(f"dspark_context_kv_rope_insert_{d}", (lora + rope) * act * 2)]
    d_ids = [f"dspark_{d}" for d in range(d_layers)]
    kinds += [{"id": kid, "nodes": d_nodes, "edges": chain(d_nodes)} for kid in d_ids]
    kinds += [{"id": "dspark_context_mix", "nodes": mix, "edges": chain(mix)},
              {"id": "dspark_context", "nodes": ctx, "edges": chain(ctx)}]
    extras["speculator"] = {
        "method": "dspark",
        "num_spec_tokens": depth,
        "drafting": "parallel_block",
        "embedding": [{**embed, "role": "dspark_embed_tokens", "aliases": "embedding.embed_tokens"},
                      collective("AllReduce", "dspark_embed_out")],
        "stack": {"pattern": d_ids, "repeat": 1},
        "context_stack": {"prologue": ["dspark_context_mix"], "pattern": ["dspark_context"],
                          "repeat": 1},
        "head": [traffic("dspark_final_norm", 2 * hidden * act),
                 dict(gemm("dspark_lm_head", vocab, hidden), aliases="head.lm_head")],
        "sequential_head": [
            {"op": "Gather", "role": "markov_w1", "rows": vocab, "row_bytes": markov * act,
             "rows_per_token": 1, "out_bytes_per_token": markov * act},
            put(gemm("joint_proj", 3 * markov, hidden + 2 * markov), "bf16"),
            put(gemm("markov_w2", vocab, markov), "bf16"),
        ],
        "aux_hidden_state_layers": aux,
    }
    return kinds, compress(sequence), extras


# --- Amazon Ergo ------------------------------------------------------------------------
# Every citation in this section is vllm-project/vllm at 3b3ffc977c2acdaebfd3b02ac61ad88584266408,
# where ErgoForCausalLM is native (model_executor/models/registry.py:102 -> vllm/models/ergo,
# vllm/models/ergo/__init__.py:9).
ERGO_ARCH = "ErgoForCausalLM"
ERGO_SOURCE = "vllm/models/ergo@3b3ffc97"

# The ErgoForCausalLM config keys this deriver reads, and the ones it reads only to refuse a
# value the model code does not build. Any other key is refused: ErgoConfig keeps unknown keys
# (configs.py:42-66), and one the model code reads later would change the graph unseen.
ERGO_KEYS = frozenset({
    "architectures", "model_type", "bos_token_id", "eos_token_id", "pad_token_id",
    "torch_dtype", "dtype", "vocab_size", "hidden_size", "num_hidden_layers",
    "num_attention_heads", "num_key_value_heads", "head_dim", "max_position_embeddings",
    "rope_theta", "rms_norm_eps", "global_attention_every_n_layers", "local_attention_window",
    "global_attention_scale", "num_experts", "num_experts_per_tok", "num_dense_blocks",
    "first_dense_intermediate_size", "moe_intermediate_size", "shared_intermediate_size",
    "moe_routed_scaling_factor", "moe_expert_output_rms_norm", "tie_word_embeddings",
    "quantization_config",
    # Read by nothing under vllm/models/ergo: intermediate_size (the dense and expert widths
    # are first_dense_intermediate_size and moe_intermediate_size, moe.py:74-87, 147),
    # model_flavor, source_tp_size and moe_load_balance_strategy (training-side; EPLB is the
    # engine's parallel_config, moe.py:118-126). moe_routing_method and moe_latent_size are
    # refused below unless they state what the code builds.
    "intermediate_size", "model_flavor", "source_tp_size", "moe_load_balance_strategy",
    "moe_routing_method", "moe_latent_size",
})


def ergo_expert_width(cfg: dict[str, Any], raw: dict[str, Any],
                      model: str) -> tuple[str | None, dict[str, int] | None]:
    """The stored width of an Ergo checkpoint's routed experts, and its scale layout where the
    format does not fix one; (None, None) for an unquantized checkpoint.

    Both pre-quantized Ergo checkpoints quantize the routed experts and nothing else, whatever
    config.json omits. quant_method mxfp4 loads as Mxfp4Config
    (model_executor/layers/quantization/__init__.py:184; GptOssMxfp4Config claims model_type
    gpt_oss only, quantization/mxfp4.py:136-154), which gives every LinearBase
    UnquantizedLinearMethod and quantizes RoutedExperts alone (mxfp4.py:99-121). quant_method
    mxfp8 loads as ModelOptMxFp8Config (__init__.py:193), and Ergo hands its linears no quant
    config at all for it (non_expert_linear_quant_config, nvidia/moe.py:53-61: "Pre-quantized
    Ergo MXFP8 checkpoints only quantize routed experts; attention, dense FFN and shared-expert
    linears stay BF16 even though config.json omits ignored_layers"). The router, the embedding
    and the head are built with no quant config in either (moe.py:133-139, nvidia/model.py:
    123-128, 196-200). MXFP4's E8M0 scale per 32 is the format's own (DType.IntrinsicScale);
    MXFP8 is E4M3 with a U8 scale per 32 (MXFP8_BLOCK_SIZE, MXFP8_SCALE_DTYPE,
    quantization/utils/mxfp8_utils.py:12-13), which the expert node states."""
    quant = raw_quant(raw, model) or raw_quant(cfg, model)
    if not quant:
        return None, None
    method = str(quant.get("quant_method", "")).lower()
    if method == "mxfp4":
        unread = sorted(set(quant) - {"quant_method"})
        if unread:
            raise DeriveError(f"{model}: an mxfp4 block states {unread}; Mxfp4Config reads an "
                              f"ignore list this handler does not place")
        return "mxfp4", None
    if method == "mxfp8":
        if quant.get("weight_block_size") != [1, 32]:
            raise DeriveError(f"{model}: an mxfp8 checkpoint states weight_block_size "
                              f"{quant.get('weight_block_size')!r}; MXFP8 is a 1 x 32 block")
        unread = sorted(set(quant) - {"quant_method", "activation_scheme", "weight_block_size"})
        if unread:
            raise DeriveError(f"{model}: an mxfp8 block states {unread}; this handler places "
                              f"MXFP8 on the routed experts alone")
        return "fp8", {"elements": 32, "bytes": 1}
    raise DeriveError(f"{model}: quant_method {quant.get('quant_method')!r}; Ergo's MoE treats "
                      f"Mxfp4Config and ModelOptMxFp8Config as pre-quantized experts "
                      f"(moe.py:129-131, 161-165) and this handler prices those two")


def handler_ergo(cfg, raw, model):
    """Amazon Ergo (ErgoForCausalLM, vllm/models/ergo/nvidia/model.py@3b3ffc97): a GQA MoE
    decoder with a 3:1 sliding-window/global attention pattern, ungated ReLU-squared experts
    with a per-expert output norm, one shared expert, and an fp32 residual stream.

    The layer (ErgoDecoderLayer, model.py:36-112):

      * attention (ErgoAttention, nvidia/attention.py:23-106): a fused QKV projection of
        (nq + 2 nkv) d_h rows (:36-44), one fused kernel for the per-head fp32 Q and K RMSNorm
        and the RoPE (fused_qk_norm_rope, :91-103), GQA, and the row-parallel wo. Layer i is a
        sliding-window layer with RoPE when (i + 1) % global_attention_every_n_layers != 0 and
        a global NoPE layer otherwise (ErgoConfig.is_local_layer, configs.py:68-69;
        rotary_emb is None on a global layer, attention.py:56-70); the window is
        local_attention_window, counted as vLLM counts it, current token included
        (per_layer_sliding_window, :81-84). global_attention_scale multiplies the softmax scale
        (:71-73) and adds no work;
      * two residual boundaries a layer, each one fused kernel (residual_norm,
        nvidia/ops/norm.py:104-144; model.py:87-112): it reads the branch output and the fp32
        residual stream, writes the stream back, and writes the next projection's normed input
        in the model dtype. The post-FFN one of an MoE layer also reads the shared expert's
        output and applies its norm (shared, shared_scale). The last layer's post-FFN boundary
        applies the final norm (next_norm = self.norm, model.py:160-164), so the head has no
        norm of its own; layer 0's attention_norm runs once on the fp32 embedding
        (model.py:153-154), stated with the embedding;
      * the FFN: on the first num_dense_blocks layers a dense ReLU-squared MLP of
        first_dense_intermediate_size (ErgoMLP, moe.py:64-94: up, ReLUSquaredActivation,
        down; configs.py:71-72); on the rest the MoE (ErgoMoE, moe.py:97-312): the shared
        expert, an up and a down projection of shared_intermediate_size around ReLU squared,
        TP-sharded (:214-231); the router, a GateLinear of [num_experts x hidden] at bf16
        (params_dtype=torch.bfloat16, :133-139) with an fp32 score bias that is no node; the
        routed experts, num_experts at top num_experts_per_tok, ungated
        (activation="relu2_no_mul", :143-166), sigmoid-scored with the bias and routed scaling
        (routing selection, no node, MOE_FAMILIES); and the finalize that RMS-normalises each
        route with its own expert's scale before the weighted sum (fused_post_expert_finalize,
        :265-290; model_executor/layers/fused_moe/post_expert_norm.py:139-180).
      * the reductions an MoE layer runs depend on the mode, each its own node. Under tensor
        parallelism without expert parallelism the experts are TP-sharded, their GEMM2 rows
        are partial sums and RMS is not linear in them, so the top_k route rows and the
        shared expert's partial row are all-reduced together BEFORE the norm (pack_routes,
        ops/moe.py:34-56, [K + 1, T, H]; moe.py:168-178, 271-277), and nothing else reduces
        (skip_final_all_reduce, shared_down_proj reduce_results False, :178, 226). Under
        expert parallelism the experts are whole on a rank: with a dispatch (data
        parallelism) the all-to-all moves the routes; without one, each rank's finalized
        output is partial over its experts and is all-reduced once (moe_combine), and the
        shared expert's down projection all-reduces its own output (shared_out). Ergo refuses
        TP-sharded experts beside data or sequence parallelism (:172-177).

    Embedding and head: the token table is fp32 (VocabParallelEmbedding(params_dtype=
    torch.float32), model.py:123-128), so its rows and its vocabulary-parallel all-reduce are
    4 B an element. The LM head is a ParallelLMHead built with no quant config and no
    params_dtype (model.py:196-200), so its weight is bf16 in every checkpoint. ErgoConfig sets
    head_dtype float32 (configs.py:64-65), which on CUDA runs the head as torch.mm of the bf16
    weight with out_dtype float32 (LogitsProcessor._apply_head,
    model_executor/layers/logits_processor.py:145-185): the weight read stays bf16 and only the
    logits are fp32, which no node of the head states.

    The checkpoints' widths are ergo_expert_width's: MXFP4 or MXFP8 routed experts beside bf16
    everywhere else, or bf16 throughout.

    KNOWN GAPS, recorded rather than priced:
      * Under EP the finalize reads only the rank's local routes, where post_expert_norm
        charges every rank all top_k rows; no node scales its bytes by the expert-parallel
        width (as for Muse Spark).
      * expert_output_norm_scale, one fp32 hidden-wide row per local expert slot
        (moe.py:195-211), is stated as one replicated resident table in the embedding section
        (8 MiB a layer at 256 x 8192, 504 MiB over 63 layers): a layer-kind node must launch work,
        and this table launches none. Under PP every stage would hold its own layers' rows, and
        the table is not split by stage. Under EP a rank holds only its local experts' rows; the Gather cannot state a
        division by the expert-parallel width, so it overstates them there.
      * The finalize's per-route read of those scale rows, the residual coefficients, the
        router bias and the norm weights are vectors no node states.
      * The strict-thinking logits processor vLLM adds for tokenizer_mode ergo
        (model_executor/models/config.py, strict_thinking.py) runs on the sampled rows'
        logits, outside the graph."""
    def whole(v, key):
        if isinstance(v, bool) or not isinstance(v, int):
            raise DeriveError(f"{model}: {key} is {v!r}, not a whole number")
        return v

    def positive(key):
        v = whole(require_key(cfg, key, model), key)
        if v < 1:
            raise DeriveError(f"{model}: {key} is {v}; this architecture needs at least 1")
        return v

    unread = sorted(set(cfg) - ERGO_KEYS)
    if unread:
        raise DeriveError(f"{model}: the config states {unread}, which this handler does not read")
    hidden = positive("hidden_size")
    layers = positive("num_hidden_layers")
    nq = positive("num_attention_heads")
    nkv = positive("num_key_value_heads")
    dh = positive("head_dim")
    vocab = positive("vocab_size")
    experts = whole(cfg.get("num_experts", 0), "num_experts")
    if experts < 1:
        raise DeriveError(f"{model}: num_experts {experts}; vLLM refuses a dense Ergo model "
                          f"(model.py:61-62)")
    top_k = positive("num_experts_per_tok")
    if top_k > experts:
        raise DeriveError(f"{model}: top-{top_k} routing over {experts} experts")
    dense_blocks = whole(cfg.get("num_dense_blocks", 1), "num_dense_blocks")
    if not 0 <= dense_blocks < layers:
        raise DeriveError(f"{model}: num_dense_blocks {dense_blocks} for {layers} layers")
    dense_ffn = positive("first_dense_intermediate_size") if dense_blocks else 0
    moe_ffn = positive("moe_intermediate_size")
    shared_ffn = positive("shared_intermediate_size")
    every = positive("global_attention_every_n_layers")
    window = positive("local_attention_window")
    if cfg.get("moe_expert_output_rms_norm", True) is not True:
        raise DeriveError(f"{model}: moe_expert_output_rms_norm is off, which vLLM refuses "
                          f"(moe.py:113-114)")
    if cfg.get("moe_routing_method", "sigmoid_topk") != "sigmoid_topk":
        raise DeriveError(f"{model}: moe_routing_method {cfg.get('moe_routing_method')!r}; vLLM "
                          f"builds sigmoid top-k routing whatever it says (moe.py:143-158)")
    if int(cfg.get("moe_latent_size") or 0):
        raise DeriveError(f"{model}: moe_latent_size is set; vLLM's Ergo builds no latent "
                          f"projection, so the config describes another model")
    if cfg.get("tie_word_embeddings"):
        raise DeriveError(f"{model}: tie_word_embeddings is set; ErgoForCausalLM builds its own "
                          f"lm_head and never ties it (model.py:196-200)")
    base = base_dtype(cfg, raw, model)
    if base != "bf16":
        raise DeriveError(f"{model}: the model dtype is {base}; the fp32 residual boundaries "
                          f"are priced against bf16 activations")
    act = DTYPE_WIDTHS[base]
    fp32 = DTYPE_WIDTHS["fp32"]
    expert_width, expert_scale = ergo_expert_width(cfg, raw, model)

    def traffic(role, nbytes):
        return dict(norm(role), bytes_per_token=int(nbytes))

    def at_base(node):
        # Built with no quant config in every checkpoint (the router, the head).
        node["weight_dtype"] = base
        return node

    # One residual boundary: read the branch (and the shared expert's output), read and write
    # the fp32 stream, write the next normed input.
    def boundary(role, shared=False):
        return traffic(role, hidden * act * (2 if shared else 1) + 2 * hidden * fp32 + hidden * act)

    def attention_nodes(local):
        attn = {"op": "Attention", "holds_engine_kv": True, "kind": "swa" if local else "gqa",
                "n_q": nq, "n_kv": nkv, "d_h": dh}
        if local:
            attn["window"] = window
        return [
            gemm("qkv_proj", (nq + 2 * nkv) * dh, hidden),
            # The fused per-head Q and K norm and, on a local layer, the RoPE, in place on q
            # and k: read and written once.
            traffic("qk_norm_rope", 2 * (nq + nkv) * dh * act),
            attn,
            gemm("o_proj", hidden, nq * dh),
            collective("AllReduce", "attn_out"),
            boundary("post_attn_norm"),
        ]

    def dense_nodes():
        return [
            gemm("mlp_up", dense_ffn, hidden),
            # ReLU squared: read the up projection's output, write it.
            traffic("mlp_act", 2 * dense_ffn * act),
            gemm("mlp_down", hidden, dense_ffn),
            collective("AllReduce", "mlp_out"),
            boundary("post_ffn_norm"),
        ]

    def moe_nodes():
        experts_node = {"op": "GroupedGEMM", "shared": False, "role": "experts", "n": moe_ffn,
                        "k": hidden, "experts": experts, "top_k": top_k, "ungated": True}
        if expert_width:
            experts_node["weight_dtype"] = expert_width
        if expert_scale:
            experts_node["weight_scale"] = dict(expert_scale)
        return [
            gemm("shared_up", shared_ffn, hidden),
            traffic("shared_act", 2 * shared_ffn * act),
            gemm("shared_down", hidden, shared_ffn),
            # Under EP the shared expert's row-parallel down projection reduces its own output
            # (reduce_results = not tp_experts, moe.py:222-229).
            collective("AllReduce", "shared_out"),
            at_base(gemm("router", experts, hidden)),
            experts_node,
            collective("All2All", "moe_dispatch_combine"),
            # TP-sharded experts: the top_k partial route rows and the shared expert's partial
            # row, all-reduced together before the norm.
            dict(collective("AllReduce", "moe_route_rows"),
                 bytes_per_token=(top_k + 1) * hidden * act),
            # The finalize: read each route's row, norm it with its expert's scale, weight it,
            # and write the sum at the activation width (round_routes, moe.py:278-290).
            traffic("post_expert_norm", top_k * hidden * act + hidden * act),
            dict(collective("AllReduce", "moe_combine"), bytes_per_token=hidden * act),
            boundary("post_ffn_norm", shared=True),
        ]

    kinds, sequence, seen = [], [], set()
    for i in range(layers):
        local = (i + 1) % every != 0
        moe_layer = i >= dense_blocks
        kid = ("swa" if local else "full") + ("_moe" if moe_layer else "_dense")
        sequence.append(kid)
        if kid in seen:
            continue
        seen.add(kid)
        nodes = attention_nodes(local) + (moe_nodes() if moe_layer else dense_nodes())
        kinds.append({"id": kid, "nodes": nodes, "edges": chain(nodes)})

    embed = {"op": "Gather", "role": "embed_tokens", "rows": vocab, "row_bytes": hidden * fp32,
             "rows_per_token": 1, "out_bytes_per_token": hidden * fp32, "shard": "rows"}
    embedding = [
        embed,
        # The vocabulary-parallel lookup's partials, all-reduced at the table's fp32 width.
        dict(collective("AllReduce", "embed_out"), bytes_per_token=hidden * fp32),
        # Layer 0's attention_norm, the one norm no residual boundary fuses: read the fp32
        # embedding, write the bf16 projection input (model.py:153-154).
        traffic("input_norm", hidden * fp32 + hidden * act),
    ]
    # expert_output_norm_scale, one fp32 hidden-wide row per expert slot of every MoE layer
    # (moe.py:195-211), read inside the finalize kernel: resident only, and stated once here
    # for all MoE layers, because a layer-kind node must launch work of its own.
    embedding.append({"op": "Gather", "role": "expert_output_norm_scale",
                      "rows": (layers - dense_blocks) * experts, "row_bytes": hidden * fp32,
                      "resident_only": True})
    if any(k["id"].startswith("swa") for k in kinds):
        # The one RoPE table every local layer shares: get_rope caches by its arguments
        # (_ROPE_DICT, rotary_embedding/__init__.py:27, 70-71), and Ergo asks for fp32 cos/sin
        # over max_position_embeddings positions (attention.py:56-70), cast to fp32 at build
        # (rotary_embedding/base.py:59-64). The fused QK-norm/RoPE kernel indexes it, so it is
        # resident only: 1,048,576 x 128 x 4 B = 512 MiB a rank.
        embedding.append({"op": "Gather", "role": "rope_cos_sin_cache",
                          "rows": positive("max_position_embeddings"),
                          "row_bytes": dh * fp32, "resident_only": True})
    extras = {
        "global": {"architecture": raw["architectures"][0]},
        "embedding": embedding,
        # The final norm is the last layer's post-FFN boundary.
        "head": [at_base(gemm("lm_head", vocab, hidden))],
    }
    return kinds, compress(sequence), extras


# --- Reflection Beam ----------------------------------------------------------------------
# Every citation in this section is vllm-project/vllm at 3b3ffc977c2acdaebfd3b02ac61ad88584266408,
# where BeamForCausalLM is native (model_executor/models/registry.py:84 -> vllm/models/beam) and
# its DFlash2 drafter DFlash2BeamDraftModel is a speculative model (registry.py:701 ->
# DFlash2BeamForCausalLM, vllm/models/beam/nvidia/dflash2.py:540).
BEAM_ARCH = "BeamForCausalLM"
BEAM_SOURCE = "vllm/models/beam/nvidia@3b3ffc97"

# The BeamForCausalLM config keys this deriver reads, and the ones it reads only to refuse a value
# the model code does not build. Any other key is refused: BeamConfig keeps unknown keys
# (transformers_utils/configs/beam.py:19-108, **kwargs), and one the model code reads later would
# change the graph unseen.
BEAM_KEYS = frozenset({
    "architectures", "model_type", "bos_token_id", "eos_token_id", "pad_token_id",
    "torch_dtype", "dtype", "transformers_version", "vocab_size", "hidden_size",
    "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
    "head_dim", "hidden_act", "max_position_embeddings", "rms_norm_eps", "tie_word_embeddings",
    "rope_parameters", "attention_bias", "sliding_window", "layer_types", "mlp_layer_types",
    "moe_intermediate_size", "num_experts_per_tok", "num_experts", "norm_topk_prob", "n_group",
    "topk_group", "routed_scaling_factor", "final_logit_softcapping", "quantization_config",
    # Read by nothing under vllm/models/beam: training-side or Transformers-side settings.
    "initializer_range", "use_cache", "attention_dropout", "output_router_logits",
})


def beam_ct_fp8(raw: dict[str, Any], model: str) -> dict[str, Any] | None:
    """The compressed-tensors block of a Beam FP8 checkpoint where it is the one this handler
    places, or None where the checkpoint states none or another method.

    Only FP8 with one E4M3 weight scale per output channel and dynamic per-token activation
    scales is accepted: every group targets Linear, so vLLM quantizes every linear and the routed
    experts (CompressedTensorsConfig.get_scheme_dict and the MoE method, which asks expert 0's
    projections) except what `ignore` names; RedHatAI's FP8-dynamic checkpoints are the
    precedent. A block or channel group of another shape stores other bytes and is refused."""
    quant = raw_quant(raw, model)
    if str(quant.get("quant_method", "")).lower() != "compressed-tensors":
        return None
    groups = list((quant.get("config_groups") or {}).values())
    if not groups:
        raise DeriveError(f"{model}: a compressed-tensors block with no config_groups")
    for g in groups:
        w = (g or {}).get("weights") or {}
        a = (g or {}).get("input_activations") or {}
        if ((g or {}).get("targets") != ["Linear"] or w.get("num_bits") != 8
                or w.get("type") != "float" or w.get("strategy") != "channel"
                or w.get("block_structure") or w.get("group_size") or w.get("dynamic")
                or a.get("num_bits") != 8 or a.get("type") != "float"
                or a.get("strategy") != "token" or a.get("dynamic") is not True
                or (g or {}).get("output_activations")):
            raise DeriveError(f"{model}: a compressed-tensors group other than FP8 per-channel "
                              f"weights with dynamic per-token activations on Linear: {g!r}")
    if quant.get("kv_cache_scheme"):
        raise DeriveError(f"{model}: the block states a kv_cache_scheme, which sets the engine's "
                          f"cache format; this handler prices a checkpoint that states none")
    return quant


def beam_quantization(raw: dict[str, Any], model: str) -> str | None:
    """Which of the placed quantization layouts a Beam checkpoint states: "compressed-tensors"
    (FP8, beam_ct_fp8), "modelopt" (a uniform quant_algo read per module from its exclusion list,
    modelopt_placed) or None for an unquantized checkpoint. Any other is refused."""
    quant = raw_quant(raw, model)
    if not quant:
        return None
    method = str(quant.get("quant_method", "")).lower()
    if method == "compressed-tensors":
        beam_ct_fp8(raw, model)
        return method
    if method == "modelopt" and str(quant.get("quant_algo", "")).upper() == "NVFP4":
        return method
    raise DeriveError(f"{model}: quant_method {quant.get('quant_method')!r} "
                      f"(quant_algo {quant.get('quant_algo')!r}); the Beam handler places "
                      f"compressed-tensors FP8 and ModelOpt NVFP4 checkpoints")


def handler_beam(cfg, raw, model):
    """Reflection Beam (BeamForCausalLM, vllm/models/beam/nvidia/model.py@3b3ffc97): a GQA MoE
    decoder with a sliding-window/RoPE and full/NoPE hybrid, per-head Q/K RMSNorm, a sigmoid
    attention output gate, sandwich norms, dense first layers and grouped-sigmoid routed experts.

    The layer (BeamDecoderLayer, model.py:77-187):

      * attention (BeamAttention, attention.py:39-231): the Q, K and V projections and the output
        gate's projection (q_proj, k_proj, v_proj and self_attn.gate_proj in the checkpoint), and
        the graph states them as the checkpoint holds them, a fused QKV of (nq + 2 nkv) d_h rows
        and the gate's nq d_h rows (g_proj). The engine builds the two as one merged
        qkv_gate_proj when num_key_value_heads >= tp and as qkv_proj and output_gate_proj
        otherwise (use_merged_qkv_gate, :35-36, 72-102), which is lowering. Then one fused kernel
        normalises Q and K per head and applies RoPE on a sliding layer or the SSMax query scale
        on a full NoPE layer (beam_qk_norm_rope, attention_ops.py:70-250; :160-165), read and
        written once; GQA attention over sliding_window tokens counted as vLLM counts them,
        current token included (per_layer_sliding_window, attention.py:132-144), or the whole
        context on a full layer; the output gate, attn_out * sigmoid(gate + gate_bias), one
        kernel that reads the output and the gate and writes the product (beam_output_gate,
        attention_ops.py:35-67); the row-parallel o_proj and its all-reduce.
      * two residual boundaries a layer, each one fused kernel (beam_norm_residual_norm,
        layernorm.py:73-191): it reads the branch output and the bf16 residual, applies the
        post norm and the depth-scaled residual add, and writes the new residual and the next
        sublayer's normed input. After attention that is post_attention_layernorm then
        pre_feedforward_layernorm; after the FFN, post_feedforward_layernorm then the NEXT
        layer's input_layernorm (model.py:158-187, 309-320), and after the last layer the final
        norm (next_norm = self.norm), so the head has no norm of its own. Layer 0's input norm
        runs once on the embedding (beam_rms_norm, model.py:158-162), stated with the embedding.
        Where the engine fuses the all-reduce into the boundary (BeamAllReduceWorkspace,
        allreduce.py:17-107, 110-244) is lowering; the graph states the collective and the
        boundary as two nodes.
      * the FFN: on the layers mlp_layer_types calls dense, a SwiGLU MLP of intermediate_size
        whose fp32 SiLU-and-multiply is a kernel of its own (BeamMLP, moe.py:23-61;
        beam_silu_mul, activation.py:10-28); on the sparse ones the MoE (BeamSparseMoeBlock,
        moe.py:64-132): an fp32 GateLinear router of num_experts rows (MOE_FAMILIES), and the
        routed experts, num_experts at top num_experts_per_tok of moe_intermediate_size, scored
        by grouped sigmoid with an fp32 correction bias and scaled by routed_scaling_factor at
        the output (routing selection, no node, MOE_FAMILIES). No shared expert.

    Embedding and head: the token table and its vocabulary-parallel all-reduce at the model
    dtype; the RoPE table every sliding layer shares, fp32 cos/sin over max_position_embeddings
    positions (get_rope(..., dtype=torch.float32), attention.py:124-130; one table by
    get_rope's cache), resident only, 1,048,576 x 128 x 4 B = 512 MiB a rank, which the fused
    Q/K-norm kernel indexes; the untied lm_head, built with the quant config and left
    unquantized by both checkpoints' lists.

    The checkpoints' widths: BF16 throughout (the router fp32); the FP8 checkpoint's
    compressed-tensors block (beam_ct_fp8) quantizes every linear and the routed experts and
    ignores lm_head, the embedding and the routers; the NVFP4 checkpoint's ModelOpt list
    quantizes the routed experts alone, and leaves attention, the router, the three dense
    layers, the embedding and the head at bf16 (modelopt_placed, MODELOPT_MODULES).

    NOT PRICED, recorded rather than priced:
      * the final logit soft-cap (final_logit_softcapping, beam_softcap_logits, model.py:464-468,
        activation.py:31-59), an fp32 tanh over each logits row, in place, 2 x vocab x act bytes
        a row. It runs on the rows compute_logits receives, and a node of the head is charged
        for every scheduled token (priceHead, substrate/kernel/step_terms.go:384-389), which
        would charge each prefill token a vocabulary's width; it is the engine's sampling pass
        to state (plan.SamplingPlan.ProcessorBytesPerElement, as the vLLM engine's lowering
        states Ergo's strict-thinking logits processor);
      * the SSMax query scale, inside beam_qk_norm_rope with no launch of its own (as
        Mistral-Large-4's);
      * the per-head gate_bias, the router's correction bias, the norm weights and the residual
        coefficients, vectors no node states; the routed scaling, applied by the experts' finalize;
      * under pipeline parallelism a stage's last boundary writes no next normed input and the
        next stage's first layer norms its input on its own (model.py:158-162, 309-320), one
        launch and hidden x act bytes a stage boundary;
      * the KV-cache write that beam_qk_norm_rope fuses for a bf16 cache on FLASH_ATTN or
        FLASHINFER (attention.py:146-150, 190-221) is the attention's cache record, as Muse
        Spark's fused insert is; whether it is a launch of its own is lowering."""
    def whole(v, key):
        if isinstance(v, bool) or not isinstance(v, int):
            raise DeriveError(f"{model}: {key} is {v!r}, not a whole number")
        return v

    def positive(key):
        v = whole(require_key(cfg, key, model), key)
        if v < 1:
            raise DeriveError(f"{model}: {key} is {v}; this architecture needs at least 1")
        return v

    unread = sorted(set(cfg) - BEAM_KEYS)
    if unread:
        raise DeriveError(f"{model}: the config states {unread}, which this handler does not read")
    hidden = positive("hidden_size")
    layers = positive("num_hidden_layers")
    nq = positive("num_attention_heads")
    nkv = positive("num_key_value_heads")
    dh = head_dim(cfg, model)
    vocab = positive("vocab_size")
    if cfg.get("hidden_act", "silu") != "silu":
        raise DeriveError(f"{model}: hidden_act {cfg.get('hidden_act')!r}; BeamMLP refuses any "
                          f"activation but silu (moe.py:51-54)")
    if cfg.get("tie_word_embeddings"):
        raise DeriveError(f"{model}: tie_word_embeddings is set, which BeamForCausalLM refuses "
                          f"(model.py:383-384)")
    if cfg.get("attention_bias"):
        raise DeriveError(f"{model}: attention_bias is set; BeamAttention builds its projections "
                          f"without a bias (attention.py:74-110), so the checkpoint is another "
                          f"model")
    attn_types = require_key(cfg, "layer_types", model)
    mlp_types = require_key(cfg, "mlp_layer_types", model)
    for key, vec, allowed in (("layer_types", attn_types, {"sliding_attention", "full_attention"}),
                              ("mlp_layer_types", mlp_types, {"dense", "sparse"})):
        if not isinstance(vec, list) or len(vec) != layers:
            raise DeriveError(f"{model}: {key} must list one entry per layer ({layers})")
        if set(vec) - allowed:
            raise DeriveError(f"{model}: {key} names {sorted(set(vec) - allowed)}, which "
                              f"BeamConfig refuses (configs/beam.py:50-65)")
    window = positive("sliding_window") if "sliding_attention" in attn_types else None
    rope = cfg.get("rope_parameters")
    blocks = ([b for b in rope.values() if b is not None]
              if isinstance(rope, dict) and set(rope) <= {"sliding_attention", "full_attention"}
              else [rope])
    if len(blocks) != 1 or not isinstance(blocks[0], dict):
        raise DeriveError(f"{model}: rope_parameters {rope!r}; BeamConfig takes RoPE parameters "
                          f"for exactly one layer type (configs/beam.py:66-78)")
    if float(blocks[0].get("partial_rotary_factor", 1.0)) != 1.0:
        raise DeriveError(f"{model}: a partial RoPE, which narrows the table and the rotation "
                          f"this handler prices at head_dim")
    sparse = "sparse" in mlp_types
    ffn = positive("intermediate_size") if "dense" in mlp_types else 0
    if sparse:
        experts = positive("num_experts")
        top_k = positive("num_experts_per_tok")
        positive("moe_intermediate_size")
        if top_k > experts:
            raise DeriveError(f"{model}: top-{top_k} routing over {experts} experts")
    method = beam_quantization(raw, model)
    base = base_dtype(cfg, raw, model)
    act = DTYPE_WIDTHS[base]
    fp32 = DTYPE_WIDTHS["fp32"]

    def traffic(role, nbytes):
        return dict(norm(role), bytes_per_token=int(nbytes))

    # One residual boundary: read the branch and the residual, write the residual and the next
    # normed input, all at the activation width.
    def boundary(role):
        return traffic(role, 4 * hidden * act)

    def attention_nodes(local):
        attn = {"op": "Attention", "holds_engine_kv": True, "kind": "swa" if local else "gqa",
                "n_q": nq, "n_kv": nkv, "d_h": dh}
        if local:
            attn["window"] = window
        return [
            gemm("qkv_proj", (nq + 2 * nkv) * dh, hidden),
            gemm("g_proj", nq * dh, hidden),
            traffic("qk_norm_rope", 2 * (nq + nkv) * dh * act),
            attn,
            # Read the attention output and the gate, write the gated output.
            traffic("attn_output_gate", 3 * nq * dh * act),
            gemm("o_proj", hidden, nq * dh),
            collective("AllReduce", "attn_out"),
            boundary("post_attn_norm"),
        ]

    def dense_nodes():
        return [
            gemm("mlp_gate_up", 2 * ffn, hidden),
            # Read the gate and up halves, write the product.
            traffic("mlp_act", 3 * ffn * act),
            gemm("mlp_down", hidden, ffn),
            collective("AllReduce", "mlp_out"),
            boundary("post_ffn_norm"),
        ]

    def moe_nodes():
        return moe_block(cfg, model, hidden, raw, family=BEAM_ARCH) + [
            collective("All2All", "moe_dispatch_combine"),
            collective("AllReduce", "mlp_out"),
            boundary("post_ffn_norm"),
        ]

    kinds, sequence, seen = [], [], set()
    for i in range(layers):
        local = attn_types[i] == "sliding_attention"
        moe_layer = mlp_types[i] == "sparse"
        kid = ("swa" if local else "full") + ("_moe" if moe_layer else "_dense")
        sequence.append(kid)
        if kid in seen:
            continue
        seen.add(kid)
        nodes = attention_nodes(local) + (moe_nodes() if moe_layer else dense_nodes())
        kinds.append({"id": kid, "nodes": nodes, "edges": chain(nodes)})
    stack = compress(sequence)

    if method == "compressed-tensors":
        quant = beam_ct_fp8(raw, model)
        # The vLLM module each weight node prices (MODELOPT_MODULES' Beam entry), asked of
        # `ignore` on every layer of its kind. The merged qkv_gate_proj the engine builds at
        # num_key_value_heads >= tp holds the q/k/v and output-gate shards, so where the list
        # treats qkv_proj and output_gate_proj alike its answer is theirs.
        paths = dict(MODELOPT_MODULES[BEAM_ARCH]["roles"])
        layers_of: dict[str, list[int]] = {}
        for i, kid in enumerate(sequence):
            layers_of.setdefault(kid, []).append(i)
        placed = []
        for kind in kinds:
            nodes = []
            for node in kind["nodes"]:
                path = paths.get(node.get("role"))
                if node["op"] not in ("GEMM", "GroupedGEMM") or path is None:
                    nodes.append(node)
                    continue
                answers = {ct_ignores(quant, f"model.layers.{i}.{path}", model)
                           for i in layers_of[kind["id"]]}
                if len(answers) != 1:
                    raise DeriveError(f"{model}: the ignore list leaves {node['role']} "
                                      f"unquantized on some {kind['id']} layers and not others")
                nodes.append(dict(node, weight_dtype=base) if answers.pop() else node)
            placed.append(dict(kind, nodes=nodes))
        if len({ct_ignores(quant, f"model.layers.{i}.{p}", model) for i in range(layers)
                for p in ("self_attn.qkv_proj", "self_attn.output_gate_proj")}) != 1:
            raise DeriveError(f"{model}: the ignore list treats the q/k/v and output-gate shards "
                              f"apart, which vLLM refuses for the merged qkv_gate_proj")
        kinds = placed
        # Every group targets Linear alone (beam_ct_fp8), which reaches neither the token table
        # nor the head, a VocabParallelEmbedding and a ParallelLMHead: both stay at the base
        # width whatever `ignore` says (head_left_unquantized).
        if not head_left_unquantized(cfg, raw, model):
            raise DeriveError(f"{model}: the block quantizes lm_head; this handler prices it at "
                              f"the base width")

    embed = {"op": "Gather", "role": "embed_tokens", "rows": vocab, "row_bytes": hidden * act,
             "rows_per_token": 1, "out_bytes_per_token": hidden * act, "shard": "rows"}
    embedding = [
        embed,
        collective("AllReduce", "embed_out"),
        # Layer 0's input_layernorm, the one norm no boundary fuses (model.py:158-162).
        traffic("input_norm", 2 * hidden * act),
    ]
    if window:
        embedding.append({"op": "Gather", "role": "rope_cos_sin_cache",
                          "rows": positive("max_position_embeddings"),
                          "row_bytes": dh * fp32, "resident_only": True})
    extras = {
        "global": {"architecture": raw["architectures"][0]},
        "embedding": embedding,
        # The final norm is the last layer's post-FFN boundary.
        "head": [dict(gemm("lm_head", vocab, hidden), weight_dtype=base)],
    }
    result = (kinds, stack, extras)
    if method == "modelopt":
        result = modelopt_placed(result, raw, model)
    return result


def handler_dflash2_beam(cfg, raw, model):
    """Beam's DFlash2 drafter (architecture DFlash2BeamDraftModel, served by
    DFlash2BeamForCausalLM, vllm/models/beam/nvidia/dflash2.py@3b3ffc97, registry.py:701): the
    DFlash2 drafter handler_dflash2 prices, whose configuration it checks, with the kernels Beam's
    own model code launches in place of the Qwen3 one's (qwen3_dflash2.py:274-287).

      * Each layer (DFlash2BeamDecoderLayer, dflash2.py:177-250) takes the normed input and
        returns the next layer's: each grouped convolution's finish is one kernel with the
        residual add and the next RMSNorm (conv_residual_norm, dflash2_conv_ops.py:9-94), which
        reads the branch and the residual, writes the residual and the normed output, so the
        layer has no input_norm or post_attn_norm of its own and attention_conv_finish and
        mlp_conv_finish each move 4 x hidden x act bytes. The MLP's SiluAndMul is a launch of
        its own (DFlash2BeamMLP, dflash2.py:154-174). Q/K norm and RoPE are Beam's fused kernel
        (beam_qk_norm_rope, dflash2.py:115-151), which with a bf16 cache also writes the block's
        K/V, the attention's cache record, as on the target.
      * Layer 0's input norm runs once over the block before the stack (dflash2.py:520-523),
        the speculator's embedding, and the last layer's conv_residual_norm applies the final
        norm (next_norm = self.norm, :524-532), so the speculator's head has none.
      * The context stack's K/V insert is one kernel for every layer (store_context_kv,
        dflash2_context_ops.py:9-127; dflash2.py:394-512): K norm, RoPE and the cache write for
        all num_hidden_layers layers' K and V, one node of their summed bytes.

    NOT PRICED, beside handler_dflash2's list: the drafter's own RoPE table, bf16 cos/sin over
    max_position_embeddings positions (get_rope with no dtype, dflash2.py:97-102), resident and
    read by beam_qk_norm_rope and store_context_kv; and the candidate logits' soft-cap
    (dflash_config.final_logit_softcapping, LogitsProcessor soft_cap, dflash2.py:564-568)."""
    kinds, stack, extras = handler_dflash2(cfg, raw, model)
    hidden = int(require(cfg, "hidden_size", model))
    layers = int(require(cfg, "num_layers", model))
    ffn = int(require(cfg, "ffn_size", model))
    act = DTYPE_WIDTHS[base_dtype(cfg, raw, model)]
    by_id = {k["id"]: k for k in kinds}

    def roles(nodes):
        return [n.get("role") for n in nodes]

    def traffic(role, nbytes):
        return dict(norm(role), bytes_per_token=int(nbytes))

    layer = by_id["dflash_layer"]["nodes"]
    fused = []
    for n in layer:
        role = n.get("role")
        if role in ("input_norm", "post_attn_norm"):
            continue
        if role in ("attention_conv_finish", "mlp_conv_finish"):
            n = traffic(role, 4 * hidden * act)
        fused.append(n)
        if role == "mlp_gate_up":
            fused.append(traffic("mlp_act", 3 * ffn * act))
    context = by_id["dflash_context"]["nodes"]
    inserts = [n for n in context if str(n.get("role", "")).startswith("dflash_context_kv_insert_")]
    if len(inserts) != layers or len(fused) != len(layer) - 1:
        raise DeriveError(f"{model}: handler_dflash2's layer or context nodes are not the ones "
                          f"the Beam variant rewrites ({roles(layer)}, {roles(context)})")
    context = [n for n in context if n not in inserts] + [
        traffic("dflash_context_kv_insert", sum(n["bytes_per_token"] for n in inserts))]
    kinds = [{"id": "dflash_layer", "nodes": fused, "edges": chain(fused)},
             {"id": "dflash_context", "nodes": context, "edges": chain(context)}]
    speculator = dict(extras["speculator"])
    head = [n for n in speculator["head"] if n.get("role") != "dflash_final_norm"]
    if len(head) != len(speculator["head"]) - 1:
        raise DeriveError(f"{model}: handler_dflash2's speculator head has no dflash_final_norm")
    speculator["head"] = head
    speculator["embedding"] = [traffic("input_norm", 2 * hidden * act)]
    extras = dict(extras, speculator=speculator,
                  head=[n for n in extras["head"] if n.get("role") != "final_norm"])
    return kinds, stack, extras


# The dflash_config keys a Qwen3 DSpark drafter's configuration may state. Read by vLLM's
# Qwen3DSparkModel (model_executor/models/qwen3_dspark.py@3b3ffc97 and the qwen3_dflash.py it
# extends) or by this handler: target_layer_ids (the capture layers, eagle3_utils.py:49-86),
# mask_token_id (qwen3_dflash.py:487-492). The rest are read by no vLLM code at 3b3ffc97 and are
# accepted only at the value that describes what vLLM builds: attention_mode gqa (DFlash attention
# is GQA only), projector_type dspark, markov_head_type vanilla (DSparkMarkovHead is the one head,
# qwen3_dspark.py:47-82), and the confidence-head flags, which the top-level keys decide
# (qwen3_dspark.py:220-231). Any other key may change the attention (causal, use_swa,
# swa_window_size, attention_sink_bias, attention_value_scale, _resolve_layer_attention and
# DFlashQwen3DecoderLayer, qwen3_dflash.py:140-187, 328-345) or the capture (layer_ids,
# use_aux_hidden_state), and is refused.
QWEN3_DSPARK_KEYS = frozenset({
    "attention_mode", "confidence_head_alpha", "confidence_head_with_markov",
    "enable_confidence_head", "markov_head_type", "markov_rank", "mask_token_id",
    "projector_type", "target_layer_ids",
})


def handler_dspark_draft(cfg, raw, model):
    """DSparkDraftModel: vLLM rewrites the architecture by model_type (config/speculative.py:
    809-816@3b3ffc97, "Qwen3 DSpark drafts reuse the DeepSeek-V4 DSpark architecture name"), and
    this deriver prices the Qwen3 one. Any other model_type is refused rather than priced as it."""
    if raw.get("model_type") != "qwen3":
        raise DeriveError(f"{model}: DSparkDraftModel with model_type {raw.get('model_type')!r}; "
                          f"vLLM rewrites only model_type qwen3 to Qwen3DSparkModel "
                          f"(config/speculative.py:809-816@3b3ffc97), and that is the one this "
                          f"deriver prices")
    return handler_qwen3_dspark(cfg, raw, model)


def handler_qwen3_dspark(cfg, raw, model):
    """A Qwen3 DSpark drafter (Qwen3DSparkForCausalLM, model_executor/models/qwen3_dspark.py@
    3b3ffc97, registry.py:724, over DFlashQwen3Model, qwen3_dflash.py:420-), a checkpoint of its
    own that a deployment names as its speculative draft model with method dspark. Amazon's
    Ergo-dspark is the case in hand.

    The graph is the drafter, stated as the speculator a kernel prices beside the target.
    num_hidden_layers DFlash layers (DFlashQwen3DecoderLayer, qwen3_dflash.py:298-372): the input
    norm, a fused QKV projection, the per-head Q and K norms and RoPE (DFlashQwen3Attention,
    :193-296), the attention and o_proj, the post-attention norm and the Qwen3 SwiGLU MLP of
    intermediate_size. The stack runs ONCE a step over block_size positions a request
    (DSparkSpeculatorConfig.resolve_num_speculative_tokens, v1/worker/gpu/spec_decode/dspark/
    config.py:131-137). Every layer here is sliding-window attention over sliding_window tokens,
    and CAUSAL: the config states no is_causal and no dflash_config.causal, so a layer's
    causality is whether its layer_types entry is sliding_attention (_dflash_layer_causal,
    qwen3_dflash.py:88-99), and speculative.py sets no default for this architecture (it does
    for DSparkMiniMaxDraftModel only, :1290-1299). So each query reads its window, current
    token included, and not the whole block.

    Before the pass, the context stack runs over the target's scheduled tokens: the fc
    projection of one captured state per target_layer_ids entry (a replicated linear,
    _get_dflash_fc_input_size, :128-137), the hidden norm, ONE projection of every layer's K and
    V (the layers' K and V rows concatenated after loading, _build_context_kv_buffers,
    :515-541, so those rows are resident twice), and each layer's K norm, RoPE and cache insert
    (precompute_and_store_context_kv). After the pass: the final norm and the target's lm_head
    (the checkpoint ships none; has_own_lm_head is not set, qwen3_dspark.py:321-353), then the
    Markov head once per draft position (DSparkMarkovHead, qwen3_dspark.py:47-94), both of whose
    weights are replicated.

    The captured states are dflash_config.target_layer_ids plus one, in the engine's convention
    (get_eagle3_aux_layers_from_config, eagle3_utils.py:49-86). Ergo's target captures its fp32
    residual stream cast to the model dtype (aux_hidden_states.append(residual.to(self.dtype)),
    vllm/models/ergo/nvidia/model.py:156-159), one bf16 hidden-wide state: the default width.

    NOT PRICED, each small or outside the graph: the token lookup, which reads the target's table
    (the checkpoint ships no embed_tokens; for Ergo that table is fp32, cast to the draft's
    dtype, qwen3_dflash.py:506-508); the draft's own RoPE table (get_rope at the model dtype over
    max_position_embeddings positions, qwen3_dflash.py:247-251), resident once; the confidence
    head (proj [1, hidden + markov_rank] fp32 with a bias, qwen3_dspark.py:165-190), consulted by
    adaptive verification alone; the norms' weight vectors."""
    def whole(v, key):
        if isinstance(v, bool) or not isinstance(v, int):
            raise DeriveError(f"{model}: {key} is {v!r}, not a whole number")
        return v

    def positive(key):
        v = whole(require_key(cfg, key, model), key)
        if v < 1:
            raise DeriveError(f"{model}: {key} is {v}; this architecture needs at least 1")
        return v

    draft = cfg.get("dflash_config")
    if not isinstance(draft, dict):
        raise DeriveError(f"{model}: no dflash_config; the engine reads the capture layers and "
                          f"the mask token from it")
    unread = sorted(set(draft) - QWEN3_DSPARK_KEYS)
    if unread:
        raise DeriveError(f"{model}: dflash_config states {unread}, which this handler does not "
                          f"read; each changes the draft the engine builds")
    for key, want in (("attention_mode", "gqa"), ("projector_type", "dspark"),
                      ("markov_head_type", "vanilla")):
        if draft.get(key, want) != want or cfg.get(key, want) != want:
            raise DeriveError(f"{model}: {key} is {draft.get(key, cfg.get(key))!r}; vLLM's Qwen3 "
                              f"DSpark builds {want} only")
    hidden = positive("hidden_size")
    layers = positive("num_hidden_layers")
    nq = positive("num_attention_heads")
    nkv = positive("num_key_value_heads")
    dh = head_dim(cfg, model)
    vocab = positive("vocab_size")
    ffn = positive("intermediate_size")
    markov = positive("markov_rank")
    block = positive("block_size")
    window = positive("sliding_window")
    if draft.get("markov_rank", markov) != markov:
        raise DeriveError(f"{model}: dflash_config.markov_rank and markov_rank differ")
    if cfg.get("draft_vocab_size", vocab) != vocab:
        raise DeriveError(f"{model}: draft_vocab_size differs from vocab_size; the engine then maps "
                          f"draft ids to target ids, which this handler does not price")
    if cfg.get("hidden_act", "silu") != "silu":
        raise DeriveError(f"{model}: hidden_act {cfg.get('hidden_act')!r}; this handler prices the "
                          f"SwiGLU Qwen3MLP")
    if cfg.get("attention_bias"):
        raise DeriveError(f"{model}: attention_bias is set; this handler prices bias-free projections")
    for key in ("is_causal", "add_swa_attention_sink_bias", "dspark_draft_topk",
                "eagle_aux_hidden_state_layer_ids", "dspark_target_layer_ids", "target_layer_ids",
                "target_hidden_size", "logit_scale"):
        if cfg.get(key) is not None:
            raise DeriveError(f"{model}: {key} is set, which changes the draft this handler prices")
    layer_types = cfg.get("layer_types")
    if layer_types is None or len(layer_types) != layers or set(layer_types) != {"sliding_attention"}:
        raise DeriveError(f"{model}: layer_types {layer_types!r}; this handler prices a draft whose "
                          f"every layer is causal sliding-window attention")
    if not 0 <= whole(draft.get("mask_token_id"), "dflash_config.mask_token_id") < vocab:
        raise DeriveError(f"{model}: the mask token is outside the vocabulary")
    target_layers = positive("num_target_layers")
    targets = draft.get("target_layer_ids") or ()
    aux_layers = draft_aux_hidden_state_layers(cfg, model, target_layers, states=len(targets))
    if raw_quant(cfg, model) or raw_quant(raw, model):
        raise DeriveError(f"{model}: a quantized Qwen3 DSpark checkpoint; this handler prices the "
                          f"unquantized one")
    base = base_dtype(cfg, raw, model)
    act = DTYPE_WIDTHS[base]

    def traffic(role, nbytes):
        return dict(norm(role), bytes_per_token=int(nbytes))

    attention = {"op": "Attention", "holds_engine_kv": True, "kind": "swa", "n_q": nq,
                 "n_kv": nkv, "d_h": dh, "window": window}
    layer = [
        norm("input_norm"),
        gemm("qkv_proj", (nq + 2 * nkv) * dh, hidden),
        # The per-head Q and K norms and RoPE over q and k.
        traffic("qk_norm_rope", 2 * (nq + nkv) * dh * act),
        attention,
        gemm("o_proj", hidden, nq * dh),
        collective("AllReduce", "attn_out"),
        norm("post_attn_norm"),
        gemm("mlp_gate_up", 2 * ffn, hidden),
        gemm("mlp_down", hidden, ffn),
        collective("AllReduce", "mlp_out"),
    ]
    context = [
        gemm("dspark_fc", hidden, hidden * len(targets)),
        traffic("dspark_hidden_norm", 2 * hidden * act),
        gemm("dspark_context_kv", layers * 2 * nkv * dh, hidden),
    ]
    for d in range(layers):
        # The K norm, RoPE and the cache insert over the projected K and V.
        context.append(traffic(f"dspark_context_kv_insert_{d}", 2 * 2 * nkv * dh * act))
    kinds = [{"id": "dspark_layer", "nodes": layer, "edges": chain(layer)},
             {"id": "dspark_context", "nodes": context, "edges": chain(context)}]
    head = [traffic("final_norm", 2 * hidden * act), gemm("lm_head", vocab, hidden)]
    extras = {
        "global": {"architecture": raw["architectures"][0]},
        "head": head,
        "speculator": {
            "method": "dspark",
            "num_spec_tokens": block,
            "drafting": "parallel_block",
            # The checkpoint ships no lm_head, and the engine loads a head into the draft
            # only when the weights hold one (has_own_lm_head): the draft reads the target's.
            "shares_target_head": True,
            "stack": {"pattern": ["dspark_layer"], "repeat": layers},
            "context_stack": {"pattern": ["dspark_context"], "repeat": 1},
            "head": [traffic("dspark_final_norm", 2 * hidden * act),
                     {**gemm("dspark_lm_head", vocab, hidden), "aliases": "head.lm_head"}],
            "sequential_head": [
                {"op": "Gather", "role": "markov_w1", "rows": vocab,
                 "row_bytes": markov * act, "rows_per_token": 1,
                 "out_bytes_per_token": markov * act},
                gemm("markov_w2", vocab, markov),
            ],
            "aux_hidden_state_layers": aux_layers,
        },
    }
    return kinds, {"pattern": ["dspark_layer"], "repeat": layers}, extras


# The dflash_config keys a Laguna DFlash drafter's configuration may state, each read by vLLM's
# DFlashLagunaModel (model_executor/models/laguna_dflash.py@3b3ffc97) or by the DFlashQwen3Model
# and speculator code it runs under: target_layer_ids (the capture layers and the fc's width,
# laguna_dflash.py:81-86, 122-143), mask_token_id (:94), causal (_dflash_layer_causal,
# qwen3_dflash.py:88-99@3b3ffc97, read for the backend by load_dflash_model, dflash/utils.py:24-33,
# and the speculator, dflash/speculator.py:104-106), block_size (the block the checkpoint was trained
# on, read by no vLLM code at the pin) and num_target_layers (the target's depth, which the engine
# reads from the target instead, laguna_dflash.py:250-251). Any other key may change the draft and is
# refused.
LAGUNA_DFLASH_KEYS = frozenset({
    "block_size", "causal", "mask_token_id", "num_target_layers", "target_layer_ids",
})


def handler_dflash_laguna(cfg, raw, model):
    """Laguna's DFlash drafter (DFlashLagunaForCausalLM, vllm/model_executor/models/
    laguna_dflash.py@3b3ffc97, registry.py:744), a checkpoint of its own that a deployment names
    as its speculative draft model with method dflash. poolside/Laguna-S-2.1-DFlash is the case
    in hand.

    The graph is the drafter, stated as the speculator a kernel prices beside the target.
    num_hidden_layers Laguna decoder layers (LagunaDecoderLayer, laguna.py:464-568@3b3ffc97, built
    from the drafter's config, laguna_dflash.py:105-121): the input norm, the fused QKV
    projection, the per-head Q and K norms and RoPE, the attention, the softplus output gate of
    one g_proj row per head (gating "per-head", a ColumnParallelLinear, laguna.py:326-353), o_proj,
    the post-attention norm and the dense SwiGLU MLP of intermediate_size (num_experts 0, so no
    layer is sparse, laguna.py:518-538). vLLM requires one layer type for every layer
    (_get_dflash_layer_types, laguna_dflash.py:44-60); every layer here is sliding-window over
    sliding_window tokens, and CAUSAL: dflash_config.causal states it (_dflash_layer_causal,
    qwen3_dflash.py:88-99), so each query reads its window, current token included, and not the
    whole block. The stack runs ONCE a step over the block (parallel drafting,
    DFlashSpeculatorConfig.parallel_drafting, dflash/config.py:14-20).

    Before the pass, the context stack runs over the target's scheduled tokens (combine_hidden_states,
    laguna_dflash.py:303-323): one RMSNorm per captured state (aux_hidden_norms, :126-134), the fc
    projection of their concatenation (a ReplicatedLinear of len(target_layer_ids) x the target's
    hidden width, :135-143) and the hidden norm. Then precompute_and_store_context_kv
    (qwen3_dflash.py:778-830 over Laguna's _project_context_kv, laguna_dflash.py:175-207): every
    layer's own input norm over the context states (one rms_norm over num_hidden_layers copies),
    ONE batched projection of every layer's K and V (the layers' qkv_proj K and V rows stacked after
    loading, _build_context_kv_buffers, :153-173, so those rows are resident twice), and each
    layer's K norm, RoPE and cache insert. After the pass: the final norm and the target's lm_head.

    NOT PRICED, each small: the token lookup, which reads the target's table (has_own_embed_tokens
    False, :248); the softplus gate multiply and the norms' weight vectors; the drafter's own RoPE
    table, resident once. THE HEAD IS THE TARGET'S: the checkpoint ships no lm_head
    (has_own_lm_head False, :249; draft_vocab_size must equal the target's vocabulary, :252-258),
    so the graph states one lm_head, as every graph must, aliased to the target's."""
    def whole(v, key):
        if isinstance(v, bool) or not isinstance(v, int):
            raise DeriveError(f"{model}: {key} is {v!r}, not a whole number")
        return v

    def positive(v, key):
        if whole(v, key) < 1:
            raise DeriveError(f"{model}: {key} is {v}; this architecture needs at least 1")
        return v

    draft = cfg.get("dflash_config")
    if not isinstance(draft, dict):
        raise DeriveError(f"{model}: no dflash_config; the engine reads the capture layers and "
                          f"the mask token from it")
    unread = sorted(set(draft) - LAGUNA_DFLASH_KEYS)
    if unread:
        raise DeriveError(f"{model}: dflash_config states {unread}, which this handler does not "
                          f"read; each changes the draft the engine builds")
    # Causality: is_causal at the top level wins, then dflash_config.causal (_dflash_layer_causal,
    # qwen3_dflash.py:88-99@3b3ffc97). Only a stated causal draft is priced here.
    causal = cfg.get("is_causal", draft.get("causal"))
    if causal is not True:
        raise DeriveError(f"{model}: the draft's causality is {causal!r}; this handler prices the "
                          f"causal draft that dflash_config.causal true states, whose queries read "
                          f"their window and not the whole block")
    # sample_from_anchor true is the anchor-first layout, K query rows a request rather than the
    # fill-in block's K + 1 (DFlashSpeculatorConfig.sample_from_anchor and num_query_tokens,
    # dflash/config.py:72-107@3b3ffc97), which the engine's plan does not state for dflash.
    if cfg.get("sample_from_anchor", draft.get("sample_from_anchor", False)) is not False:
        raise DeriveError(f"{model}: sample_from_anchor is set; vLLM then drafts anchor-first, "
                          f"which this handler does not price")
    hidden = positive(require(cfg, "hidden_size", model), "hidden_size")
    layers = positive(require(cfg, "num_layers", model), "num_hidden_layers")
    nq = positive(require(cfg, "num_q_heads", model), "num_attention_heads")
    nkv = positive(require(cfg, "num_kv_heads", model), "num_key_value_heads")
    dh = head_dim(cfg, model)
    vocab = positive(require(cfg, "vocab_size", model), "vocab_size")
    ffn = positive(require(cfg, "ffn_size", model), "intermediate_size")
    if whole(require_key(cfg, "draft_vocab_size", model), "draft_vocab_size") != vocab:
        raise DeriveError(f"{model}: draft_vocab_size differs from vocab_size; vLLM's Laguna DFlash "
                          f"shares the target's lm_head and refuses the mismatch "
                          f"(laguna_dflash.py:252-258@3b3ffc97)")
    if cfg.get("attention_bias"):
        raise DeriveError(f"{model}: attention_bias is set; this handler prices bias-free projections")
    if cfg.get("hidden_act", "silu") != "silu":
        raise DeriveError(f"{model}: hidden_act {cfg.get('hidden_act')!r}; this handler prices the "
                          f"SwiGLU LagunaMLP")
    if int(pick(cfg, "num_experts") or 0):
        raise DeriveError(f"{model}: routed experts in a drafter this handler prices as dense")
    for key in ("num_attention_heads_per_layer", "swa_attention_sink_enabled", "mlp_layer_types"):
        if cfg.get(key):
            raise DeriveError(f"{model}: {key} is set, which changes the draft layers this handler "
                              f"prices")
    gating = cfg.get("gating")
    if gating != "per-head":
        raise DeriveError(f"{model}: gating {gating!r}; this handler prices the per-head output "
                          f"gate (one g_proj row per head)")
    layer_types = cfg.get("layer_types")
    if layer_types is None or len(layer_types) != layers or set(layer_types) != {"sliding_attention"}:
        raise DeriveError(f"{model}: layer_types {layer_types!r}; this handler prices a draft whose "
                          f"every layer is causal sliding-window attention")
    window = positive(require(cfg, "sliding_window", model), "sliding_window")
    windows = cfg.get("sliding_windows")
    if windows is not None and set(windows) != {window}:
        raise DeriveError(f"{model}: sliding_windows {windows!r} differs from sliding_window "
                          f"{window}, which is the one vLLM reads (laguna.py:300-306@3b3ffc97)")
    positive(draft.get("block_size"), "dflash_config.block_size")
    if not 0 <= whole(draft.get("mask_token_id"), "dflash_config.mask_token_id") < vocab:
        raise DeriveError(f"{model}: the mask token is outside the vocabulary")
    targets = draft.get("target_layer_ids") or ()
    if not targets:
        raise DeriveError(f"{model}: dflash_config.target_layer_ids is empty, which vLLM refuses "
                          f"(laguna_dflash.py:81-86@3b3ffc97)")
    target_layers = positive(draft.get("num_target_layers"), "dflash_config.num_target_layers")
    aux_layers = draft_aux_hidden_state_layers(cfg, model, target_layers, states=len(targets))
    if aux_layers != sorted(int(t) + 1 for t in targets):
        raise DeriveError(f"{model}: the capture layers {aux_layers} are not "
                          f"dflash_config.target_layer_ids plus one; the fc's inputs would not be "
                          f"the states the drafter was trained on")
    if raw_quant(cfg, model) or raw_quant(raw, model):
        raise DeriveError(f"{model}: a quantized Laguna DFlash checkpoint; this handler prices the "
                          f"unquantized one")
    base = base_dtype(cfg, raw, model)
    act = DTYPE_WIDTHS[base]

    def traffic(role, nbytes):
        return dict(norm(role), bytes_per_token=int(nbytes))

    attention = {"op": "Attention", "holds_engine_kv": True, "kind": "swa", "n_q": nq,
                 "n_kv": nkv, "d_h": dh, "window": window}
    layer = [
        norm("input_norm"),
        gemm("qkv_proj", (nq + 2 * nkv) * dh, hidden),
        gemm("g_proj", nq, hidden),
        # The per-head Q and K norms and RoPE over q and k.
        traffic("qk_norm_rope", 2 * (nq + nkv) * dh * act),
        attention,
        gemm("o_proj", hidden, nq * dh),
        collective("AllReduce", "attn_out"),
        norm("post_attn_norm"),
        *dense_mlp(cfg, model, hidden),
        collective("AllReduce", "mlp_out"),
    ]
    context = [
        # One RMSNorm per captured state, each read and written at the target's hidden width.
        traffic("dflash_aux_hidden_norms", 2 * hidden * act * len(targets)),
        gemm("dflash_fc", hidden, hidden * len(targets)),
        traffic("dflash_hidden_norm", 2 * hidden * act),
        # Every layer's input norm over the context states, one launch over num_hidden_layers copies.
        traffic("dflash_context_input_norms", 2 * hidden * act * layers),
        gemm("dflash_context_kv", layers * 2 * nkv * dh, hidden),
    ]
    for d in range(layers):
        # The K norm, RoPE and the cache insert over the projected K and V.
        context.append(traffic(f"dflash_context_kv_insert_{d}", 2 * 2 * nkv * dh * act))
    kinds = [{"id": "dflash_layer", "nodes": layer, "edges": chain(layer)},
             {"id": "dflash_context", "nodes": context, "edges": chain(context)}]
    head = [traffic("final_norm", 2 * hidden * act), gemm("lm_head", vocab, hidden)]
    extras = {
        "global": {"architecture": raw["architectures"][0]},
        "head": head,
        "speculator": {
            # dflash has no default draft length (a deployment must state one), so the graph
            # states 1, the least a deployment can, as handler_dflash2 does.
            "method": "dflash",
            "num_spec_tokens": 1,
            "drafting": "parallel_block",
            "shares_target_head": True,
            "stack": {"pattern": ["dflash_layer"], "repeat": layers},
            "context_stack": {"pattern": ["dflash_context"], "repeat": 1},
            "head": [traffic("dflash_final_norm", 2 * hidden * act),
                     {**gemm("dflash_lm_head", vocab, hidden), "aliases": "head.lm_head"}],
            "aux_hidden_state_layers": aux_layers,
        },
    }
    return kinds, {"pattern": ["dflash_layer"], "repeat": layers}, extras


HANDLERS = {
    "LlamaForCausalLM": handler_dense_placed,
    "LlamaForCausalLMEagle3": handler_llama_eagle3,
    "MistralForCausalLM": handler_dense,
    "GraniteForCausalLM": handler_granite,
    # Granite Vision 4: GraniteForCausalLM's decoder under text_config, with the deepstack
    # injection on image rows unpriced (granite4_vision.py:232-296@3b3ffc97; see
    # tower_granite4_vision). Its head ties as the text config says (:310-318).
    "Granite4VisionForConditionalGeneration": handler_granite,
    "Qwen2ForCausalLM": handler_dense,
    "Qwen3ForCausalLM": handler_dense,
    # vLLM v0.33.0 builds Qwen3-VL's decoder as Qwen3LLMForCausalLM from text_config with
    # architectures ["Qwen3ForCausalLM"] (model_executor/models/qwen3_vl.py:2042-2048).
    "Qwen3VLForConditionalGeneration": handler_dense,
    "MixtralForCausalLM": handler_moe,
    "Qwen3MoeForCausalLM": handler_moe,
    "Llama4ForConditionalGeneration": handler_moe,
    "GraniteMoeForCausalLM": handler_moe,
    "DeepseekV2ForCausalLM": handler_moe,
    # Sarvam-105B is DeepSeek-V2-Lite's shape at another size: MLA with no q_lora_rank (a direct
    # q_proj beside the replicated KV A-projection), a dense first layer (first_k_dense_replace)
    # and sparse layers with one gated shared expert. vLLM no longer has a Sarvam class: the
    # architecture runs on the Transformers backend (TransformersMoEForCausalLM,
    # vllm/model_executor/models/registry.py:833@3b3ffc97), which builds Transformers'
    # DeepseekV3ForCausalLM over SarvamMLAConfig (models/auto/modeling_auto.py:970 at Transformers
    # v5.25.1, commit 377606c5730cb01c00c9e45b2a64849c94caac4e). Its sigmoid scoring with an expert-score
    # bias is routing selection, which is no node (MOE_FAMILIES). The config's use_qk_norm is
    # read by neither engine's model class.
    "SarvamMLAForCausalLM": handler_moe,
    # V3 is the same shape family as V2: MLA attention keyed by kv_lora_rank, a routed
    # expert layer, and a dense prologue named by first_k_dense_replace. Every difference
    # between the committed V2-Lite config and V3 is a VALUE -- depth, hidden size, expert
    # count, scoring function -- not a structure, so the handler prices it with no new node
    # kinds. Registered explicitly rather than by a prefix match, because a default is what
    # this registry exists to prevent.
    #
    # DeepseekV4ForCausalLM has its own handler rather than this one. It declares no
    # kv_lora_rank and states an inclusive head_dim, so the MLA branch here cannot
    # reconstruct its per-token width; and its sliding_window field is 128 where the
    # read is actually bounded by index_topk over a compressed stream, so this handler
    # would derive kind=swa window=128 and misprice every layer. See
    # handler_deepseek_v4, which reads the bound from compress_ratios and index_topk and
    # gives the indexer its own node.
    "DeepseekV3ForCausalLM": handler_glm_moe_dsa,
    "DeepseekV4ForCausalLM": handler_deepseek_v4,
    # Its own handler rather than V4's: V4.1 shares the compressed cache and the indexer
    # across layers, pools at ratios 1 and 2 where V4 asserts 4 or 128, and adds engram
    # layers and a DSpark draft module. See handler_deepseek_v41.
    "DeepseekV41ForCausalLM": handler_deepseek_v41,
    "GlmMoeDsaForCausalLM": handler_glm_moe_dsa,
    "InklingForConditionalGeneration": handler_moe,
    "Inkling2ForConditionalGeneration": handler_inkling2,
    "PixtralForConditionalGeneration": handler_mistral_large4,
    "GptOssForCausalLM": handler_gpt_oss,
    "MiniMaxM2ForCausalLM": handler_minimax_m2,
    "MiniMaxM3SparseForCausalLM": handler_minimax_m3,
    "MiniMaxM3SparseForConditionalGeneration": handler_minimax_m3,
    "NemotronHForCausalLM": handler_nemotron_h,
    "Qwen3_5MoeForConditionalGeneration": handler_qwen3_5_moe,
    "Qwen3_5ForConditionalGeneration": handler_qwen3_5_dense,
    "Qwen4ExpForConditionalGeneration": handler_qwen4_exp,
    "KimiK3ForConditionalGeneration": handler_kimi_k3,
    # The same text decoder plus a DSA indexer on the latent layers (dsa_config); its
    # architecture is routed to vllm.models.kimi_k3 in vLLM v0.34.0rc0 (registry.py:489-492).
    "KimiK31ForConditionalGeneration": handler_kimi_k3,
    "Glm5NextForConditionalGeneration": handler_glm5_next_placed,
    HY_V4_FLASH_ARCH: handler_hy_v4_flash,
    # Muse Spark's language model is the text decoder of a multimodal checkpoint; the
    # vision and audio towers are not priced (modality text_decoder_of_multimodal).
    "MuseSparkForConditionalGeneration": handler_muse_spark,
    "MuseSparkDSparkModel": handler_muse_spark_dspark,
    "K3DSparkModel": handler_k3_dspark,
    "DSparkMiniMaxDraftModel": handler_minimax_dspark,
    # Amazon Ergo (vllm/models/ergo@3b3ffc97); see handler_ergo.
    "ErgoForCausalLM": handler_ergo,
    # A Qwen3 DSpark drafter states DeepSeek-V4's DSpark class name; vLLM rewrites it by
    # model_type (config/speculative.py:809-816@3b3ffc97). See handler_dspark_draft.
    "DSparkDraftModel": handler_dspark_draft,
    # A DFlash2 drafter, a Qwen3-style draft head with grouped convolutions and a candidate
    # selector (vLLM v0.33.0 registry.py:666, model_executor/models/qwen3_dflash2.py).
    "DFlash2DraftModel": handler_dflash2,
    # Reflection Beam (vllm/models/beam@3b3ffc97) and its DFlash2 drafter; see handler_beam and
    # handler_dflash2_beam.
    "BeamForCausalLM": handler_beam,
    "DFlash2BeamDraftModel": handler_dflash2_beam,
    # Laguna's causal DFlash drafter (poolside/Laguna-S-2.1-DFlash); see handler_dflash_laguna.
    "DFlashLagunaForCausalLM": handler_dflash_laguna,
    # Kimi-K2.5 is a vision-language model whose TEXT decoder vLLM instantiates as
    # DeepseekV2ForCausalLM over config.text_config
    # (model_executor/models/kimi_k25.py:371-376, architectures=["DeepseekV2ForCausalLM"]),
    # and whose text_config names DeepseekV3ForCausalLM itself. Either way the shape is the
    # DeepSeek family handler_moe already prices: MLA with kv_lora_rank 512, routed experts,
    # a dense prologue from first_k_dense_replace. The vision tower is not priced, which the
    # graph records as modality text_decoder_of_multimodal; the corpus's workloads are all
    # text (1024:1024, 1024:8192, 8192:1024), so the tower never runs in these measurements.
    "KimiK25ForConditionalGeneration": handler_kimi_k25,
    # Gemma 4's text decoder, which vLLM builds as Gemma4ForCausalLM over text_config
    # (model_executor/models/gemma4_mm.py:1144-1150 at v0.33.0); see handler_gemma4.
    "Gemma4ForConditionalGeneration": handler_gemma4,
    # HYV3DecoderLayer (vllm/model_executor/models/hy_v3.py@3b3ffc97): GQA with a per-head q/k
    # norm, a dense first layer (first_k_dense_replace) and sparse layers with one shared expert;
    # the same layout handler_moe prices, with MOE_FAMILIES stating its fp32 router.
    "HYV3ForCausalLM": handler_moe,
    # Glm4MoeDecoderLayer (vllm/model_executor/models/glm4_moe.py@v0.33.0:321-400): GQA with a
    # per-head q/k norm and a qkv bias, a dense MLP on the first first_k_dense_replace layers,
    # and Glm4MoE (one shared expert, fp32 router) after; the MTP layer is a Glm4MoeDecoderLayer
    # at index num_hidden_layers behind enorm, hnorm and eh_proj (glm4_moe_mtp.py).
    "Glm4MoeForCausalLM": handler_moe,
    # Laguna: per-layer head counts, window layers, an output gate and per-module NVFP4 widths;
    # see handler_laguna.
    "LagunaForCausalLM": handler_laguna,
    "MiMoV2ForCausalLM": handler_mimo_v2,
    # LongCat-Flash-Lite: LongCat-Flash's two-attention layer with an n-gram embedding in front
    # (vllm/model_executor/models/longcat_flash_ngram.py@3b3ffc97); see handler_longcat_flash_ngram.
    "LongcatFlashNgramForCausalLM": handler_longcat_flash_ngram,
    # OPT's decoder with learned positions and biased projections; see handler_opt.
    "OPTForCausalLM": handler_opt,
}


# --- Vision towers ----------------------------------------------------------------
# The encoder section of a multimodal graph (contracts/spec/model/encoder.go). Every tower
# below is built from the checkpoint's vision_config, verified against vLLM at its pin,
# 3b3ffc97 (3b3ffc977c2acdaebfd3b02ac61ad88584266408), unless a citation says otherwise: each
# builder was first read at v0.33.0 and re-read at the pin, where only kernels fused, code moved
# and DP-mode options were added. One change is not priced: MiniMax-M3 now keeps its patch
# embedding in fp32 (minimax_m3/common/vision_tower.py:57-78@3b3ffc97), and the builder states
# the tower's width for it: 1,505,280 parameters at 4 B rather than 2, 3 MB a rank on
# MiniMax-M3. Stating it needs a re-derivation of minimax-m3.1-flash, whose config is pinned
# by hash and not re-derivable offline, so it stays a known gap here. A
# tower is the engine's code, so each family has a builder; a family without one, or a tower
# whose stored dtype the checkpoint does not state, is listed under encoder.omitted with the
# open issue that tracks it (X28) rather than priced from a default.

ENCODER_ISSUES = {
    "audio": "inference-sim/inference-sim#2474",
    "dtype": "inference-sim/inference-sim#2475",
    "inkling": "inference-sim/inference-sim#2476",
}


def _vnode(op: str, role: str, **kw: Any) -> dict[str, Any]:
    n: dict[str, Any] = {"op": op, "role": role}
    n.update({k: v for k, v in kw.items() if v not in (None, False, 0, "")})
    return n


def _gemm(role: str, n: int, k: int, *, bias: bool, rows: str = "patches") -> dict[str, Any]:
    return _vnode("gemm", role, n=n, k=k, bias=bias, rows=None if rows == "patches" else rows)


def _norm(role: str, hidden: int, params: int, *, count: int = 1, rows: str = "patches") -> dict[str, Any]:
    # Read and write of a bf16 activation per norm, plus the residual add that follows it.
    return _vnode("elementwise", role, bytes_per_row=count * 2 * hidden * 2, params=params,
                  rows=None if rows == "patches" else rows)


def _vit_block(hidden: int, heads: int, head_dim: int, inter: int, *, qkv_bias: bool, o_bias: bool,
               mlp_bias: bool, gated: bool, norm_params: int, extra: list[dict[str, Any]] | None = None,
               window: int = 0, kv_heads: int = 0) -> list[dict[str, Any]]:
    """One pre-norm ViT block: two norms, fused qkv, bidirectional attention, output
    projection and a plain or gated MLP. kv_heads, where the tower states fewer key/value
    heads than query heads, sizes the fused projection at (heads + 2 x kv_heads) x head_dim rows;
    the default is one key/value head per query head."""
    qkv = heads * head_dim
    qkv_rows = (heads + 2 * (kv_heads or heads)) * head_dim
    nodes = [_norm("norms", hidden, norm_params, count=2),
             _gemm("qkv", qkv_rows, hidden, bias=qkv_bias)]
    nodes += extra or []
    nodes += [_vnode("attention", "attention", n_heads=heads, d_h=head_dim, window=window),
              _gemm("o_proj", hidden, qkv, bias=o_bias)]
    if gated:
        nodes += [_gemm("gate_up", 2 * inter, hidden, bias=mlp_bias),
                  _vnode("elementwise", "act", bytes_per_row=3 * inter * 2),
                  _gemm("down", hidden, inter, bias=mlp_bias)]
    else:
        nodes += [_gemm("fc1", inter, hidden, bias=mlp_bias),
                  _vnode("elementwise", "act", bytes_per_row=2 * inter * 2),
                  _gemm("fc2", hidden, inter, bias=mlp_bias)]
    return nodes


def _tower(vc: dict[str, Any], text_hidden: int, dtype: str, *, patch: int, temporal: int, channels: int,
           merge: int, parallel: str, embedding: list, block: list, layers: int, projector: list,
           max_tokens: int = 0, tile: int = 0, class_tokens: int = 0, fixed_rows: int = 0) -> dict[str, Any]:
    inp: dict[str, Any] = {"patch_size": patch, "channels": channels}
    for k, v in (("temporal_patch_size", temporal if temporal > 1 else 0), ("tile_pixels", tile),
                 ("class_tokens", class_tokens), ("fixed_rows", fixed_rows)):
        if v:
            inp[k] = v
    t: dict[str, Any] = {"modality": "image", "input": inp, "merge_ratio": merge,
                         "output_hidden_size": text_hidden}
    if max_tokens:
        t["max_output_tokens"] = max_tokens
    t.update({"parallel": parallel, "weight_dtype": dtype, "embedding": embedding,
              "layer_kinds": [{"id": "vit_block", "nodes": block}],
              "stack": {"pattern": ["vit_block"], "repeat": layers}, "projector": projector})
    return t


def _need(vc: dict[str, Any], keys: tuple[str, ...], model: str) -> list[Any]:
    out = []
    for k in keys:
        if k not in vc:
            raise DeriveError(f"{model}: vision_config states no {k}, which the tower is built from")
        out.append(vc[k])
    return out


def tower_moonvit(vc: dict[str, Any], raw: dict[str, Any], text_hidden: int, dtype: str, model: str,
                  v2: bool) -> dict[str, Any]:
    """Kimi's MoonViT (model_executor/models/kimi_k25_vit.py; Kimi-K3's variant sets
    attn/linear/patch-embed biases off, RMSNorm, a head dimension of qkv_hidden_size / heads and
    the patchmergerv2 projector, transformers_utils/configs/kimi_k3.py:38-42@3b3ffc97,
    kimi_k25_vit.py:928-938@3b3ffc97)."""
    H, I, nh, L, p = _need(vc, ("vt_hidden_size", "vt_intermediate_size", "vt_num_attention_heads",
                               "vt_num_hidden_layers", "patch_size"), model)
    mk = vc.get("merge_kernel_size") or [2, 2]
    merge = int(mk[0]) * int(mk[1])
    if v2:
        qkv_h = int(_need(vc, ("qkv_hidden_size",), model)[0])
        if qkv_h % nh:
            raise DeriveError(f"{model}: qkv_hidden_size {qkv_h} is not a multiple of {nh} heads")
        hd, bias, norm_p = qkv_h // nh, False, 2 * H       # RMSNorm: one scale vector per norm
    else:
        hd, bias, norm_p = H // nh, True, 4 * H            # LayerNorm: scale and bias, two norms
    pos = int(vc.get("init_pos_emb_height", 64)) * int(vc.get("init_pos_emb_width", 64)) * H
    mm_h = int(vc.get("mm_hidden_size", H))
    if mm_h != H:
        raise DeriveError(f"{model}: mm_hidden_size {mm_h} differs from the tower width {H}")
    M = H * merge
    emb = [_gemm("patch_embed", H, 3 * p * p, bias=bias), _vnode("elementwise", "pos_embed", bytes_per_row=4 * H * 2, params=pos)]
    block = _vit_block(H, nh, hd, I, qkv_bias=bias, o_bias=bias, mlp_bias=bias, gated=False, norm_params=norm_p)
    # o_proj reads the heads' width, which for K3 (1536) exceeds the tower width (1024).
    if v2:
        proj = [_norm("final_norm", H, H),
                _gemm("merge_fc1", M, M, bias=False, rows="output_tokens"),
                _vnode("elementwise", "merge_act", bytes_per_row=2 * M * 2, rows="output_tokens"),
                _gemm("merge_fc2", text_hidden, M, bias=False, rows="output_tokens"),
                _norm("post_norm", text_hidden, text_hidden, rows="output_tokens")]
    else:
        proj = [_norm("final_norm", H, 2 * H), _norm("merge_pre_norm", H, 2 * H),
                _gemm("merge_fc1", M, M, bias=True, rows="output_tokens"),
                _vnode("elementwise", "merge_act", bytes_per_row=2 * M * 2, rows="output_tokens"),
                _gemm("merge_fc2", text_hidden, M, bias=True, rows="output_tokens")]
    # Kimi's projector and patch embed are ReplicatedLinear/Conv; the tower's linears are
    # tensor-parallel in the default "weights" mode (kimi_k25_vit.py:888-923@3b3ffc97).
    return _tower(vc, text_hidden, dtype, patch=p, temporal=1, channels=3, merge=merge, parallel="tensor",
                  embedding=emb, block=block, layers=int(L), projector=proj)


def tower_qwen3_vl(vc: dict[str, Any], raw: dict[str, Any], text_hidden: int, dtype: str, model: str) -> dict[str, Any]:
    """Qwen3-VL's vision transformer (model_executor/models/qwen3_vl.py:401-568@3b3ffc97), as
    Qwen3-VL, Qwen3.5 and Qwen3.6 use it. Each block deepstack_visual_indexes names also feeds
    its own Qwen3_VisionPatchMerger with use_postshuffle_norm=True (:653-665, :902-913): its
    LayerNorm runs over the merged width, after the view (:534-536, :559-561), so the whole
    merger runs on the merged rows. The tap's position in the stack does not change its cost,
    so the mergers follow the main one in the projector. The decoder's addition of each merger's
    output into its first layers, on image-token rows only (:1828-1834), is not priced
    (inference-sim/inference-sim#2751)."""
    H, I, nh, L, p, tp_, sm, out = _need(vc, ("hidden_size", "intermediate_size", "num_heads", "depth",
                                                "patch_size", "temporal_patch_size", "spatial_merge_size",
                                                "out_hidden_size"), model)
    deepstack = vc.get("deepstack_visual_indexes") or []
    if (not isinstance(deepstack, list) or any(type(i) is not int or not 0 <= i < int(L) for i in deepstack)
            or len(set(deepstack)) != len(deepstack)):
        raise DeriveError(f"{model}: deepstack_visual_indexes {deepstack!r} must name distinct blocks of the "
                          f"tower's {L}, each an integer in [0, {L})")
    if int(out) != text_hidden:
        raise DeriveError(f"{model}: out_hidden_size {out} differs from the text hidden size {text_hidden}")
    ch = int(vc.get("in_channels", 3))
    M = H * sm * sm
    emb = [_gemm("patch_embed", H, ch * tp_ * p * p, bias=True),
           _vnode("elementwise", "pos_embed", bytes_per_row=4 * H * 2,
                  params=int(vc.get("num_position_embeddings", 0)) * H)]
    block = _vit_block(H, nh, H // nh, I, qkv_bias=True, o_bias=True, mlp_bias=True, gated=False, norm_params=4 * H)
    proj = [_norm("merge_norm", H, 2 * H),
            _gemm("merge_fc1", M, M, bias=True, rows="output_tokens"),
            _vnode("elementwise", "merge_act", bytes_per_row=2 * M * 2, rows="output_tokens"),
            _gemm("merge_fc2", text_hidden, M, bias=True, rows="output_tokens")]
    for k in range(len(deepstack)):
        proj += [_norm(f"deepstack{k}_norm", M, 2 * M, rows="output_tokens"),
                 _gemm(f"deepstack{k}_fc1", M, M, bias=True, rows="output_tokens"),
                 _vnode("elementwise", f"deepstack{k}_act", bytes_per_row=2 * M * 2, rows="output_tokens"),
                 _gemm(f"deepstack{k}_fc2", text_hidden, M, bias=True, rows="output_tokens")]
    return _tower(vc, text_hidden, dtype, patch=p, temporal=tp_, channels=ch, merge=sm * sm, parallel="tensor",
                  embedding=emb, block=block, layers=int(L), projector=proj)


def tower_glm5_next(vc: dict[str, Any], raw: dict[str, Any], text_hidden: int, dtype: str, model: str) -> dict[str, Any]:
    """GLM-5.3's vision transformer (vllm/models/glm5next/common/multimodal.py:75-348, 437-445@3b3ffc97)."""
    H, I, nh, L, p, tp_, sm, out, pi = _need(vc, ("hidden_size", "intermediate_size", "num_heads", "depth",
                                                   "patch_size", "temporal_patch_size", "spatial_merge_size",
                                                   "out_hidden_size", "projection_intermediate_size"), model)
    if int(out) != text_hidden:
        raise DeriveError(f"{model}: out_hidden_size {out} differs from the text hidden size {text_hidden}")
    hd = H // nh
    ch = int(vc.get("in_channels", 3))
    bias = bool(vc.get("attention_bias", False))
    emb = [_gemm("patch_embed", H, ch * tp_ * p * p, bias=True)]
    qk_norm = _vnode("elementwise", "qk_norm", bytes_per_row=2 * 2 * nh * hd * 2, params=2 * hd)
    block = _vit_block(H, nh, hd, I, qkv_bias=bias, o_bias=bias, mlp_bias=bias, gated=True, norm_params=2 * H,
                       extra=[qk_norm])
    proj = [_norm("post_norm", H, H),
            _gemm("downsample", out, sm * sm * H, bias=True, rows="output_tokens"),
            _gemm("merge_proj", out, out, bias=False, rows="output_tokens"),
            _norm("merge_norm", out, 2 * out, rows="output_tokens"),
            _gemm("merge_gate_up", 2 * pi, out, bias=False, rows="output_tokens"),
            _vnode("elementwise", "merge_act", bytes_per_row=3 * pi * 2, rows="output_tokens"),
            _gemm("merge_down", out, pi, bias=False, rows="output_tokens")]
    return _tower(vc, text_hidden, dtype, patch=p, temporal=tp_, channels=ch, merge=sm * sm, parallel="tensor",
                  embedding=emb, block=block, layers=int(L), projector=proj)


def tower_deepseek_v41(vc: dict[str, Any], raw: dict[str, Any], text_hidden: int, dtype: str, model: str) -> dict[str, Any]:
    """DeepSeek-V4.1's vision path (vllm/models/deepseek_v4/common/vision.py:87-543@3b3ffc97): a ViT of
    gated-MLP blocks, then a 3x3 unfold aligner and three learned vectors (start, newline, end)."""
    H, I, nh, L, p, ds = _need(vc, ("hidden_size", "intermediate_size", "num_attention_heads",
                                    "num_hidden_layers", "patch_size", "downsample_ratio"), model)
    hd = H // nh
    block = _vit_block(H, nh, hd, I, qkv_bias=True, o_bias=True, mlp_bias=False, gated=True, norm_params=2 * H)
    emb = [_gemm("patch_embed", H, 3 * p * p, bias=True)]
    proj = [_norm("final_norm", H, H),
            _gemm("aligner_w1", text_hidden, ds * ds * H, bias=True, rows="output_tokens"),
            _vnode("elementwise", "aligner_act", bytes_per_row=2 * text_hidden * 2, rows="output_tokens"),
            _gemm("aligner_w2", text_hidden, text_hidden, bias=True, rows="output_tokens"),
            _vnode("elementwise", "span_vectors", bytes_per_row=1, params=3 * text_hidden, rows="output_tokens")]
    return _tower(vc, text_hidden, dtype, patch=p, temporal=1, channels=3, merge=int(ds) * int(ds),
                  parallel="tensor", embedding=emb, block=block, layers=int(L), projector=proj,
                  max_tokens=int(vc.get("max_image_tokens", 0)))


def tower_gemma4(vc: dict[str, Any], raw: dict[str, Any], text_hidden: int, dtype: str, model: str) -> dict[str, Any]:
    """Gemma 4's vision tower, transformers' Gemma4VisionModel as vLLM builds it with every
    linear replicated (model_executor/models/gemma4_mm.py:1262-1275@3b3ffc97; Transformers
    v5.25.1, commit 377606c5730cb01c00c9e45b2a64849c94caac4e, the release vLLM tests with,
    models/gemma4/modeling_gemma4.py:575-1050, whose vision classes are those of 5.20.2)."""
    H, I, nh, L, p, k, pe = _need(vc, ("hidden_size", "intermediate_size", "num_attention_heads",
                                       "num_hidden_layers", "patch_size", "pooling_kernel_size",
                                       "position_embedding_size"), model)
    hd = int(vc.get("head_dim", H // nh))
    if vc.get("use_clipped_linears"):
        raise DeriveError(f"{model}: use_clipped_linears is set; the clamped linears are not priced")
    soft = int(raw.get("vision_soft_tokens_per_image") or vc.get("default_output_length") or 0)
    if not soft:
        raise DeriveError(f"{model}: states neither vision_soft_tokens_per_image nor default_output_length")
    # Four sandwich norms with a scale, plus per-head q and k scales; v has none.
    block = _vit_block(H, nh, hd, I, qkv_bias=False, o_bias=False, mlp_bias=False, gated=True,
                       norm_params=4 * H + 2 * hd)
    block[0] = _norm("norms", H, 4 * H + 2 * hd, count=4)
    emb = [_gemm("patch_embed", H, 3 * p * p, bias=False),
           _vnode("elementwise", "pos_embed", bytes_per_row=2 * H * 2, params=2 * int(pe) * H)]
    proj = [_vnode("elementwise", "standardize", bytes_per_row=2 * H * 2, params=2 * H, rows="output_tokens"),
            _gemm("embed_vision", text_hidden, H, bias=False, rows="output_tokens")]
    return _tower(vc, text_hidden, dtype, patch=p, temporal=1, channels=3, merge=int(k) * int(k),
                  parallel="replicated", embedding=emb, block=block, layers=int(L), projector=proj,
                  max_tokens=soft, fixed_rows=soft * int(k) * int(k))


def tower_llama4(vc: dict[str, Any], raw: dict[str, Any], text_hidden: int, dtype: str, model: str) -> dict[str, Any]:
    """Llama 4's vision model (model_executor/models/mllama4.py:154-519@3b3ffc97): 336-pixel tiles,
    a class token, a pixel shuffle and a two-layer adapter."""
    H, I, nh, L, p, img, ratio = _need(vc, ("hidden_size", "intermediate_size", "num_attention_heads",
                                            "num_hidden_layers", "patch_size", "image_size",
                                            "pixel_shuffle_ratio"), model)
    inv = round(1 / float(ratio))
    if abs(inv * float(ratio) - 1) > 1e-9:
        raise DeriveError(f"{model}: pixel_shuffle_ratio {ratio} is not the reciprocal of an integer")
    merge = inv * inv
    grid = (img // p) ** 2
    pin, pout = int(vc["projector_input_dim"]), int(vc["projector_output_dim"])
    emb = [_gemm("patch_embed", H, 3 * p * p, bias=False),
           _vnode("elementwise", "class_and_pos", bytes_per_row=2 * H * 2, params=H + (grid + 1) * H),
           _norm("pre_norm", H, 2 * H)]
    block = _vit_block(H, nh, H // nh, I, qkv_bias=True, o_bias=True, mlp_bias=True, gated=False, norm_params=4 * H)
    proj = [_norm("post_norm", H, 2 * H),
            _gemm("adapter_fc1", pin, H * merge, bias=False, rows="output_tokens"),
            _vnode("elementwise", "adapter_act", bytes_per_row=2 * pin * 2, rows="output_tokens"),
            _gemm("adapter_fc2", pout, pin, bias=False, rows="output_tokens"),
            _vnode("elementwise", "adapter_act2", bytes_per_row=2 * pout * 2, rows="output_tokens"),
            _gemm("projector", text_hidden, pout, bias=False, rows="output_tokens")]
    return _tower(vc, text_hidden, dtype, patch=p, temporal=1, channels=3, merge=merge, parallel="tensor",
                  embedding=emb, block=block, layers=int(L), projector=proj, tile=int(img), class_tokens=1)


def tower_minimax_m3(vc: dict[str, Any], raw: dict[str, Any], text_hidden: int, dtype: str, model: str) -> dict[str, Any]:
    """MiniMax-M3's CLIP-style tower with 3D RoPE (vllm/models/minimax_m3/common/vision_tower.py:
    57-690@3b3ffc97): a projector on every patch, then a merger over 2x2 neighbours."""
    H, I, nh, L, p = _need(vc, ("hidden_size", "intermediate_size", "num_attention_heads",
                                "num_hidden_layers", "patch_size"), model)
    mid = int(raw.get("projector_hidden_size") or text_hidden)
    bias = bool(raw.get("multimodal_projector_bias", True))
    block = _vit_block(H, nh, H // nh, I, qkv_bias=True, o_bias=True, mlp_bias=True, gated=False, norm_params=4 * H)
    emb = [_gemm("patch_embed", H, 3 * 2 * p * p, bias=False), _norm("pre_norm", H, 2 * H)]
    proj = [_gemm("projector_fc1", mid, H, bias=bias),
            _vnode("elementwise", "projector_act", bytes_per_row=2 * mid * 2),
            _gemm("projector_fc2", text_hidden, mid, bias=bias),
            _gemm("merger_fc1", mid, 4 * text_hidden, bias=bias, rows="output_tokens"),
            _vnode("elementwise", "merger_act", bytes_per_row=2 * mid * 2, rows="output_tokens"),
            _gemm("merger_fc2", text_hidden, mid, bias=bias, rows="output_tokens")]
    return _tower(vc, text_hidden, dtype, patch=p, temporal=2, channels=3, merge=4, parallel="tensor",
                  embedding=emb, block=block, layers=int(L), projector=proj)


def tower_muse_spark(vc: dict[str, Any], raw: dict[str, Any], text_hidden: int, dtype: str, model: str) -> dict[str, Any]:
    """Muse Spark's NaViT (vllm/models/muse_spark/common/vision.py:87-752@3b3ffc97): window attention in
    most layers (32x32 patches), full attention in every fourth."""
    H, I, nh, L, p, pt, ms, ph, pw = _need(vc, ("hidden_size", "intermediate_size", "num_attention_heads",
                                                "num_hidden_layers", "patch_size", "patch_temporal",
                                                "merge_size", "pos_emb_height", "pos_emb_width"), model)
    types = vc.get("layer_types") or ["full_attention"] * int(L)
    if len(types) != int(L) or set(types) - {"full_attention", "window_attention"}:
        raise DeriveError(f"{model}: layer_types {sorted(set(types))} are not full_attention and window_attention")
    P = int(raw.get("projector_hidden_size") or 0)
    if not P:
        raise DeriveError(f"{model}: states no projector_hidden_size, which the adapter is built from")
    hd = H // nh
    kinds, ids = [], []
    for t in types:
        win = int(ph) * int(pw) if t == "window_attention" else 0
        kid = "window_block" if win else "full_block"
        if kid not in ids:
            ids.append(kid)
            kinds.append({"id": kid, "nodes": _vit_block(H, nh, hd, I, qkv_bias=True, o_bias=True,
                                                         mlp_bias=True, gated=False, norm_params=4 * H, window=win)})
    emb = [_gemm("patch_embed", H, 3 * pt * p * p, bias=False),
           _vnode("elementwise", "pos_embed", bytes_per_row=4 * H * 2, params=int(ph) * int(pw) * H),
           _norm("ln_pre", H, 2 * H)]
    M = H * ms * ms
    proj = [_norm("ln_post", H, 2 * H),
            _gemm("adapter_fc", P, M, bias=False, rows="output_tokens"),
            _vnode("elementwise", "adapter_act", bytes_per_row=2 * P * 2, rows="output_tokens"),
            _gemm("adapter_proj", P, P, bias=False, rows="output_tokens"),
            _vnode("elementwise", "adapter_act2", bytes_per_row=2 * P * 2, rows="output_tokens"),
            _gemm("vision_projection", text_hidden, P, bias=False, rows="output_tokens")]
    t = _tower(vc, text_hidden, dtype, patch=p, temporal=pt, channels=3, merge=int(ms) * int(ms),
               parallel="tensor", embedding=emb, block=[], layers=0, projector=proj)
    t["layer_kinds"] = kinds
    seq = ["window_block" if x == "window_attention" else "full_block" for x in types]
    # The stack is the checkpoint's own layer_types vector; a regular period compresses it.
    period = next((n for n in range(1, len(seq) + 1) if len(seq) % n == 0 and seq == seq[:n] * (len(seq) // n)), len(seq))
    t["stack"] = {"pattern": seq[:period], "repeat": len(seq) // period}
    return t


def tower_mimo_v2(vc: dict[str, Any], raw: dict[str, Any], text_hidden: int, dtype: str, model: str) -> dict[str, Any]:
    """MiMo-V2's vision tower (MiMoVisionTransformer, vllm/model_executor/models/mimo_v2_omni.py@3b3ffc97:
    95-148, 360-500; vLLM serves a MiMoV2ForCausalLM config that has a vision_config as
    MiMoV2OmniForCausalLM, transformers_utils/model_arch_config_convertor.py:630-640).

    Pre-norm blocks of RMSNorm, a fused qkv with biases over grouped key/value heads (qkv rows
    (heads + 2 x kv_heads) x head width), attention at the head width qk_channels = kv_channels, a
    biased output projection and a gated-SiLU MLP with biases. Blocks in fullatt_block_indexes attend
    over the whole image; the rest attend within visual_token_window_size tokens. The patch embedding
    is the Qwen2.5-VL Conv3d (no bias) over a 2-frame, 16-pixel patch, and the merger is a norm over
    the tower width, a 2x2 merge into a bias-free GELU MLP.

    qk_channels and kv_channels are not in the checkpoint's vision_config: Mimo_VLVisionConfig defaults
    both to 64 (configs/mimo_v2_omni.py), and the checkpoint's header agrees (qkv.weight is 3072 x 1280
    = (32 + 2 x 8) x 64).

    NOT PRICED: the per-head attention sink of every window block (32 values), and the token reorder
    (apply_index) that moves between the row-ordered and the column-ordered windows; both are
    small next to the blocks' GEMMs."""
    H, I, nh, L, p, tp_, sm, out, nkv, win = _need(
        vc, ("hidden_size", "intermediate_size", "num_heads", "depth", "patch_size", "temporal_patch_size",
             "spatial_merge_size", "out_hidden_size", "num_key_value_heads", "visual_token_window_size"), model)
    if int(out) != text_hidden:
        raise DeriveError(f"{model}: out_hidden_size {out} differs from the text hidden size {text_hidden}")
    hd = int(vc.get("qk_channels", 64))
    if int(vc.get("kv_channels", 64)) != hd:
        raise DeriveError(f"{model}: kv_channels differs from qk_channels; the tower's attention node states one head width")
    if int(nh) % int(nkv):
        raise DeriveError(f"{model}: {nh} heads do not divide over {nkv} key/value heads")
    ch = int(vc.get("in_channels", 3))
    full_at = set(int(i) for i in _need(vc, ("fullatt_block_indexes",), model)[0])
    if any(i < 0 or i >= int(L) for i in full_at):
        raise DeriveError(f"{model}: fullatt_block_indexes {sorted(full_at)} name a block outside 0..{int(L) - 1}")
    kinds = []
    for kid, w in (("full_block", 0), ("window_block", int(win))):
        kinds.append({"id": kid, "nodes": _vit_block(H, int(nh), hd, I, qkv_bias=True, o_bias=True, mlp_bias=True,
                                                     gated=True, norm_params=2 * H, window=w, kv_heads=int(nkv))})
    emb = [_gemm("patch_embed", H, ch * tp_ * p * p, bias=False)]
    M = H * sm * sm
    proj = [_norm("ln_q", H, H),
            _gemm("merge_fc1", M, M, bias=False, rows="output_tokens"),
            _vnode("elementwise", "merge_act", bytes_per_row=2 * M * 2, rows="output_tokens"),
            _gemm("merge_fc2", text_hidden, M, bias=False, rows="output_tokens")]
    t = _tower(vc, text_hidden, dtype, patch=p, temporal=tp_, channels=ch, merge=sm * sm, parallel="tensor",
               embedding=emb, block=[], layers=0, projector=proj)
    t["layer_kinds"] = kinds
    seq = ["full_block" if i in full_at else "window_block" for i in range(int(L))]
    t["stack"] = compress(seq)
    return t


def tower_inkling2(vc: dict[str, Any], raw: dict[str, Any], text_hidden: int, dtype: str, model: str) -> dict[str, Any]:
    """Inkling-2's vision tower (vllm/models/inkling2/nvidia/vision.py@3b3ffc97): a 20-pixel
    patch ViT replicated on every rank (nn.Linear, no TP), a class token per image, layer
    scale, and a 2x2 merge into a two-layer GELU projection. Images are stills, so the
    temporal_patch_size frames of a patch are equal and one frame is read."""
    H, L, nh, ratio, p, ms, hid = _need(vc, ("hidden_size", "num_hidden_layers", "num_attention_heads",
                                            "mlp_ratio", "native_patch_size", "adapter_merge_size",
                                            "projection_hidden_dim"), model)
    I = int(H * ratio)
    bias = bool(vc.get("projector_bias", False))
    block = _vit_block(H, nh, H // nh, I, qkv_bias=True, o_bias=True, mlp_bias=True, gated=False,
                       norm_params=6 * H)
    emb = [_gemm("patch_embed", H, 3 * p * p, bias=False),
           _vnode("elementwise", "class_and_pos", bytes_per_row=2 * H * 2,
                  params=(int(vc["posemb_grid_size"]) ** 2 + 2) * H),
           _norm("ln_pre", H, 2 * H)]
    proj = [_gemm("proj_in", hid, H * ms * ms, bias=bias, rows="output_tokens"),
            _vnode("elementwise", "proj_act", bytes_per_row=2 * hid * 2, rows="output_tokens"),
            _gemm("proj_out", text_hidden, hid, bias=bias, rows="output_tokens")]
    return _tower(vc, text_hidden, dtype, patch=p, temporal=1, channels=3, merge=int(ms) * int(ms),
                  parallel="replicated", embedding=emb, block=block, layers=int(L), projector=proj,
                  class_tokens=1)


def tower_pixtral(vc: dict[str, Any], raw: dict[str, Any], text_hidden: int, dtype: str, model: str) -> dict[str, Any]:
    """Mistral-Large-4's Pixtral tower (vllm/model_executor/models/pixtral.py@3b3ffc97):
    a 14-pixel-patch RoPE ViT of gated-SiLU blocks with bias-free projections, split over
    the tensor-parallel ranks, then a patch-merge adapter: pre-norm, a 2x2 spatial merge
    into one linear, and a two-layer GELU projection. The image-break and image-end tokens
    the processor inserts are not priced."""
    H, L, nh, inter, p, ms, ch = _need(vc, ("hidden_size", "num_hidden_layers", "num_attention_heads",
                                           "intermediate_size", "patch_size", "spatial_merge_size",
                                           "num_channels"), model)
    if vc.get("mm_projector_id") != "patch_merge" or vc.get("adapter_bias"):
        raise DeriveError(f"{model}: a vision adapter other than the bias-free patch_merge, which "
                          f"the Pixtral builder does not price")
    block = _vit_block(H, nh, H // nh, inter, qkv_bias=False, o_bias=False, mlp_bias=False, gated=True,
                       norm_params=2 * H)
    emb = [_gemm("patch_embed", H, ch * p * p, bias=False), _norm("ln_pre", H, H)]
    proj = []
    if vc.get("add_pre_mm_projector_layer_norm"):
        proj.append(_norm("pre_mm_projector_norm", H, H))
    proj += [_gemm("merging_layer", H, H * ms * ms, bias=False, rows="output_tokens"),
             _gemm("proj_in", text_hidden, H, bias=False, rows="output_tokens"),
             _vnode("elementwise", "proj_act", bytes_per_row=2 * text_hidden * 2, rows="output_tokens"),
             _gemm("proj_out", text_hidden, text_hidden, bias=False, rows="output_tokens")]
    return _tower(vc, text_hidden, dtype, patch=int(p), temporal=1, channels=int(ch), merge=int(ms) * int(ms),
                  parallel="tensor", embedding=emb, block=block, layers=int(L), projector=proj)


# The QFormer vLLM builds in each Granite Vision projector, whatever the config's
# qformer_config says (WindowQFormerDownsampler, granite4_vision.py:132-141@3b3ffc97); a config
# whose block differs is refused, since the checkpoint would not load into that module.
GRANITE4_VISION_QFORMER = {"hidden_size": None, "encoder_hidden_size": None, "num_attention_heads": None,
                           "intermediate_size": 3072, "num_hidden_layers": 1, "cross_attention_frequency": 1}


def _granite4_qformer(pre: str, H: int, text_hidden: int, q: int, w: int, reads: int) -> list[dict[str, Any]]:
    """One WindowQFormerDownsampler (granite4_vision.py:112-216@3b3ffc97) over a tile: a
    LayerNorm on the patches, a window of w x w patches with its learned positions, a
    downsample to q x q query rows a window (reads input rows each) plus the learned queries, then
    one Blip2 QFormer layer (blip2.py:79-424@3b3ffc97): self-attention among a window's queries,
    cross-attention from them to the window's patches, the query MLP, each with a residual
    LayerNorm, and out_linear into the text width. Every module is nn.Linear or nn.LayerNorm, so
    the projector is replicated on every rank; its roles have no sharding entry.

    Self-attention attends q*q rows of a window and cross-attention w*w keys a query; on the
    output rows, with q*q rows a window, the pair counts are rows x q*q and rows x w*w, which
    window states (the kernel counts each row attending window rows)."""
    heads, inter = H // 64, GRANITE4_VISION_QFORMER["intermediate_size"]
    out = "output_tokens"
    return [
        _norm(f"{pre}_norm", H, 2 * H),
        _vnode("elementwise", f"{pre}_window_positions", bytes_per_row=3 * H * 2, params=w * w * H),
        _vnode("elementwise", f"{pre}_downsample_queries", bytes_per_row=(reads + 2) * H * 2,
               params=q * q * H, rows=out),
        _norm(f"{pre}_qformer_ln", H, 2 * H, rows=out),
        _gemm(f"{pre}_self_qkv", 3 * H, H, bias=True, rows=out),
        _vnode("attention", f"{pre}_self_attn", n_heads=heads, d_h=64, window=q * q, rows=out),
        _gemm(f"{pre}_self_out", H, H, bias=True, rows=out),
        _norm(f"{pre}_self_ln", H, 2 * H, rows=out),
        _gemm(f"{pre}_cross_q", H, H, bias=True, rows=out),
        _gemm(f"{pre}_cross_kv", 2 * H, H, bias=True),
        _vnode("attention", f"{pre}_cross_attn", n_heads=heads, d_h=64, window=w * w, rows=out),
        _gemm(f"{pre}_cross_out", H, H, bias=True, rows=out),
        _norm(f"{pre}_cross_ln", H, 2 * H, rows=out),
        _gemm(f"{pre}_fc1", inter, H, bias=True, rows=out),
        _vnode("elementwise", f"{pre}_act", bytes_per_row=2 * inter * 2, rows=out),
        _gemm(f"{pre}_fc2", H, inter, bias=True, rows=out),
        _norm(f"{pre}_mlp_ln", H, 2 * H, rows=out),
        _gemm(f"{pre}_out", text_hidden, H, bias=True, rows=out),
    ]


def tower_granite4_vision(vc: dict[str, Any], raw: dict[str, Any], text_hidden: int, dtype: str,
                          model: str) -> dict[str, Any]:
    """Granite Vision 4's path (vllm/model_executor/models/granite4_vision.py@3b3ffc97): a SigLIP
    tower built whole, every block run (return_all_hidden_states, :578-594) and no post norm or
    pooling head (require_post_norm=False and use_head's False default, :489-494; siglip.py:
    645-720), over 384-pixel LLaVA-Next tiles; then one WindowQFormerDownsampler for each
    deepstack_layer_map entry, reading the block it names, and four reading
    spatial_vision_layer, each sampling one corner of every 2x2 patch block (:502-526, :662-731).
    SigLIP's linears are tensor-parallel and its patch embedding a replicated convolution
    (siglip.py:260-497@3b3ffc97). Which block a projector reads does not change its cost.

    Not priced: the eight levels' addition into the decoder's residual stream on image rows,
    as Qwen3-VL's deepstack is not (inference-sim/inference-sim#2751); the image_newline rows
    and the unpadding of the anyres grid, which change an image's tokens by its rows of tiles;
    and the levels packed eight wide in what the encoder hands the decoder."""
    H, I, nh, L, p, img = _need(vc, ("hidden_size", "intermediate_size", "num_attention_heads",
                                     "num_hidden_layers", "patch_size", "image_size"), model)
    H, L, side = int(H), int(L), int(img) // int(p)
    if vc.get("hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
        raise DeriveError(f"{model}: vision hidden_act {vc.get('hidden_act')!r}; SigLIP is priced at gelu_pytorch_tanh")
    if raw.get("vision_feature_select_strategy") != "full":
        # "default" drops a row SigLIP does not have, and the window then fails vLLM's assertion (:194-197).
        raise DeriveError(f"{model}: vision_feature_select_strategy {raw.get('vision_feature_select_strategy')!r}; "
                          f"only 'full' runs on a SigLIP tile")
    qf = raw.get("qformer_config") or {}
    want = dict(GRANITE4_VISION_QFORMER, hidden_size=H, encoder_hidden_size=H, num_attention_heads=H // 64)
    off = {k: (qf.get(k), v) for k, v in want.items() if k in qf and qf[k] != v}
    if H % 64 or off:
        raise DeriveError(f"{model}: qformer_config {off} differs from the QFormer vLLM builds "
                          f"(granite4_vision.py:132-141@3b3ffc97)")
    rate = str(raw.get("downsample_rate", ""))
    try:
        q, w = (int(x) for x in rate.split("/"))
    except ValueError:
        raise DeriveError(f"{model}: downsample_rate {rate!r} is not q/w") from None
    if not 0 < q <= w or side % w:
        raise DeriveError(f"{model}: downsample_rate {rate!r} needs 0 < q <= w and w dividing the {side}-patch side")
    spatial = raw.get("spatial_target_layers") or []
    if spatial and (not raw.get("use_spatial_sampling") or len(spatial) != 4 or 2 * q != w):
        # SpatialOffsetDownsampler keeps one patch of each 2x2 block, so its query side is half
        # the window's, and vLLM builds exactly four of them (:90-109, :517-526).
        raise DeriveError(f"{model}: spatial sampling needs four spatial_target_layers and a q/w of 1/2, "
                          f"got {spatial!r} at {rate!r}")
    text_layers = int(require(text_config(raw), "num_layers", model))
    ds = raw.get("deepstack_layer_map") or []
    for pair in ds:
        if (not isinstance(pair, list) or len(pair) != 2 or not -L - 1 <= int(pair[0]) <= L
                or not 0 <= int(pair[1]) < text_layers):
            raise DeriveError(f"{model}: deepstack_layer_map entry {pair!r} names no tower block or decoder layer")
    targets = [int(x[1]) for x in ds] + [int(x) for x in spatial]
    if any(not 0 <= t < text_layers for t in targets) or len(set(targets)) != len(targets):
        raise DeriveError(f"{model}: the levels' decoder layers {targets} must be distinct layers of {text_layers}")
    merge = (w // q) ** 2
    emb = [_gemm("patch_embed", H, int(vc.get("num_channels", 3)) * int(p) * int(p), bias=True),
           _vnode("elementwise", "pos_embed", bytes_per_row=2 * H * 2, params=side * side * H)]
    block = _vit_block(H, int(nh), H // int(nh), int(I), qkv_bias=True, o_bias=True, mlp_bias=True,
                       gated=False, norm_params=4 * H)
    proj: list[dict[str, Any]] = []
    for i in range(len(ds)):
        proj += _granite4_qformer(f"layerwise{i}", H, text_hidden, q, w, reads=merge)
    for i in range(len(spatial)):
        proj += _granite4_qformer(f"spatial{i}", H, text_hidden, q, w, reads=1)
    proj.append(_vnode("elementwise", "image_newline", bytes_per_row=2 * len(targets) * text_hidden * 2,
                       params=text_hidden if raw.get("use_image_newline_parameter") else 0, rows="output_tokens"))
    return _tower(vc, text_hidden, dtype, patch=int(p), temporal=1, channels=int(vc.get("num_channels", 3)),
                  merge=merge, parallel="tensor", embedding=emb, block=block, layers=L, projector=proj,
                  tile=int(img))


# Architecture -> (builder, the audio tower the source also carries, if any).
TOWER_BUILDERS = {
    "KimiK25ForConditionalGeneration": lambda *a: tower_moonvit(*a, v2=False),
    "KimiK3ForConditionalGeneration": lambda *a: tower_moonvit(*a, v2=True),
    "KimiK31ForConditionalGeneration": lambda *a: tower_moonvit(*a, v2=True),
    "Qwen3_5MoeForConditionalGeneration": tower_qwen3_vl,
    "Qwen3_5ForConditionalGeneration": tower_qwen3_vl,
    "Qwen3VLForConditionalGeneration": tower_qwen3_vl,
    "Glm5NextForConditionalGeneration": tower_glm5_next,
    "DeepseekV41ForCausalLM": tower_deepseek_v41,
    "Gemma4ForConditionalGeneration": tower_gemma4,
    "Llama4ForConditionalGeneration": tower_llama4,
    "Granite4VisionForConditionalGeneration": tower_granite4_vision,
    "MiniMaxM3SparseForConditionalGeneration": tower_minimax_m3,
    "MuseSparkForConditionalGeneration": tower_muse_spark,
    "Inkling2ForConditionalGeneration": tower_inkling2,
    "PixtralForConditionalGeneration": tower_pixtral,
    "MiMoV2ForCausalLM": tower_mimo_v2,
}
# Towers the kernels cannot express or the deriver cannot yet state, by architecture.
UNPRICED_IMAGE_TOWERS = {
    "Qwen4ExpForConditionalGeneration": ("the architecture is absent from vLLM v0.33.0, the release the catalog "
                                         "models, so its tower is not verified against the pinned code",
                                         "inference-sim/inference-sim#2477"),
    "InklingForConditionalGeneration": ("the hmlp tower's layer widths come from a planner that has been read, "
                                        "not run", ENCODER_ISSUES["inkling"]),
    HY_V4_FLASH_ARCH: ("the hy_v4 vision encoder has no tower builder yet; the text path is priced",
                       "inference-sim/inference-sim#3082"),
}
AUDIO_TOWERS = {
    "MuseSparkForConditionalGeneration": "a ConvNeXt-style stack with depthwise convolutions, which have no primitive",
    "InklingForConditionalGeneration": "a discrete-mel embedding sum, which is not priced",
    "MiMoV2ForCausalLM": "a local transformer over grouped speech-token embeddings, which is not priced",
}
TOWER_PREFIXES = ("vision_tower", "visual", "vision_model", "vision_encoder", "mm_projector",
                  "multi_modal_projector", "embed_vision", "vision_adapter", "vision_projection",
                  "vision", "aligner")
_TOWER_DTYPES = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}


# Architectures whose engine builds the vision tower with no quantization config, so a
# quantized checkpoint's tower is stored at the configuration's dtype whatever the block says
# (Pixtral: VisionTransformer is built without quant_config, pixtral.py@3b3ffc97).
TOWERS_UNQUANTIZED_BY_ENGINE = frozenset({"PixtralForConditionalGeneration", "MiMoV2ForCausalLM"})


def tower_dtype(raw: dict[str, Any], model: str) -> str | None:
    """The dtype the tower's tensors are stored in, from what config.json states.

    An unquantized checkpoint stores it at the configuration's dtype. A quantized one stores it
    there only if the quantization config excludes the tower's modules by name; otherwise the
    config cannot say, and None asks for the checkpoint's headers (SUB-15)."""
    vc = raw.get("vision_config") or {}
    cfg_dtype = None
    for src in (vc, raw, raw.get("text_config") or {}):
        for key in ("dtype", "torch_dtype"):
            if isinstance(src.get(key), str):
                cfg_dtype = _TOWER_DTYPES.get(src[key])
                break
        if cfg_dtype:
            break
    if cfg_dtype is None:
        return None
    quant = raw.get("quantization_config") or {}
    if not quant or (raw.get("architectures") or [None])[0] in TOWERS_UNQUANTIZED_BY_ENGINE:
        return cfg_dtype
    # Vendors spell the exclusion list ignore, ignored_layers, modules_to_not_convert or
    # exclude_modules; any list of module names that names the tower counts.
    ignored = [i for v in quant.values() if isinstance(v, list) for i in v if isinstance(i, str)]
    if any(p in i for i in ignored for p in TOWER_PREFIXES):
        return cfg_dtype
    # A mixed-precision config lists every quantized layer by name (modelopt_mixed's
    # quantized_layers): a tower module it does not list is stored unquantized.
    layers = quant.get("quantized_layers")
    if isinstance(layers, dict) and layers and not any(p in str(k) for k in layers for p in TOWER_PREFIXES):
        return cfg_dtype
    return None


def header_tower_dtype(model: str) -> str | None:
    """The dtype the pinned headers give the tower's tensors, None when no headers are pinned."""
    if not _HEADERS:
        return None
    seen = {t["dtype"] for name, t in _HEADERS.items()
            if any(f".{p}." in "." + name + "." or name.startswith(p) for p in TOWER_PREFIXES)}
    if not seen:
        return None
    if len(seen) > 1:
        raise DeriveError(f"{model}: the tower's tensors are stored in {sorted(seen)}; one dtype per tower is stated")
    d = seen.pop()
    mapped = {"BF16": "bf16", "F16": "fp16", "F32": "fp32", "F8_E4M3": "fp8", "U8": None}.get(d)
    if mapped is None:
        raise DeriveError(f"{model}: the tower's tensors are stored as {d}, which the encoder does not state")
    return mapped


def derive_encoder(raw: dict[str, Any], arch: str, text_hidden: int, model: str) -> dict[str, Any] | None:
    """The graph's encoder section, or None for a source with no tower. Every tower the
    deriver does not price is listed under omitted with its open issue."""
    has_image = isinstance(raw.get("vision_config"), dict)
    has_audio = isinstance(raw.get("audio_config"), dict)
    if not has_image and not has_audio:
        return None
    towers: list[dict[str, Any]] = []
    omitted: list[dict[str, Any]] = []
    if has_image:
        reason = None
        if arch in UNPRICED_IMAGE_TOWERS:
            reason = UNPRICED_IMAGE_TOWERS[arch]
        elif arch not in TOWER_BUILDERS:
            raise DeriveError(f"{model}: {arch} has a vision_config and no tower builder; add one rather than "
                              f"leaving the tower unpriced without a record")
        else:
            dtype = header_tower_dtype(model) or tower_dtype(raw, model)
            if dtype is None:
                reason = ("the tower's stored dtype is not stated by config.json and no safetensors headers "
                          "are pinned", ENCODER_ISSUES["dtype"])
            else:
                towers.append(TOWER_BUILDERS[arch](raw["vision_config"], raw, text_hidden, dtype, model))
        if reason:
            omitted.append({"modality": "image", "reason": reason[0], "issue": reason[1]})
    if has_audio:
        if arch not in AUDIO_TOWERS:
            raise DeriveError(f"{model}: {arch} has an audio_config; name why its tower is not priced")
        omitted.append({"modality": "audio", "reason": AUDIO_TOWERS[arch], "issue": ENCODER_ISSUES["audio"]})
    enc: dict[str, Any] = {"towers": towers}
    if omitted:
        enc["omitted"] = omitted
    return enc


# --- Driver ---------------------------------------------------------------------

# What a handler's optional third result may carry; see derive().
EXTRAS_KEYS = frozenset({"global", "embedding", "head", "head_input_width", "head_vocab_size", "speculator",
                         "base_capability_families", "arch_overrides"})
# The global shapes a handler may add; the rest derive() computes itself.
def architecture_of(raw: dict, model: str) -> str:
    """The configuration's architectures[0], which every checkpoint states."""
    archs = raw.get("architectures")
    if not isinstance(archs, list) or not archs or not isinstance(archs[0], str) or not archs[0]:
        raise DeriveError(f"{model}: config.json states no architectures[0], which the graph records "
                          f"as global.architecture")
    return archs[0]


def declared_quant_method(cfg: dict[str, Any], raw: dict[str, Any]) -> str:
    """The checkpoint's own quantization_config.quant_method, lower-cased, or "".

    A fact of the checkpoint and nothing else (SUB-15): the graph records which method the
    checkpoint declares, and each engine decides what that method means for its layers (vLLM
    replicates a Qwen3.5 DeltaNet in_proj_ba under awq, gptq, auto-round and inc). No width, layout
    or rule is derived from it here."""
    quant = raw.get("quantization_config") or cfg.get("quantization_config") or {}
    if not isinstance(quant, dict):
        return ""
    method = quant.get("quant_method")
    return method.strip().lower() if isinstance(method, str) else ""


def declared_quant_block(cfg: dict[str, Any], raw: dict[str, Any], model: str) -> list[int] | None:
    """The checkpoint's own quantization_config.weight_block_size, or None.

    A fact of the checkpoint, as quant_method is: the [rows, columns] of weight elements one stored
    scale covers. SGLang's ModelConfig reads it from quantization_config as its
    quant_weight_block_size, and its block-FP8 layout is keyed on it, so an engine reads it from the
    graph rather than from a per-architecture table. It is the
    checkpoint's block, not the resident scale layout (weight_scale), which an engine may expand at
    load."""
    quant = raw.get("quantization_config") or cfg.get("quantization_config") or {}
    block = quant.get("weight_block_size") if isinstance(quant, dict) else None
    if block is None:
        return None
    if (not isinstance(block, list) or len(block) != 2
            or not all(isinstance(b, int) and not isinstance(b, bool) and b > 0 for b in block)):
        raise DeriveError(f"{model}: quantization_config.weight_block_size {block!r} is not two "
                          f"positive sizes")
    return list(block)


# The configuration keys an engine reads a context length from: SGLang's CONTEXT_LENGTH_KEYS
# (srt/hf_transformers/common.py:679-691@c4af57ff) and vLLM's possible_keys
# (transformers_utils/model_arch_config_convertor.py:401-431@3b3ffc97). The catalog records whichever
# the text config states; each engine applies its own order and rule.
POSITION_LENGTH_KEYS = ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length",
                        "model_max_length", "max_target_positions", "max_sequence_length",
                        "max_seq_length", "seq_len")
# The scalar members of a RoPE block that decide a context length. LongRoPE's per-dimension factor
# lists are not facts any engine's length rule reads.
ROPE_LENGTH_MEMBERS = ("rope_type", "type", "factor", "original_max_position_embeddings")


def rope_block(block: dict[str, Any]) -> dict[str, Any]:
    return {m: block[m] for m in ROPE_LENGTH_MEMBERS if block.get(m) is not None}


def position_facts(raw: dict[str, Any], model: str) -> dict[str, Any]:
    """`global.positions`: the text config's position facts as the vendor config states them, namely
    its model_type, its stated length keys and its RoPE blocks. These are checkpoint facts only. Each
    engine derives the context length it admits from them by its own rule, so no derived length is
    written here (SUB-15). The RoPE block comes from rope_scaling, or from rope_parameters where the
    config uses that spelling, and the key it came from is recorded. A rope_parameters keyed by layer
    type is nested, and each layer type's block is recorded under its layer type."""
    text = text_config(raw)
    keys = {}
    for k in POSITION_LENGTH_KEYS:
        v = text.get(k)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or v < 1:
            raise DeriveError(f"{model}: {k} is {v!r}, not a positive whole number")
        keys[k] = int(v)
    out: dict[str, Any] = {"length_keys": keys}
    mt = text.get("model_type")
    if isinstance(mt, str) and mt:
        out["model_type"] = mt
    for where in ("rope_scaling", "rope_parameters"):
        block = text.get(where)
        if block is None and text is not raw:
            block = raw.get(where)
        if not isinstance(block, dict) or not block:
            continue
        nested = {lt: b for lt, b in block.items() if isinstance(b, dict)}
        if nested:
            out["rope"] = {"key": where, "nested": True,
                           "blocks": [{"layer_type": lt, **rope_block(b)} for lt, b in nested.items() if b]}
        else:
            out["rope"] = {"key": where, "blocks": [rope_block(block)]}
        break
    return out

EXTRA_GLOBAL_KEYS = frozenset({"architecture", "weight_scale", "context_window",
                               "default_context_window",
                               "pipeline_boundary_bytes_per_token"})


def derive(config_path: Path, model: str, headers: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Derive one graph from one vendor config, and from its shards' safetensors headers when
    the entry pins them (tensor name -> {"dtype", "shape"}, every shard merged)."""
    global _HEADERS
    _HEADERS = headers
    try:
        return state_unquantized_widths(_derive(config_path, model))
    finally:
        _HEADERS = None


def state_unquantized_widths(graph: dict[str, Any]) -> dict[str, Any]:
    """Make each weight node of a partially quantized checkpoint state its own stored width.

    A checkpoint whose quantization reaches only some modules is derived with the base as its
    global width and the quantized width on the nodes it covers: gpt-oss-120b's MXFP4 is its
    routed experts, Kimi-K2.5-NVFP4's and MiniMax-M2.5-NVFP4's NVFP4 theirs. The global width
    is a default for nodes that state none, and a deployment's served format replaces that
    default (blis-schemas Graph.WeightBytesPerParam; the kernel's weightBytesPerParam), so a
    deployment stating the checkpoint's own method (quantization: mxfp4, modelopt_fp4) priced
    every BF16 attention projection and the head at 4 bits. vLLM builds those modules
    unquantized: Mxfp4Config gives every LinearBase UnquantizedLinearMethod, and ModelOpt
    leaves each module its list excludes unquantized (modelopt.py:233-303@3b3ffc97). Stating
    the width on every node says what the checkpoint stores, and no served format reaches a
    module the checkpoint did not quantize.

    Only a graph whose global width is unquantized and which states a quantized width on some
    node: that is the partial layout. A wholly unquantized checkpoint keeps the default, which a
    served --quantization does replace (a BF16 checkpoint served fp8); a graph whose global
    width is itself quantized names the format its unstated nodes are stored in."""
    if graph["global"]["weight_dtype"] not in UNQUANTIZED_WIDTHS:
        return graph
    weights = [n for k in graph["layer_kinds"] for n in k["nodes"]] + list(graph.get("head", []))
    weights = [n for n in weights if n["op"] in ("GEMM", "GroupedGEMM") and not n.get("aliases")]
    if not any(n.get("weight_dtype") not in (None, *UNQUANTIZED_WIDTHS) for n in weights):
        return graph
    for n in weights:
        n.setdefault("weight_dtype", graph["global"]["weight_dtype"])
    return graph


# --- Mistral params.json ------------------------------------------------------------
# A Mistral-native checkpoint states its architecture in params.json, not config.json, and vLLM
# converts it to a Hugging Face config at load (transformers_utils/configs/mistral.py,
# adapt_config_dict, @3b3ffc97). The deriver does the same conversion for the keys the
# Mistral-Large-4 handler prices and REFUSES every key it has not read: an unread key is a
# feature the graph would silently leave out.
PARAMS_JSON_KEYS = frozenset({
    "dim", "n_layers", "head_dim", "hidden_dim", "n_heads", "n_kv_heads", "rope_theta", "norm_eps",
    "vocab_size", "tied_embeddings", "max_position_embeddings", "ragged_attention", "nope",
    "softmax_tanh_gating", "llama_4_scaling", "q_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim",
    "kv_lora_rank", "v_head_dim", "ssmax_scaling", "lerope", "dsa", "quantization",
    "quantization_config", "yarn", "kv_sharing", "moe", "vision_encoder", "mtp"})
PARAMS_DSA_KEYS = frozenset({"topk", "n_heads", "head_dim", "rope_head_dim", "match_nope",
                             "ssmax_scaling", "norm_eps", "sharing", "fp8_indexer", "fp8_kv_cache"})
PARAMS_MOE_KEYS = frozenset({"expert_parallel", "expert_model_parallel", "route_every_n",
                             "first_k_dense_replace", "num_experts", "num_experts_per_tok",
                             "num_expert_groups", "num_expert_groups_per_tok", "routed_scale",
                             "expert_hidden_dim", "num_shared_experts"})
PARAMS_MTP_KEYS = frozenset({"n_layers", "depth", "ragged_attention", "target_activation_layers",
                             "norm_strategy", "dspark"})
PARAMS_VISION_KEYS = frozenset({"image_token_id", "image_break_token_id", "image_end_token_id",
                                "intermediate_size", "num_hidden_layers", "num_attention_heads",
                                "mm_projector_id", "spatial_merge_size", "hidden_size",
                                "num_channels", "image_size", "max_image_size", "patch_size",
                                "rope_theta", "add_pre_mm_projector_layer_norm", "adapter_bias"})
PARAMS_QUANT_KEYS = frozenset({"qscheme_act", "qformat_weight", "qdynamic_act", "qscheme_weight",
                               "use_ue8m0_for_qscales", "block_size_out", "block_size_in",
                               "quantize_kv_a"})


def is_params_json(raw: dict[str, Any]) -> bool:
    """A Mistral params.json: it states dim and n_layers where a config states architectures."""
    return "dim" in raw and "n_layers" in raw and "architectures" not in raw


def _params_section(params: dict[str, Any], key: str, allowed: frozenset, model: str) -> dict[str, Any]:
    section = params.get(key)
    if not isinstance(section, dict):
        raise DeriveError(f"{model}: params.json states no {key!r} section, which this architecture needs")
    unread = sorted(set(section) - allowed)
    if unread:
        raise DeriveError(f"{model}: params.json {key} states {unread}, which the deriver has not read")
    return section


def _int_list(text: Any, key: str, model: str) -> list[int]:
    try:
        return [int(t) for t in str(text).split(",")]
    except ValueError:
        raise DeriveError(f"{model}: params.json {key} is {text!r}, not a comma-separated list of "
                          f"whole numbers") from None


PARAMS_LARGE3_ABSENT = ("dsa", "kv_sharing", "mtp", "ragged_attention", "nope", "ssmax_scaling",
                        "lerope", "softmax_tanh_gating")
PARAMS_YARN_KEYS = frozenset({"original_max_position_embeddings", "factor", "apply_scale", "beta",
                              "alpha"})


def params_to_hf_large3(params: dict[str, Any], model: str) -> dict[str, Any]:
    """The Hugging Face-shaped config vLLM builds from a Mistral-Large-3 params.json.

    adapt_config_dict (transformers_utils/configs/mistral.py@3b3ffc97) sees an MLA
    config (qk_nope_head_dim) with a routed MoE that has shared experts, and builds a deepseek_v3
    text config for MistralLarge3ForCausalLM -- a DeepseekV3ForCausalLM (models/
    mistral_large_3.py) whose weight names are remapped -- under the Pixtral multimodal wrapper
    because the file states a vision_encoder. Routing is softmax with renormalised top-k and no
    group selection (_remap_moe_args). A key the deriver has not read is refused, and so is every
    Mistral-Large-4 feature (indexer, KV sharing, NoPE, ragged attention, a draft) this file
    does not state, since the handler prices none of them."""
    present = [k for k in PARAMS_LARGE3_ABSENT if params.get(k) is not None]
    if present or params.get("tied_embeddings"):
        raise DeriveError(f"{model}: params.json states {present or ['tied_embeddings']} beside a "
                          f"q_lora_rank, which the DeepSeek-style Mistral-Large-3 handler does not price")

    def need(key: str) -> Any:
        if params.get(key) is None:
            raise DeriveError(f"{model}: params.json states no {key!r}, which this architecture needs")
        return params[key]

    scaling = need("llama_4_scaling")
    if not isinstance(scaling, dict) or set(scaling) != {"beta", "original_max_position_embeddings"}:
        raise DeriveError(f"{model}: llama_4_scaling states {scaling!r}, not exactly beta and "
                          f"original_max_position_embeddings")
    yarn = params.get("yarn") or {}
    if set(yarn) - PARAMS_YARN_KEYS:
        raise DeriveError(f"{model}: yarn states {sorted(set(yarn) - PARAMS_YARN_KEYS)}, which the "
                          f"deriver has not read")
    if int(need("n_kv_heads")) != int(need("n_heads")):
        raise DeriveError(f"{model}: n_kv_heads differs from n_heads; the latent cache has one head")
    if int(need("qk_nope_head_dim")) + int(need("qk_rope_head_dim")) != int(need("head_dim")):
        raise DeriveError(f"{model}: qk_nope_head_dim + qk_rope_head_dim is not head_dim")
    moe = _params_section(params, "moe", PARAMS_MOE_KEYS, model)
    if (moe.get("route_every_n") != 1 or moe.get("num_expert_groups") != 1
            or moe.get("num_expert_groups_per_tok") != 1 or moe.get("expert_parallel") != 1
            or moe.get("expert_model_parallel") != 1 or not moe.get("num_shared_experts")):
        raise DeriveError(f"{model}: grouped routing, a stated expert parallelism, a layer stride or "
                          f"no shared experts, which the Mistral-Large-3 handler does not price")
    vision = (_params_section(params, "vision_encoder", PARAMS_VISION_KEYS, model)
              if params.get("vision_encoder") is not None else None)

    text: dict[str, Any] = {
        "model_type": "deepseek_v3",
        "architectures": ["MistralLarge3ForCausalLM"],
        "hidden_size": int(need("dim")),
        "num_hidden_layers": int(need("n_layers")),
        "num_attention_heads": int(need("n_heads")),
        "num_key_value_heads": int(need("n_kv_heads")),
        "head_dim": int(need("head_dim")),
        "intermediate_size": int(need("hidden_dim")),
        "vocab_size": int(need("vocab_size")),
        "tie_word_embeddings": False,
        "max_position_embeddings": int(need("max_position_embeddings")),
        "q_lora_rank": int(need("q_lora_rank")),
        "kv_lora_rank": int(need("kv_lora_rank")),
        "qk_nope_head_dim": int(need("qk_nope_head_dim")),
        "qk_rope_head_dim": int(need("qk_rope_head_dim")),
        "v_head_dim": int(need("v_head_dim")),
        "n_routed_experts": int(moe["num_experts"]),
        "num_experts_per_tok": int(moe["num_experts_per_tok"]),
        "moe_intermediate_size": int(moe["expert_hidden_dim"]),
        "n_shared_experts": int(moe["num_shared_experts"]),
        "first_k_dense_replace": int(moe["first_k_dense_replace"]),
        "moe_layer_freq": 1,
        "llama_4_scaling": dict(scaling),
    }
    out: dict[str, Any] = {"architectures": ["PixtralForConditionalGeneration"], "dtype": "bfloat16",
                           "text_config": text}
    if vision is not None:
        out["vision_config"] = dict(vision)
    quant = params.get("quantization_config")
    if quant is None:
        raise DeriveError(f"{model}: params.json states no quantization_config; the handler reads the "
                          f"stored widths from it")
    out["quantization_config"] = quant
    return out


def params_to_hf(params: dict[str, Any], model: str) -> dict[str, Any]:
    """The Hugging Face-shaped config vLLM builds from a Mistral-Large-4 params.json.

    The text model is the architecture the engine registers for this checkpoint
    (MistralLarge4ForCausalLM) under the multimodal wrapper PixtralForConditionalGeneration,
    which is what adapt_config_dict names. params.json states no dtype: the engine reads the
    tensors' stored dtype and its "auto" resolves to bfloat16. A quantization block is placed
    on the top level, where vLLM reads it, and never on the text config."""
    unread = sorted(set(params) - PARAMS_JSON_KEYS)
    if unread:
        raise DeriveError(f"{model}: params.json states {unread}, which the deriver has not read")
    if params.get("dsa") is None and params.get("q_lora_rank") is not None:
        return params_to_hf_large3(params, model)

    def need(key: str) -> Any:
        if params.get(key) is None:
            raise DeriveError(f"{model}: params.json states no {key!r}, which this architecture needs")
        return params[key]

    layers = int(need("n_layers"))
    if params.get("q_lora_rank") is not None or params.get("ragged_attention") is not None \
            or params.get("llama_4_scaling") is not None or params.get("tied_embeddings"):
        raise DeriveError(f"{model}: a q_lora_rank, ragged_attention, llama_4_scaling or tied head, "
                          f"which the Mistral-Large-4 handler does not price")
    if int(need("n_kv_heads")) != int(need("n_heads")):
        raise DeriveError(f"{model}: n_kv_heads differs from n_heads; the latent cache has one head")
    dsa = _params_section(params, "dsa", PARAMS_DSA_KEYS, model)
    moe = _params_section(params, "moe", PARAMS_MOE_KEYS, model)
    mtp = _params_section(params, "mtp", PARAMS_MTP_KEYS, model)
    vision = _params_section(params, "vision_encoder", PARAMS_VISION_KEYS, model)
    if (moe.get("route_every_n") != 1 or moe.get("num_expert_groups") != 1
            or moe.get("num_expert_groups_per_tok") != 1 or moe.get("expert_parallel") != 1
            or moe.get("expert_model_parallel") != 1):
        raise DeriveError(f"{model}: grouped routing or a stated expert parallelism, which the "
                          f"Mistral-Large-4 handler does not price")

    pattern = [t.strip() for t in str(need("nope")).split(",")]
    if any(t not in ("rope", "nope") for t in pattern):
        raise DeriveError(f"{model}: params.json nope is {params['nope']!r}, not a list of rope and nope")
    sharing = [t.strip() for t in str(dsa["sharing"]).split(",")]
    sources = _int_list(_params_section(params, "kv_sharing", frozenset({"source_layers_str"}), model)
                        ["source_layers_str"], "kv_sharing.source_layers_str", model)
    if len(sharing) != layers or len(sources) != layers or any(t not in ("full", "shared") for t in sharing):
        raise DeriveError(f"{model}: the indexer sharing and KV sharing maps do not each name the "
                          f"{layers} layers")

    text: dict[str, Any] = {
        "model_type": "mistral_large_4",
        "hidden_size": int(need("dim")),
        "num_hidden_layers": layers,
        "num_attention_heads": int(need("n_heads")),
        "num_key_value_heads": int(need("n_kv_heads")),
        "head_dim": int(need("head_dim")),
        "intermediate_size": int(need("hidden_dim")),
        "vocab_size": int(need("vocab_size")),
        "tie_word_embeddings": False,
        "max_position_embeddings": int(need("max_position_embeddings")),
        "kv_lora_rank": int(need("kv_lora_rank")),
        "qk_nope_head_dim": int(need("qk_nope_head_dim")),
        "qk_rope_head_dim": int(need("qk_rope_head_dim")),
        "v_head_dim": int(need("v_head_dim")),
        "index_topk": int(dsa["topk"]),
        "index_n_heads": int(dsa["n_heads"]),
        "index_head_dim": int(dsa["head_dim"]),
        "index_sharing": sharing,
        "fp8_kv_cache": bool(dsa["fp8_kv_cache"]),
        "fp8_indexer": bool(dsa["fp8_indexer"]),
        "nope_layer_flags": [pattern[i % len(pattern)] == "nope" for i in range(layers)],
        "kv_source_layers": sources,
        "n_routed_experts": int(moe["num_experts"]),
        "num_experts_per_tok": int(moe["num_experts_per_tok"]),
        "moe_intermediate_size": int(moe["expert_hidden_dim"]),
        "n_shared_experts": int(moe["num_shared_experts"]),
        "first_k_dense_replace": int(moe["first_k_dense_replace"]),
    }
    dspark = _params_section(mtp, "dspark", frozenset({"markov_rank", "head_type", "draft_input"}), model) \
        if isinstance(mtp.get("dspark"), dict) else None
    if dspark is None:
        raise DeriveError(f"{model}: params.json mtp states no dspark section")
    text["mtp_config"] = {
        "num_layers": int(mtp["n_layers"]),
        "depth": int(mtp["depth"]),
        "ragged_attention": _int_list(mtp["ragged_attention"], "mtp.ragged_attention", model),
        "dflash_config": {"target_layer_ids": _int_list(mtp["target_activation_layers"],
                                                        "mtp.target_activation_layers", model)},
        "norm_strategy": mtp["norm_strategy"],
        "markov_rank": int(dspark["markov_rank"]),
        "head_type": dspark["head_type"],
        "draft_input": dspark["draft_input"],
    }
    out: dict[str, Any] = {"architectures": ["PixtralForConditionalGeneration"], "dtype": "bfloat16",
                           "text_config": text, "vision_config": dict(vision)}
    if "quantization_config" in params:
        out["quantization_config"] = params["quantization_config"]
    elif "quantization" in params:
        # vLLM's remap of a params.json quantization block to the fp8 config it builds
        # (transformers_utils/configs/mistral.py adapt_config_dict): block-scaled FP8 weights and
        # dynamic activations. use_ue8m0_for_qscales is not read by the engine, which loads float32
        # scales (fp8.py), so it is recorded here as read and not priced.
        q = _params_section(params, "quantization", PARAMS_QUANT_KEYS, model)
        if (q.get("qscheme_act"), q.get("qformat_weight"), q.get("qscheme_weight"),
                q.get("qdynamic_act")) != ("BLOCK", "fp8_e4m3", "BLOCK", True) \
                or (q.get("block_size_out"), q.get("block_size_in")) != (128, 128):
            raise DeriveError(f"{model}: a params.json quantization block other than dynamic block-FP8 "
                              f"with 128 x 128 weight blocks, which has no remap to read")
        if q.get("quantize_kv_a"):
            raise DeriveError(f"{model}: quantize_kv_a is set, so the latent A-projection is FP8; the "
                              f"handler states it BF16")
        out["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic",
                                      "weight_block_size": [128, 128]}
    return out


def read_config(config_path: Path) -> bytes:
    """The bytes of a vendor config.json: the file, or the gunzipped config.json.gz that stands for
    it when it is over 1 MB (SUB-13: the module zip stays under 100 MB). The digest a graph records
    is of these bytes, so it is the same in either form."""
    if config_path.is_file():
        return config_path.read_bytes()
    with gzip.open(str(config_path) + ".gz", "rb") as f:
        return f.read()


def config_committed(config_path: Path) -> bool:
    """Whether the config.json is committed, plain or as config.json.gz."""
    return config_path.is_file() or Path(str(config_path) + ".gz").is_file()


def _derive(config_path: Path, model: str) -> dict[str, Any]:
    source = read_config(config_path)
    raw = json.loads(source)
    source_format, source_path = "hf_config_json", "config.json"
    if is_params_json(raw):
        raw = params_to_hf(raw, model)
        source_format, source_path = "mistral_params_json", "params.json"
    cfg = text_config(raw)

    arches = raw.get("architectures") or cfg.get("architectures") or []
    if not arches:
        raise DeriveError(f"{model}: config declares no architectures")
    arch = arches[0]
    handler = HANDLERS.get(arch)
    if handler is None:
        issue = UNHANDLED_ARCHITECTURE_ISSUES.get(arch)
        named = f" (open issue {issue})" if issue else ""
        raise DeriveError(
            f"{model}: no handler for architecture {arch!r}{named}; add one rather than "
            f"letting a default misprice the model"
        )

    # A handler returns (kinds, stack), or (kinds, stack, extras) where its family needs
    # what derive() cannot work out from a config alone: global shapes beyond the ones
    # below, its own embedding or head, a speculator whose structure no fallback below
    # reproduces, or the facts that differ by GPU architecture.
    result = handler(cfg, raw, model)
    if len(result) not in (2, 3):
        raise DeriveError(f"{model}: handler returned {len(result)} results, not 2 or 3")
    kinds, stack = result[0], result[1]
    extras = result[2] if len(result) == 3 else {}
    # A misspelled key would be ignored and the default it exists to replace would
    # stand, which is the mispricing the key was added to prevent.
    unknown = set(extras) - EXTRAS_KEYS
    if unknown:
        raise DeriveError(f"{model}: handler extras name {sorted(unknown)}, which "
                          f"derive() does not read")

    graph: dict[str, Any] = {
        "kind": "ModelGraph",
        "name": model,
        "derived_from": {
            "format": source_format,
            "path": source_path,
            "sha256": hashlib.sha256(source).hexdigest(),
            "deriver_version": DERIVER_VERSION,
        },
        "global": {
            "hidden_size": int(require(cfg, "hidden_size", model)),
            "vocab_size": int(require(cfg, "vocab_size", model)),
            "tie_word_embeddings": bool(cfg.get("tie_word_embeddings", arch in TIED_BY_DEFAULT)),
            "weight_dtype": weight_dtype(cfg, raw, model),
            # The configuration's architectures[0], for every graph (design D8, SUB-15). A
            # lookup that borrows across models reads it to find another target of the same
            # architecture, and several engine rules are keyed by it. A handler that states it
            # states the same value.
            "architecture": architecture_of(raw, model),
        },
        "layer_kinds": kinds,
        "stack": stack,
    }
    apply_node_biases(graph, cfg, raw, arch, model)
    declared = declared_quant_method(cfg, raw)
    if declared:
        graph["global"]["quant_method"] = declared
    block = declared_quant_block(cfg, raw, model)
    if block:
        graph["global"]["quant_block"] = block

    # A config that nests its text shapes beside another tower describes more than
    # this graph prices, and the graph says so rather than leaving a reader to find out
    # from a prediction that is low.
    if "text_config" in raw:
        graph["modality"] = "text_decoder_of_multimodal"
    # A tower the deriver prices is in the encoder section; one it does not is omitted there,
    # with the open issue that tracks it. A graph that omits a tower stays a text decoder.
    encoder = derive_encoder(raw, arch, graph["global"]["hidden_size"], model)
    if encoder is not None:
        graph["encoder"] = encoder
        graph["modality"] = ("text_decoder_of_multimodal" if encoder.get("omitted") else "multimodal")

    extra_global = extras.get("global") or {}
    clash = set(extra_global) - EXTRA_GLOBAL_KEYS
    if clash:
        raise DeriveError(f"{model}: handler restates global {sorted(clash)}, which "
                          f"derive() computes itself")
    graph["global"].update(extra_global)
    graph["global"]["positions"] = position_facts(raw, model)
    scale = int_group_scale(cfg, raw, model)
    if scale and graph["global"]["weight_dtype"] in ("int4", "int8"):
        if graph["global"].get("weight_scale") not in (None, scale):
            raise DeriveError(f"{model}: the handler and the quantization config state "
                              f"different weight scales")
        graph["global"]["weight_scale"] = scale
    bf = block_fp8_scale(cfg, raw, model)
    if bf:
        if graph["global"]["weight_dtype"] != "fp8":
            raise DeriveError(f"{model}: a block-FP8 checkpoint with global width "
                              f"{graph['global']['weight_dtype']}, not fp8")
        if graph["global"].get("weight_scale") not in (None, bf):
            raise DeriveError(f"{model}: the handler and the quantization config state "
                              f"different weight scales")
        graph["global"]["weight_scale"] = bf
    mx = mxfp8_scale(cfg, raw, model)
    if mx:
        if graph["global"]["weight_dtype"] != "fp8":
            raise DeriveError(f"{model}: an mxfp8 checkpoint with global width "
                              f"{graph['global']['weight_dtype']}, not fp8")
        if graph["global"].get("weight_scale") not in (None, mx):
            raise DeriveError(f"{model}: the handler and the quantization config state "
                              f"different weight scales")
        graph["global"]["weight_scale"] = mx
    if "embedding" in extras:
        graph["embedding"] = extras["embedding"]

    hidden = graph["global"]["hidden_size"]
    lm_head = gemm("lm_head", graph["global"]["vocab_size"], hidden)
    # An fp8 checkpoint that excludes lm_head from quantization stores it at the base
    # width, and six committed configs do (glm-5, glm-5.2-fp8, glm-5.3, glm-5.3-flash,
    # minimax-m2.5, minimax-m2.7). Applied here only for the handler that asks for it,
    # via its unquantized-role map, rather than globally: widening it for all six is a
    # correct change but re-derives five other graphs, which belongs in the pass that
    # takes the whole exclusion list rather than in this model's entry. Each of those
    # five understates the head by vocab x hidden bytes until then.
    head_widths = fp8_unquantized_roles(cfg, raw, model,
                                        HEAD_UNQUANTIZED.get(arch, {}))
    # A quantized global width does not reach a head vLLM builds unquantized: price it at
    # the base width, as the checkpoints store it (minimax-m2.5's header: lm_head.weight BF16
    # [200064, 3072] beside F8_E4M3 decoder weights).
    if (arch in HEAD_AT_BASE_ARCHS and graph["global"]["weight_dtype"] not in UNQUANTIZED_WIDTHS
            and head_left_unquantized(cfg, raw, model)):
        head_widths = dict(head_widths, lm_head=base_dtype(cfg, raw, model))
    if head_widths.get("lm_head"):
        lm_head["weight_dtype"] = head_widths["lm_head"]
    if "head" in extras:
        # A handler that states its own head still prices one LM head of vocab x
        # hidden, and at the width the exclusion list gives where it gives one: two
        # sources for one width must agree rather than the later silently winning.
        heads = [n for n in extras["head"] if n.get("role") == "lm_head"]
        # The width of the state the head reads is hidden_size unless a projection narrows it
        # first, which the handler states (OPT-350m's project_out).
        head_k = int(extras.get("head_input_width", hidden))
        # An EAGLE3 drafter over a reduced vocabulary states the width of its own head.
        head_n = int(extras.get("head_vocab_size", graph["global"]["vocab_size"]))
        if len(heads) != 1 or (heads[0].get("n"), heads[0].get("k")) != (head_n, head_k):
            raise DeriveError(f"{model}: handler head does not state one "
                              f"{head_n} x {head_k} lm_head")
        if head_widths.get("lm_head") not in (None, heads[0].get("weight_dtype")):
            raise DeriveError(
                f"{model}: the fp8 exclusion list gives lm_head {head_widths['lm_head']} "
                f"and the handler {heads[0].get('weight_dtype')}")
        graph["head"] = extras["head"]
    else:
        graph["head"] = [norm("final_norm"), lm_head]

    if ("arch_overrides" in extras) != ("base_capability_families" in extras):
        raise DeriveError(f"{model}: arch_overrides and base_capability_families are "
                          f"stated together or not at all")
    for key in ("base_capability_families", "arch_overrides"):
        if key in extras:
            graph[key] = extras[key]

    if "speculator" in extras:
        # The handler priced the draft module itself, so the fallbacks below do not
        # apply. It must still describe one: tokens to draft, through layer kinds the
        # handler defined.
        spec_extra = extras["speculator"]
        defined = {k["id"] for k in kinds}
        pattern = spec_extra["stack"].get("pattern") or []
        if (int(spec_extra["num_spec_tokens"]) < 1 or not pattern
                or not set(pattern) <= defined):
            raise DeriveError(
                f"{model}: handler speculator drafts {spec_extra['num_spec_tokens']} "
                f"tokens through {pattern}, which is not a draft module")
        graph["speculator"] = spec_extra
        return graph

    spec = pick(cfg, "num_spec_tokens")
    # num_mtp_modules is NOT in the alias table: it is not a cross-family spelling of
    # "draft layers". vLLM reads it for n_predict only on the families whose speculative
    # method consumes it (config/speculative.py:958-984 for MiniMax-M3), and
    # MiniMax-M2.5 declares num_mtp_modules 3 while vLLM registers no minimax_m2_mtp
    # method at all -- its only draft path is a separate Eagle3 checkpoint. Reading the
    # field globally would invent a draft stack for every such config.
    if arch in MTP_MODULE_ARCHS:
        modules = cfg.get("num_mtp_modules")
        if modules is None and spec:
            raise DeriveError(
                f"{model}: {arch} takes its draft length from num_mtp_modules and the "
                f"config declares none"
            )
        # A config that names no draft layers in either spelling has none: MiniMax-M3.1-Flash
        # ships no MTP module, and its DSpark drafter is a checkpoint of its own.
        spec = modules or 0
    if spec and int(spec) > 0:
        # A draft module is its own stack: for an MoE target the draft pass is a second
        # MoE, which a scalar draft length would hide. Its layer composition comes from
        # three sources, in order of how much the config actually says.
        defined = {k["id"] for k in kinds}
        mtp_vector = cfg.get("mtp_layers_block_type")
        if DENSE_DRAFT_KIND_ID in defined:
            pattern = [DENSE_DRAFT_KIND_ID]
        elif DRAFT_KIND_ID in defined:
            # A handler that priced the draft module itself, because the family gives it
            # a structure no target layer shares. GLM-5.3-Flash is a case in hand
            # (handler_glm5_next): its draft layer is sparse-MLA with its own
            # embedding-mixing prefix, a copy of no target layer. DeepSeek-V4 and V4.1
            # state their whole speculator in the handler's extras instead.
            pattern = [DRAFT_KIND_ID]
        elif mtp_vector:
            pattern = [n if n in defined else kinds[-1]["id"] for n in mtp_vector]
        else:
            # The fallback: mirror the last kind the handler DECLARED. That is insertion
            # order, not position in the layer sequence -- the two coincide for most
            # families, but not all, and where they differ this reads the declaration.
            # GLM-5.3-Flash is the case in hand: its last declared kind is mla_moe and
            # its last base layer is kda_moe, and the draft module really is sparse-MLA,
            # so the right answer here is reached by the order the handler happens to
            # declare its kinds in rather than by anything about the module.
            #
            # Sound only where the draft module really does repeat a declared layer's
            # structure, which is why a handler whose family differs declares
            # DRAFT_KIND_ID instead. A handler that cannot say that of its last
            # declaration should declare DRAFT_KIND_ID rather than rely on this.
            pattern = [kinds[-1]["id"]]
        graph["speculator"] = {
            "method": speculative_method(arch, model),
            "num_spec_tokens": int(spec),
            "stack": {"pattern": pattern, "repeat": 1},
        }
    return graph


# The architectures whose checkpoint ships a multi-token-prediction (MTP) module this deriver
# prices as a draft stack. The graph states the draft's kind, mtp, which is a fact of the
# checkpoint; the engine's name for the draft (deepseek_mtp, nemotron_h_mtp ...) is lowering
# and is the engine module's (SUB-15). An architecture absent here is refused rather than
# guessed, so adding a family is a deliberate act.
MTP_ARCHS = frozenset({
    "GlmMoeDsaForCausalLM",
    "KimiK3ForConditionalGeneration",
    "NemotronHForCausalLM",
    "InklingForConditionalGeneration",
    "DeepseekV2ForCausalLM",
    "DeepseekV3ForCausalLM",
    "DeepseekV4ForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen3_5ForConditionalGeneration",
    "Qwen4ExpForConditionalGeneration",
    "Glm5NextForConditionalGeneration",
    "MiniMaxM3SparseForConditionalGeneration",
    "MiniMaxM3SparseForCausalLM",
    "HYV3ForCausalLM",
    "MiMoV2ForCausalLM",
    "Glm4MoeForCausalLM",
})


# Architectures whose speculative method takes its draft length from num_mtp_modules
# rather than from num_nextn_predict_layers. Named rather than pattern-matched: the two
# fields disagree on MiniMax-M3 (7 against 1), so which one is read changes the graph.
MTP_MODULE_ARCHS = frozenset({
    "MiniMaxM3SparseForConditionalGeneration",
    "MiniMaxM3SparseForCausalLM",
})


def speculative_method(arch: str, model: str) -> str:
    """The kind of draft a checkpoint's own MTP module is: always mtp."""
    if arch not in MTP_ARCHS:
        raise DeriveError(
            f"{model}: {arch} declares draft layers but is not a known MTP architecture"
        )
    return "mtp"


def pinned_config_sha256(model_yaml: Path) -> str | None:
    """Return model.yaml's config.sha256, or None when the config.json is committed."""
    if not model_yaml.is_file():
        return None
    card = yaml.safe_load(model_yaml.read_text()) or {}
    pin = card.get("config")
    if pin is None:
        return None
    sha = pin.get("sha256") if isinstance(pin, dict) else None
    if not isinstance(sha, str) or len(sha) != 64:
        raise DeriveError(f"{model_yaml.parent.name}: model.yaml config.sha256 is not a SHA-256")
    return sha


def graph_source_sha256(graph_yaml: Path) -> str | None:
    """Return the config hash a committed graph records it was derived from."""
    if not graph_yaml.is_file():
        return None
    g = yaml.safe_load(graph_yaml.read_text()) or {}
    return (g.get("derived_from") or {}).get("sha256")


def dump(graph: dict[str, Any]) -> str:
    """Render a graph deterministically, so a re-derivation diffs cleanly."""
    return yaml.safe_dump(graph, sort_keys=False, default_flow_style=False, width=100)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=None)
    ap.add_argument("--check", action="store_true",
                    help="re-derive and report differences without writing")
    ap.add_argument("--model", default=None, help="derive one model only")
    ap.add_argument("--allow-unfetched", action="store_true",
                    help="with --fetched, count a pinned entry whose file was not fetched (a gated "
                         "repository) as not re-derivable offline instead of failing it")
    ap.add_argument("--fetched", default=None,
                    help="directory holding <model>/config.json for models whose model.yaml "
                         "pins config.sha256 instead of committing the file (X12); the nightly "
                         "fetch job fills it. Without it such models are checked by hash only.")
    args = ap.parse_args()

    root = Path(args.root) if args.root else Path(__file__).resolve().parent.parent
    models_dir = root / "models"
    if not models_dir.is_dir():
        print(f"{models_dir}: not a directory", file=sys.stderr)
        return 2

    written, unchanged, stale, failed = [], [], [], []
    # Entries that pin config.json by hash and were not fetched: the recorded hash is checked,
    # the graph is not re-derived, so a hand edit of it is invisible here. Counted apart from
    # the current ones, never as them.
    unverified: list[str] = []
    for entry in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        if args.model and entry.name != args.model:
            continue
        cfg = entry / "config.json"
        pinned = pinned_config_sha256(entry / "model.yaml")
        # A model whose licence is not on the allow-list commits only the config's hash
        # (X12). Pull-request jobs check that the graph was derived from that hash; the
        # nightly job, which holds the access token, fetches the file and re-derives.
        if pinned is not None:
            if config_committed(cfg):
                failed.append(f"{entry.name}: config.json is committed although model.yaml "
                              f"pins config.sha256; commit one or the other")
                continue
            out = entry / "graph.yaml"
            recorded = graph_source_sha256(out)
            if recorded != pinned:
                failed.append(f"{entry.name}: graph.yaml derived_from.sha256 {recorded} is not "
                              f"model.yaml's config.sha256 {pinned}")
                continue
            if args.fetched is None:
                unverified.append(entry.name)
                continue
            cfg = Path(args.fetched) / entry.name / "config.json"
            if not cfg.is_file():
                if args.allow_unfetched:
                    unverified.append(entry.name)
                else:
                    failed.append(f"{entry.name}: no fetched config.json at {cfg}")
                continue
            got = hashlib.sha256(read_config(cfg)).hexdigest()
            if got != pinned:
                failed.append(f"{entry.name}: the fetched config.json has sha256 {got}, "
                              f"not the pinned {pinned}")
                continue
        # An entry that pins its shards' safetensors headers is derived from them as well
        # (SUB-15). They are never committed: without the fetched headers the graph is neither
        # written nor checked, and is counted with the entries that are not re-derivable.
        card = (yaml.safe_load((entry / "model.yaml").read_text()) or {}) \
            if (entry / "model.yaml").is_file() else {}
        pins = card.get("headers") or []
        headers = None
        if pins:
            hdir = Path(args.fetched) / entry.name / "headers" if args.fetched else None
            if hdir is None or not hdir.is_dir():
                if args.fetched is None or args.allow_unfetched:
                    unverified.append(entry.name)
                else:
                    failed.append(f"{entry.name}: no fetched headers at {hdir}")
                continue
            headers, why = {}, None
            index_pin = card.get("shard_index") or {}
            index = hdir / "index.json"
            if not index.is_file():
                why = "no fetched shard index"
            elif hashlib.sha256(index.read_bytes()).hexdigest() != index_pin.get("sha256"):
                why = f"the fetched shard index is not the pinned {index_pin.get('sha256')}"
            else:
                named = sorted(set((json.loads(index.read_bytes()).get("weight_map") or {}).values()))
                if named != sorted(p["path"] for p in pins):
                    why = (f"the pinned headers are not the shards {index_pin.get('path')} names "
                           f"(missing {sorted(set(named) - {p['path'] for p in pins})}, extra "
                           f"{sorted({p['path'] for p in pins} - set(named))})")
            for pin in ([] if why else pins):
                f = hdir / (pin["path"].replace("/", "__") + ".json")
                if not f.is_file():
                    why = f"no fetched header for {pin['path']}"
                    break
                body = f.read_bytes()
                got = hashlib.sha256(body).hexdigest()
                if got != pin["sha256"]:
                    why = f"the fetched header of {pin['path']} has sha256 {got}, not the pinned {pin['sha256']}"
                    break
                one = json.loads(body)
                one.pop("__metadata__", None)
                if set(one) & set(headers):
                    why = f"{pin['path']} repeats tensors another shard holds"
                    break
                headers.update(one)
            if why:
                failed.append(f"{entry.name}: {why}")
                continue
        # Each entry is the full line to print. A DeriveError already names the model,
        # because derive() is also called directly and its message has to stand alone
        # there; the other failures do not, so only they get the prefix.
        if not config_committed(cfg):
            failed.append(f"{entry.name}: no config.json")
            continue
        try:
            graph = derive(cfg, entry.name, headers=headers)
        except DeriveError as exc:
            why = str(exc)
            # Every message in this file starts with the model name; one that does not
            # still gets it, so no failure line is ever anonymous.
            failed.append(why if why.startswith(f"{entry.name}:")
                          else f"{entry.name}: {why}")
            continue
        except Exception as exc:  # noqa: BLE001 -- reported, never swallowed
            # Any other exception is a deriver bug or a config it did not anticipate.
            # It is recorded against this model like any failure, so one bad entry
            # neither hides the failures already collected nor goes unattributed; the
            # run still exits non-zero.
            failed.append(f"{entry.name}: {type(exc).__name__}: {exc}")
            continue

        # A config that sits elsewhere in its repository (a drafter's dspark/config.json) says so.
        card_path = ((yaml.safe_load((entry / "model.yaml").read_text()) or {}).get("source") or {}).get("path") \
            if (entry / "model.yaml").is_file() else None
        if card_path:
            graph["derived_from"]["path"] = card_path
        text = dump(graph)
        out = entry / "graph.yaml"
        if args.check:
            if not out.is_file():
                stale.append((entry.name, "graph.yaml is missing"))
            elif out.read_text() != text:
                stale.append((entry.name, "graph.yaml differs from a re-derivation"))
            else:
                unchanged.append(entry.name)
            continue
        if out.is_file() and out.read_text() == text:
            unchanged.append(entry.name)
        else:
            out.write_text(text)
            written.append(entry.name)

    for line in failed:
        print(line, file=sys.stderr)
    for name, why in stale:
        print(f"{name}: {why}", file=sys.stderr)

    if args.check:
        print(f"checked {len(unchanged) + len(stale) + len(unverified)} model(s): "
              f"{len(unchanged)} current, {len(stale)} stale, {len(failed)} failed, "
              f"{len(unverified)} not re-derivable offline (config.json pinned by hash; "
              f"pass --fetched to re-derive)")
        if unverified:
            print("not re-derived: " + ", ".join(unverified), file=sys.stderr)
    else:
        print(f"derived {len(written) + len(unchanged)} graph(s): "
              f"{len(written)} written, {len(unchanged)} unchanged, {len(failed)} failed"
              + (f", {len(unverified)} pinned by hash and not fetched" if unverified else ""))
    return 1 if (failed or stale) else 0


if __name__ == "__main__":
    sys.exit(main())
