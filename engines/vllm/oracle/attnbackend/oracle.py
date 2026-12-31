# Original to blis-vllm.
"""Attention-backend oracle: what the vLLM checkout it is given does with a stated attention backend.

For each attention layer shape of the catalog's models (domain.json, written from the catalog by
core/lowering's TestAttentionBackendTableCoversTheCatalog with -update-attention-domain), on each compute
capability, at each tensor-parallel width, cache dtype and stated block size of the domain, this runs vLLM's
own selection for the layer with each modelled backend stated, and with none:

  CudaPlatform.get_attn_backend_cls   platforms/cuda.py:462-560 at the pin
                                      (the stated backend's validate_configuration, v1/attention/backend.py:296-389,
                                      or the priority list of :82-181 when none is stated)

It records the backend vLLM builds the layer with, or the ValueError it raises, verbatim. The selector's other
inputs are vLLM's defaults for a decoder layer of a bfloat16 model (AttentionSelectorConfig,
v1/attention/selector.py:25-44): no multimodal prefix, causal, no batch invariance, no KV connector, no
context parallelism, no adaptive verification, no per-head quantization scales. A shape that states
use_non_causal (a DFlash-family drafter's layer, which its loader builds with
dflash_has_any_non_causal(config), v1/worker/gpu/spec_decode/dflash/utils.py:24-33) is run non-causal, and one
that also states use_adaptive_verification is run as the selector builds a DFlash drafter's layer under
adaptive verification (use_adaptive_verification, which only the dspark_head model tag clears,
v1/attention/selector.py:148-157). The layer's own shape is the
model's (model_config, which FlashInfer and FlashAttention read for their block sizes), as the block-size
oracle states it.

The GPU-only wheels are replaced as the block-size oracle replaces them (oracle/blocksize/stubs.py, design
FID-1), and the same facts a CPU cannot discover are run under every setting. flashmla_built is held false:
it decides only the FLASHMLA backend, which is neither modelled nor in a non-latent priority list. An answer
that differs by a fact is resolved by the facts ASSUMED below, with their evidence, and the row names the
facts it rests on; an answer that differs by a fact not assumed is recorded as depending on it.

A sparse-MLA layer the selector builds (domain.json's sparse_shapes: the DSA family and GLM-5.3-Flash,
MLAAttention with use_sparse) is run the same way with each modelled backend stated, use_mla and use_sparse set,
and the model's own config.json as the text config its backends read (BLIS_ORACLE_CATALOG, as the block-size
oracle reads it). It has no automatic row: core/lowering resolves that choice itself (sparseMLABackend).
The backends read the config, not the model, so domain.json holds such a shape once per config (its
config_sha256), under one model with that config, and every model sharing it reads that row.

Usage:
    BLIS_ORACLE_CATALOG=<catalog models, config.json unpacked> python3 -I oracle/attnbackend/oracle.py <vllm checkout> <domain.json> write <attention_backends.json.gz>
    python3 -I oracle/attnbackend/oracle.py <vllm checkout> <domain.json> check <attention_backends.json.gz>
"""
import base64
import concurrent.futures
import gzip
import hashlib
import itertools
import json
import multiprocessing
import os
import struct
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCKSIZE = os.path.join(HERE, "..", "blocksize")
sys.path.insert(0, BLOCKSIZE)
sys.path.insert(0, os.path.join(HERE, ".."))
import cpus  # noqa: E402

# The facts run under every setting; flashmla_built is held false (see above).
FACT_NAMES = ["fa3_available", "fa4_available", "trtllm_usable"]

_FA4_EVIDENCE = (
    "vLLM's CUDA build ships FlashAttention 4's CuTe-DSL implementation: requirements/cuda.txt:25-26 installs "
    "nvidia-cutlass-dsl for FA4, cmake/external_projects/vllm_flash_attn.cmake:84-97 installs flash_attn/cute "
    "as vllm.vllm_flash_attn.cute, and setup.py:1584-1587 builds the _vllm_fa4_cutedsl_C component on every CUDA "
    "build (all at 3b3ffc97). Whether FA4 imports on a given machine is decided in the external flash-attention "
    "repository, which is not in the pinned tree, so this is an assumption about vLLM's release images")
_TRTLLM_EVIDENCE = (
    "vLLM's release image downloads FlashInfer's prebuilt kernels (docker/Dockerfile:930, flashinfer "
    "download-kernels, at 3b3ffc97) for the FlashInfer it pins (requirements/cuda.txt:13, 0.7.6.post1), which "
    "is what can_use_trtllm_attention probes NVIDIA's artifactory for; an engine without those cubins is "
    "answered wrongly")
_FA3_EVIDENCE = (
    "vLLM's official CUDA release images ship FlashAttention 3 on SM9x (the block-size oracle's assumption, "
    "oracle/blocksize/oracle.py ASSUMED_FACTS, with its evidence: docker/Dockerfile builds for arch 9.0, "
    "CMakeLists.txt includes the vllm_flash_attn project on every CUDA build)")

# {capability: {fact: (value, evidence)}}.
ASSUMED = {
    "8.0": {"trtllm_usable": (True, _TRTLLM_EVIDENCE)},
    "8.9": {"trtllm_usable": (True, _TRTLLM_EVIDENCE)},
    "9.0": {"fa3_available": (True, _FA3_EVIDENCE), "fa4_available": (True, _FA4_EVIDENCE),
            "trtllm_usable": (True, _TRTLLM_EVIDENCE)},
    "10.0": {"fa4_available": (True, _FA4_EVIDENCE), "trtllm_usable": (True, _TRTLLM_EVIDENCE)},
    "10.3": {"fa4_available": (True, _FA4_EVIDENCE), "trtllm_usable": (True, _TRTLLM_EVIDENCE)},
    "12.0": {"trtllm_usable": (True, _TRTLLM_EVIDENCE)},
}


def queries(domain):
    """The domain's queries, as core/lowering attnQueryFor states them: per-rank head counts
    max(1, n // tp), automatic selection only for a non-latent layer, each key once."""
    seen = set()
    out = []
    for s in domain["shapes"]:
        for cap, tp, kv, bs, b in itertools.product(domain["capabilities"], domain["tp"], domain["kv_cache_dtypes"],
                                                    domain["block_sizes"], domain["backends"]):
            if (b == "" or b == "TOKENSPEED_MLA") and s["use_mla"]:
                continue
            q = dict(backend=b, capability=cap, head_size=s["head_size"], num_heads=max(1, s["num_q_heads"] // tp),
                     num_kv_heads=max(1, s["num_kv_heads"] // tp), kv_cache_dtype=kv, block_size=bs,
                     has_sink=s["has_sink"], has_sliding_window=s["has_sliding_window"], use_mla=s["use_mla"])
            for flag in ("use_non_causal", "use_adaptive_verification"):
                if s.get(flag):
                    q[flag] = True
            k = key(q)
            if k not in seen:
                seen.add(k)
                out.append(q)
    for s in domain.get("sparse_shapes") or []:
        for cap, tp, kv, bs, b in itertools.product(domain["capabilities"], domain["tp"],
                                                    domain["sparse_kv_cache_dtypes"], domain["block_sizes"],
                                                    domain["sparse_backends"]):
            q = dict(backend=b, capability=cap, head_size=s["head_size"], num_heads=max(1, s["num_q_heads"] // tp),
                     num_kv_heads=max(1, s["num_kv_heads"] // tp), kv_cache_dtype=kv, block_size=bs,
                     has_sink=s["has_sink"], has_sliding_window=s["has_sliding_window"], use_mla=True,
                     use_sparse=True, model=s["model"])
            k = key(q)
            if k not in seen:
                seen.add(k)
                out.append(q)
    for s in domain.get("mla_shapes") or []:
        for cap, tp, kv, bs, b in itertools.product(domain["capabilities"], domain["tp"],
                                                    domain["sparse_kv_cache_dtypes"], domain["block_sizes"],
                                                    domain["mla_backends"]):
            q = dict(backend=b, capability=cap, head_size=s["head_size"], num_heads=max(1, s["num_q_heads"] // tp),
                     num_kv_heads=max(1, s["num_kv_heads"] // tp), kv_cache_dtype=kv, block_size=bs,
                     has_sink=s["has_sink"], has_sliding_window=s["has_sliding_window"], use_mla=True,
                     use_sparse=False, model=s["model"])
            k = key(q)
            if k not in seen:
                seen.add(k)
                out.append(q)
    out.sort(key=key)
    return out


def key(q):
    b = lambda v: "1" if v else "0"
    return "|".join([q["backend"], q["capability"], str(q["head_size"]), str(q["num_heads"]), str(q["num_kv_heads"]),
                     q["kv_cache_dtype"], str(q["block_size"]), b(q["has_sink"]), b(q["has_sliding_window"]),
                     b(q["use_mla"])]) + ("|S|" + q["model"] if q.get("use_sparse")
                                             else "|M|" + q["model"] if q.get("model") else "") + \
        ("|N" if q.get("use_non_causal") else "") + ("|A" if q.get("use_adaptive_verification") else "")


_V = None
_BS = None
_HF = {}


def _init(vllm_dir):
    global _V, _BS
    import importlib.util

    spec = importlib.util.spec_from_file_location("blocksize_oracle", os.path.join(BLOCKSIZE, "oracle.py"))
    blocksize = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(blocksize)

    _BS = blocksize
    _V = blocksize.load_vllm(vllm_dir)
    _assume_flashinfer()
    _V.stubs.FACTS["flashmla_built"] = False


# FlashInfer probes a CPU answers False to (flashinfer is a stub here), replaced by the facts vLLM's CUDA
# image has, the ones core/lowering's sparseMLABackend also assumes (resolve.go, COVERAGE LIMITS):
# flashinfer-python 0.7.6.post1 is installed (requirements/cuda.txt:13@3b3ffc97), which is past the 0.6.18
# the SM90 NoPE probe needs and the 0.7.3 the prims_ts probe names.
FLASHINFER_PROBES = ("has_flashinfer", "has_flashinfer_sm90_nope_mla", "has_flashinfer_prims_ts_sparse_mla")


def _assume_flashinfer():
    import vllm.utils.flashinfer as fi

    originals = {n: getattr(fi, n) for n in FLASHINFER_PROBES}
    yes = lambda *a, **k: True
    for mod in list(sys.modules.values()):
        if not getattr(mod, "__name__", "").startswith("vllm"):
            continue
        for n, f in originals.items():
            if getattr(mod, n, None) is f:
                setattr(mod, n, yes)
    # FA4's cute-DSL entry point (flashattn_mla_sparse.py:268-278) cannot import on a CPU; where the fact
    # fa4_available holds, it is taken to import, as the FA4 sparse backend's validity then rests on.
    import vllm.v1.attention.backends.mla.flashattn_mla_sparse as fams

    def fa4_cute():
        from vllm.vllm_flash_attn import flash_attn_interface as fa

        if not fa.is_fa_version_supported(4):
            return f"FA4 unavailable: {fa.fa_version_unsupported_reason(4)}"
        return None

    fams._fa4_cute_mla_available = fa4_cute
    # tokenspeed-mla is installed on Linux (requirements/cuda.txt:30@3b3ffc97); TokenSpeed MLA's
    # supports_combination imports it only to probe that.
    if "tokenspeed_mla" not in sys.modules:
        _V.stubs.stub_module("tokenspeed_mla", "the tokenspeed-mla wheel requirements/cuda.txt:30 installs on Linux; "
                             "TokenSpeed MLA's validity imports it only to probe that it is installed")
    # flashinfer-python 0.7.6.post1's version, which FLASHINFER_TS checks (flashinfer_ts.py:67-88).
    import flashinfer
    flashinfer.__version__ = "0.7.6.post1"
    _V.stubs.REPLACEMENTS.append(("vllm.v1.attention.backends.mla.flashattn_mla_sparse._fa4_cute_mla_available",
                                  "keeps its fa4_available check and takes the cute-DSL entry point to import where "
                                  "FA4 ships (the fact fa4_available)"))
    _V.stubs.REPLACEMENTS.append(("vllm.utils.flashinfer " + ", ".join(FLASHINFER_PROBES),
                                  "answer True: vLLM's CUDA image installs flashinfer-python 0.7.6.post1 "
                                  "(requirements/cuda.txt:13), which these probes detect"))


def hf_config(model):
    """A sparse-MLA model's text config, read as the block-size oracle reads it (BLIS_ORACLE_CATALOG);
    an empty one for a dense layer, whose backends read none of it."""
    if not model:
        return types.SimpleNamespace()
    if model not in _HF:
        _HF[model] = _BS.hf_text_config(model)
    return _HF[model]


def answer(q, facts):
    """vLLM's answer to one query under one setting of the facts: "=NAME" or "!message"."""
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig

    v = _V
    v.stubs.FACTS.update(facts)
    v.Sim.cap = tuple(int(x) for x in q["capability"].split("."))
    vc = v.VllmConfig()
    nh, nkv, hs = q["num_heads"], q["num_kv_heads"], q["head_size"]
    vc.model_config = types.SimpleNamespace(
        get_num_attention_heads=lambda pc: nh, get_num_kv_heads=lambda pc: nkv, get_head_size=lambda: hs,
        hf_text_config=hf_config(q.get("model")), is_mm_prefix_lm=False, rswa_window=None, is_diffusion=False,
        is_hybrid=False)
    vc.cache_config.cache_dtype = q["kv_cache_dtype"]
    if q["block_size"]:
        vc.cache_config.block_size = q["block_size"]
        vc.cache_config.user_specified_block_size = True
    cfg = AttentionSelectorConfig(
        head_size=hs, dtype=v.torch.bfloat16, kv_cache_dtype=q["kv_cache_dtype"],
        block_size=q["block_size"] or None, use_mla=q["use_mla"], has_sink=q["has_sink"],
        use_sparse=bool(q.get("use_sparse")),
        has_sliding_window=q["has_sliding_window"], use_non_causal=bool(q.get("use_non_causal")),
        use_adaptive_verification=bool(q.get("use_adaptive_verification")))
    backend = AttentionBackendEnum[q["backend"]] if q["backend"] else None
    with v.set_current_vllm_config(vc):
        try:
            path = v.Sim.get_attn_backend_cls(backend, cfg, num_heads=nh)
        except ValueError as e:
            return "!" + str(e)
    if backend is not None:
        return "=" + backend.name
    for member in AttentionBackendEnum:
        if member.value == path:
            return "=" + member.name
    raise SystemExit(f"no AttentionBackendEnum member names {path}")


def resolve(q):
    if q.get("model"):
        try:
            hf_config(q["model"])
        except Exception:  # the config.json cannot be had and verified (modelconfig.ConfigError, a fetch)
            return ("?", "config_unavailable", "")
    by = {}
    for vals in itertools.product([False, True], repeat=len(FACT_NAMES)):
        facts = dict(zip(FACT_NAMES, vals))
        by[vals] = answer(q, facts)
    assumed = ASSUMED.get(q["capability"], {})

    def agrees(vals):
        f = dict(zip(FACT_NAMES, vals))
        return all(f[n] == want for n, (want, _) in assumed.items())

    kept = {k: a for k, a in by.items() if agrees(k)}
    if len(set(kept.values())) > 1:
        differs = sorted({FACT_NAMES[i] for i in range(len(FACT_NAMES))
                          for k, a in kept.items() for k2, a2 in kept.items()
                          if a != a2 and all(k[j] == k2[j] for j in range(len(FACT_NAMES)) if j != i)})
        return ("?", ",".join(differs), "")
    ans = next(iter(kept.values()))
    rests = []
    if len(set(by.values())) > 1:
        # The facts whose assumed value the answer needs: flipping one alone changes it.
        for i, n in enumerate(FACT_NAMES):
            if n not in assumed:
                continue
            for k in kept:
                flipped = tuple(not x if j == i else x for j, x in enumerate(k))
                if by[flipped] != ans:
                    rests.append(n)
                    break
    return (ans[0], ans[1:], ",".join(rests))


def _resolve_chunk(args):
    vllm_dir, chunk = args
    if _V is None:
        _init(vllm_dir)
    return [resolve(q) for q in chunk]


def workers(cgroup="/sys/fs/cgroup"):
    """The pool's size: one fewer than the CPUs this process may use (oracle/cpus.py), at least 1."""
    return max(1, cpus.cpus(cgroup) - 1)


def run(vllm_dir, domain_path):
    raw = open(domain_path, "rb").read()
    domain = json.loads(raw)
    qs = queries(domain)
    size = 500
    chunks = [(vllm_dir, qs[i:i + size]) for i in range(0, len(qs), size)]
    # An executor, not multiprocessing.Pool: a worker that dies (out of memory, say) breaks the
    # executor and the run fails, where a Pool starts another worker and its map waits forever.
    with concurrent.futures.ProcessPoolExecutor(workers(), mp_context=multiprocessing.get_context("spawn")) as pool:
        results = [r for part in pool.map(_resolve_chunk, chunks) for r in part]
    _init(vllm_dir)
    messages = sorted({r[1] for r in results if r[0] == "!"})
    index = {m: i for i, m in enumerate(messages)}
    row_answers = []
    for q, (kind, val, rests) in zip(qs, results):
        a = {"=": "=" + val, "!": "!" + str(index.get(val, -1)), "?": "?" + val}[kind]
        if rests:
            a += "@" + rests
        row_answers.append(a)
    # One entry per distinct answer; each query, in key order, names its answer by index.
    answers = sorted(set(row_answers))
    if len(answers) > 0xFFFF:
        raise SystemExit("more distinct answers than a uint16 index holds")
    at = {a: i for i, a in enumerate(answers)}
    packed = struct.pack("<%dH" % len(row_answers), *(at[a] for a in row_answers))
    return {
        "vllm": _V.commit,
        "domain_sha256": hashlib.sha256(raw).hexdigest(),
        "facts": {f: _V.stubs.FACT_DOC[f] for f in FACT_NAMES},
        "assumptions": {c: {f: {"value": w, "evidence": ev} for f, (w, ev) in facts.items()}
                        for c, facts in sorted(ASSUMED.items())},
        "replacements": [{"what": a, "why": b} for a, b in _V.stubs.REPLACEMENTS] +
                        [{"what": "fact flashmla_built", "why": "held false: it decides only the FLASHMLA backend"}],
        "messages": messages,
        "domain": domain,
        "answers": answers,
        "index": base64.b64encode(packed).decode(),
    }


def encode(table):
    body = json.dumps(table, indent=0, sort_keys=True).encode() + b"\n"
    return gzip.compress(body, compresslevel=9, mtime=0)


def main(argv):
    if len(argv) != 5 or argv[3] not in ("write", "check"):
        print(__doc__)
        return 2
    out = encode(run(argv[1], argv[2]))
    if argv[3] == "write":
        open(argv[4], "wb").write(out)
        return 0
    if gzip.decompress(open(argv[4], "rb").read()) != gzip.decompress(out):
        print(f"{argv[4]} differs from what the oracle prints; regenerate it")
        return 1
    print(f"{argv[4]}: current")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
