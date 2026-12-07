# Original to blis-vllm.
"""Oracle for the lowering in core/lower: the pinned vLLM's own functions, run unmodified.

The functions that decide a CUDA-graph capture, a padded launch and a drafter's context rows
are plain Python over small objects, but the modules that hold them import torch and CUDA
wheels. This script parses each module with `ast`, takes the named definitions out as written,
and runs them in a namespace that holds only what they read. Nothing is rewritten or copied
(FID-8): the definitions are the pinned release's own text.

Replacements (design FID-1) are listed in oracle/lower/replacements.json. They stand in for
configuration objects and for the data-parallel all-reduce, never for a decision.

Usage:
    python -I oracle/lower/extract.py <vllm source root> print            the cases and vLLM answers, as JSON
    python -I oracle/lower/extract.py <vllm source root> check <file>     fail unless <file> is what print gives

<vllm source root> is a directory holding vllm/ at commit 3b3ffc977c2acdaebfd3b02ac61ad88584266408, run with a
Python that has torch installed (the oracle environment, oracle/requirements.lock).
"""
import __future__
import ast
import bisect
import dataclasses
import enum
import itertools
import json
import math
import os
import sys
import types
from collections import defaultdict
from itertools import groupby, product

COMMIT = "3b3ffc977c2acdaebfd3b02ac61ad88584266408"
# EngramConfig's literal field defaults, read from the source by load().
ENGRAM_DEFAULTS = {}


def parse(root, rel):
    with open(os.path.join(root, rel), encoding="utf-8") as f:
        return ast.parse(f.read(), rel)


def pick(tree, *names):
    """The top-level definitions called names, in file order, as written."""
    out = [n for n in tree.body if getattr(n, "name", None) in names]
    got = {n.name for n in out}
    if got != set(names):
        raise SystemExit(f"definitions not found: {sorted(set(names) - got)}")
    return out


def method(tree, cls, *names):
    c = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    out = [n for n in c.body if getattr(n, "name", None) in names]
    got = {n.name for n in out}
    if got != set(names):
        raise SystemExit(f"{cls}: methods not found: {sorted(set(names) - got)}")
    return out


def run(nodes, ns, rel, future_annotations=False):
    """Run the definitions in ns; future_annotations compiles them as a module that opens with
    `from __future__ import annotations` does (its annotations are not evaluated)."""
    mod = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    flags = __future__.annotations.compiler_flag if future_annotations else 0
    exec(compile(mod, rel, "exec", flags=flags, dont_inherit=True), ns)


class Quiet:
    def __getattr__(self, _):
        return lambda *a, **k: None


def ns_base():
    return {"__builtins__": __builtins__, "dataclass": dataclasses.dataclass, "replace": dataclasses.replace,
            "enum": enum, "Self": object, "product": product, "groupby": groupby, "defaultdict": defaultdict,
            "logger": Quiet(), "Any": object, "annotations": None}


def load(root):
    import torch
    from contextlib import nullcontext
    ns = ns_base()
    ns.update(torch=torch, nullcontext=nullcontext)
    comp = parse(root, "vllm/config/compilation.py")
    # `from __future__ import annotations` is not needed: the pieces below use no forward reference.
    run(pick(comp, "CUDAGraphMode"), ns, "vllm/config/compilation.py")
    mm = parse(root, "vllm/utils/math_utils.py")
    run(pick(mm, "round_up", "cdiv"), ns, "vllm/utils/math_utils.py")
    cg = parse(root, "vllm/v1/worker/gpu/cudagraph_utils.py")
    run(pick(cg, "BatchExecutionDescriptor", "_is_compatible"), ns, "cudagraph_utils.py")
    ns["get_num_ubatches"] = ns["check_ubatch_thresholds"] = _no_ubatch
    ns["build_dynamic_sd_schedule_lookup"] = _no_dynamic
    cls = ast.ClassDef(name="Manager", bases=[], keywords=[], decorator_list=[], type_params=[],
                       body=method(cg, "CudaGraphManager", "_build_lora_dispatch_map", "_resolve_effective_loras",
                                   "_maybe_ubatch_twin", "_init_candidates", "dispatch"))
    run([cls], ns, "cudagraph_utils.py")
    be = parse(root, "vllm/v1/attention/backend.py")
    run(pick(be, "max_decode_query_len"), ns, "backend.py")
    # The drafting slots max_decode_query_len adds, SpeculativeConfig.max_num_new_slots_for_drafting
    # (vllm/config/speculative.py:2110-2119@3b3ffc97): the speculator config's property, 0 on the base
    # SpeculatorConfig (spec_decode/speculator_config.py:166-169) and 1 on the standalone autoregressive
    # draft model's (spec_decode/standalone_ar/config.py:24-27@3b3ffc97), each run as written.
    for rel, cls, key in (("vllm/v1/worker/gpu/spec_decode/speculator_config.py", "SpeculatorConfig", "default"),
                          ("vllm/v1/worker/gpu/spec_decode/standalone_ar/config.py",
                           "StandaloneARSpeculatorConfig", "standalone_ar")):
        fn = method(parse(root, rel), cls, "max_num_new_slots_for_drafting")[0]
        fn.decorator_list = []
        run([fn], ns, rel)
        ns["slots_" + key] = ns.pop("max_num_new_slots_for_drafting")
    vc = parse(root, "vllm/config/vllm.py")
    # The capture grids and their defaults (vllm/config/compilation.py:52-161@3b3ffc97), as written.
    ns.update(bisect=bisect, math=math, Iterable=object, Mapping=object, Callable=object)
    run(pick(comp, "decode_cudagraph_capture_shapes", "decode_cudagraph_capture_max_tokens", "_walk_grid",
             "prefill_cudagraph_capture_grid", "varlen_decode_cudagraph_capture_grid",
             "decode_cudagraph_capture_grid", "CUDAGraphCaptureDefaults", "validate_cudagraph_capture_grid"),
        ns, "vllm/config/compilation.py", future_annotations=True)
    # VllmConfig's resolution of the capture sizes: _set_cudagraph_sizes (vllm/config/vllm.py:2587-2818),
    # _split_cudagraph_capture_sizes (:2820-3003), and the three query-length and size methods they
    # call (:789-863@3b3ffc97), in a class of their own; set_cudagraph_sizes gives an instance the
    # case's configuration fields.
    vmeth = method(vc, "VllmConfig", "_set_cudagraph_sizes", "_split_cudagraph_capture_sizes",
                   "get_decode_cudagraph_query_lens", "get_draft_decode_cudagraph_request_sizes",
                   "get_varlen_decode_cudagraph_token_sizes")
    for fn in vmeth:
        fn.decorator_list = []
    run([ast.ClassDef(name="VllmConfigSizes", bases=[], keywords=[], decorator_list=[], type_params=[],
                      body=vmeth)], ns, "vllm/config/vllm.py", future_annotations=True)
    # The platform's capture defaults and grids: the base Platform's (vllm/platforms/interface.py:
    # 1517-1552@3b3ffc97) and CudaPlatformBase's get_cudagraph_capture_defaults (platforms/cuda.py:
    # 640-652@3b3ffc97), each class holding only those methods, as written; set_cudagraph_sizes
    # builds the case's platform on CudaPlatform.
    iface = parse(root, "vllm/platforms/interface.py")
    run([ast.ClassDef(name="Platform", bases=[], keywords=[], decorator_list=[], type_params=[],
                      body=method(iface, "Platform", "get_cudagraph_capture_defaults",
                                  "get_prefill_cudagraph_capture_grid", "get_decode_cudagraph_capture_grid",
                                  "get_varlen_decode_cudagraph_capture_grid"))],
        ns, "vllm/platforms/interface.py", future_annotations=True)
    cu = parse(root, "vllm/platforms/cuda.py")
    run([ast.ClassDef(name="CudaPlatform", bases=[ast.Name("Platform", ast.Load())], keywords=[],
                      decorator_list=[], type_params=[],
                      body=method(cu, "CudaPlatformBase", "get_cudagraph_capture_defaults"))],
        ns, "vllm/platforms/cuda.py", future_annotations=True)
    br = [n for n in vc.body if isinstance(n, ast.Assign)
          and any(getattr(t, "id", "") == "DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES" for t in n.targets)]
    assert len(br) == 1
    run(br, ns, "vllm/config/vllm.py")
    eg = parse(root, "vllm/config/engram.py")
    for name in ("resolve_dp_shared_memory", "verify_parallel_config", "get_parallel_size", "_validate_shared_memory"):
        fn = method(eg, "EngramConfig", name)[0]
        fn.decorator_list = []  # model_validator, a pydantic registration; the body is run as written
        run([fn], ns, "vllm/config/engram.py")
        ns["engram_" + name] = ns.pop(name)
    # EngramConfig's literal field defaults, as the class writes them (vllm/config/engram.py:47-110@3b3ffc97);
    # a case's config namespace holds these for every field the case does not state.
    ecls = next(n for n in eg.body if isinstance(n, ast.ClassDef) and n.name == "EngramConfig")
    defaults = {}
    for n in ecls.body:
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.value is not None:
            try:
                defaults[n.target.id] = ast.literal_eval(n.value)
            except ValueError:
                pass
    ENGRAM_DEFAULTS.clear()
    ENGRAM_DEFAULTS.update(defaults)
    en = parse(root, "vllm/models/deepseek_v41/common/engram.py")
    fn = method(en, "ParallelEngramEmbedding", "_get_shard_info")[0]
    fn.decorator_list = []
    run([fn], ns, "engram.py")
    ns["_get_shard_info"] = ns.pop("_get_shard_info")
    run(pick(en, "engram_head_shard_rank"), ns, "engram.py")
    # The two group lookups engram_head_shard_rank makes: this process's tensor-parallel rank and
    # the node-local Engram data-parallel group, both answered from the case.
    ns["get_tensor_model_parallel_rank"] = lambda: ns["_cur"]["tp_rank"]
    ns["get_engram_dp_group"] = lambda: (None if ns["_cur"]["edp"] == 1 else types.SimpleNamespace(
        world_size=ns["_cur"]["edp"], rank_in_group=ns["_cur"]["dp_rank"]))
    pc = parse(root, "vllm/config/parallel.py")
    ns["DCPCommBackend"] = ns["ParallelConfig"] = str  # annotations, evaluated when the def runs
    for name in ("set_dcp_defaults", "use_ubatching", "num_ubatches"):
        fn = method(pc, "ParallelConfig", name)[0]
        fn.decorator_list = []
        run([fn], ns, "vllm/config/parallel.py")
        ns["pc_" + name] = ns.pop(name)
    ub = parse(root, "vllm/v1/worker/ubatch_utils.py")
    run(pick(ub, "check_ubatch_thresholds", "is_last_ubatch_empty"), ns, "vllm/v1/worker/ubatch_utils.py")
    ns["ub_check_ubatch_thresholds"] = ns.pop("check_ubatch_thresholds")
    ns["ub_is_last_ubatch_empty"] = ns.pop("is_last_ubatch_empty")
    dp = parse(root, "vllm/v1/worker/gpu/dp_utils.py")
    # Type names the signatures mention; annotations are evaluated when the def runs.
    ns.update(CudaGraphManager=object, ParallelConfig=object)
    run(pick(dp, "DPSyncState", "sync_cudagraph_and_dp_padding", "dispatch_cg_and_sync_dp"), ns, "vllm/v1/worker/gpu/dp_utils.py")
    ns["should_skip_dp_coordination"] = lambda: False
    df = parse(root, "vllm/v1/worker/gpu/spec_decode/dflash/speculator.py")
    ctx = method(df, "DFlashSpeculator", "_num_graph_context_tokens")[0]
    run([ctx], ns, "dflash/speculator.py")
    sp = parse(root, "vllm/v1/worker/gpu/spec_decode/speculator.py")
    run(method(sp, "DraftModelSpeculator", "_build_uniform_batch_dp_sync"), ns, "spec_decode/speculator.py")
    return ns


def _no_ubatch(*a, **k):
    raise AssertionError("a case reached microbatching, which is not modelled")


def _no_dynamic(*a, **k):
    raise AssertionError("a case reached dynamic speculative decoding, which is not modelled")


class Platform:
    def __init__(self, family100):
        self.f = family100

    def is_device_capability_family(self, n):
        assert n == 100
        return self.f


def set_cudagraph_sizes(ns, c):
    """VllmConfig._set_cudagraph_sizes over case c; returns the resolved mode, max and sizes (every
    graph's token count) and the prefill token and decode request grids it splits them into."""
    comp = types.SimpleNamespace(
        cudagraph_mode=ns["CUDAGraphMode"][c["mode"]],
        max_cudagraph_capture_size=c.get("max_capture"),
        cudagraph_capture_sizes=list(c["sizes"]) if c.get("sizes") is not None else None,
        # The split capture settings (CompilationConfig, vllm/config/compilation.py@3b3ffc97); no case
        # states them, so each holds its default None.
        prefill_cudagraph_capture_token_sizes=None, max_prefill_cudagraph_capture_tokens=None,
        decode_cudagraph_capture_request_sizes=None, max_decode_cudagraph_capture_requests=None,
        max_decode_cudagraph_capture_tokens=None,
        post_init_cudagraph_sizes=lambda: None,
    )
    spec = None
    if c.get("spec_tokens"):
        spec = types.SimpleNamespace(uses_dynamic_speculative_decoding=lambda: False,
                                     enable_adaptive_verification=bool(c.get("varlen")),
                                     speculator_config=types.SimpleNamespace(one_token_draft_decodes=False))
    self_ = ns["VllmConfigSizes"]()
    fields = dict(
        model_config=types.SimpleNamespace(enforce_eager=bool(c.get("enforce_eager"))),
        compilation_config=comp,
        scheduler_config=types.SimpleNamespace(max_num_seqs=c["max_num_seqs"],
                                               max_num_batched_tokens=c["max_num_batched_tokens"]),
        performance_mode=c.get("performance_mode", "balanced"),
        uniform_decode_query_len=1 + c.get("spec_tokens", 0),
        num_speculative_tokens=c.get("spec_tokens", 0),
        speculative_config=spec,
    )
    for k, v in fields.items():
        setattr(self_, k, v)
    sys.modules["vllm"] = types.ModuleType("vllm")
    m = types.ModuleType("vllm.platforms")
    m.current_platform = type("CasePlatform", (Platform, ns["CudaPlatform"]), {})(bool(c.get("blackwell")))
    sys.modules["vllm.platforms"] = m
    # The platform methods import their grids from vllm.config.compilation; the module holds the
    # definitions taken from it above.
    cm = types.ModuleType("vllm.config.compilation")
    for name in ("CUDAGraphCaptureDefaults", "prefill_cudagraph_capture_grid", "decode_cudagraph_capture_grid",
                 "varlen_decode_cudagraph_capture_grid"):
        setattr(cm, name, ns[name])
    sys.modules["vllm.config"] = types.ModuleType("vllm.config")
    sys.modules["vllm.config.compilation"] = cm
    ns["current_platform"] = m.current_platform
    try:
        self_._set_cudagraph_sizes()
    except (ValueError, AssertionError) as e:
        # The refusals the function makes at start-up: a stated maximum that disagrees with the
        # stated sizes, no sizes, a ceiling below 1.
        return {"max": None, "sizes": None, "error": f"{type(e).__name__}: {e}"}
    return {"max": comp.max_cudagraph_capture_size, "sizes": list(comp.cudagraph_capture_sizes),
            "prefill_sizes": list(comp.prefill_cudagraph_capture_token_sizes or []),
            "decode_request_sizes": list(comp.decode_cudagraph_capture_request_sizes or []),
            "max_decode_tokens": comp.max_decode_cudagraph_capture_tokens,
            "mode": comp.cudagraph_mode.name, "error": None, "_config": self_}


def manager(ns, c, resolved):
    M = ns["Manager"]
    m = M.__new__(M)
    cfg = resolved["_config"]
    # The attributes CudaGraphManager.__init__ sets that _init_candidates and dispatch read
    # (vllm/v1/worker/gpu/cudagraph_utils.py:158-226@3b3ffc97); the target model runner hands it
    # vllm_config.get_decode_cudagraph_query_lens(uniform_decode_query_len) (model_runner.py:826).
    m.vllm_config = cfg
    cfg.model_config.max_model_len = c.get("max_model_len", 1 << 20)
    m.decode_request_sizes = None
    m.max_num_reqs = c["max_num_seqs"]
    m.compilation_config = cfg.compilation_config
    m.cudagraph_mode = ns["CUDAGraphMode"][c["graph_mode"]]
    query_lens = cfg.get_decode_cudagraph_query_lens(cfg.uniform_decode_query_len)
    m.decode_max_reqs = {q: min(n, m.max_num_reqs) for q, n in sorted(query_lens.items())}
    m.decode_query_len = max(m.decode_max_reqs)
    m.varlen_decode = bool(c.get("varlen"))
    m.ubatch_runner = None
    m.lora_capture_cases = [0]
    m._lora_dispatch_map, m._max_lora_case = {}, 0
    m._graphs_captured = True
    m._candidates, m._decode_descs, m._capture_descs = {}, {}, {}
    m._init_candidates()
    return m


def desc_json(d):
    return {"mode": d.cg_mode.name, "tokens": d.num_tokens, "reqs": d.num_reqs,
            "uniform": d.uniform_token_count, "max_query_len": d.max_query_len}


# The configurations the lowering is held to. Each states what a deployment states; everything
# else is vLLM's. "graph_mode" is the mode the runner gets after the attention backend's override
# (resolve_cudagraph_mode_and_sizes), which the engine states, because that override reads the
# attention backend the engine picks.
CAPTURE_CASES = [
    dict(name="default-decode", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=256, max_num_batched_tokens=8192),
    dict(name="default-blackwell", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=1024, max_num_batched_tokens=8192, blackwell=True),
    dict(name="tiny-seqs-ceiling-8", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=4, max_num_batched_tokens=2048),
    dict(name="batched-tokens-off-stride", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=256, max_num_batched_tokens=300),
    dict(name="seqs-off-stride", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=100, max_num_batched_tokens=8192),
    dict(name="small-seqs", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=16, max_num_batched_tokens=2048),
    dict(name="piecewise", mode="PIECEWISE", graph_mode="PIECEWISE", max_num_seqs=256, max_num_batched_tokens=8192),
    dict(name="full-decode-only", mode="FULL_DECODE_ONLY", graph_mode="FULL_DECODE_ONLY", max_num_seqs=128, max_num_batched_tokens=4096),
    dict(name="none", mode="NONE", graph_mode="NONE", max_num_seqs=256, max_num_batched_tokens=8192),
    dict(name="enforce-eager", mode="FULL_AND_PIECEWISE", graph_mode="NONE", max_num_seqs=256, max_num_batched_tokens=8192, enforce_eager=True),
    dict(name="stated-max", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=256, max_num_batched_tokens=8192, max_capture=300),
    dict(name="stated-max-above-batched", mode="PIECEWISE", graph_mode="PIECEWISE", max_num_seqs=256, max_num_batched_tokens=512, max_capture=1024),
    dict(name="stated-sizes", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=256, max_num_batched_tokens=8192, sizes=[64, 8, 8, 16, 100000]),
    dict(name="mtp3", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=128, max_num_batched_tokens=8192, spec_tokens=3),
    dict(name="mtp1-small", mode="FULL_DECODE_ONLY", graph_mode="FULL_DECODE_ONLY", max_num_seqs=32, max_num_batched_tokens=4096, spec_tokens=1),
    dict(name="mtp2-rounds-past-the-ceiling", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=256, max_num_batched_tokens=8192, spec_tokens=2),
    dict(name="mtp6-more-seqs-than-fit", mode="FULL_DECODE_ONLY", graph_mode="FULL_DECODE_ONLY", max_num_seqs=256, max_num_batched_tokens=8192, spec_tokens=6),
    dict(name="mtp5-varlen", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=64, max_num_batched_tokens=8192, spec_tokens=5, varlen=True),
    dict(name="full-mode", mode="FULL", graph_mode="FULL", max_num_seqs=128, max_num_batched_tokens=4096),
    dict(name="full-mode-spec", mode="FULL", graph_mode="FULL", max_num_seqs=32, max_num_batched_tokens=2048, spec_tokens=3),
    dict(name="mtp1-seqs-above-platform-ceiling", mode="FULL_DECODE_ONLY", graph_mode="FULL_DECODE_ONLY", max_num_seqs=600, max_num_batched_tokens=8192, spec_tokens=1),
    dict(name="mtp1-seqs-above-blackwell-ceiling", mode="FULL_DECODE_ONLY", graph_mode="FULL_DECODE_ONLY", max_num_seqs=1100, max_num_batched_tokens=16384, spec_tokens=1, blackwell=True),
    dict(name="mtp3-recoverssm", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=64, max_num_batched_tokens=8192, spec_tokens=3, kda=True),
    dict(name="refused-stated-max-and-sizes-disagree", mode="PIECEWISE", graph_mode="PIECEWISE", max_num_seqs=8, max_num_batched_tokens=64, max_capture=5, sizes=[8, 16]),
    dict(name="refused-empty-stated-sizes", mode="PIECEWISE", graph_mode="PIECEWISE", max_num_seqs=8, max_num_batched_tokens=64, sizes=[]),
    dict(name="refused-no-batched-tokens", mode="PIECEWISE", graph_mode="PIECEWISE", max_num_seqs=8, max_num_batched_tokens=0),
    dict(name="stated-max-is-the-largest-stated-size", mode="PIECEWISE", graph_mode="PIECEWISE", max_num_seqs=8, max_num_batched_tokens=64, max_capture=16, sizes=[8, 16]),
    dict(name="interactivity", mode="PIECEWISE", graph_mode="PIECEWISE", max_num_seqs=256, max_num_batched_tokens=8192, performance_mode="interactivity"),
    # The values a deployment states for max_cudagraph_capture_size: 2048 (the most common), the
    # smallest the points state (2), a value off the stride, one equal to max_num_batched_tokens,
    # and the same off-stride value with speculation.
    dict(name="stated-max-2048", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=256, max_num_batched_tokens=8192, max_capture=2048),
    dict(name="stated-max-2", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=256, max_num_batched_tokens=8192, max_capture=2),
    dict(name="stated-max-1000", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=256, max_num_batched_tokens=8192, max_capture=1000),
    # The class [8, 256) of a stated maximum, below the point where vLLM's stride goes from 8 to 16:
    # a multiple of 8, a value off the stride (vLLM truncates 100 to 96), and the stride's edge.
    dict(name="stated-max-64", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=256, max_num_batched_tokens=8192, max_capture=64),
    dict(name="stated-max-100", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=256, max_num_batched_tokens=8192, max_capture=100),
    dict(name="stated-max-128", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=256, max_num_batched_tokens=8192, max_capture=128),
    dict(name="stated-max-equals-batched-tokens", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=256, max_num_batched_tokens=1024, max_capture=1024),
    dict(name="mtp3-stated-max-1000", mode="FULL_AND_PIECEWISE", graph_mode="FULL_AND_PIECEWISE", max_num_seqs=128, max_num_batched_tokens=8192, spec_tokens=3, max_capture=1000),
]
# The configurations whose resolution reads the part, again on a data-center Blackwell part
# (platform.is_device_capability_family(100)), where the unstated ceiling is 1024 rather than 512,
# and the stated values the dashboard's points use. The refusals do not depend on the part.
BLACKWELL_TWINS = ("tiny-seqs-ceiling-8", "batched-tokens-off-stride", "seqs-off-stride", "small-seqs",
                   "piecewise", "full-decode-only", "none", "stated-max", "stated-max-above-batched",
                   "stated-sizes", "mtp3", "mtp1-small", "stated-max-is-the-largest-stated-size",
                   "stated-max-2048", "stated-max-2", "stated-max-1000", "stated-max-equals-batched-tokens",
                   "stated-max-64", "stated-max-100", "stated-max-128",
                   "mtp3-stated-max-1000")
CAPTURE_CASES += [dict(c, name=c["name"] + "-blackwell", blackwell=True) for c in CAPTURE_CASES
                  if c["name"] in BLACKWELL_TWINS]


def cases(ns):
    out = []
    for c in CAPTURE_CASES:
        r = set_cudagraph_sizes(ns, c)
        row = {"case": c, "resolved": {k: v for k, v in r.items() if k != "_config"}, "dispatch": []}
        if r["error"] is None and r["sizes"] and c["graph_mode"] != "NONE":
            m = manager(ns, c, r)
            q = 1 + c.get("spec_tokens", 0)
            probes = set()
            for s in r["sizes"][:14] + r["sizes"][-14:]:
                probes.update({s - 1, s, s + 1})
            probes.update({1, 2, q, 2 * q, c["max_num_seqs"], r["max"] + 1})
            for n in sorted(p for p in probes if p >= 1):
                for kind in ("uniform", "mixed"):
                    if kind == "uniform":
                        if n % q:
                            continue
                        reqs, uni, mql = n // q, q, q
                    else:
                        reqs, uni, mql = min(n, c["max_num_seqs"]), None, None
                    d = m.dispatch(reqs, n, uni, num_active_loras=0, max_query_len=mql if c.get("varlen") else None)
                    row["dispatch"].append({"reqs": reqs, "tokens": n, "uniform": uni, "got": desc_json(d)})
        out.append(row)
    return out


# Data-parallel synchronisation. The one replacement is the all-reduce: a transport (FID-1). With
# every rank's inputs known, the sum of the per-rank tensors is what the collective returns, so the
# harness builds the global tensor from the same six assignments the function makes and hands it
# back. Everything the function decides afterwards is vLLM's own text.
DP_CASES = [
    dict(name="uniform-decode-equal", spec_tokens=0, mode="FULL_AND_PIECEWISE", seqs=256, mnbt=8192,
         ranks=[dict(reqs=8, tokens=8, mql=1, uniform=1), dict(reqs=8, tokens=8, mql=1, uniform=1)]),
    dict(name="uniform-decode-unequal", spec_tokens=0, mode="FULL_AND_PIECEWISE", seqs=256, mnbt=8192,
         ranks=[dict(reqs=3, tokens=3, mql=1, uniform=1), dict(reqs=20, tokens=20, mql=1, uniform=1), dict(reqs=9, tokens=9, mql=1, uniform=1)]),
    dict(name="mixed-with-prefill", spec_tokens=0, mode="FULL_AND_PIECEWISE", seqs=256, mnbt=8192,
         ranks=[dict(reqs=2, tokens=300, mql=None, uniform=None), dict(reqs=5, tokens=5, mql=1, uniform=1)]),
    dict(name="one-rank-over-ceiling", spec_tokens=0, mode="FULL_AND_PIECEWISE", seqs=256, mnbt=8192,
         ranks=[dict(reqs=2, tokens=2000, mql=None, uniform=None), dict(reqs=5, tokens=5, mql=1, uniform=1)]),
    dict(name="decode-only-mode-mixed-batch", spec_tokens=0, mode="FULL_DECODE_ONLY", seqs=128, mnbt=4096,
         ranks=[dict(reqs=2, tokens=60, mql=None, uniform=None), dict(reqs=4, tokens=4, mql=1, uniform=1)]),
    dict(name="spec-uniform", spec_tokens=3, mode="FULL_AND_PIECEWISE", seqs=64, mnbt=8192,
         ranks=[dict(reqs=3, tokens=12, mql=4, uniform=4), dict(reqs=10, tokens=40, mql=4, uniform=4)]),
    dict(name="spec-ranks-disagree-on-uniform", spec_tokens=3, mode="FULL_AND_PIECEWISE", seqs=64, mnbt=8192,
         ranks=[dict(reqs=3, tokens=12, mql=4, uniform=4), dict(reqs=6, tokens=30, mql=None, uniform=None)]),
    dict(name="idle-rank-runs-dummy", spec_tokens=0, mode="FULL_AND_PIECEWISE", seqs=256, mnbt=8192,
         ranks=[dict(reqs=0, tokens=0, mql=None, uniform=None, dummy=True), dict(reqs=12, tokens=12, mql=1, uniform=1)]),
    dict(name="idle-rank-runs-dummy-spec", spec_tokens=3, mode="FULL_AND_PIECEWISE", seqs=64, mnbt=8192,
         ranks=[dict(reqs=0, tokens=0, mql=None, uniform=None, dummy=True), dict(reqs=7, tokens=28, mql=4, uniform=4)]),
    dict(name="all-idle", spec_tokens=0, mode="FULL_AND_PIECEWISE", seqs=256, mnbt=8192,
         ranks=[dict(reqs=0, tokens=0, mql=None, uniform=None), dict(reqs=0, tokens=0, mql=None, uniform=None)]),
    dict(name="piecewise-only", spec_tokens=0, mode="PIECEWISE", seqs=256, mnbt=8192,
         ranks=[dict(reqs=4, tokens=70, mql=None, uniform=None), dict(reqs=9, tokens=9, mql=1, uniform=1)]),
    dict(name="none", spec_tokens=0, mode="NONE", seqs=256, mnbt=8192,
         ranks=[dict(reqs=4, tokens=70, mql=None, uniform=None), dict(reqs=9, tokens=9, mql=1, uniform=1)]),
    dict(name="full-mode-decodes", spec_tokens=0, mode="FULL", seqs=128, mnbt=4096,
         ranks=[dict(reqs=3, tokens=3, mql=1, uniform=1), dict(reqs=20, tokens=20, mql=1, uniform=1)]),
    dict(name="full-mode-mixed-batch-pads-to-the-request-bound", spec_tokens=0, mode="FULL", seqs=16, mnbt=4096,
         ranks=[dict(reqs=2, tokens=300, mql=None, uniform=None), dict(reqs=9, tokens=9, mql=1, uniform=1)]),
    dict(name="varlen-ranks-differ-in-query-bound", spec_tokens=3, mode="FULL_AND_PIECEWISE", varlen=True, seqs=64, mnbt=8192,
         ranks=[dict(reqs=3, tokens=15, mql=5, uniform=None), dict(reqs=8, tokens=16, mql=2, uniform=None)]),
    dict(name="varlen-ranks-within-the-graph-bound", spec_tokens=3, mode="FULL_AND_PIECEWISE", varlen=True, seqs=64, mnbt=8192,
         ranks=[dict(reqs=3, tokens=9, mql=4, uniform=None), dict(reqs=8, tokens=16, mql=2, uniform=None)]),
]


def dp_cases(ns):
    torch = ns["torch"]
    out = []
    for c in DP_CASES:
        base = dict(mode=c["mode"], graph_mode=c["mode"], max_num_seqs=c["seqs"], max_num_batched_tokens=c["mnbt"],
                    spec_tokens=c["spec_tokens"], varlen=c.get("varlen", False))
        r = set_cudagraph_sizes(ns, base)
        m = manager(ns, base, r) if (r["sizes"] and c["mode"] != "NONE") else None
        n = len(c["ranks"])
        dql = 1 + c["spec_tokens"]
        # A rank with no work runs the dummy batch: one uniform decode of decode_query_len tokens
        # (execute_dummy_batch, gpu_worker.py:1431-1437; _dummy_run with uniform_decode).
        c = dict(c, ranks=[dict(reqs=1, tokens=dql, mql=dql, uniform=dql) if k.get("dummy") else k for k in c["ranks"]])
        results = []
        # Build the global tensor once, from each rank's own descriptor as the function would.
        descs = []
        for k in c["ranks"]:
            if m is None:
                d = ns["BatchExecutionDescriptor"](cg_mode=ns["CUDAGraphMode"].NONE, num_tokens=k["tokens"], num_reqs=k["reqs"])
            else:
                d = m.dispatch(k["reqs"], k["tokens"], k["uniform"], num_active_loras=0, max_query_len=k["mql"])
            descs.append(d)
        # The function's own seven rows (vllm/v1/worker/gpu/dp_utils.py:68-75@4ba787ec); no rank
        # here allows skipping the drafts (allow_skip_drafts, its default False).
        g = torch.zeros(7, n, dtype=torch.int32)
        for i, k in enumerate(c["ranks"]):
            g[0][i] = k["tokens"]
            g[1][i] = descs[i].cg_mode.value
            g[2][i] = k["uniform"] or 0
            g[3][i] = k["mql"] or -1
            g[4][i] = 0
            g[5][i] = k["reqs"]
            g[6][i] = 0
        # The collective is the DP group's CPU all-reduce (dp_utils.py:78), which returns the
        # tensor every rank would hold.
        ns["get_dp_group"] = lambda _g=g: types.SimpleNamespace(cpu_all_reduce_=lambda t: t.copy_(_g))
        ns["sync_cudagraph_and_dp_padding"].__globals__["get_dp_group"] = ns["get_dp_group"]
        for i, k in enumerate(c["ranks"]):
            if m is None and any(d.cg_mode.value for d in descs):
                continue
            desc, sync = ns["sync_cudagraph_and_dp_padding"](
                m, descs[i], k["tokens"], k["reqs"], k["uniform"], n, i, max_query_len=k["mql"])
            results.append({"rank": i, "mode": desc.cg_mode.name, "tokens": desc.num_tokens, "reqs": desc.num_reqs,
                            "sync": None if sync is None else {"eager": sync.eager, "reqs": sync.num_reqs,
                                                                "across": [int(x) for x in sync.num_tokens_across_dp]}})
        out.append({"case": c, "decode_query_len": dql, "results": results})
    return out


# Engram host tables. EngramConfig's resolution and checks, and the shard an EngramTable holds, are
# run as written. The engine's `EngramTable.__init__` cannot run (it needs a GPU), so the rows a
# shard holds are computed in core/lower from the head sizes and the shard it is given, and tested
# there against the source's formulas, not against an oracle.
ENGRAM_CASES = [
    dict(stated=None, cpu_offload=True, use_thp=False, dp=1, elastic=False),
    dict(stated=None, cpu_offload=True, use_thp=False, dp=2, elastic=False),
    dict(stated=None, cpu_offload=True, use_thp=False, dp=4, elastic=True),
    dict(stated=None, cpu_offload=True, use_thp=True, dp=2, elastic=False),
    dict(stated=None, cpu_offload=False, use_thp=False, dp=2, elastic=False),
    dict(stated=True, cpu_offload=True, use_thp=False, dp=2, elastic=False),
    dict(stated=True, cpu_offload=True, use_thp=False, dp=1, elastic=False),
    dict(stated=True, cpu_offload=False, use_thp=False, dp=2, elastic=False),
    dict(stated=True, cpu_offload=True, use_thp=False, dp=2, elastic=True),
    dict(stated=True, cpu_offload=True, use_thp=True, dp=2, elastic=False),
    dict(stated=False, cpu_offload=True, use_thp=False, dp=2, elastic=False),
    dict(stated=False, cpu_offload=False, use_thp=False, dp=1, elastic=False),
    dict(stated=None, cpu_offload=False, use_thp=True, dp=2, elastic=False),
    dict(stated=False, cpu_offload=True, use_thp=True, dp=2, elastic=False),
    dict(stated=True, cpu_offload=False, use_thp=True, dp=2, elastic=False),
    dict(stated=None, cpu_offload=True, use_thp=True, dp=1, elastic=False),
]
SHARD_CASES = [dict(tp=tp, tp_rank=r, edp=edp, dp_rank=d, shared=sh)
               for tp in (1, 4, 8) for edp in (1, 2, 4) for sh in (False, True)
               for r in sorted({0, tp - 1}) for d in sorted({0, edp - 1})]


def engram_cases(ns):
    out = {"resolve": [], "shard": [], "parallel_size": []}
    for c in ENGRAM_CASES:
        cfg = types.SimpleNamespace(**dict(ENGRAM_DEFAULTS, dp_shared_memory=c["stated"],
                                           cpu_offload=c["cpu_offload"], use_thp=c["use_thp"],
                                           embedding_across_dp=False))
        pc = types.SimpleNamespace(data_parallel_size=c["dp"], enable_elastic_ep=c["elastic"], tensor_parallel_size=8,
                                   pipeline_parallel_size=1)
        row = {"case": c}
        try:
            # The config's own validator runs on the stated values, when the config is built; the
            # parallel checks run once the parallel config is known.
            ns["engram__validate_shared_memory"](cfg)
            ns["engram_resolve_dp_shared_memory"](cfg, pc)
            row["resolved"] = bool(cfg.dp_shared_memory)
            ns["engram_verify_parallel_config"](cfg, pc)
            row["error"] = None
        except ValueError as e:
            row["resolved"] = bool(cfg.dp_shared_memory)
            row["error"] = str(e)
        out["resolve"].append(row)
    for c in SHARD_CASES:
        ns["_cur"] = c
        self_ = types.SimpleNamespace(dp_size=1 if c["shared"] else c["edp"], tp_size=c["tp"])
        out["shard"].append({"case": c, "got": list(ns["_get_shard_info"](self_))})
    for tp, dp, across in itertools.product((1, 4, 8), (1, 2, 4), (False, True)):
        cfg = types.SimpleNamespace(embedding_across_dp=across)
        pc = types.SimpleNamespace(tensor_parallel_size=tp, data_parallel_size=dp)
        out["parallel_size"].append({"tp": tp, "dp": dp, "across": across, "got": ns["engram_get_parallel_size"](cfg, pc)})
    return out


# The drafter pass of a parallel-block drafter (DFlash): the draft query rows are dispatched on the
# drafter's own manager, through the target's agreement rebuilt by _build_uniform_batch_dp_sync and
# dispatch_cg_and_sync_dp, both run as written. The branch that stores context rows eagerly sits
# in a method that needs a GPU; its inputs are recorded here (the descriptor and the rows the
# captured graph stores) and the rule over them is stated in core/lower and its test.
DRAFTER_CASES = [
    dict(name="one-rank", steps=3, reqs=3, target=12, sync=None),
    dict(name="one-rank-padded", steps=5, reqs=9, target=58, sync=None),
    dict(name="group-agreed-graph", steps=3, reqs=3, target=12, sync=dict(reqs=40, eager=False)),
    dict(name="group-agreed-eager", steps=3, reqs=3, target=12, sync=dict(reqs=40, eager=True)),
    dict(name="group-agreed-eager-narrow", steps=3, reqs=3, target=12, sync=dict(reqs=3, eager=True)),
    dict(name="group-agreed-graph-wide", steps=5, reqs=9, target=58, sync=dict(reqs=33, eager=False)),
]


def drafter_cases(ns):
    torch = ns["torch"]
    out = []
    for c in DRAFTER_CASES:
        base = dict(mode="FULL_DECODE_ONLY", graph_mode="FULL_DECODE_ONLY", max_num_seqs=64, max_num_batched_tokens=8192,
                    spec_tokens=c["steps"])
        r = set_cudagraph_sizes(ns, base)
        m = manager(ns, base, r)
        nq = 1 + c["steps"]
        if c["sync"] is None:
            desc, _ = ns["dispatch_cg_and_sync_dp"](m, c["reqs"], c["reqs"] * nq, nq, dp_size=1, dp_rank=0)
        else:
            target = ns["DPSyncState"](
                num_tokens_across_dp=torch.tensor([c["target"], c["target"]], dtype=torch.int32),
                uniform_token_count=None, max_query_len=None, eager=c["sync"]["eager"], num_reqs=c["sync"]["reqs"])
            batch_sync, num_batch_tokens = ns["_build_uniform_batch_dp_sync"](None, target, c["reqs"], nq)
            desc, _ = ns["dispatch_cg_and_sync_dp"](m, c["reqs"], num_batch_tokens, nq, dp_size=2, dp_rank=0,
                                                    dp_sync_state=batch_sync)
        ctx = None
        if desc.cg_mode.name == "FULL":
            s = types.SimpleNamespace(num_speculative_steps=c["steps"], max_num_tokens=8192)
            ctx = ns["_num_graph_context_tokens"](s, desc.num_reqs)
        out.append({"case": c, "desc": desc_json(desc), "graph_context_rows": ctx})
    return out


def dcp_preferences(root):
    """The classes of MODELS_CONFIG_MAP whose verify_and_update_config hook calls set_dcp_defaults,
    with the literal arguments it passes, read by syntax tree from vllm/model_executor/models/config.py.
    A model's preference is whatever its hook passes; the stock one (ag_rs, no replication) applies
    to every model that passes none."""
    tree = parse(root, "vllm/model_executor/models/config.py")
    mapped = {}
    for n in tree.body:
        if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "MODELS_CONFIG_MAP":
            for k, v in zip(n.value.keys, n.value.values):
                mapped[k.value] = v.id
    calls = {}
    for n in tree.body:
        if not isinstance(n, ast.ClassDef):
            continue
        for c in ast.walk(n):
            if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "set_dcp_defaults":
                args = {kw.arg: kw.value.value for kw in c.keywords}
                for i, a in enumerate(c.args):
                    args[["comm_backend", "q_replicate"][i]] = a.value
                calls[n.name] = args
    out = {}
    for arch, cls in sorted(mapped.items()):
        if cls in calls:
            out[arch] = {"comm_backend": calls[cls].get("comm_backend", "ag_rs"),
                         "q_replicate": calls[cls].get("q_replicate", False)}
    return out


def dbo_cases(ns):
    """Dual-batch overlap: whether a step splits, and into how many ubatches."""
    out = {"split": [], "defaults": []}
    for enable, ubatch_size, dec, pre in itertools.product((False, True), (0, 1, 3), (32, 0), (512, 100)):
        cfg = types.SimpleNamespace(enable_dbo=enable, ubatch_size=ubatch_size, dbo_decode_token_threshold=dec,
                                    dbo_prefill_token_threshold=pre)
        use = ns["pc_use_ubatching"](cfg)
        cfg.use_ubatching = use
        row = {"enable_dbo": enable, "ubatch_size": ubatch_size, "decode": dec, "prefill": pre, "use": use,
               "num": ns["pc_num_ubatches"](cfg), "steps": []}
        for tokens, uniform in itertools.product((1, 31, 32, 33, 99, 100, 101, 511, 512, 513), (False, True)):
            row["steps"].append({"tokens": tokens, "uniform": uniform, "split": ns["ub_check_ubatch_thresholds"](cfg, tokens, uniform)})
        out["split"].append(row)
    for stated_b, stated_q, mb, mq in itertools.product((None, "a2a", "ag_rs"), (None, True, False), ("ag_rs", "a2a"), (False, True)):
        cfg = types.SimpleNamespace(dcp_comm_backend=stated_b, dcp_q_replicate=stated_q)
        ns["pc_set_dcp_defaults"](cfg, comm_backend=mb, q_replicate=mq)
        out["defaults"].append({"stated_backend": stated_b, "stated_q": stated_q, "model_backend": mb, "model_q": mq,
                                "backend": cfg.dcp_comm_backend, "q": cfg.dcp_q_replicate})
    return out


def decode_len_cases(ns):
    out = []
    for spec, speculator in itertools.product([None, 0, 1, 3, 7], ["default", "standalone_ar"]):
        sc = None
        if spec is not None:
            slots = ns["slots_" + speculator](types.SimpleNamespace())
            sc = types.SimpleNamespace(num_speculative_tokens=spec, max_num_new_slots_for_drafting=slots)
        cfg = types.SimpleNamespace(speculative_config=sc)
        out.append({"spec": spec, "speculator": speculator, "got": ns["max_decode_query_len"](cfg)})
    return out


def context_cases(ns):
    f = ns["_num_graph_context_tokens"]
    out = []
    for steps, mnt, reqs in itertools.product([1, 3, 5], [64, 8192], [0, 1, 9, 10, 100, 2000]):
        s = types.SimpleNamespace(num_speculative_steps=steps, max_num_tokens=mnt)
        out.append({"steps": steps, "max_num_tokens": mnt, "reqs": reqs, "got": f(s, reqs)})
    return out


# The architectures whose KV pool the fp8 cache dtype sizes, as the KV layers each builds (the
# "kv_layers" schema of oracle/run_scheduler.py, which builds vLLM's own spec classes from it).
# Heads are per tensor-parallel rank: Attention holds max(1, total_num_kv_heads // tp)
# (vllm/model_executor/layers/attention/attention.py), MLA one latent head. A cache stored at fp8
# is uint8 (kv_cache_dtype_str_to_dtype), one byte an element.
KV_BLOCK_SIZES = (16, 32, 64, 128, 256)
KV_DEFAULT_BLOCK = 16


def fp8_arches():
    """name -> (tp values, builder(tp) -> kv_layers). The layer counts and head sizes are the
    catalog's (the models' config.json files), which the Go tests read back through the engine."""
    def kv_heads(total, tp):
        return max(1, total // tp)
    return {
        "gpt-oss-120b": ((1, 2, 4, 8), lambda tp: [
            {"count": 18, "spec": "sliding_window", "sliding_window": 128, "num_kv_heads": kv_heads(8, tp),
             "head_size": 64, "elem_bytes": 1},
            {"count": 18, "spec": "full", "num_kv_heads": kv_heads(8, tp), "head_size": 64, "elem_bytes": 1}]),
        "minimax-m2.5": ((1, 2, 4, 8), lambda tp: [
            {"count": 62, "spec": "full", "num_kv_heads": kv_heads(8, tp), "head_size": 128, "elem_bytes": 1}]),
        # The indexer's keys stay at the indexer's own dtype, bfloat16
        # (vllm/models/minimax_m3/nvidia/model.py:505-509).
        "minimax-m3": ((2, 4, 8), lambda tp: [
            {"count": 60, "spec": "full", "num_kv_heads": kv_heads(4, tp), "head_size": 128, "elem_bytes": 1},
            {"count": 57, "spec": "indexer", "num_kv_heads": 1, "head_size": 128, "elem_bytes": 2}]),
        # DeepseekV3-style MLA: kv_lora_rank 512 + qk_rope_head_dim 64, one latent head, keys only
        # (MLAAttentionSpec, vllm/model_executor/layers/attention/mla_attention.py:1350-1368).
        "kimi-k2.5": ((4, 8), lambda tp: [
            {"count": 61, "spec": "mla", "num_kv_heads": 1, "head_size": 576, "elem_bytes": 1}]),
        # Only Kimi-K3's 24 MLA layers (vllm/models/kimi_k3/nvidia/mla.py:417-433). Its KDA layers
        # build a MambaSpec whose page the engine's hybrid-model config pads
        # (HybridAttentionMambaModelConfig), which needs the checkpoint's config: not built here.
        "kimi-k3 (MLA layers only)": ((8,), lambda tp: [
            {"count": 24, "spec": "mla", "num_kv_heads": 1, "head_size": 576, "elem_bytes": 1}]),
    }


def kv_pool_cases(root):
    """The bytes one block of the KV pool costs, from vLLM's own spec classes and
    _get_kv_cache_bytes_per_block, at a cache stored as fp8.

    Per case the layers' specs are built (run_scheduler.layer_specs), each backend's declared
    kernel block sizes are applied by vLLM's customize_attention_spec
    (vllm/v1/worker/utils.py:476-486), the layers are grouped by get_kv_cache_groups, and the
    bytes per block are taken in both layouts: layer-outermost (each layer's page rounded to
    its own stride alignment, then summed) and block-outermost (the pages summed, rounded once to
    the lcm of the alignments), vLLM's two rules (kv_cache_utils.py:1515-1552).
    "per_layer_equals_once" is whether the two agree. "group_pages" lists each group's layers as
    [layers, page_size_bytes, stride alignment] runs, the inputs of that function."""
    import importlib.util
    from dataclasses import replace
    if root not in sys.path:
        sys.path.append(root)
    import torch  # noqa: F401
    from vllm.config.cache import CacheConfig
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.attention.backends.utils import (_DEFAULT_LAYOUT_PREFERENCE, _layout_from_name,
                                                  get_supported_kv_cache_layouts, resolve_kv_cache_layout)
    from vllm.v1.core.kv_cache_planning import _get_kv_cache_bytes_per_block, get_kv_cache_groups
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.kv_cache_interface import AttentionSpec
    from vllm.v1.worker.utils import customize_attention_spec

    here = os.path.dirname(os.path.abspath(__file__))
    ms = importlib.util.spec_from_file_location("run_scheduler", os.path.join(here, "..", "run_scheduler.py"))
    assert ms is not None and ms.loader is not None
    rs = importlib.util.module_from_spec(ms)
    ms.loader.exec_module(rs)

    def backend(*sizes):
        """A backend that declares these kernel block sizes and customizes nothing: the part of
        the backends' interface customize_attention_spec reads."""
        # get_supported_kernel_block_sizes_for_layers is the base AttentionBackend's, which returns
        # get_supported_kernel_block_sizes (vllm/v1/attention/backend.py:79-87@3b3ffc97).
        return type("DeclaredBackend", (), {
            "customize_spec": classmethod(lambda cls, spec: spec),
            "get_supported_kernel_block_sizes": classmethod(lambda cls, spec=None: list(sizes)),
            "get_supported_kernel_block_sizes_for_layers": classmethod(
                lambda cls, spec, layer_names: cls.get_supported_kernel_block_sizes(spec))})

    variants = [
        ("no kernel block size", None),
        ("MultipleOf(16): FlashAttention, TritonMLA, FlashAttnMLA", backend(MultipleOf(16))),
        ("MultipleOf(64): the sparse MLA kernels off SM100", backend(MultipleOf(64))),
        ("64: FlashMLA", backend(64)),
        ("128: CutlassMLA", backend(128)),
        ("32 or 64: FlashInferMLA", backend(32, 64)),
    ]
    supported = [m.name for m in _DEFAULT_LAYOUT_PREFERENCE]
    from vllm.v1.attention.backends.mla.indexer import DeepseekV4IndexerBackend
    supported_v4 = [m.name for m in get_supported_kv_cache_layouts([DeepseekV4IndexerBackend])]

    def one(name, tp, block, layers, backend_cls, label, v4, indexer_sparse_logits=False, capacity_grid=()):
        cfg = {"block_size": block, "kv_layers": layers}
        # Each layer is a KVCacheLayerConfig (run_scheduler.layer_specs at 3b3ffc97); its spec is the
        # layout these functions price.
        specs = rs.layer_specs(cfg)
        if indexer_sparse_logits:
            # vllm/models/deepseek_v41/attention.py:1231-1236: the indexer's key cache, with
            # indexer_sparse_logits on (vllm/config/attention.py:89, default off).
            for k, lc in specs.items():
                if lc.spec.head_size == 132:
                    specs[k] = replace(lc, spec=replace(lc.spec, block_stride_alignment=math.lcm(512, lc.spec.alignment)))
        elif backend_cls is not None:
            # vllm/v1/worker/utils.py:486-496@3b3ffc97 takes the layer's name.
            for k, lc in specs.items():
                if isinstance(lc.spec, AttentionSpec):
                    specs[k] = replace(lc, spec=customize_attention_spec(backend_cls, lc.spec, k))
        cc = CacheConfig(block_size=block, cache_dtype="fp8")
        vc = types.SimpleNamespace(
            cache_config=cc, kv_transfer_config=None, speculative_config=None,
            scheduler_config=types.SimpleNamespace(disable_hybrid_kv_cache_manager=False),
            attention_config=types.SimpleNamespace(hisparse_config=None),
            model_config=types.SimpleNamespace(max_model_len=4096),
            parallel_config=types.SimpleNamespace(decode_context_parallel_size=1, tensor_parallel_size=tp),
            num_prefill_lookahead_tokens=0)
        layout = resolve_kv_cache_layout(vc, [supported_v4 if v4 else supported], specs.values())
        groups = get_kv_cache_groups(vc, specs)
        lbnhc = _get_kv_cache_bytes_per_block(groups, _layout_from_name("LBNHC"))
        blhnc = _get_kv_cache_bytes_per_block(groups, _layout_from_name("BLHNC"))
        runs = []
        for r, run in enumerate(layers):
            sp = specs[f"run{r}.layer0"].spec
            runs.append(dict(run, page_size_bytes=sp.page_size_bytes, stride_alignment=sp.get_block_stride_alignment()))
        pages = []
        for g in groups:
            rle = []
            for layer in g.layer_names:
                sp = g.kv_cache_specs[layer]
                key = [sp.page_size_bytes, sp.get_block_stride_alignment()]
                if rle and rle[-1][1:] == key:
                    rle[-1][0] += 1
                else:
                    rle.append([1] + key)
            pages.append(rle)
        case = {"model": name, "tp": tp, "block_size": block, "backend": label, "runs": runs,
                "layout": layout.name, "groups": [len(g.layer_names) for g in groups], "group_pages": pages,
                "bytes_per_block": {"LBNHC": lbnhc, "BLHNC": blhnc}, "per_layer_equals_once": lbnhc == blhnc}
        if capacity_grid:
            case["capacity"] = [capacity(vc, specs, tp, block, v4, mml, inflight, extra, nblocks, layout)
                                for mml, inflight, extra, nblocks in capacity_grid]
        return case

    def capacity(vc, specs, tp, block, v4, mml, inflight, extra, nblocks, layout):
        """The size the engine core logs at start-up, from vLLM's own get_kv_cache_capacity
        (kv_cache_planning.py:1120-1128) over the groups get_kv_cache_configs forms: every
        sliding-window spec tagged with extra_retained_tokens = num_prefill_lookahead_tokens - 1
        (:1636-1641), a pool of nblocks blocks, max_in_flight_tokens as the config states it."""
        from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity
        from vllm.v1.kv_cache_interface import KVCacheConfig
        # The sliding-window managers tagged as get_global_kv_cache_groups tags them
        # (vllm/v1/core/kv_cache_planning.py:1551-1562@3b3ffc97).
        tagged = {k: (replace(lc, manager_config=lc.manager_config.replace_params(extra_retained_tokens=extra))
                      if isinstance(lc.manager_config.params, SlidingWindowManager.Params) else lc)
                  for k, lc in specs.items()}
        cv = types.SimpleNamespace(**vars(vc))
        cv.model_config = types.SimpleNamespace(max_model_len=mml)
        cv.max_in_flight_tokens = inflight
        cv.num_prefill_lookahead_tokens = extra + 1
        groups = get_kv_cache_groups(cv, tagged)
        cfg = KVCacheConfig(num_blocks=nblocks, kv_cache_tensors=[], kv_cache_groups=groups)
        tokens, conc = get_kv_cache_capacity(cv, cfg)
        return {"max_model_len": mml, "max_in_flight_tokens": inflight, "extra_retained_tokens": extra,
                "num_blocks": nblocks, "tokens": tokens, "max_concurrency": conc}

    out = []
    for name, (tps, build) in fp8_arches().items():
        for tp in tps:
            for block in KV_BLOCK_SIZES:
                for label, be in variants:
                    out.append(one(name, tp, block, build(tp), be, label, False))
    # DeepSeek V4 and V4.1: the layers the dashboard's deployments register (the pool scenarios
    # are those specs, with cache_dtype fp8 resolved to fp8_ds_mla by the model's own hook).
    for name, scenario in (("deepseek-v4-pro", "dashboard-deepseek-v4-pro-pool.json"),
                           ("deepseek-v4.1-flash", "dashboard-deepseek-v4.1-flash-pool.json")):
        with open(os.path.join(here, "..", "scenarios", scenario), encoding="utf-8") as f:
            sc = json.load(f)["config"]
        layers = sc["kv_layers"]
        out.append(one(name, 8, sc["block_size"], layers, None, "no kernel block size", True,
                       capacity_grid=CAPACITY_GRID))
        if any(r.get("head_size") == 132 for r in layers):
            out.append(one(name, 8, sc["block_size"], layers, None, "indexer_sparse_logits on", True,
                           indexer_sparse_logits=True))
    return out


# (max_model_len, max_in_flight_tokens, extra_retained_tokens, num_blocks): the lengths the dashboard's
# deployments serve, a synchronous and an asynchronous batch queue at its token budgets, with and
# without a multi-token drafter's retained tokens, over pools of several sizes.
CAPACITY_GRID = tuple((mml, inflight, extra, nblocks)
                      for mml in (2304, 9472)
                      for inflight in (512, 1024, 8192, 32768)
                      for extra in (0, 2)
                      for nblocks in (4096, 17475))

MOE_EXPERTS = (72, 128, 256, 384, 512)
MOE_BACKENDS = ("allgather_reducescatter", "deepep_low_latency", "deepep_high_throughput", "flashinfer_nvlink_one_sided")


def moe_parallel_cases(root, ns):
    """How a MoE layer splits across ranks: vLLM's own FusedMoEParallelConfig.make
    (vllm/model_executor/layers/fused_moe/config.py:1108-1236), its use_all2all_kernels
    (:1025-1029), ParallelConfig.use_sequence_parallel_moe (vllm/config/parallel.py:765-782) and
    determine_expert_map (expert_map_manager.py:22-98), run for every rank of each tp x pcp x dp
    layout, with expert parallelism on and off.

    A case reports what every rank agrees on (the expert-parallel width, whether experts are
    sharded by expert, whether the MoE input is sequence-parallel, whether all2all kernels are
    built) and, for each expert count, the most and the fewest experts any rank holds. The three
    group lookups make() asks (the data-parallel and prefill-context-parallel ranks, the
    tensor-parallel rank) are answered from the rank being run."""
    fm = types.SimpleNamespace()
    mns = ns_base()
    mns.update(torch=ns["torch"], ParallelConfig=object, ExpertPlacementStrategy=str)
    cfgtree = parse(root, "vllm/model_executor/layers/fused_moe/config.py")
    run(pick(cfgtree, "FusedMoEParallelConfig"), mns, "fused_moe/config.py")
    emm = parse(root, "vllm/model_executor/layers/fused_moe/expert_map_manager.py")
    run(pick(emm, "determine_expert_map"), mns, "fused_moe/expert_map_manager.py")
    pc = parse(root, "vllm/config/parallel.py")
    fn = method(pc, "ParallelConfig", "use_sequence_parallel_moe")[0]
    fn.decorator_list = []
    run([fn], mns, "vllm/config/parallel.py")
    mns["get_tensor_model_parallel_rank"] = lambda: fm.tp_rank
    mns["get_dp_group"] = lambda: types.SimpleNamespace(rank_in_group=fm.dp_rank)
    mns["get_pcp_group"] = lambda: types.SimpleNamespace(rank_in_group=fm.pcp_rank)
    out = []
    for tp, dp, pcp, ep, backend in itertools.product((1, 2, 4, 8), (1, 2, 3, 4, 8, 9), (1, 2), (False, True), MOE_BACKENDS):
        # mori_ep_v2: ParallelConfig's default None (vllm/config/parallel.py:372@3b3ffc97), which make reads
        # as bool (fused_moe/config.py:1301@3b3ffc97); only resolve_mori_all2all sets it, for the mori backend.
        cfg = types.SimpleNamespace(enable_expert_parallel=ep, all2all_backend=backend, enable_eplb=False,
                                    tensor_parallel_size=tp, data_parallel_size=dp, prefill_context_parallel_size=pcp,
                                    mori_ep_v2=None)
        sp = mns["use_sequence_parallel_moe"](cfg)
        seen = set()
        counts = {e: [] for e in MOE_EXPERTS}
        for dp_rank, pcp_rank, tp_rank in itertools.product(range(dp), range(pcp), range(tp)):
            fm.dp_rank, fm.pcp_rank, fm.tp_rank = dp_rank, pcp_rank, tp_rank
            c = mns["FusedMoEParallelConfig"].make(tp, pcp, dp, tp if sp else 1, cfg)
            seen.add((c.ep_size, c.use_ep, c.tp_size, c.is_sequence_parallel, c.use_all2all_kernels))
            for e in MOE_EXPERTS:
                counts[e].append(mns["determine_expert_map"](c.ep_size, c.ep_rank, e)[0])
        assert len(seen) == 1, seen
        ep_size, use_ep, tp_size, is_sp, a2a = seen.pop()
        out.append({"tp": tp, "dp": dp, "pcp": pcp, "enable_expert_parallel": ep, "all2all_backend": backend,
                    "ep_size": ep_size, "use_ep": use_ep, "moe_tp_size": tp_size, "sequence_parallel_moe": is_sp,
                    "use_all2all_kernels": a2a,
                    "experts_most": {str(e): max(v) for e, v in counts.items()},
                    "experts_fewest": {str(e): min(v) for e, v in counts.items()}})
    return out


def build(root):
    # Before the other cases: set_cudagraph_sizes installs a stand-in `vllm` module, and these import the real one.
    kv_pool = kv_pool_cases(root)
    ns = load(root)
    return {
        "dcp_preferences": dcp_preferences(root),
        "commit": COMMIT,
        "breakable": sorted(ns["DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES"]),
        "capture": cases(ns),
        "max_decode_query_len": decode_len_cases(ns),
        "graph_context_tokens": context_cases(ns),
        "dp_sync": dp_cases(ns),
        "drafter": drafter_cases(ns),
        "engram": engram_cases(ns),
        "dbo": dbo_cases(ns),
        "kv_pool": kv_pool,
        "moe_parallel": moe_parallel_cases(root, ns),
    }


def main(argv):
    if len(argv) < 3 or argv[2] not in ("print", "check"):
        raise SystemExit(__doc__)
    out = json.dumps(build(argv[1]), indent=1, sort_keys=True) + "\n"
    if argv[2] == "print":
        sys.stdout.write(out)
        return
    with open(argv[3], encoding="utf-8") as f:
        if f.read() != out:
            raise SystemExit(f"{argv[3]} is not what vLLM at {COMMIT} gives; regenerate it with `print`")
    print("ok:", argv[3])


if __name__ == "__main__":
    main(sys.argv)
