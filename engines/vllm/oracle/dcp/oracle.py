# Original to blis-vllm.
"""Decode context parallelism's start-up resolution: vLLM's own code, run unmodified.

What an engine does with a stated decode-context-parallel (DCP) width before its scheduler runs:

  1. which combine backend and whether the query projection is replicated: a model's
     configuration hook runs first and may call ParallelConfig.set_dcp_defaults with its own
     choices (GlmMoeDsaForCausalLM: a2a with a replicated query; MistralLarge4ForCausalLM: a2a
     when prefill context parallelism is off, through the Pixtral wrapper too), then
     VllmConfig.__post_init__ calls set_dcp_defaults() with the stock ones (ag_rs, no
     replication); a stated value is never replaced (vllm/config/vllm.py:1721-1728@3b3ffc97,
     vllm/model_executor/models/config.py, vllm/config/parallel.py:817-830@3b3ffc97);
  2. the interleave: the stated size, else 1, except that with a NIXL pull connector on a
     KV-transfer instance and the size unstated the engine core sets it to the smallest KV cache
     group's block size, and the deprecated dcp_kv_cache_interleave_size above 1 overrides it on
     that same path (VllmConfig.adjust_dcp_kv_cache_interleave_size, vllm/config/vllm.py:3777-3840@3b3ffc97);
     then the interleave must be no larger than the block and divide it
     (VllmConfig.validate_block_size, :3842-3871@3b3ffc97), with or without a connector;

The functions are plain Python over small objects, but their modules import torch and CUDA wheels.
This script parses each module with `ast`, takes the named definitions out as written, and runs
them in a namespace that holds only what they read. Nothing is rewritten (FID-8). What stands in
for something is listed in oracle/dcp/replacements.json (FID-1). It never imports vLLM, so it runs
anywhere Python does.

  3. the refusals a DCP width meets before any scheduling: the NVFP4 latent cache
     (validate_nvfp4_kv_cache_with_mla, vllm/config/vllm.py:3874-3890@3b3ffc97, which refuses no DCP
     width at the pin: b26e084013 "[Attention][DCP] Sparse MLA DCP: CuTe DSL A2A reduce and DCP ShardQ
     (Kimi K3.1 6/6) (#66027)" removed the nvfp4_ds_mla refusal) and, for a model that is not MLA,
     the head-count rules of ModelConfig.verify_with_parallel_config (vllm/config/model.py:1680-1790@3b3ffc97),
     without prefill context parallelism and for a model that does not declare
     supports_multi_kv_head_dcp (no model at the pin does).

Two completeness checks keep the table honest as the source moves: every class in
vllm/model_executor/models/config.py that names set_dcp_defaults must be one this script runs, and
the engine-args conversion of the interleave (vllm/engine/arg_utils.py) must still read as the
cases assume.

Usage:
    python -I oracle/dcp/oracle.py <vllm source root> print          the cases and vLLM's answers, as JSON
    python -I oracle/dcp/oracle.py <vllm source root> check <file>   fail unless <file> is what print gives

<vllm source root> is a directory holding vllm/ at commit 3b3ffc977c2acdaebfd3b02ac61ad88584266408.
"""
import __future__
import ast
import itertools
import json
import math
import os
import sys
import types
import typing

COMMIT = "3b3ffc977c2acdaebfd3b02ac61ad88584266408"
PARALLEL = "vllm/config/parallel.py"
VLLM = "vllm/config/vllm.py"
MODEL = "vllm/config/model.py"
KV_TRANSFER = "vllm/config/kv_transfer.py"
MODELS_CONFIG = "vllm/model_executor/models/config.py"
ARG_UTILS = "vllm/engine/arg_utils.py"

# The classes of MODELS_CONFIG that call set_dcp_defaults, directly or through another hook. A class
# that appears in the source and not here fails the run, so a new model default cannot be missed.
DCP_HOOKS = ("GlmMoeDsaForCausalLM", "MistralLarge4ForCausalLM", "PixtralForConditionalGenerationConfig")


def parse(root, rel):
    with open(os.path.join(root, rel), encoding="utf-8") as f:
        return ast.parse(f.read(), rel)


def source(root, rel):
    with open(os.path.join(root, rel), encoding="utf-8") as f:
        return f.read()


def pick(tree, *names):
    """The top-level definitions called names, in file order, as written."""
    out = [n for n in tree.body if getattr(n, "name", None) in names]
    got = {n.name for n in out}
    if got != set(names):
        raise SystemExit(f"definitions not found: {sorted(set(names) - got)}")
    return out


def assignment(tree, name):
    """The top-level `name = <value>` (or `name: T = <value>`), as written."""
    out = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == name for t in n.targets):
            out.append(n)
        elif isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == name:
            out.append(n)
    if len(out) != 1:
        raise SystemExit(f"assignment not found: {name}")
    return out[0]


def methods(tree, cls, *names):
    """The methods of top-level class `cls` called names, as written, decorators and all."""
    (node,) = pick(tree, cls)
    out = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    got = {n.name for n in out}
    if got != set(names):
        raise SystemExit(f"{cls} methods not found: {sorted(set(names) - got)}")
    return out


def run(nodes, ns, rel):
    mod = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    # Annotations are not evaluated (as under `from __future__ import annotations`): the signatures
    # name vLLM types this namespace does not hold, and no decision reads an annotation.
    exec(compile(mod, rel, "exec", flags=__future__.annotations.compiler_flag), ns)


def holder(name, fns):
    """A class of the given name holding exactly the extracted methods."""
    return ast.ClassDef(name=name, bases=[], keywords=[], body=list(fns), decorator_list=[])


class Logger:
    """vllm.logger's logger: a message goes nowhere. No decision reads a log call."""

    def __getattr__(self, _):
        return lambda *a, **k: None


def hook_map(tree):
    """MODELS_CONFIG_MAP as the source writes it: architecture name -> hook class name."""
    node = assignment(tree, "MODELS_CONFIG_MAP")
    out = {}
    for k, v in zip(node.value.keys, node.value.values):
        out[k.value] = v.id
    return out


def dcp_hook_classes(tree):
    """Every class of the models' configuration module that sets DCP defaults: one whose source
    names set_dcp_defaults, and, until nothing more is found, one whose source names such a class
    (a wrapper that calls another model's hook, or a subclass of one)."""
    classes = {n.name: ast.unparse(n) for n in tree.body if isinstance(n, ast.ClassDef)}
    found = {n for n, src in classes.items() if "set_dcp_defaults" in src}
    while True:
        more = {n for n, src in classes.items() if n not in found and any(f in src for f in found)}
        if not more:
            return sorted(found)
        found |= more


def load(root):
    ns = {"__builtins__": __builtins__, "math": math, "Literal": typing.Literal, "get_args": typing.get_args,
          "Any": typing.Any}
    ns["logger"] = Logger()
    # pydantic's model_validator marks a method to run when a config is constructed; the method is called by hand.
    ns["model_validator"] = lambda *a, **k: (lambda f: f)
    cfg = parse(root, MODELS_CONFIG)
    found = dcp_hook_classes(cfg)
    if found != sorted(DCP_HOOKS):
        raise SystemExit(f"the classes of {MODELS_CONFIG} that name set_dcp_defaults are {sorted(found)}; this "
                         f"script runs {sorted(DCP_HOOKS)}: read the new hook and add it")
    # The model hooks and their base, and the stand-in for the platform they ask.
    ns["current_platform"] = types.SimpleNamespace(
        is_rocm=lambda: False, is_cuda=lambda: True, is_device_capability_family=lambda n: False)
    # A hook imports the platform inside its body (GlmMoeDsaForCausalLM), so the module answers too.
    sys.modules["vllm"] = types.ModuleType("vllm")
    sys.modules["vllm.platforms"] = types.SimpleNamespace(current_platform=ns["current_platform"])
    run(pick(cfg, "VerifyAndUpdateConfig", *DCP_HOOKS), ns, MODELS_CONFIG)
    ns["MODELS_CONFIG_MAP"] = hook_map(cfg)
    # ParallelConfig's set_dcp_defaults, on a class that holds nothing else.
    par = parse(root, PARALLEL)
    run([assignment(par, "DCPCommBackend")], ns, PARALLEL)
    run([holder("ParallelConfigDefaults", methods(par, "ParallelConfig", "set_dcp_defaults"))], ns, PARALLEL)
    # The interleave and block-size resolution of VllmConfig, and the KV transfer config it asks.
    kvt = parse(root, KV_TRANSFER)
    run([assignment(kvt, "KVProducer"), assignment(kvt, "KVConsumer"), assignment(kvt, "KVRole")], ns, KV_TRANSFER)
    run([holder("KVTransferConfigHolder", methods(kvt, "KVTransferConfig", "has_connector", "is_kv_transfer_instance"))],
        ns, KV_TRANSFER)
    vc = parse(root, VLLM)
    run([holder("VllmConfigDcp", methods(vc, "VllmConfig", "adjust_dcp_kv_cache_interleave_size",
                                         "validate_block_size", "validate_nvfp4_kv_cache_with_mla"))], ns, VLLM)
    mc = parse(root, MODEL)
    run([holder("ModelConfigDcp", methods(mc, "ModelConfig", "verify_with_parallel_config"))], ns, MODEL)
    # The conversion of a stated interleave the cases assume (vllm/engine/arg_utils.py).
    text = source(root, ARG_UTILS)
    for needle in ("_allow_auto_resolve_cp_interleave_size=(\n                self.cp_kv_cache_interleave_size is None",
                   "else ParallelConfig.cp_kv_cache_interleave_size"):
        if needle not in text:
            raise SystemExit(f"{ARG_UTILS} no longer reads as the cases assume: {needle!r} not found")
    return ns


class Obj(types.SimpleNamespace):
    """A bag of the fields a function reads."""


def with_methods(cls, **fields):
    """An instance of `cls` (an extracted holder) carrying the given fields."""
    obj = cls()
    for k, v in fields.items():
        setattr(obj, k, v)
    return obj


def defaults_cases():
    """The model hooks and set_dcp_defaults: the architectures that have a hook, the ones that do
    not, the wrapper's two text models, each stated backend and query replication, and PCP off/on."""
    archs = [("LlamaForCausalLM", None), ("DeepseekV32ForCausalLM", None), ("GlmMoeDsaForCausalLM", None),
             ("MistralLarge4ForCausalLM", None), ("PixtralForConditionalGeneration", "mistral_large_4"),
             ("PixtralForConditionalGeneration", "pixtral")]
    for (arch, text), backend, qrep, pcp in itertools.product(
            archs, (None, "ag_rs", "a2a"), (None, True, False), (1, 8)):
        yield dict(architecture=arch, text_model_type=text, dcp_comm_backend=backend, dcp_q_replicate=qrep, pcp=pcp)


def defaults_answer(ns, c):
    pc = with_methods(ns["ParallelConfigDefaults"], dcp_comm_backend=c["dcp_comm_backend"],
                      dcp_q_replicate=c["dcp_q_replicate"], prefill_context_parallel_size=c["pcp"])
    text = Obj(model_type=c["text_model_type"], fp8_kv_cache=False)
    cfg = Obj(parallel_config=pc, cache_config=Obj(cache_dtype="auto"),
              attention_config=Obj(sparse_mla_force_mqa=False), model_config=Obj(hf_text_config=text))
    # A hook that is not among DCP_HOOKS neither sets DCP defaults nor calls one that does
    # (dcp_hook_classes), so it leaves both unset and is not run.
    hook = ns["MODELS_CONFIG_MAP"].get(c["architecture"])
    if hook in DCP_HOOKS:
        ns[hook].verify_and_update_config(cfg)
    # VllmConfig.__post_init__ then calls set_dcp_defaults() with the stock defaults (vllm/config/vllm.py:1624).
    pc.set_dcp_defaults()
    return dict(c, backend=pc.dcp_comm_backend, q_replicate=pc.dcp_q_replicate)


def connectors():
    """The kv_transfer configurations the cases run: none, each NIXL connector, a connector that is
    not NIXL, and a MultiConnector with and without a NIXL child. A role of None is a config that
    names a connector and no role (not a KV-transfer instance)."""
    out = [dict(kv_connector=None, kv_role=None, children=[])]
    for name in ("NixlConnector", "NixlPullConnector", "NixlPushConnector", "OffloadingConnector"):
        for role in ("kv_both", "kv_producer", "kv_consumer", None):
            out.append(dict(kv_connector=name, kv_role=role, children=[]))
    for children in (["NixlConnector", "OffloadingConnector"], ["OffloadingConnector"]):
        out.append(dict(kv_connector="MultiConnector", kv_role="kv_both", children=children))
    return out


def interleave_cases():
    for dcp, block, stated, deprecated, conn in itertools.product(
            (1, 2, 8), (16, 64, 128), (None, 1, 3, 4, 48, 64, 128, 256), (1, 4), connectors()):
        yield dict(dcp=dcp, block_size=block, stated_interleave=stated, dcp_kv_cache_interleave_size=deprecated,
                   connector=conn)


def interleave_answer(ns, c):
    # The engine-args conversion (arg_utils.py): a stated size is the size and stops the engine core
    # from resolving it; an unstated one is the field's default and may be resolved.
    stated = c["stated_interleave"]
    pc = Obj(decode_context_parallel_size=c["dcp"],
             cp_kv_cache_interleave_size=1 if stated is None else stated,
             dcp_kv_cache_interleave_size=c["dcp_kv_cache_interleave_size"],
             _allow_auto_resolve_cp_interleave_size=stated is None)
    conn = c["connector"]
    kvt = None
    if conn["kv_connector"] is not None:
        kvt = with_methods(ns["KVTransferConfigHolder"], kv_connector=conn["kv_connector"], kv_role=conn["kv_role"],
                           kv_connector_extra_config={"connectors": [{"kv_connector": n} for n in conn["children"]]})
    vc = with_methods(ns["VllmConfigDcp"], parallel_config=pc, kv_transfer_config=kvt,
                      cache_config=Obj(block_size=c["block_size"], enable_prefix_caching=False),
                      model_config=None, scheduler_config=Obj(disable_chunked_mm_input=False))
    groups = [Obj(block_size=c["block_size"])]
    vc.adjust_dcp_kv_cache_interleave_size(groups)
    refused = None
    try:
        vc.validate_block_size()
    except AssertionError as e:
        refused = str(e)
    return dict(c, interleave=pc.cp_kv_cache_interleave_size, refused=refused)


def refusal_cases():
    for dcp, dtype in itertools.product((1, 2), ("auto", "fp8", "nvfp4_ds_mla")):
        yield dict(kind="nvfp4", dcp=dcp, cache_dtype=dtype)
    # The head-count rules for a model that is not MLA: tensor width over the KV heads.
    for heads, kv, tp, dcp in itertools.product((16, 64), (1, 4, 8), (1, 2, 4, 8, 16, 32), (1, 2, 4, 8)):
        if heads % tp == 0 and tp % dcp == 0:
            yield dict(kind="heads", heads=heads, kv_heads=kv, tp=tp, dcp=dcp)


def refusal_answer(ns, c):
    if c["kind"] == "nvfp4":
        vc = with_methods(ns["VllmConfigDcp"], parallel_config=Obj(decode_context_parallel_size=c["dcp"]),
                          cache_config=Obj(cache_dtype=c["cache_dtype"]), model_config=None)
        try:
            vc.validate_nvfp4_kv_cache_with_mla()
            return dict(c, refused=None)
        except ValueError as e:
            return dict(c, refused=str(e))
    mc = with_methods(ns["ModelConfigDcp"], use_mla=False,
                      model_arch_config=Obj(total_num_attention_heads=c["heads"]),
                      get_total_num_kv_heads=lambda: c["kv_heads"], registry=None, architectures=[],
                      multimodal_config=None, verify_eplb_config=lambda parallel_config: None,
                      # The registry's answer for every model at the pin: none declares
                      # supports_multi_kv_head_dcp (vllm/model_executor/models/registry.py:1063-1065@3b3ffc97;
                      # 4ac1cfd5f7 "[Feature] Let models opt into DCP groups spanning KV heads (#72222)").
                      _model_info=Obj(supports_multi_kv_head_dcp=False))
    # No prefill context parallelism: ParallelConfig's default of 1, which the rules divide by
    # (vllm/config/model.py:1715-1790@3b3ffc97).
    pc = Obj(enable_hc_sp=False, tensor_parallel_size=c["tp"], pipeline_parallel_size=1,
             enable_expert_parallel=False, decode_context_parallel_size=c["dcp"], prefill_context_parallel_size=1,
             world_size_across_dp=c["tp"])
    try:
        mc.verify_with_parallel_config(pc)
        return dict(c, refused=None)
    except ValueError as e:
        return dict(c, refused=str(e))


def answers(root):
    ns = load(root)
    return {
        "commit": COMMIT,
        "defaults": [defaults_answer(ns, c) for c in defaults_cases()],
        "interleave": [interleave_answer(ns, c) for c in interleave_cases()],
        "refusals": [refusal_answer(ns, c) for c in refusal_cases()],
    }


def main(argv):
    if len(argv) < 3 or argv[2] not in ("print", "check") or (argv[2] == "check" and len(argv) != 4):
        raise SystemExit(__doc__)
    text = json.dumps(answers(argv[1]), indent=1, sort_keys=True) + "\n"
    if argv[2] == "print":
        sys.stdout.write(text)
        return
    with open(argv[3], encoding="utf-8") as f:
        if f.read() != text:
            raise SystemExit(f"{argv[3]} is not what vLLM's own DCP resolution answers")
    n = json.loads(text)
    print(f"ok: {len(n['defaults'])} default, {len(n['interleave'])} interleave and {len(n['refusals'])} refusal cases equal")


if __name__ == "__main__":
    main(sys.argv)
