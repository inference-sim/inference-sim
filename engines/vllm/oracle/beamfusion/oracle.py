# Original to blis-vllm.
"""Beam fusion oracle: which of Beam's fused kernels the pinned vLLM runs for a Beam deployment, and
for which step sizes.

vLLM at 3b3ffc977c2acdaebfd3b02ac61ad88584266408 runs Beam through vllm/models/beam/nvidia/. Five of
its decisions change the launches and the traffic the catalog graph states (every line below
@3b3ffc97):

  the residual boundaries   BeamDecoderLayer.__init__ and forward (model.py:80-187): whether the
                            attention and MLP all-reduces run inside the boundary kernel with the
                            post norm, the depth-scaled residual and the next pre-norm
                            (beam_allreduce_norm), as a separate two-shot all-reduce and the Triton
                            boundary (beam_allreduce + beam_norm_residual_norm), or as the module's
                            own all-reduce and the Triton boundary; and whether an NVFP4 TRT-LLM MoE
                            leaves its top-k finalize to that kernel (moe.py:112-132). The workspace
                            is BeamAllReduceWorkspace.create (allreduce.py:20-49), sized in __init__
                            (:51-65), and each boundary call picks its regime
                            (beam_allreduce_norm_residual_norm, :110-154; _cuda_allreduce_norm_residual_norm,
                            :157-205; beam_finalize_allreduce_norm_residual_norm, :208-244).
  the KV insert             BeamAttention.fuse_kv_insert (attention.py:146-150) and forward
                            (:172-231): whether beam_qk_norm_rope writes the KV cache and the attention
                            layer is given no k and v.
  the gate projection       use_merged_qkv_gate (attention.py:35-36) and forward (:175-187): one packed
                            q/k/v/gate GEMM, or the qkv and gate projections apart.
  the logit softcap         BeamForCausalLM.compute_logits (model.py:464-468) and beam_softcap_logits
                            (activation.py:44-59): one launch over the gathered logits, in place.
  the grammar bitmask       StructuredOutputsWorker.apply_grammar_bitmask
                            (vllm/v1/worker/gpu/structured_outputs.py:30-86), which the Beam parser's
                            structural tag makes run on every sampling step: its Triton launch, grid and
                            the bitmask it reads, at each checkpoint's vocabulary and each mask stride.

BeamModel is not torch-compiled, so none of these is an inductor pass: each is Python run at model
build and at each call, and this oracle runs that Python as vLLM wrote it, on a CPU:

  - BeamDecoderLayer.__init__'s body is taken out of model.py with ast and run as written, with the
    sublayer classes it builds (BeamAttention, BeamMLP, BeamSparseMoeBlock) replaced by builders
    that record the reduce_results each is given and return the module the forward needs
    (CONSTRUCTORS below); BeamDecoderLayer.forward, BeamSparseMoeBlock.defer_finalize and forward,
    the FusedMoEConfig deferral methods, make_parallel_config, FusedMoEParallelConfig.make and the
    three boundary functions run unmodified. skip_final_all_reduce is layer.py:259-264, taken out
    with ast and evaluated as written over the reduce_results Beam passes.
  - BeamAllReduceWorkspace.create and __init__ run unmodified over a stand-in torch namespace in
    allreduce.py whose device facts are the case's (REPLACEMENTS); the three ops the boundary
    functions call (torch.ops._C.beam_allreduce_norm, beam_allreduce, and the Triton
    beam_norm_residual_norm) are recorders, so a step's regime is the call vLLM's code makes.
  - Tensors are on the meta device: shapes and dtypes are what the code reads.

What a CPU cannot know is a case input (DEPLOYMENTS): the compute capability, NVLink multicast
(FlashInfer's is_multicast_supported), the model dtype and the experts class the MoE backend
selection resolves (TRT-LLM NVFP4 modular or monolithic, or another). The TP group's ranks agree by
construction (one process stands for all of them).

Usage:
    python3 -I oracle/beamfusion/oracle.py <vllm checkout> json            print the cases (the Go test's input)
    python3 -I oracle/beamfusion/oracle.py <vllm checkout> check <file>    fail unless <file> equals what it prints
Beam's config.json is read from $BLIS_ORACLE_CATALOG/<model>/config.json.
"""
import ast
import inspect
import itertools
import json
import os
import sys
import textwrap
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "blocksize"))

COMMIT = "3b3ffc977c2acdaebfd3b02ac61ad88584266408"
MODEL = "beam-1.0-501b-a23b"
# The target checkpoints whose final_logit_softcapping the softcap rows read.
SOFTCAP_MODELS = ["beam-1.0-501b-a23b", "beam-1.0-501b-a23b-fp8", "beam-1.0-501b-a23b-nvfp4"]
CATALOG = os.environ.get("BLIS_ORACLE_CATALOG", "")

REPLACEMENTS = []
CONSTRUCTORS = []

# The step sizes a boundary is called at: each side of the bounds BeamAllReduceWorkspace.__init__
# derives at 2, 4 and 8 ranks for a 5120-wide hidden state (oneshot_max_tokens 51, 25, 12;
# small_batch_max_tokens 160, 80, 40; separate_norm_min_tokens 2048, 4096, 8192; allreduce.py:58-65@3b3ffc97),
# and the largest step the workspace takes.
TOKENS = [1, 12, 13, 25, 26, 40, 41, 51, 52, 80, 81, 160, 161, 2047, 2048, 4095, 4096, 8191, 8192]

EXPERTS = ("TrtLlmNvFp4ExpertsModular", "TrtLlmNvFp4ExpertsMonolithic", "other")


def deployments():
    """The layouts the boundary decisions read. Beam refuses data parallelism with expert
    parallelism above one TP rank (use_sequence_parallel_moe, model.py:370-376@3b3ffc97), so no case
    states it."""
    out = []
    for cap, tp, dp, ep, multicast, experts in itertools.product(
            (9, 10), (1, 2, 4, 8, 16), (1, 2), (False, True), (False, True), EXPERTS):
        if ep and dp > 1 and tp > 1:
            continue
        out.append(dict(cap=cap, tp=tp, dp=dp, pcp=1, ep=ep, multicast=multicast, experts=experts,
                        dtype="bfloat16", hidden=5120, max_tokens=8192))
    # A part outside both families, a float16 model, prefill-context parallelism under expert
    # parallelism (all-to-all kernels), a larger token budget, and hidden sizes outside the kernel's.
    for extra in (dict(cap=12), dict(dtype="float16"), dict(pcp=2, ep=True), dict(pcp=2),
                  dict(max_tokens=16384), dict(hidden=4096), dict(hidden=9216), dict(hidden=5000)):
        d = dict(cap=10, tp=4, dp=1, pcp=1, ep=False, multicast=True, experts=EXPERTS[0], dtype="bfloat16",
                 hidden=5120, max_tokens=8192)
        d.update(extra)
        out.append(d)
    return out


def config(model, **over):
    with open(os.path.join(CATALOG, model, "config.json")) as f:
        c = json.load(f)
    c.update(over)
    return types.SimpleNamespace(**c)


class Recorder:
    """The calls the boundary code makes, in order."""

    def __init__(self):
        self.events = []

    def add(self, *e):
        self.events.append(e)


def load(vllm_dir):
    import oracle as blocksize  # oracle/blocksize/oracle.py

    v = blocksize.load_vllm(vllm_dir)
    REPLACEMENTS.extend(v.stubs.REPLACEMENTS)
    import torch
    from unittest import mock

    # vllm/_cpu_ops.py registers a fake kernel for each compiled CPU op the build has; imported before
    # the stand-in below it asks the real torch.ops._C (as oracle/musefusion/oracle.py does).
    import vllm._cpu_ops  # noqa: F401

    torch.ops._C = mock.MagicMock(name="torch.ops._C")
    REPLACEMENTS.append(("torch.ops._C", "compiled ops that modules probe when imported; none feeds a decision"))

    rec = Recorder()
    facts = {"cap": 10, "multicast": True}

    class McastGPUBuffer:
        """Stands for FlashInfer's multicast buffer: mapped, with a nonzero multicast pointer."""

        def __init__(self, *a, **k):
            pass

        def get_multicast_ptr(self):
            return 1

        def get_unicast_ptr(self, rank):
            return 1

        def get_buffer_ptrs_dev(self):
            return 1

        def lamport_initialize(self, *a):
            pass

    m = types.ModuleType("flashinfer.comm.mnnvl")
    m.TorchDistBackend = lambda group=None: group
    m.all_ranks_agree = lambda backend, flag: bool(flag)
    m.is_multicast_supported = lambda device: facts["multicast"]
    m.McastGPUBuffer = McastGPUBuffer
    sys.modules["flashinfer.comm.mnnvl"] = m
    REPLACEMENTS.append(("flashinfer.comm.mnnvl", "is_multicast_supported is the case's multicast input; "
                         "all_ranks_agree returns the flag (one process stands for every TP rank, which agree "
                         "by construction); McastGPUBuffer maps nothing and reports a multicast pointer"))

    import vllm.models.beam.nvidia.allreduce as ar
    import vllm.models.beam.nvidia.layernorm as ln
    import vllm.models.beam.nvidia.model as model
    import vllm.models.beam.nvidia.moe as moe
    import vllm.models.beam.nvidia.attention as attn
    import vllm.models.beam.nvidia.activation as act
    from vllm.model_executor.layers.fused_moe import layer as moe_layer
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.experts import trtllm_nvfp4_moe as trt
    from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
    import vllm.model_executor.layers.fused_moe.config as moe_cfg

    class Ops:
        """torch.ops._C as the boundary functions see it: the two Beam CUDA ops, recorded."""

        def beam_allreduce_norm(self, *a):
            # (..., oneshot, small_batch, gemm2_permuted, ...): torch_bindings.cpp:616-624@3b3ffc97.
            rec.add("beam_allreduce_norm", bool(a[19]), bool(a[20]), a[21] is not None)

        def beam_allreduce(self, *a):
            rec.add("beam_allreduce")

    class TorchProxy:
        """allreduce.py's torch, with the device facts a CPU lacks supplied by the case."""

        def __getattr__(self, name):
            return getattr(torch, name)

        ops = types.SimpleNamespace(_C=Ops())
        accelerator = types.SimpleNamespace(current_device_index=lambda: 0, synchronize=lambda: None)
        cuda = types.SimpleNamespace(get_device_capability=lambda device=None: (facts["cap"], 0))

        @staticmethod
        def tensor(data, dtype=None, device=None):
            return torch.tensor(data, dtype=dtype)

    ar.torch = TorchProxy()
    ar.has_flashinfer = lambda: True
    ar.dist = types.SimpleNamespace(get_rank=lambda group: 0, barrier=lambda group=None: None)
    REPLACEMENTS.append(("allreduce.py torch, has_flashinfer, dist",
                         "the device's compute capability is the case's; the Beam ops are built (the release "
                         "builds csrc/beam for 9.0a, 10.0af and 10.3af, CMakeLists.txt:833-840) and recorded; "
                         "FlashInfer is installed (a dependency of the CUDA release); the rank is 0 and the "
                         "barrier returns; a flags tensor is made on the CPU"))

    def norm_residual_norm(x, residual, post_weight, post_eps, next_weight, next_eps, scales, *, launch_pdl=False):
        rec.add("beam_norm_residual_norm")
        return torch.empty_like(x), (torch.empty_like(x) if next_weight is not None else None)

    ln.beam_norm_residual_norm = model.beam_norm_residual_norm = norm_residual_norm
    REPLACEMENTS.append(("layernorm.beam_norm_residual_norm and model.py's import of it",
                         "the Triton boundary kernel: recorded, one launch (layernorm.py:148-191)"))
    rank0 = types.SimpleNamespace(rank_in_group=0, world_size=1)
    moe_cfg.get_dp_group = moe_cfg.get_pcp_group = lambda: rank0
    moe_cfg.get_tensor_model_parallel_rank = lambda: 0
    REPLACEMENTS.append(("fused_moe/config.py get_dp_group, get_pcp_group, get_tensor_model_parallel_rank",
                         "rank 0 of each group; no decision reads the rank"))
    return types.SimpleNamespace(v=v, torch=torch, rec=rec, facts=facts, ar=ar, ln=ln, model=model, moe=moe,
                                 attn=attn, act=act, moe_layer=moe_layer, FusedMoEConfig=FusedMoEConfig, trt=trt,
                                 Unfinalized=UnfinalizedMoEOutput, norm_residual_norm=norm_residual_norm)


def function_body(fn, skip_super=True):
    """fn's body as a code object to exec, as written; super().__init__() is left out (the caller
    initialises the nn.Module)."""
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    body = tree.body[0].body
    if skip_super:
        body = [s for s in body if not (isinstance(s, ast.Expr) and "super()" in ast.unparse(s))]
    mod = ast.Module(body=body, type_ignores=[])
    return compile(mod, inspect.getsourcefile(fn), "exec")


def skip_final_all_reduce_expr(L):
    """layer.py:259-264@3b3ffc97, the assignment taken out of FusedMoEFactory."""
    src = textwrap.dedent(inspect.getsource(L.moe_layer.FusedMoEFactory))
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "skip_final_all_reduce" for t in node.targets):
            return compile(ast.Expression(node.value), "layer.py", "eval")
    raise SystemExit("skip_final_all_reduce is no longer assigned in FusedMoEFactory")


def build_layer(L, cfg, d, layer_id, ws):
    """BeamDecoderLayer for layer_id, its __init__ body run as written."""
    import torch.nn as nn

    torch = L.torch
    M = L.model
    built = {}

    def attention_ctor(config, cache_config, quant_config, prefix="", reduce_results=True, lora_enabled=False):
        built["attn_reduce"] = reduce_results
        return AttnStub(L, reduce_results)

    class MLPBuilt(M.BeamMLP):
        """BeamMLP as built: the reduce_results it is given is recorded; its forward reduces then."""

        def __init__(self, hidden_size, intermediate_size, hidden_act, quant_config=None, prefix="",
                     reduce_results=True):
            nn.Module.__init__(self)
            built["mlp_reduce"] = self.reduce = reduce_results

        def forward(self, x):
            L.rec.add("mlp", "reduce" if self.reduce else "no_reduce")
            return torch.empty_like(x)

    class MoEBuilt(M.BeamSparseMoeBlock):
        """BeamSparseMoeBlock as built: its runner is experts_stub's; defer_finalize and forward are
        vLLM's (moe.py:112-132@3b3ffc97)."""

        def __init__(self, vllm_config, prefix="", reduce_results=True):
            nn.Module.__init__(self)
            built["mlp_reduce"] = reduce_results
            self.experts = experts_stub(L, cfg, d, reduce_results)

    CONSTRUCTORS[:] = ["BeamAttention", "BeamMLP", "BeamSparseMoeBlock"]
    # The sublayers' own __init__ builds parallel linears over a process group; each is replaced by a
    # subclass that records the reduce_results the decoder layer passes. A subclass keeps
    # isinstance(self.mlp, BeamMLP) and isinstance(..., BeamSparseMoeBlock) (model.py:127-135) true
    # exactly where they are in vLLM.
    ns = dict(vars(M))
    ns.update(BeamAttention=attention_ctor, BeamMLP=MLPBuilt, BeamSparseMoeBlock=MoEBuilt)
    code = function_body(M.BeamDecoderLayer.__init__)
    layer = object.__new__(M.BeamDecoderLayer)
    nn.Module.__init__(layer)
    vc = types.SimpleNamespace(model_config=types.SimpleNamespace(hf_config=cfg), cache_config=None,
                               quant_config=None, lora_config=None,
                               parallel_config=types.SimpleNamespace(enable_eplb=False))
    locals_ = dict(self=layer, vllm_config=vc, prefix=f"model.layers.{layer_id}", allreduce_workspace=ws)
    ns_run = ns
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16 if d["dtype"] == "bfloat16" else torch.float16)
    try:
        exec(code, ns_run, locals_)
    finally:
        torch.set_default_dtype(old)
    return layer, built


class AttnStub:
    """BeamAttention as the decoder layer calls it: o_proj all-reduces when it was built to."""

    def __init__(self, L, reduce):
        self.L, self.reduce = L, reduce

    def __call__(self, positions, x):
        self.L.rec.add("attn", "reduce" if self.reduce else "no_reduce")
        return self.L.torch.empty_like(x)


def experts_stub(L, cfg, d, reduce_results):
    """The MoE runner the block holds: its FusedMoEConfig with vLLM's parallel config and deferral
    state, and an experts class of the case's."""
    torch = L.torch
    from vllm.config import ParallelConfig

    pf = ParallelConfig.__dataclass_fields__
    pc = types.SimpleNamespace(enable_expert_parallel=d["ep"], all2all_backend=pf["all2all_backend"].default,
                               enable_eplb=False, mori_ep_v2=pf["mori_ep_v2"].default)
    # FusedMoEFactory passes no tp, dp or pcp size, so make_parallel_config takes the groups' world
    # sizes, and Beam passes no is_sequence_parallel (moe.py:88-110@3b3ffc97, layer.py:57-62@3b3ffc97).
    mpc = L.moe_layer.make_parallel_config(d["tp"], d["dp"], d["pcp"], False, pc)
    mc = object.__new__(L.FusedMoEConfig)
    mc.moe_parallel_config = mpc
    mc.num_experts, mc.experts_per_token = cfg.num_experts, cfg.num_experts_per_tok
    mc.hidden_dim = mc.hidden_dim_unpadded = d["hidden"]
    mc._defer_moe_finalize = False
    mc.defer_moe_finalize_max_num_tokens = -1
    mc.skip_final_all_reduce = eval(skip_final_all_reduce_expr(L),
                                    dict(reduce_results=reduce_results, moe_parallel_config=mpc, zero_expert_type=None))
    cls = getattr(L.trt, d["experts"], None)
    if cls is L.trt.TrtLlmNvFp4ExpertsModular:
        # TrtLlmNvFp4ExpertsModular.__init__ (trtllm_nvfp4_moe.py:318-326@3b3ffc97), built with the layer:
        # its own chunk caps the deferral.
        base = types.SimpleNamespace(topk=cfg.num_experts_per_tok, moe_config=mc)
        mc.limit_deferred_moe_finalize(L.trt.TrtLlmNvFp4ExpertsBase._get_chunk_size(base))

    class Experts:
        moe_config = mc
        routed_scaling_factor = cfg.routed_scaling_factor
        routed_experts = types.SimpleNamespace(quant_method=types.SimpleNamespace(experts_cls=cls))

        def _forward_impl(self, hidden_states, router_logits, shared):
            n = hidden_states.shape[0]
            L.rec.add("experts", "unfinalized")
            return L.Unfinalized(
                gemm2_permuted=torch.empty((n * cfg.num_experts_per_tok, d["hidden"]), dtype=torch.bfloat16, device="meta"),
                expert_weights=torch.empty((n, cfg.num_experts_per_tok), dtype=torch.float32, device="meta"),
                expanded_idx_to_permuted_idx=torch.empty((n, cfg.num_experts_per_tok), dtype=torch.int32, device="meta"))

        def __call__(self, hidden_states, router_logits):
            L.rec.add("experts", "finalized", "reduce" if reduce_results else "no_reduce")
            return torch.empty_like(hidden_states)

    return Experts()


def boundaries(L, d):
    """Each layer kind's boundary calls at each step size."""
    torch = L.torch
    cfg = config(MODEL, hidden_size=d["hidden"])
    L.facts.update(cap=d["cap"], multicast=d["multicast"])
    dtype = torch.bfloat16 if d["dtype"] == "bfloat16" else torch.float16
    group = types.SimpleNamespace(size=lambda: d["tp"])
    # INLINE, model.py:258-266@3b3ffc97: the workspace is built over the TP group, at the hidden size,
    # for max(max_num_batched_tokens, max_num_seqs) tokens (the case's max_tokens), in the model dtype.
    ws = L.ar.BeamAllReduceWorkspace.create(group, cfg.hidden_size, d["max_tokens"], dtype)
    out = dict(workspace=ws is not None)
    if ws is not None:
        out.update(oneshot_max_tokens=ws.oneshot_max_tokens, small_batch_max_tokens=ws.small_batch_max_tokens,
                   separate_norm_min_tokens=ws.separate_norm_min_tokens)
    kinds = {}
    dense_id = cfg.mlp_layer_types.index("dense")
    moe_id = cfg.mlp_layer_types.index("sparse") if "sparse" in cfg.mlp_layer_types else \
        next(i for i, t in enumerate(cfg.mlp_layer_types) if t != "dense")
    for kind, layer_id in (("dense", dense_id), ("moe", moe_id)):
        layer, built = build_layer(L, cfg, d, layer_id, ws)
        steps = {}
        for n in TOKENS:
            if n > d["max_tokens"]:
                continue
            L.rec.events = []
            x = torch.empty((n, cfg.hidden_size), dtype=dtype, device="meta")
            nxt = torch.empty((cfg.hidden_size,), dtype=dtype, device="meta")
            # A layer after the first: the previous boundary normalized its input (model.py:158-162).
            layer.forward(torch.empty((n,), dtype=torch.int64, device="meta"), x, torch.empty_like(x), nxt)
            steps[str(n)] = split_events(L.rec.events)
        kinds[kind] = dict(attn_reduce=built["attn_reduce"], mlp_reduce=built["mlp_reduce"], steps=steps)
    out["kinds"] = kinds
    return out


def split_events(events):
    """The calls of one forward, by boundary: the attention boundary's ops follow the attention, the
    MLP boundary's follow the MLP."""
    attn, mlp, cur = [], [], None
    finalize = None
    for e in events:
        if e[0] == "attn":
            cur = attn
            cur.append("o_proj_" + e[1])
            continue
        if e[0] in ("mlp", "experts"):
            cur = mlp
            if e[0] == "experts":
                finalize = "experts" if e[1] == "finalized" else "boundary"
                if e[1] == "finalized":
                    cur.append("experts_" + e[2])
            else:
                cur.append("mlp_" + e[1])
            continue
        if e[0] == "beam_allreduce_norm":
            cur.append("beam_allreduce_norm" + ("_oneshot" if e[1] else "_twoshot") + ("_small" if e[2] else "") +
                       ("_finalize" if e[3] else ""))
        else:
            cur.append(e[0])
    return dict(attn=attn, mlp=mlp, finalize=finalize)


def kv_insert(L):
    """BeamAttention's fused KV insert and gate projection, from fuse_kv_insert (attention.py:146-150)
    taken out of __init__ with ast and forward (:172-231) run as written, for each backend name, KV
    cache dtype, decode-context width and tensor-parallel width."""
    import torch.nn as nn

    torch = L.torch
    A = L.attn
    cfg = config(MODEL)
    src = textwrap.dedent(inspect.getsource(A.BeamAttention.__init__))
    expr = None
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(ast.unparse(t) == "self.fuse_kv_insert" for t in node.targets):
            expr = compile(ast.Expression(node.value), "attention.py", "eval")
    if expr is None:
        raise SystemExit("BeamAttention no longer assigns fuse_kv_insert")
    from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype

    calls = []
    A.get_forward_context = lambda: types.SimpleNamespace(slot_mapping={"attn": torch.empty((1,), device="meta")})
    REPLACEMENTS.append(("attention.get_forward_context", "a forward context whose slot mapping names the layer"))

    def qk_norm_rope(q, k, *a, value=None, kv_cache=None, slot_mapping=None, **kw):
        calls.append(("qk_norm_rope", kv_cache is not None))
        return q, k

    A.beam_qk_norm_rope = qk_norm_rope
    A.beam_output_gate = lambda x, g, b, num_heads, head_dim: torch.empty_like(x)
    REPLACEMENTS.append(("attention.beam_qk_norm_rope, beam_output_gate", "the Triton kernels: recorded"))
    rows = []
    hd = cfg.head_dim
    for backend, kv, dcp, tp in itertools.product(("FLASH_ATTN", "FLASHINFER", "TRITON_ATTN", "FLEX_ATTENTION"),
                                                  ("auto", "bfloat16", "fp8", "fp8_e4m3"), (1, 2), (1, 2, 4, 8, 16)):
        heads, kvh = cfg.num_attention_heads // tp, max(1, cfg.num_key_value_heads // tp)
        a = object.__new__(A.BeamAttention)
        nn.Module.__init__(a)
        model_config = types.SimpleNamespace(dtype=torch.bfloat16)
        cache = torch.empty((1,), dtype=kv_cache_dtype_str_to_dtype(kv, model_config), device="meta")

        def attn_call(q, k, v, _calls=calls):
            _calls.append(("attention", k is None))
            return torch.empty_like(q)

        attn = types.SimpleNamespace(attn_backend=types.SimpleNamespace(get_name=lambda b=backend: b),
                                     impl=types.SimpleNamespace(dcp_world_size=dcp), kv_sharing_target_layer_name=None,
                                     kv_cache=cache, layer_name="attn")
        a.fuse_kv_insert = eval(expr, dict(vars(A)), dict(self=types.SimpleNamespace(attn=attn)))
        object.__setattr__(a, "attn", attn_call)
        a.__dict__["attn"] = attn
        a.merged_qkv_gate = A.use_merged_qkv_gate(cfg, tp)
        a.low_latency_projection = False
        a.q_size, a.kv_size, a.head_dim, a.num_heads = heads * hd, kvh * hd, hd, heads
        a.rms_norm_eps, a.rotary_emb, a.disable_rope = cfg.rms_norm_eps, None, True
        a.q_norm = a.k_norm = types.SimpleNamespace(weight=None)
        a.gate_bias = None

        def proj(width, name):
            def f(x):
                calls.append(("gemm", name))
                return torch.empty((x.shape[0], width), dtype=torch.bfloat16, device="meta"), None
            return f

        if a.merged_qkv_gate:
            a.__dict__["qkv_gate_proj"] = proj(2 * a.q_size + 2 * a.kv_size, "qkv_gate_proj")
        else:
            a.__dict__["qkv_proj"] = proj(a.q_size + 2 * a.kv_size, "qkv_proj")
            a.__dict__["output_gate_proj"] = proj(a.q_size, "output_gate_proj")
        a.__dict__["o_proj"] = lambda x: (torch.empty((x.shape[0], cfg.hidden_size), device="meta"), None)

        class AttnLayer:
            def __getattr__(self, n):
                return getattr(attn, n)

            def __call__(self, q, k, v):
                return attn_call(q, k, v)

        a.__dict__["attn"] = AttnLayer()
        calls.clear()
        A.BeamAttention.forward(a, torch.empty((4,), dtype=torch.int64, device="meta"),
                                torch.empty((4, cfg.hidden_size), dtype=torch.bfloat16, device="meta"))
        rows.append(dict(backend=backend, kv_cache_dtype=kv, dcp=dcp, tp=tp, fuse_kv_insert=bool(a.fuse_kv_insert),
                         merged_qkv_gate=bool(a.merged_qkv_gate),
                         projections=[c[1] for c in calls if c[0] == "gemm"],
                         kv_written_by_qk_norm_rope=any(c == ("qk_norm_rope", True) for c in calls),
                         attention_given_kv=any(c == ("attention", False) for c in calls)))
    return rows


def softcap(L):
    """BeamForCausalLM.compute_logits (model.py:464-468) for each target checkpoint's
    final_logit_softcapping, with the head replaced by gathered logits of rows x vocabulary."""
    torch = L.torch
    launches = []
    gathered = []

    class Kernel:
        def __getitem__(self, grid):
            def run(x, width, stride, cap, block, **kw):
                # X is both the kernel's load and its store (activation.py:31-41@3b3ffc97).
                launches.append(dict(grid=list(grid), in_place=x is gathered[-1], width=width,
                                     dtype=str(x.dtype).replace("torch.", "")))
            return run

    L.act._softcap_logits_kernel = Kernel()
    REPLACEMENTS.append(("activation._softcap_logits_kernel",
                         "the Triton kernel: recorded with its grid; it loads and stores X, the logits, in place "
                         "(activation.py:31-41)"))
    out = []
    for name in SOFTCAP_MODELS:
        cfg = config(name)
        m = object.__new__(L.model.BeamForCausalLM)
        import torch.nn as nn

        nn.Module.__init__(m)
        m.final_logit_softcapping = cfg.final_logit_softcapping
        rows = 3
        def gather(head, h, cfg=cfg):
            # LogitsProcessor's gathered logits, in the head's dtype (the model's bfloat16; Beam's
            # checkpoints state no head_dtype).
            gathered.append(torch.empty((h.shape[0], cfg.vocab_size), dtype=torch.bfloat16, device="meta"))
            return gathered[-1]

        m.__dict__["logits_processor"] = gather
        m.__dict__["lm_head"] = None
        launches.clear()
        L.model.BeamForCausalLM.compute_logits(m, torch.empty((rows, cfg.hidden_size), dtype=torch.bfloat16, device="meta"))
        out.append(dict(model=name, final_logit_softcapping=cfg.final_logit_softcapping, rows=rows,
                        vocab=cfg.vocab_size, launches=[dict(l) for l in launches]))
    return out


# The bitmask cases: requests a step constrains and the rows each owns (mask_stride, 1 + the drafts
# a request is scheduled with: 1 without a drafter, 8 with the recipe's 7-token DFlash2 drafter).
GRAMMAR_REQUESTS = 3
GRAMMAR_STRIDES = [1, 8]


def grammar(L):
    """StructuredOutputsWorker.apply_grammar_bitmask (vllm/v1/worker/gpu/structured_outputs.py:30-86),
    run as written over the gathered logits of each target checkpoint's vocabulary, with the CUDA
    streams, the Triton kernel, async_tensor_h2d and PIN_MEMORY replaced: the kernel launches it makes,
    their grids, the bitmask it reads, and the bitmask's host-to-device copies (the row mapping's copy,
    a plain torch copy_, is not recorded). The module's torch is replaced and not restored, so this
    section runs last."""
    torch = L.torch
    import numpy as np
    import vllm.v1.worker.gpu.structured_outputs as so

    launches, copies = [], []

    class Kernel:
        def __getitem__(self, grid):
            def run(logits, logits_stride, indices, cu, bitmask, bitmask_stride, vocab, MASK_STRIDE):
                g = grid({"BLOCK_SIZE": 8192})  # the kernel's heuristic (structured_outputs.py:89-90)
                launches.append(dict(grid=list(g), logits_dtype=str(logits.dtype).replace("torch.", ""),
                                     bitmask_rows=int(bitmask.shape[0]), bitmask_width=int(bitmask.shape[1]),
                                     bitmask_dtype=str(bitmask.dtype).replace("torch.", ""), vocab=int(vocab),
                                     mask_stride=int(MASK_STRIDE)))
            return run

    class Stream:
        def wait_stream(self, other):
            pass

    class StreamContext:
        def __init__(self, stream):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    so._apply_grammar_bitmask_kernel = Kernel()
    so.torch = types.SimpleNamespace(**{n: getattr(torch, n) for n in ("zeros", "int32", "tensor", "Tensor")})
    so.torch.cuda = types.SimpleNamespace(Stream=Stream, stream=StreamContext, current_stream=lambda: Stream())

    def h2d(a, out):
        copies.append("bitmask")
        return out.copy_(torch.from_numpy(a))

    so.async_tensor_h2d = h2d
    so.PIN_MEMORY = False
    REPLACEMENTS.append(("structured_outputs.py _apply_grammar_bitmask_kernel, torch.cuda, async_tensor_h2d, "
                         "PIN_MEMORY", "the Triton kernel is recorded with its grid at its BLOCK_SIZE heuristic, "
                         "8192, and the bitmask it is given; the streams order nothing on a CPU; the host-to-device "
                         "copy is recorded and done in place; nothing is pinned"))
    out = []
    for name in SOFTCAP_MODELS:
        cfg = config(name)
        vocab = cfg.vocab_size
        for stride in GRAMMAR_STRIDES:
            w = so.StructuredOutputsWorker(GRAMMAR_REQUESTS * stride, vocab, "cpu", stride)
            ids = [f"r{i}" for i in range(GRAMMAR_REQUESTS)]
            batch = types.SimpleNamespace(req_ids=ids,
                                          cu_num_logits=torch.arange(0, (GRAMMAR_REQUESTS + 1) * stride, stride))
            logits = torch.zeros((GRAMMAR_REQUESTS * stride, vocab), dtype=torch.bfloat16)
            mask = np.zeros((GRAMMAR_REQUESTS * stride, (vocab + 31) // 32), dtype=np.int32)
            launches.clear()
            copies.clear()
            w.apply_grammar_bitmask(logits, batch, ids, mask)
            out.append(dict(model=name, requests=GRAMMAR_REQUESTS, mask_stride=stride, vocab=vocab,
                            bitmask_copies=len(copies), launches=[dict(l) for l in launches]))
    return out


def run(vllm_dir):
    L = load(vllm_dir)
    cases = []
    for d in deployments():
        cases.append(dict(case=d, **boundaries(L, d)))
    # Every section runs before the replacements are listed, so each one's replacements are in the list.
    kv, cap, gram = kv_insert(L), softcap(L), grammar(L)
    return dict(commit=COMMIT, model=MODEL, tokens=TOKENS, constructors=sorted(set(CONSTRUCTORS)),
                replacements=[dict(what=w, why=y) for w, y in REPLACEMENTS], cases=cases, kv_insert=kv,
                softcap=cap, grammar=gram)


def main(argv):
    if len(argv) < 3 or argv[2] not in ("json", "check"):
        print(__doc__, file=sys.stderr)
        return 2
    out = json.dumps(run(argv[1]), indent=1, sort_keys=True) + "\n"
    if argv[2] == "json":
        sys.stdout.write(out)
        return 0
    with open(argv[3]) as f:
        if f.read() != out:
            print(f"{argv[3]} differs from what vLLM {COMMIT} decides; regenerate it", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
