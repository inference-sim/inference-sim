# Original to blis-vllm.
"""Ergo MoE-backend oracle: the MoE backend and experts class vLLM 3b3ffc97 selects for the Amazon
Ergo checkpoints on SM100 (GB200), whether it raises, and whether Ergo's own load step accepts it.

vLLM 3b3ffc977c2acdaebfd3b02ac61ad88584266408 serves Ergo through vllm/models/ergo/nvidia/. Its
routed experts are one FusedMoEFactory call (moe.py:143-166), and the quantization method that call
resolves selects the backend when it is built:

  MXFP4 (Amazon-FMR/Ergo)     Mxfp4Config -> Mxfp4MoEMethod._select_backend ->
                              select_deepseek_v4_mxfp4_moe_backend (quantization/mxfp4.py:94-97,
                              517-559; fused_moe/oracle/mxfp4.py:895-971)
  MXFP8 (Amazon-FMR/Ergo-mxfp8)
                              ModelOptMxFp8Config -> ModelOptMxFp8FusedMoE -> select_mxfp8_moe_backend
                              (quantization/__init__.py:193, modelopt.py:1438-1452, oracle/mxfp8.py:119-154)
  online MXFP8 (Amazon-FMR/Ergo-bf16, --quantization online --quantization-config '{"moe":"mxfp8"}')
                              OnlineQuantizationConfig -> Mxfp8OnlineMoEMethod -> select_mxfp8_moe_backend
                              (online/base.py:506-535, online/mxfp8.py:141-154)

For each case (checkpoint x --moe-backend x layout, CASES) this runs, on a CPU, as vLLM wrote it:

  KernelConfig(moe_backend=...)        config/kernel.py:570-581 (the CLI value's validation), then the
                                       three checks of KernelConfig.set_platform_defaults (:637-644)
  the all2all backend                  _resolve_all2all_backend (config/parallel.py:129-170) on the
                                       layout, then VllmConfig._maybe_fall_back_from_auto_one_sided_all2all
                                       (config/vllm.py:1195-1213)
  the quantization method name         the override loop of ModelConfig._verify_quantization
                                       (config/model.py:1491-1561; the loop is copied, every
                                       override_quantization_method it calls is vLLM's)
  the quantization config              VllmConfig._get_quantization_config (config/vllm.py:1005-1036),
                                       which calls get_quant_config (model_loader/weight_utils.py:172-325)
  the layer                            ErgoMoE.__init__ (vllm/models/ergo/nvidia/moe.py:102-231), whole,
                                       on the meta device: it builds the FusedMoEParallelConfig
                                       (fused_moe/layer.py:50-76, config.py:1193-1323), the router and its
                                       RoutingMethodType (router_factory.py, config.py:163-199), the
                                       FusedMoEConfig (layer.py:390-424), and the quantization method,
                                       whose constructor runs the selection
  Ergo's load check                    ErgoMoE.process_weights_after_loading (moe.py:247-263), as
                                       written, on the selected experts class

Only Ergo's own code and vLLM's own selection decide. The kernel a CUDA build would make is the
selected class itself: make_moe_kernel builds `experts_cls(...)` (fused_moe/oracle/base.py:407-412)
and FusedMoEKernel.fused_experts returns it (modular_kernel.py:1939-1940), so the load check is run
on an instance of the selected class standing in for moe_kernel.fused_experts (REPLACEMENTS). The
weights are never processed (no GPU), so a refusal raised only while converting weights or building
the prepare/finalize (oracle/base.py:378-394) is not seen. Whether Marlin and CUTLASS were built is
no fact: the selection never asks (MarlinExperts._supports_current_device reads the capability only,
experts/marlin_moe.py:550-552), and both are compiled into every CUDA wheel (_moe_C).

What a CPU cannot know is a FACT, run under every setting (FACTS, 2^7 settings per case). Each fact
replaces one vLLM probe function wherever it is bound; the capability rules around it run as
written. The table records the answer under the facts as STATED (each with its evidence) and, for a
case whose answer changes with a fact, `depends_on_fact` and every distinct answer with its settings.

Usage:
    python3 -I oracle/ergomoe/oracle.py <vllm checkout> json [--hf <dir>]           print the table
    python3 -I oracle/ergomoe/oracle.py <vllm checkout> check <file> [--hf <dir>]   fail unless <file> equals it
Run with PYTHONPATH=<vllm checkout> and the oracle venv (oracle/requirements.txt). The Ergo
config.json files are read from <dir>/<repo name>/config.json when --hf is given, else from
$BLIS_ORACLE_FETCH_CACHE/<sha256> or fetched from huggingface.co at the revision the catalog's
model.yaml pins (substrate/catalog/models/<name>); every file is checked against the catalog's
config.sha256 (oracle/blocksize/modelconfig.py).
"""
import hashlib
import inspect
import itertools
import json
import os
import sys
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "blocksize"))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CATALOG_MODELS = os.path.join(REPO, "substrate", "catalog", "models")

COMMIT = "3b3ffc977c2acdaebfd3b02ac61ad88584266408"
AT = "@3b3ffc97"
CAPABILITY = (10, 0)  # GB200: catalog/hardware/gb200-nvl72.yaml ComputeCapability
PREFIX = "model.layers.1.feed_forward"  # model.py:133 layers.{id}, :67 feed_forward; layer 1 is the first MoE layer (configs.py is_moe_layer, num_dense_blocks 1)

# checkpoint: catalog entry, the HF repo directory name, --quantization, --quantization-config.
CHECKPOINTS = {
    "ergo": dict(catalog="ergo", repo="Ergo", quantization=None, quantization_config=None),
    "ergo-mxfp8": dict(catalog="ergo-mxfp8", repo="Ergo-mxfp8", quantization=None, quantization_config=None),
    "ergo-bf16+online-mxfp8": dict(catalog="ergo-bf16", repo="Ergo-bf16", quantization="online",
                                   quantization_config={"moe": "mxfp8"}),
}
MOE_BACKENDS = ["auto", "deep_gemm", "marlin", "triton", "flashinfer_trtllm", "deep_gemm_mega_moe"]
LAYOUTS = {"DP2xTP4-EP (8 GPUs)": dict(dp=2, tp=4), "DP4xTP4-EP (16 GPUs)": dict(dp=4, tp=4)}

# FACTS: what a CPU cannot discover, each the probe it replaces and its evidence. STATED is the value
# the evidence gives for vLLM's CUDA release (the wheel of this commit and the image docker/Dockerfile
# builds). Line numbers are 3b3ffc97's.
FACTS = {
    "flashinfer": dict(
        replaces="vllm.utils.flashinfer.has_flashinfer (utils/flashinfer.py:96-115)",
        means="flashinfer-python is importable and its kernels can run (flashinfer-cubin, or nvcc and ninja for its JIT)",
        stated=True,
        evidence="the wheel vllm-0.35.0rc1.dev438+g3b3ffc977 (METADATA, Requires-Dist flashinfer-python==0.7.6.post1 "
                 "and ninja; requirements/cuda.txt:13); docker/Dockerfile:774-799 installs cuda-nvcc and puts "
                 "/usr/local/cuda/bin on PATH, and :926-930 runs `flashinfer download-kernels`"),
    "flashinfer_trtllm_fused_moe": dict(
        replaces="vllm.utils.flashinfer.has_flashinfer_trtllm_fused_moe (utils/flashinfer.py:718-735), "
                 "kept as has_flashinfer() and the fact",
        means="flashinfer.fused_moe exposes trtllm_fp8_block_scale_moe, trtllm_fp8_per_tensor_scale_moe, "
              "trtllm_fp4_block_scale_moe, trtllm_mxint4_block_scale_moe and trtllm_bf16_moe",
        stated=True,
        evidence="flashinfer_python-0.7.6.post1-py3-none-any.whl (sha256 f5b75b707a27f4efd876ea3557d82411110d376acca1d0239355553b7d6c3608), "
                 "flashinfer/fused_moe/__init__.py imports and exports all five (:181-197, :482-505)"),
    "flashinfer_cutedsl_masked_gemm": dict(
        replaces="vllm.utils.flashinfer.has_flashinfer_cutedsl_grouped_gemm_nt_masked (utils/flashinfer.py:758-775), "
                 "kept as has_flashinfer() and the fact",
        means="flashinfer.cute_dsl.blockscaled_gemm.grouped_gemm_nt_masked, flashinfer.scaled_fp4_grouped_quantize "
              "and flashinfer.silu_and_mul_scaled_nvfp4_experts_quantize exist",
        stated=True,
        evidence="the same flashinfer wheel: cute_dsl/blockscaled_gemm.py:28,39 and flashinfer/__init__.py:30,107"),
    "flashinfer_nvlink_one_sided": dict(
        replaces="vllm.utils.flashinfer.has_flashinfer_nvlink_one_sided (utils/flashinfer.py:432-451), "
                 "kept as has_flashinfer() and the fact",
        means="flashinfer.moe_ep exposes the NVLink one-sided all2all wrapper",
        stated=True,
        evidence="the same flashinfer wheel: moe_ep/__init__.py:200-260 imports BootstrapConfig, MoEEpCommParams, "
                 "create_communication, NVLinkOneSidedConfig, NVLinkOneSidedAlltoAll; MoEEpCommParams.dispatch_format "
                 "at moe_ep/core/comm/communication.py:90"),
    "deep_gemm": dict(
        replaces="the package and nvcc probes of vllm.utils.deep_gemm.is_deep_gemm_supported (utils/deep_gemm.py:171-191: "
                 "has_deep_gemm, nvcc found, nvcc 12.9 or newer); its rule current_platform.support_deep_gemm() and "
                 "envs.VLLM_USE_DEEP_GEMM (:170-171) runs as written",
        means="DeepGEMM is importable and can JIT its kernels",
        stated=True,
        evidence="cmake/external_projects/deepgemm.cmake builds the vllm-project/DeepGEMM fork into the wheel "
                 "(vllm/third_party/deep_gemm/_C_extension.abi3.so is in the x86_64 wheel of this commit); "
                 "docker/Dockerfile:25 CUDA 13.2.1 and :774-799 install nvcc on PATH"),
    "triton_kernels": dict(
        replaces="vllm.utils.import_utils.has_triton_kernels (utils/import_utils.py:581-588)",
        means="OpenAI's triton_kernels package is importable (it, or vLLM's bundled vllm.third_party.triton_kernels)",
        stated=True,
        evidence="cmake/external_projects/triton_kernels.cmake installs triton_kernels v3.5.1 for CUDA builds; "
                 "vllm/third_party/triton_kernels/__init__.py is in the x86_64 wheel of this commit"),
    "humming": dict(
        replaces="vllm.utils.import_utils.has_humming (utils/import_utils.py:694-696)",
        means="the humming package is importable",
        stated=True,
        evidence="the wheel's METADATA Requires-Dist humming-kernels[cu13]==0.1.20; requirements/cuda.txt:33"),
}
FACT_NAMES = list(FACTS)

REPLACEMENTS = []
PROBES_READ = {}  # probe functions in vllm.utils.* that selection called and that are no fact: name -> answers seen


def cite(obj, what=None):
    """file:line-line@3b3ffc97 of a function or class, relative to the vLLM tree."""
    obj = inspect.unwrap(obj)
    path = inspect.getsourcefile(obj)
    lines, start = inspect.getsourcelines(obj)
    rel = path[path.rindex("/vllm/") + 1:]
    return f"{rel}:{start}-{start + len(lines) - 1}{AT}" + (f" ({what})" if what else "")


# The BLIS oracle scripts, whose own paths contain "/vllm/" (engines/vllm/oracle/...). A vLLM
# checkout may sit inside the repository (CI's engines/vllm/vllm-source), so only this directory,
# not the whole repository, is excluded from the frames that count as vLLM's.
ORACLE_DIR = os.path.dirname(HERE)


def frame_cite(tb):
    """The innermost frame of a traceback inside the vLLM tree: where vLLM raised."""
    for fr in reversed(traceback.extract_tb(tb)):
        if "/vllm/" in fr.filename and not os.path.abspath(fr.filename).startswith(ORACLE_DIR + os.sep):
            return f"{fr.filename[fr.filename.rindex('/vllm/') + 1:]}:{fr.lineno}{AT}"
    return None


def load(vllm_dir):
    import oracle as blocksize  # oracle/blocksize/oracle.py: vLLM's CudaPlatform at a chosen capability

    v = blocksize.load_vllm(vllm_dir)
    if v.commit != COMMIT:
        raise SystemExit(f"{vllm_dir} is at {v.commit}, not {COMMIT}")
    REPLACEMENTS.extend(v.stubs.REPLACEMENTS)
    v.Sim.cap = CAPABILITY
    from vllm.platforms.interface import CpuArchEnum

    v.Sim.get_cpu_architecture = classmethod(lambda cls: CpuArchEnum.ARM)
    REPLACEMENTS.append(("CudaPlatform.get_cpu_architecture",
                         "ARM: a GB200 node's host is a Grace CPU; read by _is_gb200_gb300_or_vr200 "
                         "(config/parallel.py:75-87) when the all2all backend is resolved"))

    import torch
    from unittest import mock

    ops_c = mock.MagicMock(name="torch.ops._C")
    torch.ops._C = ops_c
    REPLACEMENTS.append(("torch.ops._C",
                         "compiled ops that quantization modules probe when imported (w8a8_utils.py:28-41); "
                         "the oracle refuses a case during whose selection one is called"))
    v.stubs.stub_module("vllm._cpu_ops", "vLLM's CPU-backend ops (imported by router/cpu_router.py:17); "
                        "never called on a CUDA platform")

    # One process stands for every rank of the layout; the groups carry only sizes and rank 0.
    import vllm.distributed.parallel_state as ps

    def group(n):
        return types.SimpleNamespace(world_size=n, rank_in_group=0, rank=0, local_rank=0, ranks=list(range(n)),
                                     device_group=None, cpu_group=None)

    REPLACEMENTS.append(("vllm.distributed.parallel_state groups (_TP, _DP, _PCP, _DCP, _PP, _EP)",
                         "sizes of the case's layout and rank 0: the selection reads sizes; the rank only "
                         "says which experts this process holds"))

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.kernel import (KernelConfig, bind_passthrough_all2all_backend, validate_flashinfer_moe_ep_model,
                                    validate_moe_backend)
    from vllm.config.load import LoadConfig
    from vllm.config import parallel as parallel_mod
    from vllm.config.quantization import resolve_quantization_config
    import vllm.model_executor.layers.quantization as me_quant
    import vllm.model_executor.layers.fused_moe.oracle.base as oracle_base
    import vllm.model_executor.layers.fused_moe.oracle.mxfp4 as o4
    import vllm.model_executor.layers.fused_moe.oracle.mxfp8 as o8
    import vllm.model_executor.layers.fused_moe.oracle.fp8 as o_fp8
    from vllm.models.ergo.configs import ErgoConfig
    from vllm.models.ergo.nvidia import moe as ergo_moe

    # Import every experts module a backend can name, so the probes are rebound in all of them.
    import pkgutil
    import importlib
    import vllm.model_executor.layers.fused_moe.experts as experts_pkg

    for info in pkgutil.iter_modules(experts_pkg.__path__):
        try:
            importlib.import_module(f"{experts_pkg.__name__}.{info.name}")
        except Exception:  # an experts module for another platform (ROCm, XPU) may not import here
            pass
    # And every quantization module: some probe compiled ops in a class body when imported
    # (online/fp8.py:202-208), which must happen before a case's selection is watched.
    import vllm.model_executor.layers.quantization as quant_pkg

    for info in pkgutil.walk_packages(quant_pkg.__path__, quant_pkg.__name__ + "."):
        try:
            importlib.import_module(info.name)
        except Exception:  # a module for another platform may not import here
            pass
    try:
        importlib.import_module("vllm.model_executor.layers.fused_moe.b12x")
    except Exception:
        pass

    L = types.SimpleNamespace(v=v, torch=torch, ops_c=ops_c, ps=ps, group=group, VllmConfig=VllmConfig,
                              set_current_vllm_config=set_current_vllm_config, KernelConfig=KernelConfig,
                              validate_moe_backend=validate_moe_backend,
                              validate_flashinfer_moe_ep_model=validate_flashinfer_moe_ep_model,
                              bind_passthrough_all2all_backend=bind_passthrough_all2all_backend,
                              LoadConfig=LoadConfig, parallel_mod=parallel_mod,
                              resolve_quantization_config=resolve_quantization_config, me_quant=me_quant,
                              oracle_base=oracle_base, o4=o4, o8=o8, o_fp8=o_fp8, ErgoConfig=ErgoConfig,
                              ergo_moe=ergo_moe, facts={})
    install_facts(L)
    record_rejections(L)
    return L


def rebind(orig, new):
    """Replace a function object everywhere it is bound in vLLM's loaded modules."""
    n = 0
    for mod in list(sys.modules.values()):
        if mod is None or not getattr(mod, "__name__", "").startswith("vllm"):
            continue
        for k, val in list(vars(mod).items()):
            if val is orig:
                setattr(mod, k, new)
                n += 1
    return n


def install_facts(L):
    import vllm.utils.flashinfer as fi
    import vllm.utils.deep_gemm as dg
    import vllm.utils.import_utils as iu
    import vllm.envs as envs
    from vllm.platforms import current_platform

    F = L.facts

    def has_flashinfer():
        return F["flashinfer"]

    def has_flashinfer_trtllm_fused_moe():
        return has_flashinfer() and F["flashinfer_trtllm_fused_moe"]

    def has_flashinfer_cutedsl_grouped_gemm_nt_masked():
        return has_flashinfer() and F["flashinfer_cutedsl_masked_gemm"]

    def has_flashinfer_nvlink_one_sided():
        return has_flashinfer() and F["flashinfer_nvlink_one_sided"]

    def is_deep_gemm_supported():
        # utils/deep_gemm.py:170-171 as written; the fact stands for :171-191's package and nvcc probes.
        return bool(current_platform.support_deep_gemm() and envs.VLLM_USE_DEEP_GEMM and F["deep_gemm"])

    def has_humming():
        return F["humming"]

    def has_triton_kernels():
        return F["triton_kernels"]

    pairs = [(fi.has_flashinfer, has_flashinfer),
             (fi.has_flashinfer_trtllm_fused_moe, has_flashinfer_trtllm_fused_moe),
             (fi.has_flashinfer_cutedsl_grouped_gemm_nt_masked, has_flashinfer_cutedsl_grouped_gemm_nt_masked),
             (fi.has_flashinfer_nvlink_one_sided, has_flashinfer_nvlink_one_sided),
             (dg.is_deep_gemm_supported, is_deep_gemm_supported),
             (iu.has_humming, has_humming),
             (iu.has_triton_kernels, has_triton_kernels)]
    fact_fns = set()
    for orig, new in pairs:
        if not rebind(orig, new):
            raise SystemExit(f"{orig.__name__} is bound nowhere: the oracle no longer replaces vLLM's probe")
        fact_fns.add(new)
    REPLACEMENTS.append(("the seven FACTS' probe functions",
                         "rebound in every loaded vllm module to the fact's value (FACTS)"))

    # Every other probe in these modules is run as written, but its calls are recorded: one that reads
    # the stubbed flashinfer package (stubs.install_late) could answer vacuously, so the table lists them.
    cached = []
    for mod in (fi, dg, iu):
        for k, val in list(vars(mod).items()):
            if not callable(val) or val in fact_fns or getattr(val, "__module__", None) != mod.__name__:
                continue
            if hasattr(val, "cache_clear"):
                cached.append(val)
            if not (k.startswith("has_") or k.startswith("is_") or k.startswith("supports_")):
                continue

            def wrap(fn=val, name=f"{mod.__name__}.{k}"):
                def probe(*a, **kw):
                    r = fn(*a, **kw)
                    if L.recording:
                        PROBES_READ.setdefault(name, set()).add(repr(r))
                    return r
                probe.__wrapped_probe__ = fn
                return probe

            rebind(val, wrap())
    L.cached = cached
    L.recording = False


def record_rejections(L):
    """Wrap MoEKernelOracle.try_backend to keep every candidate it rejects, with vLLM's reason."""
    base = L.oracle_base.MoEKernelOracle
    real = base.try_backend

    def try_backend(self, backend, kernel_classes=None, activation_key=L.oracle_base._UNSET, **kw):
        cls, rejected = real(self, backend, kernel_classes, activation_key, **kw)
        L.rejected.extend((backend.name, c.__name__, r, rejection_cite(c, r)) for c, r in rejected)
        return cls, rejected

    base.try_backend = try_backend
    L.rejected = []
    REPLACEMENTS.append(("MoEKernelOracle.try_backend",
                         "wrapped to record each rejected candidate and its reason; it calls vLLM's own"))


# The FusedMoEExperts rule behind each rejection reason is_supported_config gives (modular_kernel.py:679-735).
REASON_RULE = [("current device", "_supports_current_device"), ("act_and_mul", "_supports_no_act_and_mul"),
               ("activation format", "activation_format"), ("activation", "_supports_activation"),
               ("quantization scheme", "_supports_quant_scheme"), ("parallel config", "_supports_parallel_config"),
               ("routing method", "_supports_routing_method"), ("routes adjusted", "is_monolithic")]


def rejection_cite(cls, reason):
    for needle, rule in REASON_RULE:
        if reason and needle in reason:
            return cite(getattr(cls, rule))
    return cite(cls)


def ergo_config(name, hf_dir):
    import modelconfig

    spec = CHECKPOINTS[name]
    model_dir = os.path.join(CATALOG_MODELS, spec["catalog"])
    _, _, want = modelconfig.parse_pin(open(os.path.join(model_dir, "model.yaml")).read(), spec["catalog"])
    if hf_dir:
        data = open(os.path.join(hf_dir, spec["repo"], "config.json"), "rb").read()
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            raise SystemExit(f"{spec['repo']}/config.json has SHA-256 {got}; the catalog pins {want}")
    else:
        data = modelconfig.config_bytes(spec["catalog"], model_dir)
    return json.loads(data), want


def quantization_name(L, hf, stated):
    """ModelConfig._verify_quantization's override loop (config/model.py:1491-1561), copied; every
    override_quantization_method it calls is vLLM's own."""
    quant_cfg = getattr(hf, "quantization_config", None)
    quantization = stated
    if quant_cfg is None:
        return quantization
    from typing import get_args

    quant_method = quant_cfg["quant_method"]
    overrides = ["inkling2", "auto_gptq", "gptq", "gptq_marlin", "auto_awq", "awq", "awq_marlin", "inc", "moe_wna16",
                 "modelopt", "modelopt_fp4", "modelopt_mxfp8", "modelopt_int8", "mxfp8", "modelopt_mixed", "mxfp4",
                 "gpt_oss_mxfp4", "deepseek_v4_fp8", "humming"]
    methods = [q for q in L.me_quant.QUANTIZATION_METHODS if q not in overrides] + overrides
    for name in methods:
        method = L.me_quant.get_quantization_config(name)
        o = method.override_quantization_method(quant_cfg, quantization, hf_config=hf)
        if o is not None:
            if name in get_args(L.me_quant.QuantizationMethods) and name not in overrides:
                raise SystemExit(f"{name} overrides but is not in the copied list: re-read model.py")
            quant_method = o
            quantization = o
            break
    if quantization is None:
        quantization = quant_method
    elif quantization != quant_method:
        raise ValueError(f"Quantization method specified in the model config ({quant_method}) does not match "
                         f"the quantization method specified in the `quantization` argument ({quantization}).")
    return quantization


def model_config(L, hf, spec, quantization):
    qc = None
    if quantization is not None:
        qc = L.resolve_quantization_config(quantization, spec["quantization_config"])  # model.py:1591-1592
    return types.SimpleNamespace(
        model="Amazon-FMR/" + spec["repo"], revision=None, dtype=L.torch.bfloat16, hf_config=hf, hf_text_config=hf,
        quantization=quantization, quantization_config=qc, hf_overrides={}, architectures=list(hf.architectures),
        model_arch_config=types.SimpleNamespace(quantization_config=getattr(hf, "quantization_config", None)),
        get_num_experts_per_tok=lambda: hf.num_experts_per_tok, get_num_experts=lambda: hf.num_experts,
        is_moe=True)


def run_case(L, name, cfgd, backend, layout):
    """One case under the facts now set: the answer dict."""
    for fn in L.cached:
        fn.cache_clear()
    L.parallel_mod._is_gb200_gb300_or_vr200.cache_clear()
    L.parallel_mod._is_hgx_b200_or_b300.cache_clear()
    L.rejected = []
    L.ops_c.reset_mock()
    spec = CHECKPOINTS[name]
    hf = L.ErgoConfig(**cfgd)
    out = dict(backend=None, experts_class=None, raised=None, ergo_accepts=None, all2all_backend=None,
               routing_method=None, qat_activation_key=None, quant_method_class=None, quantization=None)
    stage = "config"
    try:
        tp, dp = LAYOUTS[layout]["tp"], LAYOUTS[layout]["dp"]
        vc = L.VllmConfig()
        vc.kernel_config = L.KernelConfig(moe_backend=backend)
        pc = vc.parallel_config
        pc.tensor_parallel_size, pc.data_parallel_size, pc.enable_expert_parallel = tp, dp, True
        pc.all2all_backend = "auto"
        pc.all2all_backend = L.parallel_mod._resolve_all2all_backend(pc)  # parallel.py:707-712
        pc._all2all_backend_auto_one_sided = pc.all2all_backend == "flashinfer_nvlink_one_sided"
        quantization = quantization_name(L, hf, spec["quantization"])
        out["quantization"] = quantization
        mc = model_config(L, hf, spec, quantization)
        vc.model_config = mc
        L.validate_moe_backend(backend)  # kernel.py:639-644
        L.validate_flashinfer_moe_ep_model(backend, mc.architectures)
        L.bind_passthrough_all2all_backend(backend, pc)
        L.VllmConfig._maybe_fall_back_from_auto_one_sided_all2all(vc)
        out["all2all_backend"] = pc.all2all_backend
        vc.quant_config = L.VllmConfig._get_quantization_config(mc, L.LoadConfig())
        ps = L.ps
        ps._TP, ps._DP, ps._PCP, ps._DCP, ps._PP, ps._EP = (L.group(tp), L.group(dp), L.group(1), L.group(1),
                                                            L.group(1), L.group(tp * dp))
        stage = "layer"
        L.recording = True
        with L.set_current_vllm_config(vc), L.torch.device("meta"):
            moe = L.ergo_moe.ErgoMoE(vc, hf, prefix=PREFIX)
        L.recording = False
        re = moe.experts.routed_experts
        qm = re.quant_method
        out["quant_method_class"] = type(qm).__name__
        out["routing_method"] = re.moe_config.routing_method.name
        out["qat_activation_key"] = str(re.moe_config.qat_activation_key) if re.moe_config.qat_activation_key else None
        be = getattr(qm, "mxfp4_backend", None) or getattr(qm, "mxfp8_backend", None) or getattr(qm, "fp8_backend", None)
        out["backend"] = be.name if be is not None else None
        cls = getattr(qm, "experts_cls", None)
        out["experts_class"] = cls.__name__ if cls is not None else None
        out["experts_class_at"] = cite(cls) if cls is not None else None
        stage = "load"
        # The kernel make_moe_kernel would build (fused_moe/oracle/base.py:407-412): an instance of the class.
        qm.moe_kernel = types.SimpleNamespace(fused_experts=object.__new__(cls)) if cls is not None else None
        try:
            L.ergo_moe.ErgoMoE.process_weights_after_loading(moe)
            out["ergo_accepts"] = True
        except NotImplementedError as e:
            out["ergo_accepts"] = False
            out["ergo_refusal"] = dict(type=type(e).__name__, message=str(e), at=frame_cite(e.__traceback__))
    except Exception as e:  # what vLLM raises: recorded, with where
        L.recording = False
        out["raised"] = dict(type=type(e).__name__, message=str(e), at=frame_cite(e.__traceback__), stage=stage)
    if L.ops_c.mock_calls:
        raise SystemExit(f"case {name} {backend} {layout}: selection called a compiled op {L.ops_c.mock_calls[:3]}")
    out["rejected"] = [list(r) for r in L.rejected]
    return out


ANSWER_KEYS = ("backend", "experts_class", "raised", "ergo_accepts")


def starts(a):
    """vLLM selects a backend without raising and Ergo's load step accepts its experts."""
    return a["raised"] is None and a["ergo_accepts"] is True


def answer_key(a):
    return json.dumps({k: a[k] for k in ANSWER_KEYS}, sort_keys=True)


def citations(L, a, name):
    c = []
    if name == "ergo":
        c.append(cite(L.o4.select_deepseek_v4_mxfp4_moe_backend, "MXFP4 selection"))
        c.append(cite(L.o4._get_priority_backends, "auto priority on CUDA"))
        c.append(cite(L.o4.map_mxfp4_backend, "--moe-backend names for MXFP4"))
        c.append(cite(L.o4._filter_by_activation, "an explicit backend is narrowed to Ergo's qat_activation_key"))
        c.append(cite(L.o4._backend_activation_key, "each MXFP4 backend's activation key"))
    else:
        c.append(cite(L.o8.select_mxfp8_moe_backend, "MXFP8 selection"))
        c.append("vllm/model_executor/layers/fused_moe/oracle/mxfp8.py:18-45" + AT + " (auto priority and --moe-backend names)")
    c.append("vllm/models/ergo/nvidia/moe.py:129-166" + AT + " (Ergo's FusedMoEFactory call: qat_activation_key, sigmoid, bias, renormalize, relu2_no_mul)")
    if a.get("experts_class_at"):
        c.append(a["experts_class_at"] + " (selected experts class)")
    if a["raised"] and a["raised"]["at"]:
        c.append(a["raised"]["at"] + " (raise)")
    if a["ergo_accepts"] is not None:
        c.append("vllm/models/ergo/nvidia/moe.py:247-263" + AT + " (Ergo's hookable-experts check)")
    return c


def run(vllm_dir, hf_dir):
    L = load(vllm_dir)
    stated = tuple(FACTS[f]["stated"] for f in FACT_NAMES)
    configs = {n: ergo_config(n, hf_dir) for n in CHECKPOINTS}
    rows = []
    for name, backend, layout in itertools.product(CHECKPOINTS, MOE_BACKENDS, LAYOUTS):
        cfgd, sha = configs[name]
        by = {}
        answers = {}
        for vals in itertools.product((False, True), repeat=len(FACT_NAMES)):
            L.facts.clear()
            L.facts.update(zip(FACT_NAMES, vals))
            a = run_case(L, name, cfgd, backend, layout)
            k = answer_key(a)
            answers.setdefault(k, a)
            by[vals] = k
        main = answers[by[stated]]

        def facts_changing(key):
            return [f for i, f in enumerate(FACT_NAMES)
                    if any(key(vals) != key(vals[:i] + (True,) + vals[i + 1:]) for vals in by if not vals[i])]

        depends = facts_changing(lambda vals: by[vals])
        starts_depends = facts_changing(lambda vals: starts(answers[by[vals]]))
        # Each distinct answer once; by_facts maps a setting (one 0/1 per fact, in fact_order) to its index.
        keys = sorted(answers, key=lambda k: (-sum(1 for x in by.values() if x == k), k))
        alternatives = [dict({x: answers[k][x] for x in ANSWER_KEYS}, starts=starts(answers[k])) for k in keys]
        by_facts = {"".join(str(int(x)) for x in vals): keys.index(by[vals]) for vals in sorted(by)}
        rows.append(dict(
            checkpoint=name, config_sha256=sha, moe_backend=backend, layout=layout,
            backend=main["backend"], experts_class=main["experts_class"], raised=main["raised"],
            ergo_accepts=main["ergo_accepts"], ergo_refusal=main.get("ergo_refusal"),
            starts=starts(main), starts_depends_on_fact=starts_depends,
            quantization=main["quantization"], quant_method_class=main["quant_method_class"],
            routing_method=main["routing_method"], qat_activation_key=main["qat_activation_key"],
            all2all_backend=main["all2all_backend"], rejected_candidates=main["rejected"],
            depends_on_fact=depends, answers=alternatives if depends else [], by_facts=by_facts if depends else {},
            citations=citations(L, main, name)))
    return dict(
        vllm=COMMIT, capability="%d.%d" % CAPABILITY, gpu="gb200-nvl72", prefix=PREFIX,
        facts={f: dict(FACTS[f]) for f in FACT_NAMES}, fact_order=FACT_NAMES,
        answer_is_under=("every fact at its stated value; where the answer depends on a fact, `answers` lists each "
                         "distinct answer and `by_facts` maps every setting (one 0/1 per fact, in fact_order) to it"),
        replacements=[dict(what=w, why=y) for w, y in REPLACEMENTS],
        probes_run_as_written={k: sorted(v) for k, v in sorted(PROBES_READ.items())},
        cases=rows)


def main(argv):
    args = list(argv[1:])
    hf_dir = None
    if "--hf" in args:
        i = args.index("--hf")
        hf_dir = args[i + 1]
        del args[i:i + 2]
    if len(args) < 2 or args[1] not in ("json", "check") or (args[1] == "check" and len(args) < 3):
        print(__doc__, file=sys.stderr)
        return 2
    out = json.dumps(run(args[0], hf_dir), indent=1, sort_keys=True) + "\n"
    if args[1] == "json":
        sys.stdout.write(out)
        return 0
    with open(args[2]) as f:
        if f.read() != out:
            print(f"{args[2]} differs from what vLLM {COMMIT} decides; regenerate it", file=sys.stderr)
            return 1
    print(f"{args[2]}: current", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
