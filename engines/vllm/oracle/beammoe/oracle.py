# Original to blis-vllm.
"""Beam MoE-backend oracle: the MoE backend and experts class vLLM 3b3ffc97 selects for the Beam-1.0
checkpoints on SM100 (GB200), and whether it raises.

vLLM 3b3ffc977c2acdaebfd3b02ac61ad88584266408 serves Beam through vllm/models/beam/nvidia/ (the CUDA
branch of vllm/models/beam/__init__.py:20-41; the amd/ tree is imported on ROCm only). Its routed
experts are one FusedMoEFactory call in BeamSparseMoeBlock (moe.py:62-110), and the quantization
method that call resolves selects the backend when it is built:

  BF16 (reflection/Beam-1.0-501B-A23B)        no quantization config: UnquantizedFusedMoEMethod ->
                                              select_unquantized_moe_backend (fused_moe/oracle/unquantized.py)
  FP8 (reflection/Beam-1.0-501B-A23B-FP8)     CompressedTensorsConfig -> CompressedTensorsW8A8Fp8MoEMethod
                                              (per-channel weights kFp8StaticChannelSym, dynamic per-token
                                              activations kFp8DynamicTokenSym,
                                              compressed_tensors_moe_w8a8_fp8.py:86-111) -> select_fp8_moe_backend
                                              (fused_moe/oracle/fp8.py:449-555)
  NVFP4 (reflection/Beam-1.0-501B-A23B-NVFP4) ModelOptNvFp4Config -> ModelOptNvFp4FusedMoE -> the NVFP4 oracle
                                              (fused_moe/oracle/nvfp4.py)

For each case (checkpoint x --moe-backend x layout, CASES) this runs, on a CPU, as vLLM wrote it, the
steps the Ergo oracle runs (oracle/ergomoe/oracle.py, whose loader, facts and probe wrappers this
imports), in VllmConfig.__post_init__'s order: the all2all backend (_resolve_all2all_backend,
config/parallel.py:129-170, then VllmConfig._maybe_fall_back_from_auto_one_sided_all2all,
config/vllm.py:1195-1213, called at :2033), then KernelConfig.set_platform_defaults' three checks
(config/kernel.py:634-644, called at vllm.py:2038), the quantization method name and config, and
BeamSparseMoeBlock.__init__ whole, on the meta device. A FACT (what a CPU cannot know) is run under
every setting, as the Ergo oracle does.

The table records, for each case, the experts class and whether it is monolithic (it takes the router
logits and selects the experts itself, MoERunner._apply_quant_method, fused_moe/runner/moe_runner.py:
647-692) or modular (the router's select_experts is a launch of its own), or what vLLM raised. The
weights are never processed (no GPU), so a refusal raised only while converting weights or building
the prepare/finalize (oracle/base.py:378-394) is not seen.

Usage:
    python3 -I oracle/beammoe/oracle.py <vllm checkout> json            print the table
    python3 -I oracle/beammoe/oracle.py <vllm checkout> check <file>    fail unless <file> equals it
Run with PYTHONPATH=<vllm checkout> and the oracle venv (oracle/requirements.txt). The config.json files
are the catalog's committed ones (substrate/catalog/models/<name>/config.json).
"""
import hashlib
import importlib.util
import itertools
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ORACLE = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CATALOG_MODELS = os.path.join(REPO, "substrate", "catalog", "models")

_spec = importlib.util.spec_from_file_location("ergomoe_oracle", os.path.join(ORACLE, "ergomoe", "oracle.py"))
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

COMMIT = E.COMMIT
AT = E.AT
CAPABILITY = E.CAPABILITY
# model.py:400-415: layer i's MLP is BeamSparseMoeBlock where mlp_layer_types[i] is "sparse"; the
# config's first three are dense, so layer 3 is the first MoE layer.
PREFIX = "model.layers.3.mlp"

# checkpoint: the catalog entry and the HF repository it pins.
CHECKPOINTS = {
    "beam": dict(catalog="beam-1.0-501b-a23b", repo="reflection/Beam-1.0-501B-A23B"),
    "beam-fp8": dict(catalog="beam-1.0-501b-a23b-fp8", repo="reflection/Beam-1.0-501B-A23B-FP8"),
    "beam-nvfp4": dict(catalog="beam-1.0-501b-a23b-nvfp4", repo="reflection/Beam-1.0-501B-A23B-NVFP4"),
}
MOE_BACKENDS = ["auto", "triton", "flashinfer_trtllm", "flashinfer_cutlass", "cutlass", "deep_gemm", "marlin",
                "flashinfer_cutedsl", "flashinfer_moe_ep_cutedsl"]
# The layouts the model's recipes publish for each checkpoint on one or more GB200 trays, by name:
# tp, dp, enable_expert_parallel. TP>1 with DP>1 and expert parallelism is not run: Beam refuses it
# (use_sequence_parallel_moe, vllm/models/beam/nvidia/model.py:370-376).
LAYOUTS = {
    "beam": {"TP8": (8, 1, False), "TEP8": (8, 1, True)},
    "beam-fp8": {"TP8": (8, 1, False), "TEP8": (8, 1, True), "DEP8": (1, 8, True)},
    "beam-nvfp4": {"TP4": (4, 1, False), "TEP4": (4, 1, True), "DEP4": (1, 4, True)},
}


# A fact the Ergo oracle never meets: vLLM's CUTLASS FP8 grouped GEMM asks the compiled extension
# whether it was built for this capability (CutlassExpertsFp8._supports_current_device,
# experts/cutlass_moe.py:319, w8a8_utils.py:31-38 -> _custom_ops.py:904-908).
FACTS = dict(E.FACTS)
FACTS["cutlass_moe_sm100"] = dict(
    replaces="vllm._custom_ops.cutlass_group_gemm_supported (_custom_ops.py:904-908)",
    means="the CUTLASS FP8 grouped-GEMM MoE kernels were compiled for SM100 (ENABLE_CUTLASS_MOE_SM100, CUDA 12.8+)",
    stated=True,
    evidence="csrc/quantization/w8a8/cutlass/scaled_mm_entry.cu:179-197 answers true for 100 when built with "
             "ENABLE_CUTLASS_MOE_SM100 and CUDA_VERSION >= 12080; CMakeLists.txt:748-752 builds "
             "grouped_mm_c3x_sm100.cu for SM100_ARCHS with that define; docker/Dockerfile:25 CUDA 13.2.1 and :277 "
             "TORCH_CUDA_ARCH_LIST includes 10.0")
FACT_NAMES = list(FACTS)


def beam_config(name):
    spec = CHECKPOINTS[name]
    with open(os.path.join(CATALOG_MODELS, spec["catalog"], "config.json"), "rb") as f:
        data = f.read()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def load(vllm_dir):
    L = E.load(vllm_dir)
    from vllm.transformers_utils.configs.beam import BeamConfig
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk

    # Importing vllm.models.beam imports its DFlash2 drafter, whose imports reach the compile passes,
    # and one of them asks has_flashinfer() at import time (compilation/passes/fusion/
    # rms_quant_fusion.py:95). That answer decides no MoE selection; it is taken under the stated facts.
    L.facts.update({f: FACTS[f]["stated"] for f in FACT_NAMES})
    from vllm.models.beam.nvidia import moe as beam_moe

    L.facts.clear()
    import vllm._custom_ops as ops

    def cutlass_group_gemm_supported(cuda_device_capability):
        return L.facts["cutlass_moe_sm100"] and 100 <= cuda_device_capability < 120

    if not E.rebind(ops.cutlass_group_gemm_supported, cutlass_group_gemm_supported):
        raise SystemExit("cutlass_group_gemm_supported is bound nowhere: the oracle no longer replaces vLLM's probe")
    E.REPLACEMENTS.append(("vllm._custom_ops.cutlass_group_gemm_supported",
                           "the cutlass_moe_sm100 fact for 100 <= capability < 120, else false (the SM90 branch "
                           "of scaled_mm_entry.cu:190-194 is never asked at 10.0)"))
    E.REPLACEMENTS.append(("the FACTS while vllm.models.beam is imported",
                           "their stated values: an import-time probe in the compile passes reads has_flashinfer(); "
                           "no MoE selection runs then"))

    L.BeamConfig, L.beam_moe, L.mk = BeamConfig, beam_moe, mk
    return L


def model_config(L, hf, repo, quantization):
    return types.SimpleNamespace(
        model=repo, revision=None, dtype=L.torch.bfloat16, hf_config=hf, hf_text_config=hf,
        quantization=quantization, quantization_config=None, hf_overrides={}, architectures=list(hf.architectures),
        # get_quant_config reads the head counts for a compressed-tensors checkpoint (weight_utils.py:226-238).
        model_arch_config=types.SimpleNamespace(quantization_config=getattr(hf, "quantization_config", None),
                                                total_num_attention_heads=hf.num_attention_heads,
                                                total_num_kv_heads=hf.num_key_value_heads),
        get_num_experts_per_tok=lambda: hf.num_experts_per_tok, get_num_experts=lambda: hf.num_experts,
        is_moe=True)


def monolithic(L, cls):
    """Whether the experts class takes router logits (FusedMoEExpertsMonolithic) or precomputed top-k."""
    if cls is None:
        return None
    if isinstance(cls, type) and issubclass(cls, L.mk.FusedMoEExpertsMonolithic):
        return True
    if isinstance(cls, type) and issubclass(cls, L.mk.FusedMoEExpertsModular):
        return False
    return None


def run_case(L, name, cfgd, backend, layout):
    for fn in L.cached:
        fn.cache_clear()
    L.parallel_mod._is_gb200_gb300_or_vr200.cache_clear()
    L.parallel_mod._is_hgx_b200_or_b300.cache_clear()
    L.rejected = []
    L.ops_c.reset_mock()
    spec = CHECKPOINTS[name]
    hf = L.BeamConfig(**cfgd)
    out = dict(backend=None, experts_class=None, monolithic=None, raised=None, all2all_backend=None,
               routing_method=None, quant_method_class=None, quantization=None)
    stage = "config"
    try:
        tp, dp, ep = LAYOUTS[name][layout]
        vc = L.VllmConfig()
        vc.kernel_config = L.KernelConfig(moe_backend=backend)
        pc = vc.parallel_config
        pc.tensor_parallel_size, pc.data_parallel_size, pc.enable_expert_parallel = tp, dp, ep
        pc.all2all_backend = "auto"
        pc.all2all_backend = L.parallel_mod._resolve_all2all_backend(pc)  # parallel.py:707-712
        pc._all2all_backend_auto_one_sided = pc.all2all_backend == "flashinfer_nvlink_one_sided"
        quantization = E.quantization_name(L, hf, None)
        out["quantization"] = quantization
        mc = model_config(L, hf, spec["repo"], quantization)
        vc.model_config = mc
        L.VllmConfig._maybe_fall_back_from_auto_one_sided_all2all(vc)  # vllm.py:2033
        L.validate_moe_backend(backend)  # kernel.py:639-644, from set_platform_defaults at vllm.py:2038
        L.validate_flashinfer_moe_ep_model(backend, mc.architectures)
        L.bind_passthrough_all2all_backend(backend, pc)
        out["all2all_backend"] = pc.all2all_backend
        vc.quant_config = L.VllmConfig._get_quantization_config(mc, L.LoadConfig())
        ps = L.ps
        ps._TP, ps._DP, ps._PCP, ps._DCP, ps._PP, ps._EP = (L.group(tp), L.group(dp), L.group(1), L.group(1),
                                                            L.group(1), L.group(tp * dp))
        stage = "layer"
        L.recording = True
        with L.set_current_vllm_config(vc), L.torch.device("meta"):
            block = L.beam_moe.BeamSparseMoeBlock(vc, prefix=PREFIX)
        L.recording = False
        re = block.experts.routed_experts
        qm = re.quant_method
        out["quant_method_class"] = type(qm).__name__
        out["routing_method"] = re.moe_config.routing_method.name
        be = None
        for attr in ("fp8_backend", "nvfp4_backend", "unquantized_backend", "mxfp4_backend", "mxfp8_backend",
                     "moe_backend", "backend"):
            be = getattr(qm, attr, None)
            if be is not None and hasattr(be, "name"):
                break
            be = None
        out["backend"] = be.name if be is not None else None
        cls = getattr(qm, "experts_cls", None)
        out["experts_class"] = cls.__name__ if cls is not None else None
        out["experts_class_at"] = E.cite(cls) if cls is not None else None
        out["monolithic"] = monolithic(L, cls)
    except Exception as e:  # what vLLM raises: recorded, with where
        L.recording = False
        out["raised"] = dict(type=type(e).__name__, message=str(e), at=E.frame_cite(e.__traceback__), stage=stage)
    if L.ops_c.mock_calls:
        raise SystemExit(f"case {name} {backend} {layout}: selection called a compiled op {L.ops_c.mock_calls[:3]}")
    out["rejected"] = [list(r) for r in L.rejected]
    return out


ANSWER_KEYS = ("backend", "experts_class", "monolithic", "raised", "all2all_backend")


def answer_key(a):
    return json.dumps({k: a[k] for k in ANSWER_KEYS}, sort_keys=True)


def run(vllm_dir):
    L = load(vllm_dir)
    names = FACT_NAMES
    stated = tuple(FACTS[f]["stated"] for f in names)
    configs = {n: beam_config(n) for n in CHECKPOINTS}
    rows = []
    for name in CHECKPOINTS:
        for backend, layout in itertools.product(MOE_BACKENDS, LAYOUTS[name]):
            cfgd, sha = configs[name]
            by, answers, main = {}, {}, None
            for vals in itertools.product((False, True), repeat=len(names)):
                L.facts.clear()
                L.facts.update(zip(names, vals))
                a = run_case(L, name, cfgd, backend, layout)
                k = answer_key(a)
                answers.setdefault(k, a)
                by[vals] = k
                if vals == stated:
                    main = a
            depends = [f for i, f in enumerate(names)
                       if any(by[vals] != by[vals[:i] + (True,) + vals[i + 1:]] for vals in by if not vals[i])]
            keys = sorted(answers, key=lambda k: (-sum(1 for x in by.values() if x == k), k))
            alternatives = [{x: answers[k][x] for x in ANSWER_KEYS} for k in keys]
            by_facts = {"".join(str(int(x)) for x in vals): keys.index(by[vals]) for vals in sorted(by)}
            tp, dp, ep = LAYOUTS[name][layout]
            rows.append(dict(
                checkpoint=name, config_sha256=sha, moe_backend=backend, layout=layout,
                tp=tp, dp=dp, enable_expert_parallel=ep,
                backend=main["backend"], experts_class=main["experts_class"],
                experts_class_at=main.get("experts_class_at"), monolithic=main["monolithic"],
                raised=main["raised"], starts=main["raised"] is None,
                quantization=main["quantization"], quant_method_class=main["quant_method_class"],
                routing_method=main["routing_method"], all2all_backend=main["all2all_backend"],
                rejected_candidates=main["rejected"],
                depends_on_fact=depends, answers=alternatives if depends else [], by_facts=by_facts if depends else {}))
    return dict(
        vllm=COMMIT, capability="%d.%d" % CAPABILITY, gpu="gb200-nvl72", prefix=PREFIX,
        facts={f: dict(FACTS[f]) for f in names}, fact_order=names,
        answer_is_under=("every fact at its stated value; where the answer depends on a fact, `answers` lists each "
                         "distinct answer and `by_facts` maps every setting (one 0/1 per fact, in fact_order) to it"),
        replacements=[dict(what=w, why=y) for w, y in E.REPLACEMENTS],
        probes_run_as_written={k: sorted(v) for k, v in sorted(E.PROBES_READ.items())},
        cases=rows)


def main(argv):
    args = list(argv[1:])
    if len(args) < 2 or args[1] not in ("json", "check") or (args[1] == "check" and len(args) < 3):
        print(__doc__, file=sys.stderr)
        return 2
    out = json.dumps(run(args[0]), indent=1, sort_keys=True) + "\n"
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
