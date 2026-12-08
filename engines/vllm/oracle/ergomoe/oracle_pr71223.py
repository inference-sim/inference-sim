# Original to blis-vllm.
"""Ergo MegaMoE oracle for build pr-71223: what vLLM 3b3ffc97 plus `vllm-project/vllm#71223` (head
42df5c5d3588efcce8cd643aa311da26443c223f) decides for Ergo with --moe-backend deep_gemm_mega_moe, on
a CPU, as vLLM wrote it. It needs the PR's files: run it on a vLLM checkout at the pin with the
overlay's checked diff applied (oracle/overlay/overlay.py apply --diff-out, then `git apply`; HEAD stays the pin), which CI's
oracle-traces-vllm.yml does when its input overlay is 71223. Without vllm/models/ergo/nvidia/mega_moe.py
it refuses to run.

For each case (checkpoint x layout x capability, CASES) it runs:

  the config steps of the pin's MoE-backend oracle (oracle/ergomoe/oracle.py run_case): KernelConfig,
  validate_moe_backend, the quantization name and config, and the parallel groups
  use_sequence_parallel(vllm_config)       vllm/models/ergo/nvidia/model.py:50-58@42df5c5d
  ErgoMegaMoE.__init__, whole, on meta     vllm/models/ergo/nvidia/mega_moe.py:168-247@42df5c5d, which runs
                                           DeepGemmMegaMoEExperts.__init__ (fused_moe/deep_gemm_mega_moe.py:
                                           390-500) and ErgoMegaMoEExperts._fusable_shared_experts

Replaced (each listed in the output's `replacements`; none is a decision):
  DeepGemmMegaMoEExperts._create_weights   allocates the experts' GPU weights
  torch.accelerator.current_device_index   there is no device on a CPU; 0
  the parallel groups and the CUDA platform at the case's capability (the pin oracle's load)

FACT (run under both values, as the pin oracle runs its facts): deep_gemm_mega_moe_api, what
vllm.utils.deep_gemm._import_deep_gemm returns: True is a DeepGEMM whose MegaMoE API takes the relu2
activation, the post-expert norm and fused shared experts (the API mega_moe.py's messages require of
"the build pinned in cmake/external_projects/deepgemm.cmake"); False is no DeepGEMM.

Usage:
    python3 -I oracle/ergomoe/oracle_pr71223.py <vllm checkout + overlay> json [--hf <dir>]
    python3 -I oracle/ergomoe/oracle_pr71223.py <vllm checkout + overlay> check <file> [--hf <dir>]
"""
import hashlib
import importlib.util
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("ergomoe_oracle", os.path.join(HERE, "oracle.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

PR, HEAD = 71223, "42df5c5d3588efcce8cd643aa311da26443c223f"
AT = "@42df5c5d"
BACKEND = "deep_gemm_mega_moe"
base.CHECKPOINTS.setdefault("ergo-bf16", dict(catalog="ergo-bf16", repo="Ergo-bf16", quantization=None,
                                              quantization_config=None))

# checkpoint, tp, dp, enable_expert_parallel, capability: the cases engines/vllm/core/lowering's
# TestErgoMegaMoEUnderBuildPR71223 and TestErgoSequenceParallelResidualUnderBuildPR71223 lower.
CASES = [
    ("ergo", 4, 2, True, (10, 0)),
    ("ergo", 4, 1, True, (10, 0)),
    ("ergo", 4, 1, False, (10, 0)),
    ("ergo", 1, 8, True, (10, 0)),
    ("ergo", 4, 1, True, (9, 0)),
    ("ergo-mxfp8", 4, 4, True, (10, 0)),
    ("ergo-mxfp8", 4, 1, True, (9, 0)),
    ("ergo-bf16+online-mxfp8", 4, 4, True, (10, 0)),
    ("ergo-bf16", 4, 4, True, (10, 0)),
]

FACT = "deep_gemm_mega_moe_api"


def fake_deep_gemm():
    """A DeepGEMM module with the MegaMoE API mega_moe.py asks for: the parameters
    check_deep_gemm_mega_moe_kernel_options and _kernel_fuses_shared_experts read
    (deep_gemm_mega_moe.py:268-316, 559-582@42df5c5d)."""
    def get_symm_buffer_for_mega_moe(*, with_post_expert_norm=None, num_shared_experts=None,
                                     shared_l1_weights=None, shared_l2_weights=None):
        raise AssertionError("not called on a CPU")

    def fp8_fp4_mega_moe(*, post_expert_norm_scales=None, post_expert_norm_eps=None, num_shared_experts=None,
                         shared_l1_weights=None, shared_l2_weights=None, shared_dtype=None, x_bf16=None):
        raise AssertionError("not called on a CPU")

    return types.SimpleNamespace(FP8_FP4_MEGA_MOE_ACTIVATIONS=("swiglu", "situ", "relu2"),
                                 get_symm_buffer_for_mega_moe=get_symm_buffer_for_mega_moe,
                                 fp8_fp4_mega_moe=fp8_fp4_mega_moe,
                                 get_block_m_for_mega_moe=lambda *a, **k: 128)


def load(vllm_dir):
    L = base.load(vllm_dir)
    path = os.path.join(vllm_dir, "vllm", "models", "ergo", "nvidia", "mega_moe.py")
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: apply the overlay's diff (oracle/overlay/overlay.py apply {PR} --diff-out) to the pin first")
    import torch
    import vllm.utils.deep_gemm as dg
    import vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe as dmm
    from vllm.models.ergo.nvidia import mega_moe, model as ergo_model, attention as ergo_attention

    dmm.DeepGemmMegaMoEExperts._create_weights = lambda self: None
    base.REPLACEMENTS.append(("DeepGemmMegaMoEExperts._create_weights",
                              "allocates the experts' GPU weights (deep_gemm_mega_moe.py:584@42df5c5d); no decision"))
    torch.accelerator.current_device_index = lambda: 0
    base.REPLACEMENTS.append(("torch.accelerator.current_device_index",
                              "0: no device on a CPU; read only to name the device (deep_gemm_mega_moe.py:411-415)"))
    real = dg._import_deep_gemm
    L.dg_real = real
    dg._import_deep_gemm = lambda: fake_deep_gemm() if L.dg_fact else None
    base.REPLACEMENTS.append(("vllm.utils.deep_gemm._import_deep_gemm",
                              f"the fact {FACT}: a DeepGEMM with the MegaMoE API, or none"))
    L.mega_moe, L.ergo_model, L.ergo_attention, L.dmm = mega_moe, ergo_model, ergo_attention, dmm
    with open(path, "rb") as f:
        L.mega_moe_sha256 = hashlib.sha256(f.read()).hexdigest()
    return L


def run_case(L, name, cfgd, tp, dp, ep, cap):
    for fn in L.cached:
        fn.cache_clear()
    L.ops_c.reset_mock()
    L.v.Sim.cap = cap
    spec = base.CHECKPOINTS[name]
    hf = L.ErgoConfig(**cfgd)
    out = dict(raised=None, experts_class=None, weight_format=None, prequantized=None, num_shared_experts=None,
               sequence_parallel=None)
    stage = "config"
    try:
        vc = L.VllmConfig()
        vc.kernel_config = L.KernelConfig(moe_backend=BACKEND)
        pc = vc.parallel_config
        pc.tensor_parallel_size, pc.data_parallel_size, pc.enable_expert_parallel = tp, dp, ep
        quantization = base.quantization_name(L, hf, spec["quantization"])
        mc = base.model_config(L, hf, spec, quantization)
        vc.model_config = mc
        L.validate_moe_backend(BACKEND)
        vc.quant_config = L.VllmConfig._get_quantization_config(mc, L.LoadConfig())
        ps = L.ps
        ps._TP, ps._DP, ps._PCP, ps._DCP, ps._PP, ps._EP = (L.group(tp), L.group(dp), L.group(1), L.group(1),
                                                            L.group(1), L.group(tp * dp))
        out["sequence_parallel"] = bool(L.ergo_model.use_sequence_parallel(vc))
        stage = "layer"
        with L.set_current_vllm_config(vc), L.torch.device("meta"):
            m = L.mega_moe.ErgoMegaMoE(vc, hf, prefix=base.PREFIX)
        e = m.experts
        out["experts_class"] = type(e).__name__
        out["weight_format"] = e.weight_format.name
        out["prequantized"] = bool(e._prequantized)
        out["num_shared_experts"] = int(e.num_shared_experts)
    except Exception as ex:  # what vLLM raises: recorded, with where
        at = base.frame_cite(ex.__traceback__)
        out["raised"] = dict(type=type(ex).__name__, message=str(ex),
                             at=at.replace(base.AT, AT) if at else None, stage=stage)
    if L.ops_c.mock_calls:
        raise SystemExit(f"case {name} tp{tp} dp{dp}: a compiled op was called {L.ops_c.mock_calls[:3]}")
    return out


def run(vllm_dir, hf_dir):
    L = load(vllm_dir)
    L.facts.clear()
    L.facts.update({f: base.FACTS[f]["stated"] for f in base.FACT_NAMES})
    configs = {}
    rows = []
    for name, tp, dp, ep, cap in CASES:
        if name not in configs:
            configs[name] = base.ergo_config(name, hf_dir)
        cfgd, sha = configs[name]
        answers = {}
        for fact in (True, False):
            L.dg_fact = fact
            answers[fact] = run_case(L, name, cfgd, tp, dp, ep, cap)
        main = answers[True]
        rows.append(dict(main, checkpoint=name, catalog=base.CHECKPOINTS[name]["catalog"],
                         quantization=base.CHECKPOINTS[name]["quantization"], config_sha256=sha,
                         tp=tp, dp=dp, enable_expert_parallel=ep, capability="%d.%d" % cap,
                         moe_backend=BACKEND,
                         depends_on_fact=[FACT] if answers[False] != main else [],
                         without_fact=answers[False] if answers[False] != main else None))
    return dict(
        provenance=dict(vllm=base.COMMIT, build="pr-71223", pr=PR, pr_head=HEAD,
                        mega_moe_py_sha256=L.mega_moe_sha256),
        gemm_rs_min_rows=int(L.ergo_attention._GEMM_RS_MIN_ROWS),
        fact=dict(name=FACT, stated=True,
                  evidence="mega_moe.py:122-126@42df5c5d requires the DeepGEMM build vLLM pins "
                           "(cmake/external_projects/deepgemm.cmake) to fuse Ergo's shared expert; that build's "
                           "API is not read here"),
        answer_is_under=f"{FACT} true; `without_fact` is the answer with no DeepGEMM where it differs",
        replacements=[dict(what=w, why=y) for w, y in base.REPLACEMENTS],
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
        got = json.load(f)
    got.get("provenance", {}).pop("overlay", None)  # stamped by oracle/overlay/overlay.py after recording
    if json.dumps(got, indent=1, sort_keys=True) + "\n" != out:
        print(f"{args[2]} differs from what build pr-71223 decides; regenerate it", file=sys.stderr)
        return 1
    print(f"{args[2]}: current", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
