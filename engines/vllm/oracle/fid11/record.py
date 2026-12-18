# Original to blis-vllm.
"""Record the work vLLM's own model launches per token, for the priced-equals-launched check (FID-11).

Each model is built by vLLM's own model code at the pinned commit (initialize_model, the path the
engine's model loader takes), on meta tensors, at tensor-parallel width 1, under a one-rank gloo
process group that stands in for the GPUs' NCCL group (no collective is run). The chip's CUDA
platform is restored as oracle/agreement/record.py restores it, so the layers vLLM selects are the
chip's. Nothing is loaded and nothing is computed: the modules the model builds state the work.

What it records, per model, counted from the built modules:
- dense_flops_per_token: two FLOPs per multiply-accumulate of every linear layer of the text
  decoder (vLLM's LinearBase: the QKV, output, gate/up and down projections, shared experts and
  every other projection a token passes through), from each layer's input and output widths;
- expert_flops_per_token: for each fused-MoE layer, top_k times one expert's gate/up and down
  projections (routed experts are counted in total, tokens times experts per token, since
  routing depends on the data);
- head_flops_per_row: the language-model head, once per row that samples;
- attention: for each attention layer, its query heads, head size and sliding window, from the
  Attention module vLLM built; its two matmuls are counted by the rule four FLOPs per query, key,
  head and head-size element (the opaque attention op's rule, read from the module, not the port).
A module under a vision or audio tower, or a multi-token-prediction layer, is not on a text
token's path and is left out; the record names how many were left out.

Usage: python -I oracle/fid11/record.py <vllm checkout at the pin> <catalog dir> <chip json> <model>... > fid11.json
"""
import json
import os
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "agreement"))

OFF_PATH = ("visual", "vision", "audio", "mtp", "multi_modal_projector", "image_newline", "speech")


# CUDA-only kernel packages vLLM imports while it builds some layers (the CuTe DSL router GEMM of the
# fused-MoE layers, for one). They are not installed on the CPU runner, and the build calls none of
# them: each imports as a stub whose every attribute is a compiled-op handle (a call is a harness
# error, as in oracle/agreement/record.py).
CUDA_ONLY = ("cutlass", "cuda", "nvidia_cutlass_dsl", "quack")


def stub_cuda_only():
    import importlib.abc
    import importlib.machinery
    import types
    import record as agreement

    class Stub(types.ModuleType):
        def __getattr__(self, a):
            if a.startswith("__"):
                raise AttributeError(a)
            return agreement.OpHandle(self.__name__ + "." + a)

    class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path=None, target=None):
            if any(name == p or name.startswith(p + ".") for p in CUDA_ONLY):
                return importlib.machinery.ModuleSpec(name, self, is_package=True)
            return None

        def create_module(self, spec):
            m = Stub(spec.name)
            m.__path__ = []
            return m

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, Finder())


def count(model):
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.layers.attention import Attention

    from vllm.model_executor.layers.fused_moe.runner.moe_runner_interface import MoERunnerInterface as FusedMoE
    dense, experts, head, off = 0, 0, 0, 0
    attention = []
    for name, mod in model.named_modules():
        parts = name.split(".")
        if any(p.startswith(OFF_PATH) for p in parts):
            if isinstance(mod, (LinearBase, Attention, FusedMoE)):
                off += 1
            continue
        if isinstance(mod, ParallelLMHead):
            head += 2 * mod.embedding_dim * mod.num_embeddings_per_partition
        elif isinstance(mod, LinearBase):
            dense += 2 * int(mod.input_size) * int(mod.output_size)
        elif isinstance(mod, FusedMoE):
            # The widths the experts' GEMMs run at, padding included (FusedMoEConfig).
            c = mod.moe_config
            gate_up = 2 if c.activation.is_gated else 1
            experts += int(c.experts_per_token) * 2 * int(c.hidden_dim) * int(c.intermediate_size) * (gate_up + 1)
        elif isinstance(mod, Attention):
            attention.append({"layer": name, "q_heads": int(mod.num_heads), "head_size": int(mod.head_size),
                              "window": int(getattr(mod, "sliding_window", None) or 0)})
    return {"dense_flops_per_token": dense, "expert_flops_per_token": experts, "head_flops_per_row": head,
            "attention": attention, "left_out_modules": off}


def build(v, chip, path):
    import torch
    from vllm.engine.arg_utils import EngineArgs
    from vllm.config import set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.model_executor.model_loader.utils import initialize_model

    v.Sim.cap = tuple(chip["capability"])
    v.Sim.device_count = classmethod(lambda cls: chip["gpus_per_node"])
    v.Sim.get_device_name = classmethod(lambda cls, device_id=0: chip["device_name"])
    # The checkpoint's own dtype, as vLLM's "auto" takes it on CUDA (the CPU runner's torch would
    # otherwise default the oracle platform to float32).
    raw = json.load(open(os.path.join(path, "config.json")))
    dtype = raw.get("torch_dtype") or raw.get("dtype") or (raw.get("text_config") or {}).get("torch_dtype") or "bfloat16"
    cfg = EngineArgs(model=path, skip_tokenizer_init=True, max_model_len=4096, enforce_eager=True,
                     dtype=dtype).create_engine_config()
    cfg.device_config.device = torch.device("meta")
    ctx = set_current_vllm_config(cfg)
    ctx.__enter__()
    init_distributed_environment(world_size=1, rank=0, local_rank=0,
                                 distributed_init_method="file://" + tempfile.mktemp(), backend="gloo")
    initialize_model_parallel(1, 1)
    from vllm.utils.torch_utils import set_default_torch_dtype

    # As the model loader builds it (BaseModelLoader.load_model): under the model's dtype.
    with set_default_torch_dtype(cfg.model_config.dtype), torch.device("meta"):
        m = initialize_model(vllm_config=cfg, model_config=cfg.model_config)
    out = count(m)
    out["class"] = type(m).__name__
    out["architectures"] = list(cfg.model_config.architectures or [])
    return out


def main(argv):
    if len(argv) < 4:
        print(__doc__.split("Usage:", 1)[1].strip(), file=sys.stderr)
        return 2
    src, catalog, chip_json, models = argv[0], argv[1], argv[2], argv[3:]
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    import record as agreement

    chip = json.load(open(chip_json))
    tmp = tempfile.mkdtemp(prefix="fid11-models-")
    missing = agreement.materialize(catalog, None, models, tmp)
    v = agreement.setup(src)
    stub_cuda_only()
    import subprocess
    commit = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rows = {}
    for m in models:
        if m in missing:
            rows[m] = {"not_built": "no configuration"}
            continue
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:  # each model in a process of its own: a built model leaves global state behind
            os.close(r)
            try:
                res = build(v, chip, os.path.join(tmp, m))
            except BaseException as e:
                res = {"not_built": "%s: %s" % (type(e).__name__, str(e).splitlines()[0] if str(e) else "")}
                traceback.print_exc()
            with os.fdopen(w, "w") as f:
                json.dump(res, f)
            os._exit(0)
        os.close(w)
        with os.fdopen(r) as f:
            data = f.read()
        os.waitpid(pid, 0)
        rows[m] = json.loads(data) if data else {"not_built": "the build process gave no answer"}
    out.write(json.dumps({"provenance": {"engine": "vllm", "commit": commit, "chip": chip["name"], "tp": 1},
                          "models": rows}, indent=1, sort_keys=True) + "\n")
    out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
