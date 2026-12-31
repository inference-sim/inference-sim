# Original to blis-vllm.
"""Record vLLM's own verdict on every case of oracle/agreement/cases.json.

Each case runs, in a process of its own, what vLLM runs before it loads weights:
EngineArgs(...).create_engine_config() (vllm/engine/arg_utils.py), which validates every argument,
loads the model's configuration (ModelConfig, from config.json), checks the parallel layout against
it (ModelConfig.verify_with_parallel_config) and builds the VllmConfig, on the chip's CUDA platform.
The verdict is vLLM's: accepted, or refused with its exception type, the first line of its message
(the model's path written "<model>") and the vLLM file and function that raised it.

What a CPU cannot run is replaced, each listed in REPLACEMENTS and printed with the verdicts
(design FID-1); none stands in for a rule of the configuration code:

  platform        oracle/blocksize's Sim platform: vLLM's own CudaPlatform with the chip's compute
                  capability (platforms/cuda.py), and its stubs of the compiled extensions, NVML and
                  the GPU-only wheels (oracle/blocksize/stubs.py), with that oracle's facts.
  capability      the compiled capability probes of vllm/_custom_ops.py, which read nothing but the
  probes          capability and the build: their C++ bodies, transcribed for the release image
                  (CUDA 13.2.1, docker/Dockerfile:25; every SM90, SM100 and SM120 kernel family
                  enabled, CMakeLists.txt:817-1061; arch list 7.5 to 12.0, docker/Dockerfile:282):
                    cutlass_scaled_mm_supports_fp8        csrc/quantization/w8a8/cutlass/scaled_mm_entry.cu:148-162
                    cutlass_scaled_mm_supports_block_fp8  scaled_mm_entry.cu:164-177
                    cutlass_group_gemm_supported          scaled_mm_entry.cu:179-198
                    cutlass_scaled_mm_supports_fp4        csrc/quantization/fp4/nvfp4_scaled_mm_entry.cu:73-89
                    mxfp4_experts_quant_supported         csrc/quantization/fp4/mxfp4_experts_quant.cu:405-411, 499-501
  compiled ops    a handle of torch.ops._C (and the other compiled namespaces) that a module takes
                  when it is imported, for a compilation pass to match against: the handle exists, and
                  calling it fails the case as a harness error, so no verdict rests on one. A fake
                  (tracing) kernel vLLM registers for such an op is not registered: nothing is traced.
  device name     CudaPlatform.get_device_name: the chip's name as its driver reports it (the
                  catalog's hardware files cite each), which modules read at import to tell a part.
  model registry  _run_in_subprocess (model_executor/models/registry.py:1679), which inspects a model
                  class in a child process "to avoid initializing CUDA", runs in this process: a CPU
                  has no CUDA to initialize.
  tokenizer       skip_tokenizer_init=True: the catalog holds no tokenizer, and the tokenizer decides
                  nothing of start-up's configuration.

What this does not run is the model's construction (a check vLLM makes only when it builds the
layers is beyond this oracle's depth; the Go test counts a case BLIS refuses for such a cause as
its own class) and the memory profile (no device).

A recording made with --reuse <verdicts> <cases> (a committed recording and the cases it was made over)
copies each verdict whose inputs are unchanged: the vLLM commit, the oracle code this process loads
(provenance harness_sha256), the locked environment (requirements_lock_sha256) and the manifest
(mock_version, oracle/mocks.json), and the case with its chip's facts and its models' configuration hashes.
It records the other cases, so its output is the one a full recording writes, byte for byte; the
nightly engine-agreement job re-records every case and compares.

Usage: python -I oracle/agreement/record.py [--shard I/N | --reuse <verdicts.json[.gz]> <cases.json[.gz]>] <vllm checkout> <cases.json> <catalog dir> <fetched dir> > verdicts.json
"""
import gzip
import hashlib
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPLACEMENTS = [
    ("platform", "oracle/blocksize Sim platform (CudaPlatform at the chip's capability) and its stubs"),
    ("vllm._custom_ops capability probes", "the C++ bodies, transcribed for CUDA 13.2.1 with every SM family built"),
    ("model_executor.models.registry._run_in_subprocess", "runs in this process; a CPU has no CUDA to initialize"),
    ("skip_tokenizer_init=True", "the catalog holds no tokenizer"),
    ("CudaPlatform.device_count", "the node's GPUs, the catalog chip's GPUsPerNode (8 on an HGX board)"),
]
CUDA_VERSION = 13020  # docker/Dockerfile:25, ARG CUDA_VERSION=13.2.1
INPUT_MISSING = re.compile(r"contains custom code which must be executed|does not appear to have a file named|"
                           r"File not found|Should have a `model_type` key|Transformers does not recognize this architecture|"
                           r"params\.json")


def probes():
    """The capability probes' C++ bodies (see the docstring for each source)."""

    def supports_fp8(cap):
        if cap >= 90:
            return CUDA_VERSION >= 12000
        if cap >= 89:
            return CUDA_VERSION >= 12040
        return False

    def supports_block_fp8(cap):
        if cap >= 100:
            return CUDA_VERSION >= 12080
        if cap >= 90:
            return CUDA_VERSION >= 12000
        return False

    def group_gemm(cap):
        if 100 <= cap < 120:
            return CUDA_VERSION >= 12080
        if 90 <= cap < 100:
            return CUDA_VERSION >= 12030
        return False

    def supports_fp4(cap):
        if CUDA_VERSION < 12080:
            return False
        return 100 <= cap < 130

    def mxfp4_experts(cap):
        return 100 <= cap < 120

    return {"cutlass_scaled_mm_supports_fp8": supports_fp8, "cutlass_scaled_mm_supports_block_fp8": supports_block_fp8,
            "cutlass_group_gemm_supported": group_gemm, "cutlass_scaled_mm_supports_fp4": supports_fp4,
            "mxfp4_experts_quant_supported": mxfp4_experts}


class OpHandle:
    """A compiled op's handle: any attribute is another handle, and a call is a harness error."""

    def __init__(self, name):
        self._name = name

    def __getattr__(self, a):
        return OpHandle(self._name + "." + a)

    def __call__(self, *a, **k):
        raise HarnessError("the compiled op %s was called; the oracle has no body for it" % self._name)


class HarnessError(Exception):
    pass


def compiled_namespaces():
    import torch._ops

    real = torch._ops._OpNamespace.__getattr__

    def getattr_(self, op_name):
        try:
            return real(self, op_name)
        except AttributeError:
            if self.name in ("_C", "_C_cache_ops", "_C_custom_ar", "_moe_C", "_rocm_C", "_vllm_fa2_C", "_vllm_fa3_C",
                             "_flashmla_C", "_flashmla_extension_C", "_qutlass_C"):
                return OpHandle("torch.ops.%s.%s" % (self.name, op_name))
            raise

    torch._ops._OpNamespace.__getattr__ = getattr_
    import torch.library

    real_fake = torch.library.register_fake

    def register_fake(op, *a, **k):
        # vLLM registers a fake (tracing) kernel for each compiled op it finds; for an op the oracle has
        # only a handle of, there is none to register, and tracing is never run here.
        name = op if isinstance(op, str) else getattr(op, "_name", "")
        ns, _, base = str(name).partition("::")
        if base:
            try:
                real(getattr(torch.ops, ns), base.split(".")[0])
            except AttributeError:
                return lambda fn=None: fn if fn is not None else (lambda f: f)
        return real_fake(op, *a, **k)

    torch.library.register_fake = register_fake
    if hasattr(torch.library, "impl_abstract"):
        torch.library.impl_abstract = register_fake


def setup(src):
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "blocksize"))
    import oracle as blocksize

    compiled_namespaces()
    v = blocksize.load_vllm(src)
    # The block-size oracle's assumed facts for SM9x (FlashAttention 3 ships in the release image).
    v.stubs.FACTS.update({"fa3_available": True})
    import vllm._custom_ops as ops

    for name, fn in probes().items():
        setattr(ops, name, fn)
    import vllm.model_executor.models.registry as registry

    registry._run_in_subprocess = lambda fn: fn()
    return v


def refusal_site(e):
    for fr in reversed(traceback.extract_tb(e.__traceback__)):
        if "/vllm/" in fr.filename and "/oracle/" not in fr.filename:
            return fr.filename.split("/vllm/", 1)[-1] + ":" + fr.name
    return ""


def run_case(v, case, chip, models):
    from vllm.engine.arg_utils import EngineArgs

    v.Sim.cap = tuple(chip["capability"])
    gpn = chip["gpus_per_node"]
    v.Sim.device_count = classmethod(lambda cls: gpn)  # the node's GPUs, as the catalog states them
    name = chip["device_name"]
    v.Sim.get_device_name = classmethod(lambda cls, device_id=0: name)
    path = os.path.join(models, case["model"])
    args = json.loads(json.dumps(case["args"]).replace("<models>", models))
    out = {"name": case["name"]}
    try:
        EngineArgs(model=path, skip_tokenizer_init=True, **args).create_engine_config()
        out["accepted"] = True
    except ImportError as e:
        out["harness_error"] = "the oracle environment lacks a package: %s" % e
    except HarnessError as e:
        out["harness_error"] = str(e)
    except Exception as e:  # vLLM's own refusal is the answer
        msg = re.sub(re.escape(path) + r"(?![\w.-])", "<model>", str(e)).replace(models, "<models>")
        first = rule_of(msg)
        out.update(accepted=False, type=type(e).__name__, message=first, site=refusal_site(e))
        if INPUT_MISSING.search(msg):
            out = {"name": case["name"], "oracle_input_missing": first}
        elif "failed to be inspected" in msg:
            # The registry could not import the model's module in this environment (its log says why):
            # the environment's gap, not vLLM's verdict.
            out = {"name": case["name"], "oracle_input_missing": "the oracle environment cannot import the model's module: " + first}
    return out


def rule_of(msg):
    """The line of a refusal that states the rule: pydantic's "Value error, ..." line when vLLM's
    configuration classes raised it (the line after pydantic's header), else the first line."""
    lines = [l.strip() for l in msg.splitlines() if l.strip()]
    for l in lines:
        if l.startswith(("Value error, ", "Assertion failed, ")):
            return re.sub(r" \[type=.*$", "", l.split(", ", 1)[1])
    return lines[0] if lines else ""


def materialize(catalog, fetched, models, out):
    missing = []
    for m in models:
        d = os.path.join(out, m)
        os.makedirs(d, exist_ok=True)
        src = os.path.join(catalog, "models", m)
        if os.path.exists(os.path.join(src, "config.json")):
            shutil.copy(os.path.join(src, "config.json"), os.path.join(d, "config.json"))
        elif os.path.exists(os.path.join(src, "config.json.gz")):
            with gzip.open(os.path.join(src, "config.json.gz")) as f, open(os.path.join(d, "config.json"), "wb") as g:
                g.write(f.read())
        elif fetched and os.path.exists(os.path.join(fetched, m, "config.json")):
            shutil.copy(os.path.join(fetched, m, "config.json"), os.path.join(d, "config.json"))
        else:
            missing.append(m)
    return missing


def read_maybe_gz(path):
    with open(path, "rb") as f:
        b = f.read()
    return gzip.decompress(b) if path.endswith(".gz") else b


def harness_sha256():
    """The oracle code this process has loaded: every module under the engine's oracle directory, by
    path and content. A reused verdict needs the same code."""
    root = os.path.dirname(HERE)
    files = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values())
                    if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(root + os.sep)})
    h = hashlib.sha256()
    for f in files:
        with open(f, "rb") as g:
            h.update(os.path.relpath(f, root).encode() + b"\0" + g.read() + b"\0")
    return h.hexdigest()


def environment():
    """The provenance design FID-2 asks of a recording beside its commit: the sha256 of the committed
    oracle/requirements.lock (the environment CI installs and check_lock.py proves) and the version of
    oracle/mocks.json, the manifest of every replacement."""
    root = os.path.dirname(HERE)
    with open(os.path.join(root, "requirements.lock"), "rb") as f:
        lock = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(root, "mocks.json")) as f:
        return {"requirements_lock_sha256": lock, "mock_version": json.load(f)["version"]}


def reusable(paths, spec, commit, harness):
    """The verdicts of a committed recording (paths: its verdicts and its cases) that hold for spec's
    cases, by name: those recorded at this commit by this oracle code over a case whose content, chip
    facts and models' configuration hashes are unchanged."""
    vb, cb = read_maybe_gz(paths[0]), read_maybe_gz(paths[1])
    prov, old = json.loads(vb), json.loads(cb)
    p = prov["provenance"]
    why = None
    if p.get("commit") != commit:
        why = "recorded at %s, not %s" % (p.get("commit"), commit)
    elif p.get("harness_sha256") != harness:
        why = "recorded by other oracle code"
    elif any(p.get(k) != v for k, v in environment().items()):
        why = "recorded in another locked environment or under another manifest"
    elif p.get("cases_sha256") != hashlib.sha256(cb).hexdigest():
        why = "not recorded over the cases given with them"
    if why:
        print("record.py --reuse: no verdict reused, the committed ones were %s" % why, file=sys.stderr)
        return {}

    def key(doc, c):
        return json.dumps([c, doc["chips"].get(c["chip"]), doc["models"].get(c["model"]), doc["models"].get(c.get("drafter"))], sort_keys=True)

    was = {c["name"]: key(old, c) for c in old["cases"]}
    by = {v["name"]: v for v in prov["verdicts"]}
    return {c["name"]: by[c["name"]] for c in spec["cases"] if c["name"] in by and was.get(c["name"]) == key(spec, c)}


_V = None
_SPEC = None
_MODELS = None


def _child(case):
    return run_case(_V, case, _SPEC["chips"][case["chip"]], _MODELS)


def main(argv):
    global _V, _SPEC, _MODELS
    shard = reuse = None
    if len(argv) == 6 and argv[0] == "--shard":
        i, n = (int(x) for x in argv[1].split("/"))
        shard, argv = (i, n), argv[2:]
    elif len(argv) == 7 and argv[0] == "--reuse":
        reuse, argv = argv[1:3], argv[3:]
    if len(argv) != 4:
        print(__doc__.split("Usage:", 1)[1].strip(), file=sys.stderr)
        return 2
    src, cases_path, catalog, fetched = argv
    # vLLM logs to stdout; the verdicts go to the stdout this process was given, the logs to stderr.
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    with open(cases_path, "rb") as f:
        blob = f.read()
    _SPEC = json.loads(blob)
    for k in sorted(os.environ):
        if k.startswith("VLLM_"):
            del os.environ[k]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["VLLM_LOGGING_LEVEL"] = "ERROR"
    commit = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    _MODELS = tempfile.mkdtemp(prefix="agreement-models-")
    missing = materialize(catalog, fetched, sorted(_SPEC["models"]), _MODELS)
    _V = setup(src)
    harness = harness_sha256()
    cases = [c for k, c in enumerate(_SPEC["cases"]) if (shard is None or k % shard[1] == shard[0])
             and c["model"] not in missing and c.get("drafter") not in missing]
    kept = reusable(reuse, _SPEC, commit, harness) if reuse else {}
    run = [c for c in cases if c["name"] not in kept]
    if reuse:
        print("record.py --reuse: %d of %d verdicts reused, %d cases to record" % (len(cases) - len(run), len(cases), len(run)), file=sys.stderr)
    jobs = int(os.environ.get("ORACLE_JOBS", "4"))
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(jobs, maxtasksperchild=1) as pool:
        results = {r["name"]: r for r in pool.map(_child, run, chunksize=1)}
    verdicts = []
    for c in cases:
        res = kept.get(c["name"]) or results[c["name"]]
        if "harness_error" in res:
            print("%s: %s" % (res["name"], res["harness_error"]), file=sys.stderr)
            return 1
        verdicts.append(res)
    shutil.rmtree(_MODELS, ignore_errors=True)
    doc = {"provenance": {"engine": "vllm", "commit": commit, "cases_sha256": hashlib.sha256(blob).hexdigest(),
                          "harness_sha256": harness, **environment(), "no_configuration": missing, "replacements": REPLACEMENTS},
           "verdicts": verdicts}
    if shard is not None:
        doc["shard"] = {"index": shard[0], "of": shard[1]}
    out.write(json.dumps(doc, indent=0, sort_keys=True) + "\n")
    out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
