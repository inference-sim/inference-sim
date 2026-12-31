# Original to blis-sglang.
"""Record SGLang's own verdict on every case of oracle/agreement/cases.json.

Each case runs, in a process of its own, what SGLang runs before it loads weights: ServerArgs(...)
and resolve_once() (python/sglang/srt/server_args.py, the pipeline of arg_groups/pipeline.py),
which validates every argument and loads the model's configuration (configs/model_config.py),
on the chip's CUDA platform restored as oracle/run_serverargs.py restores it (each replacement in
oracle/mocks.json). The verdict is SGLang's: accepted, or refused with its exception type, the
first line of its message (the model's path written "<model>") and the file and function that
raised it.

What this does not run is the model's construction: a check SGLang makes only when it builds the
layers (a head count a tensor width does not divide, for one) is beyond this oracle's depth, and
the Go test counts a case BLIS refuses for such a cause as its own class.

The models are configuration only: the catalog's config.json, or for a model whose licence keeps
the file out of the tree, the file substrate/catalog/scripts/fetch_pinned_configs.py fetched at the
pinned revision and checked against the pinned SHA-256. A model with no configuration has no verdict.

A recording made with --reuse <verdicts> <cases> (a committed recording and the cases it was made over)
copies each verdict whose inputs are unchanged: the SGLang commit, the oracle code this process loads
(provenance harness_sha256), the locked environment (requirements_lock_sha256) and the manifest
(mock_version, oracle/mocks.json), and the case with its chip's facts and its models' configuration hashes.
It records the other cases, so its output is the one a full recording writes, byte for byte; the
nightly engine-agreement job re-records every case and compares.

Usage: python -I oracle/agreement/record.py [--shard I/N | --reuse <verdicts.json[.gz]> <cases.json[.gz]>] <sglang checkout> <cases.json> <catalog dir> <fetched dir> > verdicts.json
"""
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ORACLE = os.path.dirname(HERE)
# Refusals that say the oracle's copy of the checkpoint lacks a file the real one has (the vendor's
# own configuration code, a Mistral-format params.json, a config.json the catalog states only in
# part). They are not SGLang's verdict on the scenario: the case is recorded as having none, with
# the reason, and the Go test counts it as unrecorded.
INPUT_MISSING = re.compile(r"contains custom code which must be executed|does not appear to have a file named|"
                           r"File not found <model>|Should have a `model_type` key|Transformers does not recognize this architecture")


def materialize(catalog, fetched, models, out):
    """out/<model>/config.json for each model whose configuration is had; the names without one."""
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


def warm_torch(case, child):
    """Import, here, the torch modules a case imports lazily (torch.distributed.tensor's operator
    registrations, inductor, dynamo: most of a case's time). A probe process runs the case and
    names them; its answer is discarded. torch's modules do not depend on the case, and SGLang's and
    transformers' are left to each case to import, so a case's answer is what it is in a fresh
    process."""
    import importlib
    before = set(sys.modules)
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        try:
            child(case)
        except BaseException:
            pass
        new = [m for m in list(sys.modules) if m not in before and (m == "torch" or m.startswith("torch."))]
        with os.fdopen(w, "w") as f:
            json.dump(new, f)
        os._exit(0)
    os.close(w)
    with os.fdopen(r) as f:
        names = json.load(f)
    os.waitpid(pid, 0)
    for m in names:
        try:
            importlib.import_module(m)
        except Exception:
            pass


def by_chip(cases, chips, child, forkpool, run_serverargs):
    """child(case) for every case, in case order, each in a process forked from one that has done for
    the case's chip what a fresh process does before the case: the CUDA stubs, the chip's platform,
    and the import of SGLang's argument code. Each case's process state is still that of a fresh
    process for its chip, and independent of the other cases; SGLang is imported once a chip, not
    once a case (an import is most of a case's time)."""
    answers = [None] * len(cases)
    for chip in sorted({c["chip"] for c in cases}):
        idx = [i for i, c in enumerate(cases) if c["chip"] == chip]
        fd, path = tempfile.mkstemp(prefix="agreement-chip-")
        os.close(fd)
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                run_serverargs.stub_cuda_packages()
                run_serverargs.restore_cuda(chips[chip])
                from sglang.srt.arg_groups.model_override_base import resolved_view  # noqa: F401
                from sglang.srt.server_args import ServerArgs  # noqa: F401
                warm_torch(cases[idx[0]], child)
                res = forkpool.run([cases[i] for i in idx], child)
                with open(path, "w") as f:
                    json.dump(res, f)
                code = 0
            except BaseException:
                import traceback
                traceback.print_exc()
            finally:
                os._exit(code)
        os.waitpid(pid, 0)
        try:
            with open(path) as f:
                res = json.load(f)
        except (OSError, ValueError):
            res = [{"name": cases[i]["name"], "harness_error": "the %s process gave no answers" % chip} for i in idx]
        os.remove(path)
        for i, r in zip(idx, res):
            answers[i] = r
    return answers


def read_maybe_gz(path):
    with open(path, "rb") as f:
        b = f.read()
    return gzip.decompress(b) if path.endswith(".gz") else b


def load_harness():
    """Import, in this process, every oracle module the cases run, so harness_sha256 hashes it:
    forkpool and run_serverargs, and stubs, which only the forked children import
    (run_serverargs.stub_cuda_packages); importing it installs nothing. Needs ORACLE on sys.path."""
    import forkpool
    import run_serverargs
    import stubs  # noqa: F401
    return forkpool, run_serverargs


def harness_files():
    """The oracle code this process has loaded: every module under the engine's oracle directory."""
    return sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values())
                   if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(ORACLE + os.sep)})


def harness_sha256():
    """harness_files by path and content. A reused verdict needs the same code."""
    h = hashlib.sha256()
    for f in harness_files():
        with open(f, "rb") as g:
            h.update(os.path.relpath(f, ORACLE).encode() + b"\0" + g.read() + b"\0")
    return h.hexdigest()


def environment():
    """The provenance design FID-2 asks of a recording beside its commit: the sha256 of the committed
    oracle/requirements.lock (the environment CI installs and check_lock.py proves) and the version of
    oracle/mocks.json, the manifest of every replacement."""
    root = ORACLE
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


def main(argv):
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
    sys.path.insert(0, os.path.realpath(os.path.join(src, "python")))
    sys.path.insert(0, ORACLE)
    with open(cases_path, "rb") as f:
        blob = f.read()
    spec = json.loads(blob)
    for k in sorted(os.environ):
        if k.startswith(("SGLANG_", "SGL_")):
            del os.environ[k]
    commit = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    tmp = tempfile.mkdtemp(prefix="agreement-models-")
    missing = materialize(catalog, fetched, sorted(spec["models"]), tmp)
    forkpool, run_serverargs = load_harness()

    only = None
    if os.environ.get("AGREEMENT_ONLY"):  # a JSON list of case names: record those alone (the per-PR subset)
        with open(os.environ["AGREEMENT_ONLY"]) as f:
            only = set(json.load(f))
    cases = [c for k, c in enumerate(spec["cases"]) if (shard is None or k % shard[1] == shard[0])
             and c["model"] not in missing and (only is None or c["name"] in only)]
    harness = harness_sha256()
    kept = reusable(reuse, spec, commit, harness) if reuse else {}
    run = [c for c in cases if c["name"] not in kept]
    if reuse:
        print("record.py --reuse: %d of %d verdicts reused, %d cases to record" % (len(cases) - len(run), len(cases), len(run)), file=sys.stderr)

    def child(case):
        run_serverargs.stub_cuda_packages()
        try:
            case = json.loads(json.dumps(case).replace("<models>", tmp))  # a drafter's path, in the oracle's model directory
            return run_serverargs.run_case(case, spec["chips"][case["chip"]], tmp)
        except ImportError:
            raise  # the environment lacks a package SGLang imports: the harness's fault, never a verdict
        except Exception as e:  # ServerArgs(...) itself refused: SGLang's verdict as much as resolve_once's
            path = os.path.join(tmp, case["model"])
            msg = str(e).replace(path, "<model>")
            return {"name": case["name"], "refused": {"type": type(e).__name__, "message": msg.splitlines()[0] if msg else ""},
                    "refused_at": run_serverargs.refusal_site(e)}

    verdicts = []
    answers = dict(zip((c["name"] for c in run), by_chip(run, spec["chips"], child, forkpool, run_serverargs)))
    for case in cases:
        if case["name"] in kept:
            verdicts.append(kept[case["name"]])
            continue
        res = answers[case["name"]]
        if "harness_error" in res:
            print("%s: %s" % (case["name"], res["harness_error"]), file=sys.stderr)
            return 1
        if res.get("refused", {}).get("type") in ("ImportError", "ModuleNotFoundError"):
            print("%s: the oracle environment lacks a package: %s" % (case["name"], res["refused"]["message"]), file=sys.stderr)
            return 1
        v = {"name": case["name"], "accepted": "refused" not in res}
        if "refused" in res and INPUT_MISSING.search(res["refused"]["message"]):
            v = {"name": case["name"], "oracle_input_missing": res["refused"]["message"]}
        elif "refused" in res:
            v["type"] = res["refused"]["type"]
            v["message"] = res["refused"]["message"]
            v["site"] = res.get("refused_at", "")
        verdicts.append(v)
    shutil.rmtree(tmp, ignore_errors=True)
    doc = {"provenance": {"engine": "sglang", "commit": commit, "cases_sha256": hashlib.sha256(blob).hexdigest(),
                          "harness_sha256": harness, **environment(), "no_configuration": missing},
           "verdicts": verdicts}
    if shard is not None:
        doc["shard"] = {"index": shard[0], "of": shard[1]}
    sys.stdout.write(json.dumps(doc, indent=0, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
