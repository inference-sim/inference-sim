# Original to blis-vllm.
"""Recorded traces at the KV connector's own interface (design FID-5, §7.6): the scheduler-side
calls a real feature makes on KVConnectorBase_V1.

Each of a representative subset of the offloading scenarios (oracle/fid5_connector_curated.json, one
per behavioural family) runs exactly as oracle/run_offloading.py runs it, while
oracle/connector_interface.py records every scheduler-side call the engine makes on the
OffloadingConnectorScheduler and vLLM's answer. Nothing is replaced
beyond what those runners replace (oracle/mocks.json); the recording only observes.
core/connector/offloading/fid5_connector_test.go replays each trace against the port's Scheduler.

Usage:
    python -I oracle/run_connector_interface.py <vllm checkout> <out dir> <scenario dir>...
    python -I oracle/run_connector_interface.py <vllm checkout> <out dir> <scenario dir>... --check <golden dir>
    python -I oracle/run_connector_interface.py ... --curated <curated.json>
With --check, each trace written must equal the committed one of the same name (its connector
calls), and the golden directory must hold no trace the run did not write. While the golden
directory's <dir>.pending.json beside it waits for an issue, the traces are written to the run's
artifact and nothing is compared (the goldens bootstrap from the first green CI run).

--curated <file> restricts the run to the scenario files named in that committed allowlist
(its "scenarios" array), skipping every other scenario in the directories. The recorded traces
are shape-checked only -- the scheduler-DECISION validation is TestOffloadingAgainstVLLM at the
step level -- so a representative subset still satisfies FID-5 "recorded traces exist at the
interface", and recording every scenario only costs committed bytes against the module-size
ceiling (SUB-13). The generate and --check CI steps pass the SAME allowlist so committed ==
generated. The file documents WHY in its "why" field (oracle/fid5_connector_curated.json).
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIX = "recorded-"
SUFFIX = ".connector.json"


def run_scenario(vllm_root: str, path: str) -> dict:
    sys.path.insert(0, HERE)
    import run_multiconnector  # noqa: E402
    import run_offloading  # noqa: E402
    from connector_interface import ConnectorMonitor  # noqa: E402
    from run_scheduler import provenance  # noqa: E402

    with open(path) as f:
        name = json.load(f)["config"]["connector"]["name"]
    runner = {"OffloadingConnector": run_offloading, "MultiConnector": run_multiconnector}[name]
    if vllm_root not in sys.path:
        sys.path.append(vllm_root)
    with ConnectorMonitor() as mon:
        runner.run_one(vllm_root, path)
    prov = provenance(vllm_root, path)
    prov["kind"] = "recorded"
    return {"provenance": prov, **mon.trace}


def pending(golden_dir: str) -> str | None:
    """<dir>.pending.json beside the golden directory, when the traces wait for an issue: its reason,
    or None. It stands only for the vLLM release it names, and only while no trace is committed
    beside it, as core/connector/offloading/fid5_connector_test.go also checks."""
    path = os.path.normpath(golden_dir) + ".pending.json"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        p = json.load(f)
    import vllm  # noqa: E402

    have = [f for f in os.listdir(golden_dir) if f.endswith(SUFFIX)] if os.path.isdir(golden_dir) else []
    if have:
        raise SystemExit("%s: %d trace(s) committed beside %s; remove it" % (golden_dir, len(have), path))
    if not vllm.__version__.startswith(p["release"].lstrip("v")):
        raise SystemExit(path + " defers the traces for %s, and the oracle runs vLLM %s: record them (%s)"
                         % (p["release"], vllm.__version__, p["waits_for"]))
    return "%s (%s)" % (p["waits_for"], p["why"])


def compare(out_dir: str, golden_dir: str, names: list, prefix: str = PREFIX) -> int:
    """Each trace written equals its golden, and every golden of the prefix was written. While the
    goldens are pending, the traces are written and nothing is compared."""
    why = pending(golden_dir)
    if why is not None:
        print("%d %s trace(s) written to %s; not compared: the goldens are pending until %s"
              % (len(names), prefix.rstrip("-"), out_dir, why))
        return 0
    bad = 0
    for n in names:
        with open(os.path.join(out_dir, n)) as f:
            got = json.load(f)
        gp = os.path.join(golden_dir, n)
        if not os.path.exists(gp):
            print("missing golden %s" % gp)
            bad += 1
            continue
        with open(gp) as f:
            want = json.load(f)
        if got["connector"] != want["connector"]:
            print("%s: the connector calls differ from vLLM's own" % gp)
            bad += 1
    have = os.listdir(golden_dir) if os.path.isdir(golden_dir) else []
    extra = sorted(set(f for f in have if f.startswith(prefix) and f.endswith(SUFFIX)) - set(names))
    for e in extra:
        print("golden %s was not produced by this run" % e)
        bad += 1
    return bad


def curated_set(path: str) -> set:
    """The scenario filenames the committed allowlist names (its "scenarios" array). A run given
    --curated records only these, for the module-size budget (SUB-13); see the file's "why"."""
    with open(path) as f:
        doc = json.load(f)
    names = doc.get("scenarios")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
        raise SystemExit("%s: 'scenarios' must be a non-empty list of scenario filenames" % path)
    return set(names)


def main(argv) -> int:
    check = None
    if "--check" in argv:
        i = argv.index("--check")
        check, argv = argv[i + 1], argv[:i] + argv[i + 2:]
    curated = None
    if "--curated" in argv:
        i = argv.index("--curated")
        curated, argv = curated_set(argv[i + 1]), argv[:i] + argv[i + 2:]
    vllm_root, out_dir, dirs = argv[0], argv[1], argv[2:]
    os.makedirs(out_dir, exist_ok=True)
    names = []
    seen = set()
    for d in dirs:
        for f in sorted(x for x in os.listdir(d) if x.endswith(".json") and not x.endswith(".trace.json")):
            if curated is not None and f not in curated:
                continue
            seen.add(f)
            trace = run_scenario(vllm_root, os.path.join(d, f))
            name = PREFIX + f[:-5] + SUFFIX
            with open(os.path.join(out_dir, name), "w") as fh:
                json.dump(trace, fh, indent=1, sort_keys=True)
            names.append(name)
    if curated is not None and seen != curated:
        missing = sorted(curated - seen)
        raise SystemExit("--curated names %d scenario(s) not found in %s: %s"
                         % (len(missing), ", ".join(dirs), ", ".join(missing)))
    if check:
        bad = compare(out_dir, check, names)
        if bad:
            print("%d recorded connector interface trace(s) differ" % bad)
            return 1
    return 0


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    from fixed_hash_seed import fix_hash_seed  # noqa: E402

    fix_hash_seed(os.path.abspath(__file__), sys.argv[1:])
    sys.exit(main(sys.argv[1:]))
