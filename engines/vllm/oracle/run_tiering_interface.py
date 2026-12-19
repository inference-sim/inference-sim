# Original to blis-vllm.
"""Recorded traces at the offload tiering framework's interfaces (design FID-5, §7.6): the calls a
real feature makes on the ParentManager and SecondaryTierManager.

Each offloading-with-tiers scenario (oracle/scenarios/offloading-tiering, a TieringOffloadingSpec
with an fs/obj secondary tier) runs exactly as oracle/run_offloading.py runs it -- the REAL engine
over the real tier -- while oracle/tiering_interface.py records every decision call the tiering
manager makes on each secondary tier (SecondaryTierManager) and every ParentManager call a tier
makes back into the manager, with vLLM's answer. Nothing is replaced beyond what that runner
replaces (oracle/mocks.json); the recording only observes. core/connector/tiering/fid5_test.go
shape-checks each trace; the tier DECISIONS are validated at the step level by
TestTieringTracesReplayEqual (oracle/run_tiering.py), so a recorded trace is the FID-5 evidence that
those steps are the tiers' OWN interface calls (as the connector's recorded traces are,
oracle/run_connector_interface.py).

An fs/obj tier never calls serve_external_requests back into the parent, so a recorded trace's
"parent" array is empty: the ParentManager evidence is the direct driver's
(oracle/drive_tiering_interface.py). The recorded traces carry the SecondaryTierManager evidence.

Usage:
    python -I oracle/run_tiering_interface.py <vllm checkout> <out dir> <scenario dir>...
    python -I oracle/run_tiering_interface.py <vllm checkout> <out dir> <scenario dir>... --check <golden dir>
With --check, each trace written must equal the committed one of the same name (its parent and tier
calls), and the golden directory must hold no trace the run did not write. While the golden
directory's <dir>.pending.json beside it waits for an issue, the traces are written to the run's
artifact and nothing is compared (the goldens bootstrap from the first green CI run).
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIX = "recorded-"
SUFFIX = ".fid5-tiering.json"


def run_scenario(vllm_root: str, path: str) -> dict:
    sys.path.insert(0, HERE)
    import run_offloading  # noqa: E402
    from run_scheduler import provenance  # noqa: E402
    from tiering_interface import make_monitor  # noqa: E402

    if vllm_root not in sys.path:
        sys.path.append(vllm_root)
    with make_monitor() as mon:
        run_offloading.run_one(vllm_root, path)
    prov = provenance(vllm_root, path)
    prov["kind"] = "recorded"
    return {"provenance": prov, **mon.trace}


def pending(golden_dir: str) -> str | None:
    """<dir>.pending.json beside the golden directory, when the traces wait for an issue: its reason,
    or None. It stands only for the vLLM release it names, and only while no trace is committed
    beside it, as core/connector/tiering/fid5_test.go also checks."""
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
    goldens are pending, the traces are written (to the run's artifact) and nothing is compared."""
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
        for part in ("parent", "tier"):
            if got[part] != want[part]:
                print("%s: the %s calls differ from vLLM's own" % (gp, part))
                bad += 1
    have = os.listdir(golden_dir) if os.path.isdir(golden_dir) else []
    extra = sorted(set(f for f in have if f.startswith(prefix) and f.endswith(SUFFIX)) - set(names))
    for e in extra:
        print("golden %s was not produced by this run" % e)
        bad += 1
    return bad


def main(argv) -> int:
    check = None
    if "--check" in argv:
        i = argv.index("--check")
        check, argv = argv[i + 1], argv[:i] + argv[i + 2:]
    vllm_root, out_dir, dirs = argv[0], argv[1], argv[2:]
    os.makedirs(out_dir, exist_ok=True)
    names = []
    for d in dirs:
        for f in sorted(x for x in os.listdir(d) if x.endswith(".json") and not x.endswith(".trace.json")):
            trace = run_scenario(vllm_root, os.path.join(d, f))
            name = PREFIX + f[:-5] + SUFFIX
            with open(os.path.join(out_dir, name), "w") as fh:
                json.dump(trace, fh, indent=1, sort_keys=True)
            names.append(name)
    if check:
        bad = compare(out_dir, check, names)
        if bad:
            print("%d recorded tiering interface trace(s) differ" % bad)
            return 1
    return 0


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    from fixed_hash_seed import fix_hash_seed  # noqa: E402

    fix_hash_seed(os.path.abspath(__file__), sys.argv[1:])
    sys.exit(main(sys.argv[1:]))
