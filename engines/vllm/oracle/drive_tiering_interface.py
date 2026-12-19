# Original to blis-vllm.
"""FID-5 direct-interface oracle for the offload tiering framework (design §7.6): drive the REAL
vLLM ParentManager and SecondaryTierManager DIRECTLY at their interfaces, in orderings no feature
makes.

A recorded trace (oracle/run_tiering_interface.py) is the tier calls a real engine step makes, in
the order the tiering manager makes them -- and an fs/obj tier never calls back into the parent, so
a recorded trace carries no ParentManager call. A direct trace is a sequence this driver makes
itself: it builds a TieringOffloadingManager with a secondary tier from a bare config (as
oracle/drive_kv_interfaces.py builds the CPU manager), takes a _SecondaryTierFacingParent handle,
and drives the parent and the tier directly -- a tier lookup with no prior store, a parent claim of
absent keys with promote off, a request finished on a tier that never saw it, has_pending_work
asked on an idle tier, config_info and get_stats on a cold tier. Recorded traces keep the call mix
realistic; direct traces test the cold contract of each interface method.

The sequences are COLD (empty secondary tier, empty CPU primary): every traced decision resolves on
request state, keys and config alone, so core/connector/tiering/fid5_test.go replays each call
against a fresh port independently (no accumulated transport state), exactly as
oracle/drive_connector.py's cold sequences replay against a fresh connector. The hot, stateful
cross-tier decisions (claim_hits promoting, a cascade, a tier serving a peer) are validated at the
step level by TestTieringTracesReplayEqual (oracle/run_tiering.py), not re-replayed here.

Nothing in vLLM is replaced or written to beyond what oracle/run_tiering.py lists (oracle/mocks.json);
the fs tier runs its own code over a real directory, and the cold ops submit no transfer, so no
byte movement happens. oracle/tiering_interface.py records the calls and vLLM's answers.

The drive loop is guarded: on any exception the traceback and how far it got are recorded, so a
dispatch reports the whole sequence or the exact failing op. A guarded trace is never silently
accepted -- oracle-vllm.yml replays every sequence with --check against the committed golden, so a
trace that carries a traceback (or stops short) differs from the clean golden and fails the gate.

A sequence (oracle/scenarios-fid5-tiering/*.json):
    {"description": "...",
     "spec": {as oracle/drive_kv_interfaces.py, with "extra": {"secondary_tiers": [{"type": "fs", ...}]}},
     "ops": [{"op": "tier_lookup"|"tier_new_request"|"tier_request_finished"|"tier_report_demand"|
                    "tier_serve_external"|"tier_schedule_end"|"tier_has_pending_work"|
                    "tier_take_events"|"tier_config_info"|"tier_get_stats"|
                    "parent_new_request"|"parent_lookup"|"parent_claim"|"parent_request_finished"|
                    "parent_on_demand",
              "tier": 0, "ctx": "a", "key": "k1", "keys": [...], "promote": false,
              "new": [...], "preempted": [...], "live": [...]}, ...]}
A tier's "root_dir" that starts "@root" is under a fresh directory for the sequence. A key label is
sha256(name) + the group as 4 big-endian bytes (oracle/drive_kv_interfaces.py key_of).

Usage:
    python -I oracle/drive_tiering_interface.py <vllm checkout> <sequence dir> <out dir> [--check <golden dir>]
"""

import json
import os
import shutil
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # python -I drops the script dir; the sibling imports need HERE
PREFIX = "direct-"
SUFFIX = ".fid5-tiering.json"


def build(vllm_root: str, spec_in: dict, name: str, root: str):
    """The real TieringOffloadingManager and its secondary tiers, from a bare config as
    oracle/run_tiering.py builds them. Returns (manager, parent handles per tier, spec)."""
    from drive_kv_interfaces import offloading_config  # noqa: E402
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory  # noqa: E402
    from vllm.v1.kv_offload.tiering.manager import _SecondaryTierFacingParent  # noqa: E402

    sp = json.loads(json.dumps(spec_in))
    for t in sp.get("extra", {}).get("secondary_tiers", []):
        if str(t.get("root_dir", "")).startswith("@root"):
            t["root_dir"] = root + t["root_dir"][len("@root"):]
    spec = OffloadingSpecFactory.create_spec(offloading_config(sp, name))
    mgr = spec.get_manager()
    parents = [_SecondaryTierFacingParent(mgr, i) for i in range(len(mgr.secondary_tiers))]
    return mgr, parents, spec


def run_sequence(vllm_root: str, path: str) -> dict:
    if vllm_root not in sys.path:
        sys.path.append(vllm_root)
    sys.path.insert(0, HERE)
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
    from drive_kv_interfaces import key_of  # noqa: E402
    from run_scheduler import provenance  # noqa: E402
    from run_tiering import tier_header  # noqa: E402
    from tiering_interface import make_monitor  # noqa: E402
    from vllm.v1.kv_offload.base import ReqContext, ScheduleEndContext  # noqa: E402

    with open(path) as f:
        sq = json.load(f)
    name = os.path.basename(path)[:-5]
    root = tempfile.mkdtemp(prefix="blis-fid5-tiering-")
    ctxs: dict = {}

    def ctx(c: dict):
        return ctxs.setdefault(c["ctx"], ReqContext(req_id=c["ctx"]))

    def ks(c: dict) -> list:
        return [key_of(k) for k in c["keys"]]

    prov = provenance(vllm_root, path)
    prov["kind"] = "direct"
    drive = {"reached": "start"}
    try:
        mgr, parents, spec = build(vllm_root, sq["spec"], name, root)
    except Exception:
        return {"provenance": prov, "drive": {"reached": "build", "traceback": traceback.format_exc()},
                "tiers": [], "parent": [], "tier": []}

    mon = make_monitor()
    mon.use_tiers(mgr.secondary_tiers)
    try:
        with mon:
            try:
                for i, op in enumerate(sq.get("ops", [])):
                    drive["reached"] = f"op[{i}]:{op.get('op')}"
                    drive_op(op, mgr, parents, ctx, ks, key_of, ScheduleEndContext)
            except Exception:
                drive["traceback"] = traceback.format_exc()
        tiers = [tier_header(t) for t in mgr.secondary_tiers]
        build_info = {"num_chunks": int(spec.num_chunks), "kv_bytes_per_chunk": int(spec.kv_bytes_per_chunk),
                      "blocks_per_chunk": int(spec.blocks_per_chunk),
                      "max_model_len": int(spec.config.model.max_model_len),
                      "groups": [{"tokens_per_block": int(g.tokens_per_block),
                                  "window_chunks": g.sliding_window_size_in_chunks} for g in spec.config.groups]}
    finally:
        try:
            mgr.shutdown()
        finally:
            shutil.rmtree(root, ignore_errors=True)
    return {"provenance": prov, "drive": drive, "build": build_info, "tiers": tiers, **mon.trace}


def drive_op(op, mgr, parents, ctx, ks, key_of, ScheduleEndContext) -> None:
    kind = op["op"]
    if kind.startswith("parent_"):
        parent = parents[op.get("tier", 0)]
        # The parent handle forwards to the manager, which assumes its lock is held (as it is inside
        # serve_external_requests). The manager methods do not re-acquire that lock.
        with mgr.lock:
            if kind == "parent_new_request":
                parent.on_new_request(ctx(op))
            elif kind == "parent_lookup":
                parent.lookup(key_of(op["key"]), ctx(op))
            elif kind == "parent_claim":
                parent.claim_hits(ks(op), ctx(op), promote=bool(op.get("promote", False)))
            elif kind == "parent_request_finished":
                parent.on_request_finished(ctx(op))
            elif kind == "parent_on_demand":
                import time  # noqa: E402
                parent.on_demand(ks(op), time.monotonic())
            else:
                raise ValueError(f"unknown parent op {kind!r}")
        return
    tier = mgr.secondary_tiers[op.get("tier", 0)]
    # A tier method is normally called under the manager lock; a cold tier acquires its own lock as
    # needed, so the driver does not hold it here (that would deadlock a tier that re-acquires it).
    if kind == "tier_new_request":
        tier.on_new_request(ctx(op))
    elif kind == "tier_lookup":
        tier.lookup(key_of(op["key"]), ctx(op))
    elif kind == "tier_request_finished":
        tier.on_request_finished(ctx(op))
    elif kind == "tier_report_demand":
        tier.report_demand(parents[op.get("tier", 0)])
    elif kind == "tier_serve_external":
        tier.serve_external_requests(parents[op.get("tier", 0)])
    elif kind == "tier_schedule_end":
        tier.on_schedule_end(ScheduleEndContext(new_req_ids=op.get("new", []),
                                                preempted_req_ids=op.get("preempted", []),
                                                live_plan_req_ids=op.get("live", [])))
    elif kind == "tier_has_pending_work":
        tier.has_pending_work()
    elif kind == "tier_take_events":
        list(tier.take_events())
    elif kind == "tier_config_info":
        tier.config_info()
    elif kind == "tier_get_stats":
        tier.get_stats()
    else:
        raise ValueError(f"unknown tier op {kind!r}")


def main(argv) -> int:
    check = None
    if "--check" in argv:
        i = argv.index("--check")
        check, argv = argv[i + 1], argv[:i] + argv[i + 2:]
    vllm_root, seq_dir, out_dir = argv
    os.makedirs(out_dir, exist_ok=True)
    names = []
    for f in sorted(x for x in os.listdir(seq_dir) if x.endswith(".json")):
        trace = run_sequence(vllm_root, os.path.join(seq_dir, f))
        name = PREFIX + f[:-5] + SUFFIX
        with open(os.path.join(out_dir, name), "w") as fh:
            json.dump(trace, fh, indent=1, sort_keys=True)
        names.append(name)
    if check:
        sys.path.insert(0, HERE)
        import run_tiering_interface  # noqa: E402
        bad = run_tiering_interface.compare(out_dir, check, names, PREFIX)
        if bad:
            print("%d direct tiering interface trace(s) differ" % bad)
            return 1
    return 0


if __name__ == "__main__":
    # A job's keys are a set of OffloadKey vLLM walks (fixed_hash_seed.py): a fixed seed keeps the
    # recorded keys and ids stable from one run to the next.
    sys.path.insert(0, HERE)
    from fixed_hash_seed import fix_hash_seed  # noqa: E402

    fix_hash_seed(os.path.abspath(__file__), sys.argv[1:])
    sys.exit(main(sys.argv[1:]))
