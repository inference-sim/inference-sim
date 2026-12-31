# Original to blis-vllm.
"""Direct traces at the KV offload interfaces (design FID-5, §7.6): calls no feature makes.

A sequence (oracle/scenarios-fid5/*.json) is a list of calls this driver makes itself on vLLM's
own classes: on an OffloadingManager that a spec built (CPUOffloadingSpec, or TieringOffloadingSpec
with no secondary tiers, whose manager forwards to its CPU primary tier), or on an LRUCachePolicy
alone. The orderings are ones the connector never makes: a failed store, a touch, a reset in the
middle of a request, a request finished twice or never seen, a store with every chunk pinned, a
store miss reported for a resident key. oracle/kv_interfaces.py records the calls at the interface
and vLLM's answers, in the format the recorded traces use, and core/connector/offloading/
fid5_test.go replays them against the port.

A sequence:
    {"description": "...",
     "spec": {"name": "CPUOffloadingSpec", "cpu_bytes_to_use": n, "worker_kv_bytes_per_block": n,
              "world_size": n, "blocks_per_chunk": n, "extra": {...},
              "max_model_len": n, "window_chunks": [n or null, ...]},   (or "policy": {"capacity": n})
     "calls": [{"m": "<method>", "ctx": "<request>", "key": "<label>", "keys": [...], ...}, ...]}
A key label "name" or "name/<group>" is the OffloadKey sha256(name) + the group as 4 big-endian
bytes (make_offload_key, vllm/v1/kv_offload/base.py:39-41@3b3ffc97). Besides the interface methods a
sequence may "pos" (set a key's end position on a request, as the scheduler does), and, for a policy
alone, "ref" (set a chunk's ref_cnt, as the manager does). A policy "insert" names the storing
request ("ctx"), as the manager does. call_manager lists the manager calls at the pin.

Usage:
    python -I oracle/drive_kv_interfaces.py <vllm checkout> <sequence dir> <out dir> [--check <golden dir>]
"""

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIX = "direct-"


def key_of(label: str) -> bytes:
    name, _, group = label.partition("/")
    return hashlib.sha256(name.encode()).digest() + int(group or 0).to_bytes(4, "big")


def offloading_config(spec: dict, name: str):
    from vllm.v1.kv_offload.config import (
        OffloadingCacheConfig,
        OffloadingConfig,
        OffloadingGroupConfig,
        OffloadingModelConfig,
        OffloadingParallelConfig,
    )
    extra = dict(spec.get("extra") or {})
    extra["spec_name"] = spec["name"]
    extra["cpu_bytes_to_use"] = spec["cpu_bytes_to_use"]
    world = spec.get("world_size", 1)
    # One full-attention group unless the sequence states its groups (a window in chunks, or null).
    groups = tuple(OffloadingGroupConfig(tokens_per_block=16, layer_names=("layer.%d" % i,), group_id=i,
                                         sliding_window_size_in_chunks=w)
                   for i, w in enumerate(spec.get("window_chunks", [None])))
    return OffloadingConfig(
        groups=groups,
        worker_kv_bytes_per_block=spec["worker_kv_bytes_per_block"],
        enable_kv_cache_events=bool(spec.get("enable_kv_cache_events", False)),
        extra_config=extra,
        engine_id="blis-fid5-" + name,
        model=OffloadingModelConfig(name="blis-fid5", dtype="float16", max_model_len=spec.get("max_model_len", 0)),
        cache=OffloadingCacheConfig(tokens_per_hash=16, blocks_per_chunk=spec.get("blocks_per_chunk", 1)),
        # One node holds every worker, as vLLM's own tests build it (tests/v1/kv_offload/conftest.py:75-89@3b3ffc97;
        # local_world_size from df763962fc "[KV Offload] Give each rank its own CPU region outside the
        # replicated layout (#59547)").
        parallel=OffloadingParallelConfig(rank=0, world_size=world, local_world_size=world, tp_size=world,
                                          pp_size=1, pcp_size=1, dcp_size=1,
                                          data_parallel_index=0, data_parallel_size=1, data_parallel_rank_local=None,
                                          is_parallelism_agnostic=False),
    )


def run_sequence(vllm_root: str, path: str) -> dict:
    if vllm_root not in sys.path:
        sys.path.append(vllm_root)
    sys.path.insert(0, HERE)
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
    from kv_interfaces import Monitor  # noqa: E402
    from run_scheduler import provenance  # noqa: E402
    from vllm.v1.kv_offload.base import ReqContext, ScheduleEndContext  # noqa: E402
    from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus  # noqa: E402
    from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy  # noqa: E402
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory  # noqa: E402

    with open(path) as f:
        sq = json.load(f)
    name = os.path.basename(path)[:-5]
    ctxs: dict = {}
    chunks: dict = {}
    policy_kind = sq.get("policy", {}).get("kind", "lru") if "policy" in sq else None

    def ctx(c: dict):
        return ctxs.setdefault(c["ctx"], ReqContext(req_id=c["ctx"]))

    def ks(c: dict) -> list:
        return [key_of(k) for k in c["keys"]]

    with Monitor() as mon:
        if "spec" in sq:
            spec = OffloadingSpecFactory.create_spec(offloading_config(sq["spec"], name))
            target = spec.get_manager()
        elif policy_kind == "arc":
            from vllm.v1.kv_offload.cpu.policies.arc import ARCCachePolicy  # noqa: E402
            target = ARCCachePolicy(cache_capacity=sq["policy"]["capacity"])
        else:
            target = LRUCachePolicy(cache_capacity=sq["policy"]["capacity"])
        try:
            for c in sq["calls"]:
                m = c["m"]
                if m == "pos":
                    ctx(c).set_offload_key_position(key_of(c["key"]), c["pos"])
                elif m == "ref":
                    chunks[c["key"]].ref_cnt = c["ref"]
                elif "spec" in sq:
                    call_manager(target, m, c, ctx, ks, ScheduleEndContext)
                else:
                    call_policy(target, m, c, ctx, ks, chunks, ChunkStatus)
        finally:
            if "spec" in sq:
                target.shutdown()
    prov = provenance(vllm_root, path)
    prov["kind"] = "direct"
    trace = {"provenance": prov, **mon.trace}
    # The ARC policy needs its cache capacity and name to replay (the Go port builds newARC(capacity));
    # LRU needs neither, so these are recorded only for a non-default policy, leaving the LRU-alone and
    # manager traces byte-identical.
    if policy_kind is not None and policy_kind != "lru":
        trace["policy_kind"] = policy_kind
        trace["policy_capacity"] = sq["policy"]["capacity"]
    return trace


def call_manager(mgr, m: str, c: dict, ctx, ks, ScheduleEndContext) -> None:
    """One call at the OffloadingManager interface (vllm/v1/kv_offload/base.py:376-596@3b3ffc97).
    "on_step_end" completes its "transfers" (each {"ctx", "keys", "trigger": a StoreTrigger name, or
    null for a load, "success"}); a prepare_store's "trigger" defaults to ON_COMPUTE, the eager store
    the connector makes; an on_schedule_end's "live" names the requests whose committed plan stays
    live (025fef082a). touch has no counterpart at the pin (5d55ef1590)."""
    from vllm.v1.kv_offload.base import CompletedTransfer, StepEndContext, StoreTrigger  # noqa: E402

    if m == "lookup":
        mgr.lookup(key_of(c["key"]), ctx(c))
    elif m == "commit_hits":
        mgr.commit_hits(ks(c), ctx(c))
    elif m == "prepare_load":
        mgr.prepare_load(ks(c), ctx(c))
    elif m == "prepare_store":
        mgr.prepare_store(ks(c), ctx(c), trigger=StoreTrigger[c.get("trigger", "ON_COMPUTE")])
    elif m == "on_step_end":
        mgr.on_step_end(StepEndContext(transfers=tuple(
            CompletedTransfer(keys=ks(t), req_context=ctx(t),
                              trigger=None if t.get("trigger") is None else StoreTrigger[t["trigger"]],
                              success=t.get("success", True))
            for t in c.get("transfers", []))))
    elif m in ("on_new_request", "on_request_finished"):
        getattr(mgr, m)(ctx(c))
    elif m == "on_schedule_end":
        mgr.on_schedule_end(ScheduleEndContext(new_req_ids=c.get("new", []), preempted_req_ids=c.get("preempted", []),
                                               live_plan_req_ids=c.get("live", [])))
    elif m in ("on_workers_ready", "reset_cache", "on_reset_flushed", "config_info"):
        getattr(mgr, m)()
    elif m == "touch":
        raise SystemExit("manager call touch: vLLM removed it (5d55ef1590 \"[KV Offload] Remove unused touch from "
                         "CachePolicy and OffloadingManager (#63900)\"); the sequence cannot be expressed at the pin")
    else:
        raise SystemExit("unknown manager call %r" % m)


def call_policy(pol, m: str, c: dict, ctx, ks, chunks: dict, ChunkStatus) -> None:
    if m == "insert":
        ch = ChunkStatus(c["chunk"]["id"])
        ch.ref_cnt = c["chunk"].get("ref", -1)
        chunks[c["key"]] = ch
        pol.insert(key_of(c["key"]), ch, ctx(c))
    elif m in ("get", "remove", "mark_evictable", "mark_non_evictable"):
        getattr(pol, m)(key_of(c["key"]))
    elif m in ("on_store_miss", "on_request_access"):
        getattr(pol, m)(ks(c), ctx(c))
    elif m == "on_request_finished":
        groups = tuple(tuple(key_of(k) for k in g) for g in c["groups"])
        # ARC needs the insertion-only and reused sets; the LRU policy ignores them, and a sequence
        # that omits them (every pre-ARC one) passes empty sets, exactly as before.
        insertion_only = {key_of(k) for k in c.get("insertion_only", [])}
        reused = {key_of(k) for k in c.get("reused", [])}
        pol.on_request_finished(groups, insertion_only, reused, ctx(c))
    elif m == "evict":
        pol.evict(c["n"], {key_of(k) for k in c.get("protected", [])})
    elif m == "clear":
        pol.clear()
    elif m == "touch":
        raise SystemExit("policy call touch: vLLM removed it (5d55ef1590 \"[KV Offload] Remove unused touch from "
                         "CachePolicy and OffloadingManager (#63900)\"); the sequence cannot be expressed at the pin")
    else:
        raise SystemExit("unknown policy call %r" % m)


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
        name = PREFIX + f[:-5] + ".fid5.json"
        with open(os.path.join(out_dir, name), "w") as fh:
            json.dump(trace, fh, indent=1, sort_keys=True)
        names.append(name)
    if check:
        sys.path.insert(0, HERE)
        import run_kv_interfaces  # noqa: E402
        bad = run_kv_interfaces.compare(out_dir, check, names, PREFIX)
        if bad:
            print("%d direct interface trace(s) differ" % bad)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
