# Original to blis-vllm.
"""FID-5 direct-interface oracle for the KV connector (design §7.6): drive the REAL vLLM
OffloadingConnectorScheduler DIRECTLY at its own interface, in orderings no feature makes.

A recorded trace (oracle/run_connector_interface.py) is the connector calls a real engine step
makes, in the order the engine makes them. A direct trace is a sequence this driver makes itself:
on_new_request / get_num_new_matched_tokens / update_state_after_alloc / request_finished /
has_pending_push_work called in orderings the engine never produces — a request matched twice, a
request finished before it was ever matched, has_pending_push_work asked after a finish, a request
finished that the scheduler never saw. Recorded traces keep the call mix realistic; direct traces
test the contract itself.

Unlike the OffloadingManager/CachePolicy interfaces (oracle/drive_kv_interfaces.py), the connector
scheduler is NOT CPU-constructible from a bare config: OffloadingConnectorScheduler.__init__ needs a
VllmConfig and a KVCacheConfig (scheduler.py:330-336@3b3ffc97), and its _core_block_ids is bound by
the connector to the live Scheduler's KV cache manager. So this driver builds the REAL Scheduler on
CPU the way oracle/run_offloading.py does (build_config -> create_scheduler, the create_vllm_config
helper's objects), takes scheduler.connector.connector_scheduler, and drives THAT object at its
interface — the same object a real step drives, but through this driver's op sequence rather than the
engine loop. Nothing beyond what oracle/run_offloading.py lists in oracle/mocks.json is replaced
(FID-1); the GPU and worker never run in a direct sequence.

oracle/connector_interface.py records the calls at the interface and vLLM's answers, in the format
the recorded traces use, and core/connector/offloading/fid5_connector_test.go replays them against
the port's Scheduler.

The drive loop is guarded: on any exception the traceback and how far it got are recorded in the
trace, so a dispatch reports the whole sequence or the exact failing op rather than dying on the
first bad one. A guarded trace is never silently accepted — oracle-vllm.yml replays every sequence
with --check against the committed golden, so a trace that carries a traceback (or stops short of
its ops) differs from the clean golden and fails the gate. build_connector_meta (which needs a full
SchedulerOutput) is driven only when the sequence states it; the per-request methods are driven
directly.

A sequence (oracle/scenarios-fid5-connector/*.json):
    {"description": "...",
     "config": {<an offloading scenario config: connector, block sizes, num_blocks, ...>},
     "requests": [{"id": ID, "prompt": [token...], "max_tokens": N}, ...],
     "ops": [{"op": "arrive"|"match"|"alloc"|"finish"|"pending", "req": ID, ...}, ...]}

Usage:
    python -I oracle/drive_connector.py <vllm checkout> <sequence dir> <out dir> [--check <golden dir>]
"""

import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # python -I drops the script dir from sys.path; the sibling imports need HERE
PREFIX = "direct-"
SUFFIX = ".connector.json"


def build(vllm_root: str, cfg: dict):
    """The real Scheduler and its OffloadingConnectorScheduler, as oracle/run_offloading.py builds
    vLLM's. Returns (scheduler, connector_scheduler, helpers module, vLLM Request class)."""
    if vllm_root not in sys.path:
        sys.path.append(vllm_root)
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
    sys.path.insert(0, HERE)
    import run_offloading  # noqa: E402

    import tests.v1.kv_connector.unit.utils as helpers  # noqa: E402
    from vllm.utils.hashing import sha256  # noqa: E402
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash  # noqa: E402
    from vllm.v1.request import Request  # noqa: E402

    model = os.environ.get("ORACLE_MODEL", "facebook/opt-125m")
    vllm_config = run_offloading.build_config(cfg, model)
    scheduler = run_offloading.create_scheduler(helpers, cfg, vllm_config)
    cs = scheduler.connector.connector_scheduler
    init_none_hash(sha256)
    hasher = get_request_block_hasher(scheduler.hash_block_size, sha256,
                                      scheduler.vllm_config.num_hash_lookahead_tokens)
    return scheduler, cs, Request, hasher


def make_request(Request, hasher, r: dict, arrival: float):
    from vllm.sampling_params import SamplingParams  # noqa: E402

    params = SamplingParams(max_tokens=int(r.get("max_tokens", 1 << 20)))
    return Request(request_id=r["id"], prompt_token_ids=list(r["prompt"]), sampling_params=params,
                   pooling_params=None, arrival_time=arrival, priority=int(r.get("priority", 0)),
                   block_hasher=hasher)


def run_sequence(vllm_root: str, path: str) -> dict:
    from connector_interface import ConnectorMonitor  # noqa: E402
    from run_scheduler import provenance  # noqa: E402

    with open(path) as f:
        sq = json.load(f)
    scheduler, cs, Request, hasher = build(vllm_root, sq["config"])
    by_id = {r["id"]: r for r in sq["requests"]}
    reqs: dict = {}
    prov = provenance(vllm_root, path)
    prov["kind"] = "direct"

    drive = {"reached": "start"}
    mon = ConnectorMonitor()
    try:
        with mon:
            for i, op in enumerate(sq.get("ops", [])):
                drive["reached"] = f"op[{i}]:{op.get('op')}"
                kind = op["op"]
                if kind == "arrive":
                    r = make_request(Request, hasher, by_id[op["req"]], float(i))
                    reqs[op["req"]] = r
                    cs.on_new_request(r)
                elif kind == "match":
                    cs.get_num_new_matched_tokens(reqs[op["req"]], int(op.get("num_computed_tokens", 0)))
                elif kind == "alloc":
                    # Allocate real GPU blocks through the Scheduler's KV cache manager, then offer
                    # them to the connector's update_state_after_alloc, as the engine does after it
                    # allocates (scheduler.py:1292@3b3ffc97).
                    req = reqs[op["req"]]
                    blocks = scheduler.kv_cache_manager.allocate_slots(
                        req, num_new_tokens=int(op.get("tokens", len(req.prompt_token_ids))),
                        num_new_computed_tokens=int(op.get("num_computed_tokens", 0)))
                    cs.update_state_after_alloc(req, blocks, int(op.get("num_external_tokens", 0)))
                elif kind == "finish":
                    req = reqs.get(op["req"])
                    if req is None:
                        # A request the scheduler never saw: request_finished's untracked path
                        # (scheduler.py:1937-1943@3b3ffc97).
                        req = make_request(Request, hasher, by_id[op["req"]], float(i))
                    # OffloadingConnectorScheduler.request_finished(self, request) takes no block_ids
                    # (scheduler.py:1907-1910@3b3ffc97); the base's block_ids argument is dropped by
                    # the override, which reads the request's own blocks.
                    cs.request_finished(req)
                elif kind == "pending":
                    cs.has_pending_push_work()
                else:
                    raise ValueError(f"unknown op {kind!r}")
    except Exception:
        drive["traceback"] = traceback.format_exc()
    return {"provenance": prov, "drive": drive, **mon.trace}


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
        import run_connector_interface  # noqa: E402
        bad = run_connector_interface.compare(out_dir, check, names, PREFIX)
        if bad:
            print("%d direct connector interface trace(s) differ" % bad)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
