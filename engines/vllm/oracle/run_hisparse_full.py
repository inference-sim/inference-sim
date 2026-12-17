# Original to blis-vllm.
"""FID-5 RECORDED-trace oracle for HiSparse: vLLM's REAL v1 Scheduler with its REAL HiSparseConnector
scheduler side and REAL HiSparseCoordinator, run on CPU, the GPU and the worker transport mocked.

This is the recorded-trace half of the FID-5 pair for HiSparse (#2610). The direct-trace half,
oracle/drive_hisparse.py, builds the HiSparseCoordinator + its three managers by hand and drives
them at their own interface; this half proves the REAL framework — Scheduler.schedule() /
update_from_output() over a request workload — actually invokes that same coordinator interface the
way the model expects. Together they satisfy FID-5 (framework marked modelled only with a recorded
AND a direct trace at its interface).

Why this needs to exist and why run_hisparse.py was parked
----------------------------------------------------------
The full-scheduler path (oracle/run_hisparse.py) could not run in the CPU oracle because VllmConfig
refuses HiSparse before the Scheduler is ever built, at two gates in vllm/config/vllm.py
(2074-2110@3b3ffc97):
  1. current_platform.get_hisparse_backend_cls() is None on the CPU platform
     (platforms/interface.py:202 returns None; only cuda.py:275 / rocm.py:705 override it), so the
     gate at vllm.py:2079 raises "The current platform does not support HiSparse."
  2. the gate at vllm.py:2101-2110 requires a DSA model exposing hf_text_config.index_topk (or a QSA
     indexer_budget); the oracle's dense opt-125m helper has neither.
Both gates live ONLY in VllmConfig validation. A static audit for #2610 established that NEITHER
premise feeds any decision on the scheduler / coordinator / connector path this oracle exercises:

  * get_hisparse_backend_cls has exactly two callers — the gate (vllm.py:2079) and
    vllm/v1/hisparse/backend.py:144 (get_hisparse_backend -> resolve_obj_by_qualname), which is
    WORKER-SIDE device tensor math and is never reached here (no model is loaded, no forward pass
    runs; the GPU is the tier-2 mock and the HiSparse worker is the transport mock).
  * index_topk's one scheduler-side reader is vllm/v1/hisparse/layout.py:198, via
    get_hisparse_kv_cache_config -> create_hisparse_layout (layout.py:443,454), which this oracle
    BYPASSES: hisparse_kv_cache_config (reused from run_hisparse.py) supplies the HiSparse KV cache
    groups by hand with hot_blocks_per_request taken DIRECTLY from the scenario, so the layout that
    would consult index_topk is never built. Every other index_topk reader is a GPU attention
    backend / sparse-MLA model path, none of which runs on CPU without a loaded DSA model. The gate
    itself only does `hasattr`, never reads the value.

So the two VllmConfig gates are satisfied, not distorted: a platform sentinel and a present-but-
unread index_topk stand in for the ENVIRONMENT/PLATFORM premises HiSparse was built for, and feed no
decision. Both are declared in oracle/mocks.json (FID-1) with these cites. Once past the gates,
helpers.create_scheduler builds the REAL Scheduler, the REAL KVConnectorFactory builds
HiSparseConnector(role=SCHEDULER), and the Scheduler binds the REAL coordinator through
connector.bind_kv_cache_manager -> get_hisparse_coordinator (connector.py:275-285, coordinator.py:
1138-1170). Nothing in the connector/coordinator decision path is replaced.

What is replaced (oracle/mocks.json)
------------------------------------
- the GPU: tier 2's mock (vllm.v1.outputs.ModelRunnerOutput built by the harness; each request
  completing its known tokens samples its next assigned token, the last as EOS);
- the worker side (HiSparseConnectorWorker): the transport mock, reused from run_hisparse.py's
  Worker — each step it acknowledges the page transfers the coordinator planned and echoes the
  step's host_block_copies, as the connector's worker metadata would (connector.py:376-386);
- the two VllmConfig environment/platform premises above (the platform HiSparse backend, and the
  DSA index_topk presence), satisfied before VllmConfig runs its gate.
No clock is replaced: virtual time is the integer step index, fed to real constructors as
arrival_time, exactly as run_hisparse.py / run_simplecpu.py do (so no clock entry is listed — there
is no monkeypatch site to list).

Recorded format
---------------
Per step the trace records the real framework's decisions (scheduled / preempted / finished, the
scheduler KV state, the connector-visible state) AND, in the `state` field, the coordinator-visible
interface state in exactly the schema oracle/drive_hisparse.py emits — this file imports and calls
drive_hisparse.coordinator_state / copy_survivors, so the schema is identical by construction
(host_usage, in-flight `pending` and `planned` transfers [id, dir, host_block_id, req, page],
cumulative host-to-device bytes, per-request hot leases, per-page residency), plus the step's
block-reuse events in `reused`. The top-level `config` block matches drive_hisparse.py's. The Go
diff-test's comparison surface (core/connector/hisparse, goState) is therefore reused unchanged for
a future recorded-golden replay; wiring that Go test, the engine hooks and flipping surface.json are
a SEPARATE step, after CI confirms this oracle runs and the recorded golden is bootstrapped.

Scope: synchronous scheduling, no speculative decoding, no pipeline parallelism (refused, as
run_hisparse.py refuses them).

Usage: python -I oracle/run_hisparse_full.py <vllm checkout> <scenario.json | dir> [out dir]
"""

import json
import os
import sys


def main() -> None:
    vllm_root, path = sys.argv[1], sys.argv[2]
    if os.path.isdir(path):
        out_dir = sys.argv[3] if len(sys.argv) > 3 else path
        if "testdata/golden" in os.path.abspath(out_dir).replace(os.sep, "/") and \
                os.environ.get("BLIS_VLLM_ALLOW_GOLDEN_UPDATE") != "1":
            sys.exit("refusing to write golden traces: set BLIS_VLLM_ALLOW_GOLDEN_UPDATE=1 (a new "
                     "scenario's trace needs no golden-reviewed trailer; a changed one does)")
        for name in sorted(f for f in os.listdir(path)
                           if f.endswith(".json") and not f.endswith(".trace.json")):
            trace = run_one(vllm_root, os.path.join(path, name))
            with open(os.path.join(out_dir, name[:-5] + ".trace.json"), "w") as f:
                json.dump(trace, f, indent=1, sort_keys=True)
        return
    print(json.dumps(run_one(vllm_root, path), indent=1, sort_keys=True))


def _hisparse_backend_sentinel():
    """Stands in for current_platform.get_hisparse_backend_cls() on the CPU platform.

    The real return is a qualname string the WORKER resolves for device tensor math
    (vllm/v1/hisparse/backend.py:144, get_hisparse_backend); nothing on the scheduler / coordinator /
    connector path this oracle drives dereferences it. This returns a sentinel string only so the
    VllmConfig gate's `current_platform.get_hisparse_backend_cls() is None` check (vllm/config/
    vllm.py:2079@3b3ffc97) passes. If a worker path ever resolved it, resolve_obj_by_qualname would
    fail loudly rather than fabricate device behaviour — the assumption (no worker tensor path here)
    would surface, not be papered over.
    """
    return "blis-oracle:hisparse-worker-tensor-backend-not-exercised"


def build_hisparse_config(cfg: dict, model: str):
    """vLLM's own config objects for a HiSparse scenario, built by their constructors, with the two
    ENVIRONMENT/PLATFORM premises the CPU platform does not supply satisfied BEFORE VllmConfig runs
    its HiSparse validation gate (vllm/config/vllm.py:2074-2110@3b3ffc97). Mirrors
    run_offloading.build_config, which cannot be reused directly because the index_topk premise must
    be set on the ModelConfig between its construction and VllmConfig's. Neither premise feeds a
    scheduler / coordinator / connector decision — see the module docstring and oracle/mocks.json."""
    import torch  # noqa: E402

    from vllm.config import (  # noqa: E402
        AttentionConfig,
        CacheConfig,
        DeviceConfig,
        KVTransferConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.platforms import current_platform  # noqa: E402
    from vllm.v1.kv_cache_interface import AttentionSpec  # noqa: E402

    # PLATFORM premise (oracle/mocks.json): the CPU platform returns None for the HiSparse device
    # backend, so vllm.py:2079 refuses HiSparse. The backend is worker-side tensor math (its only
    # other caller is vllm/v1/hisparse/backend.py:144, never reached on the scheduler/coordinator
    # path). Install a sentinel so the gate's `is None` check passes; the value is never dereferenced
    # here. current_platform is the cached CPU platform instance, the same object vllm.config.vllm
    # imported, so this patch reaches the gate.
    current_platform.get_hisparse_backend_cls = _hisparse_backend_sentinel

    conn = cfg["connector"]
    model_config = ModelConfig(model=model, trust_remote_code=True, dtype="float16", seed=42,
                               max_model_len=cfg["max_model_len"])
    # ENVIRONMENT premise (oracle/mocks.json): the gate at vllm.py:2101-2110 requires a DSA model
    # exposing index_topk (or a QSA indexer_budget). It is a hasattr check only; the value is read by
    # NO decision on the scheduler/coordinator/connector path (its one scheduler-side reader,
    # layout.py:198 via get_hisparse_kv_cache_config, is bypassed — hisparse_kv_cache_config supplies
    # hot_blocks_per_request directly from the scenario, so create_hisparse_layout never runs).
    # opt-125m is dense; expose index_topk so the presence check passes. DeepseekV32's config path
    # that keys on index_topk (models/config.py:114) is architecture-gated and never runs for opt.
    model_config.hf_text_config.index_topk = int(cfg.get("index_topk", 2048))

    scheduler_config = SchedulerConfig(
        max_num_seqs=cfg["max_num_seqs"], max_num_batched_tokens=cfg["max_num_batched_tokens"],
        max_model_len=cfg["max_model_len"], enable_chunked_prefill=cfg.get("enable_chunked_prefill", True),
        is_encoder_decoder=False, policy=cfg.get("scheduling_policy", "fcfs"),
        long_prefill_token_threshold=cfg.get("long_prefill_token_threshold", 0),
        watermark=cfg.get("watermark", 0.0))
    # scheduler_reserve_full_isl defaults True (vllm/config/scheduler.py:231), satisfying the
    # remaining HiSparse gate (vllm.py:2096-2100) with no stand-in.
    cache_config = CacheConfig(block_size=cfg["block_size"], gpu_memory_utilization=0.9, cache_dtype="auto",
                               enable_prefix_caching=cfg.get("enable_prefix_caching", True),
                               prefix_cache_retention_interval=None)
    # HOST-POOL premise (a config value, not a mock — supplied through the KVTransferConfig
    # constructor, so it is no check_mocks site): HiSparse requires host_pool_gib in the connector's
    # extra config (vllm/config/kv_transfer.py:16-47 + the gate at vllm/config/vllm.py:2406-2415
    # @3b3ffc97). Its value is read by NO decision on the path this oracle drives: the gate checks
    # presence and positivity only, and its one value-consumer — get_hisparse_host_pool_bytes ->
    # create_hisparse_layout (vllm/v1/hisparse/layout.py:152) — is bypassed, as index_topk's is,
    # because hisparse_kv_cache_config sets hisparse_host_num_blocks by hand. Derive it from
    # hisparse_host_num_blocks and the source group's page size so the stated host-pool size agrees
    # with the host blocks the hand-built KV config carries (environment, consistent, not a decision);
    # a scenario may override it in extra_config.
    page = cfg.get("kv_page") or {}
    host_spec = AttentionSpec(block_size=cfg["block_size"], num_kv_heads=page.get("num_kv_heads", 1),
                              head_size=page.get("head_size", 1), dtype=torch.float32)
    extra = dict(conn.get("extra_config") or {})
    extra.setdefault("host_pool_gib",
                     int(cfg["hisparse_host_num_blocks"]) * int(host_spec.page_size_bytes) / 2**30)
    kv_transfer_config = KVTransferConfig(kv_connector=conn["name"], kv_role=conn.get("kv_role", "kv_both"),
                                          kv_connector_extra_config=extra,
                                          kv_load_failure_policy=conn.get("kv_load_failure_policy", "fail"))
    parallel_config = ParallelConfig(tensor_parallel_size=cfg.get("tensor_parallel_size", 1),
                                     pipeline_parallel_size=cfg.get("pipeline_parallel_size", 1))
    return VllmConfig(scheduler_config=scheduler_config, model_config=model_config,
                      cache_config=cache_config, kv_transfer_config=kv_transfer_config,
                      device_config=DeviceConfig("cpu"), attention_config=AttentionConfig(),
                      parallel_config=parallel_config)


def run_one(vllm_root: str, scenario_path: str) -> dict:
    if vllm_root not in sys.path:
        sys.path.append(vllm_root)
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
    model = os.environ.get("ORACLE_MODEL", "facebook/opt-125m")

    import tests.v1.kv_connector.unit.utils as helpers  # noqa: E402

    if not os.path.abspath(helpers.__file__).startswith(os.path.abspath(vllm_root) + os.sep):
        sys.exit("tests.v1.kv_connector.unit.utils did not resolve into the vLLM checkout")
    import torch  # noqa: E402

    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (  # noqa: E402
        HiSparseConnectorWorkerMetadata,
    )
    from vllm.sampling_params import SamplingParams  # noqa: E402
    from vllm.utils.hashing import sha256  # noqa: E402
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash  # noqa: E402
    from vllm.v1.kv_cache_interface import AttentionSpec  # noqa: E402
    from vllm.v1.metrics.stats import KV_FETCH_STAGES  # noqa: E402
    from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput  # noqa: E402
    from vllm.v1.request import Request, RequestStatus  # noqa: E402

    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from drive_hisparse import coordinator_state, copy_survivors  # noqa: E402
    from run_hisparse import Worker, hisparse_kv_cache_config  # noqa: E402
    from run_offloading import order_finished  # noqa: E402
    from run_scheduler import kv_state, provenance, refuse_v1_runner  # noqa: E402

    with open(scenario_path) as f:
        sc = json.load(f)
    cfg = sc["config"]
    conn = cfg["connector"]
    if conn["name"] != "HiSparseConnector":
        sys.exit(f"{scenario_path}: this runner drives HiSparseConnector, not {conn['name']}")
    if cfg.get("speculative") or bool(cfg.get("async_scheduling", False)) or int(cfg.get("pipeline_parallel_size", 1)) > 1:
        sys.exit(f"{scenario_path}: speculative/async/PP HiSparse scenarios are out of scope for this runner")
    refuse_v1_runner(cfg, scenario_path)

    vllm_config = build_hisparse_config(cfg, model)
    kv_config, sched_block_size, hash_block_size = hisparse_kv_cache_config(cfg, vllm_config)
    scheduler = helpers.create_scheduler(vllm_config, num_blocks=cfg["num_blocks"],
                                         kv_cache_config=kv_config, hash_block_size=hash_block_size,
                                         scheduler_block_size=sched_block_size)
    assert scheduler.max_model_len == cfg["max_model_len"]
    connector = scheduler.connector
    coordinator = connector.connector_scheduler.coordinator
    workers = vllm_config.parallel_config.world_size

    page = cfg.get("kv_page") or {}
    host_spec = AttentionSpec(block_size=cfg["block_size"], num_kv_heads=page.get("num_kv_heads", 1),
                              head_size=page.get("head_size", 1), dtype=torch.float32)
    page_bytes = int(host_spec.page_size_bytes)

    init_none_hash(sha256)
    hasher = get_request_block_hasher(scheduler.hash_block_size, sha256,
                                      scheduler.vllm_config.num_hash_lookahead_tokens)
    pending = sorted(sc["requests"], key=lambda r: (r["arrival_step"], r["id"]))
    by_id = {r["id"]: r for r in sc["requests"]}
    sampled_so_far = {r["id"]: 0 for r in sc["requests"]}
    finished = {}
    steps = []
    max_steps = sc.get("max_steps", 10000)
    transfer = cfg.get("transfer") or {}
    worker = Worker(workers, int(transfer.get("complete_delay", 0)), KVConnectorOutput,
                    HiSparseConnectorWorkerMetadata)
    h2d = [0]
    # Transfer ids of in-flight restores; a restore counts toward host-to-device bytes when it leaves
    # pending_spills (completes), matching drive_hisparse.py's complete_all accounting.
    restore_pending: dict[int, bool] = {}

    def add_arrivals(upto: int) -> None:
        while pending and pending[0]["arrival_step"] <= upto:
            r = pending.pop(0)
            params = SamplingParams(max_tokens=r.get("max_tokens", 1 << 20))
            params.update_from_generation_config({}, helpers.EOS_TOKEN_ID)
            scheduler.add_request(Request(
                request_id=r["id"], prompt_token_ids=list(r["prompt"]), sampling_params=params,
                pooling_params=None, arrival_time=float(r["arrival_step"]),
                priority=r.get("priority", 0), block_hasher=hasher))

    def connector_state() -> dict:
        live = {r.request_id for r in scheduler.running}
        live |= {r.request_id for r in scheduler.waiting}
        return {
            "recv_landed": sorted(scheduler.finished_recving_kv_req_ids),
            "delay_freed": sorted(rid for rid, r in scheduler.requests.items()
                                  if rid not in live and r.is_finished()),
            "kv_fetch_stages": [scheduler._kv_fetch_counts[s] for s in KV_FETCH_STAGES],
            "num_requests": len(scheduler.requests),
        }

    prev_survivors = copy_survivors(coordinator)
    step = 0
    while step < max_steps:
        add_arrivals(step)
        if not scheduler.has_requests() and not worker.pending():
            if not pending:
                break
            steps.append({"step": step, "idle": True})
            step += 1
            continue
        order_finished(scheduler)
        out = scheduler.schedule()
        meta = out.kv_connector_metadata
        command = getattr(meta, "command", None)
        host_copies = getattr(meta, "host_block_copies", ())
        record = {
            "step": step,
            "scheduled": dict(sorted(out.num_scheduled_tokens.items())),
            "preempted": sorted(out.preempted_req_ids or []),
        }

        kv_out = worker.execute(command, host_copies, step)

        req_ids, sampled = [], []
        for rid in out.num_scheduled_tokens:
            req = scheduler.requests[rid]
            req_ids.append(rid)
            if req.is_prefill_chunk:
                sampled.append([])
                continue
            outp = by_id[rid]["output"]
            k = sampled_so_far[rid]
            if k >= len(outp):
                sampled.append([])
                continue
            sampled.append([helpers.EOS_TOKEN_ID if k == len(outp) - 1 else outp[k]])
            sampled_so_far[rid] = k + 1

        aborts = sorted(rid for rid, r in by_id.items() if r.get("abort_step") == step)
        if aborts:
            scheduler.finish_requests(aborts, RequestStatus.FINISHED_ABORTED)
        record["aborted"] = aborts
        mro = ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled, logprobs=None,
                                prompt_logprobs_dict={}, pooler_output=[], kv_connector_output=kv_out)
        engine_outputs = scheduler.update_from_output(out, mro)

        # Account the restores that completed this step (left pending_spills), then re-arm the set
        # with the restores still in flight.
        for sid in list(restore_pending):
            if sid not in coordinator.pending_spills:
                h2d[0] += page_bytes
                del restore_pending[sid]
        for sid, ps in coordinator.pending_spills.items():
            if ps.restore:
                restore_pending[sid] = True

        fin = []
        for eco in engine_outputs.values():
            for o in eco.outputs:
                if o.finish_reason is not None:
                    fin.append(o.request_id)
                    finished[o.request_id] = {"reason": str(o.finish_reason),
                                              "output_tokens": sampled_so_far[o.request_id], "step": step}
        record["finished"] = sorted(fin)
        record.update(kv_state(scheduler))
        record.update(connector_state())
        # The coordinator-visible interface state, in drive_hisparse.py's schema (imported, so
        # identical by construction), and the step's block-reuse events.
        record["state"] = coordinator_state(coordinator, command, h2d[0])
        now = copy_survivors(coordinator)
        record["reused"] = sorted([list(x) for x in (prev_survivors - now)])
        prev_survivors = now
        steps.append(record)
        step += 1

    prov = provenance(vllm_root, scenario_path)
    prov["tier"] = 4
    return {
        "provenance": prov,
        "config": {
            "block_size": int(cfg["block_size"]),
            "num_blocks": int(cfg["num_blocks"]),
            "hisparse_host_num_blocks": int(cfg["hisparse_host_num_blocks"]),
            "page_bytes": page_bytes,
            "watermark": int(coordinator.transition_watermark),
        },
        "steps": steps,
        "finished": dict(sorted(finished.items())),
    }


if __name__ == "__main__":
    main()
