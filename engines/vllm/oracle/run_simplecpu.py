# Original to blis-vllm.
"""Tier-4 oracle: vLLM's real Scheduler with its real SimpleCPUOffloadConnector, the worker mocked.

Covers #2604 (model the connector's scheduler side, eager and lazy_offload) and #3114 (its disk
backend, kv_offload_backend=disk). The connector's scheduler side runs as released:
SimpleCPUOffloadScheduler (vllm/v1/simple_kv_offload/manager.py:143@3b3ffc97) over vLLM's own core
BlockPool and KVCacheCoordinator, sized by _derive_cpu_config (manager.py:280-328). The GPU block
pool is bound automatically when the Scheduler is constructed
(vllm/v1/core/sched/scheduler.py:418@3b3ffc97 -> connector.bind_kv_cache_manager ->
bind_gpu_block_pool, base.py:582-586@3b3ffc97), so the lazy-store free-queue walk and the eager
store read the real GPU pool.

This runner drives the SAME config/scheduler construction as oracle/run_offloading.py (build_config,
create_scheduler) — only the connector name and the worker/metadata differ — so the two stay in
lockstep on everything but the offload specifics.

What is replaced, as oracle/mocks.json describes:
- the GPU: tier 2's mock (each request completing its known tokens samples its next assigned
  token, the last one as EOS);
- the worker side (SimpleCPUOffloadWorker, vllm/v1/simple_kv_offload/worker.py:33-445@3b3ffc97):
  a transport mock following the worker's protocol on each step's SimpleCPUOffloadMetadata. On
  bind, a need_flush step first drains every in-flight transfer (handle_preemptions ->
  _flush_and_sync_all, worker.py:411-429); then the step's load (load_event) and store
  (store_event) are submitted. A load completes load_delay steps after submission and is reported
  in finished_recving by request id, via load_event_to_reqs (start_load_kv + get_finished,
  worker.py:330-394). A store completes store_delay steps after submission and is reported in
  kv_connector_worker_meta as one per-rank {store_event: 1} per step, world_size reports in all, so
  the scheduler accumulates them across steps until the count reaches world_size (manager.py:
  1068-1092, _expected_worker_count); a need_flush step delivers a store's remaining reports at once.
- the iteration order of finished_req_ids: a set of strings whose order depends on the hash seed;
  the runner hands the scheduler a set that iterates by request id (order_finished / IdOrderedSet,
  as run_offloading.py does), which the BLIS model mirrors (core/sched/connector_offload.go sorts
  step.Finished).

Scope (single full-attention KV cache group, synchronous scheduling), matching the BLIS model
(core/connector/simplecpu): a scenario with async scheduling, pipeline parallelism, a drafter, or a
non-full-attention / multi-group layout is refused rather than run on an unmodelled path.

Per step it records tier 2's state (kv_state), the connector-visible request state, and the offload
state: the step's SimpleCPUOffloadMetadata (load/store events, their GPU and CPU block ids,
need_flush), the store events completed and the loads that landed, whether the connector still has
pending stores (has_pending_stores -> has_pending_push_work), and the host (CPU/disk) BlockPool's
state (free count, free-queue order, cached blocks and pinned ref counts).

Usage: python -I oracle/run_simplecpu.py <vllm checkout> <scenario.json | dir> [out dir]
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


def key_text(key: bytes) -> str:
    """A host block's BlockHashWithGroupId (block hash + 4-byte group, kv_cache_utils.py@3b3ffc97)
    as the trace writes it: the hash's first 8 bytes in hex, then the group — the same form the
    offloading oracle uses for a CPU chunk key (run_offloading.py key_text)."""
    return key[:8].hex() + "/" + str(int.from_bytes(key[-4:], "big"))


class WorkerMock:
    """SimpleCPUOffloadWorker as the transport mock (worker.py:319-445@3b3ffc97). One instance
    stands in for all world_size workers.

    On each step's metadata: a need_flush step drains every in-flight transfer first (so a
    preempted request's blocks are safe to reuse); then this step's load and store are submitted.
    A load completes `load_delay` steps after submission and lands once (finished_recving, by
    request id). A store completes `store_delay` steps after submission and is reported one per-rank
    {store_event: 1} per step, world_size reports in all, so the scheduler accumulates them across
    steps until the count reaches world_size (manager.py:1068-1092@3b3ffc97). A need_flush step
    (handle_preemptions) syncs every prior in-flight transfer at once."""

    def __init__(self, world_size, load_delay, store_delay, by_id, transfer):
        self.world_size = world_size
        self.load_delay = load_delay
        self.store_delay = store_delay
        self.by_id = by_id
        self.transfer = transfer
        # Submitted-and-pending transfers. A load is {"due", "ev"}; a store is {"due", "ev",
        # "remaining" (reports still owed), "flush" (synced by a preemption)}.
        self._loads: list[dict] = []
        self._stores: list[dict] = []
        self._load_event_to_reqs: dict[int, list[str]] = {}

    def _delay(self, req_ids, store):
        kind = "store_delay" if store else "load_delay"
        # A per-request delay (the first scheduled request's) overrides the scenario default, as
        # run_offloading.py's Worker.delay does per job.
        for rid in req_ids or []:
            r = self.by_id.get(rid)
            if r is not None and kind in r:
                return int(r[kind])
        return int(self.transfer.get(kind, 1))

    def execute(self, meta, step):
        """Run the worker on this step's metadata; return (kv_connector_output, completed_store
        events, finished_recving req ids) for the trace. The output feeds update_from_output."""
        from vllm.v1.outputs import KVConnectorOutput
        from vllm.v1.simple_kv_offload.metadata import (
            INVALID_JOB_ID,
            SimpleCPUOffloadWorkerMetadata,
        )

        for ev, reqs in meta.load_event_to_reqs.items():
            self._load_event_to_reqs[int(ev)] = list(reqs)
        # handle_preemptions: a need_flush step syncs every PRIOR in-flight transfer now (before this
        # step's load/store are submitted) — loads land this step, stores deliver all remaining reports.
        if meta.need_flush:
            for lj in self._loads:
                lj["due"] = step
            for sj in self._stores:
                sj["flush"] = True
        if meta.load_event != INVALID_JOB_ID:
            reqs = self._load_event_to_reqs.get(meta.load_event, [])
            self._loads.append({"due": step + self._delay(reqs, store=False), "ev": meta.load_event})
        if meta.store_event != INVALID_JOB_ID:
            # A store's req ids are not in the metadata; its delay uses the scenario default.
            self._stores.append({"due": step + self._delay(None, store=True), "ev": meta.store_event,
                                 "remaining": self.world_size, "flush": False})

        # get_finished: a load lands once (by request id), not accumulated.
        recving: set = set()
        keep = []
        for lj in self._loads:
            if lj["due"] <= step:
                recving.update(self._load_event_to_reqs.get(lj["ev"], []))
            else:
                keep.append(lj)
        self._loads = keep

        # build_connector_worker_meta: one per-rank report of {event: 1} per step until the scheduler
        # has accumulated world_size of them (manager.py:1068-1092); a flushed store delivers all its
        # remaining reports at once.
        completed: dict = {}
        keep = []
        for sj in self._stores:
            if sj["flush"]:
                completed[sj["ev"]] = completed.get(sj["ev"], 0) + sj["remaining"]
            elif sj["due"] <= step:
                completed[sj["ev"]] = completed.get(sj["ev"], 0) + 1
                sj["remaining"] -= 1
                sj["due"] = step + 1
                if sj["remaining"] > 0:
                    keep.append(sj)
            else:
                keep.append(sj)
        self._stores = keep

        worker_meta = (
            SimpleCPUOffloadWorkerMetadata(completed_store_events=dict(completed))
            if completed else None
        )
        kv_out = None
        if recving or worker_meta is not None:
            kv_out = KVConnectorOutput(
                finished_recving=set(recving) or None,
                kv_connector_worker_meta=worker_meta,
            )
        return kv_out, sorted(completed), sorted(recving)


def _refuse_out_of_scope(cfg, scenario_path):
    if cfg.get("async_scheduling") or int(cfg.get("pipeline_parallel_size", 1)) > 1:
        sys.exit(f"{scenario_path}: async scheduling / pipeline parallelism is out of scope for the "
                 "SimpleCPUOffloadConnector oracle (the model runs synchronous, single-batch)")
    if cfg.get("speculative"):
        sys.exit(f"{scenario_path}: a drafter is out of scope for the SimpleCPUOffloadConnector oracle")
    groups = cfg.get("kv_groups") or [{"kind": "full"}]
    if len(groups) != 1 or groups[0].get("kind") != "full":
        sys.exit(f"{scenario_path}: the SimpleCPUOffloadConnector oracle models one full-attention KV "
                 "cache group (multi-group / sliding-window / Mamba are oracle-gated)")


def cpu_state(cs) -> dict:
    """The host (CPU/disk) BlockPool's state (cs.cpu_block_pool, a vllm.v1.core.block_pool.BlockPool):
    the free-block count, the free queue head-to-tail (eviction order, LRU first), the cached blocks
    (key, block id, ref count) by block id, and the pinned blocks (block id, ref count). The BLIS
    model's host pool (core/connector/simplecpu/cpupool.go) is a port of the same BlockPool, so both
    reproduce this byte for byte."""
    pool = cs.cpu_block_pool
    queue = []
    node = pool.free_block_queue.fake_free_list_head.next_free_block
    tail = pool.free_block_queue.fake_free_list_tail
    while node is not None and node is not tail:
        queue.append(int(node.block_id))
        node = node.next_free_block
    cached = []
    pinned = []
    for b in pool.blocks:
        if b.is_null:
            continue
        if b.block_hash is not None:
            cached.append([key_text(bytes(b.block_hash)), int(b.block_id), int(b.ref_cnt)])
        if b.ref_cnt > 0:
            pinned.append([int(b.block_id), int(b.ref_cnt)])
    cached.sort(key=lambda r: r[1])
    pinned.sort(key=lambda r: r[0])
    return {
        "free": pool.get_num_free_blocks(),
        "queue": queue,
        "cached": cached,
        "pinned": pinned,
    }


def meta_rows(meta) -> dict:
    """This step's SimpleCPUOffloadMetadata (metadata.py@3b3ffc97) for the trace."""
    from vllm.v1.simple_kv_offload.metadata import INVALID_JOB_ID

    def ev(v):
        return int(v) if v != INVALID_JOB_ID else -1

    return {
        "load_event": ev(meta.load_event),
        "load_gpu": [int(b) for b in meta.load_gpu_blocks],
        "load_cpu": [int(b) for b in meta.load_cpu_blocks],
        "store_event": ev(meta.store_event),
        "store_gpu": [int(b) for b in meta.store_gpu_blocks],
        "store_cpu": [int(b) for b in meta.store_cpu_blocks],
        "need_flush": bool(meta.need_flush),
    }


def build_scheduler(helpers, cfg, vllm_config):
    """create_scheduler with a KVCacheConfig whose kv_cache_tensors are populated, which
    SimpleCPUOffloadScheduler._derive_cpu_config requires (manager.py:280-328@3b3ffc97) to size the
    host pool from the GPU KV bytes (gpu_total_bytes reads kv_cache_tensors[0].size, sizing.py:25) —
    unlike the OffloadingConnector, whose oracle leaves tensors empty. One full-attention group with
    one layer (the connector oracle's scope): the backing allocation is num_blocks * page_size_bytes
    (K and V, the scenario's kv_page, float32)."""
    import torch

    from run_connector import engine_kv_cache_config
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheGroup,
        KVCacheTensor,
    )

    page = cfg.get("kv_page") or {}
    spec = AttentionSpec(block_size=cfg["block_size"], num_kv_heads=page.get("num_kv_heads", 1),
                         head_size=page.get("head_size", 1), dtype=torch.float32)
    layer = FullAttentionManager.layer_config(spec)
    groups = [KVCacheGroup.from_layers({"layer0": layer})]
    num_blocks = cfg["num_blocks"]
    per_block = spec.page_size_bytes
    tensors = [KVCacheTensor(size=num_blocks * per_block, layers=["layer0"],
                             layer_stride=num_blocks * per_block, block_stride=per_block, offset=0)]
    kv_config, sched_bs, hash_bs = engine_kv_cache_config(
        KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=tensors, kv_cache_groups=groups),
        vllm_config)
    return helpers.create_scheduler(vllm_config, num_blocks=num_blocks, kv_cache_config=kv_config,
                                    hash_block_size=hash_bs, scheduler_block_size=sched_bs)


def run_one(vllm_root: str, scenario_path: str) -> dict:
    if vllm_root not in sys.path:
        sys.path.append(vllm_root)
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
    model = os.environ.get("ORACLE_MODEL", "facebook/opt-125m")

    import tests.v1.kv_connector.unit.utils as helpers  # noqa: E402

    if not os.path.abspath(helpers.__file__).startswith(os.path.abspath(vllm_root) + os.sep):
        sys.exit("tests.v1.kv_connector.unit.utils did not resolve into the vLLM checkout")

    from vllm.sampling_params import SamplingParams  # noqa: E402
    from vllm.utils.hashing import sha256  # noqa: E402
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash  # noqa: E402
    from vllm.v1.metrics.stats import KV_FETCH_STAGES  # noqa: E402
    from vllm.v1.outputs import ModelRunnerOutput  # noqa: E402
    from vllm.v1.request import Request, RequestStatus  # noqa: E402

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    from run_offloading import build_config, order_finished  # noqa: E402
    from run_scheduler import kv_state, provenance  # noqa: E402

    with open(scenario_path) as f:
        sc = json.load(f)
    cfg = sc["config"]
    conn = cfg["connector"]
    if conn["name"] != "SimpleCPUOffloadConnector":
        sys.exit(f"{scenario_path}: this runner drives SimpleCPUOffloadConnector, not {conn['name']}")
    _refuse_out_of_scope(cfg, scenario_path)

    vllm_config = build_config(cfg, model)
    scheduler = build_scheduler(helpers, cfg, vllm_config)
    assert scheduler.max_model_len == cfg["max_model_len"]
    cs = scheduler.connector.scheduler_manager
    if cs is None:
        sys.exit(f"{scenario_path}: the connector built no scheduler_manager (prefix caching must be on)")
    world = vllm_config.parallel_config.world_size

    init_none_hash(sha256)
    hasher = get_request_block_hasher(scheduler.hash_block_size, sha256,
                                      scheduler.vllm_config.num_hash_lookahead_tokens)
    pending = sorted(sc["requests"], key=lambda r: (r["arrival_step"], r["id"]))
    by_id = {r["id"]: r for r in sc["requests"]}
    sampled_so_far = {r["id"]: 0 for r in sc["requests"]}
    finished: dict = {}
    steps: list = []
    max_steps = sc.get("max_steps", 10000)
    transfer = cfg.get("transfer") or {}
    worker = WorkerMock(world, transfer.get("load_delay", 1), transfer.get("store_delay", 1), by_id, transfer)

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
        live |= {r.request_id for r in scheduler.kv_holding_waiting}
        return {
            "waiting_for_remote_kv": sorted(r.request_id for r in scheduler.kv_holding_waiting
                                            if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS),
            "recv_landed": sorted(scheduler.finished_recving_kv_req_ids),
            "delay_freed": sorted(rid for rid, r in scheduler.requests.items()
                                  if rid not in live and r.is_finished()),
            "kv_holding_waiting": sorted(r.request_id for r in scheduler.kv_holding_waiting),
            "kv_fetch_stages": [scheduler._kv_fetch_counts[s] for s in KV_FETCH_STAGES],
            "num_requests": len(scheduler.requests),
        }

    step = 0
    while step < max_steps:
        add_arrivals(step)
        if not scheduler.has_requests():
            if not pending:
                break
            steps.append({"step": step, "idle": True})
            step += 1
            continue
        order_finished(scheduler)
        out = scheduler.schedule()
        meta = out.kv_connector_metadata
        record = {
            "step": step,
            "scheduled": dict(sorted(out.num_scheduled_tokens.items())),
            "preempted": sorted(out.preempted_req_ids or []),
        }
        off = meta_rows(meta)
        # The worker (the transport mock) on this step's metadata.
        kv_out, completed_stores, recving = worker.execute(meta, step)

        # The GPU mock: each non-prefill request samples its next assigned token, the last as EOS.
        req_ids, sampled = [], []
        for rid in out.num_scheduled_tokens:
            req = scheduler.requests[rid]
            req_ids.append(rid)
            if req.is_prefill_chunk:
                sampled.append([])
                continue
            outp = by_id[rid]["output"]
            k = sampled_so_far[rid]
            toks = []
            if k < len(outp):
                toks.append(helpers.EOS_TOKEN_ID if k == len(outp) - 1 else outp[k])
                sampled_so_far[rid] = k + 1
            sampled.append(toks)

        aborts = sorted(rid for rid, r in by_id.items() if r.get("abort_step") == step)
        if aborts:
            scheduler.finish_requests(aborts, RequestStatus.FINISHED_ABORTED)
        record["aborted"] = aborts
        mro = ModelRunnerOutput(
            req_ids=req_ids, sampled_token_ids=sampled, logprobs=None,
            prompt_logprobs_dict={}, pooler_output=[], kv_connector_output=kv_out)
        engine_outputs = scheduler.update_from_output(out, mro)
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
        off["completed_stores"] = completed_stores
        off["recv"] = recving
        off["pending_push"] = cs.has_pending_stores()
        off["cpu"] = cpu_state(cs)
        record["offload"] = off
        steps.append(record)
        step += 1

    prov = provenance(vllm_root, scenario_path)
    prov["tier"] = 4
    prov["cpu_blocks"] = cs.num_cpu_blocks
    return {"provenance": prov, "steps": steps, "finished": dict(sorted(finished.items()))}


if __name__ == "__main__":
    main()
