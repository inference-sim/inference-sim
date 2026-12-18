# Original to blis-vllm.
"""Tier-4 oracle: vLLM's real Scheduler with its real HiSparseConnector, the worker mocked.

A scenario (oracle/README.md, "HiSparse scenarios") fixes the scheduler configuration, the HiSparse
KV cache groups (one host/source group, one resident group and one hot group, as
create_hisparse_layout lays them out, vllm/v1/hisparse/layout.py:180-334@3b3ffc97), the host-pool
capacity (hisparse_host_num_blocks) and the requests, each with its prompt, assigned output and
arrival step. The connector's scheduler side runs as released: HiSparseConnectorScheduler over the
HiSparseCoordinator (vllm/v1/hisparse/coordinator.py@3b3ffc97), which the Scheduler builds and binds
automatically from the HiSparse managers in the KV cache config (connector.py:276-284 ->
get_hisparse_coordinator, coordinator.py:1138-1170).

HiSparse is not a clean pluggable connector like OffloadingConnector: its three KV-cache managers
extend vLLM's own (HiSparseSourceManager over FullAttentionManager, HiSparseHotManager and
HiSparseResidentManager over _HiSparseAuxiliaryManager,
vllm/v1/core/single_type_kv_cache_manager.py:2910,3106,3232@3b3ffc97), and the coordinator reads
them off the KVCacheManager (coordinator.py:117-142). So the harness does NOT construct any manager
or the coordinator by hand: it places the right manager_cls in each KVCacheGroup and lets
create_single_type_manager dispatch on it (single_type_kv_cache_manager.py:3441-3473), then reads the
coordinator off scheduler.connector.connector_scheduler.coordinator.

What is replaced (oracle/mocks.json):
- the GPU: tier 2's mock (each request completing its known tokens samples its next assigned token,
  the last one as EOS);
- the worker side (HiSparseConnectorWorker): the transport mock. Each step it acknowledges the page
  transfers the coordinator planned (SparseKVOffloadCommand.page_transfers, drained by
  build_offload_command, coordinator.py:956-962) as a HiSparseConnectorWorkerMetadata whose
  enqueued_transfer_counts and completed_transfer_counts carry one per worker per transfer id
  (connector.py:376-386), and echoes completed_host_copy_dst_ids for the step's host_block_copies so
  release_completed_host_copies frees them (coordinator.py:247-257); otherwise _retained_copies keeps
  has_pending_work true forever. update_spills then unpins and completes the spills
  (coordinator.py:978-993).

The engine step is EngineCore.step's: no schedule() while has_requests() is false, which counts the
connector's pending transfers (has_pending_push_work -> coordinator.has_pending_work, the
pending_spills term, coordinator.py:975-976). Client aborts land between the model run and
update_from_output.

Per step it records tier 2's state, the scheduler's KV state, and the HiSparse coordinator-visible
state: host-pool usage (hisparse_host_cache_usage_perc), the pending page transfers
(hisparse_pending_page_transfers), the page transfers planned this step (transfer id, host block id,
resident block ids, restore), and has_pending_push_work.

Only CPU: no tensors are allocated (kv_cache_tensors=[], DeviceConfig("cpu")); the HiSparse managers
and coordinator are plain Python over block ids.

PARKED (inference-sim#2610): this harness does NOT run in the CPU oracle yet, and there is no CI
step for it. The feasibility review found the coordinator and managers are plain-Python and CPU-
constructible, but two vLLM VllmConfig validation gates refuse HiSparse before construction is
reached (verified in CI, run 49961580221):
  1. current_platform.get_hisparse_backend_cls() is None on the CPU platform, so VllmConfig raises
     "The current platform does not support HiSparse." (vllm/config/vllm.py:2078-2080@3b3ffc97; only
     CUDA/ROCm override get_hisparse_backend_cls, cuda.py:276 / rocm.py:705).
  2. HiSparse requires a DSA/QSA sparse-attention model — hf_text_config.index_topk (DSA) or
     indexer_budget (QSA), vllm/config/vllm.py:2101-2110 — plus scheduler_reserve_full_isl. The
     oracle's helper model is dense opt-125m (no index_topk/indexer_budget), and the oracle has no
     tiny sparse-attention helper.
Standing HiSparse up here would mean faking the platform's HiSparse backend AND the model's sparse-
attention architecture AND the reserve-full-isl gate — i.e. fabricating the platform and model
premises HiSparse exists for, which is beyond the GPU/worker mocking the other connector oracles do
(they run the REAL connector over the REAL dense opt-125m on CPU) and would not be a faithful oracle.
This is parked for a GPU oracle lane or a committed tiny DSA/QSA helper model. The Go model
(core/connector/hisparse) is unaffected and unit-tested; its surface stays `refused` until a faithful
oracle can diff-test it.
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
            sys.exit("refusing to write golden traces: set BLIS_VLLM_ALLOW_GOLDEN_UPDATE=1, and add "
                     "a golden-reviewed: <trace>: <reason> trailer for each trace the commit changes")
        for name in sorted(f for f in os.listdir(path)
                           if f.endswith(".json") and not f.endswith(".trace.json")):
            trace = run_one(vllm_root, os.path.join(path, name))
            with open(os.path.join(out_dir, name[:-5] + ".trace.json"), "w") as f:
                json.dump(trace, f, indent=1, sort_keys=True)
        return
    print(json.dumps(run_one(vllm_root, path), indent=1, sort_keys=True))


class Worker:
    """The HiSparse transport mock: acknowledges each planned page transfer to completion.

    A scenario may delay completion by `transfer.complete_delay` steps (0 = same step as enqueue);
    the default completes the enqueue and the completion together on the step the coordinator planned
    the transfer, the single-worker synchronous case extended to `num_workers` acknowledgements.
    """

    def __init__(self, num_workers, complete_delay, output_cls, meta_cls):
        self.workers = num_workers
        self.delay = complete_delay
        self.output_cls = output_cls
        self.meta_cls = meta_cls
        # transfer id -> step it may complete on.
        self._completing = {}

    def execute(self, command, host_copies, step):
        enqueued = {}
        completed = {}
        # Enqueue every transfer the coordinator planned this step.
        for t in command.page_transfers if command is not None else ():
            enqueued[t.transfer_id] = self.workers
            self._completing[t.transfer_id] = step + self.delay
        # Complete every transfer whose delay has elapsed.
        for tid in sorted(self._completing):
            if self._completing[tid] <= step:
                completed[tid] = self.workers
        for tid in list(completed):
            del self._completing[tid]
        host_copy_dst = tuple(c.dst_block_id for c in host_copies or ())
        if not enqueued and not completed and not host_copy_dst:
            return None
        meta = self.meta_cls(
            enqueued_transfer_counts=enqueued,
            completed_transfer_counts=completed,
            completed_host_copy_dst_ids=host_copy_dst,
        )
        return self.output_cls(kv_connector_worker_meta=meta)

    def pending(self):
        return bool(self._completing)


def hisparse_kv_cache_config(cfg, vllm_config):
    """The scenario's HiSparse KV cache groups — host/source first, then resident and hot, sharing
    one block size — with hisparse_host_num_blocks set, completed by the engine core's
    engine_kv_cache_config (which preserves the field via dataclasses.replace). Mirrors
    create_hisparse_layout (vllm/v1/hisparse/layout.py:180-334@3b3ffc97) for the scheduler side only;
    the indexer group and the kv_cache_tensors the real layout emits are not needed here (the
    coordinator never touches them)."""
    import torch  # noqa: E402

    from run_connector import engine_kv_cache_config  # noqa: E402
    from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: E402
        HiSparseHotManager,
        HiSparseResidentManager,
        HiSparseSourceManager,
    )
    from vllm.v1.kv_cache_interface import (  # noqa: E402
        AttentionSpec,
        HiSparseHotPageSpec,
        HiSparsePageSpec,
        KVCacheConfig,
        KVCacheGroup,
        KVCacheLayerConfig,
        ManagerConfig,
    )

    b = cfg["block_size"]
    page = cfg.get("kv_page") or {}
    host_spec = AttentionSpec(block_size=b, num_kv_heads=page.get("num_kv_heads", 1),
                              head_size=page.get("head_size", 1), dtype=torch.float32)
    page_bytes = host_spec.page_size_bytes
    align = host_spec.block_stride_alignment
    hot_blocks = int(cfg.get("hot_blocks_per_request", 1))

    host_group = KVCacheGroup.from_layers(
        {"src": KVCacheLayerConfig(
            ManagerConfig(HiSparseSourceManager, HiSparseSourceManager.Params()), host_spec)},
        host_resident=True, enable_kv_transfer=True)
    resident_group = KVCacheGroup.from_layers(
        {"res": KVCacheLayerConfig(
            HiSparseResidentManager.config(),
            HiSparsePageSpec(block_size=b, page_size=page_bytes))},
        enable_kv_transfer=False)
    hot_group = KVCacheGroup.from_layers(
        {"hot": KVCacheLayerConfig(
            HiSparseHotManager.config(blocks_per_request=hot_blocks),
            HiSparseHotPageSpec(block_size=b, page_size=page_bytes, block_stride_alignment=align))},
        enable_kv_transfer=False)

    kv0 = KVCacheConfig(num_blocks=cfg["num_blocks"], kv_cache_tensors=[],
                        kv_cache_groups=[host_group, resident_group, hot_group],
                        hisparse_host_num_blocks=cfg["hisparse_host_num_blocks"])
    return engine_kv_cache_config(kv0, vllm_config)


def run_one(vllm_root: str, scenario_path: str) -> dict:
    if vllm_root not in sys.path:
        sys.path.append(vllm_root)
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
    model = os.environ.get("ORACLE_MODEL", "facebook/opt-125m")

    import tests.v1.kv_connector.unit.utils as helpers  # noqa: E402

    if not os.path.abspath(helpers.__file__).startswith(os.path.abspath(vllm_root) + os.sep):
        sys.exit("tests.v1.kv_connector.unit.utils did not resolve into the vLLM checkout")
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (  # noqa: E402
        HiSparseConnectorWorkerMetadata,
    )
    from vllm.sampling_params import SamplingParams  # noqa: E402
    from vllm.utils.hashing import sha256  # noqa: E402
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash  # noqa: E402
    from vllm.v1.metrics.stats import KV_FETCH_STAGES  # noqa: E402
    from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput  # noqa: E402
    from vllm.v1.request import Request, RequestStatus  # noqa: E402

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    from run_offloading import build_config, order_finished  # noqa: E402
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

    vllm_config = build_config(cfg, model)
    kv_config, sched_block_size, hash_block_size = hisparse_kv_cache_config(cfg, vllm_config)
    scheduler = helpers.create_scheduler(vllm_config, num_blocks=cfg["num_blocks"],
                                         kv_cache_config=kv_config, hash_block_size=hash_block_size,
                                         scheduler_block_size=sched_block_size)
    assert scheduler.max_model_len == cfg["max_model_len"]
    connector = scheduler.connector
    coordinator = connector.connector_scheduler.coordinator
    workers = vllm_config.parallel_config.world_size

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

    def hisparse_state(command) -> dict:
        host_pool = coordinator.get_host_block_pool()
        transfers = []
        for t in command.page_transfers if command is not None else ():
            transfers.append([int(t.transfer_id), int(t.host_block_id),
                              [int(b) for b in t.resident_block_ids], bool(t.restore)])
        return {
            "host_usage": round(float(host_pool.get_usage()), 9),
            "pending_transfers": len(coordinator.pending_spills),
            "planned": transfers,
            "pending_push": bool(connector.has_pending_push_work()),
        }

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
        hs = hisparse_state(command)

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
        record["hisparse"] = hs
        steps.append(record)
        step += 1

    prov = provenance(vllm_root, scenario_path)
    prov["tier"] = 4
    return {"provenance": prov, "steps": steps, "finished": dict(sorted(finished.items()))}


if __name__ == "__main__":
    main()
