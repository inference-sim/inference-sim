# Original to blis-vllm.
"""Tier-4 oracle SCAFFOLD: vLLM's real Scheduler with its real SimpleCPUOffloadConnector, the
worker mocked. Covers #2604 (model the connector) and #3114 (its disk backend).

STATUS: this is a WORK-IN-PROGRESS harness. It records the authoritative step-by-step trace the
BLIS model (engines/vllm/core/connector/simplecpu) is diff-tested against. Recording the goldens
requires the real vLLM CPU wheel at 3b3ffc97 and runs in CI (oracle/README.md, the oracle-traces
workflow). It is NOT run here and NO goldens are checked in by this change; the registry/surface
flip to `modelled` (task 10) is gated on this passing at 0 mismatches (VLM-1 / FID-5).

A scenario (shape: oracle/gen_simplecpu_fuzz.py) fixes the scheduler configuration, the GPU KV
groups, the SimpleCPUOffloadConnector's kv_connector_extra_config (cpu_bytes_to_use, lazy_offload,
kv_offload_backend cpu|disk, disk_capacity_bytes, num_cpu_blocks) and the requests. The connector's
scheduler side runs as released: SimpleCPUOffloadScheduler
(vllm/v1/simple_kv_offload/manager.py:143@3b3ffc97) over vLLM's own core BlockPool and
KVCacheCoordinator, sized by _derive_cpu_config (manager.py:280-328).

What is replaced, as oracle/mocks.json describes for the offloading oracle:
- the GPU: tier 2's mock (each request completing its known tokens samples its next assigned
  token, the last as EOS);
- the worker side (SimpleCPUOffloadWorker, vllm/v1/simple_kv_offload/worker.py:36-445@3b3ffc97):
  a transport mock following the worker's protocol on each step's SimpleCPUOffloadMetadata. A load
  completes load_delay steps after it is submitted and is reported in finished_recving by request
  id (worker.py:371-394, keyed by load_event_to_reqs). A store completes store_delay steps after it
  is submitted and is reported in kv_connector_worker_meta as {store_event: 1} per worker; the
  scheduler processes it only once every world_size worker has reported (manager.py:1068-1092,
  _expected_worker_count);
- the iteration order of finished_req_ids: a set of strings whose order depends on the hash seed;
  the runner hands the scheduler a sorted set, which this model mirrors
  (core/sched/connector_offload.go sorts step.Finished).

Usage: python -I oracle/run_simplecpu.py <scenario.json> [trace-out.json]
"""

import json
import sys

# NOTE: these imports require the vLLM CPU wheel at 3b3ffc97. They are deferred into main() so the
# file imports cleanly (for lint / signature checks) on a host without the wheel.


def build_scheduler(cfg):
    """Construct vLLM's real Scheduler with a SimpleCPUOffloadConnector, mirroring run_offloading.py's
    build_scheduler. TODO(oracle, #2604): fill the KVCacheConfig / VllmConfig construction exactly as
    run_offloading.py does, then set kv_connector = SimpleCPUOffloadConnector with cfg["connector"]
    ["extra_config"]. Deferred so this scaffold imports without the wheel."""
    raise NotImplementedError(
        "run_simplecpu.py is a scaffold: the real vLLM Scheduler + SimpleCPUOffloadConnector "
        "construction (and golden recording) runs in CI with the vLLM CPU wheel at 3b3ffc97 "
        "(oracle/README.md). See build_scheduler in run_offloading.py for the pattern to mirror."
    )


class WorkerMock:
    """Follows SimpleCPUOffloadWorker's protocol over each step's SimpleCPUOffloadMetadata
    (worker.py:319-408@3b3ffc97): loads complete load_delay steps after submission and report in
    finished_recving; stores complete store_delay steps after and report as {event: 1} per worker,
    across world_size workers. Mirrors the mock contract of run_offloading.py's worker."""

    def __init__(self, world_size, load_delay, store_delay):
        self.world_size = world_size
        self.load_delay = load_delay
        self.store_delay = store_delay
        self.step = 0
        # (due_step, event_idx, req_ids) and (due_step, event_idx) queues.
        self._loads = []
        self._stores = []
        self._load_event_to_reqs = {}

    def bind(self, meta):
        # metadata.load_event / store_event are INVALID_JOB_ID (-1) when absent (metadata.py:11).
        self._load_event_to_reqs.update(meta.load_event_to_reqs)
        if meta.load_event >= 0:
            self._loads.append((self.step + self.load_delay, meta.load_event))
        if meta.store_event >= 0:
            self._stores.append((self.step + self.store_delay, meta.store_event))

    def get_finished(self):
        """Returns (finished_sending, finished_recving) for the step: the requests whose load landed
        (worker.py:371-394)."""
        recving = set()
        keep = []
        for due, ev in self._loads:
            if due <= self.step:
                recving.update(self._load_event_to_reqs.get(ev, []))
            else:
                keep.append((due, ev))
        self._loads = keep
        return None, (recving or None)

    def worker_meta(self):
        """kv_connector_worker_meta for the step: {event: 1} for each store that completed, once per
        worker (world_size copies, aggregated across workers by the scheduler,
        manager.py:1086-1092). Returns None when nothing completed."""
        completed = {}
        keep = []
        for due, ev in self._stores:
            if due <= self.step:
                # One report per worker; the scheduler fires only when the total reaches world_size.
                completed[ev] = completed.get(ev, 0) + self.world_size
            else:
                keep.append((due, ev))
        self._stores = keep
        return completed or None


def run(scenario):
    """The engine step loop (EngineCore.step): schedule while has_requests() (which counts the
    connector's pending stores via has_pending_push_work -> has_pending_stores,
    manager.py:1250-1256), run the GPU mock, feed the worker's output back. Emits the oracle trace.
    TODO(oracle, #2604): assemble the trace records (per step: loads, stores, finished_recving,
    worker_meta, host-pool state) in the same shape run_offloading.py emits, so compare_goldens.py
    can diff them against the BLIS model's."""
    raise NotImplementedError("scaffold: see run() TODO and run_offloading.py's run loop")


def main():
    with open(sys.argv[1]) as f:
        scenario = json.load(f)
    trace = run(scenario)  # raises NotImplementedError until the CI wheel path is wired
    out = sys.argv[2] if len(sys.argv) > 2 else None
    if out:
        with open(out, "w") as f:
            json.dump(trace, f, indent=1)
    else:
        json.dump(trace, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
