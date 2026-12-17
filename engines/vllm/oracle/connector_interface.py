# Original to blis-vllm.
"""Traces at the KV connector's own interface (design FID-5, §7.6): the scheduler-side calls of
``KVConnectorBase_V1`` (vllm/distributed/kv_transfer/kv_connector/v1/base.py:182@3b3ffc97), as
vLLM's engine makes them on the ``OffloadingConnectorScheduler``
(vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py:325@3b3ffc97).

This is the connector interface the offloading rows rely on, which FID-5 reports untraced today:
blis-vllm's offloading goldens record scheduler STEPS (core/connector/offloading/testdata/golden),
and the OffloadingManager/OffloadingSpec/CachePolicy interfaces are already traced
(oracle/kv_interfaces.py), but no trace was taken at the connector's own interface. This module
records, for the scheduler side, every call and vLLM's answer:

    on_new_request(request)                               -> None
    get_num_new_matched_tokens(request, num_computed)     -> (matched, load_async)
    update_state_after_alloc(request, blocks, external)   -> None
    build_connector_meta(scheduler_output)                -> OffloadingConnectorMetadata  (the
                                                             KVConnectorMetadata the scheduler sends the worker)
    update_connector_output(connector_output)             -> None
    request_finished(request, block_ids)                  -> (delay_free, kv_xfer_params)
    has_pending_push_work()                               -> bool
    get_external_cache_hit_sources(request, external)     -> {source_name: tokens}
    take_events()                                         -> [event...]

The interface calls are observed with sys.monitoring (PEP 669), exactly as oracle/kv_interfaces.py
observes the manager interface: events on the connector methods' code objects, nothing more. No
vLLM object, class or module is written to, so this replaces nothing and needs no entry in
oracle/mocks.json (FID-1) beyond what the runner (oracle/run_offloading.py,
oracle/run_multiconnector.py) already lists. A call made from inside another call of the same
interface (a nested dispatch) is the callee's business, not a call at the interface, and is not
recorded.

build_connector_meta's return is the OffloadingConnectorMetadata (offloading/common.py:93-100
@3b3ffc97): the step's load and store jobs and the jobs to flush. It is the KVConnectorMetadata
the scheduler sends the worker (scheduler -> worker, base.py:156-159@3b3ffc97), not the
KVConnectorWorkerMetadata (worker -> scheduler, base.py:164-172), which these traces do not record. The job rows are rendered as the Go port's Meta/Job hold them (core/connector/offloading:
offloading.go Meta, Job), so core/connector/offloading/fid5_connector_test.go compares them
directly.

No scheduler-side method decides on the clock: the matched-token lookup, the metadata build and
request_finished decide on keys, block ids and counts alone. The scheduler that calls them runs
with the clock replacement oracle/mocks.json lists (FID-1).

The trace format, which core/connector/offloading/fid5_connector_test.go replays against the port:
    {"connector": [call...]}
    call = {"m": method, "args": {...}, "ret": ...}
A request is named by its id; a block id is an int; a job is [id, req, store, cpu, gpu, group_sizes,
block_indices], the fields of offloading/common.py's TransferJob the port carries.
"""

import sys

# The scheduler-side methods of KVConnectorBase_V1 the OffloadingConnectorScheduler implements
# (base.py:398-603@3b3ffc97, scheduler.py@3b3ffc97). Worker-side methods (start_load_kv,
# save_kv_layer, wait_for_save, ...) are NOT here: they move bytes, which the kernel cost model
# prices and no BLIS decision reproduces (FID-1 environment), so they stay a separate unmodelled
# item (see tools/surface/status.json).
CONNECTOR_METHODS = (
    "on_new_request",
    "get_num_new_matched_tokens",
    "update_state_after_alloc",
    "build_connector_meta",
    "update_connector_output",
    "request_finished",
    "has_pending_push_work",
    "get_external_cache_hit_sources",
    "take_events",
)


class ConnectorMonitor:
    """Records the scheduler-side connector calls while it is entered."""

    def __init__(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
            OffloadingConnectorScheduler,
        )

        self.trace = {"connector": []}
        self.codes = {}  # code object -> method name
        for name in CONNECTOR_METHODS:
            f = OffloadingConnectorScheduler.__dict__.get(name)
            if callable(f) and hasattr(f, "__code__"):
                self.codes[f.__code__] = name
        self.stack = []  # (code, record or None) of the interface calls in progress
        self.tool = None

    # --- serialisation ---

    @staticmethod
    def _req_id(request) -> str:
        # Request.request_id (vllm/v1/request.py@3b3ffc97); a _VllmReqContext wraps it on the
        # scheduler side but the engine passes the Request itself to the interface.
        return getattr(request, "request_id", None) or getattr(request, "req_id", None) or ""

    @staticmethod
    def _block_ids(blocks):
        """A KVCacheBlocks' per-group block ids, as get_block_ids yields them
        (vllm/v1/core/kv_cache_utils.py@3b3ffc97): a tuple of lists, one per group."""
        try:
            groups = blocks.get_block_ids()
        except AttributeError:
            return None
        return [[int(b) for b in g] for g in groups]

    @staticmethod
    def _ints(arr) -> list:
        if arr is None:
            return []
        if hasattr(arr, "tolist"):  # a numpy array (BlockIDsLoadStoreSpec.block_ids, base.py:609)
            arr = arr.tolist()
        return [int(x) for x in arr]

    def _spec(self, spec) -> dict:
        """A LoadStoreSpec's block ids; a GPULoadStoreSpec also carries group_sizes and
        block_indices (vllm/v1/kv_offload/base.py:615-645@3b3ffc97). CPULoadStoreSpec.block_ids are
        CPU cache chunk ids; GPULoadStoreSpec.block_ids are GPU block indices (base.py:601-612)."""
        out = {"block_ids": self._ints(getattr(spec, "block_ids", None))}
        if hasattr(spec, "group_sizes"):
            out["group_sizes"] = self._ints(getattr(spec, "group_sizes", None))
            out["block_indices"] = self._ints(getattr(spec, "block_indices", None))
        return out

    def _job(self, job_id, job, store: bool) -> list:
        """One TransferJob (offloading/common.py:53-67@3b3ffc97) as the Go port's Job holds it:
        [id, req, store, cpu chunk ids, gpu block ids, group sizes, block indices]. The job id is
        the dict key; req_id, src_spec and dst_spec are the job's. The GPU spec is the one carrying
        group_sizes; the other is the CPU spec."""
        src, dst = self._spec(job.src_spec), self._spec(job.dst_spec)
        gpu = src if "group_sizes" in src else dst
        cpu = dst if gpu is src else src
        return [int(job_id), job.req_id, store, cpu["block_ids"], gpu["block_ids"],
                gpu.get("group_sizes", []), gpu.get("block_indices", [])]

    def _meta(self, meta) -> dict:
        """An OffloadingConnectorMetadata (offloading/common.py:92-99@3b3ffc97) as the Go Meta:
        load_jobs and store_jobs are dicts keyed by job id, jobs_to_flush a set of job ids."""
        loads = [self._job(j, job, False) for j, job in sorted((getattr(meta, "load_jobs", None) or {}).items())]
        stores = [self._job(j, job, True) for j, job in sorted((getattr(meta, "store_jobs", None) or {}).items())]
        flush = sorted(int(x) for x in (getattr(meta, "jobs_to_flush", None) or set()))
        return {"loads": loads, "stores": stores, "flush": flush}

    def args(self, m, f) -> dict:
        a = f.f_locals
        out = {}
        if "request" in a:
            out["req"] = self._req_id(a["request"])
        if m == "get_num_new_matched_tokens":
            out["num_computed_tokens"] = int(a["num_computed_tokens"])
        elif m == "update_state_after_alloc":
            out["num_external_tokens"] = int(a["num_external_tokens"])
            bids = self._block_ids(a.get("blocks"))
            if bids is not None:
                out["block_ids"] = bids
        elif m == "get_external_cache_hit_sources":
            out["num_external_tokens"] = int(a["num_external_tokens"])
        # request_finished takes only (self, request) at the pin (scheduler.py:1907-1910@3b3ffc97):
        # no block_ids argument, so "req" alone is its argument record.
        return out

    def ret(self, m, v) -> object:
        if m == "get_num_new_matched_tokens":
            # tuple[int | None, bool] (base.py:608-658@3b3ffc97): the first element is None when the
            # connector needs more time and the scheduler must query again (the port's defer path,
            # offloading.go MatchedTokensOrDefer). Record None as null, never int(None).
            n, async_load = v
            return [None if n is None else int(n), bool(async_load)]
        if m == "build_connector_meta":
            return self._meta(v)
        if m == "request_finished":
            # tuple[bool, dict | None] (base.py:556-575@3b3ffc97): the kv_transfer_params are None
            # when the request hands nothing to a remote side (the CPU tier always does).
            delay_free, params = v
            return [bool(delay_free), None if params is None else {str(k): params[k] for k in params}]
        if m == "has_pending_push_work":
            return bool(v)
        if m == "get_external_cache_hit_sources":
            # dict[CacheHitSource, int] (base.py:643-666@3b3ffc97), or None when the connector
            # splits nothing; a per-tier count is an int but is recorded as null if ever absent.
            return {str(k): (None if n is None else int(n)) for k, n in (v or {}).items()}
        if m == "take_events":
            return [getattr(e, "__class__", type(e)).__name__ for e in (v or [])]
        return None

    # --- events ---
    # Each callback runs inside the lambda registered for it, so the interface method's own frame is
    # two above the callback's: sys._getframe(2).

    def _top(self) -> bool:
        return not self.stack

    def _start(self, code, offset):
        m = self.codes[code]
        f = sys._getframe(2)
        rec = None
        if self._top():
            rec = {"m": m, "args": self.args(m, f)}
            self.trace["connector"].append(rec)
        self.stack.append((code, rec))

    def _return(self, code, offset, value):
        if not self.stack or self.stack[-1][0] is not code:
            raise RuntimeError("connector_interface: unpaired return from %s" % code.co_qualname)
        _, rec = self.stack.pop()
        if rec is not None:
            rec["ret"] = self.ret(rec["m"], value)

    def __enter__(self):
        mon = sys.monitoring
        for tid in (mon.PROFILER_ID, 3, 4):
            if mon.get_tool(tid) is None:
                self.tool = tid
                break
        if self.tool is None:
            raise RuntimeError("connector_interface: no free sys.monitoring tool id")
        mon.use_tool_id(self.tool, "blis-vllm FID-5 connector interface trace")
        E = mon.events
        mon.register_callback(self.tool, E.PY_START, lambda c, o: self._start(c, o) if c in self.codes else None)
        mon.register_callback(self.tool, E.PY_RETURN, lambda c, o, v: self._return(c, o, v) if c in self.codes else None)
        for code in self.codes:
            mon.set_local_events(self.tool, code, E.PY_START | E.PY_RETURN)
        return self

    def __exit__(self, *exc):
        mon = sys.monitoring
        for code in self.codes:
            mon.set_local_events(self.tool, code, 0)
        for e in (mon.events.PY_START, mon.events.PY_RETURN):
            mon.register_callback(self.tool, e, None)
        mon.free_tool_id(self.tool)
        return False
