# Original to blis-vllm.
"""Traces at the KV offload framework's interfaces (design FID-5, §7.6).

A framework's trace is the sequence of calls made at its interface, each with its arguments and
vLLM's answer. Two interfaces are traced here: OffloadingManager (vllm/v1/kv_offload/base.py:
376-596@3b3ffc97), as the connector's scheduler side calls it, and CachePolicy
(vllm/v1/kv_offload/cpu/policies/base.py:65-167@3b3ffc97), as the manager calls it. Each spec's
get_manager is recorded with what the spec derived from its config (OffloadingSpec).

At the pin the manager completes transfers and reports its pending work, events and stats in one
call, on_step_end (2bb7eba339 "[KV Offload] Report pending work, events and stats from on_step_end
(#70192)"; it replaced complete_load, complete_store, take_events, has_pending_work and get_stats at
the interface), commits a load's keys with commit_hits (cc5f57ab40 "[KV Offload] Replace
get_load_source with commit_hits (#70759)"), and has no touch (5d55ef1590 "[KV Offload] Remove unused
touch from CachePolicy and OffloadingManager (#63900)").

OffloadingManager's lock (base.py:377-396@3b3ffc97) is not traced: it is a context manager that only
excludes other threads, and decides nothing.

Interface calls are observed with sys.monitoring (PEP 669): events on the code objects of the
interface methods, nothing more. No vLLM object, class or module is written to, so this replaces
nothing and needs no entry in oracle/mocks.json. A call made from inside another call of the same
interface (TieringOffloadingManager forwarding to its CPU primary tier, the policy's touch inside
on_store_miss) is the callee's business, not a call at the interface, and is not recorded.

No traced method decides on the clock: the CPU manager, the LRU policy and a tiering manager with
no secondary tiers decide on keys, counts and ranks alone. The scheduler that calls them runs with
the clock replacement oracle/mocks.json lists (FID-1). The tiering manager times its lookups with the
clock and reports the durations in its stats (vllm:kv_offload_tiering_lookup_sync_*). A value of a
family whose name ends in _seconds or _time is read from the clock, so on_step_end's stats record
such a histogram by its number of observations and such a counter or gauge as "clock"; every other
value is recorded as it is.

The trace format, which core/connector/offloading/fid5_test.go replays against the port:
    {"spec": [call...], "manager": [call...], "policy": [call...]}
    call = {"m": method, "args": {...}, "ret": ...}
An OffloadKey is its bytes in hex, a ReqContext is "c<n>" in order of first use, with its req_id.
"""

import sys

MANAGER_METHODS = ("on_new_request", "lookup", "commit_hits", "prepare_load", "prepare_store", "on_request_finished",
                   "on_step_end", "on_schedule_end", "on_workers_ready", "reset_cache", "on_reset_flushed",
                   "config_info", "shutdown")
POLICY_METHODS = ("get", "insert", "remove", "on_store_miss", "on_request_access", "on_request_finished",
                  "evict", "clear", "on_retention_changed", "mark_evictable", "mark_non_evictable")
CO_GENERATOR = 0x20


class Monitor:
    """Records the calls at the two interfaces while it is entered."""

    def __init__(self):
        from vllm.v1.kv_offload.base import OffloadingManager
        from vllm.v1.kv_offload.cpu.policies.base import CachePolicy
        from vllm.v1.kv_offload.cpu.policies.arc import ARCCachePolicy
        from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy

        # The manager, spec and tiering classes pull in vllm.distributed and vllm.config, which need
        # the pinned CUDA torch; the policy classes and the base manager interface do not. CI has the
        # pinned wheel, so every class imports and every interface is monitored. A policy-alone run on
        # another toolchain (driving ARCCachePolicy or LRUCachePolicy directly, drive_kv_interfaces.py)
        # records the policy interface with only these; the manager/spec classes are left unregistered,
        # which an empty manager/spec trace then makes visible rather than hiding.
        manager_classes = [OffloadingManager]
        spec_classes: list = []
        try:
            from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
            from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
            from vllm.v1.kv_offload.tiering.manager import (
                CPUPrimaryTierOffloadingManager,
                TieringOffloadingManager,
            )
            from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

            manager_classes += [CPUOffloadingManager, CPUPrimaryTierOffloadingManager, TieringOffloadingManager]
            spec_classes += [CPUOffloadingSpec, TieringOffloadingSpec]
        except ImportError:
            pass

        self.trace = {"spec": [], "manager": [], "policy": []}
        self.codes = {}  # code object -> (interface, method)
        for cls in manager_classes:
            for name in MANAGER_METHODS:
                f = cls.__dict__.get(name)
                if callable(f) and hasattr(f, "__code__"):
                    self.codes[f.__code__] = ("manager", name)
        for cls in (CachePolicy, LRUCachePolicy, ARCCachePolicy):
            for name in POLICY_METHODS:
                f = cls.__dict__.get(name)
                if callable(f) and hasattr(f, "__code__"):
                    self.codes[f.__code__] = ("policy", name)
        for cls in spec_classes:
            f = cls.__dict__.get("get_manager")
            if f is not None:
                self.codes[f.__code__] = ("spec", "get_manager")
        self.ctx = {}  # id(ReqContext) -> (name, the context, kept alive)
        self.stack = []  # (code, record or None) of the interface calls in progress
        self.gens = {}  # generator frame -> its record
        self.tool = None

    # --- serialisation ---

    def key(self, k) -> str:
        return bytes(k).hex()

    def keys(self, ks) -> list:
        return [self.key(k) for k in ks]

    def context(self, c) -> dict:
        # Each context is held for the whole trace, so a freed one's id() is never reused for another.
        if id(c) not in self.ctx:
            self.ctx[id(c)] = ("c%d" % (len(self.ctx) + 1), c)
        return {"ctx": self.ctx[id(c)][0], "req": c.req_id}

    def positions(self, c, ks) -> dict:
        return {self.key(k): c.get_offload_key_position(k) for k in ks if c.get_offload_key_position(k) is not None}

    @staticmethod
    def stat(name, val):
        """A get_stats value; one read from the clock by its shape only (see the module's docstring)."""
        if not name.endswith(("_seconds", "_time")):
            return val
        return {"observations": len(val)} if isinstance(val, list) else "clock"

    def chunk(self, ch):
        return None if ch is None else {"id": int(ch.chunk_id), "ref": int(ch.ref_cnt)}

    def args(self, iface, m, f):
        a = f.f_locals
        out = {}
        if "req_context" in a:
            out.update(self.context(a["req_context"]))
        if iface == "manager":
            if m == "lookup":
                out["key"] = self.key(a["key"])
            elif m == "commit_hits":
                out["keys"] = self.keys(a["keys"])
            elif m in ("prepare_load", "prepare_store"):
                # Both rank the request's keys by the positions it holds now.
                ks = list(a["keys"])
                out["keys"], out["positions"] = self.keys(ks), self.positions(a["req_context"], ks)
                if m == "prepare_store":
                    out["trigger"] = a["trigger"].name
            elif m == "on_step_end":
                out["transfers"] = [{**self.context(t.req_context), "keys": self.keys(t.keys),
                                     "trigger": None if t.trigger is None else t.trigger.name,
                                     "success": bool(t.success)} for t in a["context"].transfers]
            elif m == "on_request_finished":
                c = a["req_context"]
                out["positions"] = {self.key(k): v for k, v in c._offload_key_positions.items()}
            elif m == "on_schedule_end":
                ctx = a["context"]
                out["new"], out["preempted"] = sorted(ctx.new_req_ids), sorted(ctx.preempted_req_ids)
                out["live"] = sorted(ctx.live_plan_req_ids)
        elif iface == "policy":
            if m in ("get", "remove", "mark_evictable", "mark_non_evictable"):
                out["key"] = self.key(a["key"])
            elif m == "insert":
                # The storing request's position of the key ranks the chunk (cpu/policies/lru.py:208-219@3b3ffc97).
                out["key"], out["chunk"] = self.key(a["key"]), self.chunk(a["chunk"])
                out["positions"] = self.positions(a["req_context"], [a["key"]])
            elif m == "on_request_access":
                ks = list(a["keys"])
                out["keys"], out["positions"] = self.keys(ks), self.positions(a["req_context"], ks)
            elif m == "on_store_miss":
                ks = list(a["keys"])
                out["keys"] = self.keys(ks)
            elif m == "on_retention_changed":
                out["key"], out["retained"] = self.key(a["key"]), bool(a["retained"])
            elif m == "on_request_finished":
                groups = [list(g) for g in a["key_groups"]]
                out["groups"] = [self.keys(g) for g in groups]
                out["positions"] = self.positions(a["req_context"], [k for g in groups for k in g])
                # ARC tells a store (insertion-only) from a frequency hit (reused), so it needs both
                # sets to replay; the LRU policy ignores them. Recorded only for ARC, so existing LRU
                # traces stay byte-identical.
                if type(a["self"]).__name__ == "ARCCachePolicy":
                    out["insertion_only"] = sorted(self.keys(a["insertion_only_keys"]))
                    out["reused"] = sorted(self.keys(a["reused_keys"]))
            elif m == "evict":
                out["n"], out["protected"] = int(a["n"]), sorted(self.keys(a["protected"]))
        else:
            s = a["self"]
            c = s.config
            out = {"spec": type(s).__name__, "cpu_bytes_to_use": int(s.extra_config.get("cpu_bytes_to_use") or 0),
                   "worker_kv_bytes_per_block": int(c.worker_kv_bytes_per_block),
                   "world_size": int(c.parallel.world_size), "blocks_per_chunk": int(s.blocks_per_chunk),
                   "replicated_layout": bool(s.replicated_layout), "alignment": int(s.BLOCK_SIZE_ALIGNMENT),
                   "eviction_policy": s.eviction_policy, "offload_prompt_only": bool(s.offload_prompt_only),
                   "secondary_tiers": len(s.extra_config.get("secondary_tiers") or []),
                   # config_info's tokens at max_model_len read these (cpu/common.py:67-80@3b3ffc97).
                   "max_model_len": int(c.model.max_model_len),
                   "groups": [{"tokens_per_block": int(g.tokens_per_block),
                               "window_chunks": g.sliding_window_size_in_chunks} for g in c.groups]}
        return out

    def ret(self, iface, m, v, f):
        if iface == "spec":
            s = f.f_locals["self"]
            return {"manager": type(v).__name__, "num_chunks": int(s.num_chunks),
                    "kv_bytes_per_chunk": int(s.kv_bytes_per_chunk)}
        if v is None:
            return None
        if iface == "manager":
            if m == "lookup":
                return v.name
            if m == "commit_hits":
                return {self.key(k): src.name for k, src in v.items()}
            if m == "on_new_request":
                return {"policy": v.policy.name}
            if m == "prepare_load":
                return [int(i) for i in v.block_ids]
            if m == "prepare_store":
                return {"keys_to_store": self.keys(v.keys_to_store), "ids": [int(i) for i in v.store_spec.block_ids],
                        "evicted": self.keys(v.evicted_keys), "retry": self.keys(v.keys_to_retry)}
            if m == "config_info":
                return [dict(x) for x in v]
            if m == "on_step_end":
                return {"pending": bool(v.pending), "events": [self.event(e) for e in v.events],
                        "stats": None if v.stats is None else self.stats(v.stats)}
            return repr(v)
        if m == "get":
            return self.chunk(v)
        if m == "evict":
            return [{"key": self.key(k), "id": int(ch.chunk_id)} for k, ch in v]
        return repr(v)

    def stats(self, st) -> dict:
        return {name: {repr(lv): self.stat(name, val) for lv, val in sorted(vals.items(), key=lambda kv: repr(kv[0]))}
                for name, vals in sorted(st._values.items())}

    def event(self, e) -> dict:
        return {"keys": self.keys(e.keys), "medium": e.medium.name, "removed": bool(e.removed),
                "metadata_only": bool(e.metadata_only)}

    # --- events ---
    # Each callback runs inside the lambda registered for it, so the interface method's own frame is
    # two above the callback's: sys._getframe(2).

    def _top(self, iface) -> bool:
        return not any(r[2] == iface for r in self.stack)

    def _start(self, code, offset):
        iface, m = self.codes[code]
        f = sys._getframe(2)
        rec = None
        if self._top(iface):
            rec = {"m": m, "args": self.args(iface, m, f)}
            self.trace[iface].append(rec)
        if code.co_flags & CO_GENERATOR:
            if rec is not None:
                rec["ret"] = []
            self.gens[f] = None if rec is None else (iface, rec)
        else:
            self.stack.append((code, rec, iface, f))

    def _yield(self, code, offset, value):
        r = self.gens.get(sys._getframe(2))
        if r is not None:
            r[1]["ret"].append(self.event(value))

    def _return(self, code, offset, value):
        f = sys._getframe(2)
        if code.co_flags & CO_GENERATOR:
            self.gens.pop(f, None)
            return
        if not self.stack or self.stack[-1][0] is not code:
            raise RuntimeError("kv_interfaces: unpaired return from %s" % code.co_qualname)
        _, rec, iface, frame = self.stack.pop()
        if rec is not None:
            rec["ret"] = self.ret(iface, rec["m"], value, frame)

    def __enter__(self):
        mon = sys.monitoring
        for tid in (mon.PROFILER_ID, 3, 4):
            if mon.get_tool(tid) is None:
                self.tool = tid
                break
        if self.tool is None:
            raise RuntimeError("kv_interfaces: no free sys.monitoring tool id")
        mon.use_tool_id(self.tool, "blis-vllm FID-5 interface trace")
        E = mon.events
        mon.register_callback(self.tool, E.PY_START, lambda c, o: self._start(c, o) if c in self.codes else None)
        mon.register_callback(self.tool, E.PY_RETURN, lambda c, o, v: self._return(c, o, v) if c in self.codes else None)
        mon.register_callback(self.tool, E.PY_YIELD, lambda c, o, v: self._yield(c, o, v) if c in self.codes else None)
        for code in self.codes:
            ev = E.PY_START | E.PY_RETURN
            if code.co_flags & CO_GENERATOR:
                ev |= E.PY_YIELD
            mon.set_local_events(self.tool, code, ev)
        return self

    def __exit__(self, *exc):
        mon = sys.monitoring
        for code in self.codes:
            mon.set_local_events(self.tool, code, 0)
        for e in (mon.events.PY_START, mon.events.PY_RETURN, mon.events.PY_YIELD):
            mon.register_callback(self.tool, e, None)
        mon.free_tool_id(self.tool)
        return False
