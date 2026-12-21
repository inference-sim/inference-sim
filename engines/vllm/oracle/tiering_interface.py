# Original to blis-vllm.
"""Traces at the offload tiering framework's two interfaces (design FID-5, §7.6): the ParentManager
a tier calls back into (vllm/v1/kv_offload/tiering/base.py:185-251@3b3ffc97, concrete
_SecondaryTierFacingParent at tiering/manager.py:379-416@3b3ffc97) and the SecondaryTierManager the
tiering manager drives (tiering/base.py:254-571@3b3ffc97, concrete FileSystemTierManager /
ObjectStoreSecondaryTierManager / P2PSecondaryTierManager).

A framework's trace is the sequence of calls made at its interface, each with its arguments and
vLLM's answer. Only the DECISION methods are traced, the ones a BLIS decision reproduces:

    ParentManager          on_new_request / lookup / claim_hits / on_request_finished / on_demand
    SecondaryTierManager   lookup / on_new_request / on_request_finished / report_demand /
                           serve_external_requests / on_schedule_end / has_pending_work /
                           take_events / config_info / get_stats

The byte-movement methods submit_store / submit_load / get_finished_jobs / drain_jobs are NOT
traced: they move KV bytes between the primary and a secondary tier, which the kernel cost model
prices (SUB-21) and no BLIS decision reproduces -- FID-1 environment, the same reason
oracle/connector_interface.py leaves out the connector's worker side. The host decides when a job
ends; the package only decides which keys to claim, promote, cascade and pin.

on_demand takes a monotonic time `at` it reads from the clock (FID-1 environment, oracle/mocks.json);
only its demanded keys are recorded, the decision input the port carries (tierParent.OnDemand drops
the time). The task's surface list names report_demand (the tier decision to report demand); the
on_demand it drives on the parent is the genuine ParentManager decision beneath it, so both are
recorded.

Interface calls are observed with sys.monitoring (PEP 669), exactly as oracle/kv_interfaces.py and
oracle/connector_interface.py observe their interfaces: events on the interface methods' code
objects, nothing more. No vLLM object, class or module is written to, so this replaces nothing and
needs no entry in oracle/mocks.json beyond what the runner (oracle/run_tiering.py) already lists. A
call made from inside another call of the SAME interface is the callee's business, not a call at the
interface, and is not recorded (Monitor._top). A ParentManager call a tier makes inside its
serve_external_requests (a SecondaryTierManager call) is recorded: it is a call at the OTHER
interface.

No traced method decides on the clock: the cold fs/obj tiers decide on keys, request state and
config alone. A value of a get_stats family whose name ends in _seconds or _time is read from the
clock, recorded by shape only (Monitor.stat, inherited).

The trace format, which core/connector/tiering/fid5_test.go replays against the port:
    {"parent": [call...], "tier": [call...]}
    call = {"m": method, "args": {...}, "ret": ...}
A tier call carries "tier", the tier's index in the manager's configuration order; a ParentManager
call carries "origin", the tier the parent excludes from its fan-out (the tier that holds the
handle). An OffloadKey is its bytes in hex, a ReqContext is "c<n>" in order of first use with its
req_id, exactly as oracle/kv_interfaces.py renders them.
"""

# The ParentManager decision methods (_SecondaryTierFacingParent, tiering/manager.py:393-416@3b3ffc97;
# the abstract interface at tiering/base.py:206-251@3b3ffc97).
PARENT_METHODS = ("on_new_request", "lookup", "claim_hits", "on_request_finished", "on_demand")
# The SecondaryTierManager decision methods (tiering/base.py@3b3ffc97: lookup 353, on_new_request 452,
# on_request_finished 464, report_demand 480, serve_external_requests 488, on_schedule_end 508,
# has_pending_work 440, take_events 448, config_info 566, get_stats 549). submit_store 370 /
# submit_load 399 / get_finished_jobs 427 / drain_jobs 518 move bytes and are NOT here (FID-1).
TIER_METHODS = ("lookup", "on_new_request", "on_request_finished", "report_demand",
                "serve_external_requests", "on_schedule_end", "has_pending_work", "take_events",
                "config_info", "get_stats")


def make_monitor():
    """Build the TieringInterfaceMonitor; the tiering classes pull in the pinned CUDA torch, so the
    import is inside the factory and run on CI only (the host has no wheel)."""
    from kv_interfaces import Monitor  # noqa: E402

    class TieringInterfaceMonitor(Monitor):
        """Records the ParentManager and SecondaryTierManager decision calls while it is entered.

        It reuses oracle/kv_interfaces.py's sys.monitoring machinery (PY_START / PY_RETURN /
        PY_YIELD, the generator and nesting rules, the OffloadKey and ReqContext rendering), but
        registers only the two tiering interfaces' decision methods and records into
        {"parent": [], "tier": []}. It does not trace the OffloadingManager, CachePolicy or
        OffloadingSpec interfaces (those are oracle/kv_interfaces.py's, already modelled)."""

        def __init__(self):
            from vllm.v1.kv_offload.tiering.base import SecondaryTierManager
            from vllm.v1.kv_offload.tiering.manager import _SecondaryTierFacingParent

            self.trace = {"parent": [], "tier": []}
            self.codes = {}  # code object -> (interface, method)
            self.ctx = {}    # id(ReqContext) -> (name, the context, kept alive)
            self.stack = []  # (code, record or None, iface, frame) of the calls in progress
            self.gens = {}   # generator frame -> (iface, record) or None
            self.tool = None
            # id(tier) -> its index. A tier's index is its position in the manager's configuration
            # order; the manager fans out in that order, so first-use order is configuration order.
            # use_tiers pre-seeds it when the driver holds the tiers (drive_tiering_interface.py).
            self.tier_ids = {}

            for name in PARENT_METHODS:
                f = _SecondaryTierFacingParent.__dict__.get(name)
                if callable(f) and hasattr(f, "__code__"):
                    self.codes[f.__code__] = ("parent", name)

            tier_classes = [SecondaryTierManager]
            for mod, cls in (("fs.manager", "FileSystemTierManager"),
                             ("obj.manager", "ObjectStoreSecondaryTierManager"),
                             ("p2p.manager", "P2PSecondaryTierManager")):
                try:
                    m = __import__("vllm.v1.kv_offload.tiering." + mod, fromlist=[cls])
                    tier_classes.append(getattr(m, cls))
                except ImportError:
                    pass
            for cls in tier_classes:
                for name in TIER_METHODS:
                    f = cls.__dict__.get(name)
                    if callable(f) and hasattr(f, "__code__"):
                        self.codes[f.__code__] = ("tier", name)

        # A driver that holds the live secondary tiers pre-seeds their indices in configuration
        # order; a recorded run (run_offloading.run_one) does not, and tier_index assigns them lazily
        # in first-use order, which is the same order.
        def use_tiers(self, tiers) -> None:
            for i, t in enumerate(tiers):
                self.tier_ids[id(t)] = i

        def tier_index(self, t) -> int:
            if id(t) not in self.tier_ids:
                self.tier_ids[id(t)] = len(self.tier_ids)
            return self.tier_ids[id(t)]

        # --- serialisation ---

        def claim(self, v) -> dict:
            """A ClaimResult (tiering/base.py:127-149@3b3ffc97): the job pinning the claimed keys (by
            id and promotion, never its bytes), and the keys reported pending, missing and
            rejected."""
            job = None if v.job is None else {"id": int(v.job.job_id), "promotion": bool(v.job.is_promotion)}
            return {"job": job, "pending": self.keys(v.pending_keys), "missing": self.keys(v.missing_keys),
                    "rejected": self.keys(v.rejected_keys)}

        def args(self, iface, m, f):
            a = f.f_locals
            out = {}
            if iface == "parent":
                out["origin"] = int(a["self"]._origin_idx)
            else:
                out["tier"] = self.tier_index(a["self"])
            if "req_context" in a:
                out.update(self.context(a["req_context"]))
            if m == "lookup":
                out["key"] = self.key(a["key"])
            elif m == "claim_hits":
                out["keys"] = self.keys(list(a["keys"]))
                out["promote"] = bool(a["promote"])
            elif m == "on_demand":
                # `at` is read from the clock (FID-1); only the demanded keys are the decision input.
                out["keys"] = self.keys(list(a["keys"]))
            elif m == "on_schedule_end":
                ctx = a["context"]
                out["new"], out["preempted"] = sorted(ctx.new_req_ids), sorted(ctx.preempted_req_ids)
                out["live"] = sorted(ctx.live_plan_req_ids)
            return out

        def ret(self, iface, m, v, f):
            if m in ("on_request_finished", "on_demand", "report_demand", "serve_external_requests",
                     "on_schedule_end"):
                return None
            if iface == "parent":
                if m == "on_new_request":
                    return {"policy": v.policy.name}
                if m == "lookup":
                    return v.name
                if m == "claim_hits":
                    return self.claim(v)
                return None
            # tier
            if m == "lookup":
                return v.name
            if m == "on_new_request":
                return {"policy": v.policy.name, "receives_stores": bool(v.receives_stores)}
            if m == "has_pending_work":
                return bool(v)
            if m == "take_events":
                return [self.event(e) for e in (v or ())]
            if m == "config_info":
                return dict(v)
            if m == "get_stats":
                return None if v is None else self.stats(v)
            return None

        def event(self, e) -> dict:
            out = super().event(e)
            out["locality"] = None if e.locality is None else e.locality.name
            return out

    return TieringInterfaceMonitor()
