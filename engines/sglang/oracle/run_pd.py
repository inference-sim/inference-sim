# Original to blis-sglang.
"""Prefill/decode disaggregation oracle: SGLang's own prefill Scheduler and decode Scheduler, in one
process, in lock-step rounds, on CPU.

Contract (the lane's CONTRACT.md, restated)
  Each Scheduler is built as run_scheduler_process builds one (publish its context, Scheduler(server_args,
  port_args)) and runs its own event loop, unmodified: event_loop_normal_disagg_prefill
  (disaggregation/prefill.py) for disaggregation_mode "prefill", event_loop_normal_disagg_decode
  (disaggregation/decode.py) for "decode". Round k is iteration k of the prefill loop, then iteration k of the
  decode loop. Each loop runs in its own thread; a baton lets exactly one run at a time, and it passes at the
  first receive of every iteration (the harness's begin_step). The thread that holds the baton holds
  runtime_context.use_context(its own context) while it runs, so each Scheduler reads its own
  ServerArgs-derived configuration (get_disagg(), get_parallel(), ...).
  A scenario (oracle/scenarios-pd/*.json) is a superset of the sched scenario: a prefill and a decode block, and
  per request the arrival step on each side, the prefill leg's token cap, a bootstrap room and the transport's
  delays. The trace (core/disagg/testdata/golden-pd) holds, per round, each side's run_sched step record
  (arrivals, forwards, outputs, "after" state) extended with the P/D state, and the sends, metadata and polls the
  transport saw, in call order.

What is replaced (every replacement is in oracle/mocks.json)
  Everything oracle/harness.py replaces (GPU, clock, platform, sockets), and one more thing: the KV transport.
  ServerArgs resolves disaggregation_transfer_backend to its default, "mooncake"; the oracle registers the
  scenario backend where SGLang's get_kv_class would import Mooncake's classes (a module under
  sglang.srt.disaggregation.mooncake, which defines MooncakeKVManager, MooncakeKVSender, MooncakeKVReceiver and
  MooncakeKVBootstrapServer). Its manager, sender and receiver subclass BaseKVManager/BaseKVSender/BaseKVReceiver
  and implement the poll rules of the contract, in rounds: an event emitted in round r with delay d is visible
  from the start of round r + d. It moves no data. PrefillBootstrapQueue, DecodePreallocQueue,
  DecodeTransferQueue, MetadataBuffers, ReqToMetadataIdxAllocator, send_kv_chunk, move_bootstrapped,
  process_disagg_prefill_transfer_queue, process_decode_queue and every scheduling decision are SGLang's own.

What is not modelled
  Tensor/pipeline/data parallelism, speculative decoding, hybrid, mamba and SWA pools, HiCache, the decode radix
  cache, decode offload, HiSparse, KV checksum, the staging buffer, decode host receive, the "prefill_complete"
  allocation policy and optimistic prefill (a scenario that sets any is refused by name). Transfer failures and
  timeouts (the scenario backend never fails). Requests aborted by the client. The overlap loops
  (event_loop_overlap_disagg_*): they need a second stream and a forward result queue that the CPU harness
  does not give the lock-step; a scenario with "overlap": true is refused. See issues #2351 and #2352.

Usage: python -I oracle/run_pd.py <sglang checkout> <scenario.json> [out.json]
Environment: as oracle/run_scheduler.py.
"""
import contextlib
import json
import multiprocessing
import os
import signal
import sys
import tempfile
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_hicache  # noqa: E402
import run_sched  # noqa: E402
import run_scheduler  # noqa: E402
import step_runner  # noqa: E402

SIDES = ("prefill", "decode")
OTHER = {"prefill": "decode", "decode": "prefill"}
ORACLE_INPUTS = run_sched.ORACLE_INPUTS + ("oracle/run_pd.py",)

# ServerArgs fields a P/D scenario's side may set under "server_args", besides run_sched's.
PD_SERVER_ARGS = ("num_reserved_decode_tokens", "disaggregation_decode_polling_interval",
                  "disaggregation_decode_extra_slots", "max_prefill_tokens", "schedule_conservativeness",
                  "disaggregation_bootstrap_port", "max_running_requests")
# ServerArgs a scenario may not set: each is a feature this port refuses by name (CONTRACT.md).
REFUSED_SERVER_ARGS = {
    "disaggregation_decode_allocation_policy": "early is the only policy modelled",
    "optimistic_prefill_attempts": "0 is the only value modelled",
    "disaggregation_decode_enable_radix_cache": "no decode radix cache",
    "disaggregation_decode_enable_offload_kvcache": "no decode offload",
    "disaggregation_decode_host_receive_threshold": "no decode host receive",
    "disaggregation_enable_kv_checksum": "no KV checksum",
    "enable_hierarchical_cache": "no HiCache", "enable_hisparse": "no HiSparse",
    "speculative_algorithm": "no speculative decoding", "tp_size": "tp=dp=pp=1", "dp_size": "tp=dp=pp=1",
    "pp_size": "tp=dp=pp=1", "disaggregation_transfer_backend": "the scenario backend stands for the default",
}


def copy_no_kv(*args, **kwargs) -> None:
    """A kvcacheio kernel on a device with none: it copies nothing (the oracle compares no KV value)."""
    return None


def refused(scenario: dict) -> list:
    bad = []
    for side in SIDES:
        for k in scenario[side].get("server_args", {}):
            if k in REFUSED_SERVER_ARGS:
                bad.append(f"{side}.server_args.{k}: {REFUSED_SERVER_ARGS[k]}")
            elif k not in run_sched.SCHED_SERVER_ARGS + PD_SERVER_ARGS:
                bad.append(f"{side}.server_args.{k} is not settable by oracle/run_pd.py")
    return bad


def side_scenario(scenario: dict, side: str) -> dict:
    """The scenario as the sched runner's Run takes it, for one side: the arrival step and token cap of
    that side's leg, and the side's pool settings."""
    reqs = []
    for i, r in enumerate(scenario["requests"]):
        if side == "decode" and "decode_arrival_step" in r and r["decode_arrival_step"] is None:
            continue  # the router never sent this request to the decode server (the prefill server refused it)
        leg = {"rid": r["rid"], "prompt": r["prompt"], "ignore_eos": r.get("ignore_eos", True)}
        if side == "prefill":
            leg.update(arrival_step=r["arrival_step"], max_new_tokens=r.get("prefill_max_new_tokens", 1))
        else:
            leg.update(arrival_step=r.get("decode_arrival_step", r["arrival_step"]), max_new_tokens=r["max_new_tokens"])
        reqs.append(leg)
    out = {k: v for k, v in scenario.items() if k not in ("prefill", "decode", "requests")}
    out.update(requests=reqs, overlap=bool(scenario.get("overlap")))
    return out


def rooms_of(scenario: dict) -> dict:
    """{room: request spec}; a request without bootstrap_room gets 1000 + its index."""
    rooms = {}
    for i, r in enumerate(scenario["requests"]):
        room = r.get("bootstrap_room", 1000 + i)
        if room in rooms:
            raise SystemExit(f"bootstrap_room {room} is used by two requests")
        rooms[room] = r
    return rooms


# --- the scenario backend ----------------------------------------------------------------------------

KV_POLL = {"Failed": 0, "Bootstrapping": 1, "WaitingForInput": 2, "Transferring": 3, "Success": 4}

# The function whose frame names the queue a poll belongs to, nearest frame first.
POLL_QUEUES = {"move_bootstrapped": "bootstrap", "resolve_waiting_queue_bootstrap": "waiting",
               "process_disagg_prefill_transfer_queue": "transfer", "_update_handshake_waiters": "prealloc",
               "pop_preallocated": "prealloc", "move_transferred": "transfer", "pop_transferred": "transfer",
               "_preallocate_new_requests": "prealloc"}


def poll_queue() -> str:
    frame = sys._getframe(2)
    seen = []
    while frame is not None:
        name = frame.f_code.co_name
        if name in POLL_QUEUES:
            return POLL_QUEUES[name]
        if "sglang/srt/disaggregation" in frame.f_code.co_filename.replace(os.sep, "/") or "scheduler" in frame.f_code.co_filename:
            seen.append(name)
        frame = frame.f_back
    return "other:" + (seen[0] if seen else "?")


class Transport:
    """The scenario backend's state: what each room's two ends have done, and in which round."""

    def __init__(self, pair: "PairRun"):
        self.pair = pair
        self.rooms = rooms_of(pair.scenario)
        self.state = {room: {"metadata_round": None, "last_send_round": None, "dst_aux": None} for room in self.rooms}
        self.args = {}  # the KVArgs each side's manager was built with, by side

    def move_aux(self, room: int, src_aux: int) -> None:
        """The data the transport moves that a decision reads: the prefill's metadata-buffer row (the first
        output token and what goes with it) lands in the decode's row, written through the pointers the two
        managers registered, as the engines write it."""
        import ctypes

        src, dst, to = self.args["prefill"], self.args["decode"], self.state[room]["dst_aux"]
        for i, n in enumerate(src.aux_item_lens):
            ctypes.memmove(dst.aux_data_ptrs[i] + to * n, src.aux_data_ptrs[i] + src_aux * n, n)

    def register(self, side: str, args) -> None:
        self.args[side] = args

    def spec(self, room: int) -> dict:
        return self.rooms[room]

    def delays(self, room: int) -> dict:
        d = self.spec(room).get("backend", {})
        return {k: int(d.get(k, 1)) for k in ("connect_delay", "dest_delay", "transfer_delay")}

    def record(self, side: str, key: str, rec: dict) -> None:
        self.pair.subs[side].steps[-1][key].append(rec)


def make_backend(pair: "PairRun") -> types.ModuleType:
    """The module SGLang's get_kv_class imports Mooncake's classes from, with the scenario backend's."""
    import numpy as np  # noqa: F401  (the base classes' signatures)
    from sglang.srt.disaggregation.base.conn import (BaseKVManager, BaseKVReceiver, BaseKVSender, KVPoll,
                                                    KVTransferMetric)

    assert [KV_POLL[n] for n in KV_POLL] == [getattr(KVPoll, n) for n in KV_POLL], "KVPoll values changed"
    tp = Transport(pair)

    class PrefillInfo:
        dp_size = 1
        follow_bootstrap_room = False

    class PrefillInfoTable(dict):
        # The decode side's Add path reads the peer's parallel info from this table: one prefill rank.
        def get(self, key, default=None):
            return PrefillInfo()

    class ScenarioKVManager(BaseKVManager):
        def __init__(self, args, disaggregation_mode, server_args, is_mla_backend=False):
            self.kv_args = args
            self.disaggregation_mode = disaggregation_mode
            tp.register(str(disaggregation_mode.value), args)
            self.prefill_info_table = PrefillInfoTable()

        def register_to_bootstrap(self):
            pass

    class ScenarioKVSender(BaseKVSender):
        def __init__(self, mgr, bootstrap_addr, bootstrap_room, req_has_disagg_prefill_dp_rank=False):
            self.kv_mgr = mgr
            self.bootstrap_room = bootstrap_room
            self.conclude_state = None

        def init(self, num_kv_indices, aux_index=None):
            self.num_pages, self.aux_index = num_kv_indices, aux_index

        def send(self, kv_indices, state_indices=None, num_kv_tokens=None, **kw):
            loc = sys._getframe(1)
            while loc is not None and loc.f_code.co_name != "_send_kv_chunk":
                loc = loc.f_back
            names = loc.f_locals if loc is not None else {}
            last = bool(names.get("segment_is_last"))
            rid = tp.spec(self.bootstrap_room)["rid"]
            tp.record("prefill", "sends", {
                "side": "prefill", "rid": rid, "room": self.bootstrap_room, "start_idx": int(names.get("seg_start", -1)),
                "end_idx": int(names.get("seg_end", -1)), "last_chunk": last, "num_pages": int(len(kv_indices)),
                "tokens": None if num_kv_tokens is None else int(num_kv_tokens)})
            if last:
                tp.state[self.bootstrap_room]["last_send_round"] = pair.round()
                tp.move_aux(self.bootstrap_room, self.aux_index)

        def poll(self):
            st, d, now = tp.state[self.bootstrap_room], tp.delays(self.bootstrap_room), pair.round()
            if self.conclude_state is not None:
                out = self.conclude_state
            elif st["metadata_round"] is None or now < st["metadata_round"] + d["dest_delay"]:
                out = KVPoll.Bootstrapping
            elif st["last_send_round"] is None:
                out = KVPoll.WaitingForInput
            elif now < st["last_send_round"] + d["transfer_delay"]:
                out = KVPoll.Transferring
            else:
                out = KVPoll.Success
            tp.record("prefill", "polls", {"side": "prefill", "queue": poll_queue(),
                                           "rid": tp.spec(self.bootstrap_room)["rid"], "poll": int(out)})
            return out

        def should_send_kv_chunk(self, num_pages, last_chunk):
            return num_pages > 0 or last_chunk

        def get_transfer_metric(self):
            return KVTransferMetric()

        def failure_exception(self):
            raise RuntimeError("scenario KV sender failed")

        def abort(self):
            self.conclude_state = KVPoll.Failed

    class ScenarioKVReceiver(BaseKVReceiver):
        def __init__(self, mgr, bootstrap_addr, bootstrap_room=None):
            self.kv_mgr = mgr
            self.bootstrap_room = bootstrap_room
            self.created_round = pair.round()
            self.bootstrap_done = False
            self.abort_notified = False
            self.require_staging = False
            self.conclude_state = None
            self.bootstrap_infos = []

        def init(self, prefill_dp_rank):
            self.bootstrap_done = True

        def send_metadata(self, kv_indices, aux_index=None, state_indices=None, decode_prefix_len=None, **kw):
            tp.state[self.bootstrap_room]["metadata_round"] = pair.round()
            tp.state[self.bootstrap_room]["dst_aux"] = int(aux_index)
            tp.record("decode", "metadata", {
                "side": "decode", "rid": tp.spec(self.bootstrap_room)["rid"], "room": self.bootstrap_room,
                "dst_pages": int(len(kv_indices)), "prefix_len": None if decode_prefix_len is None else int(decode_prefix_len),
                "aux_index": None if aux_index is None else int(aux_index)})

        def poll(self):
            st, d, now = tp.state[self.bootstrap_room], tp.delays(self.bootstrap_room), pair.round()
            if self.conclude_state is not None:
                out = self.conclude_state
            elif not self.bootstrap_done or now < self.created_round + d["connect_delay"]:
                out = KVPoll.Bootstrapping
            elif st["metadata_round"] is None:
                out = KVPoll.WaitingForInput
            elif st["last_send_round"] is None or now < st["last_send_round"] + d["transfer_delay"]:
                out = KVPoll.Transferring
            else:
                out = KVPoll.Success
            tp.record("decode", "polls", {"side": "decode", "queue": poll_queue(),
                                          "rid": tp.spec(self.bootstrap_room)["rid"], "poll": int(out)})
            return out

        def failure_exception(self):
            raise RuntimeError("scenario KV receiver failed")

        def abort(self):
            self.conclude_state = KVPoll.Failed

        def ensure_abort_notified(self, *, force_arm=False):
            pass

    class ScenarioKVBootstrapServer:
        def __init__(self, host, port):
            raise RuntimeError("the scenario backend has no bootstrap server")

    mod = types.ModuleType("sglang.srt.disaggregation.mooncake")
    vars(mod).update(MooncakeKVManager=ScenarioKVManager, MooncakeKVSender=ScenarioKVSender,
                     MooncakeKVReceiver=ScenarioKVReceiver, MooncakeKVBootstrapServer=ScenarioKVBootstrapServer)
    return mod


# --- the pair of runs ----------------------------------------------------------------------------------


def pd_state(side: str, s) -> dict:
    """The P/D state a scheduler holds between two loop iterations."""
    if side == "prefill":
        q = s.disagg_prefill_bootstrap_queue
        waiting = list(q.queue) + list(s.waiting_queue) + list(s.disagg_prefill_transfer_queue)
        return {"bootstrap_queue": [r.rid for r in q.queue],
                "transfer_queue": [r.rid for r in s.disagg_prefill_transfer_queue],
                "metadata_free": int(s.req_to_metadata_buffer_idx_allocator.available_size()),
                "pending_bootstrap": {r.rid: bool(r.pending_bootstrap) for r in waiting}}
    q, t = s.disagg_decode_prealloc_queue, s.disagg_decode_transfer_queue
    return {"prealloc_queue": [d.req.rid for d in q.queue.items()],
            "transfer_queue": [d.req.rid for d in t.queue.items()],
            "retracted_queue": [r.rid for r in q.retracted_queue],
            "metadata_free": int(s.req_to_metadata_buffer_idx_allocator.available_size()),
            "prealloc_tokens": int(q.num_tokens_pending_prealloc),
            "pre_allocated_tokens": int(q.num_tokens_pre_allocated)}


def idle(side: str, s) -> bool:
    """No request is queued in the P/D machinery of this scheduler."""
    st = pd_state(side, s)
    keys = ("bootstrap_queue", "transfer_queue") if side == "prefill" else ("prealloc_queue", "transfer_queue", "retracted_queue")
    return not any(st[k] for k in keys) and not s.waiting_queue and not s.running_batch.reqs


def make_pd_run_class():
    import harness

    base = run_sched.make_run_class()

    class PDRun(base):
        """One side's Run: the sched runner's, with the P/D state in "after", the transport's records, the
        bootstrap fields of its requests, and a shutdown decided for both sides together."""

        def __init__(self, scenario, sglang_root, pair, side):
            super().__init__(scenario, sglang_root)
            self.pair, self.side = pair, side
            self.rooms = {spec["rid"]: room for room, spec in rooms_of(pair.scenario).items()}
            self.pending_sched = None

        def begin_step(self):
            prev = self.steps[-1] if self.steps else None
            reqs = super().begin_step()
            sched = run_sched.event_loop_scheduler()
            if prev is not None and "after" in prev:
                prev["after"].update(pd_state(self.side, sched))
            for key in ("sends", "metadata", "polls"):
                self.steps[-1][key] = []
            for req in reqs:
                if hasattr(req, "rid") and req.rid in self.rooms:
                    req.bootstrap_host, req.bootstrap_port, req.bootstrap_room = "127.0.0.1", 8998, self.rooms[req.rid]
            return reqs

        def set_on_step(self, fn):
            self.on_step = fn

        def finish(self, sched):
            """After the loop returned: the last step's state."""
            if self.steps:
                self.steps[-1]["after"] = {**run_sched.state_of(sched), **pd_state(self.side, sched)}

        def done(self):
            return self.pair.shutdown_now(self)

    return PDRun


class PairRun:
    """What oracle/harness.py's replacements call as `run`: each call goes to the Run of the side whose
    thread makes it. Also the baton."""

    def __init__(self, scenario: dict, sglang_root: str):
        self.scenario = scenario
        self.sglang_root = os.path.realpath(sglang_root)
        self.problems: list = []
        self.clock = None
        run_class = make_pd_run_class()
        self.subs = {s: run_class(side_scenario(scenario, s), sglang_root, self, s) for s in SIDES}
        self.cond = threading.Condition()
        self.turn = "prefill"
        self.calls = {s: 0 for s in SIDES}
        self.thread_side: dict = {}
        self.building = "prefill"
        self.contexts: dict = {}
        self.stacks = {s: contextlib.ExitStack() for s in SIDES}
        self.ended = {s: False for s in SIDES}
        self.failed = None
        self.shutdown_round = None
        self.sched: dict = {}

    # which side is calling
    def side(self) -> str:
        return self.thread_side.get(threading.get_ident(), self.building)

    def build(self, side: str, ctx) -> None:
        self.contexts[side], self.building = ctx, side

    def built(self, side: str, sched) -> None:
        self.sched[side] = sched

    def sub(self):
        return self.subs[self.side()]

    # the Run interface harness.install and the replaced sockets use
    @property
    def step(self):
        return self.sub().step

    def round(self) -> int:
        return self.sub().step

    def use_clock(self, clock):
        self.clock = clock
        for s in self.subs.values():
            s.use_clock(clock)

    def note_classes(self, classes):
        self.sub().note_classes(classes)

    def record_forward(self, rec):
        self.sub().record_forward(rec)

    def record_output(self, obj):
        self.sub().record_output(obj)

    def begin_step(self):
        side = self.side()
        self.pass_baton(side)
        return self.subs[side].begin_step()

    # the baton
    def enter(self, side: str) -> None:
        """The side's thread takes the baton for its start: the prefill side holds it already, the decode side
        waits for the prefill side's first iteration to end. It then holds its own context."""
        import sglang.srt.runtime_context as rc

        with self.cond:
            self.thread_side[threading.get_ident()] = side
            self.cond.wait_for(lambda: self.turn == side or self.failed)
            if self.failed:
                raise RuntimeError("the other side failed")
            self.stacks[side].enter_context(rc.use_context(self.contexts[side]))

    def pass_baton(self, side: str) -> None:
        """At the first receive of an iteration after the side's first: leave this side's context, give the baton
        to the other side, and wait for it to come back, unless the other side has ended."""
        import sglang.srt.runtime_context as rc

        other, n = OTHER[side], self.calls[side]
        self.calls[side] += 1
        if n == 0:
            return
        with self.cond:
            if self.failed:
                raise RuntimeError("the other side failed")
            if self.ended[other]:
                return
            self.stacks[side].close()
            self.turn = other
            self.cond.notify_all()
            self.cond.wait_for(lambda: self.turn == side or self.failed)
            if self.failed:
                raise RuntimeError("the other side failed")
            self.stacks[side].enter_context(rc.use_context(self.contexts[side]))

    def leave(self, side: str, error=None) -> None:
        with self.cond:
            self.stacks[side].close()
            self.ended[side] = True
            if error is not None:
                self.failed = error
            self.turn = OTHER[side]
            self.cond.notify_all()

    def shutdown_now(self, sub) -> bool:
        """Whether both sides are done at this round, decided once, by the first side to ask in it."""
        k = sub.step
        if self.shutdown_round is None:
            ok = all(self.sides_done(s, k) for s in SIDES)
            if ok:
                self.shutdown_round = k
        return self.shutdown_round == k

    def sides_done(self, side: str, k: int) -> bool:
        sub = self.subs[side]
        return (k > max(sub.arrivals, default=0) and set(sub.finished) >= sub.expected
                and idle(side, self.sched[side]))


def child(scenario: dict, sglang_root: str, out_path: str) -> None:
    run_scheduler.arm_hang_dump()
    for name in [n for n in os.environ if n.startswith("SGLANG_")]:
        del os.environ[name]
    os.environ.update(run_scheduler.KEPT_SGLANG_ENV)
    os.environ.update(run_scheduler.rendezvous_env(out_path))
    import stubs

    stubs.install()
    import harness

    import sglang.srt.runtime_context as rc

    pair = PairRun(scenario, sglang_root)
    harness.install(pair)
    sys.modules["sglang.srt.disaggregation.mooncake"] = make_backend(pair)
    # gpu: the decode server's default retraction backup is a HiCache host pool (see mocks.json for the two steps
    # of an L2 transfer the oracle replaces, as run_hicache.py's recorded scenarios do).
    run_hicache.install_host_register_noop()
    # The retraction backup also moves whole layers (sgl_kernel.kvcacheio, as pool_host/mha.py:62-76 imports them
    # on CUDA): none runs here, and no value they copy is read by a decision.
    import sglang.srt.mem_cache.pool_host.mha as host_mha

    for kernel in ("transfer_kv_all_layer", "transfer_kv_all_layer_direct_lf_pf", "transfer_kv_all_layer_lf_pf",
                   "transfer_kv_all_layer_lf_ph", "transfer_kv_all_layer_mla_lf_pf", "transfer_kv_per_layer",
                   "transfer_kv_per_layer_direct_pf_lf", "transfer_kv_per_layer_mla", "transfer_kv_per_layer_mla_pf_lf",
                   "transfer_kv_per_layer_pf_lf", "transfer_kv_per_layer_ph_lf"):
        setattr(host_mha, kernel, copy_no_kv)
    runner = step_runner.install()
    pair.subs["decode"].set_on_step(runner.boundary)

    # transport: the shared Mooncake transfer engine that Scheduler.__init__ starts for a PD server.
    import sglang.srt.distributed.bootstrap as bootstrap

    def no_transfer_engine(*, gpu_id):
        return None

    bootstrap.maybe_init_shared_mooncake_transfer_engine = no_transfer_engine

    # environment: the process's parallel runtime (torch.distributed WORLD and the model-parallel groups) is built
    # once, by the first Scheduler's own init_parallel_runtime. The second Scheduler is the same single rank of the
    # same single-rank world (tp=dp=pp=1), so its context takes the group handles the first one's recorded.
    real_init = bootstrap.init_parallel_runtime
    first_groups = []

    def init_parallel_runtime_once(**kw):
        if not first_groups:
            real_init(**kw)
            first_groups.append(dict(rc.get_parallel()._stamp))
            return
        have = rc.get_parallel()._stamp
        rc.get_parallel().override_permanently(**{k: v for k, v in first_groups[0].items() if k not in have})

    bootstrap.init_parallel_runtime = init_parallel_runtime_once
    from sglang.srt.environ import envs
    from sglang.srt.managers.scheduler import (Scheduler, activate_foundry, configure_scheduler_process, load_plugins,
                                               resolve_spawn_dp_rank)
    from sglang.srt.server_args import PortArgs

    load_plugins()
    args, config = {}, {}
    for side in SIDES:
        args[side] = pd_server_args(scenario, side)
    receive = {"max_recv_per_poll": envs.SGLANG_SCHEDULER_MAX_RECV_PER_POLL.get(),
               "scheduler_recv_interval": args["prefill"].scheduler_recv_interval}
    if receive["max_recv_per_poll"] >= 0 or receive["scheduler_recv_interval"] > 1:
        raise SystemExit(f"the oracle counts a step per loop iteration and needs the default receive settings, not {receive}")
    inits = {}
    for side in SIDES:
        a = args[side]
        activate_foundry(a)
        dp_rank = resolve_spawn_dp_rank(None)
        ctx = rc.create_context(a, role="scheduler", ranks=rc.SpawnRanks(
            world_rank=rc.spawn_world_rank(a, tp_rank=0, pp_rank=0), dp_rank=dp_rank, gpu_id=0))
        pair.build(side, ctx)
        with rc.use_context(ctx):
            if side == "prefill":
                configure_scheduler_process(a, 0)
            s = Scheduler(a, PortArgs.init_new(a))
            pipe = run_scheduler.InitInfo()
            pipe.send(s.get_init_info())
            inits[side] = pipe.sent[0] if isinstance(pipe.sent[0], dict) else {}
            config[side] = pd_config_of(side, s)
        pair.built(side, s)

    def loop(side):
        s, err = pair.sched[side], None
        try:
            pair.enter(side)
            s.run_event_loop()
            pair.subs[side].finish(s)
        except BaseException as e:  # reported by the parent; the other side must not wait for this one
            import traceback

            traceback.print_exc()
            err = e
        finally:
            pair.leave(side, err)

    threads = [threading.Thread(target=loop, args=(side,), name=side) for side in SIDES]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for side in SIDES:
        s = pair.sched[side]
        with rc.use_context(pair.contexts[side]):
            s.metrics_reporter._shutdown_fpm()
            if s.gracefully_exit:
                s.release_host_resources()
    if pair.failed:
        raise SystemExit(f"a scheduler thread failed: {pair.failed!r}")

    rounds = max(len(sub.steps) for sub in pair.subs.values())
    steps = []
    for k in range(rounds):
        row = {"step": k}
        for side in SIDES:
            sub = pair.subs[side]
            row[side] = sub.steps[k] if k < len(sub.steps) else None
            if row[side] is not None:
                row[side] = {key: v for key, v in row[side].items() if key != "step"}
        steps.append(row)
    result = {
        "steps": steps,
        "finished_by_side": {side: pair.subs[side].finished for side in SIDES},
        "shutdown_sent": {side: pair.subs[side].shutdown_sent for side in SIDES},
        "truncated": any(pair.subs[side].truncated for side in SIDES),
        "pool": {side: {"max_total_num_tokens": inits[side].get("max_total_num_tokens"),
                        "max_req_input_len": inits[side].get("max_req_input_len")} for side in SIDES},
        "classes": {side: pair.subs[side].classes for side in SIDES},
        "receive": receive,
        "sglang_env": dict(sorted(run_scheduler.KEPT_SGLANG_ENV.items())),
        "resolved": {side: {k: getattr(args[side], k) for k in sorted(scenario["record_server_args"])} for side in SIDES}
        if "record_server_args" in scenario else {},
        "config": config,
        "harness_problems": pair.problems + [p for sub in pair.subs.values() for p in sub.problems] + harness.clock_problems(),
    }
    with open(out_path, "w") as f:
        json.dump(result, f)


def pd_server_args(scenario: dict, side: str):
    from sglang.srt.server_args import ServerArgs

    sc = scenario[side]
    extra = dict(sc.get("server_args", {}))
    for key in ("chunked_prefill_size", "schedule_policy", "disable_radix_cache"):
        if key in sc:
            extra[key] = sc[key]
    return ServerArgs(
        model_path=os.environ["ORACLE_MODEL"], load_format="dummy", skip_tokenizer_init=True, device="cpu",
        attention_backend="torch_native", sampling_backend="pytorch", disable_cuda_graph=True,
        random_seed=scenario["seed"], page_size=sc["page_size"], max_total_tokens=sc["max_total_tokens"],
        max_running_requests=sc["max_running_requests"], disable_overlap_schedule=not scenario.get("overlap"),
        disaggregation_mode=side, **extra)


def pd_config_of(side: str, s) -> dict:
    """run_sched's config, and the P/D settings the Go loops are configured from."""
    from sglang.srt.runtime_context import get_disagg

    cfg = run_sched.config_of(s)
    d = get_disagg()
    pd = {
        "disaggregation_mode": str(s.disaggregation_mode.value),
        "num_reserved_decode_tokens": int(d.num_reserved_decode_tokens),
        "disaggregation_decode_polling_interval": int(d.disaggregation_decode_polling_interval),
        "metadata_buffer_size": int(s.req_to_metadata_buffer_idx_allocator.size),
        "req_pool_size": int(s.req_to_token_pool.size),
        "transfer_backend": str(d.disaggregation_transfer_backend),
        "allocation_policy": str(d.disaggregation_decode_allocation_policy),
        "optimistic_prefill_attempts": int(d.optimistic_prefill_attempts),
    }
    if side == "prefill":
        pd["max_bootstrap_input_len"] = int(s.disagg_prefill_bootstrap_queue.max_input_len)
    else:
        pd["extra_slots"] = int(d.disaggregation_decode_extra_slots)
    return {**cfg, "pd": pd}


def trace_problems(result: dict, scenario: dict) -> list:
    """Why a run's result is not a trace of SGLang's own P/D schedulers running the scenario."""
    expected_of = {side: {r["rid"] for r in side_scenario(scenario, side)["requests"]} for side in SIDES}
    problems = list(result.get("harness_problems", []))
    if result["truncated"]:
        problems.append(f"the scenario did not finish within max_steps {scenario['max_steps']}")
    for side in SIDES:
        if set(result["finished_by_side"][side]) != expected_of[side]:
            problems.append(f"{side}: finished {sorted(result['finished_by_side'][side])}, expected {sorted(expected_of[side])}")
        if not result["shutdown_sent"][side]:
            problems.append(f"{side}: the event loop returned before the harness sent its ShutdownReq")
    kind = "overlap" if scenario.get("overlap") else "normal"
    want = {"prefill": f"event_loop_{kind}_disagg_prefill", "decode": f"event_loop_{kind}_disagg_decode"}
    files = {"prefill": "python/sglang/srt/disaggregation/prefill.py", "decode": "python/sglang/srt/disaggregation/decode.py"}
    forwards = {s: 0 for s in SIDES}
    for step in result["steps"]:
        for side in SIDES:
            for fwd in (step[side] or {}).get("forwards", []):
                forwards[side] += 1
                loop = fwd["loop"]
                if loop.get("function") != want[side] or loop.get("upstream_code") is not True or loop.get("file") != files[side]:
                    problems.append(f"step {step['step']}: a {side} forward pass ran from {loop}, not from SGLang's {want[side]} at the checkout")
    for side in SIDES:
        if not forwards[side]:
            problems.append(f"no {side} forward pass ran")
        if result["classes"][side].get("tree_core") != "UnifiedTreeCore":
            problems.append(f"{side}: the tree core is {result['classes'][side].get('tree_core')!r}, not the Python UnifiedTreeCore (SGL-1)")
        if result["config"][side]["pd"]["transfer_backend"] != "mooncake":
            problems.append(f"{side}: ServerArgs resolved the transfer backend to {result['config'][side]['pd']['transfer_backend']!r}")
    return problems


def main() -> int:
    if len(sys.argv) not in (3, 4):
        print(__doc__.split("Usage:", 1)[1].split("\n\n", 1)[0].strip(), file=sys.stderr)
        return 2
    sglang_root, scenario_path = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) == 4 else None
    import traces

    if traces.refuses_write(out):
        print(traces.REFUSAL, file=sys.stderr)
        return 2
    sys.path.insert(0, os.path.join(os.path.abspath(sglang_root), "python"))
    with open(scenario_path) as f:
        scenario = json.load(f)
    bad = refused(scenario)
    if bad:
        print("refused: " + "; ".join(bad), file=sys.stderr)
        return 2
    prov = traces.provenance(4, sglang_root, scenario_path, scenario, ORACLE_INPUTS)
    quit_seen = []
    signal.signal(signal.SIGQUIT, lambda *a: quit_seen.append(True))
    with tempfile.TemporaryDirectory() as tmp:
        result_path = os.path.join(tmp, "result.json")
        proc = multiprocessing.get_context("fork").Process(target=child, args=(scenario, sglang_root, result_path))
        proc.start()
        proc.join(run_scheduler.JOIN_TIMEOUT_S)
        if proc.is_alive():
            proc.terminate()
            proc.join(10)
            print(f"the scheduler process did not finish in {run_scheduler.JOIN_TIMEOUT_S} s; terminated", file=sys.stderr)
            return 1
        if quit_seen or proc.exitcode != 0 or not os.path.exists(result_path):
            print(f"the scheduler process failed (exit {proc.exitcode}, SIGQUIT {bool(quit_seen)})", file=sys.stderr)
            return 1
        with open(result_path) as f:
            result = json.load(f)
    problems = trace_problems(result, scenario)
    for p in problems:
        print(p, file=sys.stderr)
    if problems:
        return 1
    traces.write(out, {"provenance": prov, **result})
    return 0


if __name__ == "__main__":
    sys.exit(main())
