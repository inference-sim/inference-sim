# Original to blis-vllm.
"""Tier-3 oracle: vLLM's EngineCore batch queue driven through a scenario, on CPU.

Each engine step is vLLM's own EngineCore.step_with_batch_queue
(vllm/v1/engine/core.py:774-900@3b3ffc97), called unmodified on an EngineCore that holds vLLM's
real scheduler: the AsyncScheduler when the scenario turns async scheduling on, the
Scheduler otherwise, built by vLLM's own CPU test helper (tests/v1/core/utils.py
create_scheduler) with pipeline_parallel_size from the scenario. The batch queue's size is
vLLM's own VllmConfig.max_concurrent_batches (vllm/config/vllm.py:660-666@3b3ffc97) for the
scenario's async and PP settings.

What is replaced, all listed in oracle/mocks.json:

- the executor (the GPU): execute_model and sample_tokens return futures that resolve to
  the shared GPU mock's ModelRunnerOutput when the batch queue pops them, so batches complete
  in the order they were queued, as they do on one device;
- EngineCore's construction: the model, the KV-cache profiling and the worker processes
  (EngineCore.__init__, core.py:137-293@3b3ffc97) need a GPU, so the oracle builds the EngineCore with
  object.__new__ and sets the attributes step and step_with_batch_queue read, to the values __init__
  would give them (batch_queue_size = max_concurrent_batches, a deque of that length, no
  deferred step, the PP admission flag, the scheduler, no structured output, the prefill
  schedule interval and executed-step count, and use_spec_decode and check_for_draft_tokens as
  __init__ sets them from the speculative config, core.py:217-220@3b3ffc97);
- with a drafter, tier 2's: vLLM's own SpeculativeConfig on a configuration-only draft
  checkpoint (oracle/drafts), the drafter's proposals (DraftTokenIds, num_speculative_tokens
  for every request the last executed batch ran, handed over by vLLM's own post_step), and
  the scenario's acceptance as the verify step's input;
- the CPU platform's override of async scheduling: vllm/platforms/cpu.py:358-360@3b3ffc97
  turns async scheduling off on CPU ("not required on CPU"), so the oracle sets the
  scheduler config's async_scheduling back to the scenario's value after the platform ran,
  and builds the scheduler class get_scheduler_cls() picks for it
  (vllm/config/scheduler.py:328-336@3b3ffc97).

The pin has one model runner (the V2 runner; aac1b2a4f3 "[Core] Remove Model Runner V1
(#63373)") and no use_v2_model_runner setting: a scenario that states it false is refused, as vLLM
refuses the V1 runner (vllm/platforms/interface.py:1697-1702@3b3ffc97); true selects nothing and
is not recorded.

No decision code is patched: schedule(), update_from_output(), _update_after_schedule and
step_with_batch_queue itself run as released.

The GPU mock decides nothing: which requests of a batch sample is read from the scheduler's
own state when the batch executes (is_prefill_chunk, which _update_after_schedule sets for
exactly that batch, core/sched/scheduler.py:2022@3b3ffc97), as tier 2 reads it, and what they
sample is the scenario's assigned output, the last token as EOS, consumed in completion
order. A request scheduled one step ahead of its sampled tokens (async scheduling's
placeholder step) samples once per step like any decode.

Usage: python -I oracle/run_enginecore.py <vllm checkout> <scenario.json | dir> [out dir]
"""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from collections import deque
from concurrent.futures import Future


def main() -> None:
    vllm_root, path = sys.argv[1], sys.argv[2]
    if os.path.isdir(path):
        out_dir = sys.argv[3] if len(sys.argv) > 3 else path
        # Golden traces are never overwritten without review (docs/testing.md).
        if "testdata/golden" in os.path.abspath(out_dir).replace(os.sep, "/") and \
                os.environ.get("BLIS_VLLM_ALLOW_GOLDEN_UPDATE") != "1":
            sys.exit("refusing to write golden traces: set BLIS_VLLM_ALLOW_GOLDEN_UPDATE=1, and add "
                     "a golden-reviewed: <trace>: <reason> trailer for each trace the commit changes")
        names = sorted(f for f in os.listdir(path)
                       if f.endswith(".json") and not f.endswith((".trace.json", ".metrics.json")))
        for name in names:
            trace = run_one(vllm_root, os.path.join(path, name))
            with open(os.path.join(out_dir, name[:-5] + ".trace.json"), "w") as f:
                json.dump(trace, f, indent=1, sort_keys=True)
        return
    print(json.dumps(run_one(vllm_root, path), indent=1, sort_keys=True))


def run_one(vllm_root: str, scenario_path: str) -> dict:
    if vllm_root not in sys.path:
        sys.path.append(vllm_root)
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
    model = os.environ.get("ORACLE_MODEL", "facebook/opt-125m")

    import tests.v1.core.utils as helpers  # noqa: E402
    from tests.v1.core.utils import EOS_TOKEN_ID  # noqa: E402

    if not os.path.abspath(helpers.__file__).startswith(os.path.abspath(vllm_root) + os.sep):
        sys.exit("tests.v1.core.utils did not resolve into the vLLM checkout")
    from vllm.sampling_params import SamplingParams  # noqa: E402
    from vllm.utils.hashing import sha256  # noqa: E402
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash  # noqa: E402
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler  # noqa: E402
    from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
    from vllm.v1.outputs import ModelRunnerOutput  # noqa: E402
    from vllm.v1.request import Request  # noqa: E402

    with open(scenario_path) as f:
        sc = json.load(f)
    cfg = sc["config"]
    block_size = cfg["block_size"]
    async_sched = bool(cfg.get("async_scheduling", False))
    pp = int(cfg.get("pipeline_parallel_size", 1))
    # The pin has one model runner and no setting that selects it: a stated false is refused, as
    # vLLM refuses V1, and nothing is recorded.
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from run_scheduler import refuse_v1_runner  # noqa: E402
    refuse_v1_runner(cfg, scenario_path)

    spec = cfg.get("speculative")
    sched_kwargs = dict(
        model=model,
        max_num_seqs=cfg["max_num_seqs"],
        max_num_batched_tokens=cfg["max_num_batched_tokens"],
        long_prefill_token_threshold=cfg.get("long_prefill_token_threshold", 0),
        enable_prefix_caching=cfg.get("enable_prefix_caching", False),
        enable_chunked_prefill=cfg.get("enable_chunked_prefill", True),
        num_blocks=cfg["num_blocks"],
        block_size=block_size,
        max_model_len=cfg.get("max_model_len"),
        scheduling_policy=cfg.get("scheduling_policy", "fcfs"),
        pipeline_parallel_size=pp,
        async_scheduling=async_sched,
        scheduler_cls=AsyncScheduler if async_sched else Scheduler,
    )
    if spec or cfg.get("scheduler_config"):
        # The drafter is tier 2's (oracle/run_scheduler.py build_scheduler): vLLM's own
        # SpeculativeConfig on a configuration-only draft checkpoint (oracle/drafts), which
        # names the drafter's architecture and its num_nextn_predict_layers, never weights.
        # The SchedulerConfig fields a scenario states by name ("scheduler_config", such as
        # prefill_schedule_interval, which EngineCore reads, core.py:281, 706-710@3b3ffc97) go
        # to vLLM's own SchedulerConfig the same way, which validates them.
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        from run_scheduler import build_scheduler  # noqa: E402

        scheduler = build_scheduler(helpers, helpers.create_scheduler, model, cfg, extra={
            "async_scheduling": async_sched, "pipeline_parallel_size": pp,
            "scheduler_cls": AsyncScheduler if async_sched else Scheduler})
    else:
        scheduler = helpers.create_scheduler(**sched_kwargs)
    vllm_config, batch_queue_size = restore_async(scheduler, async_sched)
    if async_sched:
        assert isinstance(scheduler, AsyncScheduler)
        assert scheduler.decode_stagger == pp

    init_none_hash(sha256)
    # The engine core builds the hasher with vllm_config.num_hash_lookahead_tokens
    # (vllm/v1/engine/core.py:258-268@3b3ffc97), so an EAGLE-family drafter with prefix caching
    # and no KV connector hashes the tokens past each block; the harness does the same.
    hasher = get_request_block_hasher(block_size, sha256, vllm_config.num_hash_lookahead_tokens)
    by_id = {r["id"]: r for r in sc["requests"]}
    pending = sorted(sc["requests"], key=lambda r: (r["arrival_step"], r["id"]))
    sampled = {r["id"]: 0 for r in sc["requests"]}
    # Draft acceptance is the scenario's input (#2021 B3), one entry per verify step, as tier 2
    # reads it (oracle/run_scheduler.py).
    accepted_plan = {r["id"]: list(r.get("accepted", [])) for r in sc["requests"]}
    verify_steps = {r["id"]: 0 for r in sc["requests"]}
    num_spec = scheduler.num_spec_tokens
    batches: list[dict] = []
    steps: list[dict] = []
    finished: dict[str, dict] = {}

    gpu = MockGPU(lambda: scheduler, by_id, sampled, accepted_plan, verify_steps, num_spec, async_sched,
                  batches, ModelRunnerOutput, EOS_TOKEN_ID)
    core = engine_core(scheduler, vllm_config, batch_queue_size, async_sched, bool(spec), gpu)

    def add_arrivals(upto: int) -> None:
        while pending and pending[0]["arrival_step"] <= upto:
            r = pending.pop(0)
            params = SamplingParams(max_tokens=r.get("max_tokens", 1 << 20))
            params.update_from_generation_config({}, EOS_TOKEN_ID)
            scheduler.add_request(Request(
                request_id=r["id"], prompt_token_ids=list(r["prompt"]), sampling_params=params,
                pooling_params=None, arrival_time=float(r["arrival_step"]),
                priority=r.get("priority", 0), block_hasher=hasher))

    step = 0
    max_steps = sc.get("max_steps", 10000)
    step_fn = core.step_with_batch_queue if core.batch_queue is not None else None
    while step < max_steps:
        add_arrivals(step)
        has_work = scheduler.has_requests() or bool(core.batch_queue)
        if not has_work and not pending:
            break
        if not has_work:
            steps.append({"step": step, "idle": True})
            step += 1
            continue
        before = len(batches)
        if step_fn is not None:
            outputs, executed = step_fn()
        else:
            outputs, executed = core.step()
        # EngineCore._process_engine_step calls post_step after every step
        # (vllm/v1/engine/core.py:1947-1957@3b3ffc97): without async scheduling, a drafter's
        # proposals reach the scheduler there. It is vLLM's own method, run as released.
        core.post_step(executed)
        done = []
        for eco in (outputs or {}).values():
            for o in eco.outputs:
                if o.finish_reason is not None:
                    done.append(o.request_id)
                    finished[o.request_id] = {"reason": str(o.finish_reason),
                                              "output_tokens": sampled[o.request_id], "step": step}
        rec = {
            "step": step,
            "scheduled_batch": batches[before]["batch"] if len(batches) > before else None,
            "queue_len": len(core.batch_queue) if core.batch_queue is not None else 0,
            "processed": outputs is not None,
            "finished": sorted(done),
        }
        rec.update(_kv(scheduler))
        steps.append(rec)
        step += 1

    here = os.path.dirname(os.path.abspath(__file__))
    return {
        "provenance": provenance(vllm_root, scenario_path, here, {
            "async_scheduling": async_sched, "pipeline_parallel_size": pp,
            "max_concurrent_batches": batch_queue_size,
            "scheduler_class": type(scheduler).__name__}),
        "batches": batches,
        "steps": steps,
        "finished": dict(sorted(finished.items())),
    }


class Done:
    """A future that has already resolved."""

    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value


class Lazy:
    """A future resolved when the batch queue pops it: the GPU mock runs in completion order,
    which on one device is the order the batches were queued."""

    def __init__(self, fn):
        self._fn, self._value, self._done = fn, None, False

    def result(self):
        if not self._done:
            self._value, self._done = self._fn(), True
        return self._value


class MockGPU:
    """The shared GPU mock for one engine (oracle/mocks.json): which requests of a batch sample
    is read from the scheduler's own state when the batch executes (is_prefill_chunk, set by
    _update_after_schedule for exactly this batch); what they sample is the scenario's assigned
    output, the last token as EOS, consumed in completion order, plus the drafts the scenario's
    acceptance plan accepts. Each batch executed is appended to batches."""

    def __init__(self, scheduler_of, by_id, sampled, accepted_plan, verify_steps, num_spec, async_sched,
                 batches, output_cls, eos):
        self.scheduler_of, self.by_id, self.sampled = scheduler_of, by_id, sampled
        self.accepted_plan, self.verify_steps, self.num_spec = accepted_plan, verify_steps, num_spec
        self.async_sched, self.batches, self.output_cls, self.eos = async_sched, batches, output_cls, eos

    def executor(self):
        return MockExecutor(self)

    def output(self, scheduler_output, samples):
        req_ids = list(scheduler_output.num_scheduled_tokens.keys())
        tokens = []
        for rid in req_ids:
            if rid not in samples:
                tokens.append([])
                continue
            outp = self.by_id[rid]["output"]
            n = 1
            drafts = scheduler_output.scheduled_spec_decode_tokens.get(rid, [])
            if drafts:
                # Accepted drafts from the scenario's plan, at most the real ones: a
                # placeholder (-1) is always rejected (vllm/v1/sample/rejection_sampler.py:
                # 762-763), as tier 2's mock rejects it.
                plan, i = self.accepted_plan[rid], self.verify_steps[rid]
                self.verify_steps[rid] = i + 1
                real = len([d for d in drafts if d >= 0]) if not self.async_sched else len(drafts)
                n = 1 + min(plan[i] if i < len(plan) else 0, real)
            toks = []
            for _ in range(n):
                k = self.sampled[rid]
                # The last assigned token is sampled as EOS; a step scheduled after it (async
                # scheduling runs one step ahead) samples EOS again, which the engine ignores
                # for a request that has already finished.
                toks.append(self.eos if k >= len(outp) - 1 else outp[k])
                self.sampled[rid] = k + 1
                if k >= len(outp) - 1:
                    break
            tokens.append(toks)
        return self.output_cls(
            req_ids=req_ids,
            sampled_token_ids=tokens,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )


class MockExecutor:
    """The GPU (oracle/mocks.json), as the engine's model_executor: execute_model and
    sample_tokens return futures that resolve to MockGPU's output when the batch queue pops
    them."""

    _last = None  # the last batch that ran tokens, whose requests the drafter proposes for

    def __init__(self, gpu):
        self.gpu = gpu

    def execute_model(self, scheduler_output, non_block=False):
        g = self.gpu
        scheduler = g.scheduler_of()
        bid = len(g.batches)
        samples = [rid for rid in scheduler_output.num_scheduled_tokens
                   if not scheduler.requests[rid].is_prefill_chunk]
        rec = {
            "batch": bid,
            "scheduled": dict(sorted(scheduler_output.num_scheduled_tokens.items())),
            "preempted": sorted(scheduler_output.preempted_req_ids or []),
            "samples": sorted(samples),
        }
        spec_sched = {rid: len(d) for rid, d in scheduler_output.scheduled_spec_decode_tokens.items() if d}
        if spec_sched:
            rec["spec_scheduled"] = dict(sorted(spec_sched.items()))
        g.batches.append(rec)
        if scheduler_output.total_num_scheduled_tokens == 0:
            # No sampling follows: the engine queues this future itself (core.py:811-813@3b3ffc97).
            return Done(g.output(scheduler_output, []))
        self._pending = (scheduler_output, samples)
        self._last = scheduler_output
        return Done(None)

    def sample_tokens(self, grammar_output, non_block=False):
        so, samples = self._pending
        if non_block:
            return Lazy(lambda: self.gpu.output(so, samples))
        return self.gpu.output(so, samples)

    def take_draft_token_ids(self):
        # The drafter (oracle/mocks.json): post_step asks for its proposals after a step that
        # ran, without async scheduling (core.py:765-772@3b3ffc97); it proposes num_speculative_tokens
        # drafts for every request the step ran. Only their count reaches a decision, and
        # acceptance is the scenario's input.
        from vllm.v1.outputs import DraftTokenIds  # noqa: E402

        so = self._last
        if so is None:
            return None
        scheduler = self.gpu.scheduler_of()
        ids = [rid for rid in so.num_scheduled_tokens if rid in scheduler.requests]
        return DraftTokenIds(ids, [[0] * self.gpu.num_spec for _ in ids])


def restore_async(scheduler, async_sched: bool, v2: bool = False):  # noqa: ARG001 - selects nothing
    """The scheduler's VllmConfig with the scenario's async scheduling restored, and vLLM's own
    max_concurrent_batches for it. The CPU platform turned async scheduling off
    (vllm/platforms/cpu.py:358-360@3b3ffc97). oracle/run_dp.py's batch-queue ranks use it too.
    v2 is a caller's use_v2_model_runner, which selects nothing at the pin (one model runner)."""
    vllm_config = scheduler.vllm_config
    return vllm_config, set_async(vllm_config, async_sched)


def set_async(vllm_config, async_sched: bool, v2: bool = False) -> int:  # noqa: ARG001 - selects nothing
    """Sets the scenario's async scheduling back on vllm_config after the CPU platform turned it
    off (vllm/platforms/cpu.py:358-360@3b3ffc97), and returns vLLM's own max_concurrent_batches
    for it (vllm/config/vllm.py:660-666@3b3ffc97: the PP size, plus async_scheduling_depth - 1
    with async scheduling). oracle/run_connector.py calls it before it builds its Scheduler,
    which reads both at construction. v2 is a caller's use_v2_model_runner, which selects
    nothing at the pin."""
    vllm_config.scheduler_config.async_scheduling = async_sched
    return vllm_config.max_concurrent_batches


def engine_core(scheduler, vllm_config, batch_queue_size: int, async_sched: bool, drafts: bool, gpu,
                core=None):
    """A bare EngineCore holding exactly what step and step_with_batch_queue read, to the values
    EngineCore.__init__ would give them (core.py:137-293@3b3ffc97), its model_executor gpu's mock
    executor. Given a core (oracle/run_dp.py's bare DPEngineCoreProc, an EngineCore subclass),
    it sets the same attributes on that one."""
    import queue as _queue  # noqa: E402

    from vllm.v1.engine.core import EngineCore  # noqa: E402

    if core is None:
        core = object.__new__(EngineCore)
    core.vllm_config = vllm_config
    core.collect_stats = True
    core.scheduler = scheduler
    core.batch_queue_size = batch_queue_size
    core.batch_queue = deque(maxlen=batch_queue_size) if batch_queue_size > 1 else None
    # No step awaits prior outputs; the PP admission flag as __init__ computes it
    # (core.py:243-250@3b3ffc97).
    core.deferred_step = None
    parallel_config = vllm_config.parallel_config
    core._pp_admission = (batch_queue_size > 1 and parallel_config.pipeline_parallel_size > 1
                          and parallel_config.data_parallel_size == 1)
    core.is_mm_encoder_only = False
    core.is_pooling_model = False
    # As EngineCore.__init__ sets them (core.py:217-220@3b3ffc97): a drafter makes both true.
    core.use_spec_decode = drafts
    core.check_for_draft_tokens = drafts
    core.async_scheduling = async_sched
    # The prefill throttle's inputs (core.py:280-283@3b3ffc97), which _should_throttle_prefills
    # reads (core.py:706-710@3b3ffc97). A caller's core that already holds an interval (run_dp.py's
    # DP core, from the scenario) keeps it.
    if not hasattr(core, "prefill_schedule_interval"):
        core.prefill_schedule_interval = vllm_config.scheduler_config.prefill_schedule_interval
    core.num_executed_steps = 0
    core._weight_version = "default"
    core.aborts_queue = _queue.Queue()
    core.model_executor = gpu.executor()
    return core


def _kv(scheduler) -> dict:
    num_running, num_waiting = scheduler.get_request_counts()
    mgr = scheduler.kv_cache_manager
    blocks = {}
    for rid in sorted(r.request_id for r in scheduler.running):
        blocks[rid] = [[b.block_hash.hex() if b.block_hash is not None else None, b.ref_cnt]
                       for b in mgr.coordinator.single_type_managers[0].req_to_blocks.get(rid, [])]
    return {
        "blocks": blocks,
        "free_blocks": scheduler.kv_cache_manager.block_pool.get_num_free_blocks(),
        "num_running": num_running,
        "num_waiting": num_waiting,
        "running": sorted(r.request_id for r in scheduler.running),
        "computed": {r.request_id: r.num_computed_tokens for r in sorted(scheduler.running, key=lambda r: r.request_id)},
        "placeholders": {r.request_id: r.num_output_placeholders
                         for r in sorted(scheduler.running, key=lambda r: r.request_id)},
    }


def provenance(vllm_root: str, scenario_path: str, here: str, engine: dict) -> dict:
    if here not in sys.path:
        sys.path.insert(0, here)
    from run_scheduler import blis_vllm_commit, committed_lock_sha256, oracle_inputs, scenario_seed  # noqa: E402

    def git(*args):
        try:
            return subprocess.check_output(["git", "-C", vllm_root, *args], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    import vllm  # noqa: E402

    with open(scenario_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(here, "mocks.json"), "rb") as f:
        mocks = json.load(f)
    lockfile = os.environ.get("ORACLE_LOCKFILE")
    lock_digest = "unrecorded"
    if lockfile:
        with open(lockfile, "rb") as f:
            lock_digest = hashlib.sha256(f.read()).hexdigest()
    # The installed distribution's version; a vLLM read from a source tree on PYTHONPATH (no
    # distribution installed) is "unrecorded", as tier 2 records it (oracle/run_scheduler.py).
    try:
        distribution = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        distribution = "unrecorded"
    return {
        "tier": 3,
        "vllm_version": vllm.__version__,
        "vllm_distribution": distribution,
        "vllm_commit": git("rev-parse", "HEAD"),
        "scenario_sha256": digest,
        "mock_version": mocks["version"],
        "model": "facebook/opt-125m",
        "model_revision": os.environ.get("ORACLE_MODEL_REVISION", "unpinned"),
        "mocks": [m["symbol"] for m in mocks["mocks"]],
        "engine": engine,
        "python": sys.version.split()[0],
        "platform": platform.system().lower() + "-" + platform.machine(),
        "lockfile_sha256": lock_digest,
        "requirements_lock_sha256": committed_lock_sha256(),
        "blis_vllm_commit": blis_vllm_commit(),
        "oracle_inputs": oracle_inputs(scenario_path),
        "seed": scenario_seed(scenario_path),
    }


if __name__ == "__main__":
    main()
