# Original to blis-vllm.
"""Tier-4 oracle: vLLM's real Scheduler with its real NIXL connector, transport mocked.

A scenario (oracle/README.md, "Connector scenarios") fixes the scheduler configuration, the
connector (NixlConnector, the pull scheduler NIXL's default selects), the engine's KV role and
the requests: each with its prompt, assigned output and arrival step, and, for a P/D request,
which side of the transfer this engine is:

  - "remote_prefill" (this engine is the decoder, kv_consumer): the prompt's KV is pulled from
    a remote prefiller. The scenario gives how many steps after the pull starts the worker's
    output reports it done ("recv_delay"; 0 is the step that started it, and a request aborted
    meanwhile is reported too; with a batch queue, the first output processed from then on), and optionally that it failed as a whole ("recv_failed") or
    which of the pulled blocks failed
    ("invalid_blocks", by index into the request's blocks the pull fills: its unhashed ones,
    what NIXL hands its worker, nixl/pull_scheduler.py:152-157@3b3ffc97);
  - "remote_decode" (this engine is the prefiller, kv_producer): the request's blocks are kept
    after it finishes until the decoder has read them; the scenario gives how many steps after
    the finish the worker's output reports the send done ("send_delay", at least 1).

Any request may also be aborted by its client at a step ("abort_step"): EngineCore applies
aborts after the step's model run and before update_from_output (vllm/v1/engine/core.py:
732-736@3b3ffc97, abort_requests -> finish_requests(FINISHED_ABORTED), :609-614).

vLLM's own CPU test helpers build the Scheduler and its connector
(tests/v1/kv_connector/unit/utils.py create_vllm_config, create_scheduler), the setup vLLM's
own cpu_test connector suites use (test_remote_prefill_lifecycle.py,
test_remote_decode_lifecycle.py, test_kv_load_failure_recovery.py). The worker side is the
mock: the transport, reporting finished_recving / finished_sending / failed_recving /
invalid_block_ids in the KVConnectorOutput at the scenario's steps, as a NIXL worker reports
a transfer it has finished. The GPU is the tier-2 mock (sampled tokens, the last one EOS).
Every replacement is listed in oracle/mocks.json; no scheduler, KV-cache or connector
decision is patched.

A scenario may also state a model's attention layers ("kv_layers", as tier 2 states them: DeepSeek
V4.1's sliding-window MLA windows with bounded replay, compressed MLA caches and rings, each with
its own block size), which vLLM's own get_kv_cache_groups groups; the Scheduler is then built with
the hash block size vLLM's resolve_kv_cache_block_sizes resolves, and its block hashes are
computed at it (vllm/v1/engine/core.py:203-215, 258-268@3b3ffc97).

A scenario may also state a hybrid model's KV cache groups ("kv_groups", as tier 2 states them:
full attention and sliding windows, built from vLLM's own spec classes and handed to the
helper's create_scheduler as its kv_cache_config) and a drafter ("speculative", tier 2's: vLLM's
own SpeculativeConfig, a configuration-only draft checkpoint under oracle/drafts, with the
GPU mock's acceptance plan per request, "accepted", and the drafter's proposals after every
step that ran, as EngineCore.post_step hands them over, vllm/v1/engine/core.py:765-772@3b3ffc97).
NIXL is SupportsHMA (nixl/connector.py:78), so vLLM keeps the hybrid KV cache manager on with
it (vllm/config/vllm.py:2170-2192); a block-level load failure ("invalid_blocks") is refused
beside several groups, because NIXL's worker never reports one there (nixl/base_worker.py:
2910-2914) and the scheduler would refuse it (scheduler.py:3365-3374).

A scenario may also run more than one batch in flight ("async_scheduling",
"pipeline_parallel_size", as tier 3 states them; a stated "use_v2_model_runner" selects nothing, the
pin has one model runner). The engine is then vLLM's own EngineCore.step_with_batch_queue
(vllm/v1/engine/core.py:774-900@3b3ffc97) over the real (Async)Scheduler and connector, on tier 3's
bare EngineCore (run_enginecore.py engine_core). The GPU mock reads which requests sample when a
batch executes and samples them when the batch queue pops it. The transport mock's report rides on
that output as its KVConnectorOutput, evaluated at the pop. A client's abort at a step is queued on
the EngineCore's aborts queue, which vLLM drains after the next popped batch's output and before
update_from_output. vLLM's NIXL pull worker refuses PP > 1 beside a hybrid layout of MLA or
CSA-linear caches (nixl/base_worker.py:837-848@3b3ffc97), so a "kv_layers" scenario with PP > 1 is
refused here before it is run.

Per step it records what tier 2 records (tokens scheduled, preempted, finished, the KV state
by content) plus the connector-visible state: the requests waiting for remote KV, the ones
whose pull has landed and are not yet admitted, the finished requests whose blocks the
connector still holds (delay-freed), and the kv-fetch stage counts.

Usage: python -I oracle/run_connector.py <vllm checkout> <scenario.json | dir> [out dir]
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


def _ordered(ids):
    """A set-like view of ids that iterates in sorted order, or None when empty."""
    return dict.fromkeys(sorted(ids)).keys() if ids else None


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
    from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput  # noqa: E402
    from vllm.v1.request import Request, RequestStatus  # noqa: E402

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    from run_scheduler import kv_state, provenance  # noqa: E402

    with open(scenario_path) as f:
        sc = json.load(f)
    cfg = sc["config"]
    conn = cfg["connector"]
    block_size = cfg["block_size"]

    spec = cfg.get("speculative")
    groups = cfg.get("kv_groups")
    hybrid = bool(groups and len(groups) > 1) or bool(cfg.get("kv_layers"))
    if hybrid and any(r.get("invalid_blocks") for r in sc["requests"]):
        sys.exit(f"{scenario_path}: invalid_blocks beside several KV cache groups: NIXL's worker reports no "
                 "block-level failure under HMA (nixl/base_worker.py:640-647@3b3ffc97) and the scheduler refuses one "
                 "(scheduler.py:4255-4262@3b3ffc97)")
    vllm_config = helpers.create_vllm_config(
        model=model,
        max_num_seqs=cfg["max_num_seqs"],
        max_num_batched_tokens=cfg["max_num_batched_tokens"],
        block_size=block_size,
        max_model_len=cfg["max_model_len"],
        kv_connector=conn["name"],
        kv_role=conn["kv_role"],
        kv_load_failure_policy=conn.get("kv_load_failure_policy", "fail"),
        kv_connector_extra_config=conn.get("extra_config") or {},
        enable_chunked_prefill=cfg.get("enable_chunked_prefill", True),
    )
    if cfg.get("kv_layers"):
        # The helper presets the cache layout (utils.py:157, LBNHC), and vLLM's resolve_kv_cache_layout
        # returns a preset layout as it is (vllm/v1/attention/backends/utils.py:279-280), so the layers'
        # backends would never choose one. DeepSeek V4's indexer backend supports only block-outermost
        # layouts, which is what makes get_kv_cache_groups pack its mixed page sizes (kv_cache_utils.py:
        # 1875-1877). The engine core resolves the layout before it builds a connector (the helper's own
        # comment), so the config is rebuilt with a CacheConfig that has no layout, and layer_groups
        # resolves it from the layers' backends with vLLM's own function.
        import dataclasses  # noqa: E402

        from vllm.config import CacheConfig  # noqa: E402

        # kv_cache_layout is not an init argument, so the helper's CacheConfig (utils.py:152-157) is
        # built again with the same arguments and no layout.
        vllm_config = dataclasses.replace(vllm_config, cache_config=CacheConfig(
            block_size=block_size, gpu_memory_utilization=0.9, cache_dtype="auto", enable_prefix_caching=True))
    if "disable_hybrid_kv_cache_manager" in cfg:
        # The flag is a SchedulerConfig field (vllm/config/scheduler.py:223@3b3ffc97). The helper's
        # VllmConfig has already resolved it to False for NIXL (vllm/config/vllm.py:2170-2207), so
        # the config is built again by vLLM's own constructors with the scenario's value, as
        # `vllm serve --disable-hybrid-kv-cache-manager` builds it; nothing is written into an object.
        import dataclasses  # noqa: E402

        vllm_config = dataclasses.replace(vllm_config, scheduler_config=dataclasses.replace(
            vllm_config.scheduler_config, max_model_len=cfg["max_model_len"],
            is_encoder_decoder=vllm_config.model_config.is_encoder_decoder,
            disable_hybrid_kv_cache_manager=bool(cfg["disable_hybrid_kv_cache_manager"])))
    async_sched = bool(cfg.get("async_scheduling", False))
    pp = int(cfg.get("pipeline_parallel_size", 1))
    # A scenario's use_v2_model_runner true selects nothing: the pin has one model runner (aac1b2a4f3
    # "[Core] Remove Model Runner V1 (#63373)"); false is refused, as vLLM refuses V1.
    from run_scheduler import refuse_v1_runner  # noqa: E402
    refuse_v1_runner(cfg, scenario_path)
    if pp > 1 and cfg.get("kv_layers"):
        sys.exit(f"{scenario_path}: vLLM's NIXL pull worker refuses pipeline_parallel_size > 1 with a hybrid KV "
                 "cache layout of MLA or CSA-linear caches (nixl/base_worker.py:837-848@3b3ffc97)")
    if pp > 1:
        # The pipeline-parallel size, through vLLM's own ParallelConfig and VllmConfig
        # constructors, as tier 3's create_scheduler passes it.
        import dataclasses  # noqa: E402

        from vllm.config import ParallelConfig  # noqa: E402

        vllm_config = dataclasses.replace(vllm_config, parallel_config=ParallelConfig(pipeline_parallel_size=pp))
    if spec:
        # The drafter: vLLM's own SpeculativeConfig on a configuration-only draft checkpoint, as
        # tier 2 builds it (run_scheduler.py build_scheduler), and the helper's VllmConfig built
        # again by vLLM's own constructor with it, as `vllm serve --speculative-config` builds
        # one (VllmConfig.__post_init__ derives every value the scheduler and the connector
        # read: lookahead, prefill lookahead, draft slots). Nothing is written into an object.
        import dataclasses  # noqa: E402

        from vllm.config import SpeculativeConfig  # noqa: E402

        args = {"method": spec["method"], "num_speculative_tokens": spec["num_speculative_tokens"]}
        if spec.get("draft"):
            args["model"] = os.path.join(here, "drafts", spec["draft"])
        vllm_config = dataclasses.replace(vllm_config, speculative_config=SpeculativeConfig(
            target_model_config=vllm_config.model_config, target_parallel_config=vllm_config.parallel_config,
            **args))
    apply_scenario_config(vllm_config, cfg)
    # The CPU platform turns async scheduling off (vllm/platforms/cpu.py:358-360@3b3ffc97); tier 3's
    # set_async sets the scenario's value back and returns vLLM's own max_concurrent_batches
    # for it, before the Scheduler reads both (defer_block_free, scheduler.py:188-220@3b3ffc97).
    from run_enginecore import set_async  # noqa: E402

    batch_queue_size = set_async(vllm_config, async_sched) if (async_sched or pp > 1) else 1
    kv_config, sched_block_size, hash_block_size = engine_kv_cache_config(
        kv_cache_config(cfg, vllm_config) or default_kv_cache_config(helpers, vllm_config, cfg["num_blocks"]),
        vllm_config)
    if sched_block_size != block_size:
        sys.exit(f"{scenario_path}: block_size {block_size} is not the scheduler block size "
                 f"{sched_block_size} vLLM resolves for the layers")
    scheduler = helpers.create_scheduler(vllm_config, num_blocks=cfg["num_blocks"], kv_cache_config=kv_config,
                                         hash_block_size=hash_block_size, scheduler_block_size=sched_block_size)
    init_none_hash(sha256)
    if batch_queue_size > 1:
        return run_queued(scheduler, vllm_config, batch_queue_size, sc, scenario_path, vllm_root,
                          hasher_for=lambda: get_request_block_hasher(
                              scheduler.hash_block_size, sha256, vllm_config.num_hash_lookahead_tokens),
                          helpers=helpers, add_kv_params=add_kv_params, connector_state_of=connector_state_of)
    assert scheduler.max_model_len == cfg["max_model_len"], "the Scheduler does not read the scenario's max_model_len"
    num_spec = scheduler.num_spec_tokens
    accepted_plan = {r["id"]: list(r.get("accepted", [])) for r in sc["requests"]}
    verify_steps = {r["id"]: 0 for r in sc["requests"]}

    # The engine core builds the hasher with vllm_config.num_hash_lookahead_tokens
    # (vllm/v1/engine/core.py:258-268@3b3ffc97), so an EAGLE-family drafter with prefix caching
    # and no KV connector hashes the tokens past each block; the harness does the same.
    hasher = get_request_block_hasher(scheduler.hash_block_size, sha256,
                                      scheduler.vllm_config.num_hash_lookahead_tokens)
    pending = sorted(sc["requests"], key=lambda r: (r["arrival_step"], r["id"]))
    by_id = {r["id"]: r for r in sc["requests"]}
    sampled_so_far = {r["id"]: 0 for r in sc["requests"]}
    finished_at = {}
    load_started = {}
    reported = set()
    finished = {}
    steps = []
    step = 0
    max_steps = sc.get("max_steps", 10000)

    def add_arrivals(upto: int) -> None:
        while pending and pending[0]["arrival_step"] <= upto:
            r = pending.pop(0)
            params = SamplingParams(max_tokens=r.get("max_tokens", 1 << 20))
            params.update_from_generation_config({}, helpers.EOS_TOKEN_ID)
            req = Request(
                request_id=r["id"], prompt_token_ids=list(r["prompt"]), sampling_params=params,
                pooling_params=None, arrival_time=float(r["arrival_step"]),
                priority=r.get("priority", 0), block_hasher=hasher)
            add_kv_params(req, r, block_size)
            scheduler.add_request(req)

    def connector_state() -> dict:
        return connector_state_of(scheduler)

    while step < max_steps:
        add_arrivals(step)
        if not scheduler.has_requests() and not pending:
            break
        out = scheduler.schedule()
        pull_blocks = pulled_blocks(out) if cfg.get("kv_layers") else {}
        for rid, r in by_id.items():
            req = scheduler.requests.get(rid)
            if r.get("remote_prefill") and rid not in load_started and req is not None and \
                    req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                load_started[rid] = step
        record = {
            "step": step,
            "scheduled": dict(sorted(out.num_scheduled_tokens.items())),
            "preempted": sorted(out.preempted_req_ids or []),
        }
        # The GPU mock (tier 2): a request completing its known tokens samples its next
        # assigned token, the last one as EOS.
        # With a drafter, a verify step also samples the scenario's accepted count of the drafts
        # it verified, at most the real ones (a -1 placeholder is always rejected,
        # vllm/v1/sample/rejection_sampler.py:762-763), as tier 2's mock does.
        req_ids, sampled = [], []
        spec_scheduled = {}
        for rid in out.num_scheduled_tokens:
            req = scheduler.requests[rid]
            req_ids.append(rid)
            if not req.is_prefill_chunk:
                n = 1
                drafts = out.scheduled_spec_decode_tokens.get(rid, [])
                if drafts:
                    spec_scheduled[rid] = len(drafts)
                    plan, i = accepted_plan[rid], verify_steps[rid]
                    verify_steps[rid] = i + 1
                    n = 1 + min(plan[i] if i < len(plan) else 0, len([d for d in drafts if d >= 0]))
                outp = by_id[rid]["output"]
                toks = []
                for _ in range(n):
                    k = sampled_so_far[rid]
                    if k >= len(outp):
                        break
                    toks.append(helpers.EOS_TOKEN_ID if k == len(outp) - 1 else outp[k])
                    sampled_so_far[rid] = k + 1
                sampled.append(toks)
            else:
                sampled.append([])
        if spec_scheduled:
            record["spec_scheduled"] = dict(sorted(spec_scheduled.items()))
        if pull_blocks:
            record["pull_blocks"] = pull_blocks
        # The transport mock: what the worker side reports this step.
        kv_out, record["transport"] = transport_report(scheduler, by_id, step, load_started, finished_at, reported)
        aborts = sorted(rid for rid, r in by_id.items() if r.get("abort_step") == step)
        if aborts:
            scheduler.finish_requests(aborts, RequestStatus.FINISHED_ABORTED)
        record["aborted"] = aborts
        mro = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled, logprobs=None, prompt_logprobs_dict={}, pooler_output=[],
            kv_connector_output=kv_out)
        engine_outputs = scheduler.update_from_output(out, mro)
        if spec and out.total_num_scheduled_tokens > 0:
            # The drafter proposes for every request the step ran, as EngineCore.post_step hands
            # them over without async scheduling (core.py:689-696); the scheduler ignores
            # proposals for prefill chunks (scheduler.py:2560-2564). Only the count reaches a
            # decision.
            from vllm.v1.outputs import DraftTokenIds  # noqa: E402

            ids = [rid for rid in out.num_scheduled_tokens if rid in scheduler.requests]
            scheduler.update_draft_token_ids(DraftTokenIds(ids, [[0] * num_spec for _ in ids]))
        done = []
        sent_blocks = {}
        for eco in engine_outputs.values():
            for o in eco.outputs:
                if o.finish_reason is not None:
                    done.append(o.request_id)
                    finished_at.setdefault(o.request_id, step)
                    finished[o.request_id] = {"reason": str(o.finish_reason),
                                              "output_tokens": sampled_so_far[o.request_id], "step": step}
                    remote = (o.kv_transfer_params or {}).get("remote_block_ids") or ()
                    if cfg.get("kv_layers") and any(len(g) > 0 for g in remote):
                        sent_blocks[o.request_id] = [len(g) for g in remote]
        record["finished"] = sorted(done)
        if sent_blocks:
            record["sent_blocks"] = dict(sorted(sent_blocks.items()))
        record.update(kv_state(scheduler))
        record.update(connector_state())
        steps.append(record)
        step += 1

    prov = provenance(vllm_root, scenario_path)
    prov["tier"] = 4
    return {"provenance": prov, "steps": steps, "finished": dict(sorted(finished.items()))}


def pulled_blocks(out) -> dict:
    """The blocks a decoder's worker is asked to read for each pull planned in a schedule, per KV
    cache group: the length of each group's local_block_ids in the step's NixlConnectorMetadata
    (reqs_to_recv), the unhashed blocks update_state_after_alloc clipped to what the prefiller keeps
    (get_exchange_clipped_blocks, nixl/base_scheduler.py:265-303; pull_scheduler.py:151-158@3b3ffc97).
    Recorded for scenarios that state "kv_layers"."""
    meta = out.kv_connector_metadata
    return {rid: [len(g) for g in m.local_block_ids] for rid, m in sorted(getattr(meta, "reqs_to_recv", {}).items())}


def apply_scenario_config(vllm_config, cfg: dict) -> None:
    """Sets the scenario's cache, scheduler and length settings on a config the helper built
    (oracle/run_dp.py builds each rank's config the same way)."""
    # create_vllm_config always enables prefix caching and leaves the scheduling policy, the
    # long-prefill cap and the watermark at their defaults; the scenario states them
    # (environment set-up of vLLM's own config objects, read when the Scheduler is built).
    vllm_config.cache_config.enable_prefix_caching = cfg.get("enable_prefix_caching", True)
    vllm_config.scheduler_config.policy = cfg.get("scheduling_policy", "fcfs")
    vllm_config.scheduler_config.long_prefill_token_threshold = cfg.get("long_prefill_token_threshold", 0)
    vllm_config.scheduler_config.watermark = cfg.get("watermark", 0.0)
    # The helper passes max_model_len to SchedulerConfig only and builds ModelConfig without it
    # (utils.py:132-142), so the model's own 2048 would govern: the Scheduler reads
    # model_config.max_model_len (scheduler.py:145). Set it there, as `vllm serve
    # --max-model-len` does, and run the startup check the edits above bypassed.
    vllm_config.model_config.max_model_len = cfg["max_model_len"]
    vllm_config.scheduler_config.verify_max_model_len(cfg["max_model_len"])


def add_kv_params(req, r: dict, block_size: int) -> None:
    """The KV-transfer parameters a P/D proxy hands each side, set on the Request (as
    create_request builds them, tests/v1/kv_connector/unit/utils.py:343-361@3b3ffc97)."""
    if r.get("remote_prefill"):
        req.kv_transfer_params = dict(
            do_remote_prefill=True, do_remote_decode=False, remote_engine_id="prefiller",
            remote_request_id="prefill-" + r["id"],
            remote_block_ids=list(range(-(-len(r["prompt"]) // block_size))),
            remote_host="prefiller", remote_port=1234, tp_size=1)
    elif r.get("remote_decode"):
        req.kv_transfer_params = dict(do_remote_prefill=False, do_remote_decode=True)


def connector_state_of(scheduler) -> dict:
    """The connector-visible state of the scheduler, recorded after each step."""
    from vllm.v1.metrics.stats import KV_FETCH_STAGES  # noqa: E402
    from vllm.v1.request import RequestStatus  # noqa: E402

    kv_waiting = sorted(r.request_id for r in scheduler.kv_holding_waiting
                        if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS)
    live = {r.request_id for r in scheduler.running}
    live |= {r.request_id for r in scheduler.waiting}
    live |= {r.request_id for r in scheduler.kv_holding_waiting}
    held = sorted(rid for rid, r in scheduler.requests.items()
                  if rid not in live and r.is_finished())
    return {
        "waiting_for_remote_kv": kv_waiting,
        "recv_landed": sorted(scheduler.finished_recving_kv_req_ids),
        "delay_freed": held,
        "kv_holding_waiting": sorted(r.request_id for r in scheduler.kv_holding_waiting),
        "kv_fetch_stages": [scheduler._kv_fetch_counts[s] for s in KV_FETCH_STAGES],
        "num_requests": len(scheduler.requests),
    }


def transport_report(scheduler, by_id: dict, step: int, load_started: dict, finished_at: dict, reported: set):
    """The transport mock: what the worker side reports in the output processed at a step, from
    the scenario's outcomes, and the KVConnectorOutput carrying it (None when it reports
    nothing). A transfer is reported once, in the first output processed at or after its step
    (the pull's start plus recv_delay; the finish plus send_delay). Synchronously that is the
    step itself, since every step processes an output; with a batch queue, a step that pops no
    batch hands the scheduler nothing, so the report waits for the next popped output.

    A pull lands at its step whether or not the client aborted the request since: the worker
    reports the transfer when it completes, and the scheduler then frees the blocks it held for
    it (scheduler.py:3222-3231). The blocks a pull fills are, per KV cache group, the request's
    unhashed blocks of each group (get_unhashed_block_ids_all_groups, kv_cache_manager.py:
    114-124, which NIXL hands its worker, pull_scheduler.py:151-158@3b3ffc97); a block-level
    failure names blocks of the one group (refused beside several)."""
    from vllm.v1.outputs import KVConnectorOutput  # noqa: E402
    from vllm.v1.request import RequestStatus  # noqa: E402

    recving, sending, failed, invalid = set(), set(), set(), set()
    for rid, r in by_id.items():
        req = scheduler.requests.get(rid)
        if req is None:
            continue
        if r.get("remote_prefill") and rid in load_started and ("recv", rid) not in reported and \
                step >= load_started[rid] + r.get("recv_delay", 0) and \
                (req.status == RequestStatus.WAITING_FOR_REMOTE_KVS or req.is_finished()):
            reported.add(("recv", rid))
            recving.add(rid)
            if r.get("recv_failed"):
                failed.add(rid)
            pulled = [[b.block_id for b in m.req_to_blocks.get(rid, []) if b.block_hash is None and not b.is_null]
                      for m in scheduler.kv_cache_manager.coordinator.single_type_managers]
            for i in r.get("invalid_blocks", []):
                if i < len(pulled[0]):
                    invalid.add(pulled[0][i])
        if r.get("remote_decode") and rid in finished_at and req.is_finished() and ("send", rid) not in reported and \
                step >= finished_at[rid] + max(r.get("send_delay", 1), 1):
            reported.add(("send", rid))
            sending.add(rid)
    kv_out = None
    if recving or sending or failed or invalid:
        # The worker reports these as sets, and the scheduler frees blocks in the order it
        # iterates them (vllm/v1/core/sched/scheduler.py:4108-4124@3b3ffc97), which decides which freed blocks
        # the next allocation reuses. A set of strings iterates in an order that depends on
        # PYTHONHASHSEED, so the transport mock fixes the order: by request ID, the order
        # the Go side reports them in. (Insertion-ordered dict keys behave as a set here:
        # the scheduler only iterates and tests membership.)
        kv_out = KVConnectorOutput(finished_recving=_ordered(recving), finished_sending=_ordered(sending),
                                   failed_recving=failed, invalid_block_ids=invalid)
    rec = {"recving": sorted(recving), "sending": sorted(sending), "failed": sorted(failed),
           "invalid_blocks": len(invalid)}
    return kv_out, rec


class QueuedGPU:
    """The GPU and transport mocks as tier 3's EngineCore executor (oracle/mocks.json): which
    requests of a batch sample is read from the scheduler's own is_prefill_chunk when the batch
    executes; what they sample (the scenario's output, the last token as EOS, plus the drafts
    the acceptance plan accepts, every async placeholder a real draft) is resolved when the
    batch queue pops it, with the transport mock's report for that step as the output's
    KVConnectorOutput. A pull's start is noted when the batch that parks it executes."""

    def __init__(self, scheduler, by_id, clock, load_started, finished_at, async_sched, record):
        self.scheduler, self.by_id, self.clock = scheduler, by_id, clock
        self.load_started, self.finished_at, self.async_sched = load_started, finished_at, async_sched
        self.record = record
        self.reported = set()
        self.sampled = {rid: 0 for rid in by_id}
        self.verify = {rid: 0 for rid in by_id}
        self.last = None
        self.pending = None

    def executor(self):
        return self

    def execute_model(self, so, non_block=False):
        from run_enginecore import Done, Lazy  # noqa: E402
        from vllm.v1.request import RequestStatus  # noqa: E402

        step = self.clock["step"]
        for rid, req in self.scheduler.requests.items():
            if self.by_id[rid].get("remote_prefill") and rid not in self.load_started and \
                    req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                self.load_started[rid] = step
        samples = [rid for rid in so.num_scheduled_tokens if not self.scheduler.requests[rid].is_prefill_chunk]
        rec = self.record()
        rec["scheduled"] = dict(sorted(so.num_scheduled_tokens.items()))
        rec["preempted"] = sorted(so.preempted_req_ids or [])
        spec = {rid: len(d) for rid, d in so.scheduled_spec_decode_tokens.items() if d}
        if spec:
            rec["spec_scheduled"] = dict(sorted(spec.items()))
        if so.total_num_scheduled_tokens == 0:
            return Lazy(lambda: self.output(so, []))
        self.last = so
        self.pending = (so, samples)
        return Done(None)

    def sample_tokens(self, grammar_output, non_block=False):
        from run_enginecore import Lazy  # noqa: E402

        so, samples = self.pending
        return Lazy(lambda: self.output(so, samples))

    def take_draft_token_ids(self):
        # The drafter after a step that ran, without async scheduling (core.py:689-696), as
        # tier 3's mock proposes: num_speculative_tokens drafts for every request the last
        # executed batch ran. Only their count reaches a decision.
        from vllm.v1.outputs import DraftTokenIds  # noqa: E402

        if self.last is None:
            return None
        ids = [rid for rid in self.last.num_scheduled_tokens if rid in self.scheduler.requests]
        k = self.scheduler.num_spec_tokens
        return DraftTokenIds(ids, [[0] * k for _ in ids])

    def output(self, so, samples):
        from tests.v1.core.utils import EOS_TOKEN_ID  # noqa: E402
        from vllm.v1.outputs import ModelRunnerOutput  # noqa: E402

        req_ids = list(so.num_scheduled_tokens.keys())
        tokens = []
        for rid in req_ids:
            if rid not in samples:
                tokens.append([])
                continue
            outp = self.by_id[rid]["output"]
            n = 1
            drafts = so.scheduled_spec_decode_tokens.get(rid, [])
            if drafts:
                plan, i = self.by_id[rid].get("accepted", []), self.verify[rid]
                self.verify[rid] = i + 1
                real = len(drafts) if self.async_sched else len([d for d in drafts if d >= 0])
                n = 1 + min(plan[i] if i < len(plan) else 0, real)
            toks = []
            for _ in range(n):
                k = self.sampled[rid]
                toks.append(EOS_TOKEN_ID if k >= len(outp) - 1 else outp[k])
                self.sampled[rid] = k + 1
                if k >= len(outp) - 1:
                    break
            tokens.append(toks)
        kv_out, rep = transport_report(self.scheduler, self.by_id, self.clock["step"], self.load_started,
                                       self.finished_at, self.reported)
        rec = self.record()
        rec["transport"] = rep
        rec["processed"] = True
        return ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=tokens, logprobs=None, prompt_logprobs_dict={}, pooler_output=[],
            kv_connector_output=kv_out)


def run_queued(scheduler, vllm_config, batch_queue_size, sc, scenario_path, vllm_root, hasher_for, helpers,
               add_kv_params, connector_state_of) -> dict:
    """A scenario with more than one batch in flight: vLLM's own step_with_batch_queue on tier 3's
    bare EngineCore (run_enginecore.py engine_core), one call per step, then post_step."""
    from run_enginecore import engine_core  # noqa: E402
    from run_scheduler import kv_state, provenance  # noqa: E402
    from vllm.sampling_params import SamplingParams  # noqa: E402
    from vllm.v1.request import Request  # noqa: E402

    cfg = sc["config"]
    hasher = hasher_for()
    by_id = {r["id"]: r for r in sc["requests"]}
    pending = sorted(sc["requests"], key=lambda r: (r["arrival_step"], r["id"]))
    clock = {"step": 0}
    load_started, finished_at, finished = {}, {}, {}
    steps: list[dict] = []
    current: dict = {}
    async_sched = bool(vllm_config.scheduler_config.async_scheduling)
    gpu = QueuedGPU(scheduler, by_id, clock, load_started, finished_at, async_sched, lambda: current)
    core = engine_core(scheduler, vllm_config, batch_queue_size, async_sched, scheduler.num_spec_tokens > 0, gpu)
    max_steps = sc.get("max_steps", 10000)
    step = 0
    while step < max_steps:
        clock["step"] = step
        while pending and pending[0]["arrival_step"] <= step:
            r = pending.pop(0)
            params = SamplingParams(max_tokens=r.get("max_tokens", 1 << 20))
            params.update_from_generation_config({}, helpers.EOS_TOKEN_ID)
            req = Request(request_id=r["id"], prompt_token_ids=list(r["prompt"]), sampling_params=params,
                          pooling_params=None, arrival_time=float(r["arrival_step"]),
                          priority=r.get("priority", 0), block_hasher=hasher)
            add_kv_params(req, r, cfg["block_size"])
            scheduler.add_request(req)
        has_work = scheduler.has_requests() or bool(core.batch_queue)
        if not has_work and not pending:
            break
        current = {"step": step, "scheduled": {}, "preempted": [], "processed": False,
                   "transport": {"recving": [], "sending": [], "failed": [], "invalid_blocks": 0}}
        # A client's aborts at this step reach the EngineCore's queue (core.py:1928), which vLLM
        # drains after the next popped batch's output (core.py:780-783).
        aborts = sorted(rid for rid, r in by_id.items() if r.get("abort_step") == step)
        if aborts:
            core.aborts_queue.put_nowait(aborts)
        if has_work:
            outputs, executed = core.step_with_batch_queue()
            core.post_step(executed)
        else:
            outputs, current["idle"] = None, True
        done = []
        for eco in (outputs or {}).values():
            for o in eco.outputs:
                if o.finish_reason is not None:
                    done.append(o.request_id)
                    finished_at.setdefault(o.request_id, step)
                    finished[o.request_id] = {"reason": str(o.finish_reason),
                                              "output_tokens": gpu.sampled[o.request_id], "step": step}
        current["finished"] = sorted(done)
        current["queue_len"] = len(core.batch_queue)
        current["aborted"] = aborts
        current.update(kv_state(scheduler))
        current.update(connector_state_of(scheduler))
        steps.append(current)
        step += 1
    prov = provenance(vllm_root, scenario_path)
    prov["tier"] = 4
    prov["engine"] = {"max_concurrent_batches": batch_queue_size, "async_scheduling": async_sched,
                      "scheduler_class": type(scheduler).__name__}
    return {"provenance": prov, "steps": steps, "finished": dict(sorted(finished.items()))}


def default_kv_cache_config(helpers, vllm_config, num_blocks: int):
    """The helper's own single full-attention group (create_scheduler's default,
    tests/v1/kv_connector/unit/utils.py:286-301@3b3ffc97), built here so that the engine core's
    resolved block sizes can be set on it (engine_kv_cache_config)."""
    import torch  # noqa: E402
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig  # noqa: E402

    return KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=[helpers.make_kv_cache_group(
        ["layer"], AttentionSpec(block_size=vllm_config.cache_config.block_size, num_kv_heads=1, head_size=1,
                                 dtype=torch.float32))])


def engine_kv_cache_config(kv_config, vllm_config):
    """The scheduler's KV cache config as the engine core completes it before it builds the
    Scheduler: the scheduler and hash block sizes vLLM resolves (resolve_kv_cache_block_sizes) and the
    prefix-cache hit alignment (resolve_cache_hit_alignment_tokens), set on the config, which the
    connector's scheduler side reads too (vllm/v1/engine/core.py:392-408@3b3ffc97; NIXL's P-side
    truncation reads hash_block_size, nixl/base_scheduler.py:583-588@3b3ffc97). Returns the config
    (a new KVCacheConfig, built by its constructor), the scheduler block size and the hash block
    size, which the engine core hands the Scheduler (core.py:202-214@3b3ffc97). Also used by
    oracle/run_offloading.py and run_multiconnector.py."""
    import dataclasses  # noqa: E402

    from vllm.v1.core.kv_cache_utils import (  # noqa: E402
        resolve_cache_hit_alignment_tokens,
        resolve_kv_cache_block_sizes,
    )

    sched_block_size, hash_block_size = resolve_kv_cache_block_sizes(kv_config, vllm_config)
    align = resolve_cache_hit_alignment_tokens(kv_config, vllm_config, sched_block_size, hash_block_size)
    return (dataclasses.replace(kv_config, hash_block_size=hash_block_size, cache_hit_alignment_tokens=align),
            sched_block_size, hash_block_size)


def kv_cache_config(cfg: dict, vllm_config):
    """The scenario's KV cache groups for the helper's create_scheduler (its kv_cache_config
    argument), or None for the helper's one full-attention group. A "kv_layers" scenario's groups are
    vLLM's own grouping of its layers (run_scheduler.py layer_groups). A "kv_groups" scenario's are
    tier 2's (run_scheduler.py hybrid_groups: vLLM's own AttentionSpec under the FullAttentionManager
    or the SlidingWindowManager, each sliding window tagged with extra_retained_tokens =
    num_reprefillable_tokens of the built VllmConfig, as a launch tags it, get_global_kv_cache_groups,
    vllm/v1/core/kv_cache_planning.py:1551-1562@3b3ffc97), grouped under the
    disable_hybrid_kv_cache_manager value the built SchedulerConfig resolved."""
    from vllm.v1.kv_cache_interface import KVCacheConfig  # noqa: E402

    if cfg.get("kv_layers"):
        from run_scheduler import layer_groups  # noqa: E402

        return KVCacheConfig(num_blocks=cfg["num_blocks"], kv_cache_tensors=[],
                             kv_cache_groups=layer_groups(cfg, vllm_config))
    if not cfg.get("kv_groups"):
        return None
    from run_scheduler import hybrid_groups  # noqa: E402

    resolved = {**cfg, "disable_hybrid_kv_cache_manager":
                bool(vllm_config.scheduler_config.disable_hybrid_kv_cache_manager)}
    return KVCacheConfig(num_blocks=cfg["num_blocks"], kv_cache_tensors=[],
                         kv_cache_groups=hybrid_groups(resolved, vllm_config))


if __name__ == "__main__":
    main()
