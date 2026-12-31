# Original to blis-vllm.
"""FID-5 direct-interface oracle for HiSparse: drive the REAL vLLM HiSparseCoordinator and its three
HiSparse KV-cache managers DIRECTLY on CPU, bypassing VllmConfig and the Scheduler.

The full-scheduler path (oracle/run_hisparse.py) cannot run in the CPU oracle: VllmConfig validation
refuses HiSparse on the CPU platform (current_platform.get_hisparse_backend_cls() is None,
vllm/config/vllm.py:2078-2080@3b3ffc97) and requires a DSA/QSA model the oracle's dense opt-125m
helper is not (:2101-2110). But those gates live ONLY in VllmConfig; the managers and coordinator are
plain-Python, CPU-constructible, with no platform/torch/sparse-model dependency in their
constructors (single_type_kv_cache_manager.py:2910,3070,3106,3232; coordinator.py:100-192;
kv_cache_manager.py:__init__ has no such gate). This harness therefore builds the object graph by
hand — KVCacheConfig (three HiSparse groups) -> KVCacheManager -> get_hisparse_coordinator — and
drives the coordinator at its own interface, the FID-5 pattern ARC used for its cache policy
(oracle/drive_kv_interfaces.py). It records, per operation, the coordinator-visible state a Go
diff-test (core/connector/hisparse) replays against the Go model: host-pool usage, pending page
transfers, the transfers planned (id, host block, resident blocks, restore) and host-to-device bytes.

CONSTRUCTION ONLY while the drive loop is finalized against the FID-5 precedent; the CI step is
continue-on-error during the golden bootstrap.
"""

import json
import os
import sys


def build(vllm_root, cfg):
    """Construct the real HiSparse object graph on CPU and return (kv_manager, coordinator)."""
    if vllm_root not in sys.path:
        sys.path.append(vllm_root)
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")

    import torch  # noqa: E402

    from vllm.v1.core.kv_cache_manager import KVCacheManager  # noqa: E402
    from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: E402
        HiSparseHotManager,
        HiSparseResidentManager,
        HiSparseSourceManager,
    )
    from vllm.v1.hisparse.coordinator import get_hisparse_coordinator  # noqa: E402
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

    kv_config = KVCacheConfig(num_blocks=cfg["num_blocks"], kv_cache_tensors=[],
                              kv_cache_groups=[host_group, resident_group, hot_group],
                              hisparse_host_num_blocks=cfg["hisparse_host_num_blocks"])

    kv_manager = KVCacheManager(
        kv_cache_config=kv_config, max_model_len=cfg["max_model_len"],
        scheduler_block_size=b, hash_block_size=b,
        max_in_flight_tokens=cfg.get("max_num_batched_tokens", cfg["max_model_len"]),
        enable_caching=cfg.get("enable_prefix_caching", True), num_hash_lookahead_tokens=0,
        collect_stats=True)
    coordinator = get_hisparse_coordinator(kv_manager, num_reprefillable_tokens=0, import_step_tokens=0)
    return kv_manager, coordinator, int(page_bytes)


def try_hot(coordinator, req, shortfall, available):
    """FID-5 decision capture for the hot-admission gap. Records the inputs
    try_preallocate_hot (coordinator.py:502-522@3b3ffc97) decides on — upfront (the hot blocks the
    request is missing, summed over hot managers), the effective shortfall (the overall allocation's
    shortfall plus any not-yet-required hot group's missing blocks, :513-515), the reclaimable clean
    resident blocks, and the caller's `available` — then the real result. The Go diff-test feeds the
    SAME inputs to HotBuffer.Lease and asserts the same admit/refuse + lease: the all-or-nothing +
    reclaim logic is the Go model's responsibility; upfront/reclaimable are vLLM's manager-state
    computations (the GPU resident blocks the Go model abstracts away)."""
    upfront = 0
    eff_shortfall = shortfall
    for hm in coordinator.hot_managers:
        missing = hm.get_num_required_blocks(req)
        upfront += missing
        if req not in hm.hot_required:
            eff_shortfall += missing
    reclaimable = coordinator.get_num_reclaimable_blocks(req)
    result = bool(coordinator.try_preallocate_hot(req, shortfall, available))
    return {
        "upfront": int(upfront),
        "available": int(available),
        "reclaimable": int(reclaimable),
        "eff_shortfall": int(eff_shortfall),
        "result": result,
    }


def copy_survivors(coordinator):
    """The (request, page) pairs whose published GPU copy still survives in the copies map — revivable
    with no transfer (coordinator.copies, keyed by host block hash, dropped on block reuse via
    _on_block_reused, coordinator.py:361,456-459@3b3ffc97). This is exactly the window Page.Revive
    models: a cold page is revivable iff its copy is still here."""
    out = set()
    if coordinator.host_manager is None:
        return out
    for req, blocks in coordinator.host_manager.req_to_blocks.items():
        for page_idx, blk in enumerate(blocks):
            if not blk.is_null and blk.block_hash is not None and blk.block_hash in coordinator.copies:
                out.add((req, int(page_idx)))
    return out


def _dir(restore):
    return "restore" if restore else "write-back"


def coordinator_state(coordinator, command, h2d_bytes):
    """The per-step observable state the Go state-trajectory oracle compares — normalized to exactly
    the connector-scheduler-side decisions the Go model owns, so a 0-mismatch compare means the Go
    model reproduces the real coordinator's behavior (not the GPU pool's):

      host_usage        host BlockPool.get_usage() (= used/(cap-1)); host allocation + eviction.
      pending           in-flight transfers [sid, dir, host_block_id, req, page], sorted.
      planned           transfers planned THIS step (same shape); from build_offload_command.
      h2d_bytes         cumulative host->device bytes (completed restores); revive-vs-restore.
      hot_leases        {req: hot blocks leased}; the all-or-nothing + reclaim admission decision.
      residency         {req: {page: state}}, derived from the request state: gpu_only /
                        pending_writeback / pending_restore / host_synced_resident / cold_released
                        — a 1:1 image of the Go Residency enum.

    Deliberately NOT compared: resident_block_id (the GPU pool's allocation, not this model's
    decision, and no teeth for its mutations) and hot_required (a _fills_admission_window precursor
    with no observable transfer consequence). See the PR's faithfulness note."""
    host_pool = coordinator.get_host_block_pool()

    def transfer_row(sid, restore, host_block_id, req, page):
        return [int(sid), _dir(restore), int(host_block_id), req, int(page)]

    pending = []
    for sid in sorted(coordinator.pending_spills):
        ps = coordinator.pending_spills[sid]
        req, pidx = ps.page
        pending.append(transfer_row(sid, ps.restore, ps.host_block.block_id, req, pidx))

    planned = []
    for t in (command.page_transfers if command is not None else ()):
        ps = coordinator.pending_spills.get(t.transfer_id)
        req, pidx = ps.page if ps is not None else ("", -1)
        planned.append(transfer_row(t.transfer_id, t.restore, t.host_block_id, req, pidx))

    hot = {}
    for hm in coordinator.hot_managers:
        for req, blocks in hm.req_to_blocks.items():
            hot[req] = hot.get(req, 0) + len(blocks)

    survivors = copy_survivors(coordinator)
    residency = {}
    for req, st in sorted(coordinator.request_states.items()):
        pages = set(st.valid_pages) | set(st.pinned_clean) | set(st.pending_pages)
        page_state = {}
        for p in sorted(pages):
            if p in st.pending_pages:
                ps = coordinator.pending_spills.get(st.pending_pages[p])
                page_state[str(int(p))] = "pending_restore" if (ps is not None and ps.restore) else "pending_writeback"
            elif p in st.valid_pages:
                if p in st.pinned_clean:
                    page_state[str(int(p))] = "host_synced_resident"
                elif (req, int(p)) in survivors:
                    page_state[str(int(p))] = "cold_revivable"  # released, GPU copy still in the copies map
                else:
                    page_state[str(int(p))] = "cold_reused"  # released, copy dropped: a read must restore
            else:
                page_state[str(int(p))] = "gpu_only"
        if page_state:
            residency[req] = page_state

    return {
        "host_usage": round(float(host_pool.get_usage()), 9) if host_pool is not None else None,
        "pending": pending,
        "planned": planned,
        "h2d_bytes": int(h2d_bytes),
        "hot_leases": hot,
        "residency": residency,
    }


def run_one(vllm_root, scenario_path):
    """Construct the real HiSparse object graph on CPU and drive the scenario's op sequence,
    recording the comprehensive coordinator state after each op. Ops (scenario["ops"]):
      {"op":"prefill","req":ID,"tokens":N}  allocate+cache N tokens for a (new) request, advance it,
                                            and plan this step's transfers.
      {"op":"step","reqs":[ID,...]}         advance the named requests and plan, with no new tokens
                                            (lets residency/write-backs progress).
      {"op":"complete"}                     acknowledge every in-flight transfer to completion
                                            (update_spills), the worker mock.
    The drive is guarded: on any exception the traceback and how far it got are recorded, so one CI
    dispatch reports the whole trajectory or the exact failing op."""
    import traceback

    import sys as _sys
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in _sys.path:
        _sys.path.insert(0, here)
    from run_scheduler import provenance  # noqa: E402

    with open(scenario_path) as f:
        sc = json.load(f)
    cfg = sc["config"]
    kv_manager, coordinator, page_bytes = build(vllm_root, cfg)
    prov = provenance(vllm_root, scenario_path)
    prov["tier"] = 4
    result = {
        "provenance": prov,
        "constructed": True,
        "managers": {"resident": len(coordinator.resident_managers),
                     "hot": len(coordinator.hot_managers), "host_group_id": coordinator.host_group_id},
        # Self-contained config so the Go diff-test reads only the golden: the Go Coordinator is
        # built from exactly these (host block count, GPU pool blocks, watermark, page bytes).
        "config": {
            "block_size": int(cfg["block_size"]),
            "num_blocks": int(cfg["num_blocks"]),
            "hisparse_host_num_blocks": int(cfg["hisparse_host_num_blocks"]),
            "page_bytes": int(page_bytes),
            "watermark": int(coordinator.transition_watermark),
        },
    }
    steps = []
    h2d = [0]

    drive = {"reached": "start"}
    try:
        from vllm.sampling_params import SamplingParams
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
        from vllm.v1.request import Request

        init_none_hash(sha256)
        hasher = get_request_block_hasher(cfg["block_size"], sha256, 0)
        requests = {}
        by_id = {r["id"]: r for r in sc["requests"]}
        prev_survivors = [set()]
        steps.append({"op": "init", "state": coordinator_state(coordinator, None, h2d[0]), "reused": []})

        def complete_all():
            # Acknowledge every in-flight transfer, one per (single) worker, as the connector's
            # worker metadata would (connector.py:376-386): enqueue then complete each id. Count the
            # restores that finish for host-to-device bytes.
            ids = sorted(coordinator.pending_spills)
            restored = sum(1 for sid in ids if coordinator.pending_spills[sid].restore)
            coordinator.update_spills({sid: 1 for sid in ids}, {sid: 1 for sid in ids})
            h2d[0] += restored * page_bytes

        for i, op in enumerate(sc.get("ops", [])):
            drive["reached"] = f"op[{i}]:{op.get('op')}"
            kind = op["op"]
            if kind == "prefill":
                rid, n = op["req"], int(op["tokens"])
                r = by_id[rid]
                if rid not in requests:
                    params = SamplingParams(max_tokens=r.get("max_tokens", 1 << 20))
                    requests[rid] = Request(request_id=rid, prompt_token_ids=list(r["prompt"]),
                                            sampling_params=params, pooling_params=None,
                                            arrival_time=float(i), priority=0, block_hasher=hasher)
                request = requests[rid]
                kv_manager.allocate_slots(request, num_new_tokens=n, num_new_computed_tokens=0)
                request.num_computed_tokens = request.num_computed_tokens + n
                kv_manager.cache_blocks(request, request.num_computed_tokens)
                coordinator.advance_scheduled([(rid, request.num_computed_tokens)])
            elif kind == "step":
                coordinator.advance_scheduled([(rid, requests[rid].num_computed_tokens)
                                               for rid in op["reqs"]])
            elif kind == "complete":
                complete_all()
            elif kind == "try_hot":
                capture = try_hot(coordinator, op["req"], int(op["shortfall"]), int(op["available"]))
            else:
                raise ValueError(f"unknown op {kind!r}")
            command = coordinator.build_offload_command()
            # Block-reuse events this step: pages whose published GPU copy dropped out of the copies
            # map since the last step (the pool reused the block, _on_block_reused -> _drop_copy). The
            # Go diff-test replays these as Coordinator.ReuseBlock, closing each page's revive window.
            now = copy_survivors(coordinator)
            reused = sorted([list(x) for x in (prev_survivors[0] - now)])
            prev_survivors[0] = now
            step_rec = {"op": kind, "detail": {k: v for k, v in op.items() if k != "op"},
                        "state": coordinator_state(coordinator, command, h2d[0]), "reused": reused}
            if kind == "try_hot":
                step_rec["capture"] = capture
            steps.append(step_rec)
    except Exception:
        drive["traceback"] = traceback.format_exc()
    result["drive"] = drive
    result["steps"] = steps
    # No request finishes in the direct-interface drive (the scenarios exercise offload/residency,
    # not completion); the key is present so compare_goldens' reproducibility gate can read it.
    result["finished"] = {}
    return result


def main():
    vllm_root, path = sys.argv[1], sys.argv[2]
    if os.path.isdir(path):
        out_dir = sys.argv[3] if len(sys.argv) > 3 else path
        for name in sorted(f for f in os.listdir(path)
                           if f.endswith(".json") and not f.endswith(".trace.json")):
            trace = run_one(vllm_root, os.path.join(path, name))
            with open(os.path.join(out_dir, name[:-5] + ".trace.json"), "w") as f:
                json.dump(trace, f, indent=1, sort_keys=True)
        return
    print(json.dumps(run_one(vllm_root, path), indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
