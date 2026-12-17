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
    return kv_manager, coordinator


def coordinator_state(coordinator, command, h2d_bytes):
    """The comprehensive per-step observable state the Go state-trajectory oracle compares: host-pool
    usage, the in-flight transfers (id, dir, host block, resident blocks, request, page), the
    transfers planned this step, cumulative host-to-device bytes, per-request hot-buffer leases and
    hot_required, and per-request residency (valid / pinned-clean / in-flight pages, ready prefix).
    Everything the coordinator decides, every step — rich enough to catch any divergence."""
    host_pool = coordinator.get_host_block_pool()
    pending = []
    for sid in sorted(coordinator.pending_spills):
        ps = coordinator.pending_spills[sid]
        req, pidx = ps.page
        pending.append([int(sid), bool(ps.restore), int(ps.host_block.block_id),
                        sorted(int(b.block_id) for b in ps.resident_blocks), req, int(pidx)])
    planned = [[int(t.transfer_id), int(t.host_block_id),
                sorted(int(x) for x in t.resident_block_ids), bool(t.restore)]
               for t in (command.page_transfers if command is not None else ())]
    hot = {}
    for hm in coordinator.hot_managers:
        for req, blocks in hm.req_to_blocks.items():
            hot[req] = hot.get(req, 0) + len(blocks)
    hot_required = sorted({req for hm in coordinator.hot_managers for req in getattr(hm, "hot_required", ())})
    residency = {}
    for req, st in sorted(coordinator.request_states.items()):
        residency[req] = {
            "valid": sorted(int(p) for p in st.valid_pages),
            "pinned_clean": sorted(int(p) for p in st.pinned_clean),
            "pending": sorted(int(p) for p in st.pending_pages),
            "ready_prefix": int(st.ready_prefix_pages),
        }
    return {
        "host_usage": round(float(host_pool.get_usage()), 9) if host_pool is not None else None,
        "pending": pending,
        "planned": planned,
        "h2d_bytes": int(h2d_bytes),
        "hot_leases": hot,
        "hot_required": hot_required,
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

    with open(scenario_path) as f:
        sc = json.load(f)
    cfg = sc["config"]
    kv_manager, coordinator = build(vllm_root, cfg)
    page_bytes = int(cfg.get("kv_page", {}).get("head_size", 1)) * int(cfg.get("kv_page", {}).get("num_kv_heads", 1))
    result = {
        "constructed": True,
        "managers": {"resident": len(coordinator.resident_managers),
                     "hot": len(coordinator.hot_managers), "host_group_id": coordinator.host_group_id},
        "watermark": int(coordinator.transition_watermark),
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
        steps.append({"op": "init", "state": coordinator_state(coordinator, None, h2d[0])})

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
            else:
                raise ValueError(f"unknown op {kind!r}")
            command = coordinator.build_offload_command()
            steps.append({"op": kind, "detail": {k: v for k, v in op.items() if k != "op"},
                          "state": coordinator_state(coordinator, command, h2d[0])})
    except Exception:
        drive["traceback"] = traceback.format_exc()
    result["drive"] = drive
    result["steps"] = steps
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
