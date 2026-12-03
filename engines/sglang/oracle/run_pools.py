# Original to blis-sglang.
"""Direct traces at SGLang's allocators and pools, and their sizing (design FID-5, §7.6; SGL-6).

A sequence (oracle/scenarios-pools/*.json) builds SGLang's own pools and allocators with their
own constructors on CPU, makes calls at them in orderings no scheduler makes (frees of pages
handed out out of order, free groups holding real slots, a sorted free list, generation clipped
at the pool's edge, extend and decode allocation across page boundaries), and records the calls
as oracle/cache_interfaces.py records every call at the cache interfaces. It also records each
pool's buffer bytes (get_kv_size_bytes) and, for each `cells` entry, the per-token cell that
SGLang's DefaultPoolConfigurator charges (pool_configurator.py:340-536), which divides the KV
budget into the token capacity.

Nothing is replaced: the pools and allocators run unmodified on CPU, and the cell size is
SGLang's own _compute_cell_size called on an object that holds only that entry's inputs (the
model shape, the KV dtype, the layer range). SGLang's own model-config resolution needs CUDA on
this platform for the DSA architectures, so the inputs are given directly; the head count is
the per-rank count at tensor parallelism 1.

A sequence:
    {"description": "...", "model": "...", "seed": 0,
     "pools": [{"as": name, "class": cls, "args": {...}, "kvcache": name}],
     "calls": [{"on": name, "m": method, "args": {...}, "as": name}],
     "cells": [{"name": ..., "architecture": ..., "use_mla_backend": bool, "dtype": "bfloat16",
                "layers": n, "head_num": n, "head_dim": n, "v_head_dim": n, "kv_lora_rank": n,
                "qk_rope_head_dim": n, "index_head_dim": n, "index_topk": n}]}
An argument {"value": name} is a result bound by "as", {"value": [name, start, end]} a slice of
it, {"tensor": [...]} an int64 tensor, {"dtype": "bfloat16"} a torch dtype.

A sequence may also carry `dsv4_sizing`: SGLang's own DSV4PoolConfigurator (pool_configurator.py:1179-1900),
the KV pool sizing of the DeepSeek-V4 family, built by its own constructor and asked its own
calculate_pool_sizes, calculate_pool_sizes_from_max_tokens and finalize_with_max_running_requests.
    {"models": {name: {"qk_nope_head_dim", "qk_rope_head_dim", "index_head_dim", "context_len", "window_size",
                       "compress_ratios": [...], "kv_source_layer_ids": [...]}},
     "env": {"SGLANG_...": "..."},
     "dsv4_helpers": {"ring_size": [[ratio, draft tokens, experimental]], "write_pad": [[ratio, ring]],
                      "page_bytes": [page size], "indexer_bytes": [[index head dim, fp4]]},
     "dsv4_sizing": [{"name": ..., "model": name, "env": {...}, "available_bytes": n, "max_total_num_tokens": n,
                      "runtime": {"page_size", "attn_dp_size", "max_running_requests", "chunked_prefill_size",
                                  "disable_overlap_schedule", "swa_full_tokens_ratio", "swa_prefix_tails",
                                  "disable_radix_cache", "speculative_algorithm", "speculative_num_steps",
                                  "speculative_eagle_topk", "speculative_num_draft_tokens",
                                  "disaggregation_mode", "disaggregation_decode_extra_slots",
                                  "dsv4_attn_backend", "sliding_window_size", "stage_start", "stage_end"}}]}
The configurator reads the process-wide runtime context (get_schedule(), get_spec(), get_memory(),
get_disagg(), get_exec()). The runner fills a ServerArgs with the entry's fields and installs it with
RuntimeContext.set_server_args, which projects the bags with SGLang's own code; nothing in SGLang is
replaced. The KVCacheConfigurator it is handed holds only the attributes the constructor reads. The file's
`env` is set before SGLang is imported, because deepseek_v4_memory_pool.ONLINE_C128 is read from
SGLANG_OPT_USE_ONLINE_COMPRESS at import; an entry's `env` is set around its calls and may not change that
variable. A refusal (an exception of the constructor or of a call) is recorded by type and message.

Usage: python -I oracle/run_pools.py direct <sglang checkout> <sequence.json> <out.json>
Environment as for oracle/run_cache_iface.py (ORACLE_LOCKFILE, ORACLE_MODEL_REVISION).
"""
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import traces  # noqa: E402

TIER = 2
INPUTS = ("oracle/run_pools.py", "oracle/cache_interfaces.py", "oracle/traces.py", "oracle/mocks.json",
          "oracle/harness.json", "oracle/requirements.lock")
CLASSES = {
    "MHATokenToKVPool": "sglang.srt.mem_cache.memory_pool",
    "MLATokenToKVPool": "sglang.srt.mem_cache.memory_pool",
    "DSATokenToKVPool": "sglang.srt.mem_cache.memory_pool",
    "ReqToTokenPool": "sglang.srt.mem_cache.memory_pool",
    "TokenToKVPoolAllocator": "sglang.srt.mem_cache.allocator.token",
    "PagedTokenToKVPoolAllocator": "sglang.srt.mem_cache.allocator.paged",
}


def decode(v, bound):
    import torch

    if isinstance(v, dict) and "value" in v:
        x = v["value"]
        return bound[x[0]][x[1]:x[2]] if isinstance(x, list) else bound[x]
    if isinstance(v, dict) and "tensor" in v:
        return torch.tensor(v["tensor"], dtype=torch.int64)
    if isinstance(v, dict) and "dtype" in v:
        return getattr(torch, v["dtype"])
    if isinstance(v, list):
        return [decode(x, bound) for x in v]
    return v


def kv_size_bytes(pool):
    got = pool.get_kv_size_bytes()
    return [int(x) for x in got] if isinstance(got, tuple) else int(got)


def cell_size(entry: dict) -> int:
    """SGLang's DefaultPoolConfigurator._compute_cell_size for one entry's inputs."""
    import torch
    from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
    from transformers import PretrainedConfig

    hf_fields = {k: entry[k] for k in ("index_head_dim", "index_topk") if k in entry}
    hf = PretrainedConfig(architectures=[entry["architecture"]], **hf_fields)
    heads = entry.get("head_num")
    model_config = types.SimpleNamespace(
        hf_config=hf, head_dim=entry.get("head_dim"), v_head_dim=entry.get("v_head_dim"),
        kv_lora_rank=entry.get("kv_lora_rank"), qk_rope_head_dim=entry.get("qk_rope_head_dim"),
        get_num_kv_heads=lambda tp_size, dcp_size=1: heads)
    layers = entry["layers"]
    kvc = types.SimpleNamespace(
        model_config=model_config, kv_cache_dtype=getattr(torch, entry["dtype"]),
        use_mla_backend=entry["use_mla_backend"], server_args=types.SimpleNamespace(enable_hisparse=False),
        is_draft_worker=False, mambaish_config=None, kv_cache_dtype_str="auto", modelslim_cache_layout=None, kv_shard_size=1,
        layer_info=types.SimpleNamespace(start_layer=0, end_layer=layers, num_effective_layers=layers))

    class Configurator:
        # The configurator's own methods, on an object holding only the KV dtype string.
        kv_cache_dtype_str = "auto"
        _compute_cell_size = DefaultPoolConfigurator._compute_cell_size
        _compute_dsa_indexer_cell_size = DefaultPoolConfigurator._compute_dsa_indexer_cell_size
        _compute_qsa_cell_size = staticmethod(DefaultPoolConfigurator._compute_qsa_cell_size)

    return int(Configurator()._compute_cell_size(kvc, layers))


def refusal(exc: BaseException) -> dict:
    return {"type": type(exc).__name__, "message": str(exc)}


def dsv4_index_page_size() -> int:
    """DSV41_INDEX_PAGE_SIZE as this platform's import computed it (deepseek_v4_memory_pool.py:539-549)."""
    from sglang.srt.mem_cache import deepseek_v4_memory_pool as pool

    return pool.DSV41_INDEX_PAGE_SIZE


def dsv4_helpers(spec: dict) -> dict:
    """The pure helpers the configurator calls, over the grids the scenario lists, so that each
    constant and bound in them is observed: the ring a request keeps for a ratio and a draft count,
    the draft count a ring serves, a V4 page's bytes and the indexer bytes of a token."""
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.mem_cache import deepseek_v4_memory_pool as pool

    out = {"ring_size": [], "write_pad": [], "page_bytes": [], "indexer_bytes": []}
    # An answer holds `refused` as the exception's message, empty when SGLang answered; every
    # exception of these helpers is an AssertionError.
    for ratio, drafts, experimental in spec.get("ring_size", []):
        saved = os.environ.get("SGLANG_EXPERIMENTAL_ONLINE_C128_MTP")
        os.environ.update({"SGLANG_EXPERIMENTAL_ONLINE_C128_MTP": "1" if experimental else "0"})
        try:
            got = {"ring": pool.get_compress_state_ring_size(ratio, drafts)}
            got["refused"] = ""
        except Exception as exc:
            got = {"ring": 0, "refused": str(exc)}
        finally:
            os.environ.pop("SGLANG_EXPERIMENTAL_ONLINE_C128_MTP", None)
            if saved is not None:
                os.environ.update({"SGLANG_EXPERIMENTAL_ONLINE_C128_MTP": saved})
        out["ring_size"].append({"ratio": ratio, "num_draft_tokens": drafts, "experimental": experimental, **got})
    for ratio, ring in spec.get("write_pad", []):
        out["write_pad"].append({"ratio": ratio, "ring": ring, "pad": pool.get_compress_state_write_pad(ratio, ring)})
    for n in spec.get("page_bytes", []):
        out["page_bytes"].append({"page_size": n, "bytes": KVLayout.V4.page_bytes(n)})
    for head_dim, fp4 in spec.get("indexer_bytes", []):
        out["indexer_bytes"].append({"index_head_dim": head_dim, "fp4": fp4,
                                     "bytes": pool.get_dsv4_indexer_bytes_per_token(head_dim, fp4)})
    return out


def dsv4_case(entry: dict, models: dict, file_env: dict) -> dict:
    """SGLang's DSV4PoolConfigurator for one entry: constructor, then the sizing calls."""
    import dataclasses

    from sglang.srt import runtime_context
    from sglang.srt.mem_cache import deepseek_v4_memory_pool
    from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    online = file_env.get("SGLANG_OPT_USE_ONLINE_COMPRESS", "0") in ("1", "true", "True")
    if bool(deepseek_v4_memory_pool.ONLINE_C128) != online:
        raise SystemExit("SGLANG_OPT_USE_ONLINE_COMPRESS was read at import as "
                         f"{deepseek_v4_memory_pool.ONLINE_C128}, not as the scenario's env says")
    if "SGLANG_OPT_USE_ONLINE_COMPRESS" in entry.get("env", {}) and entry["env"]["SGLANG_OPT_USE_ONLINE_COMPRESS"] != file_env.get("SGLANG_OPT_USE_ONLINE_COMPRESS"):
        raise SystemExit(f"{entry['name']}: an entry cannot change SGLANG_OPT_USE_ONLINE_COMPRESS, which is read at import")
    m, r = models[entry["model"]], entry["runtime"]
    out = {"name": entry["name"], "inputs": {k: v for k, v in entry.items() if k != "name"}}
    saved = {k: os.environ.get(k) for k in entry.get("env", {})}
    os.environ.update(entry.get("env", {}))
    try:
        explicit = r.get("swa_full_tokens_ratio") is not None
        fields = {
            "max_running_requests": r.get("max_running_requests"),
            "chunked_prefill_size": r.get("chunked_prefill_size"),
            "disable_overlap_schedule": r.get("disable_overlap_schedule", False),
            "swa_full_tokens_ratio": r.get("swa_full_tokens_ratio"),
            "_swa_full_tokens_ratio_explicitly_set": explicit,
            "swa_prefix_tails": r.get("swa_prefix_tails"),
            "disable_radix_cache": r.get("disable_radix_cache", False),
            "speculative_algorithm": r.get("speculative_algorithm"),
            "speculative_num_steps": r.get("speculative_num_steps"),
            "speculative_eagle_topk": r.get("speculative_eagle_topk"),
            "speculative_num_draft_tokens": r.get("speculative_num_draft_tokens"),
            "disaggregation_mode": r.get("disaggregation_mode", "null"),
            "disaggregation_decode_extra_slots": r.get("disaggregation_decode_extra_slots"),
            "dsv4_attn_backend": r.get("dsv4_attn_backend", "flashmla"),
        }
        sa = ServerArgs(model_path="dummy", page_size=r["page_size"], **fields)
        runtime_context.get_context().set_server_args(sa)
        spec = runtime_context.get_spec()
        out["published"] = {"max_speculative_num_draft_tokens": spec.max_speculative_num_draft_tokens,
                            "speculative_num_draft_tokens": spec.speculative_num_draft_tokens}
        stage = [r.get("stage_start", 0), r.get("stage_end", len(m["compress_ratios"]))]
        kvc = types.SimpleNamespace(
            kv_cache_dtype_str=r.get("kv_cache_dtype_str", "auto"),
            model_config=types.SimpleNamespace(
                qk_nope_head_dim=m["qk_nope_head_dim"], qk_rope_head_dim=m["qk_rope_head_dim"],
                index_head_dim=m["index_head_dim"], context_len=m["context_len"], window_size=m["window_size"],
                compress_ratios=m["compress_ratios"],
                hf_config=types.SimpleNamespace(kv_source_layer_ids=m["kv_source_layer_ids"])),
            layer_info=types.SimpleNamespace(start_layer=stage[0], end_layer=stage[1]),
            pp_size=1, pp_group=types.SimpleNamespace(rank_in_group=0),
            sliding_window_size=r.get("sliding_window_size", m["window_size"]),
            page_size=r["page_size"], attn_dp_size=r.get("attn_dp_size", 1),
            spec_algorithm=SpeculativeAlgorithm.from_string(r.get("speculative_algorithm")),
            spec_aux_config=None, is_hybrid_swa=True)
        try:
            c = DSV4PoolConfigurator(kvc)
        except Exception as exc:  # the constructor's own refusal
            out.update({"init_refused_type": type(exc).__name__, "init_refused_message": str(exc)})
            return out
        out.update({"init_refused_type": "", "init_refused_message": ""})
        out["internals"] = {
            "kv_bytes": c.kv_bytes, "indexer_bytes_per_token": c.indexer_bytes_per_token,
            "low_ratio_index_bytes": c.low_ratio_index_bytes,
            "ring_sizes": {str(k): v for k, v in c.ring_sizes.items()},
            "owner_layers": {str(k): len(v) for k, v in c.stage_owner_layers.items()},
            "num_layers_total": c.num_layers_total,
            "swa_ratio": c.swa_ratio, "swa_prefix_tails": c.swa_prefix_tails, "swa_cap_tokens": c.swa_cap_tokens,
            "bytes_per_swa_token": c.bytes_per_swa_token, "bytes_per_full_token": c.bytes_per_full_token,
            "spec_infl": c._spec_infl,
            "requested_max_running_requests_per_worker": c.requested_max_running_requests_per_worker}

        def asdict(cfg):
            keys = ("max_total_num_tokens", "full_max_total_num_tokens", "swa_max_total_num_tokens",
                    "c4_max_total_num_tokens", "c128_max_total_num_tokens", "c4_state_pool_size",
                    "c128_state_pool_size", "max_running_requests")
            return {k: getattr(cfg, k) for k in keys}

        def call(fn, *a):
            try:
                return {"config": asdict(fn(*a))}
            except Exception as exc:
                return {"refused": refusal(exc)}

        page = r["page_size"]
        full = None
        if "available_bytes" in entry:
            avail = entry["available_bytes"]
            out["calculate_pool_sizes"] = call(c.calculate_pool_sizes, avail, page)
            if "config" in out["calculate_pool_sizes"]:
                # The helpers below cannot raise where calculate_pool_sizes did not.
                mrr = c._resolve_max_running_requests_per_worker(avail)
                out["resolved_max_running_requests"] = mrr
                out["fixed_bytes"] = {"c128_state": c._get_c128_state_fixed_bytes(mrr),
                                      "c2_state": c._get_c2_state_fixed_bytes(mrr),
                                      "swa": c._get_swa_fixed_bytes()}
                full = out["calculate_pool_sizes"]["config"]["full_max_total_num_tokens"]
                cfg = dataclasses.replace(c.calculate_pool_sizes(avail, page), max_running_requests=mrr)
                out["finalize_with_max_running_requests"] = {"config": asdict(c.finalize_with_max_running_requests(cfg))}
        if "max_total_num_tokens" in entry:
            full = entry["max_total_num_tokens"]
        if full is not None:
            out["calculate_pool_sizes_from_max_tokens"] = {"max_total_num_tokens": full,
                                                           **call(c.calculate_pool_sizes_from_max_tokens, full, page)}
        return out
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ.update({k: v})


def drive(sglang_root: str, path: str) -> dict:
    import importlib

    import run_scheduler

    for name in [n for n in os.environ if n.startswith("SGLANG_")]:
        os.environ.pop(name)
    os.environ.update(run_scheduler.KEPT_SGLANG_ENV)
    with open(path) as f:
        sq = json.load(f)
    os.environ.update(sq.get("env", {}))
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    if "dsv4_sizing" in sq:
        if sq["pools"] or sq["calls"] or sq.get("cells"):
            raise SystemExit(f"{path}: a dsv4_sizing sequence holds no pools, calls or cells")
        # A sizing-only sequence builds no pool and makes no call at a cache interface, so it does not
        # load the cache framework the Monitor observes.
        return {"provenance": traces.provenance(TIER, sglang_root, path, sq, INPUTS), "kind": "direct",
                "calls": [], "sizing": [], "cells": [], "dsv4_models": sq["models"], "dsv4_env": sq.get("env", {}),
                "dsv4_index_page_size": dsv4_index_page_size(),
                "dsv4_helpers": dsv4_helpers(sq.get("dsv4_helpers", {})),
                "dsv4_sizing": [dsv4_case(e, sq["models"], sq.get("env", {})) for e in sq["dsv4_sizing"]]}
    from cache_interfaces import Monitor
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", page_size=sq.get("page_size", 1)))
    mon = Monitor()
    bound: dict = {}
    built = []
    with mon:
        for p in sq["pools"]:
            cls = getattr(importlib.import_module(CLASSES[p["class"]]), p["class"])
            kwargs = {k: decode(v, bound) for k, v in p["args"].items()}
            if "kvcache" in p:
                kwargs["kvcache"] = bound[p["kvcache"]]
            bound[p["as"]] = cls(device="cpu", **kwargs)
            built.append(p)
        for c in sq["calls"]:
            out = getattr(bound[c["on"]], c["m"])(**{k: decode(v, bound) for k, v in c.get("args", {}).items()})
            if "as" in c:
                bound[c["as"]] = out
    sizing = [{"pool": p["as"], "class": p["class"], "kv_size_bytes": kv_size_bytes(bound[p["as"]])}
              for p in built if hasattr(bound[p["as"]], "get_kv_size_bytes")]
    cells = [{"name": e["name"], "cell_size": cell_size(e)} for e in sq.get("cells", [])]
    return {"provenance": traces.provenance(TIER, sglang_root, path, sq, INPUTS), "kind": "direct",
            "calls": mon.calls, "sizing": sizing, "cells": cells}


def main(argv) -> int:
    if len(argv) != 4 or argv[0] != "direct":
        print(__doc__.split("Usage:", 1)[1].split("Environment", 1)[0].strip(), file=sys.stderr)
        return 2
    _, root, path, out = argv
    if traces.refuses_write(out):
        print(traces.REFUSAL, file=sys.stderr)
        return 2
    sys.path.insert(0, os.path.join(os.path.abspath(root), "python"))
    trace = drive(root, path)
    if not any(c["i"] == "allocator" for c in trace["calls"]) and not trace["sizing"] and not trace.get("dsv4_sizing"):
        print(f"{path}: no allocator call and no pool was recorded", file=sys.stderr)
        return 1
    traces.write(out, trace)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
