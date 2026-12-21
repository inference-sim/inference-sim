#!/usr/bin/env python3
"""Sample native B60 KV budgets, or import a completed sample into a BLIS scenario."""

import argparse
import json
from pathlib import Path

IMAGE_VERSION = "0.35.0+xpu"
BATCH_FIELDS = ("max_model_len", "max_num_seqs", "max_num_batched_tokens")


class StartupFacts:
    def b60_startup_facts(self, include_breakdown=False):
        # vLLM's worker RPC runs this after real allocation and warmup on each rank.
        import torch
        from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity

        if (
            self.model_config.is_moe
            or self.model_config.multimodal_config is not None
            or self.model_config.quantization is not None
            or self.model_runner.kv_cache_dtype != torch.bfloat16
        ):
            raise ValueError("B60 startup sampling requires a dense text model with BF16 KV")
        config = self.model_runner.kv_cache_config
        tokens, concurrency = get_kv_cache_capacity(self.vllm_config, config)
        facts = {
            "rank": self.rank,
            "device": torch.xpu.get_device_name(self.device),
            "total_bytes": self.init_snapshot.total_memory,
            "initial_free_bytes": self.init_snapshot.free_memory,
            "requested_bytes": int(self.requested_memory),
            "weights_bytes": int(self.model_runner.model_memory_usage),
            "peak_activation_bytes": int(self.peak_activation_memory),
            "kv_bytes": int(self.available_kv_cache_memory_bytes),
            "num_gpu_blocks": config.num_blocks,
            "kv_tokens": tokens,
            "kv_max_concurrency": concurrency,
            "block_size": self.cache_config.block_size,
            "max_model_len": self.model_config.max_model_len,
            "max_num_seqs": self.scheduler_config.max_num_seqs,
            "max_num_batched_tokens": self.scheduler_config.max_num_batched_tokens,
        }
        if include_breakdown:
            facts["profile"] = self.b60_profile_snapshots
        return facts


def validate_settings(sample):
    for field in (*BATCH_FIELDS, "block_size"):
        if type(sample[field]) is not int or sample[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")
    if not 0 < sample["gpu_memory_utilization"] <= 1:
        raise ValueError("gpu_memory_utilization must be in (0, 1]")


def kv_budget(sample):
    if sample["version"] != 1 or sample["vllm_version"] != IMAGE_VERSION:
        raise ValueError("unsupported B60 startup sample version")
    tp, ranks = sample["tp"], sample["ranks"]
    if (
        type(tp) is not int
        or tp not in (1, 2, 4)
        or sorted(r["rank"] for r in ranks) != list(range(tp))
    ):
        raise ValueError("B60 startup sample must contain every TP rank exactly once")
    validate_settings(sample)
    for rank in ranks:
        if "Arc" not in rank["device"] or "B60" not in rank["device"]:
            raise ValueError(f"rank {rank['rank']} is not a B60")
        for field in ("kv_bytes", "num_gpu_blocks"):
            if type(rank[field]) is not int or rank[field] <= 0:
                raise ValueError(f"rank {rank['rank']} has invalid {field}")
        for field in (*BATCH_FIELDS, "block_size"):
            if rank[field] != sample[field]:
                raise ValueError(f"rank {rank['rank']} resolved {field} differently")
    if len({r["num_gpu_blocks"] for r in ranks}) != 1:
        raise ValueError("B60 TP ranks did not agree on the allocated block count")
    return min(r["kv_bytes"] for r in ranks)


def sample_startup(args):
    from importlib.metadata import version

    validate_settings(vars(args))
    if version("vllm") != IMAGE_VERSION:
        raise ValueError(f"use vLLM {IMAGE_VERSION} to sample B60 startup")
    from vllm import LLM
    from vllm.platforms import current_platform

    if not current_platform.is_xpu():
        raise ValueError("startup sampling requires a native XPU deployment")
    settings = {field: getattr(args, field) for field in (*BATCH_FIELDS, "block_size")}
    llm = LLM(
        model=args.model,
        revision=args.revision,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        tensor_parallel_size=args.tp,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_extensible_kv_cache=False,
        enable_chunked_prefill=True,
        async_scheduling=False,
        worker_extension_cls="b60_startup.StartupFacts",
        **({"worker_cls": "b60_profile_worker.ProfileWorker"} if args.profile_breakdown else {}),
        gpu_memory_utilization=args.gpu_memory_utilization,
        **settings,
    )
    try:
        ranks = sorted(
            llm.collective_rpc("b60_startup_facts", args=(args.profile_breakdown,)),
            key=lambda rank: rank["rank"],
        )
        if len(ranks) != args.tp:
            raise ValueError(f"expected {args.tp} TP ranks; received {len(ranks)}")
        sample = {
            "version": 1,
            "vllm_version": IMAGE_VERSION,
            "catalog_model": args.catalog_model,
            "model_revision": args.revision,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "tp": args.tp,
            **{field: ranks[0][field] for field in settings},
            "ranks": ranks,
        }
        kv_budget(sample)
        with args.output.open("x") as output:
            json.dump(sample, output, indent=2)
            output.write("\n")
    finally:
        llm.llm_engine.engine_core.shutdown()


def import_scenario(sample, docs, name):
    budget = kv_budget(sample)
    if [doc["kind"] for doc in docs] != ["Scenario", "Deployment"]:
        raise ValueError("expected a Scenario followed by a Deployment")
    scenario, deployment = docs
    cluster = scenario["cluster"]
    pools = deployment["pools"]
    if (
        scenario["model"] != sample["catalog_model"]
        or scenario["engine"] != {"kind": "vllm"}
        or set(cluster) != {"hardware", "nodes", "gpus_per_node"}
        or cluster["hardware"] != "b60"
        or cluster["nodes"] != 1
        or len(pools) != 1
        or pools[0]["role"] != "colocated"
        or pools[0]["nodes"] != 1
    ):
        raise ValueError("expected a matching single-node B60 aggregated vLLM template")
    pool = pools[0]
    if (
        set(deployment) != {"kind", "name", "pools"}
        or set(pool) != {"role", "nodes", "parallel", "engine"}
        or set(scenario) - {"kind", "name", "engine", "model", "coefficients", "cluster"}
    ):
        raise ValueError("use a plain B60 scenario template without deployment overrides")
    scenario["name"] = deployment["name"] = name
    cluster["gpus_per_node"] = sample["tp"]
    pool["parallel"] = {"tp": sample["tp"], "pp": 1, "dp": 1}
    pool["engine"] = {
        "kv_cache_dtype": "bfloat16",
        **{field: sample[field] for field in (*BATCH_FIELDS, "block_size")},
        "gpu_memory_utilization": sample["gpu_memory_utilization"],
        "enforce_eager": True,
        "compilation_config": {"cudagraph_mode": "NONE"},
        "enable_prefix_caching": False,
        "enable_extensible_kv_cache": False,
        "enable_chunked_prefill": True,
        "async_scheduling": False,
        "kv_cache_memory_bytes": budget,
    }
    return docs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("sample")
    capture.add_argument("--model", required=True, help="vLLM checkpoint ID or mounted path")
    capture.add_argument("--revision", required=True, help="checkpoint revision")
    capture.add_argument("--catalog-model", required=True, help="matching BLIS model ID")
    capture.add_argument("--tp", required=True, type=int, choices=(1, 2, 4))
    for field in (*BATCH_FIELDS, "block_size"):
        capture.add_argument("--" + field.replace("_", "-"), required=True, type=int)
    capture.add_argument("--gpu-memory-utilization", required=True, type=float)
    capture.add_argument("--output", required=True, type=Path)
    capture.add_argument("--profile-breakdown", action="store_true",
                         help="record per-rank snapshots around the native KV profiling pass")
    load = commands.add_parser("import")
    for field in ("sample", "template", "output"):
        load.add_argument("--" + field, required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(args.output)
        if args.command == "sample":
            sample_startup(args)
        else:
            import yaml

            sample = json.loads(args.sample.read_text())
            docs = list(yaml.safe_load_all(args.template.read_text()))
            generated = yaml.safe_dump_all(
                import_scenario(sample, docs, args.output.stem), sort_keys=False
            )
            with args.output.open("x") as output:
                output.write(generated)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
