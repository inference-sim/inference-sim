# Original to blis-vllm.
"""Seeded random scenarios for decode context parallelism (DCP), one full-attention KV cache group
(#2599 B5).

Each seed gives a scenario for oracle/run_scheduler.py on the configuration-only checkpoint
oracle/models/dcp-mqa-16: a decode context parallel size of 2, 8 or 16, a tensor parallel size
that is a multiple of it (vLLM requires tensor_parallel_size % decode_context_parallel_size == 0,
vllm/config/parallel.py:766-772@3b3ffc97) of at most 16 (the checkpoint's heads), a block size of 1
to 8 tokens with a context-parallel interleave that divides it (VllmConfig.validate_block_size, vllm/config/vllm.py:3842-3871@3b3ffc97), a
scheduler configuration as oracle/gen_fuzz.py draws it, and a request stream whose shared prefixes
straddle the block span block_size x dcp, where a prefix-cache hit lands (a hit is whole spans).
The pool is sized in spans, between "the largest request fits alone" and "everything fits", so some
seeds preempt. The same seed always gives the same scenario, from Python's random.Random alone.

`--startup` gives the start-up check scenarios: one max_model_len and a KV memory at, and one page
short of, what vLLM's own check needs once the length is divided by the DCP size
(KVCacheLayerConfig.max_memory_usage_bytes, vllm/v1/kv_cache_interface.py:786-793@3b3ffc97, and
SingleTypeKVCacheManager.max_allocated_blocks_per_request, vllm/v1/core/single_type_kv_cache_manager.py:122-142@3b3ffc97).

Usage: python -I oracle/gen_fuzz_dcp.py <out dir> <first seed> <count>
       python -I oracle/gen_fuzz_dcp.py --startup <out dir>
       python -I oracle/gen_fuzz_dcp.py --multi <out dir> <first seed> <count>
"""

import json
import os
import random
import sys

CHECKPOINT = "dcp-mqa-16"
HEADS = 16


def scenario(seed: int) -> dict:
    rng = random.Random(seed)
    dcp = rng.choice([2, 8, 16])
    tp = dcp if rng.random() < 0.6 else rng.choice([t for t in (2, 4, 8, 16) if t % dcp == 0])
    block = rng.choice([1, 2, 4, 8])
    interleave = rng.choice([d for d in (1, 2, 4, 8) if d <= block and block % d == 0])
    span = block * dcp
    budget = rng.choice([16, 32, 64, 128, 256])
    seqs = min(rng.randint(1, 8), budget)
    max_len = rng.choice([128, 256, 512])
    policy = rng.choice(["fcfs", "priority"])
    caching = rng.random() < 0.7
    threshold = rng.choice([0, 0, 0, rng.randint(1, min(budget, max_len))])
    n = rng.randint(1, 10)
    # A shared prefix whose length is a few tokens either side of a whole number of spans, so a hit
    # takes whole spans only and the remainder is recomputed.
    k = rng.randint(1, 3)
    shared = [rng.randint(1, 5000) for _ in range(max(1, k * span + rng.choice([-1, 0, 0, 1, span // 2])))]
    reqs = []
    for i in range(n):
        plen = rng.randint(1, max_len // 2)
        prompt = []
        if rng.random() < 0.55:
            prompt = shared[: min(len(shared), plen)]
        prompt += [rng.randint(1, 50000) for _ in range(plen - len(prompt))]
        olen = rng.randint(1, max(1, min(24, max_len - plen - 1)))
        r = {
            "id": f"q{i:02d}",
            "arrival_step": rng.randint(0, 12),
            "prompt": prompt,
            "output": [rng.randint(1, 50000) for _ in range(olen)],
            "priority": rng.randint(0, 3) if policy == "priority" else 0,
        }
        if rng.random() < 0.2:
            r["max_tokens"] = rng.randint(1, olen + 2)
        reqs.append(r)
    biggest = max(len(r["prompt"]) + len(r["output"]) for r in reqs)
    need_one = -(-min(biggest, max_len) // span) + 1
    need_all = sum(-(-(len(r["prompt"]) + len(r["output"])) // span) for r in reqs) + 1
    blocks = rng.randint(need_one, max(need_one, need_all))
    return {
        "name": f"fuzz-dcp-{seed}",
        "seed": seed,
        "config": {
            "model_checkpoint": CHECKPOINT,
            "parallel": {
                "tensor_parallel_size": tp,
                "decode_context_parallel_size": dcp,
                "cp_kv_cache_interleave_size": interleave,
            },
            "max_num_seqs": seqs,
            "max_num_batched_tokens": budget,
            "block_size": block,
            "num_blocks": blocks,
            "max_model_len": max_len,
            "long_prefill_token_threshold": threshold,
            "enable_prefix_caching": caching,
            "scheduling_policy": policy,
        },
        "requests": reqs,
        "max_steps": 4000,
    }


def multi(seed: int) -> dict:
    """A scenario of two full-attention KV cache groups of different spec types and block sizes: a
    model's full-attention layers beside a compressed MLA cache of its own block size (the
    MLAAttentionSpec of DeepSeek V4's attention, vllm/models/deepseek_v4/attention.py:822-888@3b3ffc97). The
    block size of the MLA run is twice the engine's; its width gives pages equal to the full layers'.
    (A page three times as large, which vLLM v0.33.0 left at its own block size and the Go port
    unifies, differs from vLLM without DCP too; it is outside this corpus, #2799.) The scheduler runs at the LCM of the groups' block sizes
    and hashes at their GCD, each group's times the DCP width (resolve_kv_cache_block_sizes,
    vllm/v1/core/kv_cache_utils.py:859-986@3b3ffc97). The trace's `parallel` record holds the sizes the
    Scheduler resolved."""
    rng = random.Random(seed * 7919 + 17)
    sc = scenario(seed)
    cfg = sc["config"]
    dcp = cfg["parallel"]["decode_context_parallel_size"]
    block = cfg["block_size"]
    # A full layer's page is 2 x block x 1 head x 4 x 4 bytes = 32 x block; an MLA run's (uint8) is
    # block_size x head_size.
    mla_block = 2 * block
    cfg["kv_layers"] = [{"count": 2, "spec": "full", "num_kv_heads": 1, "head_size": 4},
                        {"count": 2, "spec": "mla", "head_size": 16, "block_size": mla_block}]
    cfg["engine_core_block_sizes"] = True
    cfg["enable_prefix_caching"] = True
    spans = [block * dcp, mla_block * dcp]
    reqs = sc["requests"]
    biggest = max(len(r["prompt"]) + len(r["output"]) for r in reqs)
    need_one = sum(-(-min(biggest, cfg["max_model_len"]) // s) for s in spans) + 2
    need_all = sum(sum(-(-(len(r["prompt"]) + len(r["output"])) // s) for r in reqs) for s in spans) + 2
    cfg["num_blocks"] = rng.randint(need_one, max(need_one, need_all))
    sc["name"] = f"dcp-groups-{seed}"
    return sc


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def startup(dcp: int, tp: int, block: int, max_len: int, layers: int, head_size: int, outcome: str) -> dict:
    """One start-up check scenario. A full-attention layer of one KV head of head_size float32
    holds 2 * block * head_size * 4 bytes a page; one request of max_len tokens needs
    cdiv(cdiv(max_len, dcp), block) pages a layer, and the pool keeps one block back as its null
    block (the capacity check plans against usable blocks, vllm/v1/core/kv_cache_planning.py:1426-1446@3b3ffc97). `outcome` is the memory stated:
    "fits" is that need and the null block (a model that ignores DCP would ask for dcp times as
    many pages and refuse), "refused" one block of every layer short of it."""
    page = 2 * block * head_size * 4
    need = cdiv(cdiv(max_len, dcp), block) * page * layers
    per_block = page * layers
    avail = {"fits": need + per_block, "refused": need}[outcome]
    return {
        "name": f"dcp-{dcp}-tp{tp}-startup-{outcome}",
        "description": f"DCP {dcp}, TP {tp}: one max_model_len {max_len} request needs {need} bytes of KV "
                       f"({layers} layers, block {block}); the pool is given {avail} bytes ({outcome}).",
        "config": {
            "model_checkpoint": CHECKPOINT,
            "parallel": {"tensor_parallel_size": tp, "decode_context_parallel_size": dcp,
                         "cp_kv_cache_interleave_size": 1},
            "max_num_seqs": 2,
            "max_num_batched_tokens": 64,
            "block_size": block,
            "num_blocks": 64,
            "max_model_len": max_len,
            "enable_prefix_caching": True,
            "kv_layers": [{"count": layers, "spec": "full", "num_kv_heads": 1, "head_size": head_size}],
            "kv_available_bytes": avail,
            "kv_startup_check": True,
        },
        "requests": [
            {"id": "r0", "arrival_step": 0, "prompt": list(range(100, 100 + 40)), "output": [900, 901, 902]},
        ],
        "max_steps": 400,
    }


def main() -> None:
    if sys.argv[1] == "--multi":
        out, first, count = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        os.makedirs(out, exist_ok=True)
        for seed in range(first, first + count):
            with open(os.path.join(out, f"dcp-groups-{seed}.json"), "w") as f:
                json.dump(multi(seed), f, indent=1)
        return
    if sys.argv[1] == "--startup":
        out = sys.argv[2]
        os.makedirs(out, exist_ok=True)
        for dcp, tp in ((2, 2), (8, 8), (16, 16), (8, 16)):
            for outcome in ("fits", "refused"):
                sc = startup(dcp, tp, block=4, max_len=1000, layers=2, head_size=4, outcome=outcome)
                with open(os.path.join(out, sc["name"] + ".json"), "w") as f:
                    json.dump(sc, f, indent=1)
        return
    out, first, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(out, exist_ok=True)
    for seed in range(first, first + count):
        with open(os.path.join(out, f"fuzz-dcp-{seed}.json"), "w") as f:
            json.dump(scenario(seed), f, indent=1)


if __name__ == "__main__":
    main()
