# Original to blis-vllm.
"""Seeded random SimpleCPUOffloadConnector scenarios for the tier-4 fuzz test (#2604 / #3114).

Each seed gives one scenario for oracle/run_simplecpu.py: a scheduler configuration, a GPU KV pool
small enough that its prefix cache forgets (so a later request finds its prefix only on the host
tier), a host pool of a few blocks (so stores evict), the eager or lazy store policy, the cpu or
disk backend, the worker's load and store delays, and a request stream that reuses a few shared
prefixes, with some client aborts. The same seed always gives the same scenario, from Python's
random.Random alone, mirroring gen_offloading_fuzz.py.

Unlike the OffloadingConnector, the SimpleCPUOffloadConnector is block-granular (no blocks_per_chunk)
and offloads prompt and generated blocks alike (no offload_prompt_only). Its two axes here are
lazy_offload (eager default) and kv_offload_backend (cpu default, or disk sized from
disk_capacity_bytes). Seeds 40000 and up run 2/3/4/6 workers (TP: a store event completes only once
every world_size worker reports it).

Usage: python -I oracle/gen_simplecpu_fuzz.py <out dir> <first seed> <count>
"""

import json
import os
import random
import sys

LAZY_SEEDS = 20000  # seeds >= this exercise lazy_offload
TP_SEEDS = 40000  # seeds >= this run several workers
DISK_SEEDS = 10000  # seeds in [DISK_SEEDS, LAZY_SEEDS) exercise the disk backend


def scenario(seed: int) -> dict:
    rng = random.Random(seed)
    block = rng.choice([2, 4, 8])
    budget = rng.choice([16, 32, 64])
    seqs = rng.randint(1, 4)
    max_len = rng.choice([64, 128])
    lazy = seed >= LAZY_SEEDS and rng.random() < 0.6
    disk = DISK_SEEDS <= seed < LAZY_SEEDS and rng.random() < 0.5
    tp = rng.choice([2, 3, 4, 6]) if seed >= TP_SEEDS else 1

    shared = [[rng.randint(1, 5000) for _ in range(rng.randint(block, 4 * block))] for _ in range(rng.randint(1, 3))]
    reqs = []
    for i in range(rng.randint(2, 10)):
        plen = rng.randint(2, max_len // 2)
        prompt = []
        if rng.random() < 0.7:
            base = rng.choice(shared)
            prompt = base[: min(len(base), plen)]
        prompt += [rng.randint(1, 50000) for _ in range(plen - len(prompt))]
        room = max(1, min(12, max_len - plen - 1))
        r = {"id": f"q{i:02d}", "arrival_step": rng.randint(0, 25), "prompt": prompt,
             "output": [rng.randint(1, 50000) for _ in range(rng.randint(1, room))]}
        if rng.random() < 0.08:
            r["abort_step"] = r["arrival_step"] + rng.randint(0, 6)
        if rng.random() < 0.2:
            r["load_delay"] = rng.randint(0, 4)
        if rng.random() < 0.2:
            r["store_delay"] = rng.randint(0, 4)
        reqs.append(r)

    biggest = max(len(r["prompt"]) + len(r["output"]) for r in reqs)
    need_one = -(-min(biggest, max_len) // block) + 1
    blocks = rng.randint(need_one, need_one + 12)
    # One GPU block is 16 KiB per group (one float32 K+V head of head_size = 2048 / block).
    block_bytes = 16384 * tp
    extra = {"cpu_bytes_to_use": block_bytes * rng.randint(2, 12)}
    if lazy:
        extra["lazy_offload"] = True
    if disk:
        extra["kv_offload_backend"] = "disk"
        extra["disk_path"] = "/tmp/blis-simplecpu-disk"
        extra["disk_capacity_bytes"] = block_bytes * rng.randint(4, 24)
    if rng.random() < 0.2:
        extra["num_cpu_blocks"] = rng.randint(need_one, need_one + 8)

    cfg = {"max_num_seqs": seqs, "max_num_batched_tokens": budget, "block_size": block, "num_blocks": blocks,
           "max_model_len": max_len, "enable_prefix_caching": True,
           "scheduling_policy": rng.choice(["fcfs", "priority"]),
           "kv_page": {"num_kv_heads": 1, "head_size": 2048 // block},
           "transfer": {"load_delay": rng.randint(0, 3), "store_delay": rng.randint(0, 3)},
           "connector": {"name": "SimpleCPUOffloadConnector", "kv_role": "kv_both", "extra_config": extra}}
    if cfg["scheduling_policy"] == "priority":
        for r in reqs:
            r["priority"] = rng.randint(0, 3)
    if tp > 1:
        cfg["tensor_parallel_size"] = tp
    return {"name": f"scfuzz-{seed}", "seed": seed, "config": cfg, "requests": reqs, "max_steps": 400}


def main() -> None:
    out, first, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(out, exist_ok=True)
    for seed in range(first, first + count):
        with open(os.path.join(out, f"scfuzz-{seed}.json"), "w") as f:
            json.dump(scenario(seed), f, indent=1)


if __name__ == "__main__":
    main()
