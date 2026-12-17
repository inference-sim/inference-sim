# Original to blis-vllm.
"""Generate eviction-heavy ARC CachePolicy sequences for the FID-5 direct interface oracle (#2481).

Each sequence is a policy-alone drive_kv_interfaces.py sequence ({"policy": {"capacity", "kind":
"arc"}, "calls": [...]}) that builds ARC state — T1/T2 with reuse promotion, B1/B2 ghosts and the
adaptive target, running requests whose prefixes drain tail first — and interleaves evict and get
calls, whose answers are what the trace records and core/connector/offloading/fid5_test.go checks
against the Go port. Chunks are inserted at their final ref_cnt (0 ready, >0 pinned), never changed
mid-sequence, because the FID-5 trace records a chunk's ref_cnt only at insert; ARC reads it live at
eviction time, so a pinned chunk is pinned from the start.

Deterministic from the seed (random.Random(seed)); the committed set is produced by running this
with fixed seeds, so a rerun reproduces it byte for byte (INV-6).

Usage: python3 -I oracle/gen_arc_fuzz.py <out dir> <first seed> <count>
"""
import json
import os
import random
import sys


def gen_sequence(seed: int) -> dict:
    rng = random.Random(seed)
    capacity = rng.randint(3, 6)
    pool = ["k%02d" % i for i in range(rng.randint(8, 14))]
    calls: list = []
    resident: dict[str, int] = {}  # key -> ref_cnt of the chunks the policy holds (0 ready, >0 pinned)
    next_id = [0]
    # Open requests: req_id -> {"keys": [(key, pos)], "inserted": set, "reused": set}
    open_reqs: dict[str, dict] = {}
    req_seq = [0]

    def new_req() -> str:
        req_seq[0] += 1
        rid = "r%d" % req_seq[0]
        n = rng.randint(1, 4)
        keys = rng.sample(pool, min(n, len(pool)))
        open_reqs[rid] = {"keys": [(k, (i + 1) * 16) for i, k in enumerate(keys)],
                          "inserted": set(), "reused": set()}
        for k, p in open_reqs[rid]["keys"]:
            calls.append({"m": "pos", "ctx": rid, "key": k, "pos": p})
        return rid

    def insert(rid: str):
        r = open_reqs[rid]
        free = [(k, p) for k, p in r["keys"] if k not in resident]
        if not free:
            return
        k, _ = rng.choice(free)
        ref = 2 if rng.random() < 0.15 else 0  # occasionally pinned by an in-flight load
        calls.append({"m": "insert", "ctx": rid, "key": k, "chunk": {"id": next_id[0], "ref": ref}})
        next_id[0] += 1
        resident[k] = ref
        r["inserted"].add(k)

    def access(rid: str):
        r = open_reqs[rid]
        shared = [k for k, _ in r["keys"] if k in resident and k not in r["inserted"]]
        if not shared:
            return
        ks = rng.sample(shared, rng.randint(1, len(shared)))
        calls.append({"m": "on_request_access", "ctx": rid, "keys": ks})
        for k in ks:
            r["reused"].add(k)

    def store_miss(rid: str):
        ks = rng.sample(pool, rng.randint(1, 3))
        calls.append({"m": "on_store_miss", "ctx": rid, "keys": ks})

    def finish(rid: str):
        r = open_reqs.pop(rid)
        touched = [k for k, _ in r["keys"] if k in r["inserted"] or k in r["reused"]]
        if touched:
            calls.append({"m": "on_request_finished", "ctx": rid, "groups": [touched],
                          "insertion_only": sorted(r["inserted"] - r["reused"]),
                          "reused": sorted(r["reused"])})

    def evict():
        calls.append({"m": "evict", "n": rng.randint(1, 3),
                      "protected": rng.sample(list(resident), rng.randint(0, min(2, len(resident)))) if resident else []})
        # The driver does not tell us what was evicted; forget nothing here — later inserts of an
        # evicted key simply re-add it (its slot was freed in vLLM too). Keep the model simple by
        # clearing non-pinned residency a fraction of the time, so inserts stay valid.

    def get():
        calls.append({"m": "get", "ctx": "obs", "key": rng.choice(pool)})

    # A request must be opened before it can be driven.
    new_req()
    for _ in range(rng.randint(24, 40)):
        rid = rng.choice(list(open_reqs)) if open_reqs else new_req()
        roll = rng.random()
        if roll < 0.08 or not open_reqs:
            new_req()
        elif roll < 0.42:
            insert(rid)
        elif roll < 0.55:
            access(rid)
        elif roll < 0.63:
            store_miss(rid)
        elif roll < 0.80:
            evict()
            # After an eviction, a resident non-pinned key may be gone; drop a random free one so a
            # later insert of it is a fresh store, which the policy accepts.
            frees = [k for k, ref in resident.items() if ref == 0]
            if frees and rng.random() < 0.6:
                del resident[rng.choice(frees)]
        elif roll < 0.92:
            get()
        else:
            finish(rid)
    for rid in list(open_reqs):
        finish(rid)
    # Expose the final state: a burst of gets then evicts.
    for k in pool:
        calls.append({"m": "get", "ctx": "obs", "key": k})
    for _ in range(capacity + 2):
        calls.append({"m": "evict", "n": 1, "protected": []})

    return {"description": "ARC eviction fuzz, seed %d, capacity %d" % (seed, capacity),
            "seed": seed, "policy": {"capacity": capacity, "kind": "arc"}, "calls": calls}


def main(argv) -> int:
    out_dir, first, count = argv[0], int(argv[1]), int(argv[2])
    os.makedirs(out_dir, exist_ok=True)
    for seed in range(first, first + count):
        seq = gen_sequence(seed)
        with open(os.path.join(out_dir, "arc-%d.json" % seed), "w") as f:
            json.dump(seq, f, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
