# Original to blis-vllm.
"""Mutation sweep for the SimpleCPUOffloadConnector port (core/connector/simplecpu): apply one
mutant at a time to a scratch copy of the package, run the SimpleCPU scenarios and fuzz corpus
through the oracle (oracle/run_simplecpu.py), and report whether each is caught.

STATUS: WORK-IN-PROGRESS, mirroring mutate_offloading.py. It cannot run until run_simplecpu.py
records goldens from the real vLLM CPU wheel in CI (#2604 / #3114). The MUTANTS table below is the
checked-in statement of which behaviours the diff-test must catch; each entry cites the behaviour it
guards. Every mutant outside EQUIVALENT must be caught before the registry/surface flip to
`modelled` (task 10).

Usage (once the oracle is wired): python3 oracle/mutate_simplecpu.py <checkout> <fuzz dir> <scratch> [M1,...]
Exits non-zero if a non-EQUIVALENT mutant survives, if an EQUIVALENT one is caught, or if a mutant
breaks the build without a divergence.
"""
import os
import shutil
import subprocess
import sys

POOL = "core/connector/simplecpu/cpupool.go"
SCHED = "core/connector/simplecpu/simplecpu.go"
SIZING = "core/connector/simplecpu/sizing.go"

# (id, behaviour it guards, file, exact old text, new text)
MUTANTS = [
    ("M1", "get_new_blocks pops the free-queue head (LRU), not the tail", POOL,
     "\tb := p.head\n", "\tb := p.tail\n"),
    ("M2", "free_blocks appends to the MRU tail by default", POOL,
     "\t\t\t\tp.pushTail(b)\n", "\t\t\t\tp.pushHead(b)\n"),
    ("M3", "evict_first returns a block to the LRU/eviction head", POOL,
     "\t\t\tif evictFirst {\n\t\t\t\tp.pushHead(b)", "\t\t\tif false {\n\t\t\t\tp.pushHead(b)"),
    ("M4", "get_new_blocks evicts the reused slot's cached hash", POOL,
     "\t\t\tif p.cached[string(b.hash)] == b {\n", "\t\t\tif false {\n"),
    ("M5", "find_longest_cache_hit stops at the first missing hash", POOL,
     "\t\tif b == nil {\n\t\t\tbreak\n\t\t}", "\t\tif b == nil {\n\t\t\tcontinue\n\t\t}"),
    ("M6", "find_longest_cache_hit is capped to whole blocks within max_hit_len", POOL,
     "\tmaxBlocks := maxHitLen / blockSize\n", "\tmaxBlocks := len(hashes)\n"),
    ("M7", "reset_prefix_cache is refused while a block is pinned", POOL,
     "\t\tif b.ref > 0 {\n\t\t\treturn false\n\t\t}", "\t\tif false {\n\t\t\treturn false\n\t\t}"),
    ("M8", "the hit must leave the last token to recompute (max_hit_len)", SCHED,
     "\tmaxHitLen := r.NumTokens - 1 - numComputed\n", "\tmaxHitLen := r.NumTokens - numComputed\n"),
    ("M9", "an external lookup needs a block-aligned local prefix", SCHED,
     "\tif s.cfg.BlockSize <= 0 || numComputed%s.cfg.BlockSize != 0 {\n",
     "\tif s.cfg.BlockSize <= 0 || false {\n"),
    ("M10", "a stale pin from an earlier lookup is dropped first", SCHED,
     "\tif stale := s.pendingCPUHits[r.ID]; stale != nil {\n",
     "\tif stale := s.pendingCPUHits[r.ID]; false && stale != nil {\n"),
    ("M11", "eager store offloads only confirmed-computed blocks (minus placeholders)", SCHED,
     "\tconfirmed := r.NumComputed - r.Placeholders\n", "\tconfirmed := r.NumComputed\n"),
    ("M12", "an already-cached block is skipped (admission)", SCHED,
     "\tcase s.cpu.GetOneBlock(blk.Hash()) != nil:\n\t\treturn admitAlreadyCached",
     "\tcase false:\n\t\treturn admitAlreadyCached"),
    ("M13", "an in-flight GPU block is skipped (admission)", SCHED,
     "\tcase s.inFlightStoreGPU[blk.ID]:\n\t\treturn admitInFlight",
     "\tcase false:\n\t\treturn admitInFlight"),
    ("M14", "a store event completes only once all world_size workers report", SCHED,
     "\t\tif total >= s.cfg.WorldSize {\n", "\t\tif total >= 1 {\n"),
    ("M15", "request_finished defers while a store is in flight", SCHED,
     "\t\t\tif len(st.storeEvents) > 0 || s.pendingFinishedStores[r.ID] != nil {\n\t\t\t\tst.finished = true",
     "\t\t\tif false {\n\t\t\t\tst.finished = true"),
    ("M16", "request_finished defers while a load is in flight", SCHED,
     "\t\tif ls.loadEvent != nil {\n\t\t\tls.finished = true", "\t\tif false {\n\t\t\tls.finished = true"),
    ("M17", "the temporary CPU hit pin is freed tail first", SCHED,
     "\ts.cpu.FreeBlocks(reversedBlocks(p.blocks), false)", "\ts.cpu.FreeBlocks(p.blocks, false)"),
    ("M18", "lazy store stops once target_free blocks are covered", SCHED,
     "\t\tif covered >= s.cfg.TargetFree || len(gpuIDs) >= numCPUFree {\n",
     "\t\tif len(gpuIDs) >= numCPUFree {\n"),
    ("M19", "num_cpu_blocks is never below one (sizing)", SIZING,
     "\tif n < 1 {\n\t\treturn 1\n\t}", "\tif false {\n\t\treturn 1\n\t}"),
    ("M20", "the lazy target doubles the per-group reservation (WATERMARK 1.0)", SIZING,
     "\treturn target * 2", "\treturn target"),
    ("M21", "an external host hit is reported as new matched tokens (a CPU->GPU load)", SCHED,
     "\t\treturn hitLength, true\n", "\t\treturn 0, false\n"),
    ("M22", "a preempted step sets need_flush so the worker syncs in-flight transfers", SCHED,
     "\t\tNeedFlush: len(step.Preempted) > 0,\n", "\t\tNeedFlush: false,\n"),
]

# EQUIVALENT mutants change nothing observable; the sweep expects them to survive.
EQUIVALENT: set[str] = set()


def main() -> None:
    raise SystemExit(
        "mutate_simplecpu.py is a scaffold: it runs once oracle/run_simplecpu.py records goldens "
        "from the real vLLM CPU wheel in CI (#2604 / #3114). The MUTANTS table above is the "
        "checked-in list of behaviours the diff-test must catch. Pattern: mutate_offloading.py."
    )
    # The sweep (once wired) mirrors mutate_offloading.py: for each mutant not excluded, copy the
    # package to <scratch>, apply the old->new edit, `go build`, run the fuzz corpus through the
    # oracle comparison, and assert the mutant is caught (or, if EQUIVALENT, survives).
    del os, shutil, subprocess, sys


if __name__ == "__main__":
    main()
