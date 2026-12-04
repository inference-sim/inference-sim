# Original to blis-vllm.
"""Mutation sweep for decode context parallelism (#2599 B5): apply one mutant at a time to a scratch
copy of the repository, run the DCP tests, and report whether each mutant is caught.

The mutants are the places the model of DCP can go wrong: the scaled block size of a group, the
scheduler block size and hash block size (one group and several), the start-up span of the pool
and of the engine core's check, the pool's start-up capacity figure, the width reaching the
scheduler, and the lowering's interleave and model defaults. Each is a change a reader
could make by mistake, and each must fail a test that compares with vLLM's own answers
(core/sched TestDecodeContextParallelism*AgainstVLLM, core/lowering TestDecodeContext*AreVLLMs, and the
engine tests beside them).

Unlike oracle/mutate.py, which copies the engine directory, this copies the repository root, since
engines/vllm is a package of the repository's one Go module.

Usage: python3 -I oracle/mutate_dcp.py <repository root> <scratch dir> [D1,D2,...]
Prints one line per mutant: CAUGHT, SURVIVED or BROKEN (its pattern not found, or the run failed
without a test failing). Exits non-zero if a mutant is not caught.
"""
import os
import shutil
import subprocess
import sys

E = "engines/vllm/"
TESTS = [E + "core/sched", E + "core/lowering", E + "core/vllm", E + "core/kv"]
RUN = "DecodeContext|ConnectorFacts|SmallestPool"

# (id, what it breaks, file under the repository root, exact old text, new text)
MUTANTS = [
    ("D1", "a sharded group's block is not scaled by the DCP width", E + "core/kv/manager.go",
     "\t\tif dcp > 1 && g.dcpSharded() {\n\t\t\tbs *= dcp\n\t\t}\n\t\tgr := &group{",
     "\t\tgr := &group{"),
    ("D2", "the scheduler and hash block size of one group ignore DCP", E + "core/kv/manager.go",
     "\t\t\treturn engine * dcp, engine * dcp\n", "\t\t\treturn engine, engine\n"),
    ("D3", "the LCM of several groups ignores DCP", E + "core/kv/manager.go",
     "\t\tif dcp > 1 && g.dcpSharded() {\n\t\t\tbs *= dcp\n\t\t}\n\t\tscheduler = scheduler / gcd(scheduler, bs) * bs",
     "\t\tscheduler = scheduler / gcd(scheduler, bs) * bs"),
    ("D4", "the hash block size of several groups ignores DCP", E + "core/kv/manager.go",
     "\t\t\thash = gcd(hash, bs)\n", "\t\t\thash = gcd(hash, bs/max(dcp, 1))\n"),
    ("D5", "the pool's request capacity is not divided by DCP", E + "core/kv/startup_check.go",
     "\t\t\treturn cdiv(cdiv(limits.MaxModelLen, limits.DCP), blockSize)\n",
     "\t\t\treturn cdiv(limits.MaxModelLen, blockSize)\n"),
    ("D6", "the engine core's max_model_len check ignores DCP", E + "core/vllm/config.go",
     "span := blockSize * max(c.DecodeContextParallelSize, 1)", "span := blockSize"),
    ("D7", "the scheduler is not given the DCP width", E + "core/sched/scheduler.go",
     "Groups: cfg.KVGroups, DCP: cfg.DCP,", "Groups: cfg.KVGroups,"),
    ("D8", "the start-up capacity figure ignores DCP", E + "core/kv/capacity.go",
     "per = int64(groupRequestPages(Group{Kind: FullAttention}, blockSize, limits))",
     "per = int64(cdiv(limits.MaxModelLen, blockSize))"),
    ("D9", "an unstated interleave is not pinned to the block size under NIXL", E + "core/lowering/dcp.go",
     "\tif conn.instance && stated == 0 {", "\tif false && conn.instance && stated == 0 {"),
    ("D10", "a misfit interleave is accepted when it divides nothing", E + "core/lowering/dcp.go",
     "in.blockSize%out.Interleave == 0; !fits", "true; !fits"),
    ("D11", "GlmMoeDsaForCausalLM's hook does not replicate the query", E + "core/lowering/dcp.go",
     "\t\treturn DCPAllToAll, true\n", "\t\treturn DCPAllToAll, false\n"),
    ("D12", "the deprecated interleave name does not override", E + "core/lowering/dcp.go",
     "e.DCPKVCacheInterleaveSize > 1 &&", "e.DCPKVCacheInterleaveSize > 1<<20 &&"),
    ("D13", "a NixlPullConnector is not the NIXL pull connector", E + "core/lowering/dcp.go",
     "\t\tcase \"NixlConnector\", \"NixlPullConnector\":", "\t\tcase \"NixlConnector\":"),
]


def main() -> int:
    src, scratch = os.path.abspath(sys.argv[1]), sys.argv[2]
    only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    if os.path.exists(scratch):
        shutil.rmtree(scratch)
    shutil.copytree(src, scratch, symlinks=True,
                    ignore=shutil.ignore_patterns(".git", "vllm-source", "vllm-engine-source", "oracle-model", "out"))
    bad = 0
    for mid, what, path, old, new in MUTANTS:
        if only and mid not in only:
            continue
        target = os.path.join(scratch, path)
        original = open(target).read()
        if original.count(old) != 1:
            print(f"BROKEN   {mid}: {what}: pattern found {original.count(old)} times in {path}")
            bad += 1
            continue
        open(target, "w").write(original.replace(old, new))
        try:
            r = subprocess.run(["go", "test", "-count=1", "-run", RUN, *["./" + t for t in TESTS]],
                               cwd=scratch, capture_output=True, text=True, timeout=1800)
        finally:
            open(target, "w").write(original)
        out = r.stdout + r.stderr
        if r.returncode == 0:
            print(f"SURVIVED {mid}: {what}")
            bad += 1
        elif "--- FAIL" in out:
            print(f"CAUGHT   {mid}: {what}")
        else:
            tail = " | ".join(out.strip().splitlines()[-3:])[:200]
            print(f"BROKEN   {mid}: {what}: failed without a test failing: {tail}")
            bad += 1
    shutil.rmtree(scratch, ignore_errors=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
