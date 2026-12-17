# Original to blis-vllm.
"""Mutation check for the HiSparse direct-interface oracle (inference-sim#2610).

Proves the state-trajectory oracle (core/connector/hisparse/diff_test.go) has TEETH: perturbing each
of the Go model's four decisions must make a test fail. A mutant that survives means the compared
surface is too thin — widen it. Mirrors oracle/mutate_* for the other connectors: patch one line,
run the gating test, require a non-zero exit, revert.

Three decisions are pinned by the real-vLLM golden (run `go test -run TestHiSparseAgainstVLLM`):
  - hot-admit         HotBuffer.Lease's reclaim gate (the all-or-nothing + reclaim admission).
  - revivability window Page.ReuseBlock closing the copies-map window (cold_revivable -> cold_reused):
                       WHICH released pages stay revivable vs are dropped on block reuse. (The Read
                       ACTION a page then takes — revive with no transfer vs restore with host-to-
                       device bytes — is NOT oracle-exercised: no golden drives Read. It is modelled
                       and unit-tested, disclosed in status.json. So this mutant pins the window, not
                       the action.)
  - host-page select  HostPool.Allocate's id assignment (the host_block_id a write-back targets).
The fourth, eviction order, is a documented FIFO stand-in for vLLM's LRU (hostpool.go; not oracle-
matched), so its teeth are the host-pool unit test's FIFO-victim assertion
(TestHostPoolAllocateReclaimsEvictable), run instead of the diff-test.

Usage: python3 -I oracle/mutate_hisparse.py   (run from engines/vllm)
Exit 0 iff every mutant was caught.
"""

import subprocess
import sys

PKG = "./core/connector/hisparse/"
DIFF_TEST = "TestHiSparseAgainstVLLM"
HOSTPOOL_TEST = "TestHostPoolAllocateReclaimsEvictable"

# (name, file, find, replace, test-run regexp). find must be unique in the file.
MUTANTS = [
    (
        "hot-admit: skip the reclaim gate (always fund the shortfall)",
        "core/connector/hisparse/hotbuffer.go",
        "if reclaimable < shortfall {",
        "if false { // MUTANT",
        DIFF_TEST,
    ),
    (
        "revive-vs-restore: ReuseBlock never closes the copies-map window",
        "core/connector/hisparse/residency.go",
        "if p.state == Cold {\n\t\tp.revivable = false\n\t}",
        "if false { // MUTANT\n\t\tp.revivable = false\n\t}",
        DIFF_TEST,
    ),
    (
        "host-page selection: HostPool.Allocate hands out the wrong id",
        "core/connector/hisparse/hostpool.go",
        "id = p.next\n\t\tp.next++",
        "id = p.next + 1000 // MUTANT\n\t\tp.next++",
        DIFF_TEST,
    ),
    (
        "eviction order: reclaim the newest cached page (LIFO), not the oldest (FIFO)",
        "core/connector/hisparse/hostpool.go",
        "victim := p.evictQ[0]",
        "victim := p.evictQ[len(p.evictQ)-1] // MUTANT",
        HOSTPOOL_TEST,
    ),
]


def run_test(pattern):
    r = subprocess.run(["go", "test", "-count=1", "-run", pattern, PKG],
                       capture_output=True, text=True)
    return r.returncode == 0


def main():
    # Guard: the baseline must be green, or a "caught" mutant proves nothing.
    if not run_test(DIFF_TEST) or not run_test(HOSTPOOL_TEST):
        sys.exit("baseline is not green; fix the oracle before mutation-checking")

    failures = []
    for name, path, find, replace, pattern in MUTANTS:
        with open(path) as f:
            original = f.read()
        if original.count(find) != 1:
            failures.append(f"{name}: anchor not unique in {path} (found {original.count(find)})")
            continue
        with open(path, "w") as f:
            f.write(original.replace(find, replace))
        try:
            caught = not run_test(pattern)
        finally:
            with open(path, "w") as f:
                f.write(original)
        status = "CAUGHT" if caught else "SURVIVED"
        print(f"[{status}] {name}  (test {pattern})")
        if not caught:
            failures.append(f"{name}: mutant SURVIVED — the oracle has no teeth for this decision")

    if failures:
        print("\nMUTATION CHECK FAILED:")
        for x in failures:
            print("  -", x)
        sys.exit(1)
    print("\nall mutants caught: the oracle has teeth for all four decisions")


if __name__ == "__main__":
    main()
