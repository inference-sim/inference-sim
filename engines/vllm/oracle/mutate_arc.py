# Original to blis-vllm.
"""Mutation sweep for the ARC cache policy port (engines/vllm/core/connector/offloading/arc.go,
#2481): apply one mutant at a time to a scratch copy of the repository, replay the FID-5 offload
interface traces (testdata/golden-fid5, which include the direct-arc-* ARC policy traces) against
it, and report whether each is caught. Proves the ARC interface oracle has teeth: a port that flips
an ARC decision diverges from vLLM's recorded answers.

engines/vllm is a package of the repository's one Go module, so (like oracle/mutate_dcp.py) this
copies the repository root and runs the test by its full package path.

Usage: python3 -I oracle/mutate_arc.py <blis-vllm checkout root> <scratch dir> [A1,...]
Exits non-zero if a mutant outside EQUIVALENT survives, if an EQUIVALENT one is caught, or if a
mutant breaks the build without a divergence.
"""
import os
import shutil
import subprocess
import sys

ARC = "engines/vllm/core/connector/offloading/arc.go"
PKG = "./engines/vllm/core/connector/offloading/"
RUN = "TestThePortAnswersEveryOffloadInterfaceCallAsVLLMDoes"

# (id, behaviour it guards, file, exact old text, new text)
MUTANTS = [
    ("A1", "eviction takes from T1 while its size is at or above the target", ARC,
     "fromT1 = e.virtualT1 >= e.targetT1", "fromT1 = e.virtualT1 < e.targetT1"),
    ("A2", "a new chunk enters T1 (the recent cache)", ARC,
     "\tp.t1.set(k, c)\n\tp.b1.del(k)", "\tp.t2.set(k, c)\n\tp.b1.del(k)"),
    ("A3", "a reused ready chunk is promoted T1 -> T2 at request finish", ARC,
     "\t\t\tc, _ := p.t1.pop(k)\n\t\t\tp.t2.set(k, c)", "\t\t\tc, _ := p.t1.pop(k)\n\t\t\tp.t1.set(k, c)"),
    ("A4", "a B1 ghost hit grows the adaptive T1 target", ARC,
     "\t\tp.target = p.target + delta", "\t\tp.target = p.target - delta"),
    ("A6", "a B2 ghost hit shrinks the adaptive T1 target", ARC,
     "\t\tp.target = p.target - delta", "\t\tp.target = p.target + delta"),
    ("A5", "an insertion-only key keeps tail-to-head recency at request finish", ARC,
     "\t\t\tif p.t1.has(k) {\n\t\t\t\tp.t1.moveToEnd(k)", "\t\t\tif p.t1.has(k) {\n\t\t\t\t_ = k"),
]

# Mutants no interface trace can catch (none for ARC: the committed sequences expose each behaviour
# through an eviction or lookup answer, including the adaptive target's growth via arc-ghost-adapt
# and its shrink via arc-ghost-shrink).
EQUIVALENT: dict = {}


def repo_root(start: str) -> str:
    """The Go module root (the directory holding go.mod) at or above start: engines/vllm is a
    package of the one module, so the test must run from the module root. Resolving it this way
    accepts the checkout as "." or ".." whatever the caller's working directory."""
    d = os.path.abspath(start)
    while True:
        if os.path.exists(os.path.join(d, "go.mod")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            raise SystemExit(f"mutate_arc: no go.mod at or above {start!r}")
        d = parent


def main() -> int:
    src, scratch = repo_root(sys.argv[1]), sys.argv[2]
    only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    bad = 0
    for mid, row, path, old, new in MUTANTS:
        if only and mid not in only:
            continue
        if os.path.exists(scratch):
            shutil.rmtree(scratch)
        shutil.copytree(src, scratch, symlinks=True,
                        ignore=shutil.ignore_patterns(".git", "vllm-source", "vllm-engine-source", "oracle-model", "out"))
        target = os.path.join(scratch, path)
        text = open(target).read()
        if text.count(old) != 1:
            print(f"BROKEN   {mid:4} {row}: pattern found {text.count(old)} times in {path}")
            bad += 1
            continue
        open(target, "w").write(text.replace(old, new))
        r = subprocess.run(["go", "test", "-count=1", "-run", RUN, PKG],
                           cwd=scratch, capture_output=True, text=True, timeout=900)
        if r.returncode == 0:
            if mid in EQUIVALENT:
                print(f"EQUIV    {mid:4} {row}: {EQUIVALENT[mid]}")
            else:
                print(f"SURVIVED {mid:4} {row}")
                bad += 1
        elif mid in EQUIVALENT:
            print(f"NOW CAUGHT {mid} {row}: remove it from EQUIVALENT")
            bad += 1
        elif "the port answers" in r.stdout or "panic:" in r.stdout:
            kind = "panic" if "the port answers" not in r.stdout else "divergence"
            print(f"CAUGHT   {mid:4} {row} ({kind})")
        else:
            tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
            print(f"BROKEN   {mid:4} {row}: failed without a divergence: {' | '.join(tail)[:200]}")
            bad += 1
    shutil.rmtree(scratch, ignore_errors=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
