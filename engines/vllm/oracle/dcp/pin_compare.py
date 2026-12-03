# Original to blis-vllm.
"""DCP's scheduler and start-up decisions at two vLLM commits, side by side (FID-2, FID-14).

Runs oracle/run_scheduler.py over the same scenarios at two vLLM source trees, the commit the
committed goldens were recorded at and the commit the engine models, and compares every trace:

  - the 24 scenarios of oracle/scenarios/dcp (start-up at and one page under the DCP-divided need,
    two-group block sizes, twelve fuzz seeds), and
  - the DCP fuzz corpus the oracle workflow generates: gen_fuzz_dcp.py seeds 1000-1999 (one
    full-attention group) and, with --multi, seeds 1000-1499 (a full-attention and a latent group).

Two differences are renames or advice text, not decisions, and are normalised: the spec class
FullAttentionSpec is AttentionSpec at the later commit, and vLLM's start-up refusal ends with
different advice sentences (the verdict, the block count and the estimated maximum model length
are compared). Every other field of a trace, and the whole trace of a corpus seed, must be equal.

Usage (from engines/vllm, with the oracle's Python environment):

  python -I oracle/dcp/pin_compare.py <vllm tree at the golden commit> <vllm tree at the modelled commit> <work dir>

The trees are checkouts of vLLM at the two commits. A tree at the modelled commit needs the
runner's usual local stand-ins (oracle/README.md). Prints one line per comparison and exits 1
if any trace differs.
"""

import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORACLE = os.path.dirname(HERE)
ENGINE = os.path.dirname(ORACLE)


def run_scheduler(tree: str, scenarios: str, out: str) -> None:
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, VLLM_TARGET_DEVICE="cpu", PYTHONPATH=tree, HF_HUB_OFFLINE="1",
               VLLM_ALLOW_LONG_MAX_MODEL_LEN="1")
    log = os.path.join(out, "run.log")
    with open(log, "w") as f:
        r = subprocess.run([sys.executable, "-I", os.path.join(ORACLE, "run_scheduler.py"), tree, scenarios, out],
                           cwd=ENGINE, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        sys.exit(f"run_scheduler.py at {tree} failed (log {log})")


def generate_corpus(path: str) -> None:
    os.makedirs(path, exist_ok=True)
    gen = os.path.join(ORACLE, "gen_fuzz_dcp.py")
    subprocess.run([sys.executable, "-I", gen, path, "1000", "1000"], cwd=ENGINE, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, "-I", gen, "--multi", path, "1000", "500"], cwd=ENGINE, check=True, stdout=subprocess.DEVNULL)


def normalised(trace: dict, strip_message: bool) -> dict:
    t = json.loads(json.dumps(trace))
    t.pop("provenance", None)
    for g in (t.get("kv_blocks") or {}).get("groups", []):
        if g.get("type") == "FullAttentionSpec":
            g["type"] = "AttentionSpec"
    if strip_message:
        ((t.get("kv_pool") or {}).get("startup") or {}).pop("message", None)
    return t


def compare(a_dir: str, b_dir: str, label: str) -> int:
    equal, differ = 0, []
    for f in sorted(glob.glob(os.path.join(a_dir, "*.trace.json"))):
        name = os.path.basename(f)
        a, b = json.load(open(f)), json.load(open(os.path.join(b_dir, name)))
        refused = ((a.get("kv_pool") or {}).get("startup") or {}).get("refused") is True
        keys = [k for k in sorted(set(a) | set(b)) if normalised(a, refused).get(k) != normalised(b, refused).get(k)]
        if keys:
            differ.append((name, keys))
        else:
            equal += 1
    print(f"{label}: {equal} traces identical, {len(differ)} differ")
    for name, keys in differ[:10]:
        print(f"  {name}: {keys}")
    return len(differ)


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    old, new, work = sys.argv[1:]
    corpus = os.path.join(work, "corpus")
    generate_corpus(corpus)
    bad = 0
    for label, scenarios in (("oracle/scenarios/dcp", os.path.join(ORACLE, "scenarios", "dcp")), ("fuzz corpus", corpus)):
        tag = label.replace("/", "-").replace(" ", "-")
        run_scheduler(old, scenarios, os.path.join(work, tag, "old"))
        run_scheduler(new, scenarios, os.path.join(work, tag, "new"))
        bad += compare(os.path.join(work, tag, "old"), os.path.join(work, tag, "new"), label)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
