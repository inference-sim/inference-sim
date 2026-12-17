# Original to blis-vllm.
"""Install fresh CI oracle traces as the committed goldens of one golden directory.

After oracle-traces-vllm records every scenario at the pin, this installs one golden directory
from its artifact. A recording that holds the oracle harness's own crash (a Python traceback or a
crash-type exception, CRASH_TYPES / CRASH_TEXT) is refused, never installed: it is not vLLM's
decision (dashboard-deepseek-v4-pro-hybrid-disabled once recorded run_scheduler.py's own
"too many values to unpack").

usage: python3 -I oracle/install_traces.py <engines/vllm dir> <golden dir (rel. to engines/vllm)> <fresh dir> <suffix>

Writes each fresh trace over its golden (keeping the golden's plain or .gz form), and prints one
line per golden: "same" (only provenance moved), "changed" (decisions differ: needs a
golden-reviewed trailer), "missing" (no fresh trace) or "refused" (a harness crash). Exit 1 if any
golden is missing or refused.
"""
import json
import os
import re
import sys

# A recording of the oracle harness crashing, not of vLLM deciding: refused, never installed.
CRASH_TYPES = {"TypeError", "AttributeError", "KeyError", "NameError", "ImportError",
               "ModuleNotFoundError", "IndexError", "UnboundLocalError", "RecursionError"}
CRASH_TEXT = re.compile(r"Traceback \(most recent call last\)|too many values to unpack|not enough values to unpack|"
                        r"unexpected keyword argument|missing \d+ required positional argument|object has no attribute|"
                        r"is not subscriptable|object is not callable")


def crash(o, path="$"):
    """The first place in a recording that holds a harness crash, or None."""
    if isinstance(o, dict):
        if o.get("type") in CRASH_TYPES:
            return f"{path}.type = {o['type']}"
        for k, v in o.items():
            if k != "provenance":
                c = crash(v, f"{path}.{k}")
                if c:
                    return c
    elif isinstance(o, list):
        for i, v in enumerate(o):
            c = crash(v, f"{path}[{i}]")
            if c:
                return c
    elif isinstance(o, str) and CRASH_TEXT.search(o):
        return f"{path} = {o[:120]!r}"
    return None


def main(eng, gdir, fresh, suffix):
    sys.path.insert(0, os.path.join(eng, "oracle"))
    import goldengz  # noqa: E402

    os.chdir(eng)
    names = sorted(f for f in goldengz.listdir(gdir) if f.endswith(".json"))
    missing = 0
    for name in names:
        stem = name[:-len(".metrics.json")] if name.endswith(".metrics.json") else name[:-len(".json")]
        fp = os.path.join(fresh, stem + suffix)
        if not os.path.exists(fp):
            print(f"missing {gdir}/{name}")
            missing += 1
            continue
        gpath = os.path.join(gdir, name)
        old = goldengz.load(gpath)
        new = json.load(open(fp))
        c = crash(new)
        if c:
            print(f"refused {gdir}/{name}: the recording holds a harness crash at {c}")
            missing += 1
            continue
        same = {k: v for k, v in old.items() if k != "provenance"} == {k: v for k, v in new.items() if k != "provenance"}
        goldengz.store(gpath, json.dumps(new, indent=1, sort_keys=True) + "\n")
        print(("same" if same else "changed") + f" {gdir}/{name}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:5]))
