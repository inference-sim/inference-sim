# Original to blis-vllm.
"""List every committed vLLM oracle recording with the vLLM commit it records, and fail unless
each records the pin (internal/upstream Commit).

A recording is a golden trace (engines/vllm/**/testdata/golden*/, plain or .gz), or a JSON file
under engines/vllm/oracle/ or engines/vllm/core/ that states the vLLM commit it was taken at (the
block-size table's "vllm", an inertness proof's or manifest's provenance). A file that names no
vLLM commit is not a recording and is not listed. A recording kept on purpose at an older release
(the block-size table of v0.33.0, a comparison with runs of that release) is listed with KEEP and
its reason, and does not fail.

Usage (from engines/vllm): python3 -I oracle/list_recordings.py [--all]
    prints "<commit> <path>" for each recording that is not at the pin (all of them with --all),
    then a count line; exit status 1 if any recording is not at the pin and not kept, if a .json
    or .json.gz file does not parse (its commit cannot be read, so it is listed BAD), or if no
    recording is found at all (a wrong root, or an empty tree, must not read as a pass).
"""
import gzip
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)

# Recordings kept at an older release on purpose, with the reason.
KEEP = {
    "core/vllm/blocksize_table_recorded.json":
        "the block-size table of v0.33.0, the last release whose default block size was 16; it restates "
        "measured points from such releases (#2678)",
}

ANY40 = re.compile(r"\b[0-9a-f]{40}\b")


def pin():
    text = open(os.path.join(ENGINE, "internal", "upstream", "upstream.go")).read()
    return re.search(r'^\tCommit\s*=\s*"([0-9a-f]{40})"', text, re.M).group(1)


class Unparsed(Exception):
    """A .json or .json.gz file that does not parse: no commit can be read from it."""


def load(path):
    raw = open(path, "rb").read()
    try:
        if path.endswith(".gz"):
            raw = gzip.decompress(raw)
        return json.loads(raw)
    except (OSError, EOFError, ValueError, UnicodeDecodeError) as e:
        raise Unparsed(f"{type(e).__name__}: {e}") from e


def commits(doc):
    """The vLLM commits a recording states: every 40-hex commit in a vllm_commit, vllm, release or commit
    string ("0.35.0+3b3ffc977c2a <commit>" in an inertness proof), at any of the first levels."""
    out = set()

    def walk(d, depth):
        if depth > 3 or not isinstance(d, dict):
            return
        for k in ("vllm_commit", "vllm", "release", "commit"):
            if isinstance(d.get(k), str):
                out.update(ANY40.findall(d[k]))
        for v in d.values():
            if isinstance(v, dict):
                walk(v, depth + 1)
            elif isinstance(v, list):
                for x in v[:2000]:
                    walk(x, depth + 1)
    walk(doc, 0)
    return out


def recordings():
    for top in ("core", "oracle"):
        for root, dirs, files in os.walk(os.path.join(ENGINE, top)):
            dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", "vllm-source"))
            in_golden = "/testdata/golden" in root.replace(os.sep, "/") + "/"
            for f in sorted(files):
                if not (f.endswith(".json") or f.endswith(".json.gz")):
                    continue
                path = os.path.join(root, f)
                rel = os.path.relpath(path, ENGINE).replace(os.sep, "/")
                try:
                    doc = load(path)
                except Unparsed as e:
                    yield rel, None, str(e)
                    continue
                cs = commits(doc)
                if cs or in_golden:
                    yield rel, cs, None


def main(argv):
    show_all = "--all" in argv
    target = pin()
    bad = kept = ok = unparsed = 0
    for rel, cs, err in recordings():
        if err is not None:
            unparsed += 1
            print(f"BAD does not parse {rel}: {err}")
            continue
        plain = rel[:-3] if rel.endswith(".gz") else rel
        state = "ok" if cs == {target} else ("KEEP" if plain in KEEP else "OLD")
        if state == "ok":
            ok += 1
        elif state == "KEEP":
            kept += 1
        else:
            bad += 1
        if show_all or state != "ok":
            named = ",".join(sorted(c[:12] for c in cs)) or "none"
            print(f"{state} {named} {rel}" + (f"  ({KEEP[plain]})" if state == "KEEP" else ""))
    print(f"list_recordings: {ok} at the pin {target[:12]}, {kept} kept, {bad} not at the pin, "
          f"{unparsed} that do not parse")
    if ok + kept + bad == 0:
        print(f"list_recordings: no recording under {ENGINE}/core or /oracle")
        return 1
    return 1 if bad or unparsed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
