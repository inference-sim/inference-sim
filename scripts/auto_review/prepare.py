#!/usr/bin/env python3
"""Prepare the diffs for an /auto-review round, from trusted code, before the agent runs.

    python3 scripts/auto_review/prepare.py --ar <dir> --base <base branch>

Run from the trusted checkout, after the PR head has been fetched. Writes <dir>/full.diff
(merge-base to head) and, on a re-check, <dir>/delta.diff (old head to new head) when the old head
is an ancestor, or <dir>/range-diff.txt after a rebase. Prints `rebase_only=true` when the new
commits are the old ones replayed unchanged and no comment needs an answer: then no agent runs.
Prints `qa=true` when this round asks the cross-vendor questions (state.qa_wanted), and `qa_reason`.

A PR larger than one round can read (state.next_part) is reviewed in parts: this writes the part
this round reads to <dir>/part.diff, describes it in context.json (`size`, `part`), and writes the
record post.py keeps to --part-out, outside what the agent can read or write.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import state


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    p = subprocess.run(["git", *args], capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} exited {p.returncode}: {p.stderr.strip()[:500]}")
    return p


def has_commit(sha: str) -> bool:
    if git("cat-file", "-e", f"{sha}^{{commit}}", check=False).returncode == 0:
        return True
    return git("fetch", "--no-tags", "-q", "origin", sha, check=False).returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ar", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--part-out", required=True, help="where to write the part record for post.py")
    ap.add_argument("--part-lines", type=int, default=0, help="lines per part (default state.PART_LINES)")
    a = ap.parse_args()
    with open(os.path.join(a.ar, "context.json")) as f:
        ctx = json.load(f)
    head = ctx["pr"]["head"]
    base = f"origin/{a.base}"
    git("fetch", "--no-tags", "-q", "origin", a.base)
    mb = git("merge-base", base, head).stdout.strip()
    with open(os.path.join(a.ar, "full.diff"), "w") as f:
        f.write(git("diff", mb, head).stdout)
    # The agent has no shell: this is how it tells whether a path the PR names is on the base.
    with open(os.path.join(a.ar, "base-files.txt"), "w") as f:
        f.write(git("ls-tree", "-r", "--name-only", base).stdout)

    rebase_only = False
    same_code = False  # the new commits are the old ones replayed unchanged
    old = (ctx.get("state") or {}).get("head")
    # The files earlier parts read, at the old head. A file changed since is read again, and a new
    # base, which changes every file's diff, starts the parts again.
    # A review in parts with files left stays in parts, even when the PR shrinks to fit one round,
    # until every file is read; when it starts again from nothing, the size decides afresh.
    sweep = ((ctx.get("state") or {}).get("sweep") or {}) if ctx["mode"] == "step" else {}
    done, in_parts = list(sweep.get("done") or []), int(sweep.get("left") or 0) > 0
    if "base" in (ctx.get("edited") or []):
        done, in_parts = [], False
    if ctx["mode"] == "step" and old and old != head:
        if not has_commit(old):
            ctx["note"] = f"The last reviewed head {old[:7]} is no longer available; review the whole PR again."
            done, in_parts = [], False
        elif git("merge-base", "--is-ancestor", old, head, check=False).returncode == 0:
            with open(os.path.join(a.ar, "delta.diff"), "w") as f:
                f.write(git("diff", old, head).stdout)
            changed = {state.path_key(p) for p in git("diff", "--name-only", old, head).stdout.split("\n") if p}
            done = [k for k in done if k not in changed]
        else:
            old_mb = git("merge-base", base, old).stdout.strip()
            rd = git("range-diff", "--no-color", f"{old_mb}..{old}", f"{mb}..{head}").stdout
            with open(os.path.join(a.ar, "range-diff.txt"), "w") as f:
                f.write(rd)
            same_code = state.range_diff_identical(rd)
            if not same_code:
                done, in_parts = [], False
            # A new base changes the diff even when the commits are the same.
            # Deferred findings need a round to check them, even on an unchanged rebase.
            rebase_only = (same_code and not ctx.get("new_comments") and not ctx.get("edited")
                           and not (ctx.get("state") or {}).get("deferred"))

    # The cross-vendor questions cover the whole PR; they run only when this round has new code.
    with open(os.path.join(a.ar, "full.diff")) as f:
        full = f.read()
    lines = state.review_lines(full)
    with open(os.path.join(a.ar, "qa.diff"), "w") as f:
        f.write(state.reviewable_diff(full))
    new_code = ctx["mode"] == "start" or (old is not None and old != head and not same_code)
    qa, why = state.qa_wanted(ctx["mode"], new_code, lines, ctx.get("requests") or [])

    r = state.next_part(full, done, a.part_lines or state.PART_LINES, in_parts)
    ctx["size"] = {"lines": r["lines"], "parts": r["parts"]}
    record: dict = {"parts": r["parts"]}
    if r["parts"]:
        part = r["part"]
        ctx["part"] = None if part is None else {"area": part["area"], "files": len(part["paths"]),
                                                 "lines": part["lines"], "paths": part["paths"]}
        ctx["unread"] = {"files": r["left"], "areas": r["areas"]}
        with open(os.path.join(a.ar, "part.diff"), "w") as f:
            f.write(state.diff_for(full, set(part["paths"])) if part else "")
        record |= {"done": r["done"], "left": r["left"], "areas": r["areas"]}
    with open(a.part_out, "w") as f:
        json.dump(record, f)
    with open(os.path.join(a.ar, "context.json"), "w") as f:
        json.dump(ctx, f, indent=1)
    print(f"rebase_only={'true' if rebase_only else 'false'}")
    print(f"qa={'true' if qa else 'false'}")
    print(f"qa_reason={why}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuntimeError as e:
        print(f"::error::auto-review could not prepare the diffs: {e}", file=sys.stderr)
        sys.exit(1)
