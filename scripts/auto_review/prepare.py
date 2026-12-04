#!/usr/bin/env python3
"""Prepare the diffs for an /auto-review round, from trusted code, before the agent runs.

    python3 scripts/auto_review/prepare.py --ar <dir> --base <base branch>

Run from the trusted checkout, after the PR head has been fetched. Writes <dir>/full.diff
(merge-base to head) and, on a re-check, <dir>/delta.diff (old head to new head) when the old head
is an ancestor, or <dir>/range-diff.txt after a rebase. Prints `rebase_only=true` when the new
commits are the old ones replayed unchanged and no comment needs an answer: then no agent runs.
Prints `qa=true` when this round asks the cross-vendor questions (state.qa_wanted), and `qa_reason`.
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
    if ctx["mode"] == "step" and old and old != head:
        if not has_commit(old):
            ctx["note"] = f"The last reviewed head {old[:7]} is no longer available; review the whole PR again."
        elif git("merge-base", "--is-ancestor", old, head, check=False).returncode == 0:
            with open(os.path.join(a.ar, "delta.diff"), "w") as f:
                f.write(git("diff", old, head).stdout)
        else:
            old_mb = git("merge-base", base, old).stdout.strip()
            rd = git("range-diff", "--no-color", f"{old_mb}..{old}", f"{mb}..{head}").stdout
            with open(os.path.join(a.ar, "range-diff.txt"), "w") as f:
                f.write(rd)
            same_code = state.range_diff_identical(rd)
            # A new base changes the diff even when the commits are the same.
            rebase_only = same_code and not ctx.get("new_comments") and not ctx.get("edited")
        with open(os.path.join(a.ar, "context.json"), "w") as f:
            json.dump(ctx, f, indent=1)

    # The cross-vendor questions cover the whole PR; they run only when this round has new code.
    with open(os.path.join(a.ar, "full.diff")) as f:
        full = f.read()
    lines = state.review_lines(full)
    with open(os.path.join(a.ar, "qa.diff"), "w") as f:
        f.write(state.reviewable_diff(full))
    new_code = ctx["mode"] == "start" or (old is not None and old != head and not same_code)
    qa, why = state.qa_wanted(ctx["mode"], new_code, lines, ctx.get("requests") or [])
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
