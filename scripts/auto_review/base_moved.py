#!/usr/bin/env python3
"""Wake the /auto-review loop on PRs that wait for a change on a branch that just moved.

    python3 scripts/auto_review/base_moved.py --repo <owner/repo> --branch <base> --ref <default branch>

Run on a push to a base branch. For each open PR into `branch` that the loop follows and that has
an open blocking finding waiting for a change on the base (a PR to merge, a file to land), it
dispatches a run. That run's triage checks whether what it waits for has arrived, and only then
starts a review round. No agent runs here.
"""

from __future__ import annotations

import argparse
import sys

import ghio
import state


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--branch", required=True)
    ap.add_argument("--ref", required=True, help="the branch whose workflow file the dispatch runs")
    a = ap.parse_args()
    prs = ghio.gh_json(["pr", "list", "--repo", a.repo, "--state", "open", "--label", "auto-review",
                        "--base", a.branch, "--limit", "200", "--json", "number"])
    for pr in prs or []:
        n = int(pr["number"])
        _, st, _ = ghio.status_comment(a.repo, n)
        waits = state.waiting(st or {}) if (st or {}).get("active") else []
        if not waits:
            continue
        ghio.run(["gh", "workflow", "run", "auto-review.yml", "--repo", a.repo, "--ref", a.ref,
                  "-f", f"pr={n}", "-f", "wait_ci=true"])
        print(f"dispatched a run for #{n}: " + ", ".join(f"#{f['id']}" for f in waits) + " wait on the base")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ghio.GhError as e:
        print(f"::error::{e}", file=sys.stderr)
        sys.exit(1)
