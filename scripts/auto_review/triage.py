#!/usr/bin/env python3
"""Triage for the /auto-review loop: read the PR's state, decide this run's mode, write the inputs.

    python3 scripts/auto_review/triage.py --repo <owner/name> --pr <N> --out <dir>

Writes <dir>/plan.json (state.decide), and for the agent modes (start, step) <dir>/context.json,
<dir>/others.json (what other reviewers said), <dir>/pr-body.md and <dir>/issues/<N>.md (each issue
the PR closes, and up to MAX_REFS more that its body names). Prints `mode=<mode>` and `head=<sha>`.

The mode is decided from the PR as it is now, never from the event that woke the run, so a run
that GitHub dropped from the concurrency queue loses nothing: the next run sees the same state.
Only text by people with write access reaches the agent (scripts/deliver-trusted-comments.sh), and
an issue body only when its author has write access.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import ghio
import state

# Issues the PR body names (#N) beyond the ones it closes, read at most this many per round.
MAX_REFS = 5
REF_RE = re.compile(r"(?<![\w/])#(\d{1,6})\b")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--pr", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true", help="a manual run: do not wait for CI on a new head")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "issues"), exist_ok=True)

    view = ghio.pr_view(a.repo, a.pr)
    comment_id, st = ghio.status_comment(a.repo, a.pr)
    author = (view.get("author") or {}).get("login") or ""
    snap = {
        "pr": {"state": view["state"], "head": view["headRefOid"], "mergeable": view.get("mergeable"),
               "author": author, "base": view.get("baseRefName") or "",
               "text": state.text_key(view.get("title"), view.get("body"))},
        "force": a.force,
        "max_rounds": int(os.environ.get("AUTO_REVIEW_MAX_ROUNDS") or state.MAX_ROUNDS),
        "author_gate": ghio.author_gate(author) if author else "failed",
        "ci": state.ci_status(view.get("statusCheckRollup") or []),
        "state": st,
        "comments": ghio.trusted_comments(a.pr),
        "my_reviews": ghio.my_reviews(a.repo, a.pr),
        "waits_met": ghio.waits_met(a.repo, view.get("baseRefName") or "", st),
    }
    snap["ci_absent"] = ci_absent(a.repo, view, st)
    plan = state.decide(snap)
    plan.update({"status_comment_id": comment_id, "state": st or state.empty_state(),
                 "head": view["headRefOid"], "author_gate": snap["author_gate"],
                 "base": view.get("baseRefName") or "", "author": author})
    with open(os.path.join(a.out, "plan.json"), "w") as f:
        json.dump(plan, f, indent=1)

    if plan["mode"] in ("start", "step"):
        context = {
            "mode": plan["mode"],
            "pr": {"number": a.pr, "title": view.get("title"), "author": author,
                   "base": view.get("baseRefName"), "head": view["headRefOid"]},
            "state": {"head": (st or {}).get("head"), "findings": (st or {}).get("findings", []),
                      # Why the last round's result was refused, so this round does not repeat it.
                      "last_error": (st or {}).get("last_error") or "",
                      # A large PR's review in parts: which files earlier parts read (prepare.py).
                      "sweep": (st or {}).get("sweep")},
            "new_comments": [{k: c.get(k) for k in ("id", "source", "author", "body", "createdAt", "location", "inReplyTo", "state")}
                             for c in plan["new_comments"]],
            "requesters": plan["requesters"],
            "waits_met": plan.get("waits_met") or [],
            # "base" or "text" (title or body) when either changed since the last posted round.
            "edited": plan.get("edited") or [],
            # The agent runs nothing, so CI's results on this head are its evidence of what runs.
            "ci": state.ci_context(view.get("statusCheckRollup") or [])
                  | {"absent": bool(plan.get("ci_absent")), "arrived": bool(plan.get("ci_arrived"))},
            "requests": plan["requests"],
        }
        with open(os.path.join(a.out, "context.json"), "w") as f:
            json.dump(context, f, indent=1)
        # Everything other reviewers (people and other bots) already said, so the agent confirms a
        # point instead of repeating it.
        with open(os.path.join(a.out, "others.json"), "w") as f:
            json.dump([{k: c.get(k) for k in ("id", "source", "author", "label", "body", "createdAt",
                                               "location", "inReplyTo", "state")}
                       for c in plan["others"]], f, indent=1)
        with open(os.path.join(a.out, "pr-body.md"), "w") as f:
            f.write(view.get("body") or "")
        write_issues(a.repo, a.pr, view, os.path.join(a.out, "issues"))

    print(f"mode={plan['mode']}")
    print(f"head={view['headRefOid']}")
    print(f"triage: #{a.pr} -> {plan['mode']} ({plan['reason']})", file=sys.stderr)
    return 0


def write_issues(repo: str, pr: int, view: dict, out: str) -> list[int]:
    """Write issues/<N>.md for each issue the PR closes, then for each other one its body names
    (referenced). Returns the numbers written. A closing issue that cannot be read fails the round;
    a referenced number that is not an issue here (a PR's, say) is skipped with a warning."""
    closing = {int(ref["number"]) for ref in view.get("closingIssuesReferences") or []}
    written = []
    for n in sorted(closing):
        write_issue(repo, n, os.path.join(out, f"{n}.md"))
        written.append(n)
    for n in referenced(view.get("body") or "", pr, closing):
        try:
            write_issue(repo, n, os.path.join(out, f"{n}.md"))
            written.append(n)
        except ghio.GhError as e:
            print(f"::warning::could not read #{n}: {str(e)[:200]}", file=sys.stderr)
    return written


def referenced(body: str, pr: int, closing: set[int]) -> list[int]:
    """The issue numbers the body names as #N, other than the PR and the issues it closes, lowest
    first, at most MAX_REFS. owner/repo#N and URLs are not this repository's, so are skipped."""
    return sorted({int(n) for n in REF_RE.findall(body)} - {pr} - closing)[:MAX_REFS]


def ci_absent(repo: str, view: dict, st: dict | None) -> bool:
    """Whether no workflow run exists for the head, asked only when it could start a round: the
    loop follows the PR, the head is new, no check reports on it, and the base is one CI runs on.
    An unreadable answer is "not absent", so the head keeps waiting for CI."""
    head = view["headRefOid"]
    if (not st or not st.get("active") or st.get("head") == head or view.get("state") != "OPEN"
            or state.ci_status(view.get("statusCheckRollup") or []) != "none"
            or not state.ci_covers(view.get("baseRefName") or "main")):
        return False
    try:
        out = ghio.run(["gh", "api", f"repos/{repo}/actions/runs?head_sha={head}&per_page=1",
                        "-q", ".total_count"]).stdout.strip()
        return out == "0"
    except ghio.GhError as e:
        print(f"::warning::could not list the workflow runs for {head[:7]}: {str(e)[:200]}", file=sys.stderr)
        return False


def write_issue(repo: str, number: int, path: str) -> None:
    """The issue's body (only if its author has write access) and its authoritative refinements."""
    issue = ghio.gh_json(["issue", "view", str(number), "--repo", repo, "--json", "title,body,author"])
    author = (issue.get("author") or {}).get("login") or ""
    parts = [f"# #{number}: {issue.get('title') or ''}", ""]
    if author and ghio.author_gate(author) == "allowed":
        parts += [issue.get("body") or "", ""]
    else:
        parts += ["(The issue body is withheld: its author does not hold write access.)", ""]
    refinements = ghio.run(["bash", "scripts/deliver-issue-refinements.sh", str(number)]).stdout
    parts += ["## Refinements from the issue thread", "", refinements.strip() or "(none)"]
    with open(path, "w") as f:
        f.write("\n".join(parts) + "\n")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ghio.GhError as e:
        print(f"::error::auto-review triage could not read the PR: {e}", file=sys.stderr)
        sys.exit(1)
