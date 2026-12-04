"""The gh calls the /auto-review jobs share. Every failure raises: no read is silently empty (R1)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.parse
from typing import Any

import state

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class GhError(RuntimeError):
    pass


def run(args: list[str], stdin: str | None = None, ok_codes: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess:
    p = subprocess.run(args, input=stdin, capture_output=True, text=True, cwd=ROOT)
    if p.returncode not in ok_codes:
        raise GhError(f"{' '.join(args[:4])}… exited {p.returncode}: {p.stderr.strip()[:500]}")
    return p


def gh_json(args: list[str]) -> Any:
    return json.loads(run(["gh", *args]).stdout or "null")


def paginate(path: str) -> list[Any]:
    """A paginated REST list, flattened (gh prints one array per page)."""
    out = run(["gh", "api", f"{path}{'&' if '?' in path else '?'}per_page=100", "--paginate", "--slurp"]).stdout
    pages = json.loads(out or "[]")
    return [item for page in pages for item in page]


# GitHub works out whether a PR merges cleanly only when asked, so a read can say UNKNOWN; it
# usually knows within seconds. Approval needs MERGEABLE, so pr_view asks again before giving up.
MERGE_RETRIES = 4
MERGE_WAIT_S = 5


def pr_view(repo: str, pr: int) -> dict[str, Any]:
    fields = "number,title,state,author,headRefOid,baseRefName,mergeable,body,closingIssuesReferences,statusCheckRollup"
    for attempt in range(MERGE_RETRIES + 1):
        v = gh_json(["pr", "view", str(pr), "--repo", repo, "--json", fields])
        if v.get("mergeable") != "UNKNOWN" or v.get("state") != "OPEN" or attempt == MERGE_RETRIES:
            return v
        time.sleep(MERGE_WAIT_S)
    return v


def waits_met(repo: str, base: str, st: dict[str, Any] | None) -> list[int]:
    """The ids of the open blocking findings whose waits_on is now on the base: every PR named is
    merged and every path exists on `base`. A PR or path that is not found is not there yet; any
    other failure raises."""
    def found(args: list[str], what: str) -> subprocess.CompletedProcess | None:
        p = run(args, ok_codes=(0, 1))
        if p.returncode == 0:
            return p
        if "404" in p.stderr or "Not Found" in p.stderr or "Could not resolve" in p.stderr:
            print(f"::notice::{what} is not there yet", file=sys.stderr)
            return None
        raise GhError(f"{' '.join(args[:4])}… exited 1: {p.stderr.strip()[:500]}")

    met = []
    for f in state.waiting(st or {}):
        w = f["waits_on"]
        ok = True
        for n in w.get("prs") or []:
            p = found(["gh", "pr", "view", str(n), "--repo", repo, "--json", "state", "-q", ".state"], f"PR #{n}")
            ok = ok and p is not None and p.stdout.strip() == "MERGED"
        for path in w.get("paths") or []:
            ok = ok and found(["gh", "api", "--silent", f"repos/{repo}/contents/{urllib.parse.quote(path)}"
                               f"?ref={urllib.parse.quote(base)}"], f"{path} on {base}") is not None
        if ok:
            met.append(int(f["id"]))
    return met


def status_comment(repo: str, pr: int) -> tuple[int | None, dict[str, Any] | None, str]:
    """The loop's status comment (id, state, digest): the newest comment by the bot that carries a
    marker. The digest covers its id and body ("" when there is none), so post can tell whether
    another run wrote it since triage read it."""
    found: tuple[int | None, dict[str, Any] | None, str] = (None, None, "")
    for c in paginate(f"repos/{repo}/issues/{pr}/comments"):
        if (c.get("user") or {}).get("login") != state.BOT:
            continue
        body = c.get("body") or ""
        st = state.decode_marker(body)
        if st is not None:
            found = (c["id"], st, hashlib.sha256(f"{c['id']}\n{body}".encode()).hexdigest())
    return found


def my_reviews(repo: str, pr: int) -> list[dict[str, Any]]:
    return [{"state": r.get("state"), "commit_id": r.get("commit_id"), "submitted_at": r.get("submitted_at")}
            for r in paginate(f"repos/{repo}/pulls/{pr}/reviews")
            if (r.get("user") or {}).get("login") == state.BOT]


def trusted_comments(pr: int) -> list[dict[str, Any]]:
    """Comments by people with write access, plus the automation's (scripts/deliver-trusted-comments.sh)."""
    p = run(["bash", "scripts/deliver-trusted-comments.sh", "--json", "--pr", str(pr)])
    return json.loads(p.stdout)["comments"]


def author_gate(login: str) -> str:
    """allowed, blocked or failed (scripts/deliver-author-gate.sh)."""
    p = run(["bash", "scripts/deliver-author-gate.sh", login], ok_codes=(0, 1, 3))
    return {0: "allowed", 1: "blocked"}.get(p.returncode, "failed")


def live(repo: str, pr: int) -> dict[str, Any]:
    """What approval depends on, read now."""
    v = pr_view(repo, pr)
    rollup = v.get("statusCheckRollup") or []
    return {"state": v["state"], "head": v["headRefOid"], "mergeable": v.get("mergeable"), "base": v.get("baseRefName") or "",
            "ci": state.ci_status(rollup), "failing": state.ci_failing(rollup), "cancelled": state.ci_cancelled(rollup),
            "my_reviews": my_reviews(repo, pr)}
