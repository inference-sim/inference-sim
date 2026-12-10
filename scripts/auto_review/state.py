#!/usr/bin/env python3
"""The decisions of the /auto-review loop, as pure functions.

Nothing here touches the network: triage.py and post.py gather the PR's state with gh and call
these. Each function is also a CLI subcommand that reads JSON on stdin and writes JSON on stdout,
which is how scripts/auto_review_test.go exercises them:

    python3 scripts/auto_review/state.py decide    < snapshot.json   -> plan
    python3 scripts/auto_review/state.py approval  < {state, live}   -> {"action": ...}
    python3 scripts/auto_review/state.py validate  < {state, result, reply_ids} -> clean result
    python3 scripts/auto_review/state.py ci        < statusCheckRollup list -> {"ci": ...}
    python3 scripts/auto_review/state.py part      < {"diff", "done", "budget"} -> next_part
    python3 scripts/auto_review/state.py cicontext < statusCheckRollup list -> {"status", "failing", "cancelled"}
    python3 scripts/auto_review/state.py rangediff < {"text": ...}   -> {"identical": bool}
    python3 scripts/auto_review/state.py render    < {state, live}   -> {"body": ...}
    python3 scripts/auto_review/state.py marker    < {"body": ...}   -> state or null

The loop keeps all of its state in one status comment on the PR, written by post.py as the account
BOT names: a visible summary plus a hidden marker holding this JSON:

    {"v": 1, "active": bool, "head": sha|null, "tree": str, "requesters": [login],
     "findings": [{"id", "status", "severity", "title", "path", "line", "source", "thread", "note",
                   "ref" (the other reviewer's comment it records, or null)}],
     "handled_up_to": iso-time, "approve_blocked": {"head", "reason"}|null,
     "refused": str, "last_error": str, "run": url, "rounds": int, "paused": bool,
     "superseded": {"reviewed", "by", "posted"}|null: the last review read `reviewed` while the PR
                   moved to `by`; `posted` when that review was posted anyway,
     "base": the PR's base branch,
     "stopped_by": login of the `/auto-review stop` that stopped it, or "",
     "waits_seen": [wait_key], "seen": {"base", "text"} the base and text_key the last posted
     round reviewed,
     "sweep": a large PR's review in parts (next_part), or null: {"head" (the last part's),
              "done": [path_key of each file a part has read], "left": files unread, "areas":
              [{"area", "files"}] of those},
     "unsaid": [{"id", "title", "severity", "body"}] non-blocking findings a part of a large PR
               found and held back until its last part posts,
     "ci_absent_head": the head reviewed while no CI run existed for it, or null,
     "check_first_said": whether a posted review has carried CHECK_FIRST,
     "posted_head": the commit the last posted review is of, or null,
     "last_note": the approval line that review ended with,
     "findings_said_head": the head whose review carried the closing findings list, or null}
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pr_review"))
from scrub_secrets import scrub  # noqa: E402  (the same scrubber pr-review.yml uses)

# The account post.py posts as, and so the one whose posts and status comment are the loop's own.
# A harness that posts under another account names it in AUTO_REVIEW_BOT.
BOT = os.environ.get("AUTO_REVIEW_BOT") or "github-actions[bot]"
WORKFLOW_NAME = "Auto Review"
LABEL = "auto-review"
MARKER_PREFIX = "<!-- auto-review-state:v1 "
# Appended to every body post.py writes, so a later run can tell its own posts from other reviews.
POST_TAG = "<!-- auto-review:post -->"
MARKER_RE = re.compile(r"<!-- auto-review-state:v1 ([A-Za-z0-9+/=]+) -->")
# A precise token, as pr-review.yml matches /pr-review: not /auto-review-x, not a URL path.
COMMAND_RE = re.compile(r"(^|\s)/auto-review(\s|$)")
# A comment that is only the request (optionally addressed to @claude) asks for nothing to review.
PURE_COMMAND_RE = re.compile(r"^\s*(@claude\s+)?/auto-review\s*$", re.IGNORECASE)
# `/auto-review stop` hands the PR back to people: the loop stops following it until asked again.
STOP_RE = re.compile(r"(^|\s)/auto-review\s+stop\b", re.IGNORECASE)
# `/auto-review override author restriction` lifts the author restriction (#1813): the maintainer
# who writes it takes responsibility for the outside author's body and diff. The phrase is exact
# (any case), because an override can end in an approval that counts toward merge: no other
# instruction ("ignore changes outside sim/") or negation ("I won't override the author
# restriction") lifts it by accident. Only people with write access make requests.
OVERRIDE_RE = re.compile(r"(^|\s)/auto-review\s+override\s+author\s+restriction\b", re.IGNORECASE)


def wants_override(body: str) -> bool:
    """Whether a request is the author-restriction override (OVERRIDE_RE)."""
    return bool(OVERRIDE_RE.search(body or ""))


STATUSES = ("open", "fixed", "dropped")
# Review rounds that post (a superseded or failed run does not count) before the loop pauses and
# waits for a new /auto-review. The repository variable AUTO_REVIEW_MAX_ROUNDS overrides it.
MAX_ROUNDS = 10
# critical and high block approval; medium and low are reported only when the request asks for a
# deeper review, and never hold the merge.
SEVERITIES = ("critical", "high", "medium", "low")
BLOCKING = ("critical", "high")
# The bases CI runs on (.github/workflows/ci.yml, on.pull_request.branches; pinned by
# scripts/auto_review_test.go). A new head is reviewed once CI on it finishes; on any other base
# no CI run will come, so a new head is reviewed at the next event on the PR.
CI_BASES = ("main", "feature/**", "llm-d-r")
# Posted text is for the author: lines naming the loop's own input files are dropped (words alone
# are not: a PR can be about a skill), and paths in the agent's checkout are made relative to the
# repository.
INTERNAL_RE = re.compile(r"\b(result|context|others|qa)\.json\b|\bqa-note\.txt\b|\b(full|delta|qa|part)\.diff\b"
                         r"|\b(range-diff|base-files)\.txt\b", re.IGNORECASE)
CHECKOUT_RE = re.compile(r"[^\s`'\"(]*/pr-head/")
MAX_TITLE = 120
MAX_BODY = 6000
MAX_SUMMARY = 20000
MAX_NOTE = 400
# Said to the author once in a review, the first that posts a finding (check_first_said), and in
# the status comment.
CHECK_FIRST = ("Each finding is a claim with its evidence, not an instruction. Before you change code for one, "
               "re-run its evidence or write the failing test. If it doesn't hold, reply in its thread with your "
               "evidence, and it is checked again.")


# ── The marker ───────────────────────────────────────────────────────────────────────────────


def empty_state() -> dict[str, Any]:
    return {"v": 1, "active": False, "head": None, "tree": "", "requesters": [], "findings": [],
            "handled_up_to": "", "approve_blocked": None, "refused": "", "last_error": "", "run": "",
            "rounds": 0, "paused": False, "superseded": None, "base": "", "stopped_by": "", "waits_seen": [],
            "author_override": "", "sweep": None, "unsaid": [], "ci_absent_head": None,
            "check_first_said": False, "posted_head": None, "last_note": "", "findings_said_head": None}


def encode_marker(state: dict[str, Any]) -> str:
    raw = json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
    return MARKER_PREFIX + base64.b64encode(raw).decode() + " -->"


def decode_marker(body: str) -> dict[str, Any] | None:
    """The state in a status comment's body, or None when it carries no valid marker."""
    m = MARKER_RE.search(body or "")
    if not m:
        return None
    try:
        state = json.loads(base64.b64decode(m.group(1), validate=True))
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(state, dict) or state.get("v") != 1:
        return None
    merged = empty_state()
    merged.update(state)
    return merged


# ── Triage: what this run must do ────────────────────────────────────────────────────────────


def is_command(comment: dict[str, Any]) -> bool:
    return comment.get("source") == "conversation" and bool(COMMAND_RE.search(comment.get("body") or ""))


def _human(comment: dict[str, Any]) -> bool:
    return comment.get("label") == "write access" and (comment.get("author") or {}).get("login") != BOT


def own(comment: dict[str, Any]) -> bool:
    """A comment this loop posted: by the bot, and tagged (post.py tags every body; the status
    comment has the marker). A person's comment that quotes the tag is still theirs."""
    body = comment.get("body") or ""
    return (comment.get("author") or {}).get("login") == BOT and (POST_TAG in body or MARKER_PREFIX in body)


def other_reviews(comments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What other reviewers said: every trusted comment, review and inline comment, by people or by
    other automation (another bot's report), that this loop did not post. The agent reads these so
    that it neither repeats a point nor posts agreement with one."""
    return [c for c in comments if c.get("label") in ("write access", "automation") and not own(c)]


def decide(snap: dict[str, Any]) -> dict[str, Any]:
    """Decide this run's mode from the PR's current state (never from the event that woke it).

    snap: {"pr": {"state", "head", "mergeable", "author"}, "author_gate": "allowed|blocked|failed",
           "ci": "pass|fail|pending|cancelled|none" (on the current head), "state": marker state or null,
           "comments": trusted comments (deliver-trusted-comments.sh --json),
           "my_reviews": [{"state", "commit_id", "submitted_at"}],
           "force": bool (a manual run: skip the wait for CI), "max_rounds": int,
           "ci_absent": bool (ci is none and no workflow run exists for the head: none is coming)}

    Modes: none, start, step (the agent runs), ack (a new requester), check (approval only),
    pause (the round limit is reached), stop (closed, merged, or `/auto-review stop`), refuse
    (the PR's author lacks write access, or the probe failed).

    A new head waits for CI on it to finish (pass, fail, or cancelled), so a burst of pushes costs
    one review: its cancelled runs are on heads that are no longer current. Only comments
    addressed to the review start the agent (wakes_agent); others just move handled_up_to.
    """
    pr = snap["pr"]
    st = snap.get("state")
    # What the PR says and where it merges: a change to either is re-checked (`edited`).
    seen_now = {"base": pr.get("base") or "", "text": pr.get("text") or ""}
    humans = [c for c in snap.get("comments", []) if _human(c) and not own(c)]
    others = other_reviews(snap.get("comments", []))
    newest = max((c.get("createdAt") or "" for c in others), default="")
    since = (st or {}).get("handled_up_to") or ""
    newer = [c for c in others if (c.get("createdAt") or "") > since]
    commands = [c for c in (newer if st else humans) if _human(c) and is_command(c)]
    asked_by = sorted({c["author"]["login"] for c in commands})
    known = list((st or {}).get("requesters") or [])
    requesters = known + [x for x in asked_by if x not in known]
    # Every request's text, oldest first: a request may say how deep to review ("critical only",
    # "include nice-to-haves"), and the latest one that says so applies.
    requests = [{"login": c["author"]["login"], "body": c.get("body") or "", "createdAt": c.get("createdAt")}
                for c in humans if is_command(c)]
    plan = {"mode": "none", "reason": "", "requesters": requesters,
            "new_requesters": [x for x in asked_by if x not in known],
            "new_comments": [], "requests": requests, "others": others, "handled_up_to": max(newest, since),
            "seen": seen_now, "edited": []}

    def out(mode: str, reason: str) -> dict[str, Any]:
        plan["mode"], plan["reason"] = mode, reason
        return plan

    # The latest request decides: `/auto-review stop` stops the loop, a later `/auto-review` restarts it.
    stopped_by = commands[-1]["author"]["login"] if commands and STOP_RE.search(commands[-1].get("body") or "") else ""
    if stopped_by:
        commands = []
        plan["stopped_by"] = stopped_by
        if st and st.get("active") and pr["state"] == "OPEN":
            return out("stop", f"stopped by {stopped_by}")
    if not st or not st.get("active"):
        if not commands:
            return out("none", "not requested" if not st else "not active, no new request")
        if pr["state"] != "OPEN":
            return out("none", "requested on a closed PR")
        if snap.get("author_gate") != "allowed":
            # A maintainer may take responsibility for an outside author's PR by saying so in the
            # request; the loop then runs, and approves, as for any other PR.
            by = [c["author"]["login"] for c in commands if wants_override(c.get("body") or "")]
            if not by:
                return out("refuse", f"author gate: {snap.get('author_gate')}")
            plan["author_override"] = by[-1]
            return out("start", f"requested by {', '.join(asked_by)}; author restriction overridden by {by[-1]}")
        return out("start", "requested by " + ", ".join(asked_by))

    if pr["state"] != "OPEN":
        return out("stop", f"PR is {pr['state'].lower()}")
    action = approval_action(st, {"head": pr["head"], "ci": snap.get("ci"), "mergeable": pr.get("mergeable"),
                                  "my_reviews": snap.get("my_reviews", [])})
    # Another review is read before an approval is given, and while one stands.
    approving = action == "approve" or approved_now(snap.get("my_reviews", []))
    claims = [c for c in newer if wakes_agent(c, st, pr.get("author") or "", approving)]
    plan["new_comments"] = claims
    # A finding that waits for a change on the base (a PR to merge, a file to land) is re-checked
    # once when it arrives; triage reports which have (waits_met), post records them (waits_seen),
    # keyed by what each waited for, so a finding whose waits_on changes wakes again when the new
    # one arrives.
    plan["waits_met"] = sorted(int(i) for i in snap.get("waits_met") or [])
    plan["waits_keys"] = sorted(wait_key(f) for f in waiting(st) if int(f["id"]) in plan["waits_met"])
    seen = {str(k) for k in st.get("waits_seen") or []}
    arrived = sorted({int(k.split(":")[0]) for k in plan["waits_keys"] if k not in seen})
    if st.get("paused"):
        if commands:
            plan["resume"] = True
            return out("step", "resumed by " + ", ".join(asked_by))
        if action == "approve" and claims:
            return out("none", f"paused; {len(claims)} unread review(s) hold the approval")
        return out("check", action) if action != "none" else out("none", "paused")
    moved = pr["head"] != st.get("head")
    # A state from before `seen` was kept has nothing to compare; its next posted round records it.
    seen = st.get("seen") or seen_now
    plan["edited"] = [k for k in ("base", "text") if seen.get(k) != seen_now[k]]
    # On a new head the review after CI covers the edit too.
    edited = bool(plan["edited"]) and not moved
    # No CI run will come for a base CI does not cover, so there is nothing to wait for. A cancelled
    # run settles a new head too: Actions reports a job past its timeout-minutes as cancelled, and a
    # head whose change hangs a test must still be reviewed. Approval still waits for "pass".
    # A head with no workflow run at all (ci_absent) has none coming, usually because Actions failed
    # to start one: it is reviewed now, and reviewed again once when CI does report on it.
    absent = snap.get("ci") == "none" and bool(snap.get("ci_absent"))
    settled = (snap.get("ci") in ("pass", "fail", "cancelled") or bool(snap.get("force")) or absent
               or not ci_covers(pr.get("base") or "main"))
    ci_arrived = (not moved and bool(st.get("ci_absent_head")) and st.get("ci_absent_head") == pr["head"]
                  and snap.get("ci") in ("pass", "fail", "cancelled"))
    plan["ci_absent"] = bool(moved and absent)
    plan["ci_arrived"] = ci_arrived
    # A large PR is reviewed in parts; the next part runs as soon as the last one posts.
    next_part_due = not moved and unread(st) > 0
    if (moved and settled) or claims or arrived or edited or next_part_due or ci_arrived:
        if int(st.get("rounds") or 0) >= int(snap.get("max_rounds") or MAX_ROUNDS):
            if claims:
                # Leave them unread: a paused loop must not approve past them.
                plan["handled_up_to"] = since
            return out("pause", f"{st.get('rounds')} rounds reached")
        why = []
        if moved and settled:
            why.append(f"new head {pr['head'][:7]}, CI {snap.get('ci')}")
        if claims:
            why.append(f"{len(claims)} comment(s) for the review")
        if edited:
            why.append("the PR's " + " and ".join("title or body" if k == "text" else k for k in plan["edited"])
                       + " changed")
        if arrived:
            why.append("what " + ", ".join(f"#{i}" for i in arrived) + " waits for is on the base")
        if next_part_due:
            why.append(f"the next part: {unread(st)} changed files not reviewed yet")
        if ci_arrived:
            why.append(f"CI reported on {pr['head'][:7]}, which was reviewed before any CI run existed")
        return out("step", "; ".join(why))
    if moved:
        return out("none", f"waiting for CI on {pr['head'][:7]}")
    if commands:
        return out("ack", "request from " + ", ".join(asked_by))
    if action != "none":
        return out("check", action)
    return out("none", "nothing changed")


MENTION_RE = re.compile(r"(^|\W)@claude\b", re.IGNORECASE)


def wakes_agent(c: dict[str, Any], st: dict[str, Any], author: str, approving: bool = False) -> bool:
    """Whether a new comment needs the agent now.

    Always: a request with more than the command (a depth change), a reply in a finding's thread,
    a mention of @claude, or the PR author's comment once there are findings. Another review (a
    review with a body, an inline comment, a report by claude[bot]) only when the bot would approve
    now or its approval stands, since the review may hold a point against it; otherwise the next
    round reads it anyway.
    "Thanks" or a question to someone else in the conversation never does."""
    body = c.get("body") or ""
    if is_command(c):
        return _human(c) and not PURE_COMMAND_RE.match(body)
    login = (c.get("author") or {}).get("login")
    threads = {str(f["thread"]) for f in st.get("findings", []) if f.get("thread")}
    trusted = c.get("label") == "write access"
    if trusted and c.get("source") == "inline" and str(c.get("inReplyTo") or "") in threads:
        return True
    if trusted and MENTION_RE.search(body):
        return True
    if trusted and bool(author) and login == author and bool(st.get("findings")):
        return True
    review = (c.get("source") == "review" and body.strip()) or c.get("source") == "inline" or login == "claude[bot]"
    return bool(review) and approving


# ── Approval ─────────────────────────────────────────────────────────────────────────────────


def approved_now(my_reviews: list[dict[str, Any]]) -> bool:
    """Whether the bot's approval stands: its latest non-comment review is APPROVED.

    A push dismisses it (state DISMISSED), and a withdrawal is CHANGES_REQUESTED.
    """
    decisive = [r for r in my_reviews if r.get("state") in ("APPROVED", "CHANGES_REQUESTED", "DISMISSED")]
    decisive.sort(key=lambda r: r.get("submitted_at") or "")
    return bool(decisive) and decisive[-1]["state"] == "APPROVED"


def approval_action(st: dict[str, Any], live: dict[str, Any]) -> str:
    """approve, withdraw or none. Approve only when the reviewed head is the live head, no blocking
    finding is open, CI passes and the branch merges cleanly; withdraw only for an open blocking
    finding. Medium and low findings never hold the merge."""
    open_ = any(blocking_open(f) for f in st.get("findings", []))
    approved = approved_now(live.get("my_reviews", []))
    ready = (not open_ and live.get("ci") == "pass" and live.get("mergeable") == "MERGEABLE"
             and st.get("head") == live.get("head") and not unread(st))
    blocked = (st.get("approve_blocked") or {}).get("head") == live.get("head")
    if ready and not approved and not blocked:
        return "approve"
    if open_ and approved:
        return "withdraw"
    return "none"


def unread(st: dict[str, Any]) -> int:
    """Files of a large PR that no part of its review has read yet at the reviewed head (sweep).
    A review of part of a PR is not a review of the PR: nothing is approved while any is left."""
    return int((st.get("sweep") or {}).get("left") or 0)


def ci_covers(base: str) -> bool:
    """Whether CI runs for a PR into this base (CI_BASES, `**` as in Actions' branch filters)."""
    return any(base == b or (b.endswith("/**") and base.startswith(b[:-2])) for b in CI_BASES)


def blocking_open(f: dict[str, Any]) -> bool:
    """An open finding that holds approval. A finding from before severities counts as high."""
    return f.get("status") == "open" and (f.get("severity") or "high") in BLOCKING


# A check that ended this way failed. A cancelled one has no result: it neither passes nor fails.
CI_BAD = frozenset(("FAILURE", "TIMED_OUT", "ACTION_REQUIRED", "STARTUP_FAILURE", "ERROR"))


def _ci_named(rollup: list[dict[str, Any]], ends: set[str] | frozenset[str]) -> list[str]:
    return sorted({c.get("name") or c.get("context") or "?" for c in rollup or []
                   if c.get("workflowName") != WORKFLOW_NAME and (c.get("conclusion") or c.get("state")) in ends})


def ci_failing(rollup: list[dict[str, Any]]) -> list[str]:
    """The names of the checks on the head that failed, except this workflow's own."""
    return _ci_named(rollup, CI_BAD)


def ci_cancelled(rollup: list[dict[str, Any]]) -> list[str]:
    """The names of the checks on the head that were cancelled, except this workflow's own."""
    return _ci_named(rollup, {"CANCELLED"})


def ci_context(rollup: list[dict[str, Any]]) -> dict[str, Any]:
    """CI on the head as the review round sees it: its status and the names of the failed and the
    cancelled checks (a check past its timeout is cancelled), so the round can explain each."""
    return {"status": ci_status(rollup), "failing": ci_failing(rollup), "cancelled": ci_cancelled(rollup)}


def ci_status(rollup: list[dict[str, Any]]) -> str:
    """pass, fail, pending, cancelled or none, over every check on the head except this workflow's own.

    cancelled: no check failed or is running, and one was cancelled or ran past its timeout (Actions
    reports both as cancelled). It is no pass, so nothing is approved on it, and no failure either."""
    good = {"SUCCESS", "NEUTRAL", "SKIPPED"}
    seen = False
    pending = False
    cancelled = False
    for c in rollup or []:
        if c.get("workflowName") == WORKFLOW_NAME:
            continue
        seen = True
        if c.get("__typename") == "StatusContext":
            s = c.get("state") or ""
            if s in ("FAILURE", "ERROR"):
                return "fail"
            if s != "SUCCESS":
                pending = True
            continue
        if c.get("status") != "COMPLETED":
            pending = True
            continue
        concl = c.get("conclusion") or ""
        if concl in CI_BAD:
            return "fail"
        if concl == "CANCELLED":
            cancelled = True
        elif concl not in good:
            pending = True
    if not seen:
        return "none"
    return "pending" if pending else "cancelled" if cancelled else "pass"


def approval_note(st: dict[str, Any], live: dict[str, Any], people: list[str] | None = None,
                  others: list[dict[str, Any]] | None = None) -> str:
    """One line for the review body: whether this round leaves the PR approved, and if not, every
    reason, from the same facts approval_action reads. Empty when the approval follows this post."""
    open_ = [f for f in st.get("findings", []) if blocking_open(f)]
    head = live.get("head") or ""
    if approved_now(live.get("my_reviews", [])) and not open_:
        return "**Approval:** my approval stands."
    if approval_action(st, live) == "approve":
        return ""
    links = {str(c.get("id")): c.get("url") or "" for c in others or []}
    why = []
    for f in open_:
        s = f"#{f['id']} {f.get('title') or ''}".rstrip()
        if f.get("ref"):
            s += f", raised by {mention(f.get('source') or '', people)}"
            if links.get(str(f["ref"])):
                s += f" ({links[str(f['ref'])]})"
        s += " is open"
        prs = (f.get("waits_on") or {}).get("prs") or []
        if prs:
            s += "; it clears when " + ", ".join(f"#{n}" for n in prs) + (" merges" if len(prs) == 1 else " merge")
        why.append(s)
    if st.get("head") and head and st["head"] != head:
        why.append(f"the PR moved to `{head[:7]}` after this review")
    if unread(st):
        why.append(f"{unread(st)} changed files are not reviewed yet; the next part of the review starts now")
    ci = live.get("ci")
    names = lambda key: ": " + ", ".join(f"`{n}`" for n in live[key]) if live.get(key) else ""
    if ci == "pending":
        why.append("CI on this commit is still running")
    elif ci == "fail":
        why.append("CI fails" + names("failing"))
    elif ci == "cancelled":
        why.append("CI was cancelled or timed out before it finished" + names("cancelled")
                   + ": re-run it, or look for a test that hangs")
    elif ci != "pass":
        why.append("no CI has reported on this commit")
    if live.get("mergeable") == "CONFLICTING":
        why.append(f"the branch conflicts with `{live.get('base') or 'its base'}`")
    elif live.get("mergeable") != "MERGEABLE":
        why.append("GitHub has not yet said whether the branch merges cleanly")
    blocked = st.get("approve_blocked") or {}
    if blocked.get("head") and blocked["head"] == head:
        why.append(f"the approval was refused ({blocked.get('reason')})")
    if not why:
        return ""
    return "**Approval:** not yet: " + "; ".join(why) + "."


def range_diff_identical(text: str) -> bool:
    """True when `git range-diff` pairs every commit as unchanged (`=`): a pure rebase."""
    pairs = [ln for ln in (text or "").splitlines() if re.match(r"^\s*(\d+|-):\s+\S+\s+[=!<>]\s", ln)]
    return bool(pairs) and all(re.match(r"^\s*\d+:\s+\S+\s+=\s", ln) for ln in pairs)


# ── Cross-vendor questions (qa-review) ───────────────────────────────────────────────────────

# A PR under this many lines gets no cross-vendor questions unless the request asks for them.
QA_MIN_LINES = 150
# Files that are generated or bulk data: large, with little to question.
QA_SKIP_RE = re.compile(r"(^|/)(testdata|vendor|node_modules)/|(^|/)golden|\.golden$|(^|/)go\.sum$|\.lock$"
                        r"|(^|/)package-lock\.json$|\.(csv|tsv|txt|jsonl|parquet|png|jpg|svg|pdf)$", re.IGNORECASE)
QA_ON_RE = re.compile(r"\b(everything|thorough|qa-review)\b", re.IGNORECASE)
QA_OFF_RE = re.compile(r"\b(critical only|deal-breakers only|(no|skip|without|(don['’]?t|do not)(\s+run)?)\s+qa-review)\b", re.IGNORECASE)


def review_lines(diff: str) -> int:
    """Added plus removed lines of a unified diff, outside generated and bulk-data files."""
    n, skip = 0, False
    for ln in diff.split("\n"):
        if ln.startswith("diff --git "):
            path = ln.split(" b/", 1)[-1]
            skip = bool(QA_SKIP_RE.search(path))
        elif skip or ln.startswith(("+++", "---")):
            continue
        elif ln.startswith(("+", "-")):
            n += 1
    return n


def reviewable_diff(diff: str) -> str:
    """The diff without generated and bulk-data files (QA_SKIP_RE), for the cross-vendor questions:
    their input is capped, and the cap should go to the code."""
    out, skip = [], False
    for ln in diff.split("\n"):
        if ln.startswith("diff --git "):
            skip = bool(QA_SKIP_RE.search(ln.split(" b/", 1)[-1]))
        if not skip:
            out.append(ln)
    return "\n".join(out)


# A PR with more reviewable lines than this (review_lines) is reviewed in parts of at most this
# many lines, one part per round, so each round reads all of what it reviews. The repository
# variable AUTO_REVIEW_PART_LINES overrides it.
PART_LINES = 10000


def diff_files(diff: str) -> list[tuple[str, int]]:
    """(path, changed lines) for each reviewable file of a diff, in path order (QA_SKIP_RE drops
    generated and bulk-data files, as in review_lines)."""
    out: dict[str, int] = {}
    path, skip = "", False
    for ln in diff.split("\n"):
        if ln.startswith("diff --git "):
            path = ln.split(" b/", 1)[-1]
            skip = bool(QA_SKIP_RE.search(path))
            if not skip:
                out.setdefault(path, 0)
        elif skip or ln.startswith(("+++", "---")):
            continue
        elif ln.startswith(("+", "-")):
            out[path] += 1
    return sorted(out.items())


def diff_for(diff: str, paths: set[str]) -> str:
    """The part of a diff that changes these paths."""
    out, keep = [], False
    for ln in diff.split("\n"):
        if ln.startswith("diff --git "):
            keep = ln.split(" b/", 1)[-1] in paths
        if keep:
            out.append(ln)
    return "\n".join(out)


def area(path: str) -> str:
    """The directory a file is grouped by: its first two directory levels, or "." at the top."""
    return "/".join(path.split("/")[:-1][:2]) or "."


def path_key(path: str) -> str:
    """A short, stable stand-in for a path, so the status comment can hold hundreds of them."""
    return hashlib.sha256(path.encode()).hexdigest()[:10]


def parts(files: list[tuple[str, int]], budget: int) -> list[list[str]]:
    """Split files (path order) into parts of at most `budget` changed lines. An area that fits a
    part is kept together; a larger one is split between its files. A file larger than the budget
    is a part of its own."""
    groups: list[list[tuple[str, int]]] = []
    for f in files:
        if groups and area(groups[-1][-1][0]) == area(f[0]):
            groups[-1].append(f)
        else:
            groups.append([f])
    out: list[list[str]] = []
    size = budget + 1  # the next file starts a new part
    for g in groups:
        if size + sum(n for _, n in g) > budget and sum(n for _, n in g) <= budget:
            size = budget + 1
        for path, n in g:
            # A file larger than the budget starts a part, and fills it.
            if size + n > budget:
                out.append([])
                size = 0
            out[-1].append(path)
            size += n
    return out


def common_dir(paths: list[str]) -> str:
    """The deepest directory every path is in, or "." for none."""
    split = [p.split("/")[:-1] for p in paths]
    common: list[str] = []
    for segs in zip(*split):
        if len(set(segs)) != 1:
            break
        common.append(segs[0])
    return "/".join(common) or "."


def label(paths: list[str]) -> str:
    """A part's name for people: the directory all its files share, or its first areas."""
    common = common_dir(paths)
    if common != ".":
        return common
    names = list(dict.fromkeys(area(p) for p in paths))
    return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")


def next_part(diff: str, done: list[str], budget: int = PART_LINES, in_parts: bool = False) -> dict[str, Any]:
    """Which part of a PR this round reviews. `done` holds the path_key of each file an earlier
    part read at the reviewed head (with any file changed since already removed); `in_parts` says
    the review is in parts and has files left.

    {"lines": reviewable lines, "parts": false} for a PR small enough for one round whose review
    is not already in parts. A review in parts stays in parts until every file is read, even when
    the PR shrinks to fit one round: the files no part has read are then the last part. Otherwise
    {"parts": true, "part": {"area", "paths", "lines"} or None when nothing is left to read,
    "done": the keys read once this part is posted, "left": files still unread after it,
    "areas": [{"area", "files"}] of those}."""
    files = diff_files(diff)
    lines = sum(n for _, n in files)
    seen = set(done)
    keys = {path_key(p) for p, _ in files}
    if lines <= budget and not in_parts:
        return {"lines": lines, "parts": False}
    todo = [f for f in files if path_key(f[0]) not in seen]
    plan = parts(todo, budget)
    part = plan[0] if plan else []
    after = [p for p, _ in todo if p not in set(part)]
    areas: dict[str, int] = {}
    for p in after:
        areas[area(p)] = areas.get(area(p), 0) + 1
    sizes = dict(files)
    return {"lines": lines, "parts": True,
            "part": {"area": label(part), "paths": part, "lines": sum(sizes[p] for p in part)} if part else None,
            "done": sorted((seen & keys) | {path_key(p) for p in part}), "left": len(after),
            "areas": [{"area": a, "files": n} for a, n in sorted(areas.items())]}


def qa_wanted(mode: str, new_code: bool, lines: int, requests: list[dict[str, Any]]) -> tuple[bool, str]:
    """Whether this round asks the cross-vendor questions, and why. They run on a first review and
    on a re-check of new commits (never on a round that only answers comments), over the whole PR,
    when it has QA_MIN_LINES or more. The latest request that says so overrides the size: "everything",
    "thorough" or "qa-review" turn them on; "critical only" or "no qa-review" turn them off."""
    if mode not in ("start", "step") or (mode == "step" and not new_code):
        return False, "no new code"
    for r in reversed(requests or []):
        body = r.get("body") or ""
        if QA_OFF_RE.search(body):
            return False, "turned off by the request"
        if QA_ON_RE.search(body):
            return True, "asked for by the request"
    if lines < QA_MIN_LINES:
        return False, f"{lines} changed lines, under {QA_MIN_LINES}"
    return True, f"{lines} changed lines"


# ── The agent's result ───────────────────────────────────────────────────────────────────────


MENTION_ANY_RE = re.compile(r"(?<![\w`/.@-])@([A-Za-z0-9](?:[A-Za-z0-9-]{0,38})(?:\[bot\])?)(/[\w.-]*)?(?![\w-])")
CODE_RE = re.compile(r"(```.*?```|`[^`\n]*`)", re.DOTALL)


def clean_text(text: Any, limit: int, people: set[str] | frozenset[str] = frozenset()) -> str:
    """Agent text made safe to post: secrets redacted, no HTML comments (so it cannot forge a
    marker), no lines about the loop's own inputs, checkout paths made relative, capped.

    `@login` stays a mention (and notifies) only for a login in `people`, the people on this PR;
    any other, and `@claude`, which would start another run, is shown as `login` and notifies no one.
    Code is left as written, except that `@claude` is removed everywhere."""
    s = scrub(str(text or ""))
    # Code is left as written: GitHub notifies no one from code, and `@property` is not a mention.
    s = "".join(p if i % 2 else MENTION_ANY_RE.sub(
        lambda m: f"`{m.group(0)}`" if m.group(2) is not None  # a team (@org/team) or a package
        else m.group(0) if m.group(1).lower() in people and m.group(1).lower() != "claude"
        else f"`{m.group(1)}`", p) for i, p in enumerate(CODE_RE.split(s)))
    s = re.sub(r"@(?=claude)", "", s, flags=re.IGNORECASE)  # even in code: claude.yml matches the text
    s = s.replace("<!--", "&lt;!--").replace("-->", "--&gt;")
    s = CHECKOUT_RE.sub("", s)
    s = "\n".join(ln for ln in s.split("\n") if not INTERNAL_RE.search(ln))
    if len(s) > limit:
        s = s[: limit - 20] + "\n\n…(truncated)"
    return s


def mention(login: str, people: list[str] | None = None) -> str:
    """`@login` for a person (one of `people`, when given); a bot, or anyone else, as `login`, so it
    notifies no one and `@claude[bot]` cannot start another run."""
    ok = bool(login) and not login.endswith("[bot]") and login.lower() != "claude" and (
        people is None or login.lower() in {p.lower() for p in people})
    return f"@{login}" if ok else f"`{login}`"


def pr_people(plan: dict[str, Any]) -> list[str]:
    """Who the loop may mention: the PR's author, its requesters, and the people whose comments it
    was shown. Bots are left out."""
    names = [plan.get("author") or ""] + list(plan.get("requesters") or [])
    names += [(c.get("author") or {}).get("login") or "" for c in (plan.get("others") or []) + (plan.get("new_comments") or [])]
    return sorted({n for n in names if n and not n.endswith("[bot]")})


WAIT_PATH_RE = re.compile(r"^(?!/)(?!.*(^|/)\.\.(/|$))[\w./@+-]{1,300}$")


def check_waits(fid: int, w: Any) -> dict[str, list] | None:
    """A finding's `waits_on`: what must be on the base before it can be fixed, as `prs` (numbers
    of PRs in this repository that must merge) and `paths` (files that must exist on the base).
    None when the finding waits for nothing. Raises ValueError on any other shape."""
    if w in (None, {}, []):
        return None
    if not isinstance(w, dict) or set(w) - {"prs", "paths"}:
        raise ValueError(f"finding #{fid} has waits_on {w!r}"[:200])
    prs, paths = w.get("prs") or [], w.get("paths") or []
    if (not isinstance(prs, list) or len(prs) > 10
            or any(not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in prs)):
        raise ValueError(f"finding #{fid} waits on PRs {prs!r}"[:200])
    if (not isinstance(paths, list) or len(paths) > 20
            or any(not isinstance(p, str) or not WAIT_PATH_RE.match(p) for p in paths)):
        raise ValueError(f"finding #{fid} waits on paths {paths!r}"[:200])
    return {"prs": sorted(set(prs)), "paths": sorted(set(paths))} if prs or paths else None


def waiting(st: dict[str, Any]) -> list[dict[str, Any]]:
    """The open blocking findings that wait for a change on the base."""
    return [f for f in st.get("findings", []) if blocking_open(f) and f.get("waits_on")]


def text_key(title: str | None, body: str | None) -> str:
    """A short digest of the PR's title and body, so the state can tell when they change."""
    return hashlib.sha256(f"{title or ''}\0{body or ''}".encode()).hexdigest()[:16]


def wait_key(f: dict[str, Any]) -> str:
    """One arrival: the finding and what it waited for."""
    return f"{f['id']}:" + json.dumps(f.get("waits_on"), sort_keys=True)


def validate_result(st: dict[str, Any], result: Any, reply_ids: list[str],
                    ref_ids: list[str] | None = None, people: list[str] | None = None) -> dict[str, Any]:
    """The agent's result.json, checked against the state it was given. Raises ValueError.

    Every earlier finding must still be there with its id; new findings take ids above the
    highest earlier one and need a body; a status change needs a note; replies go only to
    comments the agent was shown (reply_ids, or another reviewer's in ref_ids). A new finding
    that records another reviewer's point names that comment in `ref` (one of ref_ids); it is
    tracked for approval and never posted. An earlier finding keeps its `ref`. Posted text may
    mention only `people` (see clean_text).
    """
    refs = {str(i) for i in (ref_ids or [])}
    who = {p.lower() for p in (people or []) if p}
    if not isinstance(result, dict):
        raise ValueError("result is not a JSON object")
    old = {f["id"]: f for f in st.get("findings", [])}
    top = max(old, default=0)
    findings = result.get("findings")
    if not isinstance(findings, list):
        raise ValueError("findings is not a list")
    seen: set[int] = set()
    out = []
    for f in findings:
        if not isinstance(f, dict) or not isinstance(f.get("id"), int) or isinstance(f.get("id"), bool):
            raise ValueError(f"finding without an integer id: {f!r}"[:200])
        fid = f["id"]
        if fid in seen:
            raise ValueError(f"finding #{fid} appears twice")
        seen.add(fid)
        status = f.get("status")
        if status not in STATUSES:
            raise ValueError(f"finding #{fid} has status {status!r}")
        prev = old.get(fid)
        severity = f.get("severity") or (prev or {}).get("severity") or ("high" if prev else None)
        if severity not in SEVERITIES:
            raise ValueError(f"finding #{fid} has severity {severity!r}")
        line = f.get("line")
        if line is not None and (not isinstance(line, int) or isinstance(line, bool) or line < 1):
            raise ValueError(f"finding #{fid} has line {line!r}")
        if prev is None and fid <= top:
            raise ValueError(f"finding #{fid} is new but not numbered above #{top}")
        note = clean_text(f.get("note"), MAX_NOTE, who)
        if prev is not None and prev.get("status") != status and not note.strip():
            raise ValueError(f"finding #{fid} changed status without a note")
        # A re-rating can clear a blocker as surely as a status change, so it carries the same
        # obligation: a note with the evidence, which post.py posts where the finding is.
        rerated = prev is not None and severity != (prev.get("severity") or "high")
        if rerated and not note.strip():
            raise ValueError(f"finding #{fid} changed severity without a note")
        body = clean_text(f.get("body"), MAX_BODY, who)
        if prev is None and not body.strip():
            raise ValueError(f"new finding #{fid} has no body")
        ref = f.get("ref")
        if prev is not None:
            if ref is not None and str(ref) != str(prev.get("ref")):
                raise ValueError(f"finding #{fid} is re-pointed at another comment: {ref!r}"[:200])
        elif ref is not None and str(ref) not in refs:
            raise ValueError(f"finding #{fid} confirms a comment the agent was not shown: {ref!r}"[:200])
        waits = check_waits(fid, f.get("waits_on", (prev or {}).get("waits_on")))
        title = clean_text(f.get("title") or (prev or {}).get("title"), MAX_TITLE).replace("\n", " ")
        if not title.strip():
            raise ValueError(f"finding #{fid} has no title")
        out.append({"id": fid, "status": status, "severity": severity, "title": title,
                    "path": clean_text(f.get("path") or (prev or {}).get("path") or "", 300),
                    "line": line if line is not None else (None if prev is None else prev.get("line")),
                    "source": clean_text(f.get("source") or (prev or {}).get("source") or "review", 80),
                    "thread": (prev or {}).get("thread"), "note": note,
                    "was": (prev.get("severity") or "high") if rerated else None,
                    "ref": (prev or {}).get("ref") if prev else (str(ref) if ref is not None else None),
                    "waits_on": waits, "body": body if prev is None else "", "new": prev is None})
    missing = sorted(set(old) - seen)
    if missing:
        raise ValueError(f"earlier findings missing from the result: {missing}")
    replies = result.get("replies") or []
    if not isinstance(replies, list):
        raise ValueError("replies is not a list")
    allowed = {str(i) for i in reply_ids} | refs
    clean_replies = []
    for r in replies:
        if not isinstance(r, dict) or str(r.get("to")) not in allowed:
            raise ValueError(f"reply to a comment the agent was not shown: {r!r}"[:200])
        body = clean_text(r.get("body"), MAX_BODY, who)
        if body.strip():
            clean_replies.append({"to": str(r["to"]), "body": body})
    out.sort(key=lambda f: f["id"])
    return {"summary": clean_text(result.get("summary"), MAX_SUMMARY, who), "findings": out, "replies": clean_replies}


# ── The status comment ───────────────────────────────────────────────────────────────────────


def render_status(st: dict[str, Any], live: dict[str, Any]) -> str:
    """The status comment: what is followed, where it stands, the findings, and the marker."""
    lines = ["## Auto-review", ""]
    if st.get("refused"):
        lines.append(f"Not running: {st['refused']}")
    elif not st.get("active"):
        by = st.get("stopped_by")
        lines.append(f"Stopped by `{by}`. Comment `/auto-review` to start again." if by else "No longer following this PR.")
    else:
        head = (st.get("head") or "")[:7] or "none"
        tree = (st.get("tree") or "")[:12]
        approved = "yes" if approved_now(live.get("my_reviews", [])) else "no"
        merge = {"MERGEABLE": "ok", "CONFLICTING": "conflict"}.get(live.get("mergeable") or "", "unknown")
        req = ", ".join(f"`{r}`" for r in st.get("requesters", [])) or "none"
        lines.append(f"Following this PR until it is merged or closed. Requested by {req}.")
        if st.get("author_override"):
            lines.append("")
            lines.append(f"The author does not hold write access; `{st['author_override']}` overrode that restriction.")
        lines.append("")
        lines.append(f"Reviewed `{head}`" + (f" (tree `{tree}`)" if tree else "")
                     + f" · approved: {approved} · CI: {live.get('ci') or 'unknown'} · merge: {merge}")
        if live.get("mergeable") not in ("MERGEABLE", "CONFLICTING") and approval_action(
                st, live | {"mergeable": "MERGEABLE"}) == "approve":
            lines += ["", "Ready to approve once GitHub reports whether the branch merges cleanly; "
                          "the next run checks again."]
        if st.get("base") and not ci_covers(st["base"]):
            lines += ["", f"CI does not run for PRs into `{st['base']}`, so a new commit is reviewed "
                          "at the next comment on this PR."]
        if unread(st):
            areas = ", ".join(f"`{a['area']}` ({a['files']})" for a in (st.get("sweep") or {}).get("areas") or [])
            lines += ["", f"This PR is reviewed in parts: {unread(st)} changed files are not reviewed yet"
                          + (f" ({areas})" if areas else "") + "."]
        blocked = st.get("approve_blocked") or {}
        if blocked.get("head") and blocked["head"] == st.get("head"):
            lines += ["", f"Ready to approve, but this workflow could not approve: {blocked.get('reason')}. "
                          "A maintainer can approve."]
    findings = st.get("findings", [])
    if findings:
        lines += ["", CHECK_FIRST]
        lines += ["", "| # | Status | Severity | Where | Finding |", "|---|---|---|---|---|"]
        for f in findings:
            where = f"`{f['path']}:{f['line']}`" if f.get("path") and f.get("line") else (
                f"`{f['path']}`" if f.get("path") else "")
            title = f["title"].replace("|", "\\|")
            src = "" if f.get("source") in (None, "", "review") else f" (from `{f['source']}`)"
            lines.append(f"| {f['id']} | {f['status']} | {f.get('severity') or 'high'} | {where} | {title}{src} |")
    if st.get("paused"):
        lines += ["", f"Paused after {st.get('rounds')} review rounds. Comment `/auto-review` to continue."]
    sup = st.get("superseded") or {}
    if sup.get("by") and sup.get("posted"):
        lines += ["", f"The last review is of `{sup['reviewed'][:7]}`: the PR moved to `{sup['by'][:7]}` while it "
                      "ran. The change since is reviewed once CI on the new head finishes."]
    elif sup.get("by"):
        lines += ["", f"A review of `{sup['reviewed'][:7]}` was not posted: the PR moved to `{sup['by'][:7]}`, "
                      "which is reviewed once CI on it finishes."]
    if st.get("last_error"):
        lines += ["", f"The last review did not complete: {st['last_error']}. It runs again on the next change."]
    if st.get("run"):
        lines += ["", f"[Last run]({st['run']})"]
    lines += ["", encode_marker(st)]
    return "\n".join(lines)


# ── CLI (for tests) ──────────────────────────────────────────────────────────────────────────


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    cmd = argv[1]
    data = json.load(sys.stdin)
    try:
        if cmd == "decide":
            out: Any = decide(data)
        elif cmd == "approval":
            out = {"action": approval_action(data["state"], data["live"])}
        elif cmd == "validate":
            out = validate_result(data["state"], data["result"], data.get("reply_ids", []), data.get("ref_ids", []),
                                  data.get("people", []))
        elif cmd == "qa":
            lines = review_lines(data.get("diff", ""))
            on, why = qa_wanted(data["mode"], data.get("new_code", False), lines, data.get("requests", []))
            out = {"qa": on, "reason": why, "lines": lines, "diff": reviewable_diff(data.get("diff", ""))}
        elif cmd == "part":
            out = next_part(data["diff"], data.get("done") or [], int(data.get("budget") or PART_LINES),
                            bool(data.get("in_parts")))
        elif cmd == "ci":
            out = {"ci": ci_status(data)}
        elif cmd == "cicontext":
            out = ci_context(data)
        elif cmd == "rangediff":
            out = {"identical": range_diff_identical(data["text"])}
        elif cmd == "render":
            out = {"body": render_status(data["state"], data["live"])}
        elif cmd == "marker":
            out = decode_marker(data["body"])
        else:
            print(f"unknown command {cmd!r}", file=sys.stderr)
            return 2
    except ValueError as e:
        print(f"invalid: {e}", file=sys.stderr)
        return 1
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
