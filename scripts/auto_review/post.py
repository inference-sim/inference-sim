#!/usr/bin/env python3
"""The trusted half of an /auto-review round: post what the agent found, keep the status comment,
and decide on approval.

    python3 scripts/auto_review/post.py --repo <o/n> --pr <N> --ar <dir> --run-url <url>
        [--reviewed-head <sha> --reviewed-tree <tree> --review-outcome <result> --rebase-only <bool>]
        [--dispatch-ref <branch>]

The agent never posts, labels or approves: this script does, as github-actions[bot], from
<dir>/plan.json (triage) and <dir>/result.json (the agent). It checks the result against the
state the agent was given (state.validate_result) and strips anything that could forge a marker.
Approval follows from the findings, CI and the merge state alone (state.approval_action), never
from the agent's prose. A large PR is reviewed in parts (prepare.py's record, <dir>/part-record.json):
each posted part is recorded in `sweep`, the next part is dispatched at once, nothing is approved
while a file is unread, and a review of the whole PR counts as one round toward the limit. Every
failure fails the job (R1) and is recorded in the status comment, unless the status comment may
have changed since triage read it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import Any

import ghio
import state


class Poster:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.repo, self.pr = a.repo, a.pr
        with open(os.path.join(a.ar, "plan.json")) as f:
            self.plan = json.load(f)
        self.st: dict[str, Any] = self.plan["state"]
        self.cid = self.plan.get("status_comment_id")
        # Set once the status comment is known to be as triage read it; nothing is written before.
        self.checked = False

    # ── GitHub writes ──

    def _body_file(self, text: str) -> str:
        fd, path = tempfile.mkstemp(suffix=".md")
        with os.fdopen(fd, "w") as f:
            f.write(tagged(text))
        return path

    def comment(self, text: str) -> None:
        ghio.run(["gh", "pr", "comment", str(self.pr), "--repo", self.repo, "--body-file", self._body_file(text)])

    def reply_inline(self, comment_id: str | int, text: str) -> None:
        ghio.run(["gh", "api", "-X", "POST", f"repos/{self.repo}/pulls/{self.pr}/comments/{comment_id}/replies",
                  "-F", f"body=@{self._body_file(text)}"])

    def save_status(self, lv: dict[str, Any]) -> None:
        self.st["run"] = self.a.run_url
        path = self._body_file(state.render_status(self.st, lv))
        if self.cid:
            ghio.run(["gh", "api", "-X", "PATCH", f"repos/{self.repo}/issues/comments/{self.cid}", "-F", f"body=@{path}"])
        else:
            out = ghio.run(["gh", "api", "-X", "POST", f"repos/{self.repo}/issues/{self.pr}/comments",
                            "-F", f"body=@{path}"]).stdout
            self.cid = json.loads(out)["id"]

    def label(self, add: bool) -> None:
        try:
            if add:
                ghio.run(["gh", "label", "create", state.LABEL, "--repo", self.repo, "--force",
                          "--color", "0e8a16", "--description", "Followed by the /auto-review loop"])
            ghio.run(["gh", "pr", "edit", str(self.pr), "--repo", self.repo,
                      "--add-label" if add else "--remove-label", state.LABEL])
        except ghio.GhError as e:
            # Triage decides from the status comment, so a missing label loses no state; it is how
            # the find-pr job finds a PR from a fork after CI, so every later run adds it again.
            print(f"::warning::could not {'add' if add else 'remove'} the {state.LABEL} label: {e}")

    # ── The modes ──

    def run(self) -> int:
        mode = self.plan["mode"]
        if mode in ("start", "step") and self.a.review_outcome == "cancelled":
            # A newer run's review replaced this one (the review job's concurrency group), or it ran
            # past its time limit; either way the next run reviews again.
            return self.superseded("the review was cancelled")
        # Post jobs run one at a time per PR, but triage does not wait for them: another run's post
        # may have written the status comment since this run's triage read it. Saving this run's copy
        # would erase what that post recorded, so this run writes nothing.
        if ghio.status_comment(self.repo, self.pr)[2] != (self.plan.get("status_digest") or ""):
            return self.superseded("the status comment changed since triage read it")
        self.checked = True
        self.st["requesters"] = self.plan["requesters"]
        self.st["handled_up_to"] = self.plan["handled_up_to"]
        self.st["base"] = self.plan.get("base") or ""
        if mode == "refuse":
            gate = self.plan.get("author_gate")
            self.st["active"] = False
            self.st["refused"] = ("the PR's author does not hold write access, so no agent reads it (#1813). "
                                  "A maintainer who takes responsibility for it can comment "
                                  "`@claude /auto-review override author restriction`."
                                  if gate == "blocked" else
                                  "the PR author's write access could not be checked. Ask again to retry.")
            self.save_status(ghio.live(self.repo, self.pr))
            return 0
        if mode == "stop":
            self.st["active"] = False
            self.st["stopped_by"] = self.plan.get("stopped_by") or ""
            self.save_status(ghio.live(self.repo, self.pr))
            self.label(False)
            return 0
        if mode == "ack":
            new = ", ".join(f"`{x}`" for x in self.plan["new_requesters"])
            self.comment("Already following this PR; see the Auto-review status comment."
                         + (f" Added {new} to the requesters." if new else ""))
            return self.finish()
        if mode == "check":
            return self.finish()
        if mode == "pause":
            self.st["paused"] = True
            self.comment(f"Paused after {self.st.get('rounds')} review rounds. "
                         "Comment `/auto-review` to continue.")
            # A review that arrived at the limit is unread: hold the approval until someone resumes.
            return self.finish(approve=not self.plan.get("new_comments"))
        if mode not in ("start", "step"):
            return 0
        if mode == "start":
            self.st.update({"active": True, "refused": "", "rounds": 0, "paused": False, "superseded": None,
                            "stopped_by": "", "author_override": self.plan.get("author_override") or "",
                            "sweep": None})
        self.label(True)
        if self.plan.get("resume"):
            self.st.update({"paused": False, "rounds": 0})
        if self.a.rebase_only == "true":
            self.st.update({"head": self.a.reviewed_head, "tree": self.a.reviewed_tree, "last_error": "",
                            "seen": self.plan.get("seen")})
            print("rebase only: the PR's own changes are unchanged; no re-review")
            # The files the parts read are unchanged too; the parts left still need a round.
            return self.finish_and_continue()
        if self.a.review_outcome != "success":
            return self.fail(f"the review job ended `{self.a.review_outcome or 'unknown'}`")
        try:
            with open(os.path.join(self.a.ar, "result.json")) as f:
                raw = json.load(f)
            ids = [str(c["id"]) for c in self.plan["new_comments"]]
            refs = [str(c["id"]) for c in self.plan.get("others", [])]
            people = state.pr_people(self.plan)
            clean = state.validate_result(self.st, raw, ids, refs, people)
        except FileNotFoundError:
            return self.fail("the review wrote no result")
        except (ValueError, json.JSONDecodeError) as e:
            return self.fail(f"the review result was invalid ({str(e)[:200]})")
        now = ghio.pr_view(self.repo, self.pr)["headRefOid"]
        if now != self.a.reviewed_head:
            # The PR moved while the agent worked: findings at old lines would mislead. The run for
            # `now` may already have read the status comment, so this run leaves it to that run.
            return self.superseded(f"reviewed {self.a.reviewed_head[:7]}, head is now {now[:7]}")
        try:
            with open(os.path.join(self.a.ar, "part-record.json")) as f:
                part = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            # Without it, which files were read is unknown: approving could pass unread code.
            return self.fail("the review left no record of which part of the PR it read")
        sweep = ({"head": self.a.reviewed_head, "done": part.get("done") or [],
                  "left": int(part.get("left") or 0), "areas": part.get("areas") or []}
                 if part.get("parts") else None)
        self.publish(clean, sweep)
        # Recorded only once the round has posted: a failed post (fail() saves the state) must not
        # count as a round, mark a part as read, or use up an arrival.
        # Only a round that posts counts toward the limit, and a PR reviewed in parts counts once,
        # when its last part posts.
        if not state.unread({"sweep": sweep}):
            self.st["rounds"] = int(self.st.get("rounds") or 0) + 1
        # The arrivals this round has seen: each wakes the agent once.
        self.st["waits_seen"] = list(self.plan.get("waits_keys") or [])
        self.st.update({"active": True, "head": self.a.reviewed_head, "tree": self.a.reviewed_tree,
                        "last_error": "", "superseded": None, "seen": self.plan.get("seen"), "sweep": sweep})
        return self.finish_and_continue()

    def finish_and_continue(self) -> int:
        """finish(), then start the round that reviews the next part, if any is unread. A dispatch
        with GITHUB_TOKEN starts a workflow; wait_ci keeps a new head waiting for CI, as an
        event-driven run does. A failed dispatch is recorded in the status comment and fails the
        job (R1); the next event on the PR then starts that round (state.decide)."""
        rc = self.finish()
        if rc != 0 or not state.unread(self.st):
            return rc
        try:
            ghio.run(["gh", "workflow", "run", "auto-review.yml", "--repo", self.repo,
                      "--ref", self.a.dispatch_ref, "-f", f"pr={self.pr}", "-f", "wait_ci=true"])
            print(f"dispatched the next part: {state.unread(self.st)} files left")
            return 0
        except ghio.GhError as e:
            reason = f"the next part of the review could not be started ({str(e)[:200]})"
            print(f"::error::auto-review: {reason}")
            self.st["last_error"] = reason
            try:
                self.save_status(ghio.live(self.repo, self.pr))
            except ghio.GhError as e2:
                print(f"::error::could not record the failure in the status comment: {e2}")
            return 1

    def publish(self, clean: dict[str, Any], sweep: dict[str, Any] | None = None) -> None:
        old = {f["id"]: f for f in self.st.get("findings", [])}
        # A point another reviewer made is tracked for approval but never posted: no agreement,
        # no restating. Only a reply that disputes it (in replies) is posted.
        new = [f for f in clean["findings"] if f["new"] and not f.get("ref")]
        # A point another reviewer made that now holds approval: not restated, but the review says
        # that it holds approval and whose it is (approval_note), so the author is not left guessing.
        confirmed = [f for f in clean["findings"] if f["new"] and f.get("ref") and state.blocking_open(f)]
        inline = [f for f in new if f["path"] and f["line"]]
        body = clean["summary"].strip()
        if new or (body and self.plan["mode"] == "start"):
            body = (body + "\n\n" + state.CHECK_FIRST).strip()
        body_only = [f for f in new if f not in inline]
        if body_only:
            body += "\n\n" + "\n\n".join(heading(f) for f in body_only)
        threads: dict[int, int] = {}
        if body.strip() or inline or confirmed:
            # Every posted review ends with where approval stands and why, from the facts finish()
            # approves on; the agent's summary never states it.
            lv = ghio.live(self.repo, self.pr)
            note = state.approval_note({"findings": clean["findings"], "head": self.a.reviewed_head,
                                        "approve_blocked": self.st.get("approve_blocked"),
                                        "sweep": sweep},
                                       lv, state.pr_people(self.plan), self.plan.get("others"))
            if note:
                body = (body + "\n\n" + note).strip()
            threads = self.post_review(body, inline)
        shown = {str(c["id"]): c for c in self.plan["new_comments"]}
        others = {str(c["id"]): c for c in self.plan.get("others", [])}
        elsewhere = []
        # A changed status or severity is said where the finding is: in its thread, or in the
        # conversation when it has none.
        for f in clean["findings"]:
            prev = old.get(f["id"])
            if prev and not f.get("ref") and (prev.get("status") != f["status"] or f.get("was")):
                if f.get("thread"):
                    self.reply_inline(f["thread"], change_text(f, self.a.reviewed_head))
                else:
                    elsewhere.append(f"**#{f['id']} {f['title']}**: {change_text(f, self.a.reviewed_head)}")
        for r in clean["replies"]:
            c = shown.get(r["to"]) or others[r["to"]]
            if c.get("source") == "inline":
                self.reply_inline(r["to"], r["body"])
            else:
                who = (c.get("author") or {}).get("login") or "someone"
                elsewhere.append(f"**Re: {state.mention(who)}'s comment** ({c.get('url') or ''})\n\n{r['body']}")
        if elsewhere:
            self.comment("\n\n---\n\n".join(elsewhere))
        self.st["findings"] = [
            {k: f.get(k) for k in ("id", "status", "severity", "title", "path", "line", "source", "note", "ref",
                                   "waits_on")}
            | {"thread": threads.get(f["id"], f.get("thread"))}
            for f in clean["findings"]]

    def post_review(self, body: str, inline: list[dict[str, Any]]) -> dict[int, int]:
        """One COMMENT review; inline findings on their lines. Returns finding id -> thread id."""
        payload = {"commit_id": self.a.reviewed_head, "event": "COMMENT", "body": tagged(body or "(see inline)"),
                   "comments": [{"path": f["path"], "line": f["line"], "side": "RIGHT", "body": tagged(heading(f))}
                                for f in inline]}
        try:
            out = ghio.run(["gh", "api", "-X", "POST", f"repos/{self.repo}/pulls/{self.pr}/reviews",
                            "--input", "-"], stdin=json.dumps(payload)).stdout
        except ghio.GhError as e:
            if "422" not in str(e) or not inline:
                raise
            # A line outside the diff: post every finding in the body instead.
            print(f"::warning::inline comments refused ({str(e)[:200]}); posting the findings in the body")
            payload["body"] = tagged((body + "\n\n" + "\n\n".join(heading(f) for f in inline)).strip())
            payload["comments"] = []
            ghio.run(["gh", "api", "-X", "POST", f"repos/{self.repo}/pulls/{self.pr}/reviews", "--input", "-"],
                     stdin=json.dumps(payload))
            return {}
        review_id = json.loads(out)["id"]
        threads = {}
        for c in ghio.paginate(f"repos/{self.repo}/pulls/{self.pr}/reviews/{review_id}/comments"):
            for f in inline:
                if (c.get("body") or "").startswith(f"**{f['id']}. "):
                    threads[f["id"]] = c["id"]
        return threads

    def finish(self, approve: bool = True) -> int:
        """Approve (unless `approve` is false), withdraw or leave as is; then save the status comment."""
        lv = ghio.live(self.repo, self.pr)
        # approval_action approves only when the reviewed head is the live head.
        action = state.approval_action(self.st, lv)
        if action == "approve" and not approve:
            action = "none"
        if self.st.get("approve_blocked") and self.st["approve_blocked"].get("head") != lv["head"]:
            self.st["approve_blocked"] = None
        if action == "approve":
            text = f"Checked `{lv['head'][:7]}`; approving. No blocking finding is open, CI is green and the branch merges cleanly."
            try:
                # Bound to the reviewed commit: if the PR moved since, the approval lands on the old
                # commit, which GitHub then treats as stale, never on code nobody reviewed.
                ghio.run(["gh", "api", "-X", "POST", f"repos/{self.repo}/pulls/{self.pr}/reviews",
                          "-f", f"commit_id={self.st['head']}", "-f", "event=APPROVE",
                          "-F", f"body=@{self._body_file(text)}"])
            except ghio.GhError as e:
                print(f"::warning::could not approve: {e}")
                self.st["approve_blocked"] = {"head": lv["head"], "reason": short_reason(str(e))}
        elif action == "withdraw":
            open_ = [f for f in self.st["findings"] if state.blocking_open(f)]
            text = "Withdrawing my approval: " + "; ".join(
                f"#{f['id']} {f['title']}" + (f" (`{f['path']}:{f['line']}`)" if f.get("line") else "")
                + (f", raised by {state.mention(f['source'], state.pr_people(self.plan))}" if f.get("ref") else "")
                for f in open_) + " is open. I'll re-check on the next push."
            ghio.run(["gh", "pr", "review", str(self.pr), "--repo", self.repo, "--request-changes",
                      "--body-file", self._body_file(text)])
        if action != "none":
            lv["my_reviews"] = ghio.my_reviews(self.repo, self.pr)
        self.save_status(lv)
        print(f"post: #{self.pr} {self.plan['mode']}, approval: {action}")
        return 0

    def superseded(self, why: str) -> int:
        """Write nothing and leave the round to the next run, which rebuilds it from the PR."""
        print(f"superseded: {why}; not posting")
        return 0

    def fail(self, reason: str) -> int:
        print(f"::error::auto-review: {reason}")
        if not self.checked:
            # The status comment may be newer than this run's copy: leave it as it is.
            return 1
        self.st["last_error"] = reason
        # Keep the old head and comment mark, so the next change runs this round again.
        self.st["handled_up_to"] = self.plan["state"].get("handled_up_to", "")
        try:
            self.save_status(ghio.live(self.repo, self.pr))
        except ghio.GhError as e:
            print(f"::error::could not record the failure in the status comment: {e}")
        return 1


def heading(f: dict[str, Any]) -> str:
    """A new finding's text, starting with its number so the thread reads on its own. A finding
    that does not block approval says so on its first line."""
    body = (f.get("body") or "").strip()
    if not body.startswith(f"**{f['id']}. "):
        body = f"**{f['id']}. {f['title']}**\n\n{body}"
    if (f.get("severity") or "high") not in state.BLOCKING:
        first, _, rest = body.partition("\n")
        body = f"{first} ({f['severity']}, non-blocking)\n{rest}"
    return body


def tagged(text: str) -> str:
    """Every body this loop posts carries state.POST_TAG, so later runs skip it as their own."""
    return text if state.POST_TAG in text else f"{text.rstrip()}\n\n{state.POST_TAG}"


def change_text(f: dict[str, Any], head: str) -> str:
    note = f.get("note") or ""
    if f["status"] == "fixed":
        text = f"Fixed in `{head[:7]}`"
    elif f["status"] == "dropped":
        text = f"Dropping #{f['id']}"
    else:
        text = f"Still open at `{head[:7]}`"
    if f.get("was"):
        blocks = "blocking" if f["severity"] in state.BLOCKING else "non-blocking"
        text += f", re-rated from {f['was']} to {f['severity']} ({blocks})"
    return f"{text}: {note}"


def short_reason(err: str) -> str:
    if "not permitted to approve" in err or "approve pull requests" in err:
        return "the repository does not let GitHub Actions approve pull requests"
    return err.split(":")[-1].strip()[:150] or "unknown error"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--pr", type=int, required=True)
    ap.add_argument("--ar", required=True)
    ap.add_argument("--run-url", required=True)
    ap.add_argument("--reviewed-head", default="")
    ap.add_argument("--reviewed-tree", default="")
    ap.add_argument("--review-outcome", default="")
    ap.add_argument("--rebase-only", default="false")
    ap.add_argument("--dispatch-ref", default="main", help="the branch the next part's run uses")
    p = Poster(ap.parse_args())
    try:
        return p.run()
    except ghio.GhError as e:
        return p.fail(f"posting failed ({str(e)[:200]})")


if __name__ == "__main__":
    sys.exit(main())
