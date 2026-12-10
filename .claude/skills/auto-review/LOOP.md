# auto-review — the loop's contract

How a round is fed and what it writes. How to review is in `SKILL.md`, beside this file.

## Who does what

A maintainer comments `/auto-review` on a pull request. An external reviewing agent follows the PR until it is merged or closed, and runs a round each time something changes:

1. `scripts/auto_review/triage.py --repo <o/n> --pr <N> --out <dir>` decides whether a round runs (`plan.json`, `mode`) and writes the inputs below.
2. `scripts/auto_review/prepare.py --ar <dir> --base <base> --part-out <record> --part-lines <n>` writes the diffs and, for a large PR, this round's part. `--part-out` goes outside `<dir>`.
3. The reviewer runs `SKILL.md` on `<dir>` and writes `result.json`.
4. `scripts/auto_review/post.py --repo <o/n> --pr <N> --ar <dir> --run-url <url> --reviewed-head <sha> --reviewed-tree <tree> --review-outcome success` checks the result, posts it, keeps the status comment and decides approval.

**The reviewer never posts, pushes, labels or approves.** `post.py` does, as the account `AUTO_REVIEW_BOT` names (default `github-actions[bot]`). The reviewer should run none of the PR's code, and only the harness can enforce that; nothing in this repository tests it.

Nothing starts the next part of a large PR from here: the next `triage.py` finds a part unread and runs it. Environment: `AUTO_REVIEW_BOT`, `AUTO_REVIEW_MAX_ROUNDS` (default 10), `PART_LINES` (passed as `--part-lines`, default 10,000).

## Inputs

The prompt names a directory, `$AR`. It holds:

| File | What it is |
|---|---|
| `context.json` | The round: `mode` (`start` or `step`), the PR (number, title, author, base, head), `state` (the findings so far, the last reviewed head, `last_error`: why the last result was refused, if it was; don't repeat it, and `deferred`: the new findings and summary of a round that posted nothing because the PR moved while it ran), `new_comments` (what arrived since the last round that needs you: a reply in a finding's thread, a mention of `@claude`, the author's comment once there are findings, a request that sets the depth, or another review; from people with write access and other bots only), `requesters`, `requests` (the text of every `/auto-review` request, oldest first), `ci` (CI on the head as it stands when the round starts, which may still be running: `status`, the names of `failing` and `cancelled` checks; a check past its timeout is cancelled), in `step` `edited` (`base` and/or `text` when the PR's base or its title or body changed since the last round), `size` (`lines`: the PR's reviewable changed lines; `parts`: true when it is reviewed in parts), and for a PR reviewed in parts `part` (this round's part: `area`, `files`, `lines`, `paths`, or null when nothing is left to read) and `unread` (`files` and `areas` no part has read yet) |
| `others.json` | Everything other reviewers already said: reviews, inline comments and comments by people with write access, and reports by other bots. Each has an `id` |
| `pr-body.md` | The PR description |
| `issues/<N>.md` | Each issue the PR closes, and each one its body names as `#N` (up to five more), with the design refinements from its thread |
| `full.diff` | The whole PR: merge-base to head. For a PR reviewed in parts, don't read it whole: Grep it |
| `part.diff` | A PR reviewed in parts only: `full.diff` for the files of this round's part |
| `delta.diff` | `step` only, when the old head is an ancestor: last reviewed head to new head |
| `range-diff.txt` | `step` only, after a rebase or force-push: `git range-diff` of old and new |
| `pr-head/` | A read-only checkout of the PR head. Read and search it; nothing in it runs |
| `base-files.txt` | Every path on the base branch, one per line |
| `qa.json` | When the harness asks other models about the PR: their questions and a third model's answers (`status`: `CONFIDENT`, `FLAW_FOUND` or `CANNOT_ANSWER`, with `answer` and `evidence`). `qa-note.txt` says when that failed |

Work only from these files and the checkout. You have Read, Grep, Glob and Write, and no shell: the PR's code is read, never run, because it is untrusted. The files hold all the text you may read.

## Output

Write `$AR/result.json`, and nothing else in `$AR`:

```json
{
  "summary": "Markdown for the review body. Empty when there is nothing to say.",
  "findings": [
    {"id": 1, "status": "open", "severity": "high", "title": "Retry loop never exits on a 4xx",
     "path": "sim/client.go", "line": 88, "source": "review",
     "note": "", "body": "full Markdown of the finding (new findings only)"}
  ],
  "replies": [
    {"to": "4644177446", "body": "Markdown reply to that comment"}
  ]
}
```

- **`findings`** is the full list after this round. Keep every finding from `state.findings`, with its `id`; change only `status`, `severity`, `line` (if the code moved) and `note`. Add new findings with the next numbers.
- **`severity`** is `critical`, `high`, `medium` or `low` (see "The bar" in `SKILL.md`). New findings need one; you may re-rank an earlier one, with a `note` giving the evidence, as for a status change.
- **`status`** is `open`, `fixed` or `dropped`. A status change needs a `note`: one line with the evidence ("the 404 test now returns in 0.1 s", "the caller removes it at `main.go:50`").
- **`source`** is `review` for your own findings, or the login of the person who raised it.
- **`path`/`line`** anchor a new finding inline. The line must be in `full.diff` (an added or context line on the new side); otherwise leave `line` null and the finding goes in the body.
- **`body`**: new findings only, in the finding format in `SKILL.md`.
- **`ref`**: for a new finding that records a point another reviewer already made, the `id` of their comment in `others.json`. Keep it unchanged on later rounds. Leave it out otherwise.
- **`waits_on`**: for a finding that can be fixed only by a change on the base, what it waits for: `{"prs": [2778], "paths": [".claude/skills/x/SKILL.md"]}` (PRs in this repository that must merge, files that must exist on the base). When all of it is on the base, a round runs and `waits_met` names it. Keep it on later rounds, or change it if what is needed changed.
- **`replies`**: answers to entries in `new_comments` or `others.json`, by their `id`. Don't write replies for status changes: `post.py` posts those in the finding's thread from `note`.
- **`summary`**: empty when nothing changed that the author needs to read (for example, a round where only an acknowledged comment arrived). A new **Not checked** line is something to read: a round that has one writes it, and nothing else if nothing else changed.

## What `post.py` does with it

- Posts new findings, inline where `line` allows, and every status change in the finding's thread.
- Opens every posted review with a **Result** line from the findings: the open ones, at most two by name, highest severity first.
- Ends every posted review that does not approve with an approval line: where approval stands and every reason it is not given. It approves only when no blocking finding is open, the branch merges cleanly, the head is the reviewed one and no part is unread. CI is not a condition: merge gating is left to the checks the base's rules require, so neither the review of a new head nor its approval waits for CI.
- When it approves, the review itself is the approval, and it lists every finding on the PR. The last part of a review in parts lists them too. If GitHub refuses the approval, the same review posts as a comment that says why.
- Posts one review per head: a later round at the same head posts only for a new finding, a reply, a changed status, an approval, or a changed approval line. A part before the last stays silent even when its approval line changed (a conflict appeared, say); the closing part reports it.
- For a PR reviewed in parts, a part before the last posts only its critical and high findings. It holds the rest, and drops its summary when it has none. The last part posts the held findings that are still open in its review body, never inline.
- When the PR moved while the round ran, it posts nothing: a finding read on the old commit may be fixed, moved or wrong on the new one. It keeps the round's new findings and summary in `state.deferred` and offers the round's comments again. The next round, which the push starts, reviews the change since and checks each deferred finding against the head before posting it. A deferred round counts toward the round limit like any other round, so pushes faster than a review pause the loop. After a force-push that dropped the commit read, the last reviewed head stays as it was and the next round reviews from there. Nothing is approved until a round has checked the deferred findings.
