# Selects the delivery BRANCHES a stall sweep should flag because they never got a PR, the
# sibling of deliver-stall-candidates.jq (which selects from the PR side and so cannot see them).
#
# The implement phase pushes `deliver/issue-<N>` before its agent starts, and the agent opens the
# draft PR as its first action. A runner lost in between leaves a pushed branch and no PR: no
# reporter can fire, and the PR-side filter has nothing to select (#1740).
#
# Input: an array the sweep assembles, one record per `deliver/issue-<N>` branch of this repo:
#
#   {"branch": "deliver/issue-<N>",
#    "committedAt": "<the branch tip's committer date, ISO-8601 UTC>",
#    "prs": [<every PR, in ANY state, whose head is this branch>],
#    "issue": <GET /repos/{o}/{r}/issues/<N>>}
#
# Emits one `<issue>\t<branch>\t<committedAt>` line per candidate, and nothing when there are none.
# The quiet-window comparison stays in the workflow, as it does for the PR side.
#
# A branch is a candidate when all of these hold:
#
#   1. Its name is exactly `deliver/issue-<N>`, and <N> is the issue the record carries.
#   2. NO PR has ever had it as head, in any state. This is the deliberate rule for the obvious
#      false positive: a branch left behind after its PR was merged (squash or not) keeps an open
#      issue whenever the PR targeted a feature branch, since `Closes #N` only closes on the
#      default branch. A closed, unmerged PR is excluded too: that delivery got past the window
#      this detector exists for, and a human who closed it has already seen it.
#   3. <N> is an open ISSUE, not a PR (the issues API returns PRs too, with `pull_request` set).
#   4. The issue carries neither terminal label nor `deliver:paused`, the same set the PR side
#      honors. `needs-human` is also what the sweep applies when it flags, so a branch is
#      reported once rather than every 30 minutes.
#   5. Its tip has a commit date, the clock the workflow compares against the quiet window.
#
# A record whose PR list or issue could not be read must not reach this filter: an unreadable PR
# list read as `[]` would flag a healthy delivery. The workflow skips those branches instead.
.[]
| . + {prs: (.prs // []), issue: (.issue // {})}
| . + {issue: (.issue + {labels: (.issue.labels // [])})}
| select((.branch // "") | test("^deliver/issue-[0-9]+$"))
| select((.branch | ltrimstr("deliver/issue-")) == (.issue.number | tostring))
| select(.prs | length == 0)
| select(.issue.state == "open" and .issue.pull_request == null)
| select([.issue.labels[].name]
         | any(. == "ready-for-merge" or . == "needs-human" or . == "deliver:paused") | not)
| select((.committedAt // "") != "")
| "\(.issue.number)\t\(.branch)\t\(.committedAt)"
