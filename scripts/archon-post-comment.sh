#!/usr/bin/env bash
#
# archon-post-comment.sh: post archon's report on a PR, or update the one archon posted before.
#
# Environment (all required):
#   PR_NUMBER    the pull request number
#   OUTPUT_FILE  the comment body archon-review.sh wrote
#   GH_REPO      owner/repo
#   GH_TOKEN     read by gh
#
# One archon comment per PR, found by the marker line this script appends, not by identity.
# Every workflow that posts with secrets.GITHUB_TOKEN is github-actions[bot] (claude.yml's
# permission-probe and author-gate refusals, for two), so `gh pr comment --edit-last` would
# overwrite whichever of them posted last (#1677). Only comments by github-actions[bot] are
# considered, so a person quoting the marker cannot have their comment edited.
#
# An empty OUTPUT_FILE posts nothing and exits 0. A failed lookup fails the step rather than
# posting a second report.

set -euo pipefail

readonly MARKER='<!-- archon-report -->'
readonly BOT_LOGIN='github-actions[bot]'

for var in PR_NUMBER OUTPUT_FILE GH_REPO; do
  [[ -n "${!var:-}" ]] || { echo "usage: $0 (required environment variable $var is unset)" >&2; exit 2; }
done

if [[ ! -s "$OUTPUT_FILE" ]]; then
  echo "::warning::Archon produced no output. Skipping PR comment."
  exit 0
fi

body_file=$(mktemp "${RUNNER_TEMP:-/tmp}/archon-comment.XXXXXX")
trap 'rm -f "$body_file"' EXIT
{ cat "$OUTPUT_FILE"; printf '\n%s\n' "$MARKER"; } > "$body_file"

# The newest marked comment, should there be more than one.
id=$(gh api --paginate "repos/$GH_REPO/issues/$PR_NUMBER/comments" \
  | jq -r --arg login "$BOT_LOGIN" --arg marker "$MARKER" \
      '.[] | select(.user.login == $login and ((.body // "") | contains($marker))) | .id' \
  | tail -n 1)

if [[ -n "$id" ]]; then
  gh api --method PATCH "repos/$GH_REPO/issues/comments/$id" -F "body=@$body_file" > /dev/null
  echo "Updated archon comment $id on #$PR_NUMBER."
else
  gh api --method POST "repos/$GH_REPO/issues/$PR_NUMBER/comments" -F "body=@$body_file" > /dev/null
  echo "Posted a new archon comment on #$PR_NUMBER."
fi
