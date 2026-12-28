#!/usr/bin/env bash
# Prints the StewardshipTimes input (design D12) from what GitHub records, never from anything
# a submitter writes: each release cut is a published, non-prerelease vX.Y.Z release of this
# repository at its published_at time, and a submission's time is the merged_at time of the
# newest pull request whose merge changed the file on main, so an attempt appended to a merged
# file takes the later time. A pull request opened early and merged after the deadline is
# late; a commit date, which the submitter sets, is never read.
#
# Run by the seed-holding jobs at main, with full history (fetch-depth 0), from the substrate
# directory; GH_TOKEN reads the API. REV (default HEAD) is the history that dates the files: a
# job checked out at a tag, with main's attempts, sets it to origin/main.
set -euo pipefail

repo=${GITHUB_REPOSITORY:?}
rev=${REV:-HEAD}
# A shallow clone dates every file to its one commit, so every attempt would take the newest
# merge's time.
if [ "$(git rev-parse --is-shallow-repository)" != false ]; then
  echo "a shallow checkout dates every attempt to HEAD: check out with fetch-depth 0" >&2
  exit 1
fi
cuts=$(gh api --paginate "repos/$repo/releases?per_page=100" \
  --jq '.[] | select(.draft == false and .prerelease == false and (.tag_name | test("^v[0-9]+[.][0-9]+[.][0-9]+$"))) | {version: .tag_name, at: .published_at}' | jq -s .)
subs='[]'
while IFS= read -r f; do
  [ -n "$f" ] || continue
  sha=$(git log -1 --format=%H "$rev" -- "$f")
  merged=$(gh api "repos/$repo/commits/$sha/pulls" \
    --jq '[.[] | select(.base.ref == "main" and .merged_at != null) | .merged_at] | sort | .[-1] // empty')
  if [ -z "$merged" ]; then
    echo "$f: no merged pull request to main made its last change, so it has no submission time" >&2
    exit 1
  fi
  subs=$(jq --arg f "${f#catalog/}" --arg at "$merged" '. + [{file: $f, at: $at}]' <<< "$subs")
done <<< "$(git ls-files 'catalog/stewardship/attempts/*/*.yaml')"
jq -n --arg at "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --argjson cuts "$cuts" --argjson subs "$subs" \
  '{kind: "StewardshipTimes", at: $at, cuts: $cuts, submissions: $subs}'
