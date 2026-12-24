#!/usr/bin/env bash
# The record of every grid drawn (design D12) is draws.yaml on the branch stewardship-draws. A
# drawing job's record-draws job appends each grid the moment it is drawn, and nothing else
# pushes the branch (a ruleset restricts it to the workflows' bot: ledger/templates/README.md).
# The budget, the used keys and the one release grid per chip, engine and release are counted
# from it, and CI refuses a committed grid it does not hold.
#
#   stewardship-draws.sh fetch FILE      write the record to FILE (no FILE while nothing is drawn)
#   stewardship-draws.sh record GRID...  append the grids to the record and push it
#
# Run from the substrate directory of a checkout of main.
set -euo pipefail

branch=stewardship-draws
case "${1:-}" in
fetch)
  out=${2:?usage: stewardship-draws.sh fetch FILE}
  rm -f "$out"
  if git fetch -q origin "$branch"; then
    git show FETCH_HEAD:draws.yaml > "$out"
  else
    echo "::warning::no branch $branch yet: no grid has been drawn" >&2
  fi
  ;;
record)
  shift
  [ $# -gt 0 ] || { echo "no grid to record" >&2; exit 0; }
  w=$(mktemp -d)
  if git fetch -q origin "$branch"; then
    git worktree add -q --detach "$w" FETCH_HEAD
  else
    git worktree add -q --orphan -b "$branch" "$w"
  fi
  go run ./ledger/cmd/ledger record-draws -record "$w/draws.yaml" "$@"
  git -C "$w" add draws.yaml
  git -C "$w" -c user.name="github-actions[bot]" -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
    commit -q -m "Record $# drawn grid(s)"
  git -C "$w" push -q origin "HEAD:refs/heads/$branch"
  ;;
*)
  echo "usage: stewardship-draws.sh fetch FILE | record GRID..." >&2
  exit 2
  ;;
esac
