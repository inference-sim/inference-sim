#!/usr/bin/env bash
# pr-monitor.sh — per-turn PR monitor for BLIS dev agents.
# Enforces the strict per-turn protocol in /home/agent/AGENTS.md.
#
# Usage:
#   scripts/pr-monitor.sh <PR_NUMBER> [--repo owner/repo] [--json]
#   scripts/pr-monitor.sh 2941  # defaults to inference-sim/inference-sim
#
# This is the canonical watch script. Every dev session must:
#   1. Run it FIRST on every monitoring turn and report only what it printed.
#   2. Keep a watch script at watch-<PR>/check.sh that calls this file.
#   3. Never report "checked — no new reviews" without output from this script.
#
# Exit codes: 0 = ran successfully (even if failures found), 2 = lookup failed.
set -uo pipefail

PR=""
REPO="inference-sim/inference-sim"
JSON=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo) REPO="$2"; shift 2 ;;
    --json) JSON=1; shift ;;
    -h|--help) echo "Usage: $0 <PR> [--repo owner/repo] [--json]"; exit 0 ;;
    *) if [[ -z "$PR" ]]; then PR="$1"; shift; else echo "unknown arg: $1" >&2; exit 2; fi ;;
  esac
done

if [[ -z "$PR" ]]; then echo "ERROR: PR number required" >&2; exit 2; fi
if ! [[ "$PR" =~ ^[0-9]+$ ]]; then echo "ERROR: PR must be numeric, got $PR" >&2; exit 2; fi

now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
fail=0
owner="${REPO%%/*}"
repo_name="${REPO##*/}"

state_file=""
# If running from a watch-<PR> directory, track last-seen to show delta.
# Otherwise just print current state.
if [[ -d "watch-${PR}" ]]; then
  state_file="watch-${PR}/last-seen"
fi
# Also check work/watch-<PR> for legacy layout
if [[ -z "$state_file" || ! -e "$(dirname "$state_file")" ]] && [[ -d "/home/agent/work/watch-${PR}" ]]; then
  state_file="/home/agent/work/watch-${PR}/last-seen"
fi
since="1970-01-01T00:00:00Z"
if [[ -n "$state_file" && -f "$state_file" ]]; then
  since=$(cat "$state_file" 2>/dev/null || echo "$since")
fi

echo "pr-monitor PR #$PR ($REPO) at $now (changes since $since)"

# --- PR head/decision ---------------------------------------------------------
pr_json=$(gh pr view "$PR" --repo "$REPO" --json headRefOid,state,reviewDecision,mergeStateStatus,headRefName,baseRefName,mergeable 2>&1) || {
  echo "ERROR: gh pr view failed: $pr_json" >&2
  fail=1
}
if [[ $fail -eq 0 ]]; then
  echo "$pr_json" | jq -r '"head=\(.headRefOid[0:9]) state=\(.state) decision=\(.reviewDecision // \"null\") merge=\(.mergeStateStatus) branch=\(.headRefName) base=\(.baseRefName) mergeable=\(.mergeable)"' 2>/dev/null || echo "$pr_json"
fi

# --- Human reviews (exclude bot/self) ---------------------------------------
q='select(.user.login != "susiejojo" and .user.login != "review-agent-diya")'
echo "-- new human reviews (since $since) --"
gh api "repos/${REPO}/pulls/${PR}/reviews" --paginate --jq ".[] | ${q} | select(.submitted_at > \"${since}\") | \"\(.submitted_at) \(.user.login) \(.state) on \(.commit_id[0:9])\"" 2>/dev/null || { echo "WARN: reviews lookup failed"; fail=1; }

echo "-- new human inline comments (since $since) --"
gh api "repos/${REPO}/pulls/${PR}/comments" --paginate --jq ".[] | ${q} | select(.created_at > \"${since}\") | \"\(.created_at) \(.user.login) \(.path):\(.line // .original_line) \(.html_url)\"" 2>/dev/null || { echo "WARN: inline comments lookup failed"; fail=1; }

echo "-- new human conversation comments (since $since) --"
gh api "repos/${REPO}/issues/${PR}/comments" --paginate --jq ".[] | ${q} | select(.created_at > \"${since}\") | \"\(.created_at) \(.user.login) \(.html_url)\"" 2>/dev/null || { echo "WARN: conversation comments lookup failed"; fail=1; }

# --- Unresolved threads (always, not just delta - must be 0 before merge) ---
echo "-- unresolved review threads (must be 0) --"
threads_json=$(gh api graphql -f query="query{repository(owner:\"${owner}\",name:\"${repo_name}\"){pullRequest(number:${PR}){reviewThreads(first:100){nodes{isResolved path line comments(last:1){nodes{author{login} createdAt url}}}}}}}" 2>&1) || {
  echo "WARN: threads lookup failed: $threads_json"
  fail=1
  threads_json=""
}
if [[ -n "$threads_json" ]]; then
  unresolved=$(echo "$threads_json" | jq -r '.data.repository.pullRequest.reviewThreads.nodes[] | select(.isResolved|not) | "\(.path):\(.line) last=\(.comments.nodes[0].author.login)@\(.comments.nodes[0].createdAt) \(.comments.nodes[0].url)"' 2>/dev/null)
  if [[ -z "$unresolved" ]]; then
    echo "(none — ok)"
  else
    echo "$unresolved"
    echo "ACTION: resolve each via GraphQL resolveReviewThread after pushing fix"
  fi
  total_unresolved=$(echo "$threads_json" | jq '[.data.repository.pullRequest.reviewThreads.nodes[] | select(.isResolved|not)] | length' 2>/dev/null || echo "?")
  echo "unresolved_count=$total_unresolved"
fi

# --- CI -----------------------------------------------------------------------
echo "-- CI checks --"
checks=$(gh pr checks "$PR" --repo "$REPO" 2>&1) || true
if [[ "$checks" == *"no checks reported"* ]]; then
  checks=""
fi
if [[ -n "$checks" ]]; then
  # Summary by state
  echo "$checks" | awk -F'\t' '{print $2}' | sort | uniq -c | awk '{print $2": "$1}' | paste -sd ' ' -; echo
  failing=$(echo "$checks" | awk -F'\t' '$2=="fail"{print "FAIL: "$1" "$4}')
  if [[ -n "$failing" ]]; then
    echo "$failing"
    echo "ACTION: gh run view --log-failed for each, repro just that test locally, fix, push"
  else
    pending=$(echo "$checks" | awk -F'\t' '$2=="pending" || $2=="in_progress"{print $1}')
    if [[ -n "$pending" ]]; then echo "pending: $(echo "$pending" | paste -sd ' ' -)"; else echo "all non-skipped checks: pass"; fi
  fi
fi

# --- Advance state on success -------------------------------------------------
if [[ $fail -eq 0 && -n "$state_file" ]]; then
  mkdir -p "$(dirname "$state_file")"
  echo "$now" > "$state_file"
elif [[ $fail -ne 0 ]]; then
  echo "ERROR: a lookup failed; state not advanced (will re-check same window next turn)" >&2
  exit 2
fi
