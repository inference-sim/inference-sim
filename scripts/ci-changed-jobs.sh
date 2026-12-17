#!/usr/bin/env bash
# ci-changed-jobs.sh BASE HEAD — narrow a ci.yml edit to the jobs whose block changed (#2993).
#
# BASE and HEAD are two versions of .github/workflows/ci.yml (file paths or process
# substitutions). Prints one `.github/workflows/ci.yml#job:<id>` line per job whose YAML block
# differs, which scripts/ci-changes.sh maps to that job's own change-filter group(s). The `changes`
# job calls this when ci.yml is in the diff, and replaces the bare path with these lines.
#
# It FAILS CLOSED — prints the bare path `.github/workflows/ci.yml` (today's base_groups+structure
# behaviour), the one line it emits instead of per-job lines — whenever a change could affect more
# than one job's commands:
#   - the top-level preamble changed (name/on/env/permissions/concurrency/defaults — anything
#     before `jobs:`), since those feed every job;
#   - a job was added or removed (the id set differs);
#   - an infra job changed (changes/gate/required/cache-warm/cache-prune/cache-warm-oracle/
#     nightly-report): these are not gated by a change group, so narrowing can't represent them;
#   - it can't parse either file, or the files differ but no job block does (be safe).
# It always exits 0; the bare-path sentinel is the fail-closed signal, not the exit code.
set -uo pipefail

in_base="${1:-}"
in_head="${2:-}"
bare=".github/workflows/ci.yml"
infra=" changes gate required cache-warm cache-prune cache-warm-oracle nightly-report "

fail_closed() { echo "$bare"; exit 0; }

# Materialise both inputs to temp files. The callers pass process substitutions (`<(git show …)`),
# which are pipes readable only once, and the logic below reads each input several times.
[ -n "$in_base" ] && [ -n "$in_head" ] || fail_closed
base=$(mktemp) || fail_closed
head=$(mktemp) || fail_closed
trap 'rm -f "$base" "$head"' EXIT
cat "$in_base" > "$base" 2>/dev/null || fail_closed
cat "$in_head" > "$head" 2>/dev/null || fail_closed
grep -q '^jobs:' "$base" && grep -q '^jobs:' "$head" || fail_closed

# The block diff below is only sound when every direct child of `jobs:` is a strict block-style
# header (`  <id>:` alone) and the jobs section uses no YAML anchors/aliases. Any other 2-space
# child (a flow job `  foo: {…}`, an anchored `  foo: &a`, a quoted `  "foo":`) would merge into
# the job above it, and a cross-job anchor/alias would change a job whose text did not. Fail closed
# on any of those — the contract is "narrow only what is plainly parseable, else run as today".
valid() {
  awk 'p && /^  [^ ]/ && $0 !~ /^  #/ && $0 !~ /^  [A-Za-z0-9_-]+:[[:space:]]*(#.*)?$/ { exit 1 }
       p && /(:[[:space:]]|^[[:space:]]*-[[:space:]])[&*][A-Za-z_]/ { exit 1 }
       /^jobs:[[:space:]]*$/ { p = 1 }' "$1"
}
valid "$base" && valid "$head" || fail_closed

# Everything before the top-level `jobs:` line (name/on/env/permissions/concurrency/defaults).
preamble() { awk '/^jobs:[[:space:]]*$/ { exit } { print }' "$1"; }
# The job ids: a 2-space-indented `<id>:` under `jobs:` (optional trailing comment).
ids() {
  awk '/^jobs:[[:space:]]*$/ { j = 1; next }
       j && /^  [A-Za-z0-9_-]+:[[:space:]]*(#.*)?$/ { h = $0; sub(/^  /, "", h); sub(/:.*/, "", h); print h }' "$1"
}
# One job's block: its header line through the line before the next job header.
block() {
  awk -v id="$2" '/^jobs:[[:space:]]*$/ { j = 1; next }
       j && /^  [A-Za-z0-9_-]+:[[:space:]]*(#.*)?$/ { h = $0; sub(/^  /, "", h); sub(/:.*/, "", h); cur = (h == id) }
       j && cur { print }' "$1"
}

diff -q <(preamble "$base") <(preamble "$head") >/dev/null 2>&1 || fail_closed

base_ids=$(ids "$base" | sort)
head_ids=$(ids "$head" | sort)
[ -n "$head_ids" ] || fail_closed
[ "$base_ids" = "$head_ids" ] || fail_closed   # a job was added or removed

changed=""
for id in $head_ids; do
  if ! diff -q <(block "$base" "$id") <(block "$head" "$id") >/dev/null 2>&1; then
    case "$infra" in *" $id "*) fail_closed ;; esac
    changed="$changed $id"
  fi
done

[ -n "$changed" ] || fail_closed   # files differ but no job block did — don't guess
for id in $changed; do echo "$bare#job:$id"; done
