#!/usr/bin/env bash
# Reference harness for a chip's steward (design D12). It measures the configurations of a
# drawn grid and records every attempt, a failed one included, with `ledger attempt`, which
# numbers it from the draw, stamps the environment fingerprint and pins the data by SHA-256.
# Commit OUT in a pull request; the steward hosts the data files at URL_BASE.
#
# usage: harness.sh GRID SOURCE FINGERPRINT IMAGE URL_BASE OUT [CONFIG...]
#
#   GRID         the grid id, <chip>-<engine>-<index>
#   SOURCE       the stewarded ledger source the measurements are filed under
#   FINGERPRINT  a YAML file of the environment fingerprint, as the measurement space states it
#   IMAGE        the engine image digest, sha256:<64 hex>
#   URL_BASE     where the steward hosts the data files; each is URL_BASE/<file name>
#   OUT          the submission file, catalog/stewardship/attempts/<GRID>/<name>.yaml
#   CONFIG       the configurations to measure, as `ledger grid-status -configs` prints them;
#                all of the grid's when none is given
#
# MEASURE names the steward's benchmark: `$MEASURE CONFIG FILE` runs one configuration and
# writes its data to FILE, and a nonzero exit is a failed attempt whose reason is its last
# line of stderr. The data files are written to DATA (default stewardship-data), to be
# uploaded to URL_BASE. Run from the substrate directory; LEDGER overrides the ledger command
# and CATALOG the catalog directory.
set -euo pipefail

if [ $# -lt 6 ] || [ -z "${MEASURE:-}" ]; then
  sed -n '2,/^set -euo/p' "$0" | sed '$d' >&2
  exit 2
fi
grid=$1 source=$2 fingerprint=$3 image=$4 url_base=$5 out=$6
shift 6
read -r -a ledger <<< "${LEDGER:-go run ./ledger/cmd/ledger}"
catalog=${CATALOG:-catalog}
data_dir=${DATA:-stewardship-data}
mkdir -p "$data_dir"

configs=("$@")
if [ ${#configs[@]} -eq 0 ]; then
  list=$("${ledger[@]}" grid-status -configs "$catalog" "$grid")
  while IFS= read -r c; do configs+=("$c"); done <<< "$list"
fi

n=0
for config in "${configs[@]}"; do
  n=$((n + 1))
  name="$grid-$(date -u +%Y%m%dT%H%M%SZ)-$n.json"
  common=(-grid "$grid" -source "$source" -config "$config" -fingerprint "$fingerprint" -image "$image" -out "$out")
  err=$(mktemp)
  if "$MEASURE" "$config" "$data_dir/$name" 2> "$err"; then
    "${ledger[@]}" attempt "${common[@]}" -outcome measured -data "$data_dir/$name" -url "$url_base/$name" "$catalog"
  else
    reason=$(tail -n 1 "$err")
    rm -f "$data_dir/$name"
    "${ledger[@]}" attempt "${common[@]}" -outcome failed -reason "${reason:-the benchmark exited nonzero}" "$catalog"
  fi
  rm -f "$err"
done
