#!/usr/bin/env bash
# Fitting template for a chip's steward (design D1, D12, VAL-6). After the steward's own fit
# reads only the release's fit units, it writes the fitted values as a coefficient set, each
# entry with its method and the fit units it cites (`ledger fit-entry`), and pre-registers the
# set by its content hash (`ledger preregister`) before the candidate's grid is drawn. Commit
# the pre-registration; keep the set unchanged until the gate's verdict lands it.
#
# usage: fit.sh ID CHIP ENGINE SET_NAME FIT_UNITS OUT_SET ENTRY...
#
#   ID         the candidate id, e.g. <chip>-<engine>-<what>-<n>
#   CHIP       the stewarded chip; every entry is scoped to it alone
#   ENGINE     the engine whose measurement space judges the candidate
#   SET_NAME   the coefficient set the values land in, registry/coefficients/<SET_NAME>.yaml
#   FIT_UNITS  the unit_ids the fit read, comma separated, each on catalog/ledger/published/fit.yaml
#   OUT_SET    the file the set is written to
#   ENTRY      name=value:units:method, method measured or calibrated
#
# VALIDATED (metrics, comma separated) and RATIONALE apply to calibrated entries. Run from the
# substrate directory; LEDGER overrides the ledger command and GATES the gates directory.
set -euo pipefail

if [ $# -lt 7 ]; then
  sed -n '2,/^set -euo/p' "$0" | sed '$d' >&2
  exit 2
fi
id=$1 chip=$2 engine=$3 set_name=$4 fit_units=$5 out=$6
shift 6
read -r -a ledger <<< "${LEDGER:-go run ./ledger/cmd/ledger}"
gates=${GATES:-registry/gates}
mkdir -p "$(dirname "$out")"

{
  printf 'kind: CoefficientSet\nname: %s\ncoefficients:\n' "$set_name"
  for entry in "$@"; do
    name=${entry%%=*} rest=${entry#*=}
    IFS=: read -r value units method <<< "$rest"
    args=(-name "$name" -value "$value" -units "$units" -method "$method" -chip "$chip" -fit-units "$fit_units")
    if [ "$method" = calibrated ]; then
      args+=(-validated "${VALIDATED:?calibrated entries need VALIDATED}" -rationale "${RATIONALE:?calibrated entries need RATIONALE}")
    fi
    "${ledger[@]}" fit-entry "${args[@]}"
  done
} > "$out"
"${ledger[@]}" preregister -id "$id" -chip "$chip" -engine "$engine" -out "$gates/steward/$id.yaml" "$out"
