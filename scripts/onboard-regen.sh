#!/usr/bin/env bash
# onboard-regen.sh: regenerate everything a catalog onboarding moves, then run every gate that
# checks it, so each gap shows in one local run instead of one CI round each (#3139 item 7).
#
#   scripts/onboard-regen.sh             regenerate, then run the gates
#   scripts/onboard-regen.sh --gates     run the gates only
#   scripts/onboard-regen.sh --dry-run   print the steps, run nothing (with --gates: the gates only)
#
# BASE (default origin/main) is the ref the ratchet check compares against.
#
# The regenerations run in dependency order: the embedded snapshot first (every later step reads
# the catalog through it), then the attention-backend domain, the agreement causes, the support
# matrix, and the byte-gate goldens last (a Result records the data the others read). Every gate
# then runs even when an earlier one fails, and the script exits non-zero naming each that failed.
#
# Two recordings need a real vLLM checkout on Linux, which a macOS dev host cannot run: the
# attention-backend table (engines/vllm/core/lowering/attention_backends.json.gz, when the catalog
# adds a shape or a config the domain does not hold) and the blocksize table
# (engines/vllm/core/vllm/blocksize_table*.json.gz). Agreement enrolment (gen_cases.py and
# record.py under engines/*/oracle/agreement) needs the engine checkout too. When a gate that reads
# one of them fails, the script says so; produce them on Linux (oracle READMEs, and the dispatchable
# regeneration workflow of #3144) and rerun with --gates.
#
# The helpers are shell functions; scripts/onboard_regen_test.go drives --dry-run.
set -uo pipefail

regenerate=1
dry=0
for arg in "$@"; do
	case "$arg" in
	--gates) regenerate=0 ;;
	--dry-run) dry=1 ;;
	*)
		echo "usage: $0 [--gates] [--dry-run]" >&2
		exit 2
		;;
	esac
done

root=$(git rev-parse --show-toplevel) || exit 2
cd "$root" || exit 2
base=${BASE:-origin/main}

failed=()
linux=()

# step NAME CMD...: one step, printed before it runs.
step() {
	local name=$1
	shift
	echo "==> $name: $*"
	[ "$dry" = 1 ] && return 0
	"$@"
}

# regen NAME CMD...: a regeneration; a failure stops the script, since every later step reads it.
regen() {
	if ! step "regen $1" "${@:2}"; then
		echo "onboard-regen: regeneration $1 failed; fix it before the gates can mean anything" >&2
		exit 1
	fi
}

# gate NAME LINUX CMD...: a gate; LINUX names the Linux-only recording its failure may need, or "".
gate() {
	local name=$1 needs=$2
	shift 2
	if ! step "gate $name" "$@"; then
		failed+=("$name")
		[ -n "$needs" ] && linux+=("$name: $needs")
	fi
}

if [ "$regenerate" = 1 ]; then
	regen snapshot go test ./substrate/load -run TestEmbeddedSnapshotIsCurrent -update
	regen attention-domain go test ./engines/vllm/core/lowering -run TestAttentionBackendTableCoversTheCatalog -update-attention-domain
	regen agreement-causes go test ./cmd -run TestEngineAgreement -update-agreement-gaps -timeout 0
	regen support-matrix go test ./cmd -run TestClusterMatrix_UpdateFromSearch -update-matrix -timeout 0
	regen bytegate go test ./internal/bytegate -update
fi

gate snapshot "" go test ./substrate/load -run TestEmbeddedSnapshotIsCurrent
gate validate-catalog "" bash -c 'cd substrate && go run ./validate/cmd/validate-catalog catalog'
gate attention-backends "re-run engines/vllm/oracle/attnbackend/oracle.py write against vLLM at the pin" \
	go test ./engines/vllm/core/lowering
gate blocksize "re-run engines/vllm/oracle/blocksize/oracle.py write against vLLM at the pin" \
	go test ./engines/vllm/core/vllm
gate engines "" go test ./engines/vllm/core/kernelmodel ./engines/sglang/lower
gate agreement "enrolment needs gen_cases.py and record.py against the engine at the pin" \
	go test ./cmd -run TestEngineAgreement -timeout 0
gate support-matrix "" go test ./cmd -run 'TestClusterMatrix|TestCatalogOnboarding|TestContract_EveryLayoutRunsOrIsRefusedByName|TestContract_ACatalogEntryCopiedUnderAnotherName' -timeout 0
gate ratchets "" go run ./internal/ratchetcheck/cmd/ratchetcheck -base "$base"
gate bytegate "" go test ./internal/bytegate
gate module-size "" go test ./internal/repocheck ./substrate -run TestModuleZip

[ "$dry" = 1 ] && exit 0
if [ ${#failed[@]} -eq 0 ]; then
	echo "onboard-regen: every gate passes"
	exit 0
fi
echo "onboard-regen: failed gates: ${failed[*]}" >&2
for l in "${linux[@]+"${linux[@]}"}"; do
	echo "  may need a Linux recording: $l" >&2
done
exit 1
