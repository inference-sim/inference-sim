#!/usr/bin/env bash
# onboard-regen.sh: regenerate everything a catalog onboarding moves, then run every gate that
# checks it, so each gap shows in one local run instead of one CI round each (#3139 item 7).
#
#   scripts/onboard-regen.sh             regenerate, then run the gates
#   scripts/onboard-regen.sh --gates     run the gates only
#   scripts/onboard-regen.sh --dry-run   print the steps, run nothing (with --gates: the gates only)
#   scripts/onboard-regen.sh --linux     first record the Linux-only tables on CI (below), then as above
#
# BASE (default origin/main) is the ref the ratchet check compares against. ORACLE_TABLES (default
# every table) is what --linux asks the oracle-regen workflow for, comma-separated; ORACLE_RUN=<id>
# makes --linux resume on that run of HEAD instead of dispatching another.
#
# The regenerations run in dependency order: the embedded snapshot first (every later step reads
# the catalog through it), then the attention-backend domain, the agreement causes, the support
# matrix, and the byte-gate goldens last (a Result records the data the others read). Every gate
# then runs even when an earlier one fails, and the script exits non-zero naming each that failed.
#
# Two recordings need a real vLLM checkout on Linux, which a macOS dev host cannot run: the
# attention-backend table (engines/vllm/core/lowering/attention_backends.json.gz, when the catalog
# adds a shape or a config the domain does not hold) and the blocksize table
# (engines/vllm/core/vllm/blocksize_table.json.gz, with oracle/blocksize/TABLE.tsv.gz). Agreement
# enrolment (gen_cases.py and record.py under engines/*/oracle/agreement) needs the engine checkout
# too; it records only the new model's cases (about 90 for vLLM, 55 for SGLang), reusing every other
# verdict (record.py --reuse). When a gate that reads one of them fails, the script says so. --linux records them: it needs
# the branch pushed at HEAD with a clean tree, dispatches .github/workflows/oracle-regen.yml on it
# (gh), waits, and unpacks the artifacts into the tree, before the local regenerations that read them
# (the agreement causes read the verdicts). Review the diff and commit it. It needs write access to
# inference-sim/inference-sim and the branch pushed there: a fork's branch is dispatched by a
# maintainer, since a fork has neither the workflow's secrets nor the dispatch right.
#
# The helpers are shell functions; scripts/onboard_regen_test.go drives --dry-run.
set -uo pipefail

regenerate=1
dry=0
linux_first=0
for arg in "$@"; do
	case "$arg" in
	--gates) regenerate=0 ;;
	--dry-run) dry=1 ;;
	--linux) linux_first=1 ;;
	*)
		echo "usage: $0 [--gates] [--dry-run] [--linux]" >&2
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

# linux_ready: the branch the workflow checks out is this tree, pushed and clean.
linux_ready() {
	[ -z "$(git status --porcelain)" ] || {
		echo "onboard-regen --linux: commit or set aside local changes first; the workflow records the pushed branch" >&2
		return 1
	}
	local up
	up=$(git rev-parse '@{u}' 2>/dev/null) || {
		echo "onboard-regen --linux: the branch has no upstream; push it first" >&2
		return 1
	}
	[ "$up" = "$(git rev-parse HEAD)" ] || {
		echo "onboard-regen --linux: HEAD is not what is pushed; push it first" >&2
		return 1
	}
	# The workflow is dispatched on $repo, with its HF_TOKEN; a branch only on a fork cannot be, and
	# dispatching needs write access to $repo. A fork's branch is dispatched by a maintainer.
	local remote url
	remote=$(git rev-parse --abbrev-ref '@{u}' | cut -d/ -f1)
	url=$(git remote get-url "$remote")
	case "$url" in
	*"$repo" | *"$repo.git") ;;
	*)
		echo "onboard-regen --linux: the branch is pushed to $url, not $repo; a maintainer dispatches oracle-regen for a fork's branch" >&2
		return 1
		;;
	esac
}

# linux_record: dispatch oracle-regen on the pushed HEAD, wait for it, unpack what it recorded.
linux_record() {
	local branch head start id="${ORACLE_RUN:-}" tmp
	branch=$(git rev-parse --abbrev-ref HEAD)
	head=$(git rev-parse HEAD)
	if [ -n "$id" ]; then
		# Resume on a run already dispatched (a wait cut short), rather than record again; it must be
		# of this HEAD, or what it unpacks would not describe the tree.
		local of
		of=$(gh run view -R "$repo" "$id" --json headSha,workflowName --jq '"\(.workflowName) \(.headSha)"') || return 1
		[ "$of" = "oracle-regen $head" ] || {
			echo "onboard-regen --linux: run $id is \"$of\", not oracle-regen of HEAD $head" >&2
			return 1
		}
	else
		start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
		gh workflow run oracle-regen.yml -R "$repo" --ref "$branch" -f tables="$tables" -f sha="$head" || return 1
		for _ in $(seq 1 36); do
			id=$(gh run list -R "$repo" --workflow oracle-regen.yml --branch "$branch" --event workflow_dispatch -L 10 \
				--json databaseId,headSha,createdAt \
				--jq "[.[] | select(.headSha == \"$head\" and .createdAt >= \"$start\")][0].databaseId // empty") || id=""
			[ -n "$id" ] && break
			sleep 5
		done
		[ -n "$id" ] || {
			echo "onboard-regen --linux: the dispatched run did not appear" >&2
			return 1
		}
	fi
	echo "onboard-regen --linux: waiting for run $id (ORACLE_RUN=$id resumes this wait)"
	# Poll rather than gh run watch: the run takes up to three hours, and one transient API error
	# (an HTTP 5xx) must not end the wait. Ten failed polls in a row do.
	local status="" conclusion="" misses=0 r
	while [ "$status" != completed ]; do
		sleep 30
		if r=$(gh run view -R "$repo" "$id" --json status,conclusion --jq '"\(.status) \(.conclusion)"' 2>/dev/null); then
			misses=0
			read -r status conclusion <<<"$r"
		else
			misses=$((misses + 1))
			[ "$misses" -lt 10 ] || {
				echo "onboard-regen --linux: run $id could not be read 10 times in a row; ORACLE_RUN=$id resumes" >&2
				return 1
			}
		fi
	done
	[ "$conclusion" = success ] || {
		echo "onboard-regen --linux: run $id ended $conclusion: https://github.com/$repo/actions/runs/$id" >&2
		return 1
	}
	# A run that found every table current uploads nothing, and gh run download refuses a run with
	# no artifact, so count them first.
	local count
	count=$(gh api "repos/$repo/actions/runs/$id/artifacts" --jq .total_count) || return 1
	if [ "$count" = 0 ]; then
		echo "onboard-regen --linux: every requested table is current"
		return 0
	fi
	tmp=$(mktemp -d)
	gh run download -R "$repo" "$id" -D "$tmp" || return 1
	# Each artifact holds repository paths; an absent one recorded nothing that changed.
	for d in "$tmp"/*/; do
		[ -d "$d" ] && cp -R "$d". "$root"/
	done
	rm -rf "$tmp"
	git status --short
}

repo=inference-sim/inference-sim
tables=${ORACLE_TABLES:-attention-backends,blocksize,agreement-vllm,agreement-sglang}
if [ "$linux_first" = 1 ]; then
	regen linux-ready linux_ready
	regen linux-record linux_record
fi

if [ "$regenerate" = 1 ]; then
	regen snapshot go test ./substrate/load -run TestEmbeddedSnapshotIsCurrent -update
	regen attention-domain go test ./engines/vllm/core/lowering -run TestAttentionBackendTableCoversTheCatalog -update-attention-domain
	regen agreement-causes go test ./cmd -run TestEngineAgreement -update-agreement-gaps -timeout 0
	regen support-matrix go test ./cmd -run TestClusterMatrix_UpdateFromSearch -update-matrix -timeout 0
	regen bytegate go test ./internal/bytegate -update
fi

gate snapshot "" go test ./substrate/load -run TestEmbeddedSnapshotIsCurrent
gate validate-catalog "" bash -c 'cd substrate && go run ./validate/cmd/validate-catalog catalog'
gate attention-backends "rerun with --linux (oracle-regen: attention-backends)" \
	go test ./engines/vllm/core/lowering
gate blocksize "rerun with --linux (oracle-regen: blocksize)" \
	go test ./engines/vllm/core/vllm
gate engines "" go test ./engines/vllm/core/kernelmodel ./engines/sglang/lower
gate agreement "rerun with --linux (oracle-regen: agreement-vllm, agreement-sglang)" \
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
