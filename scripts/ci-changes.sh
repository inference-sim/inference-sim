#!/usr/bin/env bash
# ci-changes.sh — which ci.yml jobs a change needs.
#
# Usage: ci-changes.sh [--all|--none] < changed-paths   (one repository-relative path per line)
#
# Prints one `name=true|false` line per job group, in a fixed order, ready for $GITHUB_OUTPUT.
# --all (a push to main the merge queue did not test, a workflow_dispatch, the nightly run) turns
# every group on: the delivery loop dispatches ci.yml and reads a green run as "the full suite
# passed" (.github/agent-prompts/automated-delivery.md), so a dispatch never filters.
# --none turns every group OFF, so no group's steps run: a draft pull request defers the heavy
# jobs (ci.yml marks the required check red until the PR is made ready), and a merge-queue run or
# a push to main whose tree a passed run already tested runs nothing again (#3030). It reads no
# stdin, and the empty-list fail-closed rule below does not apply to it (that rule is for
# "nothing to diff").
#
# The rules are fail-closed. A path is matched against the classes below; a path that no class
# names turns EVERYTHING on, so a new directory costs a full run until someone classifies it. A
# class names the jobs that READ the path, with the evidence that they do:
#   - a Go package's own directory (all its files, and its testdata/) feeds the jobs that test it;
#   - a package a job's tests import feeds that job through its non-test .go files only (a
#     _test.go file of an imported package is never compiled into another package's test);
#   - a data file feeds the jobs whose tests open it.
# scripts/ci_changes_test.go checks the Go side against `go list -deps -test` for every job, so a
# new import cannot make a job read a directory this table does not send to it. The data side
# (what opens docs/, testdata/, ...) is grep evidence, confirmed by deleting each tree on a
# scratch branch and running the whole suite: only the jobs listed here failed.
#
# A _test.go file can only change the job that tests its package, `lint`, and `cmd` (cmd's
# repository guards scan every Go source). A path under .github/ is NOT "shared": the workflow
# files are read by the scripts tests and actionlint, the agent prompts by the scripts tests, and
# the invariant registry by the core and cluster tests too.
#
# substrate/, engines/vllm and engines/sglang (design §3.4) are
# classed by directory. Their non-test, non-testdata files are imported by the simulator, so a
# change there runs the jobs that link them: substrate Go files run every group, substrate data
# files run base+structure+substrate (tiered: nightly covers oracles), substrate/prereg, ledger
# and tools mark only substrate, substrate/decision (sim/cmd only, not the engines) runs the base
# groups and substrate without the oracles; engines/vllm runs vllm plus base groups, engines/sglang runs
# sglang plus base groups. A test file, a testdata/ file or a Markdown file under an engine turns
# on only its own group (plus lint and cmd for a Go file, which scan every Go source, and
# claudemd for a Markdown file, as #2818 asks): no Markdown there is embedded, and only the
# engine's own tests open one. engines/upgrade (the upgrade report, Python only) turns on
# `vllm`, whose vllm-checks job runs its test. Any other path under engines/, even a .go file, is
# unclassified and runs everything. `structure` is the cross-directory checks (import graph,
# path references, module size): every change runs it, because it reads the whole tree.
#
# Groups: build lint core cluster kernel workload cmd root scripts llmd bytegate other stack
#         selected actionlint claudemd structure substrate vllm sglang
set -euo pipefail

base_groups="build lint core cluster kernel workload cmd root scripts llmd bytegate other stack selected actionlint claudemd"
groups="$base_groups structure substrate vllm sglang"

all=0
none=0
case "${1:-}" in
  --all) all=1; shift ;;
  --none) none=1; shift ;;
esac
if [ "$#" -ne 0 ]; then echo "usage: ci-changes.sh [--all|--none] < changed-paths" >&2; exit 2; fi

on() { eval "f_$1=1"; }
for g in $groups; do eval "f_$g=0"; done
if [ "$all" -eq 1 ]; then for g in $groups; do on "$g"; done; fi

# --none: every group off, no stdin read. Short-circuits before the fail-closed empty-list rule.
if [ "$none" -eq 1 ]; then
  for g in $groups; do echo "$g=false"; done
  exit 0
fi

p=""
# direct DIR: a file directly in DIR ("." is the repository root, where only .go files belong to
# the package; the data files there are classed below).
direct() { if [ "$1" = . ]; then [[ $p != */* && $p == *.go ]]; else [[ $p == "$1"/* && $p != "$1"/*/* ]]; fi; }
# own DIR: a file of the package in DIR, or its testdata/.
own() { direct "$1" || { [ "$1" != . ] && [[ $p == "$1"/testdata/* ]]; }; }
# dep DIR: a non-test file of a package that the job's tests or binary import.
dep() { direct "$1" && [[ $p != *_test.go ]]; }
# any_of FUNC DIR...: FUNC holds for one of the directories.
any_of() { local f=$1 d; shift; for d in "$@"; do "$f" "$d" && return 0; done; return 1; }

# classify: set the groups path $p needs; return 1 when no class names the path.
classify() {
  local hit=0
  mark() { hit=1; local g; for g in "$@"; do on "$g"; done; }
  on structure

  # -- Go packages: the job that tests the package, plus the jobs whose tests import it. ----------
  # Closures are from `go list -deps -test`; scripts/ci_changes_test.go re-derives them.
  any_of own sim sim/trace                  && mark core
  any_of dep internal/invariantscan         && mark core cluster
  any_of own sim/cluster                    && mark cluster
  any_of own tools/harness tools/harness/corpora tools/harness/internal/artifacts \
         tools/kernelscore tools/metricscore tools/sensitivity tools/signedprobe && mark kernel
  any_of own sim/workload                   && mark workload
  any_of own cmd                            && mark cmd
  any_of own . sim/internal/testutil cmd/blismain && mark root
  any_of own scripts                        && mark scripts
  any_of own sim/llmd                       && mark llmd
  any_of own internal/bytegate              && mark bytegate
  any_of own internal/invariantscan internal/kernelfixtures internal/stack internal/stack/cmd/stackgen \
         internal/stack/cmd/versions-doc internal/substratedata internal/val8 internal/protocol internal/ratchetcheck internal/ratchetcheck/cmd/ratchetcheck sim/check sim/saturation \
         sim/fpmath                         && mark other

  # The stack job runs internal/stack's tests and its two generators.
  case "$p" in internal/stack/*) mark stack ;; esac

  # Imported packages (non-test files only).
  any_of dep sim                            && mark core cluster kernel workload cmd root llmd other bytegate
  any_of dep sim/trace                      && mark core cluster cmd root llmd other bytegate
  any_of dep sim/check                      && mark cluster kernel workload cmd root llmd other bytegate
  any_of dep sim/workload                   && mark cluster kernel cmd root llmd other bytegate
  any_of dep sim/cluster                    && mark cmd root llmd other bytegate
  # The byte gate's stub plugin binary links the control-loop host (internal/bytegate/stubplugin_test.go).
  any_of dep sim/cluster/controlloophost    && mark bytegate
  any_of dep sim/llmd                       && mark cmd root other bytegate
  any_of dep sim/saturation                 && mark cmd root other bytegate
  any_of dep sim/fpmath                     && mark cluster kernel workload cmd root llmd other bytegate
  any_of dep sim/internal/testutil          && mark core cluster llmd
  any_of dep internal/kernelfixtures        && mark cluster kernel
  any_of dep internal/vllmtest              && mark cluster llmd
  any_of dep internal/stack                 && mark cmd root other bytegate
  any_of dep internal/substratedata         && mark cmd scripts bytegate other
  any_of dep cmd                            && mark root other bytegate
  any_of dep . cmd/blismain                 && mark root bytegate cmd
  # The blis binary: the byte gate builds it, and selected-deps lists the engine and router
  # packages it links (an added import changes the list). tools/ and scripts/ are not linked.
  any_of dep . cmd cmd/blismain internal/stack sim sim/check sim/cluster sim/fpmath sim/llmd sim/saturation sim/trace \
         sim/workload                       && mark bytegate selected
  # main.go, defaults.yaml, and cmd/blismain/blismain.go with the copy of defaults.yaml it embeds
  # and installs, are the binary every blis-run job builds.
  case "$p" in
    main.go|defaults.yaml|cmd/blismain/blismain.go|cmd/blismain/defaults.yaml) mark root bytegate cmd cluster workload kernel build selected ;;
  esac

  # -- Any Go file: build and lint see it; cmd's repository guards scan every Go source. ----------
  case "$p" in
    *_test.go) mark lint cmd ;;
    *.go)      mark lint cmd build ;;
  esac

  # -- The merged modules: one directory each (design §3.4). --------------------------------------
  case "$p" in
    substrate/prereg/*|substrate/ledger/*|substrate/tools/*)
      mark substrate
      ;;
    # substrate/decision is imported by sim and cmd but NOT the engines (go list -deps ./engines/...
    # names no substrate/decision package), so a change there cannot shift an engine adapter: run the
    # base Go/test/lint groups and substrate, but not the vllm/sglang oracles. Must precede
    # substrate/* below. Tiered like a substrate data file: a push to main and the nightly cover the
    # oracles if that ever changes.
    substrate/decision/*)
      mark substrate
      case "$p" in
        *_test.go|*/testdata/*) ;;
        *) for g in $base_groups structure substrate; do mark "$g"; done ;;
      esac ;;
    substrate/*)
      mark substrate
      case "$p" in
        *_test.go|*/testdata/*) ;;
        *.go) for g in $groups; do mark "$g"; done ;;
        *) for g in $base_groups structure substrate; do mark "$g"; done ;;
      esac ;;
    engines/vllm/*)
      mark vllm
      case "$p" in
        *_test.go|*/testdata/*) ;;
        *.md) mark claudemd ;;
        *) for g in $base_groups structure; do mark "$g"; done ;;
      esac ;;
    engines/sglang/*)
      mark sglang
      case "$p" in
        *_test.go|*/testdata/*) ;;
        *.md) mark claudemd ;;
        *) for g in $base_groups structure; do mark "$g"; done ;;
      esac ;;
    # The upgrade report is Python only; vllm-checks runs its test.
    engines/upgrade/*) mark vllm ;;
    engines/*) return 1 ;;
  esac

  # -- Modules and the stack record. -----------------------------------------------------------
  case "$p" in
    go.mod|go.sum)           for g in $groups; do mark "$g"; done ;;
    stack.json|cmd/blismain/stack.json|guides.lock)  mark cmd other stack selected root bytegate ;;
    # design.lock is read by the design and x31 jobs of ci.yml, which run on every pull request.
    design.lock)                          hit=1 ;;
  esac

  # -- Data trees (grep evidence + deletion run in the header). --------------------------------
  case "$p" in
    testdata/bytegate/*)                  mark bytegate workload cmd ;;
    testdata/kernel/*)                    mark cmd core cluster kernel other scripts ;;
    testdata/scenarios/*)                 mark cmd bytegate kernel ;;
    testdata/inferencex-workloads/*)      mark kernel cmd ;;
    testdata/trace-v3/*)                  mark workload ;;
    testdata/acceptance/*)                mark cmd ;;
    testdata/recurrent/*)                 mark cmd ;;
    testdata/goldendataset.json)          mark cluster llmd root ;;
    testdata/README.md)                   mark other ;;
    # The recorded sharding layouts: the engines' lowering tests (engines/vllm/core/lowering,
    # engines/sglang/lower) and the cost model's tests (substrate/kernel/...) open them.
    testdata/graph-sharding/*)            mark vllm sglang substrate ;;
    # cmd/result_fieldmap_test.go reads the field-map table.
    testdata/result-field-map.md)         mark cmd ;;
    # cmd/cluster_matrix_test.go reads (and with -update-matrix writes) the support matrix; no
    # test opens another file under docs/, and `structure` (every change) checks their links.
    docs/support-matrix.tsv|docs/support-matrix.md) mark cmd ;;
    docs/*)                               hit=1 ;;
    # README.md has three readers (deletion-run #3072): cmd/example_scenarios_test.go runs every
    # `blis` command the README documents, cmd/result_memory_test.go checks its memory paragraph's
    # field names, and it carries a stack.json generated block the stack
    # job's `versions-doc -check` validates (internal/stack RenderedDocs). No core/cluster/scripts
    # test reads it.
    README.md)                            mark cmd stack ;;
    # CONTRIBUTING.md has no reader: its walkthrough test (cmd TestResult_RowSLOClassIsItsClients-
    # Class) hardcodes the values it cites rather than opening the file, it carries no generated
    # block, and no `-check` names it. `structure` (every change) checks its links (#3072).
    CONTRIBUTING.md)                      hit=1 ;;
    # AGENTS.md: the root copy has no reader among ci.yml's jobs (deletion-run + CI-step audit,
    # #3072). versions-doc renders only CLAUDE.md and README.md; its generated block is checked
    # by the design job of ci.yml, which runs on every pull request. `structure` checks its links.
    AGENTS.md)                            hit=1 ;;
    # CLAUDE.md carries a stack.json generated block (stack job's `versions-doc -check`) and is
    # size-guarded by the claude-md-size job (scripts/claude-md-size.sh). No core/cluster/cmd/
    # scripts/workload/other test reads it (deletion-run #3072).
    CLAUDE.md)                            mark stack claudemd ;;
    examples/*|examplescenarios/*)        mark workload cmd ;;
    # The filter and the shard tools are bash with their own unit tests in the scripts package
    # (ci_changes/ci_shard/ci_parallel/ci_runners/ci_edit), so a change there runs `scripts` (those
    # tests) and `actionlint`, plus `structure` (added for every path below). No Go matrix: the
    # scripts tests exercise them directly.
    scripts/ci-*.sh)
      mark scripts actionlint ;;
    # ci.yml DEFINES the jobs' step commands (shard timeouts, `go test` flags, a matrix entry's
    # packages). actionlint only checks YAML syntax and the scripts tests only check matrix names and
    # routing — nothing runs those commands — so a wrong step edit would be skipped here, go green,
    # and break only on the push to main. So ci.yml runs the base Go/test/lint groups (like the
    # composite actions below, which merely feed those jobs), exercising the commands it edits. It
    # still skips the engine oracles and substrate (a YAML edit can't change engine/substrate
    # behaviour, and those are heavy); the push to main and the nightly run everything.
    #
    # A ci.yml edit narrowed to the jobs whose block changed (scripts/ci-changed-jobs.sh, #2993):
    # map each #job:<id> to that job's own group(s), and always re-lint the YAML (actionlint) and
    # re-run the shape tests (scripts). The helper fails closed to the bare path below for a
    # preamble / infra-job / add-or-remove change, so this arm only sees group-gated jobs; an id it
    # does not know still falls back to the base groups. The map tracks ci.yml's jobs and is held to
    # it by TestCIChangesJobMapCoversEveryJob.
    *.github/workflows/ci.yml#job:*)
      mark actionlint scripts
      case "${p##*#job:}" in
        build)                              mark build ;;
        lint)                               mark lint ;;
        stack)                              mark stack ;;
        actionlint)                         ;;
        claude-md-size)                     mark claudemd ;;
        # design, ratchets and x31 run on every PR regardless of the groups (no change-group `if:`;
        # x31 is a reusable-workflow call), so an edit to their block needs only the always-on
        # actionlint + scripts, not any group.
        ratchets)                           ;;
        design)                             ;;
        x31)                                ;;
        test)                               mark bytegate cluster cmd core kernel other root scripts sglang substrate vllm ;;
        test-shards)                        mark cmd vllm workload ;;
        test-workload-cmd)                  mark workload cmd ;;
        test-kernelmodel)                   mark vllm ;;
        test-llmd|test-llmd-shards)         mark llmd ;;
        selected-deps|selected-deps-shards) mark selected ;;
        substrate-*)                        mark substrate ;;
        vllm-checks|vllm-race|vllm-race-vllmengine|oracle-vllm) mark vllm ;;
        oracle-sglang)                      mark sglang ;;
        *)                                  for g in $base_groups structure; do mark "$g"; done ;;
      esac ;;
    .github/workflows/ci.yml)
      for g in $base_groups structure; do mark "$g"; done ;;
    scripts/test-selected-deps.sh)        mark selected scripts ;;
    scripts/claude-md-size.sh)            mark claudemd scripts ;;
    scripts/*)                            mark scripts ;;
    tools/validation/*)                   mark cmd ;;
    tools/*)                              mark kernel ;;
    # An engine's oracle and mutation workflows (and the actions only they use) are the engine's own
    # tooling: they select that engine's jobs, and the actionlint and scripts jobs that read them.
    .github/workflows/oracle-vllm.yml|.github/workflows/oracle-traces-vllm.yml|.github/workflows/mutation-vllm.yml|\
    .github/actions/oracle-env-vllm/*|.github/actions/oracle-fuzz-vllm/*)
                                          mark vllm scripts actionlint ;;
    # The recorded race durations only move tests between vllm-race's shards.
    .github/ci-durations/vllmengine-race.tsv) mark vllm ;;
    # The recorded cmd durations only move tests between the cmd shards (test-shards).
    .github/ci-durations/cmd.tsv)         mark cmd ;;
    .github/workflows/oracle-sglang.yml|.github/workflows/mutation-sglang.yml|\
    .github/actions/oracle-env-sglang/*)
                                          mark sglang scripts actionlint ;;
    # A composite action that is not an oracle's (go-toolchain, etc.) sets up the Go build for every
    # job, so a change here can alter compilation: it runs the base Go/test/lint groups (unlike
    # ci.yml above, which is pure YAML). It still skips the engine oracles and the substrate checks,
    # tiered to the push to main and the nightly. The oracle-env actions matched their engine's
    # class above, so they are not reached here.
    .github/actions/*)
      for g in $base_groups structure; do mark "$g"; done ;;
    .github/workflows/*|.github/actionlint.yaml) mark scripts actionlint ;;
    # Read by the scripts package's tests (dockerfile_go_version, pr_review).
    Dockerfile|k8s/*)
                                          mark scripts ;;
    # Only scripts/auto_review_test.go reads committed .claude/ files, and only under
    # skills/auto-review/. Other .claude/ files have no reader: the claude_md_guards/claude_workflow
    # tests match the strings "claude_md_edit"/"needs.claude" in workflow YAML, not .claude/ files,
    # and cmd/tracked_files_test.go only writes a fake .claude/worktrees/ into a temp dir. (Split
    # from jgchn's #3076, folded into this PR; #3072.)
    .claude/skills/auto-review/*)         mark scripts ;;
    .claude/*)                            hit=1 ;;
    # The invariant registry is read by the core and cluster tests, not only by the scripts
    # package: sim/inv_registry_complete_test.go resolves every cited INV ID against it, and
    # sim/inv1_conservation_test.go and sim/cluster/inv1_conservation_test.go compare INV-1's
    # stated equations with the helpers (#2793). No other file under .github/agent-prompts/ is
    # opened by a test outside scripts/; the others are only named in comments and messages.
    .github/agent-prompts/standards/invariants.md) mark scripts core cluster ;;
    .github/agent-prompts/*)              mark scripts ;;
    # Deleting these left every job green (scratch run with the whole tree present otherwise).
    LICENSE|.gitignore|.github/ISSUE_TEMPLATE/*|.github/pull_request_template.md|\
    specs/*)
                                          hit=1 ;;
  esac
  [ "$hit" -eq 1 ]
}

seen=0
while IFS= read -r p || [ -n "$p" ]; do
  [ -n "$p" ] || continue
  seen=1
  if ! classify; then
    echo "ci-changes: '$p' is in no class, so every job runs (add a class to scripts/ci-changes.sh)" >&2
    for g in $groups; do on "$g"; done
  fi
done

# An empty change list (a re-run with nothing to diff) is not evidence that nothing changed.
if [ "$seen" -eq 0 ]; then for g in $groups; do on "$g"; done; fi

for g in $groups; do eval "v=\$f_$g"; if [ "$v" -eq 1 ]; then echo "$g=true"; else echo "$g=false"; fi; done
