package scripts_test

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// In the merge queue (#3010) the changes job selects groups from everything between main
// (merge_group.base_sha) and the queue branch (head_sha): this pull request and every one queued
// ahead of it. The checkout is two commits deep, so a queue branch more than one commit above
// main lacks the base; the step fetches it, and if it cannot, runs every group rather than guess.
func TestCIChangesMergeGroupDiffsTheWholeQueueBranch(t *testing.T) {
	t.Parallel()
	groups := changesStepScript(t, "Groups the change needs")
	filter, err := os.ReadFile("ci-changes.sh")
	if err != nil {
		t.Fatal(err)
	}
	env := append(os.Environ(),
		"GIT_AUTHOR_NAME=t", "GIT_AUTHOR_EMAIL=t@example.com",
		"GIT_COMMITTER_NAME=t", "GIT_COMMITTER_EMAIL=t@example.com",
		"GIT_CONFIG_GLOBAL=/dev/null", "GIT_CONFIG_NOSYSTEM=1")

	// origin: main, then two queued pull requests, each one commit, as the queue builds them.
	src := lastGreenRepo{t, t.TempDir(), env}
	src.git("init", "-q", "-b", "main")
	base := src.commit("base.go")
	src.git("checkout", "-q", "-b", "gh-readonly-queue/main/pr-2")
	src.commit("ahead.go")
	head := src.commit("ours.go")
	src.git("config", "uploadpack.allowReachableSHA1InWant", "true")

	// checkout clones the queue branch two commits deep, as the job's fetch-depth: 2 does.
	checkout := func(origin string) lastGreenRepo {
		t.Helper()
		dir := t.TempDir()
		c := exec.Command("git", "clone", "-q", "--depth=2", "--branch", "gh-readonly-queue/main/pr-2", "file://"+src.dir, dir)
		c.Env = env
		if out, err := c.CombinedOutput(); err != nil {
			t.Fatalf("clone: %v\n%s", err, out)
		}
		r := lastGreenRepo{t, dir, env}
		r.git("remote", "set-url", "origin", origin)
		if err := os.MkdirAll(filepath.Join(dir, "scripts"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "scripts", "ci-changes.sh"), filter, 0o755); err != nil {
			t.Fatal(err)
		}
		return r
	}
	run := func(r lastGreenRepo) (changed []string, groupsOut, log string) {
		t.Helper()
		log = r.step(groups, "EVENT=merge_group", "PATHS_INPUT=", "HEAD_REF=", "HEAD_REPO=", "FULL=false", "DRAFT=",
			"MQ_BASE="+base, "MQ_HEAD="+head, "GITHUB_OUTPUT="+filepath.Join(t.TempDir(), "out"))
		c, err := os.ReadFile(filepath.Join(r.dir, "changed.txt"))
		if err != nil {
			t.Fatal(err)
		}
		g, err := os.ReadFile(filepath.Join(r.dir, "groups.txt"))
		if err != nil {
			t.Fatal(err)
		}
		return strings.Fields(string(c)), string(g), log
	}

	r := checkout("file://" + src.dir)
	if _, err := exec.Command("git", "-C", r.dir, "cat-file", "-e", base+"^{commit}").CombinedOutput(); err == nil {
		t.Fatal("the depth-2 checkout already holds the base; the test no longer covers the fetch")
	}
	if got, _, log := run(r); strings.Join(got, " ") != "ahead.go ours.go" {
		t.Errorf("changed paths %v, want the queued pull requests' files [ahead.go ours.go]\n%s", got, log)
	}

	all := exec.Command("bash", filepath.Join("ci-changes.sh"), "--all")
	all.Stdin = strings.NewReader("")
	want, err := all.Output()
	if err != nil {
		t.Fatal(err)
	}
	unreachable := checkout("file://" + filepath.Join(t.TempDir(), "gone"))
	got, g, log := run(unreachable)
	if len(got) != 0 || g != string(want) || !strings.Contains(log, "running every group") {
		t.Errorf("an unfetchable base: changed paths %v and groups\n%s\nwant none and every group (ci-changes.sh --all)\n%s", got, g, log)
	}
}

// reuseStub writes a stub gh to a new directory and returns that directory. `api .../pulls/<n>`
// prints STUB_PR_HEAD (STUB_PR_FAIL fails it), and the commit lookup (api .../commits/<sha>)
// answers with STUB_PR_TREE as the commit's tree and applies the step's --jq (fails when it is
// unset). The run lookup (api .../workflows/ci.yml/runs)
// keeps the runs in STUB_RUNS whose head_sha, event and status (a run's conclusion, success when
// absent) match the -f filters it is given, as GitHub does, and
// applies the step's --jq (STUB_LIST_FAIL fails it, and STUB_ALL_RUNS_FAIL fails only the listing
// with no event filter, each with an error on stderr). `run download <id>` copies STUB_RECORD_<id>
// into the -D directory and fails when there is none.
func reuseStub(t *testing.T) string {
	t.Helper()
	bin := t.TempDir()
	stub := `#!/usr/bin/env bash
set -eu
jqexpr=""; sha=""; event=""; status=""; args=("$@")
for i in "${!args[@]}"; do
  case "${args[$i]}" in
    --jq) jqexpr=${args[$((i+1))]} ;;
    head_sha=*) sha=${args[$i]#head_sha=} ;;
    event=*) event=${args[$i]#event=} ;;
    status=*) status=${args[$i]#status=} ;;
  esac
done
case "$1" in
  api)
    case "$*" in
      */pulls/*) [ -z "${STUB_PR_FAIL:-}" ] || exit 1; echo "$STUB_PR_HEAD" ;;
      */commits/*) [ -n "${STUB_PR_TREE:-}" ] || exit 1; jq -n --arg t "$STUB_PR_TREE" '{commit: {tree: {sha: $t}}}' | jq -r "$jqexpr" ;;
      */workflows/ci.yml/runs*)
        [ -z "${STUB_LIST_FAIL:-}" ] || { echo "HTTP 502: run list unavailable" >&2; exit 1; }
        [ -n "$event" ] || [ -z "${STUB_ALL_RUNS_FAIL:-}" ] || { echo "HTTP 502: all runs unavailable" >&2; exit 1; }
        jq --arg s "$sha" --arg e "$event" --arg c "$status" '{workflow_runs: [.workflow_runs[] | select(.head_sha == $s and ($e == "" or .event == $e) and ($c == "" or (.conclusion // "success") == $c))]}' "$STUB_RUNS" | jq -r "$jqexpr" ;;
      *) echo "unexpected gh $*" >&2; exit 1 ;;
    esac ;;
  run)
    [ "$2" = download ] || { echo "unexpected gh $*" >&2; exit 1; }
    var="STUB_RECORD_$3"; rec="${!var:-}"; [ -n "$rec" ] || exit 1
    dest=""; while [ $# -gt 0 ]; do if [ "$1" = -D ]; then dest=$2; fi; shift; done
    mkdir -p "$dest"; cp "$rec" "$dest/ci-base.txt" ;;
  *) echo "unexpected gh $*" >&2; exit 1 ;;
esac
`
	if err := os.WriteFile(filepath.Join(bin, "gh"), []byte(stub), 0o755); err != nil {
		t.Fatal(err)
	}
	return bin
}

// stubRuns writes the runs the stub's lookup answers from and returns its STUB_RUNS setting.
func stubRuns(t *testing.T, runs ...map[string]any) string {
	t.Helper()
	raw, err := json.Marshal(map[string]any{"workflow_runs": append([]map[string]any{}, runs...)})
	if err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(t.TempDir(), "runs.json")
	if err := os.WriteFile(p, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	return "STUB_RUNS=" + p
}

// filterOutput runs ci-changes.sh with one flag and returns what it prints.
func filterOutput(t *testing.T, flag string) string {
	t.Helper()
	c := exec.Command("bash", "ci-changes.sh", flag)
	c.Stdin = strings.NewReader("")
	out, err := c.Output()
	if err != nil {
		t.Fatal(err)
	}
	return string(out)
}

// A queue commit whose tree a green run of the same pull request already tested runs no test
// group (#3030): main has not moved since that run, so the files are the ones it passed on. Any
// other queue commit selects groups from its diff with main: a group that holds a pull request
// queued ahead, a main that moved after the run, no record of the tree, or a failed lookup.
func TestCIChangesMergeGroupReusesAGreenPullRequestRunOnTheSameTree(t *testing.T) {
	t.Parallel()
	needJQ(t)
	groups := changesStepScript(t, "Groups the change needs")
	recordStep := changesStepScript(t, "Record the base this run tests")
	filter, err := os.ReadFile("ci-changes.sh")
	if err != nil {
		t.Fatal(err)
	}
	bin := reuseStub(t)
	dir := t.TempDir()
	env := append(os.Environ(),
		"GIT_AUTHOR_NAME=t", "GIT_AUTHOR_EMAIL=t@example.com",
		"GIT_COMMITTER_NAME=t", "GIT_COMMITTER_EMAIL=t@example.com",
		"GIT_CONFIG_GLOBAL=/dev/null", "GIT_CONFIG_NOSYSTEM=1",
		"PATH="+bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	r := lastGreenRepo{t, dir, env}
	if err := os.MkdirAll(filepath.Join(dir, "scripts"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "scripts", "ci-changes.sh"), filter, 0o755); err != nil {
		t.Fatal(err)
	}

	r.git("init", "-q", "-b", "main")
	base := r.commit("base.go")
	r.git("checkout", "-q", "-b", "pr")
	head := r.commit("ours.go")
	r.git("checkout", "-q", "-b", "ahead", base)
	ahead := r.commit("ahead.go")
	r.git("checkout", "-q", "main")
	moved := r.commit("moved.go")

	// The pull request's green run tested the merge of head into base, and recorded it.
	r.mergeOf(base, head)
	r.step(recordStep)
	tested := filepath.Join(t.TempDir(), "tested")
	if err := os.Rename(filepath.Join(dir, "ci-base", "ci-base.txt"), tested); err != nil {
		t.Fatal(err)
	}
	other := filepath.Join(t.TempDir(), "other")
	if err := os.WriteFile(other, []byte("base="+base+"\nhead="+head+"\ntree=0000000000000000000000000000000000000000\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	oldRecord := filepath.Join(t.TempDir(), "old")
	if err := os.WriteFile(oldRecord, []byte("base="+base+"\nhead="+head+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// queueCommit builds the commit the queue tests for this pull request on top of on: the
	// squash of head onto it, one commit whose tree is the merge's.
	queueCommit := func(on string) string {
		r.mergeOf(on, head)
		tree := r.git("rev-parse", "HEAD^{tree}")
		return r.git("commit-tree", tree, "-p", on, "-m", "squash")
	}
	green := stubRuns(t, map[string]any{"id": 42, "head_sha": head, "event": "pull_request"})
	none := filterOutput(t, "--none")
	// The head's own tree: a queue commit on base has it, one on ahead or moved does not.
	headTree := "STUB_PR_TREE=" + r.git("rev-parse", head+"^{tree}")
	// GitHub acts on a workflow command only at the start of a line.
	missed := regexp.MustCompile(`(?m)^::warning::merge-queue reuse missed for #7`)
	// A green run of the same head from another event is listed first: only a pull_request run's
	// record may be reused, so the reuse below must still name run 42.
	greenAndPush := stubRuns(t,
		map[string]any{"id": 41, "head_sha": head, "event": "push"},
		map[string]any{"id": 42, "head_sha": head, "event": "pull_request"})

	// More lines a case's log must hold: each failed lookup is named as failed, not as empty,
	// and a warning points to the lookup errors exactly when there are some.
	also := map[string][]string{
		"the record names another tree": {"recorded that tree\n"},
		"only the every-run listing fails": {"conclusion):\n  unknown (lookup failed)\n",
			"recorded that tree (lookup errors below)\n", "the lookups reported: HTTP 502: all runs unavailable"},
		"no green run of this head":     {"green pull_request runs of " + head + ": none\n", "conclusion):\n  none\n"},
		"the pull request lookup fails": {"pull request #7: head unknown (lookup failed)"},
		"the commit lookup fails":       {"tree of " + head + ": unknown (lookup failed)"},
		"the run lookup fails": {"green pull_request runs of " + head + ": unknown (lookup failed)",
			"conclusion):\n  unknown (lookup failed)\n", "lookup failed (lookup errors below)\n",
			"the lookups reported: HTTP 502: run list unavailable"},
	}

	// warn: the queue commit has the head's tree but no run was reused, so the job warns (#3056).
	// log: a line the job prints about the lookup, naming the step that found nothing.
	for _, c := range []struct {
		name       string
		on, mqBase string
		env        []string
		reuse      bool
		changed    string
		warn       bool
		log        string
	}{
		{"main has not moved since the green run", base, base,
			[]string{greenAndPush, "STUB_RECORD_41=" + tested, "STUB_RECORD_42=" + tested}, true, "", false, "run 42: recorded tree "},
		{"a pull request queued ahead", ahead, base,
			[]string{green, "STUB_RECORD_42=" + tested}, false, "ahead.go ours.go", false, "run 42: recorded tree "},
		{"main moved after the green run", moved, moved,
			[]string{green, "STUB_RECORD_42=" + tested}, false, "ours.go", false, "run 42: recorded tree "},
		{"the record names another tree", base, base,
			[]string{green, "STUB_RECORD_42=" + other}, false, "ours.go", true, "none of its green runs (42) recorded that tree"},
		{"a record from before trees were recorded", base, base,
			[]string{green, "STUB_RECORD_42=" + oldRecord}, false, "ours.go", true, "run 42: recorded tree none"},
		{"the run that recorded this tree failed", base, base,
			[]string{stubRuns(t, map[string]any{"id": 42, "head_sha": head, "event": "pull_request", "conclusion": "failure"}), "STUB_RECORD_42=" + tested}, false, "ours.go", true, "  42 pull_request null failure"},
		{"the green run has no record", base, base,
			[]string{green}, false, "ours.go", true, "1 of its green runs (42) had a ci-base record that could not be read"},
		{"no green run of this head", base, base,
			[]string{stubRuns(t, map[string]any{"id": 42, "head_sha": ahead, "event": "pull_request"}), "STUB_RECORD_42=" + tested}, false, "ours.go", true, "the lookup returned no green pull_request run of it"},
		{"the pull request lookup fails", base, base,
			[]string{green, "STUB_RECORD_42=" + tested, "STUB_PR_FAIL=1"}, false, "ours.go", false, "\n::warning::merge-queue reuse not checked for #7: the pull request lookup failed\n"},
		{"the run lookup fails", base, base,
			[]string{green, "STUB_RECORD_42=" + tested, "STUB_LIST_FAIL=1"}, false, "ours.go", true, "but the green-run lookup failed"},
		{"only the every-run listing fails", base, base,
			[]string{green, "STUB_RECORD_42=" + other, "STUB_ALL_RUNS_FAIL=1"}, false, "ours.go", true, "run 42: recorded tree 0000000000000000000000000000000000000000"},
		{"the commit lookup fails", base, base,
			[]string{green, "STUB_RECORD_42=" + other, "STUB_PR_TREE="}, false, "ours.go", false, "\n::warning::merge-queue reuse not checked for #7: the commit lookup of " + head + " failed\n"},
		{"a branch that is not a queue branch", base, base,
			[]string{green, "STUB_RECORD_42=" + tested, "MQ_HEAD_REF=refs/heads/main"}, false, "ours.go", false, ""},
	} {
		q := queueCommit(c.on)
		r.git("checkout", "-q", "--detach", q)
		out := r.step(groups, append([]string{
			"EVENT=merge_group", "PATHS_INPUT=", "HEAD_REF=", "HEAD_REPO=", "FULL=false", "DRAFT=",
			"MQ_BASE=" + c.mqBase, "MQ_HEAD=" + q, "MQ_HEAD_REF=refs/heads/gh-readonly-queue/main/pr-7-" + c.mqBase,
			"STUB_PR_HEAD=" + head, headTree, "GITHUB_REPOSITORY=o/r", "RUNNER_TEMP=" + t.TempDir(),
			"GITHUB_OUTPUT=" + filepath.Join(t.TempDir(), "out"),
		}, c.env...)...)
		if missed.MatchString(out) != c.warn {
			t.Errorf("%s: warned %v, want %v\n%s", c.name, missed.MatchString(out), c.warn, out)
		}
		for _, l := range append([]string{c.log}, also[c.name]...) {
			if !strings.Contains(out, l) {
				t.Errorf("%s: no log line %q\n%s", c.name, l, out)
			}
		}
		changed, err := os.ReadFile(filepath.Join(dir, "changed.txt"))
		if err != nil {
			t.Fatal(err)
		}
		selected, err := os.ReadFile(filepath.Join(dir, "groups.txt"))
		if err != nil {
			t.Fatal(err)
		}
		if c.reuse {
			if string(selected) != none || !strings.Contains(out, "green run 42 tested this tree") {
				t.Errorf("%s: groups\n%s\nwant none (ci-changes.sh --none)\n%s", c.name, selected, out)
			}
			continue
		}
		if string(selected) == none || strings.Join(strings.Fields(string(changed)), " ") != c.changed {
			t.Errorf("%s: changed paths %q with groups\n%s\nwant %q, selected from the diff\n%s", c.name, changed, selected, c.changed, out)
		}
	}
}

// A push to main whose commit the merge queue tested and passed runs no test group, only
// cache-warm (#3030): the queue moves main to the commit it tested. Any other push runs every
// group.
func TestCIChangesPushSkipsTheTestsTheMergeQueuePassed(t *testing.T) {
	t.Parallel()
	needJQ(t)
	groups := changesStepScript(t, "Groups the change needs")
	filter, err := os.ReadFile("ci-changes.sh")
	if err != nil {
		t.Fatal(err)
	}
	bin := reuseStub(t)
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, "scripts"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "scripts", "ci-changes.sh"), filter, 0o755); err != nil {
		t.Fatal(err)
	}
	r := lastGreenRepo{t, dir, append(os.Environ(), "PATH="+bin+string(os.PathListSeparator)+os.Getenv("PATH"))}
	const sha = "fae55d85e3365769ef46268fdf110046938e99b4"
	none, all := filterOutput(t, "--none"), filterOutput(t, "--all")

	for _, c := range []struct {
		name string
		env  []string
		want string
	}{
		{"the queue's run passed on this commit",
			[]string{stubRuns(t, map[string]any{"id": 9, "head_sha": sha, "event": "merge_group"})}, none},
		{"the queue's run failed on this commit",
			[]string{stubRuns(t, map[string]any{"id": 9, "head_sha": sha, "event": "merge_group", "conclusion": "failure"})}, all},
		{"no queue run on this commit",
			[]string{stubRuns(t)}, all},
		{"a queue run on another commit",
			[]string{stubRuns(t, map[string]any{"id": 9, "head_sha": "1111111111111111111111111111111111111111", "event": "merge_group"})}, all},
		{"only a pull-request run on this commit",
			[]string{stubRuns(t, map[string]any{"id": 9, "head_sha": sha, "event": "pull_request"})}, all},
		{"the run lookup fails",
			[]string{stubRuns(t, map[string]any{"id": 9, "head_sha": sha, "event": "merge_group"}), "STUB_LIST_FAIL=1"}, all},
	} {
		out := r.step(groups, append([]string{
			"EVENT=push", "PATHS_INPUT=", "HEAD_REF=", "HEAD_REPO=", "FULL=false", "DRAFT=",
			"MQ_BASE=", "MQ_HEAD=", "MQ_HEAD_REF=", "GITHUB_SHA=" + sha, "GITHUB_REPOSITORY=o/r", "RUNNER_TEMP=" + t.TempDir(),
			"GITHUB_OUTPUT=" + filepath.Join(t.TempDir(), "out"),
		}, c.env...)...)
		got, err := os.ReadFile(filepath.Join(dir, "groups.txt"))
		if err != nil {
			t.Fatal(err)
		}
		if string(got) != c.want {
			t.Errorf("%s: groups\n%s\nwant\n%s\n%s", c.name, got, c.want, out)
		}
	}
}
