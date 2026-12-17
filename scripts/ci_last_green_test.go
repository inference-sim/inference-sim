package scripts_test

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// The changes job reuses a previous green run on the pull request (it diffs only the commits
// pushed since) only when that run's own ci-base record says it tested the same base and the
// same head (#2908 §2). Anything else diffs the whole pull request: a green run whose base main
// has since moved past, a run with no record (older, expired, a fork's), or a failed lookup. A
// wrong reuse lets a merge result nobody tested go green, so every case is run here, through the
// workflow's own step scripts, in a throwaway repository with a stub gh.

// changesStepScript returns the run script of the named step of ci.yml's changes job.
func changesStepScript(t *testing.T, name string) string {
	t.Helper()
	raw, err := os.ReadFile("../.github/workflows/ci.yml")
	if err != nil {
		t.Fatal(err)
	}
	var wf struct {
		Jobs map[string]struct {
			Steps []struct {
				Name string `yaml:"name"`
				Run  string `yaml:"run"`
			} `yaml:"steps"`
		} `yaml:"jobs"`
	}
	if err := yaml.Unmarshal(raw, &wf); err != nil {
		t.Fatal(err)
	}
	for _, s := range wf.Jobs["changes"].Steps {
		if s.Name == name {
			if strings.Contains(s.Run, "${{") {
				t.Fatalf("step %q holds a ${{ }} expression, so it cannot be run outside a workflow; pass the value through env", name)
			}
			return s.Run
		}
	}
	t.Fatalf("ci.yml's changes job has no step %q", name)
	return ""
}

type lastGreenRepo struct {
	t   *testing.T
	dir string
	env []string
}

func (r lastGreenRepo) git(args ...string) string {
	r.t.Helper()
	c := exec.Command("git", args...)
	c.Dir = r.dir
	c.Env = r.env
	out, err := c.CombinedOutput()
	if err != nil {
		r.t.Fatalf("git %v: %v\n%s", args, err, out)
	}
	return strings.TrimSpace(string(out))
}

func (r lastGreenRepo) commit(file string) string {
	r.t.Helper()
	if err := os.WriteFile(filepath.Join(r.dir, file), []byte(file+"\n"), 0o644); err != nil {
		r.t.Fatal(err)
	}
	r.git("add", file)
	r.git("commit", "-q", "-m", file)
	return r.git("rev-parse", "HEAD")
}

// mergeOf checks out the merge of base and head, the commit a pull request's run checks out.
func (r lastGreenRepo) mergeOf(base, head string) {
	r.t.Helper()
	r.git("checkout", "-q", "--detach", base)
	r.git("merge", "-q", "--no-ff", "-m", "merge", head)
}

// step runs a step script at the checked-out commit with extra environment, the way the runner
// does (bash -e -o pipefail), and returns its combined output.
func (r lastGreenRepo) step(script string, extra ...string) string {
	r.t.Helper()
	c := exec.Command("bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script)
	c.Dir = r.dir
	c.Env = append(append([]string{}, r.env...), extra...)
	out, err := c.CombinedOutput()
	if err != nil {
		r.t.Fatalf("step failed: %v\n%s", err, out)
	}
	return string(out)
}

func TestCIChangesReuseALastGreenRunOnlyWhenItRecordedTheSameBase(t *testing.T) {
	t.Parallel()
	needJQ(t)
	record := changesStepScript(t, "Record the base this run tests")
	groups := changesStepScript(t, "Groups the change needs")

	dir := t.TempDir()
	tmp := t.TempDir()
	bin := t.TempDir()
	env := append(os.Environ(),
		"GIT_AUTHOR_NAME=t", "GIT_AUTHOR_EMAIL=t@example.com",
		"GIT_COMMITTER_NAME=t", "GIT_COMMITTER_EMAIL=t@example.com",
		"GIT_CONFIG_GLOBAL=/dev/null", "GIT_CONFIG_NOSYSTEM=1",
		"PATH="+bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	r := lastGreenRepo{t, dir, env}

	// The step runs scripts/ci-changes.sh from the checkout; it is untracked here, so it never
	// shows up in a diff between commits.
	filter, err := os.ReadFile("ci-changes.sh")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "scripts"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "scripts", "ci-changes.sh"), filter, 0o755); err != nil {
		t.Fatal(err)
	}

	// A stub gh. The run lookup (api .../workflows/ci.yml/runs) applies the step's own --jq to
	// the runs in STUB_RUNS, as gh does; STUB_LIST_FAIL fails it. `run download <id>` copies
	// STUB_RECORD_<id> into the -D directory and fails when there is none. The lookup of one run
	// (api .../actions/runs/<id>) answers as GitHub does for a run's pull_requests: from the pull
	// request as it is now, so it names the current base (STUB_PR_BASE) whatever base the run
	// tested. A check that trusted that field would reuse the stale green run below.
	stub := `#!/usr/bin/env bash
set -eu
jqexpr=""; args=("$@"); for i in "${!args[@]}"; do if [ "${args[$i]}" = --jq ]; then jqexpr=${args[$((i+1))]}; fi; done
case "$1" in
  api)
    case "$*" in
      */workflows/ci.yml/runs*) [ -z "${STUB_LIST_FAIL:-}" ] || exit 1; jq -r "$jqexpr" "$STUB_RUNS" ;;
      */actions/runs/*) echo "$STUB_PR_BASE" ;;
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

	r.git("init", "-q", "-b", "main")
	a := r.commit("base.go")
	r.git("checkout", "-q", "-b", "pr")
	p1 := r.commit("first.go")
	p2 := r.commit("second.go")
	r.git("checkout", "-q", "main")

	// What a run records, by the workflow's own record step, at a given base.
	recordAt := func(base, head, name string) string {
		r.mergeOf(base, head)
		r.step(record)
		dst := filepath.Join(tmp, name)
		if err := os.Rename(filepath.Join(dir, "ci-base", "ci-base.txt"), dst); err != nil {
			t.Fatal(err)
		}
		return dst
	}
	staleRecord := recordAt(a, p1, "stale")
	r.git("checkout", "-q", "main")
	b := r.commit("main-moved.go")
	sameRecord := recordAt(b, p1, "same")

	type run struct {
		sha, repo, branch string
		id                int
	}
	runs := func(rs ...run) string {
		t.Helper()
		var wf []map[string]any
		for _, r := range rs {
			wf = append(wf, map[string]any{"head_sha": r.sha, "id": r.id, "head_branch": r.branch,
				"head_repository": map[string]any{"full_name": r.repo}})
		}
		raw, err := json.Marshal(map[string]any{"workflow_runs": wf})
		if err != nil {
			t.Fatal(err)
		}
		p := filepath.Join(t.TempDir(), "runs.json")
		if err := os.WriteFile(p, raw, 0o644); err != nil {
			t.Fatal(err)
		}
		return "STUB_RUNS=" + p
	}
	runGroups := func(extra ...string) []string {
		t.Helper()
		r.mergeOf(b, p2)
		out := r.step(groups, append([]string{
			"EVENT=pull_request", "PATHS_INPUT=", "GH_TOKEN=x", "HEAD_REF=pr", "HEAD_REPO=o/r", "FULL=false",
			"GITHUB_REPOSITORY=o/r", "STUB_PR_BASE=" + b, "RUNNER_TEMP=" + t.TempDir(), "GITHUB_OUTPUT=" + filepath.Join(t.TempDir(), "out"),
		}, extra...)...)
		raw, err := os.ReadFile(filepath.Join(dir, "changed.txt"))
		if err != nil {
			t.Fatalf("no changed.txt: %v\n%s", err, out)
		}
		return strings.Fields(string(raw))
	}
	whole := []string{"first.go", "second.go"}
	ours := run{p1, "o/r", "pr", 42}

	for _, c := range []struct {
		name string
		env  []string
		want []string
	}{
		{"a green run that recorded this base reuses it",
			[]string{runs(ours), "STUB_RECORD_42=" + sameRecord}, []string{"second.go"}},
		{"a green run that tested an older base does not",
			[]string{runs(ours), "STUB_RECORD_42=" + staleRecord}, whole},
		{"a green run with no record does not",
			[]string{runs(ours)}, whole},
		{"a failed run lookup does not",
			[]string{runs(ours), "STUB_RECORD_42=" + sameRecord, "STUB_LIST_FAIL=1"}, whole},
		{"no green run does not",
			[]string{runs(), "STUB_RECORD_42=" + sameRecord}, whole},
		{"a fork's newer green run on a branch of the same name is not this pull request's",
			[]string{runs(run{p1, "fork/r", "pr", 99}, ours), "STUB_RECORD_99=" + sameRecord, "STUB_RECORD_42=" + staleRecord}, whole},
	} {
		if got := runGroups(c.env...); strings.Join(got, " ") != strings.Join(c.want, " ") {
			t.Errorf("%s: changed paths %v, want %v", c.name, got, c.want)
		}
	}

	// The record names the base, the head and the tree the run tested.
	rec, err := os.ReadFile(sameRecord)
	if err != nil {
		t.Fatal(err)
	}
	r.mergeOf(b, p1)
	if want := "base=" + b + "\nhead=" + p1 + "\ntree=" + r.git("rev-parse", "HEAD^{tree}") + "\n"; string(rec) != want {
		t.Errorf("record %q, want %q", rec, want)
	}
}
