package scripts_test

import (
	"os"
	"os/exec"
	"path/filepath"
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
