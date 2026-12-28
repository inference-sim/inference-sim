package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

// D12: a submission's time is the merge time of the newest pull request that changed its
// file, so an attempt appended to a merged file takes its own, later time. A fake gh answers
// the API with a merge time per commit.
func TestASubmissionTakesTheTimeOfItsLastMerge(t *testing.T) {
	for _, tool := range []string{"bash", "git", "jq"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skip("no " + tool)
		}
	}
	script, err := filepath.Abs(filepath.Join("..", "..", "stewardship-times.sh"))
	if err != nil {
		t.Fatal(err)
	}
	repo, fake := t.TempDir(), t.TempDir()
	git := func(args ...string) string {
		t.Helper()
		cmd := exec.Command("git", append([]string{"-c", "user.name=example", "-c", "user.email=example@example.com"}, args...)...)
		cmd.Dir = repo
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
		return strings.TrimSpace(string(out))
	}
	file := "catalog/stewardship/attempts/example-npu-vllm-1/run-1.yaml"
	merge := func(content, mergedAt string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Join(repo, filepath.Dir(file)), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(repo, file), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		git("add", ".")
		git("commit", "-q", "-m", "attempts")
		if err := os.WriteFile(filepath.Join(fake, git("rev-parse", "HEAD")), []byte(mergedAt+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	git("init", "-q")
	merge("first\n", "2027-02-01T00:00:00Z")
	merge("first\nappended\n", "2027-03-10T00:00:00Z")
	// The fake prints what `gh api ... --jq` prints: no release, and a commit's merge time.
	gh := "#!/usr/bin/env bash\ncase \"$2\" in */commits/*/pulls) sha=${2#*/commits/}; cat \"" + fake + "/${sha%/pulls}\" ;; esac\n"
	bin := t.TempDir()
	if err := os.WriteFile(filepath.Join(bin, "gh"), []byte(gh), 0o755); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("bash", script)
	cmd.Dir = repo
	cmd.Env = append(os.Environ(), "PATH="+bin+string(os.PathListSeparator)+os.Getenv("PATH"), "GITHUB_REPOSITORY=example/repo")
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("stewardship-times.sh: %v", err)
	}
	p := filepath.Join(t.TempDir(), "times.json")
	if err := os.WriteFile(p, out, 0o644); err != nil {
		t.Fatal(err)
	}
	times, err := steward.LoadTimes(p)
	if err != nil {
		t.Fatal(err)
	}
	shallow := filepath.Join(t.TempDir(), "shallow")
	git("clone", "-q", "--depth", "1", "file://"+repo, shallow)
	cmd = exec.Command("bash", script)
	cmd.Dir = shallow
	cmd.Env = append(os.Environ(), "PATH="+bin+string(os.PathListSeparator)+os.Getenv("PATH"), "GITHUB_REPOSITORY=example/repo")
	if out, err := cmd.CombinedOutput(); err == nil || !strings.Contains(string(out), "shallow") {
		t.Errorf("a shallow checkout was read: %v\n%s", err, out)
	}
	if len(times.Submissions) != 1 || times.Submissions[0].File != strings.TrimPrefix(file, "catalog/") || times.Submissions[0].At != "2027-03-10T00:00:00Z" {
		t.Errorf("submissions %+v, want %s at its last merge, 2027-03-10", times.Submissions, file)
	}

	// The release-grids job checks out the tag with main's attempts and dates them against main
	// (REV): an attempt merged after the tag has a time, and none is backdated to the tag.
	branch := git("rev-parse", "--abbrev-ref", "HEAD")
	git("tag", "v1.1.0", "HEAD~1")
	merge("first\nappended\nafter the tag\n", "2027-04-01T00:00:00Z")
	git("checkout", "-q", "--detach", "v1.1.0")
	git("checkout", "-q", branch, "--", "catalog/stewardship")
	cmd = exec.Command("bash", script)
	cmd.Dir = repo
	cmd.Env = append(os.Environ(), "PATH="+bin+string(os.PathListSeparator)+os.Getenv("PATH"), "GITHUB_REPOSITORY=example/repo", "REV="+branch)
	if out, err = cmd.Output(); err != nil {
		t.Fatalf("stewardship-times.sh at the tag: %v", err)
	}
	if !strings.Contains(string(out), `"at": "2027-04-01T00:00:00Z"`) {
		t.Errorf("at the tag, the attempt is not dated by its merge to main after the tag:\n%s", out)
	}
}
