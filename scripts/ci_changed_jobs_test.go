package scripts_test

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// scripts/ci-changed-jobs.sh narrows a ci.yml edit to the jobs whose block changed (#2993). It
// prints one `.github/workflows/ci.yml#job:<id>` per changed job, or the bare path (today's
// base_groups+structure behaviour) when it must fail closed: a top-level preamble change, an
// added/removed job, an infra-job change, or anything it can't parse. These tests pin both the
// narrowing and every fail-closed case, and (below) that the classifier map stays complete.

const toyCIYML = `name: CI
on:
  push:
permissions:
  contents: read
jobs:
  build:
    runs-on: ubuntu-latest
    timeout-minutes: 20
  test:
    runs-on: ubuntu-latest
  stack:
    runs-on: ubuntu-latest
  changes:
    runs-on: ubuntu-latest
`

func runChangedJobs(t *testing.T, base, head string) string {
	t.Helper()
	script, err := filepath.Abs("ci-changed-jobs.sh")
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	bp := filepath.Join(dir, "base.yml")
	hp := filepath.Join(dir, "head.yml")
	if err := os.WriteFile(bp, []byte(base), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(hp, []byte(head), 0o644); err != nil {
		t.Fatal(err)
	}
	out, err := exec.Command("bash", script, bp, hp).Output()
	if err != nil {
		t.Fatalf("ci-changed-jobs.sh: %v", err)
	}
	return strings.TrimSpace(string(out))
}

func TestCIChangedJobsNarrowsAndFailsClosed(t *testing.T) {
	t.Parallel()
	const bare = ".github/workflows/ci.yml"
	cases := []struct {
		name string
		head string
		want string
	}{
		{"unchanged (no job differs) fails closed", toyCIYML, bare},
		{"one job's block changed", strings.Replace(toyCIYML, "timeout-minutes: 20", "timeout-minutes: 30", 1), bare + "#job:build"},
		{"two jobs changed", strings.NewReplacer("timeout-minutes: 20", "timeout-minutes: 30", "  stack:\n    runs-on: ubuntu-latest", "  stack:\n    runs-on: ubuntu-latest\n    env: {X: '1'}").Replace(toyCIYML), bare + "#job:build\n" + bare + "#job:stack"},
		{"top-level preamble change fails closed", strings.Replace(toyCIYML, "contents: read", "contents: write", 1), bare},
		{"infra job (changes) change fails closed", strings.Replace(toyCIYML, "  changes:\n    runs-on: ubuntu-latest", "  changes:\n    runs-on: ubuntu-latest\n    env: {Y: '2'}", 1), bare},
		{"a job added fails closed", strings.Replace(toyCIYML, "  changes:", "  lint:\n    runs-on: ubuntu-latest\n  changes:", 1), bare},
		{"a job removed fails closed", strings.Replace(toyCIYML, "  stack:\n    runs-on: ubuntu-latest\n", "", 1), bare},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := runChangedJobs(t, toyCIYML, c.head); got != c.want {
				t.Errorf("got:\n%s\nwant:\n%s", got, c.want)
			}
		})
	}
}

// The classifier in ci-changes.sh must map every ci.yml job to its own group(s), or the job's
// edits would silently fall to the unknown fail-closed fallback — a job we "forgot". Every job id
// is therefore either in the helper's infra set (fail-closed by design) or produces a narrowing
// different from the fail-closed set. Adding a job without updating the map fails here.
func TestCIChangesJobMapCoversEveryJob(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile(filepath.Join("..", ".github", "workflows", "ci.yml"))
	if err != nil {
		t.Fatal(err)
	}
	var wf struct {
		Jobs map[string]yaml.Node `yaml:"jobs"`
	}
	if err := yaml.Unmarshal(raw, &wf); err != nil {
		t.Fatal(err)
	}
	// Mirrors the infra set in ci-changed-jobs.sh (these never reach the classifier — the helper
	// fails closed for them). Kept in sync with the helper by name.
	infra := map[string]bool{
		"changes": true, "gate": true, "required": true, "cache-warm": true,
		"cache-prune": true, "cache-warm-oracle": true, "nightly-report": true,
	}
	failClosed := sameSetKey(withoutGroups(groupsOf(strings.Join(ciGroups, " ")), "vllm", "sglang", "substrate"))
	for id := range wf.Jobs {
		if infra[id] {
			continue
		}
		got := sameSetKey(changesFor(t, nil, ".github/workflows/ci.yml#job:"+id))
		if got == failClosed {
			t.Errorf("job %q is not mapped in ci-changes.sh's #job:<id> classifier (falls to the unknown fail-closed arm); add it to the map or the infra set", id)
		}
	}
}

func sameSetKey(g []string) string { return strings.Join(g, " ") }
