package scripts_test

import (
	"encoding/json"
	"os"
	"regexp"
	"sort"
	"testing"
)

// oracle-sglang.yml's oracle-run job is a matrix: `runs` steps gated by the matching
// `if: contains(matrix.runs, '<name>')`. The matrix.include literal itself is one of two JSON
// arrays fromJSON picks between (inputs.parallel's four-job layout, or the default one-job-a-part
// layout). These tests read the raw YAML, as scripts/ci_runners_test.go already does for ci.yml,
// rather than evaluating the GitHub Actions expression.

type oracleSglangMatrixEntry struct {
	Name  string   `json:"name"`
	Runs  []string `json:"runs"`
	Parts string   `json:"parts"`
}

// oracleSglangMatrices returns the fromJSON literal for inputs.parallel true (the four-job
// layout) and the one for false (one job a part, hosted or a scale set's pod of that size).
func oracleSglangMatrices(t *testing.T) (parallel, oneAPart []oracleSglangMatrixEntry) {
	t.Helper()
	raw, err := os.ReadFile("../.github/workflows/oracle-sglang.yml")
	if err != nil {
		t.Fatal(err)
	}
	parallelLit := regexp.MustCompile(`&& '(\[.+?\])'`).FindSubmatch(raw)
	oneAPartLit := regexp.MustCompile(`\|\| '(\[.+?\])'\) }}`).FindSubmatch(raw)
	if parallelLit == nil || oneAPartLit == nil {
		t.Fatal("oracle-sglang.yml's matrix.include no longer has the two fromJSON literals this test parses")
	}
	if err := json.Unmarshal(parallelLit[1], &parallel); err != nil {
		t.Fatalf("parsing the inputs.parallel matrix literal: %v", err)
	}
	if err := json.Unmarshal(oneAPartLit[1], &oneAPart); err != nil {
		t.Fatalf("parsing the one-job-a-part matrix literal: %v", err)
	}
	return parallel, oneAPart
}

// oracleSglangStepGateGroups returns, for every oracle-run step with an `if:` line naming one or
// more `contains(matrix.runs, '<name>')`, the names that single step is gated on.
func oracleSglangStepGateGroups(t *testing.T) [][]string {
	t.Helper()
	raw, err := os.ReadFile("../.github/workflows/oracle-sglang.yml")
	if err != nil {
		t.Fatal(err)
	}
	ifLine := regexp.MustCompile(`(?m)^[ \t]*if:.*$`)
	gated := regexp.MustCompile(`contains\(matrix\.runs, '([a-z0-9-]+)'\)`)
	var groups [][]string
	for _, line := range ifLine.FindAll(raw, -1) {
		var names []string
		for _, m := range gated.FindAllSubmatch(line, -1) {
			names = append(names, string(m[1]))
		}
		if len(names) > 0 {
			groups = append(groups, names)
		}
	}
	if len(groups) == 0 {
		t.Fatal("found no `if: contains(matrix.runs, ...)` step gate in oracle-sglang.yml")
	}
	return groups
}

func entryNamed(entries []oracleSglangMatrixEntry, name string) *oracleSglangMatrixEntry {
	for i := range entries {
		if entries[i].Name == name {
			return &entries[i]
		}
	}
	return nil
}

func sortedUnique(items []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, s := range items {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	sort.Strings(out)
	return out
}

// cache, mamba and sched-mamba-spec were one job (cache) until #2793; the one-job-a-part layout
// (hosted, or a scale set's pod of that size) now gives each its own job, so a push's cheap shards
// get a verdict without waiting on the slowest of the three.
func TestOracleSglangCacheMambaSchedMambaSpecAreSeparateJobsOneAPart(t *testing.T) {
	_, oneAPart := oracleSglangMatrices(t)
	for _, c := range []struct {
		job  string
		runs string
	}{
		{"cache", "cache"},
		{"mamba", "mamba"},
		{"sched-mamba-spec", "sched-mamba-spec"},
	} {
		e := entryNamed(oneAPart, c.job)
		if e == nil {
			t.Errorf("the one-job-a-part matrix has no job named %q", c.job)
			continue
		}
		if got := sortedUnique(e.Runs); len(got) != 1 || got[0] != c.runs {
			t.Errorf("job %q runs %v, want exactly [%q]", c.job, e.Runs, c.runs)
		}
	}
}

// With the input parallel, the three stay bundled into the one resolve-cache-hicache job: the
// four-job layout runs every part side by side within a job, so splitting them there would not
// save wall clock, only add jobs.
func TestOracleSglangCacheMambaSchedMambaSpecAreOneJobWhenParallel(t *testing.T) {
	parallel, _ := oracleSglangMatrices(t)
	var bundling []string
	for _, e := range parallel {
		has := func(name string) bool {
			for _, r := range e.Runs {
				if r == name {
					return true
				}
			}
			return false
		}
		if has("cache") && has("mamba") && has("sched-mamba-spec") {
			bundling = append(bundling, e.Name)
		}
	}
	if len(bundling) != 1 {
		t.Errorf("found %v jobs whose runs include cache, mamba and sched-mamba-spec together, want exactly one", bundling)
	}
}

// cache, mamba and sched-mamba-spec each gate at least one step on their own name alone, not
// sharing the one `cache` guard every one of their steps used before the split.
func TestOracleSglangCacheMambaSchedMambaSpecEachGateTheirOwnStep(t *testing.T) {
	groups := oracleSglangStepGateGroups(t)
	for _, name := range []string{"cache", "mamba", "sched-mamba-spec"} {
		found := false
		for _, g := range groups {
			if len(g) == 1 && g[0] == name {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("no step is gated on contains(matrix.runs, %q) alone", name)
		}
	}
}

// Every run-name any matrix job carries has a step gated on it, and every name a step's gate
// names is a run-name some job actually carries: neither matrix defines a job whose steps never
// run, and no gate waits on a run-name that no layout ever sets (a typo in either would otherwise
// only surface as a quietly-skipped or quietly-dead step, never a failure).
func TestOracleSglangRunNamesAndStepGatesMatch(t *testing.T) {
	parallel, oneAPart := oracleSglangMatrices(t)
	var fromMatrices []string
	for _, e := range parallel {
		fromMatrices = append(fromMatrices, e.Runs...)
	}
	for _, e := range oneAPart {
		fromMatrices = append(fromMatrices, e.Runs...)
	}
	groups := oracleSglangStepGateGroups(t)
	var fromGates []string
	for _, g := range groups {
		fromGates = append(fromGates, g...)
	}

	matrixSet, gateSet := sortedUnique(fromMatrices), sortedUnique(fromGates)
	inGate := map[string]bool{}
	for _, n := range gateSet {
		inGate[n] = true
	}
	inMatrix := map[string]bool{}
	for _, n := range matrixSet {
		inMatrix[n] = true
	}
	for _, n := range matrixSet {
		if !inGate[n] {
			t.Errorf("run-name %q appears in a job's runs but gates no step", n)
		}
	}
	for _, n := range gateSet {
		if !inMatrix[n] {
			t.Errorf("a step is gated on run-name %q, which no job's runs ever sets", n)
		}
	}
}
