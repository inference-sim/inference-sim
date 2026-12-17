package scripts_test

import (
	"os"
	"testing"

	"gopkg.in/yaml.v3"
)

// The merge queue (#3010) merges only when every check main's ruleset requires reports on the
// queue commit. So each workflow that reports a required check runs on merge_group, and two
// queue runs never share a concurrency group, where one would cancel the other. The blis checks
// run in the queue on the queue commit, since the queue commit is the tree that merges.

// The workflow of each check main's ruleset requires.
var requiredCheckWorkflows = map[string][]string{
	"ci.yml":            {"build", "lint", "required", "test (...)"},
	"gofmt.yml":         {"gofmt-all"},
	"golden-change.yml": {"statement"},
	"blis.yml":          {"pr / blis checks"},
	"private-names.yml": {"scan"},
}

// queueRun is a merge-group run of the queue entry for pull request n.
func queueRun(n string) ghEvent {
	return ghEvent{names: map[string]string{
		"github.event_name":                  "merge_group",
		"github.event.pull_request.number":   "",
		"github.event.pull_request.head.sha": "",
		"github.event.pull_request.base.sha": "",
		"github.event.merge_group.head_sha":  "head" + n,
		"github.event.merge_group.base_sha":  "base",
		"github.ref":                         "refs/heads/gh-readonly-queue/main/pr-" + n + "-base",
		"github.run_id":                      "10" + n,
		"github.workflow":                    "wf",
	}}
}

func TestEveryRequiredCheckRunsInTheMergeQueue(t *testing.T) {
	t.Parallel()
	for file, checks := range requiredCheckWorkflows {
		raw, err := os.ReadFile("../.github/workflows/" + file)
		if err != nil {
			t.Fatal(err)
		}
		var wf struct {
			On          map[string]any `yaml:"on"`
			Concurrency struct {
				Group string `yaml:"group"`
			} `yaml:"concurrency"`
		}
		if err := yaml.Unmarshal(raw, &wf); err != nil {
			t.Fatal(err)
		}
		if _, ok := wf.On["merge_group"]; !ok {
			t.Errorf("%s reports %v, which main requires, but has no merge_group trigger: the queue would wait for checks that never report", file, checks)
		}
		if g := wf.Concurrency.Group; g != "" {
			if a, b := evalExpr(t, g, queueRun("1")), evalExpr(t, g, queueRun("2")); a == b {
				t.Errorf("%s: two queue runs share the concurrency group %q, so one cancels the other", file, a)
			}
		}
	}
}

func TestTheBlisChecksRunOnTheQueueCommit(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile("../.github/workflows/shared-pr-checks.yml")
	if err != nil {
		t.Fatal(err)
	}
	var wf struct {
		Jobs map[string]struct {
			If  string            `yaml:"if"`
			Env map[string]string `yaml:"env"`
		} `yaml:"jobs"`
	}
	if err := yaml.Unmarshal(raw, &wf); err != nil {
		t.Fatal(err)
	}
	job, ok := wf.Jobs["checks"]
	if !ok {
		t.Fatal("shared-pr-checks.yml has no checks job")
	}
	ev := queueRun("1")
	if !editTruthy(evalExpr(t, "${{ "+job.If+" }}", ev)) {
		t.Errorf("the checks job is skipped in a merge group (if: %s), so a combination that fails it can merge", job.If)
	}
	if got := evalExpr(t, job.Env["HEAD"], ev); got != "head1" {
		t.Errorf("HEAD in a merge group is %q, want the queue commit (merge_group.head_sha)", got)
	}
	if got := evalExpr(t, job.Env["PR"], ev); got != "" {
		t.Errorf("PR in a merge group is %q; the commit policy, which needs a pull request, must skip", got)
	}
}
