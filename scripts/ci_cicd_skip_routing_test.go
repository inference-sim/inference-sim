package scripts_test

import (
	"os"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// #2847: a docs-only PR used to schedule every `test (...)` entry onto the scarce self-hosted
// pool, where each waited for a runner and then skipped its steps in seconds. Each test job now
// routes an entry whose change-filter group is off to a hosted `ubuntu-latest` runner (quick to
// get, and skipping costs seconds there), keeping the self-hosted selection only when the group
// is on. This pins that routing on every `test (...)` job so a plain self-hosted `runs-on` can't
// creep back and re-fill the pool with skip-only waits.
func TestCICDSkipOnlyTestJobsRouteToHostedRunners(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile("../.github/workflows/ci.yml")
	if err != nil {
		t.Fatal(err)
	}
	var wf struct {
		Jobs map[string]struct {
			RunsOn string `yaml:"runs-on"`
		} `yaml:"jobs"`
	}
	if err := yaml.Unmarshal(raw, &wf); err != nil {
		t.Fatal(err)
	}
	// Matrix jobs key on the per-entry flag; the single jobs key on the fixed group(s) that gate
	// their steps. test-workload-cmd verifies two groups and does real work when either is on, so
	// both must be off before it is sent to a hosted runner.
	cases := map[string][]string{
		"test":             {"needs.changes.outputs[matrix.flag] != 'true' && 'ubuntu-latest'"},
		"test-shards":      {"needs.changes.outputs[matrix.flag] != 'true' && 'ubuntu-latest'"},
		"test-llmd-shards": {"needs.changes.outputs[matrix.flag] != 'true' && 'ubuntu-latest'"},
		"test-kernelmodel": {"needs.changes.outputs.vllm != 'true' && 'ubuntu-latest'"},
		"test-llmd":        {"needs.changes.outputs.llmd != 'true' && 'ubuntu-latest'"},
		"test-workload-cmd": {
			"needs.changes.outputs.workload != 'true'",
			"needs.changes.outputs.cmd != 'true'",
			"'ubuntu-latest'",
		},
	}
	for job, wants := range cases {
		j, ok := wf.Jobs[job]
		if !ok {
			t.Errorf("job %q missing from ci.yml — the test-job set changed; update the #2847 routing and this test together", job)
			continue
		}
		for _, want := range wants {
			if !strings.Contains(j.RunsOn, want) {
				t.Errorf("job %q does not route off-group entries to a hosted runner (#2847): missing %q in\n  runs-on: %s", job, want, j.RunsOn)
			}
		}
	}
}
