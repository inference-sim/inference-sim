package scripts_test

import (
	"os"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// #3054: the claude-md-size job reads only CLAUDE.md and scripts/claude-md-size.sh, yet a full
// checkout of the ~800 MB repository (history plus the large binary testdata) stalled past the
// job's cap on a busy self-hosted pod. That failed the gate (which needs claude-md-size) and
// dropped merge-queue entries. The fix is a sparse, blob-filtered checkout: cone mode includes the
// repository-root files (CLAUDE.md) plus the listed scripts/ tree (claude-md-size.sh), so the fetch
// is tiny. This pins that the checkout stays sparse, so a slow full clone cannot re-break the gate.
func TestClaudeMdSizeChecksOutSparsely(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile("../.github/workflows/ci.yml")
	if err != nil {
		t.Fatal(err)
	}
	var wf struct {
		Jobs map[string]struct {
			Steps []struct {
				Name string            `yaml:"name"`
				Uses string            `yaml:"uses"`
				With map[string]string `yaml:"with"`
			} `yaml:"steps"`
		} `yaml:"jobs"`
	}
	if err := yaml.Unmarshal(raw, &wf); err != nil {
		t.Fatal(err)
	}
	job, ok := wf.Jobs["claude-md-size"]
	if !ok {
		t.Fatal("job claude-md-size missing from ci.yml")
	}
	var checkout *struct {
		Name string            `yaml:"name"`
		Uses string            `yaml:"uses"`
		With map[string]string `yaml:"with"`
	}
	for i := range job.Steps {
		if strings.HasPrefix(job.Steps[i].Uses, "actions/checkout@") {
			checkout = &job.Steps[i]
			break
		}
	}
	if checkout == nil {
		t.Fatal("claude-md-size has no actions/checkout step")
	}
	// The sparse set must include scripts/ (which holds claude-md-size.sh); CLAUDE.md is a
	// repository-root file, included by cone mode. Without it the full ~800 MB clone returns and
	// can time out the gate again (#3054).
	sc := checkout.With["sparse-checkout"]
	if !strings.Contains(sc, "scripts") {
		t.Errorf("claude-md-size checkout sparse-checkout = %q, want it to include \"scripts\" so the gate cannot time out on a full clone (#3054)", sc)
	}
}
