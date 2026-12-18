package cmd

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
)

func TestRunCmd_WarnsOnceForEachSkippedRuleFinding(t *testing.T) {
	const rule = "max-model-len-within-context-window"
	window := func(role, length string) scenarioEdit {
		return setField("Deployment", length, "pools", "role="+role, "engine", "max_model_len")
	}
	pd := filepath.Join(pdScenarios, "glm-5-h200-3p1d-ib.yaml")
	long := colocatedVariant(t, window("colocated", "131073"))
	for _, tc := range []struct {
		name, dir, role string
		want            int
		extra           []string
	}{
		{"at the model window", colocatedVariant(t, window("colocated", "131072")), "colocated", 0, nil},
		{"past the model window", long, "colocated", 1, nil},
		{"five replications", long, "colocated", 1, []string{"--replications", "5", "--max-replications", "5"}},
		{"both pools exceed the window", withPDRouter(t, writeVariant(t, pd,
			window("prefill", "202753"), window("decode", "202753"))), "decode", 2, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			args := []string{"run", "--scenarios", tc.dir, "--scenario", "variant.yaml",
				"--num-requests", "2", "--rate", "4", "--seed", "1"}
			stdout, stderr, err := runKernelCLI(t, append(args, tc.extra...)...)
			if err != nil || !completedIs(stdout, 2) {
				t.Fatalf("run did not complete both requests: %v\n%s", err, stderr)
			}
			var doc struct {
				Reports struct {
					Kernel map[string]sim.KernelPoolProvenance
				}
			}
			if err := json.Unmarshal([]byte(stdout), &doc); err != nil {
				t.Fatal(err)
			}
			report, ok := doc.Reports.Kernel[tc.role]
			if !ok {
				t.Fatalf("missing kernel report for %s", tc.role)
			}
			var findings int
			for _, f := range report.SkippedRuleFindings {
				if f.Rule == rule {
					findings++
				}
				var warnings int
				for line := range strings.SplitSeq(stderr, "\n") {
					if strings.Contains(line, "level=warning") && strings.Contains(line, f.Rule) && strings.Contains(line, f.Message) {
						warnings++
					}
				}
				if warnings != 1 {
					t.Errorf("%s: got %d warnings with rule %q and message %q, want one", tc.role, warnings, f.Rule, f.Message)
				}
			}
			if findings != tc.want || strings.Count(stderr, rule) != tc.want {
				t.Errorf("want %d %s findings in both the report and stderr, got %d in the report\n%s", tc.want, rule, findings, stderr)
			}
		})
	}
}
