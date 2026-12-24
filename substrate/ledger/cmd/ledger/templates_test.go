package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
	"github.com/inference-sim/inference-sim/substrate/ledger"
	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

// The steward's templates write what the jobs read: the fitting template a set and a
// pre-registration the gate draws a grid for, and the reference harness a numbered attempt
// at every configuration of the grid, a failed one included.
func TestTemplatesWriteWhatTheGateReads(t *testing.T) {
	if _, err := exec.LookPath("bash"); err != nil {
		t.Skip("no bash")
	}
	s := newStewardRun(t)
	bin := filepath.Join(t.TempDir(), "ledger")
	if out, err := exec.Command("go", "build", "-o", bin, ".").CombinedOutput(); err != nil {
		t.Fatalf("go build: %v\n%s", err, out)
	}
	templates, err := filepath.Abs(filepath.Join("..", "..", "templates"))
	if err != nil {
		t.Fatal(err)
	}
	template := func(name string, env []string, args ...string) {
		t.Helper()
		cmd := exec.Command("bash", append([]string{filepath.Join(templates, name)}, args...)...)
		cmd.Dir = s.root
		cmd.Env = append(os.Environ(), append(env, "LEDGER="+bin, "CATALOG=catalog", "GATES=registry/gates")...)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("%s: %v\n%s", name, err, out)
		}
	}

	id := "example-npu-vllm-step-1"
	template("fit.sh", []string{"VALIDATED=tpot_us", "RATIONALE=fitted to the fit units"},
		id, "example-npu", "vllm", "cost-model-example", s.fitUnit, "candidates/"+id+".yaml",
		"example_step_overhead=1150:us_per_step:calibrated")
	set, err := contracts.LoadCoefficientSet(s.path("candidates/" + id + ".yaml"))
	if err != nil {
		t.Fatal(err)
	}
	cands, _, err := ledger.LoadSteward(s.gates())
	if err != nil {
		t.Fatal(err)
	}
	if c := cands[id]; c == nil || ledger.CheckCandidateValues(c, set, &ledger.Published{Role: ledger.RoleFit, Units: []string{s.fitUnit}}) != nil {
		t.Fatalf("the fitting template's pre-registration %+v does not hold its set", c)
	}

	s.drawCandidate(id, "2027-01-10T00:00:00Z", s.times("draw", "2027-01-10T00:00:00Z", nil, nil))
	g := s.grid("example-npu-vllm-1")
	s.write("scratch/fingerprint.yaml", e2eFingerprint)
	// The benchmark fails at the grid's first configuration and measures the others.
	s.write("measure.sh", "#!/usr/bin/env bash\n[ \"$1\" != \""+g.Configurations[0].String()+"\" ] || { echo 'out of memory' >&2; exit 1; }\necho \"{\\\"config\\\": \\\"$1\\\"}\" > \"$2\"\n")
	if err := os.Chmod(s.path("measure.sh"), 0o755); err != nil {
		t.Fatal(err)
	}
	out := "catalog/" + steward.AttemptsDir + "/" + g.ID() + "/run-1.yaml"
	template("harness.sh", []string{"MEASURE=./measure.sh", "DATA=data"},
		g.ID(), e2eSource, "scratch/fingerprint.yaml", "sha256:"+strings.Repeat("1", 64), "https://data.example.com/npu", out)
	st := s.stewards()
	status, err := st.Status(g, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(status.Attempts) != len(g.Configurations) || len(status.Missing) != 1 || status.Missing[0] != g.Configurations[0] {
		t.Fatalf("%d attempts, missing %v", len(status.Attempts), status.Missing)
	}
	for _, j := range status.Attempts {
		failed := j.Attempt.Configuration == g.Configurations[0]
		if j.Class != steward.Valid || j.Attempt.Number != 1 || (j.Attempt.Outcome == stewardship.OutcomeFailed) != failed {
			t.Errorf("%s: %s attempt %d, %s", j.Attempt.Configuration, j.Class, j.Attempt.Number, j.Attempt.Outcome)
		}
		if failed && j.Attempt.Reason != "out of memory" {
			t.Errorf("the failed attempt's reason is %q", j.Attempt.Reason)
		}
		if !failed {
			if _, err := os.Stat(s.path("data/" + filepath.Base(j.Attempt.Data.URL))); err != nil {
				t.Errorf("the data of %s is not kept for upload: %v", j.Attempt.Configuration, err)
			}
		}
	}
}
