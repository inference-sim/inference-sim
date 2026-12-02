package cmd

// A Result row states when the engine preempted its request: preemptions and preempted_at_us.

import (
	"os"
	"path/filepath"
	"regexp"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

// preemptingRun runs the fixture scenario with its KV pool shrunk by lowering
// gpu_memory_utilization, under a burst of long requests that cannot all be held at once, so
// the engine preempts.
func preemptingRun(t *testing.T, extra ...string) string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(testScenariosDir(t), kernelTestScenario))
	if err != nil {
		t.Fatal(err)
	}
	re := regexp.MustCompile(`(?m)^(\s*max_model_len: \d+)$`)
	if !re.Match(raw) {
		t.Fatalf("%s states no max_model_len to put the pool size after", kernelTestScenario)
	}
	body := re.ReplaceAllString(string(raw), "${1}\n      gpu_memory_utilization: 0.17")
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, kernelTestScenario), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	spec := filepath.Join(dir, "spec.yaml")
	if err := os.WriteFile(spec, []byte(`version: "2"
seed: 5
category: language
aggregate_rate: 100
num_requests: 60
clients:
  - {id: a, rate_fraction: 1.0, arrival: {process: poisson},
     input_distribution: {type: constant, params: {value: 8000}},
     output_distribution: {type: constant, params: {value: 8000}}}
`), 0o644); err != nil {
		t.Fatal(err)
	}
	args := append([]string{"run", "--scenarios", dir, "--scenario", kernelTestScenario, "--workload-spec", spec}, extra...)
	out, stderr, err := runKernelCLI(t, args...)
	if err != nil {
		t.Fatalf("run: %v\n%s", err, lastLines(stderr, 5))
	}
	return out
}

func assertPreemptionRows(t *testing.T, out string) *result.Result {
	t.Helper()
	r := parseResult(t, out)
	total := int(clusterFigures(t, out)["preemption_count"])
	if total == 0 {
		t.Fatal("non-vacuity: the run preempted nothing")
	}
	// THEN the rows' counts sum to the cluster's preemption total (INV-1 style conservation)
	sum := 0
	for _, row := range r.RequestRows {
		sum += row.Preemptions
		// AND each row lists one time per preemption, in order, within the request's life on
		// the instance that served it
		if len(row.PreemptedAtUs) != row.Preemptions {
			t.Errorf("%s: %d preemptions but %d times", row.ID, row.Preemptions, len(row.PreemptedAtUs))
		}
		if row.Preemptions > 0 && row.Instance == "" {
			t.Errorf("%s: preempted but names no instance", row.ID)
		}
		for i, at := range row.PreemptedAtUs {
			if at < row.ArrivalUs || (i > 0 && at < row.PreemptedAtUs[i-1]) {
				t.Errorf("%s: preemption %d at %d (arrival %d, previous %v)", row.ID, i, at, row.ArrivalUs, row.PreemptedAtUs[:i])
			}
			if row.E2EUs != nil && at > row.ArrivalUs+*row.E2EUs {
				t.Errorf("%s: preempted at %d, after it completed at %d", row.ID, at, row.ArrivalUs+*row.E2EUs)
			}
		}
	}
	if sum != total {
		t.Errorf("rows count %d preemptions, the cluster %d", sum, total)
	}
	return r
}

func TestResult_RowStatesWhenItsRequestWasPreempted(t *testing.T) {
	// GIVEN a run in which the engine preempts requests
	assertPreemptionRows(t, preemptingRun(t))

	t.Run("timed out after preemption", func(t *testing.T) {
		r := assertPreemptionRows(t, preemptingRun(t, "--timeout", "10"))
		n := 0
		for _, row := range r.RequestRows {
			if row.Fate == result.FateTimedOut && row.Preemptions > 0 {
				n++
				for _, at := range row.PreemptedAtUs {
					if at > row.ArrivalUs+10_000_000 {
						t.Errorf("%s: preempted at %d, after its timeout at %d", row.ID, at, row.ArrivalUs+10_000_000)
					}
				}
			}
		}
		if n == 0 {
			t.Fatal("non-vacuity: no preempted request timed out")
		}
	})

	t.Run("cut by horizon after preemption", func(t *testing.T) {
		const horizonUs int64 = 15_000_000
		r := assertPreemptionRows(t, preemptingRun(t, "--horizon", "15000000"))
		n := 0
		for _, row := range r.RequestRows {
			if (row.Fate == result.FateInFlightAtHorizon || row.Fate == result.FateQueuedAtHorizon) && row.Preemptions > 0 {
				n++
				for _, at := range row.PreemptedAtUs {
					if at > horizonUs {
						t.Errorf("%s: preempted at %d, after horizon %d", row.ID, at, horizonUs)
					}
				}
			}
		}
		if n == 0 {
			t.Fatal("non-vacuity: no preempted request was cut off by the horizon")
		}
	})
}

func TestResult_RowOfARunWithoutPreemptionStatesNone(t *testing.T) {
	// GIVEN a small run on the fixture scenario, which preempts nothing
	out, stderr, err := runKernelCLI(t, resultRunArgs()...)
	if err != nil {
		t.Fatalf("run: %v\n%s", err, lastLines(stderr, 5))
	}
	if n := clusterFigures(t, out)["preemption_count"]; n != 0 {
		t.Fatalf("non-vacuity: the run preempted %v", n)
	}
	// THEN no row carries the fields, so the document is as before
	for _, row := range parseResult(t, out).RequestRows {
		if row.Preemptions != 0 || row.PreemptedAtUs != nil {
			t.Errorf("%s: states %d preemptions %v", row.ID, row.Preemptions, row.PreemptedAtUs)
		}
	}
}
