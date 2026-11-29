// Original to blis-sglang.

package sched

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/internal/testgz"
)

// The scheduler replay under speculation (inference-sim/inference-sim#2355): the traces
// oracle/run_sched_spec.py recorded of SGLang's own Scheduler with the EAGLE worker's draft and verify
// forward passes scripted (each verify accepts the count of drafts the scenario names). Every step
// of the port equals SGLang's: the passes launched, the requests that finished, the queues, the free
// tokens, each running request's committed and allocated KV.

// SpecGoldenDir holds the traces, one per scenario of oracle/scenarios-sched-spec.
const SpecGoldenDir = "testdata/golden-sched-spec"

// SpecScenarioDir holds the scenarios they were recorded from.
const SpecScenarioDir = "../../oracle/scenarios-sched-spec"

type specScenario struct {
	scenario
	Accepted map[string][]int `json:"accepted"`
}

func replaySpec(sc specScenario, cfg Config, steps int, tr *trace) ([]StepRecord, error) {
	build := build
	if cfg.Mamba != nil {
		build = buildHybrid
	}
	s, err := build(cfg, sc.SampledToken)
	if err != nil {
		return nil, err
	}
	turn := map[string]int{}
	s.AcceptedFor = func(rid string) int {
		seq := sc.Accepted[rid]
		i := turn[rid]
		turn[rid]++
		return seq[i%len(seq)]
	}
	return runScenario(s, sc.scenario, steps, tr)
}

// specAccepted reads what the oracle's scripted verify accepted, per step and pass, from a trace.
type specAccepted struct {
	Steps []struct {
		Forwards []struct {
			Accepted []int `json:"accepted"`
		} `json:"forwards"`
	} `json:"steps"`
}

// inFlightContext says how the sequence of a verify differs under the overlap loop. SGLang launches a
// verify before the result of the request's previous pass is processed, and the device resolves the
// batch's sequence lengths from that pass's output: the verify attends the tokens the previous verify
// accepted (its drafts and the bonus token) as well. The scheduler cannot know them when it launches
// (the engine learns the accepted count when the pass completes), so the port's sequence is the
// committed one. The test requires the difference to be exactly that and nothing else, then lets the
// comparison go on.
func inFlightContext(t *testing.T, want traceStep, got *StepRecord, prev map[string]int, acc []struct {
	Accepted []int `json:"accepted"`
}) {
	t.Helper()
	for k, f := range want.Forwards {
		if f.Mode != TargetVerify {
			for _, rid := range f.RIDs {
				delete(prev, rid)
			}
			continue
		}
		for i, rid := range f.RIDs {
			diff := f.SeqLens[i] - got.Forwards[k].SeqLens[i]
			if diff != prev[rid] {
				t.Fatalf("step %d: %s verifies over %d tokens in SGLang and %d in the port: the difference is %d, the previous verify's accepted tokens are %d",
					want.Step, rid, f.SeqLens[i], got.Forwards[k].SeqLens[i], diff, prev[rid])
			}
			got.Forwards[k].SeqLens[i] = f.SeqLens[i]
			prev[rid] = acc[k].Accepted[i] + 1
		}
	}
}

func TestSpecStepsEqualSGLangs(t *testing.T) {
	files, err := testgz.Glob(filepath.Join(SpecGoldenDir, "*.trace.json"))
	if err != nil || len(files) == 0 {
		t.Fatalf("no speculative trace under %s: CI records them (oracle/run_sched_spec.py): %v", SpecGoldenDir, err)
	}
	for _, path := range files {
		name := strings.TrimSuffix(filepath.Base(path), ".trace.json")
		t.Run(name, func(t *testing.T) {
			var tr trace
			readJSON(t, path, &tr)
			var sc specScenario
			readJSON(t, filepath.Join(SpecScenarioDir, name+".json"), &sc)
			if tr.Config.SpecNumDraftTokens == 0 {
				t.Fatal("the trace is not speculative")
			}
			got, err := replaySpec(sc, tr.Config, len(tr.Steps), &tr)
			if err != nil {
				t.Fatal(err)
			}
			var acc specAccepted
			readJSON(t, path, &acc)
			prev := map[string]int{}
			forwards := 0
			for i, want := range tr.Steps {
				forwards += len(want.Forwards)
				if tr.Config.EnableOverlap {
					inFlightContext(t, want, &got[i], prev, acc.Steps[i].Forwards)
				}
				if d := compare(want, got[i]); d != "" {
					t.Fatalf("step %d: %s", i, d)
				}
			}
			if forwards == 0 {
				t.Fatal("the trace launched no forward pass")
			}
		})
	}
}
