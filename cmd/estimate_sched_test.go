package cmd

// What estimate states for scheduling (the sched_* figures of the reduced form's summary) are the counts the same point's run
// then has: the requests and the tokens they carry exactly, the engine steps and the most requests running at once closely
// (the form's recurrence is a model of the engine's schedule, the tokens are laws).

import (
	"math"
	"strings"
	"testing"
)

func engineCluster(t *testing.T, args []string, command string) map[string]any {
	t.Helper()
	out, errs, err := blisLeg(t, command, args...)
	if err != nil {
		t.Fatalf("blis %s: %v\n%s", command, err, errs)
	}
	r := parseResult(t, out)
	if command == "estimate" {
		return map[string]any{"summary": r.Evaluator.Summary, "form": string(r.Evaluator.Form)}
	}
	cl, _ := r.Reports.Engine["cluster"].(map[string]any)
	steps := 0.0
	if cs, ok := cl["class_shares"].(map[string]any); ok {
		for _, v := range cs {
			steps += num(v.(map[string]any)["steps"])
		}
	}
	cl["steps"] = steps
	return cl
}

func TestEstimateStatesTheCountsTheRunHas(t *testing.T) {
	for _, c := range []int{4, 16} {
		args := estClosedLoop(c)
		est := engineCluster(t, args, "estimate")["summary"].(map[string]float64)
		run := engineCluster(t, args, "run")
		if got, want := est["sched_prompt_tokens"], num(run["total_input_tokens"]); got != want {
			t.Errorf("c=%d prompt tokens: estimate %v, run %v", c, got, want)
		}
		if got, want := est["sched_output_tokens"], num(run["total_output_tokens"]); got != want {
			t.Errorf("c=%d output tokens: estimate %v, run %v", c, got, want)
		}
		if got, want := est["sched_requests"], num(run["engine_admissions"]); got != want {
			t.Errorf("c=%d requests: estimate %v, run %v", c, got, want)
		}
		if got, want := est["sched_running_peak"], num(run["in_flight_requests_max"]); got != want {
			t.Errorf("c=%d peak running: estimate %v, run %v", c, got, want)
		}
		if got, want := est["sched_steps"], num(run["steps"]); math.Abs(got/want-1) > 0.15 {
			t.Errorf("c=%d steps: estimate %v, run %v", c, got, want)
		}
		if kv := est["sched_kv_peak_tokens"]; kv < est["sched_running_peak"]*512 || kv > num(run["kv_capacity_tokens_per_replica"]) {
			t.Errorf("c=%d KV peak %v outside [running x prompt, pool]", c, kv)
		}
	}
}

func num(v any) float64 {
	switch x := v.(type) {
	case int:
		return float64(x)
	case int64:
		return float64(x)
	}
	return v.(float64)
}

// Audit: the counts claimed exact (the requests and, at fixed lengths, the tokens) are run's, at points of other kinds than the closed loop of one dense model: an open loop, a
// speculative deployment and a disaggregated pair, each at fixed lengths. The engine steps are a model of the schedule and are held to
// the largest error measured over thirty varied points outside the open loops at low load (the open loops at low load, where the
// form's mean batch is above the one the run has, are measured in the lane notes, not held here).
func TestEstimateStatesTheCountsTheRunHasOnOtherKindsOfPoint(t *testing.T) {
	spec := []string{"--scenarios", "../testdata/scenarios", "--scenario", "glm-5-h200-tp8-mtp3.yaml", "--speculative-acceptance-rate", "0.6"}
	for _, tc := range []struct {
		name  string
		args  []string
		steps float64 // the relative error held for the engine steps
	}{
		{"open loop", append([]string{"--scenario", estDenseScenario, "--rate", "16", "--num-requests", "160"}, strings.Fields(estFixedLengths)...), 0.15},
		{"speculation", append(append([]string{}, spec...), append([]string{"--concurrency", "8", "--num-requests", "64"}, strings.Fields(estFixedLengths)...)...), 0.20},
		{"disaggregated pair", pdArgs("../examplescenarios", "glm-5-h200-3p1d-ib.yaml", 3, 1, "2048", "256", "--concurrency", "16", "--num-requests", "96"), 0.20},
	} {
		est := engineCluster(t, tc.args, "estimate")["summary"].(map[string]float64)
		run := engineCluster(t, tc.args, "run")
		for key, want := range map[string]float64{"sched_requests": num(run["engine_admissions"]), "sched_prompt_tokens": num(run["total_input_tokens"]),
			"sched_output_tokens": num(run["total_output_tokens"])} {
			if got := est[key]; got != want {
				t.Errorf("%s: %s is %v by estimate and %v by run", tc.name, key, got, want)
			}
		}
		if got, want := est["sched_steps"], num(run["steps"]); math.Abs(got/want-1) > tc.steps {
			t.Errorf("%s: steps %v by estimate, %v by run (more than %.0f percent apart)", tc.name, got, want, 100*tc.steps)
		}
	}
}
