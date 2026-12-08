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

func schedPair(t *testing.T, args []string) (est map[string]float64, run map[string]any) {
	t.Helper()
	return engineCluster(t, args, "estimate")["summary"].(map[string]float64), engineCluster(t, args, "run")
}

func TestEstimateStatesTheCountsTheRunHas(t *testing.T) {
	for _, c := range []int{1, 4, 16} {
		est, run := schedPair(t, estClosedLoop(c))
		for key, want := range map[string]float64{
			"sched_prompt_tokens": num(run["total_input_tokens"]), "sched_output_tokens": num(run["total_output_tokens"]),
			"sched_requests": num(run["engine_admissions"]), "sched_running_peak": num(run["in_flight_requests_max"])} {
			if got := est[key]; got != want {
				t.Errorf("c=%d %s: estimate %v, run %v", c, key, got, want)
			}
		}
		// Every step counts, the prompt chunks as well as the decode steps: at one client a request takes its chunk and then
		// 63 decode steps, so 8 requests take at least 512 steps and the decode steps alone (504) are too few.
		if got, want := est["sched_steps"], num(run["steps"]); math.Abs(got/want-1) > 0.10 {
			t.Errorf("c=%d steps: estimate %v, run %v", c, got, want)
		}
		if c == 1 && est["sched_steps"] <= 504 {
			t.Errorf("steps %v leave out the prefill steps", est["sched_steps"])
		}
		// The KV bound holds the peak batch at full context: it is above what the prompts alone hold and within the pool.
		if kv := est["sched_kv_full_context_tokens"]; kv < est["sched_running_peak"]*512 || kv > num(run["kv_capacity_tokens_per_replica"]) {
			t.Errorf("c=%d KV bound %v outside [running x prompt, pool]", c, kv)
		}
	}
}

// Under random lengths the run's tokens are the draws, not the law's mean: the estimate names its figure a mean, states the
// law's quantiles, and does not state an exact count.
func TestEstimateNamesATokenMeanAMeanWhereLengthsSpread(t *testing.T) {
	args := []string{"--scenario", estDenseScenario, "--concurrency", "8", "--num-requests", "96"}
	est, run := schedPair(t, args)
	for _, name := range []string{"sched_prompt_tokens", "sched_output_tokens"} {
		if _, ok := est[name]; ok {
			t.Errorf("%s is stated as an exact count under a law with spread", name)
		}
	}
	mean, tok := est["sched_output_tokens_mean"], num(run["total_output_tokens"])
	if mean <= 0 || math.Abs(mean/tok-1) > 0.15 {
		t.Errorf("output tokens mean %v, run %v", mean, tok)
	}
	if !(est["sched_output_len_p50"] <= est["sched_output_len_p90"] && est["sched_output_len_p90"] <= est["sched_output_len_p99"] &&
		est["sched_output_len_p99"] <= est["sched_output_len_max"]) || est["sched_prompt_len_max"] == 0 {
		t.Errorf("the law's quantiles are not stated in order: %v", est)
	}
}

// A request in a disaggregated pair is in flight in both pools at once under the push protocol (SGLang) and in one at a time
// under the pull (vLLM); the estimate states the peak as the run counts it, and each pool's.
func TestEstimateStatesAPairsRunningPeakAsTheRunCountsIt(t *testing.T) {
	for name, args := range map[string][]string{
		"sglang push": pdArgs("../testdata/bytegate/scenarios", "sglang-llama-pd-2p2d.yaml", 2, 2, "2048", "256", "--concurrency", "8", "--num-requests", "96"),
		"vllm pull":   pdArgs("../examplescenarios", "glm-5-h200-3p1d-ib.yaml", 3, 1, "2048", "256", "--concurrency", "16", "--num-requests", "160"),
	} {
		est, run := schedPair(t, args)
		if got, want := est["sched_running_peak"], num(run["in_flight_requests_max"]); got != want {
			t.Errorf("%s: peak estimate %v, run %v", name, got, want)
		}
		if est["sched_running_peak_prefill_pool"] == 0 || est["sched_running_peak_decode_pool"] == 0 {
			t.Errorf("%s: a pool's peak is not stated: %v", name, est)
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
