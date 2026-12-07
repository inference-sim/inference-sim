package cmd

// Behavioural contract of the pair form (estimate_pd.go): a disaggregated prefill/decode deployment is
// answered by its two engines and the handoff between them, never by the pair's event loop, and its
// headline figures agree with run's on the same inputs.

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

func pdArgs(scenarioDir, scenario string, pre, dec int, prompt, output string, extra ...string) []string {
	a := []string{"--scenarios", scenarioDir, "--scenario", scenario, "--num-instances", itoa(pre + dec),
		"--prefill-instances", itoa(pre), "--decode-instances", itoa(dec), "--seed", "2",
		"--prompt-tokens=" + prompt, "--prompt-tokens-stdev=0", "--prompt-tokens-min=" + prompt, "--prompt-tokens-max=" + prompt,
		"--output-tokens=" + output, "--output-tokens-stdev=0", "--output-tokens-min=" + output, "--output-tokens-max=" + output}
	return append(a, extra...)
}

// A vLLM pair of three prefill and one decode instance (NIXL pulls) and an SGLang pair of eight and eight (push
// WRITEs), under a closed loop and an open one, are answered by the pair form, whose time to first token, time per
// output token and throughput are run's within the pair form's registered bounds.
func TestEstimateAnswersADisaggregatedPairByThePairForm(t *testing.T) {
	tol := map[string]float64{"ttft_mean_ms": 0.15, "tpot_mean_ms": 0.06, "output_tok_s": 0.06}
	for _, tc := range []struct {
		name string
		args []string
	}{
		{"vllm 3P1D, 16 clients", pdArgs("../examplescenarios", "glm-5-h200-3p1d-ib.yaml", 3, 1, "2048", "256", "--concurrency", "16", "--num-requests", "200")},
		{"vllm 3P1D, 4 requests/s", pdArgs("../examplescenarios", "glm-5-h200-3p1d-ib.yaml", 3, 1, "2048", "256", "--rate", "4", "--num-requests", "200")},
		{"sglang 8P8D, 16 clients", pdArgs("../testdata/bytegate/scenarios", "sglang-llama-pd.yaml", 8, 8, "2048", "256", "--concurrency", "16", "--num-requests", "160")},
	} {
		est, run := legResult(t, "estimate", tc.args), legResult(t, "run", tc.args)
		wantReducedNear(t, tc.name, est, run, tol)
		if s := est.Evaluator.Statistics; s["pd_handoff_alone_s"] <= 0 || s["pd_handoff_s"] < s["pd_handoff_alone_s"] {
			t.Errorf("%s: the pair form states its handoff, at least its time alone: %v", tc.name, s)
		}
	}
}

// SGLang's WRITEs share the links they cross in every run (the cluster's arbiter admits each one), with or without
// --pd-transfer-contention, so the pair form prices an SGLang handoff under load above its time alone; a vLLM pull
// is priced alone unless the run shares pulls.
func TestThePairFormSharesTheLinksTheRunShares(t *testing.T) {
	sg := legResult(t, "estimate", pdArgs("../testdata/bytegate/scenarios", "sglang-llama-pd.yaml", 8, 8, "2048", "256", "--concurrency", "16", "--num-requests", "160"))
	if s := sg.Evaluator.Statistics; !(s["pd_handoff_s"] > s["pd_handoff_alone_s"]) {
		t.Errorf("sglang: WRITEs share the links in the run, so the handoff under load exceeds its time alone: %v", s)
	}
	va := pdArgs("../examplescenarios", "glm-5-h200-3p1d-ib.yaml", 3, 1, "2048", "256", "--concurrency", "64", "--num-requests", "200")
	alone := legResult(t, "estimate", va)
	if s := alone.Evaluator.Statistics; s["pd_handoff_s"] != s["pd_handoff_alone_s"] {
		t.Errorf("vllm without contention: a pull is priced alone, as run prices it: %v", s)
	}
	shared := legResult(t, "estimate", append(va, "--pd-transfer-contention"))
	if s := shared.Evaluator.Statistics; !(s["pd_handoff_s"] > s["pd_handoff_alone_s"]) {
		t.Errorf("vllm with contention: pulls share the links, so the handoff exceeds its time alone: %v", s)
	}
	if shared.Evaluator.Form != result.FormReduced {
		t.Errorf("vllm with contention: want the reduced form, got %+v", shared.Evaluator)
	}
}
