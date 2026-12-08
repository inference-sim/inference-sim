package cmd

// Behavioural contract of the pair form (estimate_pd.go): a disaggregated prefill/decode deployment is
// answered by its two engines and the handoff between them, never by the pair's event loop, and its
// headline figures agree with run's on the same inputs.

import (
	"strings"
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

// outputSpread gives the output lengths a spread (stdev 64 about 256), so the decode node does not release its clients
// in lockstep groups (see TestEstimatePairFormKnownLimitLockstepBursts); the later flags override pdArgs' own.
var outputSpread = []string{"--output-tokens-stdev=64", "--output-tokens-min=64", "--output-tokens-max=448"}

// A vLLM pair of three prefill and one decode instance (NIXL pulls) and an SGLang pair of eight and eight (push
// WRITEs), under a closed loop and an open one, are answered by the pair form, whose time to first token, time per
// output token and throughput are run's within the pair form's registered bounds. The closed loops have spread
// output lengths; the vLLM one holds its time to first token within 5 percent at 1, 2 and 4 render workers. The
// README's example, the vLLM closed loop with fixed output lengths, falls into the open gap pd-lockstep-bursts
// (TestEstimatePairFormKnownLimitLockstepBursts): estimate warns, and the event loop gives run's figures.
func TestEstimateAnswersADisaggregatedPairByThePairForm(t *testing.T) {
	tol := map[string]float64{"ttft_mean_ms": 0.15, "tpot_mean_ms": 0.06, "output_tok_s": 0.06}
	type pdCase struct {
		name string
		args []string
		tol  map[string]float64
	}
	var cases []pdCase
	for _, w := range []int{1, 2, 4} {
		a := pdArgs("../examplescenarios", "glm-5-h200-3p1d-ib.yaml", 3, 1, "2048", "256", "--concurrency", "16", "--num-requests", "200")
		a = append(append(a, outputSpread...), "--renderer-num-workers", itoa(w))
		cases = append(cases, pdCase{"vllm 3P1D, 16 clients, spread outputs, " + itoa(w) + " render workers", a,
			map[string]float64{"ttft_mean_ms": 0.05, "tpot_mean_ms": 0.06, "output_tok_s": 0.06}})
	}
	sg := pdArgs("../testdata/bytegate/scenarios", "sglang-llama-pd.yaml", 8, 8, "2048", "256", "--concurrency", "16", "--num-requests", "160")
	for _, tc := range append(cases, []pdCase{
		{"vllm 3P1D, 4 requests/s", pdArgs("../examplescenarios", "glm-5-h200-3p1d-ib.yaml", 3, 1, "2048", "256", "--rate", "4", "--num-requests", "400"), nil},
		{"sglang 8P8D, 16 clients, spread outputs", append(sg, outputSpread...), nil},
	}...) {
		est, run := legResult(t, "estimate", tc.args), legResult(t, "run", tc.args)
		if tc.tol == nil {
			tc.tol = tol
		}
		wantReducedNear(t, tc.name, est, run, tc.tol)
		if s := est.Evaluator.Statistics; s["pd_handoff_alone_s"] <= 0 || s["pd_handoff_s"] < s["pd_handoff_alone_s"] {
			t.Errorf("%s: the pair form states its handoff, at least its time alone: %v", tc.name, s)
		}
	}
	// The README's example: fixed output lengths, a closed loop. The pair form does not answer it; the open gap does.
	fixed := pdArgs("../examplescenarios", "glm-5-h200-3p1d-ib.yaml", 3, 1, "2048", "256", "--concurrency", "16", "--num-requests", "200")
	out, errOut, err := blisLeg(t, "estimate", fixed...)
	if err != nil {
		t.Fatalf("vllm 3P1D, 16 clients, fixed outputs: estimate refuses: %s", fatalCause(errOut))
	}
	est, run := parseResult(t, out), legResult(t, "run", fixed)
	if ev := est.Evaluator; ev == nil || ev.Form == result.FormReduced || openGapNamed(errOut) != gapPDLockstep ||
		!strings.Contains(ev.Path, "open gap "+gapPDLockstep) {
		t.Fatalf("vllm 3P1D, 16 clients, fixed outputs: want the open gap %s, got %+v (stderr names %q)", gapPDLockstep, ev, openGapNamed(errOut))
	}
	for _, id := range []string{"ttft_mean_ms", "tpot_mean_ms", "output_tok_s"} {
		if e, r := estFigure(t, est, id), estFigure(t, run, id); e != r {
			t.Errorf("vllm 3P1D, 16 clients, fixed outputs: the event loop answers, so %s is run's: %.6g against %.6g", id, e, r)
		}
	}
}

// A known limit of the pair form (inference-sim/inference-sim#2889), and why a pair's closed loop with fixed output
// lengths is the open gap pd-lockstep-bursts: with identical output lengths the decode node ends the requests that
// joined the same step in the same step, so it releases its clients in groups (up to 8 of 16 here), and each group
// queues at the prefill nodes. The pair form solves each node alone under spread arrivals and reads no output spread,
// so its answer with and without a spread is the same, and it prices no burst: at 16 clients and the default 4 render
// workers its time to first token is 10 to 20 percent below run's on fixed lengths (293.4 ms against 352.3 ms when
// measured). The test fails if the gap closes (a fix: retire this test and the open gap, and assert the bound on the
// fixed case in TestEstimateAnswersADisaggregatedPairByThePairForm) or grows past 20 percent.
func TestEstimatePairFormKnownLimitLockstepBursts(t *testing.T) {
	a := pdArgs("../examplescenarios", "glm-5-h200-3p1d-ib.yaml", 3, 1, "2048", "256", "--concurrency", "16", "--num-requests", "200")
	est, run := legResult(t, "estimate", append(a, outputSpread...)), legResult(t, "run", a)
	if est.Evaluator == nil || est.Evaluator.Form != result.FormReduced {
		t.Fatalf("want the reduced form, got %+v", est.Evaluator)
	}
	e, r := estFigure(t, est, "ttft_mean_ms"), estFigure(t, run, "ttft_mean_ms")
	if low := 1 - e/r; low < 0.10 || low > 0.20 {
		t.Errorf("lockstep bursts (#2889): want the pair form's TTFT 10 to 20 percent below run's on fixed lengths, got %.4g ms against %.4g ms (%.1f percent low)",
			e, r, 100*low)
	}
}

// SGLang's WRITEs share the links they cross in every run (the cluster's arbiter admits each one), with or without
// --pd-transfer-contention, so the pair form prices an SGLang handoff under load above its time alone; a vLLM pull
// is priced alone unless the run shares pulls.
func TestThePairFormSharesTheLinksTheRunShares(t *testing.T) {
	// Spread output lengths keep both closed loops in the pair form (fixed ones are the open gap pd-lockstep-bursts).
	sg := legResult(t, "estimate", append(pdArgs("../testdata/bytegate/scenarios", "sglang-llama-pd.yaml", 8, 8, "2048", "256", "--concurrency", "16", "--num-requests", "160"), outputSpread...))
	if s := sg.Evaluator.Statistics; !(s["pd_handoff_s"] > s["pd_handoff_alone_s"]) {
		t.Errorf("sglang: WRITEs share the links in the run, so the handoff under load exceeds its time alone: %v", s)
	}
	va := pdArgs("../examplescenarios", "glm-5-h200-3p1d-ib.yaml", 3, 1, "2048", "256", "--concurrency", "64", "--num-requests", "200")
	va = append(va, outputSpread...)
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
