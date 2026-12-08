package cmd

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

// One cost owner (design §5, §8.12, SIM-25): blis estimate differs from blis run and blis replay
// in its evaluator alone. For the same input it resolves the same plan, and every step it prices
// costs what the same step costs in run, because both ask the one engine instance the start-up
// built, and through it the one cost model. A second pricer inside the evaluator, a plan resolved
// by a second path, or a coefficient read twice would make the two disagree on a step.
//
// The contract is read from the Results alone. The plan is what each Result states it priced on:
// the deployment resolved, the engine settings, the data and coefficients selected, and the kernel
// report of each pool (its memory plan, its coefficient methods and assumptions). The prices are
// the two steps a loop of one client runs: a prefill of the whole prompt and a decode at the
// prompt's end. run reports each by its mean over the run (the engine report's class shares and
// decode_step_mean_ms); estimate's reduced form states the same two prices (own_prefill_s and
// decode_step_mean_ms). With one client and two output tokens there is one step of each kind per
// request, at one shape, so the means are the step prices and agree to the microsecond.

// oneOwnerLoop is a closed loop of one client of identical requests: a prefill of the prompt and
// one decode step each.
func oneOwnerLoop(extra ...string) []string {
	a := []string{"--concurrency", "1", "--num-requests", "4",
		"--prompt-tokens=512", "--prompt-tokens-stdev=0", "--prompt-tokens-min=512", "--prompt-tokens-max=512",
		"--output-tokens=2", "--output-tokens-stdev=0", "--output-tokens-min=2", "--output-tokens-max=2"}
	return append(a, extra...)
}

// planSections are the parts of a Result that state the plan it priced on. A selected entry's
// extrapolated flag is left out: it says whether some step priced read the entry outside its fit
// range, a fact about the steps an evaluator asked for (the reduced form asks the engine's twin
// about loads the run never reaches), not about the plan.
func planSections(r *result.Result) map[string]any {
	sel := r.SelectedEntries
	sel.Coefficients = append(sel.Coefficients[:0:0], sel.Coefficients...)
	for i := range sel.Coefficients {
		sel.Coefficients[i].Extrapolated = false
	}
	return map[string]any{
		"input.deployment": r.Input.Deployment, "engine": r.Engine, "data": r.Data, "resolutions": r.Resolutions,
		"revisions": r.Revisions, "selected_entries": sel, "reports.kernel": r.Reports.Kernel,
	}
}

// number reads a JSON number of an engine report, whatever Go type decoding gave it.
func number(v any) float64 {
	switch x := v.(type) {
	case float64:
		return x
	case int:
		return float64(x)
	case int64:
		return float64(x)
	case uint64:
		return float64(x)
	}
	return 0
}

// stepPrices are a Result's prefill and decode step prices, in milliseconds: run's from its engine
// report, estimate's from its evaluator summary and engine report.
func stepPrices(t *testing.T, r *result.Result) (prefill, decode float64) {
	t.Helper()
	c, _ := r.Reports.Engine["cluster"].(map[string]any)
	decode = number(c["decode_step_mean_ms"])
	if r.Evaluator != nil && r.Evaluator.Form == result.FormReduced {
		return r.Evaluator.Summary["own_prefill_s"] * 1e3, decode
	}
	shares, _ := c["class_shares"].(map[string]any)
	p, _ := shares["prefill"].(map[string]any)
	sec, steps := number(p["seconds"]), number(p["steps"])
	if steps > 0 {
		prefill = sec / steps * 1e3
	}
	return prefill, decode
}

func TestOneCostOwner_EstimateResolvesRunsPlanAndPricesItsSteps(t *testing.T) {
	sglang := sglangScenarioCopy(t, "deepseek-r1-h200-fp8-sglang-tp8.yaml", func(s string) string {
		// the reduced form answers a server that streams every token
		return strings.Replace(s, "stream_interval: 10", "stream_interval: 1", 1)
	})
	header, data := oneClientTrace(t)
	for _, tc := range []struct {
		name, base string
		args       []string
	}{
		{"vLLM, a dense pool", "run", append([]string{"--scenario", estDenseScenario}, oneOwnerLoop()...)},
		{"vLLM, a mixture-of-experts pool at tp 8", "run", append([]string{"--scenarios", "../testdata/kernel", "--scenario", "minimax-m25-h200-tp8.yaml"}, oneOwnerLoop()...)},
		{"SGLang", "run", append([]string{"--scenarios", sglang, "--scenario", "deepseek-r1-h200-fp8-sglang-tp8.yaml"}, oneOwnerLoop()...)},
		{"vLLM, a replayed trace", "replay", []string{"--scenario", estDenseScenario, "--trace-header", header, "--trace-data", data,
			"--session-mode", "closed-loop", "--concurrent-sessions", "1", "--total-sessions", "4"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			base, est := legResult(t, tc.base, tc.args), legResult(t, "estimate", tc.args)
			bp, ep := planSections(base), planSections(est)
			for name := range bp {
				if a, b := asJSON(t, bp[name]), asJSON(t, ep[name]); a != b {
					t.Errorf("%s and estimate resolve different plans: %s differs\n%s:      %.600s\nestimate: %.600s", tc.base, name, tc.base, a, b)
				}
			}
			if len(base.Reports.Kernel) == 0 {
				t.Fatalf("%s states no kernel report, so the plan is not compared", tc.base)
			}
			if ev := est.Evaluator; ev == nil || ev.Form != result.FormReduced {
				// The timed form is run's own event loop; the contract that matters is the reduced form's.
				t.Fatalf("estimate answers this loop by %+v, not by the reduced form, so its own pricing is not exercised", ev)
			}
			bPre, bDec := stepPrices(t, base)
			ePre, eDec := stepPrices(t, est)
			for _, p := range []struct {
				kind string
				a, b float64
			}{{"prefill", bPre, ePre}, {"decode", bDec, eDec}} {
				if p.a <= 0 || p.b <= 0 {
					t.Fatalf("a %s step price is absent: %s %.6g ms, estimate %.6g ms", p.kind, tc.base, p.a, p.b)
				}
				if math.Abs(p.a-p.b) > 1e-3 { // the Results round step prices to the microsecond
					t.Errorf("the %s step of one shape costs %.6g ms in %s and %.6g ms in estimate", p.kind, p.a, tc.base, p.b)
				}
			}
		})
	}
}

// oneClientTrace is a benchmark client's trace of the same loop: four one-round sessions of a
// 512-token prompt and two output tokens, sent one at a time.
func oneClientTrace(t *testing.T) (header, data string) {
	t.Helper()
	dir := t.TempDir()
	var b strings.Builder
	b.WriteString("request_id,client_id,tenant_id,slo_class,session_id,round_index,prefix_group,prefix_length,streaming,input_tokens,output_tokens," +
		"text_tokens,image_tokens,audio_tokens,video_tokens,reason_ratio,model,deadline_us,arrival_time_us,first_chunk_time_us,last_chunk_time_us,status,think_time_us,phase\n")
	for i := 0; i < 4; i++ {
		fmt.Fprintf(&b, "%d,bench,,,s-%d,0,,0,true,512,2,0,0,0,0,0,,0,0,0,0,ok,,\n", i, i)
	}
	header, data = filepath.Join(dir, "t.yaml"), filepath.Join(dir, "t.csv")
	if err := os.WriteFile(header, []byte("trace_version: 4\ntime_unit: microseconds\nmode: generated\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(data, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return header, data
}

// Test 14 at closed loops of several sizes. At one client the reduced form answers by its cohort form, which prices a step on its
// own; from a loop of 16 clients the queue form answers, and states the decode-only step it prices at the batch it solves. In a
// loop of identical requests with a prompt of 16 tokens and 1024 output tokens, nearly every step is a decode of every client,
// so run's mean decode-only step is the price of that batch: estimate's decode step agrees with it to well under 1 percent (0.6
// at most in the loops below), and a 1 percent error in the queue form's decode price is the margin the bound leaves.
func TestOneCostOwner_EstimatePricesTheDecodeStepAtSeveralConcurrencies(t *testing.T) {
	if testing.Short() {
		t.Skip("each loop runs run and estimate")
	}
	for _, c := range []int{1, 16, 64} {
		t.Run(fmt.Sprintf("%d clients", c), func(t *testing.T) {
			args := []string{"--scenario", estDenseScenario, "--concurrency", fmt.Sprint(c), "--num-requests", fmt.Sprint(4 * c),
				"--prompt-tokens=16", "--prompt-tokens-stdev=0", "--prompt-tokens-min=16", "--prompt-tokens-max=16",
				"--output-tokens=1024", "--output-tokens-stdev=0", "--output-tokens-min=1024", "--output-tokens-max=1024"}
			_, bDec := stepPrices(t, legResult(t, "run", args))
			est := legResult(t, "estimate", args)
			if ev := est.Evaluator; ev == nil || ev.Form != result.FormReduced {
				t.Fatalf("estimate answers by %+v, not by the reduced form", ev)
			}
			_, eDec := stepPrices(t, est)
			if bDec <= 0 || eDec <= 0 {
				t.Fatalf("a decode step price is absent: run %.6g ms, estimate %.6g ms", bDec, eDec)
			}
			if d := math.Abs(eDec/bDec - 1); d > 0.01 {
				t.Errorf("the decode step costs %.6g ms in run and %.6g ms in estimate (%.2f percent apart; at most 1)", bDec, eDec, 100*d)
			}
		})
	}
}
