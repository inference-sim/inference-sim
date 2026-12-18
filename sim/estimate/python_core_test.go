package estimate

import (
	"encoding/json"
	"math"
	"os"
	"testing"
)

// The differential test of the reduced form against the Python fast form (a22f/core.py solve: the
// engine station, the packed start-up wave and the steady shape of the packed prefill-path queue),
// on the same inputs and the same step prices (a linear stub kernel). The fixture testdata/python_core.json
// is made by experiments/scripts/est/py_fixture.py of the research repository; the form's answers must
// agree on the time to first token (mean and p90), the time per output token and the throughput:
// within 4 percent on each but the time per output token, which agrees within half a percent. What
// remains is the Python form's quantile on a grid of 48 samples against this form's weighted quantile.
func TestReducedFormAgreesWithThePythonFastForm(t *testing.T) {
	raw, err := os.ReadFile("testdata/python_core.json")
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Stub struct {
			Fixed  float64 `json:"fixed"`
			PerReq float64 `json:"per_req"`
			PerTok float64 `json:"per_tok"`
		} `json:"stub"`
		Cases []map[string]any `json:"cases"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	p := linearPricer{doc.Stub.Fixed, doc.Stub.PerReq, doc.Stub.PerTok}
	num := func(m map[string]any, k string) float64 { v, _ := m[k].(float64); return v }
	for _, c := range doc.Cases {
		kv := math.Inf(1)
		if v, ok := c["pk"].(float64); ok {
			kv = v
		}
		l := Load{Clients: num(c, "conc"), Requests: num(c, "nreq"), PromptMean: num(c, "Lin"), PromptSD: num(c, "sdin"),
			OutputMean: num(c, "Lout"), OutputSD: num(c, "sdout"), TokenBudget: num(c, "B"), MaxSeqs: num(c, "N"),
			AcceptLen: 1, KVTokens: kv, PreEngine: num(c, "h"),
			// The Python form is the form before the host's one-step lag and the wait at the prefill path.
			Ablate: Ablation{NoHostLag: true}}
		if k := num(c, "K"); k > 0 {
			l.DraftTokens, l.AcceptLen = k, num(c, "AL")
		}
		r, err := Solve(l, p, Summary{})
		if err != nil {
			t.Fatal(err)
		}
		// The spread of a request's time per token: the chunk-carrying steps (PF-2a) and, with speculation,
		// the accepted length, added as variances (the fast form states them as two options).
		mean := num(c, "mean_tpot")
		a, b := num(c, "p90_tpot_pf2a")/mean-1, num(c, "p90_tpot_spec")/mean-1
		wantSpread := math.Sqrt(a*a + b*b)
		if got := r.TPOTP90/r.TPOTMean - 1; math.Abs(got-wantSpread) > 0.002+0.25*wantSpread {
			t.Errorf("C=%g K=%v: p90 tpot spread is %.4f of the mean in Go and %.4f in Python", num(c, "conc"), c["K"], got, wantSpread)
		}
		tput := l.Requests * (l.PromptMean + l.OutputMean) / r.Duration
		for _, g := range []struct {
			name      string
			py, ours  float64
			tolerance float64
		}{
			{"mean ttft", num(c, "mean_ttft"), r.TTFTMean, 0.04},
			{"p90 ttft", num(c, "p90_ttft"), r.TTFTP90, 0.04},
			{"tpot", num(c, "mean_tpot"), r.TPOTMean, 0.005},
			{"throughput", num(c, "throughput_total"), tput, 0.04},
		} {
			if rel := g.ours/g.py - 1; math.Abs(rel) > g.tolerance {
				t.Errorf("C=%g pk=%v: %s is %.5g in Go and %.5g in Python (%+.1f%%, tolerance %.0f%%)", num(c, "conc"), c["pk"], g.name, g.ours, g.py, 100*rel, 100*g.tolerance)
			}
		}
	}
}
