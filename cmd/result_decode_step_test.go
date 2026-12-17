package cmd

import (
	"math"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/metrics"
)

// decode_step_mean_ms is the mean length of the engine steps that ran decode tokens only: a
// step carrying any prompt token (a prefill or a mixed step) is not one, so a calibration that
// targets TPOT can read the decode step alone (step_interval_mean_ms is the gap between a
// request's tokens and includes the steps prefill chunks ride in). At the cluster it is the mean
// over every instance's decode-only steps.
func TestResultStatesTheDecodeOnlyStepMean(t *testing.T) {
	if _, ok := metrics.Lookup("decode_step_mean_ms"); !ok {
		t.Fatal("decode_step_mean_ms is not in the metric registry")
	}
	decode := engine.Batch{Reqs: []engine.Scheduled{{Tokens: 1, Computed: 900, PromptLen: 100}, {Tokens: 1, Computed: 400, PromptLen: 300}}}
	prefill := engine.Batch{Reqs: []engine.Scheduled{{Tokens: 512, Computed: 0, PromptLen: 2048}}}
	mixed := engine.Batch{Reqs: append([]engine.Scheduled{{Tokens: 64, Computed: 1984, PromptLen: 2048}}, decode.Reqs...)}
	var a, b sim.BusyLedger
	a.Record(nil, prefill, 0, 10_000)
	a.Record(nil, decode, 10_000, 14_000)
	a.Record(nil, decode, 14_000, 18_000)
	a.Record(nil, mixed, 18_000, 30_000)
	a.Record(nil, decode, 30_000, 34_000)
	b.Record(nil, decode, 0, 8_000)
	one := busyFigures([]busyInstance{{ledger: &a, gpus: 1}}, 0, 40_000)
	if got, ok := one["decode_step_mean_ms"].(float64); !ok || math.Abs(got-4.0) > 1e-9 {
		t.Errorf("one instance: decode_step_mean_ms %v, want 4 (three decode-only steps of 4 ms; the prefill and mixed steps are not counted)", one["decode_step_mean_ms"])
	}
	both := busyFigures([]busyInstance{{ledger: &a, gpus: 1}, {ledger: &b, gpus: 1}}, 0, 40_000)
	if got, ok := both["decode_step_mean_ms"].(float64); !ok || math.Abs(got-5.0) > 1e-9 {
		t.Errorf("two instances: decode_step_mean_ms %v, want 5 (4, 4, 4 and 8 ms)", both["decode_step_mean_ms"])
	}
	var none sim.BusyLedger
	none.Record(nil, prefill, 0, 10_000)
	if _, ok := busyFigures([]busyInstance{{ledger: &none, gpus: 1}}, 0, 40_000)["decode_step_mean_ms"]; ok {
		t.Error("a window with no decode-only step states a decode_step_mean_ms")
	}
}
