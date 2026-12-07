package latencykernel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
)

// The capture-memory terms are fitted over the capture ceiling (fit_range tokens), which a step's
// tokens are not. A ceiling past the fit range is an extrapolated lookup: the price ranks it with
// transferred and names it, whatever the step (design VAL-10). Inside the range it keeps its own rank.
func TestACaptureCeilingPastTheFitRangeIsReportedExtrapolated(t *testing.T) {
	const mode = "full_and_piecewise"
	fit := []coefficient.Bound{{Dim: string(vocab.FitTokens), Low: 64, High: 1024}}
	entries := []coefficient.Entry{
		{Name: "cudagraph_capture_floor_bytes_" + mode, Method: vocab.MethodMeasured, Value: 7.5e8, Units: "bytes_per_rank"},
		{Name: "cudagraph_capture_bytes_per_mixed_token_" + mode, Method: vocab.MethodMeasured, Value: 1.6e7, Units: "bytes_per_token", FitRange: fit},
		{Name: "cudagraph_capture_bytes_per_decode_token_" + mode, Method: vocab.MethodNotCharged, Value: 0, Units: "bytes_per_token"},
	}
	trustAt := func(ceiling int) (string, int) {
		c := coeffs(t, entries)
		k := &Kernel{captureTokens: ceiling, graphModeName: mode, graphDecode: graphModeFull, graphOther: graphModePiecewise,
			captureSizes: []int{1, 2, 4, 8, ceiling}, maxNumSeqs: 1024, uniformDecodeWidth: 6}
		k.captureMemory(c, 0)
		terms := buildTrust(c.Selected())
		markBuildExtrapolated(terms, k.buildExtrapolated)
		tr := trustOf(terms, map[string]float64{"tokens": 100, "requests": 1, "context_tokens": 10})
		if extr := extrapolatedEntries(terms); (len(extr) > 0) != (tr.Flag == "extrapolated") {
			t.Errorf("ceiling %d: the selected-entry report (%v) and the price's flag (%q) disagree", ceiling, extr, tr.Flag)
		}
		return tr.Flag, tr.Rank
	}
	transferred, _ := vocab.MethodTransferred.Rank()
	if flag, rank := trustAt(8192); flag != "extrapolated" || rank != transferred {
		t.Errorf("ceiling 8192 past the fit range 64-1024: trust flag %q rank %d, want extrapolated at transferred's rank %d", flag, rank, transferred)
	}
	if flag, _ := trustAt(512); flag == "extrapolated" {
		t.Errorf("ceiling 512 inside the fit range is reported extrapolated")
	}
}
