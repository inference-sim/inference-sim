package latencykernel

import (
	"math"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/load"
)

// A recurrent layer's decode-phase state update is split over the tensor-parallel group by heads:
// each rank scans its tp-th share of the heads (vLLM and SGLang shard the gated delta rule's heads,
// as recurrentRankBytes does the state). The registry's decode pair is fitted at the model's own
// head count (the gdn_perf rows at num_v_heads 64 for Qwen3.5-397B), and the measured kernel's time
// past its floor is proportional to the heads it scans (AISimulate B200 gdn_perf, vLLM 0.25.0, 512
// tokens: 0.678 ms at 64 heads, 0.180 at 16). So at tp 4 a rank's decode update past the floor is a
// quarter of tp 1's, which matches the 16-head rows the table measures.
func TestARecurrentLayersDecodeUpdateIsSplitOverTheTensorParallelGroup(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	price := func(tp string) (float64, float64) {
		k := mustKernel(t, planCase(t, d, "qwen3.5-397b-a17b-fp8", "b200", 1, tp, nil))
		for i := range k.plan.Layers {
			l := &k.plan.Layers[i]
			if l.RecurrentKind == "" {
				continue
			}
			fr := k.recurrent[l.RecurrentKind]
			s := &stepShape{decodeTokens: 512}
			return k.recurrentSeconds(l, s), fr.floor.Seconds()
		}
		t.Fatal("no recurrent layer in the plan")
		return 0, 0
	}
	one, floor := price("tp: 1, pp: 1, dp: 1")
	t.Logf("tp1 %.4f ms floor %.4f ms", one*1e3, floor*1e3)
	four, _ := price("tp: 4, pp: 1, dp: 1")
	if got, want := (four-floor)/(one-floor), 0.25; math.Abs(got-want) > 1e-9 {
		t.Errorf("tp 4 prices a rank's decode update past the floor at %.3f of tp 1's, want %.2f (the rank scans a quarter of the heads)", got, want)
	}
	if ms := four * 1e3; math.Abs(ms-0.180)/0.180 > 0.10 {
		t.Errorf("a tp 4 rank's 512-token decode update is %.3f ms; the measured kernel at its 16 heads takes 0.180 ms", ms)
	}
}

// pastFloor is the decode time of one recurrent layer of the named model, 512 tokens, past the
// registry pair's floor.
func recurrentPastFloor(t *testing.T, d *load.Data, name, chip, par string) float64 {
	t.Helper()
	k := mustKernel(t, planCase(t, d, name, chip, 1, par, nil))
	for i := range k.plan.Layers {
		l := &k.plan.Layers[i]
		if l.RecurrentKind == "" {
			continue
		}
		fr := k.recurrent[l.RecurrentKind]
		return k.recurrentSeconds(l, &stepShape{decodeTokens: 512}) - fr.floor.Seconds()
	}
	t.Fatalf("%s has no recurrent layer", name)
	return 0
}

// The gdn pair is fitted at Qwen3.5-397B's 64 heads. A model with fewer heads runs a smaller scan
// on the same kernel, so it is priced at its own share of the fitted time, at tp 1 as at tp 2.
func TestARecurrentModelOfAnotherHeadCountIsPricedAtItsOwnShareOfTheFit(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	fit := recurrentPastFloor(t, d, "qwen3.5-397b-a17b-fp8", "b200", "tp: 1, pp: 1, dp: 1") // 64 heads
	for _, c := range []struct {
		model, par string
		want       float64
	}{
		{"qwen3.8-27b", "tp: 1, pp: 1, dp: 1", 48.0 / 64},
		{"qwen3.6-35b-a3b", "tp: 1, pp: 1, dp: 1", 32.0 / 64},
		{"qwen3.6-35b-a3b", "tp: 2, pp: 1, dp: 1", 16.0 / 64},
	} {
		got := recurrentPastFloor(t, d, c.model, "b200", c.par) / fit
		if math.Abs(got-c.want) > 1e-9 {
			t.Errorf("%s at %s prices its decode scan at %.4f of the fitted model's, want %.4f (its heads over the fit's 64)",
				c.model, c.par, got, c.want)
		}
	}
}

// The engines shard a recurrent layer's heads and assert that tp divides them, so a tp above or
// not dividing the head count is refused by name rather than priced.
func TestATensorParallelWidthThatDoesNotDivideTheRecurrentHeadsIsRefused(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := planCase(t, d, "qwen3.6-35b-a3b", "b200", 1, "tp: 8, pp: 1, dp: 1", nil) // 32 heads
	if err := refuseUnsplittableRecurrentHeads(in.Model, 8); err != nil {
		t.Errorf("tp 8 divides 32 heads and must be priced: %v", err)
	}
	for _, tp := range []int{5, 64} {
		err := refuseUnsplittableRecurrentHeads(in.Model, tp)
		if err == nil || !strings.Contains(err.Error(), "does not divide the 32 heads") {
			t.Errorf("tp %d over 32 gated-delta-rule heads: error %v, want a refusal naming the heads", tp, err)
		}
	}
}
