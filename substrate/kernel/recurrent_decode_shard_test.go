package latencykernel

import (
	"math"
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
