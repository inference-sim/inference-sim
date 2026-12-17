package price

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// An ungated routed expert (Node.Ungated: an up and a down projection, Ergo's relu2_no_mul experts,
// vllm/models/ergo/nvidia/moe.py:155@3b3ffc97) holds two matrices of N x K, a gated one three: the
// weight bytes and the FLOPs a routed token pays are 2/3 of the gated expert's, and a shared expert
// stated on the routed node follows the same form.
func TestAnUngatedExpertHoldsTwoMatrices(t *testing.T) {
	const n, k = 4096, 8192
	plan := func(ungated bool) PlannedLayer {
		t.Helper()
		pl, err := planNodes("", []model.Node{{Op: model.OpGroupedGEMM, Shared: model.Bool(false), Role: "experts",
			N: n, K: k, Experts: 256, TopK: 8, Ungated: ungated, SharedExperts: 1}}, emitAll{}, PlanOptions{
			WeightBytesPerParam: func(model.Node) float64 { return 2 },
			Format:              func(model.Node) Format { return Format{DType: model.DTypeBF16} },
		}, k)
		if err != nil {
			t.Fatal(err)
		}
		return pl
	}
	gated, ungated := plan(false), plan(true)
	if got, want := ungated.ExpertWeightBytesPerExpert, 2.0*n*k*2; got != want {
		t.Errorf("ungated expert weight %v B, want %v", got, want)
	}
	if got, want := gated.ExpertWeightBytesPerExpert, 3.0*n*k*2; got != want {
		t.Errorf("gated expert weight %v B, want %v", got, want)
	}
	if got, want := ungated.ExpertFLOPsPerTokenPerExpert, 2*2.0*n*k; got != want {
		t.Errorf("ungated expert FLOPs %v, want %v", got, want)
	}
	if got, want := ungated.SharedExpertWeightBytes/gated.SharedExpertWeightBytes, 2.0/3; got != want {
		t.Errorf("ungated shared expert / gated = %v, want %v", got, want)
	}
	if ungated.ExpertMatrices != 2 || gated.ExpertMatrices != 3 {
		t.Errorf("matrices: ungated %d, gated %d", ungated.ExpertMatrices, gated.ExpertMatrices)
	}
}
