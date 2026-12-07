package latencykernel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// Online MXFP8 experts (plan.MoEPlan.ServedExperts) are held at one byte a weight plus one E8M0 byte
// per 32, and only the routed experts are: a shared expert, a dense GEMM and an unstated plan keep
// the stored width.
func TestServedExpertsApplyToRoutedExpertsOnly(t *testing.T) {
	mx := plan.ServedFormat{DType: "fp8", ScaleElements: 32, ScaleBytes: 1}
	routed := model.Node{Op: model.OpGroupedGEMM, Shared: model.Bool(false), Role: "experts", N: 4096, K: 8192, Experts: 256, TopK: 8}
	d, s, ok := servedExperts(mx, routed)
	if !ok || model.StoredBytes(d, s) != 1+1.0/32 {
		t.Errorf("routed experts served at %v B a weight (%v), want %v", model.StoredBytes(d, s), ok, 1+1.0/32)
	}
	for name, n := range map[string]model.Node{
		"shared": {Op: model.OpGroupedGEMM, Shared: model.Bool(true), N: 8192, K: 8192},
		"dense":  {Op: model.OpGEMM, N: 8192, K: 8192},
	} {
		if _, _, ok := servedExperts(mx, n); ok {
			t.Errorf("%s: served as the experts' online format", name)
		}
	}
	if _, _, ok := servedExperts(plan.ServedFormat{}, routed); ok {
		t.Error("an unstated plan changed the routed experts' format")
	}
}
