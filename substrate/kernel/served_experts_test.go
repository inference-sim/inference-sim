package latencykernel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/load"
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

// SUB-11: the two formats the engine states for Ergo move a price. Online MXFP8 experts
// (MoEPlan.ServedExperts, each of its three parts) move the resident weights; a sliding-window
// layer kept at the model dtype under an FP8 cache (CacheFormat.SlidingWindowElementBytes) moves
// the KV bytes a sequence holds.
func TestErgosServedFormatsMoveAPrice(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	const layout = "tp: 4, pp: 1, dp: 1"
	mx := plan.ServedFormat{DType: "fp8", ScaleElements: 32, ScaleBytes: 1}
	served := func(f plan.ServedFormat) string {
		return pricesOf(newKernel(t, planCase(t, d, "ergo-bf16", "gb200-nvl72", 1, layout,
			func(l *plan.Lowered) { l.Plan.MoE.ServedExperts = f })))
	}
	was := served(mx)
	for name, f := range map[string]plan.ServedFormat{
		"DType":         {},
		"ScaleElements": {DType: "fp8", ScaleElements: 16, ScaleBytes: 1},
		"ScaleBytes":    {DType: "fp8", ScaleElements: 32, ScaleBytes: 2},
	} {
		if served(f) == was {
			t.Errorf("ServedFormat.%s: stating another value leaves every price unchanged", name)
		}
	}
	window := func(w float64) string {
		return pricesOf(newKernel(t, planCase(t, d, "ergo", "gb200-nvl72", 1, layout,
			func(l *plan.Lowered) { l.Plan.Cache.ElementBytes, l.Plan.Cache.SlidingWindowElementBytes = 1, w })))
	}
	if window(0) == window(2) {
		t.Error("CacheFormat.SlidingWindowElementBytes: stating another value leaves every price unchanged")
	}
}

func newKernel(t *testing.T, in Inputs) *Kernel {
	t.Helper()
	k, err := New(in)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return k
}

// A served format with no block scale (an fp8 expert at a per-tensor scale) is priced at its
// element width, not a nil dereference: servedExperts returns no scale when ScaleElements is 0, and
// the format the cost model reads keeps none.
func TestServedExpertsWithoutAScaleArePriced(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	const layout = "tp: 4, pp: 1, dp: 1"
	in := planCase(t, d, "ergo-bf16", "gb200-nvl72", 1, layout,
		func(l *plan.Lowered) { l.Plan.MoE.ServedExperts = plan.ServedFormat{DType: "fp8"} })
	var k *Kernel
	func() {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("New panics on a served format with no scale: %v", r)
			}
		}()
		k = newKernel(t, in)
	}()
	scaled := newKernel(t, planCase(t, d, "ergo-bf16", "gb200-nvl72", 1, layout,
		func(l *plan.Lowered) {
			l.Plan.MoE.ServedExperts = plan.ServedFormat{DType: "fp8", ScaleElements: 32, ScaleBytes: 1}
		}))
	if pricesOf(k) == pricesOf(scaled) {
		t.Error("the unscaled format is priced as the block-scaled one")
	}
}
