package latencykernel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// A run that states a MoE backend the registry has no grouped ramp for (Marlin or DeepGEMM on MXFP8 experts of a
// Blackwell part) is priced by its experts' weight format, as an unstated one is, and the Result says so: the plan
// states the kernel by name and the kernel records that the routed term is not priced by it. The price is unchanged.
func TestAStatedExpertsKernelWithNoRampIsNamedAndPricedByFormat(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	for _, lib := range []string{"marlin", "deep_gemm"} {
		in := quantCase(t, d, "minimax-m3-mxfp8", "b200")
		stated := in
		stated.Lowered = nil
		low := *in.Lowered
		low.Plan.MoE.Experts = plan.KernelImpl{Library: lib}
		stated.Lowered = &low
		a, b := mustKernel(t, in), mustKernel(t, stated)
		named := false
		for _, o := range b.assumptions {
			named = named || (o.Name == "moe_experts_kernel" && len(o.Scope) >= len(lib) && o.Scope[:len(lib)] == lib)
		}
		if !named {
			t.Errorf("%s: the stated kernel with no grouped ramp is not named in the Result: %+v", lib, b.assumptions)
		}
		for _, o := range a.assumptions {
			if o.Name == "moe_experts_kernel" {
				t.Errorf("an unstated experts kernel is recorded as one the registry lacks: %+v", o)
			}
		}
		if x, y := prefillSeconds(a, 2048), prefillSeconds(b, 2048); x != y {
			t.Errorf("%s: naming the kernel changed the price: %v s unstated, %v s stated", lib, x, y)
		}
	}
}
