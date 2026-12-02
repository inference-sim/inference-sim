package latencykernel

import (
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// gpt-oss's MXFP4 experts run vLLM's monolithic OpenAI Triton kernel on a Hopper part, which has its own ramp and
// per-layer floor in the registry (gemm_*_w4a16_mxfp4_grouped_oai_triton). A few-token decode step then pays each
// layer's measured floor that the Marlin ramp the experts were priced on before does not charge, so the step costs
// more than with the kernel unstated, and the price reads the kernel's own entries.
func TestOAITritonExpertsPayTheirKernelsFloorOnHopper(t *testing.T) {
	d := mustEmbedded(t)
	for _, chip := range []string{"h100", "h200"} {
		for _, n := range []int{1, 4} {
			stated, k := oaiStep(t, d, chip, n, plan.ExpertsOAITritonMxfp4)
			unstated, _ := oaiStep(t, d, chip, n, plan.KernelImpl{})
			if min := time.Duration(k.plan.TotalLayers) * 10 * time.Microsecond; stated-unstated < min {
				t.Errorf("%s, %d decodes: OAI Triton experts cost %v, unstated %v: the kernel's floor is at least %v dearer over %d layers",
					chip, n, stated, unstated, min, k.plan.TotalLayers)
			}
			var names strings.Builder
			for _, o := range k.Provenance() {
				names.WriteString(o.Name + "\n")
			}
			for _, want := range []string{"gemm_floor_w4a16_mxfp4_grouped_oai_triton", "gemm_eps_max_w4a16_mxfp4_grouped_oai_triton"} {
				if !strings.Contains(names.String(), want) {
					t.Errorf("%s: the price does not read %s:\n%s", chip, want, names.String())
				}
			}
		}
	}
}
