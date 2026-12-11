// Original to blis-vllm.

package latencykernel_test

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	latencykernel "github.com/inference-sim/inference-sim/substrate/kernel"
)

// D3: Beam's MegaMoE layout (flashinfer_moe_ep_cutedsl at DP4 with expert parallelism on a GB200
// tray) dispatches and combines inside FlashInfer's MoE-EP megakernel, which moves each token's
// hidden state to the ranks holding its top-k experts and back (flashinfer_moe_ep.py:409-631@3b3ffc97).
// The step prices that communication as the routed all-to-all the one-sided NVLink backend is priced
// as on the same layout, not as the dense all-gather and reduce-scatter pair of the
// allgather_reducescatter backend, which moves every rank's tokens to every rank.
func TestBeamMegaMoEPricesARoutedDispatch(t *testing.T) {
	in := fixtureInputs(t, "beam-nvfp4-gb200-dep4-megamoe.yaml")
	mega := build(t, in)
	with := func(all2all string) *latencykernel.Kernel {
		in := fixtureInputs(t, "beam-nvfp4-gb200-dep4-megamoe.yaml")
		e := mustDecode(t, in.Deployment.Pools[0])
		e.MoEBackend, e.All2AllBackend = "", all2all
		setEngine(t, &in.Deployment.Pools[0], e)
		return build(t, in)
	}
	oneSided, agrs := with("flashinfer_nvlink_one_sided"), with("allgather_reducescatter")
	for _, requests := range []int{1, 16, 64} {
		b := decodeBatch(requests, 1, 2048)
		m := mega.StepTime(b).PerResource[kernel.ResourceNVLink]
		o := oneSided.StepTime(b).PerResource[kernel.ResourceNVLink]
		a := agrs.StepTime(b).PerResource[kernel.ResourceNVLink]
		if m <= 0 || m != o || m >= a {
			t.Errorf("%d requests: NVLink %v under the megakernel, %v one-sided, %v gather-and-scatter; want the "+
				"megakernel priced as the routed all-to-all, below the dense pair", requests, m, o, a)
		}
	}
}
