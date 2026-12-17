// Original to blis-vllm.

package kernelmodel

import (
	"testing"

	sim "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"
)

// shapesOf is each rank's requests as the lockstep path takes them.
func shapesOf(batches [][]*sim.Request) [][]ReqShape {
	ranks := make([][]ReqShape, len(batches))
	for i, b := range batches {
		for _, r := range b {
			ranks[i] = append(ranks[i], shapeOf(r))
		}
	}
	return ranks
}

// Build pr-71223's ErgoMegaMoE routes no padding row under VLLM_MOE_SKIP_PADDING's default 1
// (vllm/envs.py:1775@42df5c5d): the runner marks the lockstep pad and an idle rank's dummy batch as
// padding (vllm/v1/worker/gpu/model_runner.py:1501-1504, 2016@3b3ffc97) and prepare_megamoe gives each
// padded token expert id -1 (vllm/model_executor/layers/fused_moe/prepare_megamoe.py:128@42df5c5d).
// So beside an idle rank, a rank's experts and dispatch see only its real tokens: the step prices as
// that rank's batch with the group handing the experts its own tokens, below the price with the
// dummy rank's pad routed. The pin's Ergo MoE (moe_backend auto) keeps routing the pad, so its
// price is unchanged.
func TestErgoMegaMoERoutesNoPaddingRow(t *testing.T) {
	for _, c := range []struct {
		scenario string
		unrouted bool
	}{
		{"ergo-gb200-dep2-tp4-pr71223.yaml", true},
		{"ergo-gb200-dep2-tp4.yaml", false},
	} {
		t.Run(c.scenario, func(t *testing.T) {
			m, err := openScenarioDir(t, "ergo", c.scenario, "")
			if err != nil {
				t.Fatal(err)
			}
			if m.pad.ceiling <= 0 {
				t.Fatalf("%s runs CUDA graphs; the lockstep pad must apply", c.scenario)
			}
			light := decodes(1, 4096)
			own := m.batchOf(light).PaddedTokens()
			ranks := [][]*sim.Request{light, nil}
			kbs := m.lockstepBatches(shapesOf(ranks), false)
			padded := own + kbs[1].PaddedTokens()
			got := acrossDP(m, ranks)[0]
			routedPad := priceInGroup(m, light, padded)
			if !c.unrouted {
				if kbs[0].GroupTokens != padded || got != routedPad {
					t.Errorf("the pin's MoE routes the dummy rank's pad: group tokens %d (want %d), price %d (want %d)",
						kbs[0].GroupTokens, padded, got, routedPad)
				}
				return
			}
			if kbs[0].GroupTokens != own || kbs[1].GroupTokens != kbs[1].PaddedTokens() {
				t.Errorf("group tokens %d and %d, want the real %d (floored at each rank's own padded count %d)",
					kbs[0].GroupTokens, kbs[1].GroupTokens, own, kbs[1].PaddedTokens())
			}
			if want := priceInGroup(m, light, own); got != want {
				t.Errorf("beside an idle rank the step priced %d, want %d: the experts see only the real tokens", got, want)
			}
			if got >= routedPad {
				t.Errorf("the step priced %d, no less than %d with the dummy rank's pad routed", got, routedPad)
			}
		})
	}
}
