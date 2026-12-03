package cmd

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/acceptance"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// Asking the registry under SGLang's own key (D8) loses no profile a lookup under vLLM's key found:
// every speculative configuration that resolved before still resolves, and where the registry holds
// a profile SGLang measured, the lookup finds it exactly rather than borrowing it.
func TestSGLangAcceptanceKeyLosesNoProfileAndFindsTheMeasuredOne(t *testing.T) {
	data, err := load.Open(load.Options{Catalog: testCatalogDir(), Registry: testRegistryDir()})
	if err != nil {
		t.Fatal(err)
	}
	sets := data.AcceptanceSets()
	asked, exact := 0, 0
	for _, set := range sets {
		for _, p := range set.Profiles {
			req := func(engine string) acceptance.Request {
				return acceptance.Request{
					Model: p.Model, Drafter: p.Drafter, SpeculativeMethod: p.SpeculativeMethod, NumSpecTokens: p.NumSpecTokens,
					DraftSampler: acceptance.DraftGreedy, Verifier: acceptance.VerifierStandard,
					Engine: engine, DefaultDraftSampler: acceptance.DraftGreedy, DefaultVerifier: acceptance.VerifierStandard,
					Architecture: p.Architecture, Registry: sets,
					Workload: acceptance.Workload{Category: p.Category, Thinking: p.Thinking},
				}
			}
			asked++
			viaVLLM, errVLLM := acceptance.Resolve(req("vllm"))
			viaSGLang, errSGLang := acceptance.Resolve(req("sglang"))
			if errVLLM == nil && errSGLang != nil {
				t.Errorf("%s/%s/k%d: resolves under the vllm key and not under sglang's: %v", p.Model, p.SpeculativeMethod, p.NumSpecTokens, errSGLang)
				continue
			}
			if p.Engine == "sglang" && errSGLang == nil && viaSGLang.Step == acceptance.StepExact {
				exact++
			}
			_ = viaVLLM
		}
	}
	if asked < 100 {
		t.Fatalf("only %d profiles asked; the registry's acceptance sets are not reached", asked)
	}
	if exact == 0 {
		t.Errorf("none of the profiles SGLang measured is found exactly under its own key")
	}
}
