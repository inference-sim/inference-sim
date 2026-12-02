package lowering

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// gpt-oss's MXFP4 experts run vLLM's monolithic OpenAI Triton experts on SM90: its checkpoint takes GptOssMxfp4Config,
// whose backend order puts Triton ahead of Marlin (_get_priority_backends_for_gpt_oss,
// fused_moe/oracle/mxfp4.py:402-436@4ba787ec). The monolithic class takes the router logits, so no selection launch is
// counted. Any other MXFP4 model, a stated Marlin backend and a part that is not Hopper state neither.
func TestGPTOSSOnHopperStatesTheOAITritonExperts(t *testing.T) {
	for _, chip := range []string{"h100", "h200"} {
		for _, be := range []string{"", "auto", "triton"} {
			l, err := tryLower(t, where{"gpt-oss-120b", chip, "tp: 4, pp: 1, dp: 1"}, vllmsettings.Settings{MoEBackend: be})
			if err != nil {
				t.Fatal(err)
			}
			if got := l.Plan.MoE.Experts; got != plan.ExpertsOAITritonMxfp4 {
				t.Errorf("%s moe_backend %q: experts kernel %+v, want %+v", chip, be, got, plan.ExpertsOAITritonMxfp4)
			}
			if got := l.Plan.MoE.Routing; got != plan.RoutingFused {
				t.Errorf("%s moe_backend %q: routing %q, want fused (a monolithic experts class selects inside its kernel)", chip, be, got)
			}
		}
	}
}

func TestOAITritonExpertsAreStatedOnlyWhereTheEngineRunsThem(t *testing.T) {
	cases := []struct {
		name string
		at   where
		eng  vllmsettings.Settings
	}{
		{"marlin is stated", where{"gpt-oss-120b", "h200", "tp: 4, pp: 1, dp: 1"}, vllmsettings.Settings{MoEBackend: "marlin"}},
		{"a backend outside the two", where{"gpt-oss-120b", "h200", "tp: 4, pp: 1, dp: 1"}, vllmsettings.Settings{MoEBackend: "flashinfer_cutlass"}},
		{"Blackwell runs TRT-LLM first", where{"gpt-oss-120b", "b200", "tp: 4, pp: 1, dp: 1"}, vllmsettings.Settings{}},
		{"another MXFP4 model orders its own backends", where{"kimi-k3", "h200", "tp: 8, pp: 1, dp: 1"}, vllmsettings.Settings{Quantization: "mxfp4"}},
	}
	for _, c := range cases {
		l, err := tryLower(t, c.at, c.eng)
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if l.Plan.MoE.Experts == plan.ExpertsOAITritonMxfp4 {
			t.Errorf("%s: the plan states the OAI Triton experts, which the engine does not run here", c.name)
		}
	}
}
