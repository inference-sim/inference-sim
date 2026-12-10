package lowering

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// SIM-9: BeamForCausalLM.__init__ raises at startup on EPLB, on a sequence-parallel MoE input and
// on tied embeddings (vllm/models/beam/nvidia/model.py:365-376,383-384@3b3ffc97). Each refusal has
// its smallest triggering pool and the closest pool vLLM starts; a model that is not Beam is not
// refused for the same pool.
func TestBeamRefusesWhatItsModelRaisesAtStartup(t *testing.T) {
	const nvfp4 = "beam-1.0-501b-a23b-nvfp4"
	eplb := vllmsettings.Settings{EPLB: &vllmsettings.EPLB{Enabled: true}}
	twoSided := vllmsettings.Settings{All2AllBackend: "flashinfer_nvlink_two_sided"}
	beam, err := data.Model(nvfp4)
	if err != nil {
		t.Fatal(err)
	}
	tiedGraph := *beam
	tiedGraph.Global.TieWordEmbeddings = true
	tied := &tiedGraph
	for _, c := range []struct {
		name    string
		at      where
		s       vllmsettings.Settings
		graph   *model.Graph
		refused string
	}{
		{"EPLB on the smallest expert-parallel pool", where{nvfp4, "gb200-nvl72", "tp: 1, pp: 1, dp: 2, enable_expert_parallel: true"}, eplb, nil,
			"Beam has not been validated with EPLB"},
		{"the same pool without EPLB starts", where{nvfp4, "gb200-nvl72", "tp: 1, pp: 1, dp: 2, enable_expert_parallel: true"}, vllmsettings.Settings{}, nil, ""},
		{"tp 2 and dp 2 with expert parallelism on the default backend", where{nvfp4, "gb200-nvl72", "tp: 2, pp: 1, dp: 2, enable_expert_parallel: true"},
			vllmsettings.Settings{}, nil, "Beam has not been validated with sequence-parallel MoE"},
		{"the same on a backend outside the sequence-parallel set starts", where{nvfp4, "gb200-nvl72", "tp: 2, pp: 1, dp: 2, enable_expert_parallel: true"},
			twoSided, nil, ""},
		{"the same layout without expert parallelism starts", where{nvfp4, "gb200-nvl72", "tp: 2, pp: 1, dp: 2"}, vllmsettings.Settings{}, nil, ""},
		{"tp 1 under dp 4 with expert parallelism starts", where{nvfp4, "gb200-nvl72", "tp: 1, pp: 1, dp: 4, enable_expert_parallel: true"},
			vllmsettings.Settings{}, nil, ""},
		{"tied embeddings", where{nvfp4, "gb200-nvl72", "tp: 4, pp: 1, dp: 1"}, vllmsettings.Settings{}, tied, "Beam requires tie_word_embeddings=False"},
		{"untied embeddings start", where{nvfp4, "gb200-nvl72", "tp: 4, pp: 1, dp: 1"}, vllmsettings.Settings{}, beam, ""},
		{"another MoE model is not refused EPLB here", where{"qwen3.5-397b-a17b-nvfp4", "gb200-nvl72", "tp: 1, pp: 1, dp: 2, enable_expert_parallel: true"},
			eplb, nil, ""},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, err := tryLower(t, c.at, c.s, c.graph)
			if c.refused == "" {
				if err != nil {
					t.Fatalf("refused: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), c.refused) || !strings.Contains(err.Error(), "vllm/models/beam/nvidia/model.py") {
				t.Fatalf("err = %v, want vLLM's %q citing vllm/models/beam/nvidia/model.py", err, c.refused)
			}
		})
	}
}

// With VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT on (vLLM's default, vllm/envs.py:276,2036-2038@3b3ffc97), the
// Beam parser grammar-constrains every chat request (vllm/parser/beam.py:122-136,192-201@3b3ffc97): the
// pool runs, its sampling plan adds the bitmask kernel and awaits the host, and a note names what is not
// priced. Stated off, or with no Beam parser built (the tool parser needs enable_auto_tool_choice,
// vllm/parser/parser_manager.py:34-35@3b3ffc97), or on another model, the plan is the parser-free one.
// The refusal that remains, a sampler awaiting the host under pipeline parallelism, is the kernel's
// (latencykernel TestASamplerThatAwaitsTheHostIsRefusedUnderPipelineParallelism).
func TestBeamParserConstrainsEveryRequestUnlessItsOutputGrammarIsOff(t *testing.T) {
	at := where{"beam-1.0-501b-a23b-nvfp4", "gb200-nvl72", "tp: 4, pp: 1, dp: 1"}
	on := vllmsettings.Settings{ReasoningParser: "beam"}
	stated := func(v string) *string { return &v }
	free := func(at where) plan.SamplingPlan {
		l, err := tryLower(t, at, vllmsettings.Settings{})
		if err != nil {
			t.Fatal(err)
		}
		return l.Plan.Sampling
	}
	for _, c := range []struct {
		name        string
		at          where
		s           vllmsettings.Settings
		constrained bool
	}{
		{"reasoning parser beam at the default", at, on, true},
		{"reasoning parser beam with the variable stated true", at,
			vllmsettings.Settings{ReasoningParser: "beam", BeamAlwaysConstrainOutput: stated("True")}, true},
		{"reasoning parser beam with the variable stated off", at,
			vllmsettings.Settings{ReasoningParser: "beam", BeamAlwaysConstrainOutput: stated("0")}, false},
		{"tool parser beam with auto tool choice", at,
			vllmsettings.Settings{ToolCallParser: "beam", AutoToolChoice: true}, true},
		{"tool parser beam without auto tool choice builds no parser", at,
			vllmsettings.Settings{ToolCallParser: "beam"}, false},
		{"no parser", at, vllmsettings.Settings{}, false},
		{"another reasoning parser", at, vllmsettings.Settings{ReasoningParser: "qwen3"}, false},
		{"another model with the beam parser", where{"qwen3.5-397b-a17b-nvfp4", "gb200-nvl72", "tp: 4, pp: 1, dp: 1"}, on, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			l, err := tryLower(t, c.at, c.s)
			if err != nil {
				t.Fatalf("refused: %v", err)
			}
			want := free(c.at)
			noted := false
			for _, n := range l.Notes {
				if n.Name == "grammar_constrained_decoding" {
					parser := "reasoning_parser"
					if c.s.ReasoningParser != "beam" {
						parser = "tool_call_parser"
					}
					noted = n.Value == "priced in part" && strings.HasPrefix(n.Reason, parser+" \"beam\"") &&
						strings.Contains(n.Reason, "NOT priced") && strings.Contains(n.Reason, beamGrammarIssue)
				}
			}
			if c.constrained {
				want.ProcessorLaunches += beamBitmaskLaunches
				want.ProcessorBytesPerElement += beamBitmaskBytesPerElement
				want.AwaitsHost = true
			}
			if l.Plan.Sampling != want || noted != c.constrained {
				t.Fatalf("sampling %+v, noted %v; want %+v, noted %v", l.Plan.Sampling, noted, want, c.constrained)
			}
		})
	}
}

// vLLM reads VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT as "true" or "1", in any case, for on and anything else
// for off, and on when unset (vllm/envs.py:2036-2038@3b3ffc97).
func TestBeamAlwaysConstrainOutputReadsAsVLLMReadsIt(t *testing.T) {
	for _, c := range []struct {
		env        map[string]string
		on, stated bool
	}{
		{nil, true, false},
		{map[string]string{"VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT": "1"}, true, true},
		{map[string]string{"VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT": "TRUE"}, true, true},
		{map[string]string{"VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT": "0"}, false, true},
		{map[string]string{"VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT": "false"}, false, true},
		{map[string]string{"VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT": "yes"}, false, true},
	} {
		s := vllmsettings.Of(engineconfig.Engine{Env: c.env})
		if s.BeamConstrainsOutput() != c.on || (s.BeamAlwaysConstrainOutput != nil) != c.stated {
			t.Errorf("env %v: on %t stated %t, want %t %t", c.env, s.BeamConstrainsOutput(),
				s.BeamAlwaysConstrainOutput != nil, c.on, c.stated)
		}
	}
}

// Beam's DFlash2 drafter has 40 attention heads and runs at the target's tensor width, so vLLM
// refuses it on a BF16 TP16 pool (four GB200 trays) with the drafter's own verify_with_parallel_config
// message (vllm/config/speculative.py:2021-2023, vllm/config/model.py:1692-1698@3b3ffc97), and runs
// it at TP8, where 40 % 8 == 0. Without the drafter TP16 runs (48 heads).
func TestBeamDFlash2DrafterRefusedAtTP16(t *testing.T) {
	target, err := data.Model("beam-1.0-501b-a23b")
	if err != nil {
		t.Fatal(err)
	}
	draft, err := data.Model("beam-1.0-501b-a23b-dflash2")
	if err != nil {
		t.Fatal(err)
	}
	s := vllmsettings.Settings{BlockSize: 64, Speculative: &vllmsettings.Speculative{Method: "dflash", NumSpecTokens: 7,
		DraftModel: draft.Name, AttentionBackend: "FLASH_ATTN"}}
	_, err = tryLowerEngine(t, where{target.Name, "gb200-nvl72", "tp: 16, pp: 1, dp: 1"}, "block_size: 64", s, target, draft)
	if err == nil || !strings.Contains(err.Error(), "Total number of attention heads (40) must be divisible by tensor parallel size (16).") {
		t.Fatalf("TP16 with the DFlash2 drafter: err = %v, want vLLM's refusal", err)
	}
	if _, err := tryLowerEngine(t, where{target.Name, "gb200-nvl72", "tp: 8, pp: 1, dp: 1"}, "block_size: 64", s, target, draft); err != nil {
		t.Errorf("TP8 with the DFlash2 drafter: %v", err)
	}
	if _, err := tryLower(t, where{target.Name, "gb200-nvl72", "tp: 16, pp: 1, dp: 1"}, vllmsettings.Settings{BlockSize: 64}); err != nil {
		t.Errorf("TP16 without a drafter: %v", err)
	}
}
