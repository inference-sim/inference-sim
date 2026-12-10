// Original to blis-vllm.

package lowering

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// beamArch is Beam's architecture name (vllm/model_executor/models/registry.py:84@3b3ffc97).
const beamArch = "BeamForCausalLM"

func isBeamGraph(g *model.Graph) bool { return strings.TrimSpace(g.Global.Architecture) == beamArch }

// refuseBeamStartup refuses the pools BeamForCausalLM.__init__ raises on at startup, with vLLM's own
// messages (vllm/models/beam/nvidia/model.py:365-376,383-384@3b3ffc97). On CUDA vLLM imports the
// nvidia tree (vllm/models/beam/__init__.py:20-41@3b3ffc97); the amd tree raises the same three
// (vllm/models/beam/amd/model.py:275-292@3b3ffc97) and is imported on ROCm only.
//
//   - EPLB: "Beam has not been validated with EPLB" (model.py:365-369).
//   - parallel_config.use_sequence_parallel_moe (model.py:370-376): the all2all backend in the
//     sequence-parallel set, expert parallelism, TP > 1 and DP > 1 (vllm/config/parallel.py:985-1009@3b3ffc97),
//     which the rules pack's SequenceParallelMoE states and the caller passes as spMoE.
//   - tie_word_embeddings (model.py:383-384).
func refuseBeamStartup(g *model.Graph, eng vllmsettings.Settings, pl deployment.Parallelism, spMoE bool) error {
	if !isBeamGraph(g) {
		return nil
	}
	if eng.EPLB != nil && eng.EPLB.Enabled {
		return fmt.Errorf("%s: vLLM raises NotImplementedError at startup: \"Beam has not been validated with "+
			"EPLB; run without --enable-eplb.\" (vllm/models/beam/nvidia/model.py:365-369@3b3ffc97)", beamArch)
	}
	if spMoE {
		return fmt.Errorf("%s with tp %d, dp %d and expert parallelism makes the MoE input sequence-parallel "+
			"(use_sequence_parallel_moe, vllm/config/parallel.py:985-1009@3b3ffc97), and vLLM raises "+
			"NotImplementedError at startup: \"Beam has not been validated with sequence-parallel MoE (data "+
			"parallelism with expert parallelism).\" (vllm/models/beam/nvidia/model.py:370-376@3b3ffc97)",
			beamArch, pl.TP, pl.DP)
	}
	if g.Global.TieWordEmbeddings {
		return fmt.Errorf("%s: vLLM raises NotImplementedError at startup: \"Beam requires "+
			"tie_word_embeddings=False.\" (vllm/models/beam/nvidia/model.py:383-384@3b3ffc97)", beamArch)
	}
	return nil
}

// beamGrammarIssue is the open issue about pricing vLLM's grammar-constrained decoding
// (ISSUE-TBD-1: to be filed; its title and body are drafted for the maintainer).
const beamGrammarIssue = "ISSUE-TBD-1"

// refuseBeamConstrainedOutput refuses a Beam pool whose API server runs the Beam parser with
// VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT on, its default (vllm/envs.py:276,2036-2038@3b3ffc97). The
// parser is reasoning_parser "beam" (vllm/reasoning/__init__.py:91-94@3b3ffc97), or tool_call_parser
// "beam" (vllm/tool_parsers/__init__.py:101-104@3b3ffc97) with enable_auto_tool_choice, without which
// vLLM builds no tool parser (vllm/parser/parser_manager.py:34-35@3b3ffc97). Both select BeamParser
// (vllm/parser/beam.py:75-111@3b3ffc97), whose adjust_request (vllm/parser/response_template.py:
// 678-690@3b3ffc97) attaches an xgrammar structural tag to every chat or responses request, with or
// without tools: with the variable on, a request with no tool or output constraint is still
// constrained to the template (_constrain_request and _template_tag, vllm/parser/beam.py:122-136,
// 194-199@3b3ffc97). Every such request then runs grammar-constrained decoding (a bitmask filled and
// applied each step, and the step boundary it imposes under async scheduling), which BLIS does not
// price on vLLM. Elsewhere parsers change no step (engineconfig Engine.ToolCallParser), so stating
// the variable off (any value vLLM reads as false, such as 0 or false) runs.
func refuseBeamConstrainedOutput(g *model.Graph, eng vllmsettings.Settings) error {
	if !isBeamGraph(g) || !eng.BeamConstrainsOutput() {
		return nil
	}
	parser := ""
	switch {
	case eng.ReasoningParser == "beam":
		parser = "reasoning_parser"
	case eng.ToolCallParser == "beam" && eng.AutoToolChoice:
		parser = "tool_call_parser"
	default:
		return nil
	}
	state := "at its default, true"
	if v := eng.BeamAlwaysConstrainOutput; v != nil {
		state = "stated " + strconv.Quote(*v)
	}
	return fmt.Errorf("%s \"beam\" on %s with env %s %s: the Beam parser attaches an xgrammar structural tag "+
		"to every chat request, with or without tools (vllm/parser/beam.py:122-136,194-199, "+
		"vllm/parser/response_template.py:678-690, vllm/envs.py:276,2036-2038@3b3ffc97), and BLIS does not "+
		"price grammar-constrained decoding on vLLM (%s); state env %s: \"0\" to serve unconstrained output",
		parser, beamArch, vllmsettings.BeamAlwaysConstrainOutputEnv, state, beamGrammarIssue,
		vllmsettings.BeamAlwaysConstrainOutputEnv)
}
