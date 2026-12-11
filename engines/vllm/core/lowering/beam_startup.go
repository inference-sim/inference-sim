// Original to blis-vllm.

package lowering

import (
	"fmt"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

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
	if !isBeam(g) {
		return nil
	}
	if eng.EPLB != nil && eng.EPLB.Enabled {
		return fmt.Errorf("%s: vLLM raises NotImplementedError at startup: \"Beam has not been validated with "+
			"EPLB; run without --enable-eplb.\" (vllm/models/beam/nvidia/model.py:365-369@3b3ffc97)", beamArchitecture)
	}
	if spMoE {
		return fmt.Errorf("%s with tp %d, dp %d and expert parallelism makes the MoE input sequence-parallel "+
			"(use_sequence_parallel_moe, vllm/config/parallel.py:985-1009@3b3ffc97), and vLLM raises "+
			"NotImplementedError at startup: \"Beam has not been validated with sequence-parallel MoE (data "+
			"parallelism with expert parallelism).\" (vllm/models/beam/nvidia/model.py:370-376@3b3ffc97)",
			beamArchitecture, pl.TP, pl.DP)
	}
	if g.Global.TieWordEmbeddings {
		return fmt.Errorf("%s: vLLM raises NotImplementedError at startup: \"Beam requires "+
			"tie_word_embeddings=False.\" (vllm/models/beam/nvidia/model.py:383-384@3b3ffc97)", beamArchitecture)
	}
	return nil
}

// beamConstrainedParser is the API-server setting that makes the Beam parser grammar-constrain
// every chat request of a Beam pool, "" where none does. With VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT on, its
// default (vllm/envs.py:276,2036-2038@3b3ffc97), the parser is reasoning_parser "beam"
// (vllm/reasoning/__init__.py:91-94@3b3ffc97), or tool_call_parser "beam"
// (vllm/tool_parsers/__init__.py:101-104@3b3ffc97) with enable_auto_tool_choice, without which vLLM
// builds no tool parser (vllm/parser/parser_manager.py:34-35@3b3ffc97). Both select BeamParser
// (vllm/parser/beam.py:75-111@3b3ffc97), whose adjust_request runs on every chat or responses request
// (always_adjust_request, vllm/parser/response_template.py:645,678-690@3b3ffc97) and attaches an
// xgrammar structural tag, with or without tools: with the variable on, a request with no tool or
// output constraint is still constrained to the template (_constrain_request and _template_tag,
// vllm/parser/beam.py:122-136,192-201@3b3ffc97). Where the prompt ends at a message start, the chat
// case, the grammar holds from the first output token, reasoning included (_grammar_from_parser,
// beam.py:136; resolve_reasoning_ended, vllm/entrypoints/openai/chat_completion/protocol.py:662-667;
// the structural tag's sequence, vllm/parser/response_template_grammar.py:293-303,992-993@3b3ffc97);
// where the prompt leaves reasoning open, the grammar waits for the reasoning's end, and until then
// its bitmask rows are still sent and applied, all allowed (vllm/v1/structured_output/__init__.py:
// 222-233@3b3ffc97), so the work priced is the same. With
// the variable off (any value vLLM reads as false, such as 0) a request with no tools is not
// constrained, and a simulated request carries none. Elsewhere parsers change no step (engineconfig
// Engine.ToolCallParser).
func beamConstrainedParser(g *model.Graph, eng vllmsettings.Settings) string {
	if !isBeam(g) || !eng.BeamConstrainsOutput() {
		return ""
	}
	switch {
	case eng.ReasoningParser == "beam":
		return "reasoning_parser"
	case eng.ToolCallParser == "beam" && eng.AutoToolChoice:
		return "tool_call_parser"
	}
	return ""
}
