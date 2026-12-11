// Original to blis-vllm.

package v0_35

import (
	"strings"
	"testing"
)

// enable_auto_tool_choice, tool_call_parser, tool_strict_level and reasoning_parser are taken by the
// engine block and change no simulated step. These are the source facts that rest on, at the pin:
//   - a structural tag (an xgrammar grammar) is attached only to a request that carries tools
//     (vllm/parser/abstract_parser.py:505-510); a simulated request carries none;
//   - the reasoning parser reaches the engine core only through a request's structured-output
//     request (vllm/v1/structured_output/__init__.py:116-129@3b3ffc97) or its thinking-token budget, neither of
//     which a simulated request states;
//   - Ergo's strict-thinking logits processor is added by the tokenizer mode, not by the reasoning
//     parser (vllm/model_executor/models/config.py:1002-1010@3b3ffc97), so stating the parser leaves it as it is
//     (its cost is the lowering's ergo_strict_thinking note).
func TestToolAndReasoningParsersMatchSource(t *testing.T) {
	root := vllmSource(t)
	for _, c := range []struct {
		parts []string
		want  string
		why   string
	}{
		{[]string{"vllm", "parser", "abstract_parser.py"}, "if tool_parser is None or not request.tools:\n            return request",
			"the structural tag is no longer attached only to requests that carry tools"},
		{[]string{"vllm", "v1", "structured_output", "__init__.py"}, "structured_req = request.structured_output_request\n        if structured_req is None or self.reasoner_cls is None:\n            return None",
			"the reasoning parser now reaches requests without a structured-output request"},
		{[]string{"vllm", "model_executor", "models", "config.py"}, `if model_config.skip_tokenizer_init or model_config.tokenizer_mode != "ergo":`,
			"Ergo's strict thinking is no longer gated on the tokenizer mode alone"},
		{[]string{"vllm", "tool_parsers", "tool_strict_level.py"}, `ToolStrictLevelName = Literal["auto", "function", "parameter"]`,
			"tool_strict_level's values changed"},
		{[]string{"vllm", "entrypoints", "common", "cli_args.py"}, "if args.enable_auto_tool_choice and not args.tool_call_parser:",
			"enable_auto_tool_choice no longer requires tool_call_parser"},
	} {
		if !strings.Contains(readSource(t, root, c.parts...), c.want) {
			t.Errorf("%s: %s", strings.Join(c.parts, "/"), c.why)
		}
	}
}
