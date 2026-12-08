// Original to blis-vllm.

package engineconfig

import validate "github.com/inference-sim/inference-sim/substrate/contracts/check"

// kvSkipLayerKinds are the kv_cache_dtype_skip_layers words modelled: "sliding_window", which skips
// every layer vLLM builds with a sliding window (vllm/model_executor/layers/attention/attention.py:
// 333-347@3b3ffc97). vLLM also takes layer indices (cache.py:297); they are not modelled.
var kvSkipLayerKinds = map[string]bool{"sliding_window": true}

// validateErgoSettings checks the settings vLLM 3b3ffc97 takes for Ergo: the quantization_config read
// with quantization "online", and kv_cache_dtype_skip_layers.
func validateErgoSettings(p *validate.Problems, at string, e Engine) {
	// The API server refuses auto tool choice without a parser (cli_args.py:582-584@3b3ffc97), and
	// tool_strict_level is a Literal (vllm/tool_parsers/tool_strict_level.py:7@3b3ffc97).
	if e.EnableAutoToolChoice != nil && *e.EnableAutoToolChoice && e.ToolCallParser == "" {
		p.Field(at+".engine.enable_auto_tool_choice", "requires tool_call_parser (vllm/entrypoints/common/cli_args.py:582-584@3b3ffc97)")
	}
	switch e.ToolStrictLevel {
	case "", "auto", "function", "parameter":
	default:
		p.Field(at+".engine.tool_strict_level", "%q is not auto, function or parameter (vllm/tool_parsers/tool_strict_level.py:7@3b3ffc97)", e.ToolStrictLevel)
	}
	if _, err := e.OnlineMoEWeight(); err != nil {
		p.Field(at+".engine.quantization_config", "%v", err)
	}
	for _, w := range e.KVCacheDTypeSkipLayers {
		if !kvSkipLayerKinds[w] {
			p.Field(at+".engine.kv_cache_dtype_skip_layers", "%q is not modelled: only sliding_window is "+
				"(layer indices, vllm/config/cache.py:297@3b3ffc97, are not; %s)", w, NotInVLLMIssue)
		}
	}
	if len(e.KVCacheDTypeSkipLayers) > 0 && (e.CacheDType == "" || e.CacheDType == "auto") {
		p.Field(at+".engine.kv_cache_dtype_skip_layers", "skips layers from a quantized kv_cache_dtype, and "+
			"kv_cache_dtype is the model's own; vLLM applies the skip only to a quantized cache "+
			"(attention.py:333-347@3b3ffc97)")
	}
}
