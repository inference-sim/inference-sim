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
