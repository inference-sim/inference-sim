// Original to blis-vllm.

package engineconfig

import validate "github.com/inference-sim/inference-sim/substrate/contracts/check"

// validateDraftKVPool checks the two settings build pr-72024 (`vllm-project/vllm#72024` at
// 6cec31a2) adds. They decode only under that build (refuseNotInVLLM), so on the pin and every
// other build both are unset and nothing here runs.
func validateDraftKVPool(p *validate.Problems, at string, e Engine) {
	if f := e.DraftKVPoolCacheFraction; f != nil {
		// Field(default=4.0, ge=0) (vllm/config/cache.py:427@6cec31a2).
		if p.FiniteField(at+".engine.draft_kv_pool_cache_fraction", *f) && *f < 0 {
			p.Field(at+".engine.draft_kv_pool_cache_fraction",
				"Input should be greater than or equal to 0, got %v (vllm/config/cache.py:427@6cec31a2)", *f)
		}
	}
	if !e.DraftKVPool {
		return
	}
	// _pop_draft_kv_pool_layers refuses these at startup (vllm/v1/core/kv_cache_planning.py:1730-1738@6cec31a2).
	// Its other refusals (HiSparse, a custom KV cache placement, a KV connector other than
	// NixlConnector, a KV consumer without max_num_inflight_kv_loads, no drafter sliding-window
	// layer, non-uniform drafter layers; :1739-1776) read state the engine block does not hold;
	// core/vllm draftPool and sched.New refuse what BLIS does not model (pipeline parallelism, a KV
	// connector).
	if s := e.Speculative; s == nil || (s.Method != "dflash" && s.Method != "dspark") {
		p.Field(at+".engine.draft_kv_pool", "--draft-kv-pool needs a DFlash or DSpark drafter. "+
			"(vllm/v1/core/kv_cache_planning.py:1732-1733@6cec31a2)")
		return
	}
	if d := e.DisableHybridKVCacheManager; d != nil && *d {
		p.Field(at+".engine.draft_kv_pool", "--draft-kv-pool needs the hybrid KV cache manager; drop "+
			"--disable-hybrid-kv-cache-manager. (vllm/v1/core/kv_cache_planning.py:1734-1738@6cec31a2)")
	}
}
