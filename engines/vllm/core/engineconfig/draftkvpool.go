// Original to blis-vllm.

package engineconfig

import validate "github.com/inference-sim/inference-sim/substrate/contracts/check"

// DraftKVPoolIssue names what draft_kv_pool: true needs before BLIS can run it.
const DraftKVPoolIssue = NotInVLLMIssue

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
	// the refusal below covers them.
	if s := e.Speculative; s == nil || (s.Method != "dflash" && s.Method != "dspark") {
		p.Field(at+".engine.draft_kv_pool", "--draft-kv-pool needs a DFlash or DSpark drafter. "+
			"(vllm/v1/core/kv_cache_planning.py:1732-1733@6cec31a2)")
		return
	}
	if d := e.DisableHybridKVCacheManager; d != nil && *d {
		p.Field(at+".engine.draft_kv_pool", "--draft-kv-pool needs the hybrid KV cache manager; drop "+
			"--disable-hybrid-kv-cache-manager. (vllm/v1/core/kv_cache_planning.py:1734-1738@6cec31a2)")
		return
	}
	p.Field(at+".engine.draft_kv_pool", "draft_kv_pool: true is not modelled end to end: the drafter's private "+
		"block pool is ported in the scheduler (core/kv DraftPool, PlaceDraftPool and the per-pool deficits, "+
		"vllm/v1/core/kv_cache_coordinator.py:136-151, vllm/v1/core/kv_cache_manager.py:219-249,710-727@6cec31a2), but "+
		"the engine does not yet shrink the shared pool by the drafter pool's bytes and exclude the drafter's layers "+
		"from its block (get_kv_cache_configs, vllm/v1/core/kv_cache_planning.py:1584-1590, 169-200@6cec31a2) (%s)", DraftKVPoolIssue)
}
