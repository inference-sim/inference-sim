// Moved from inference-sim/sim/kernelmodel/prefix_hit.go at ca532abca209af41425c007974a5f3ef336f5981.

package kernelmodel

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	sim "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
)

// prefixLayout is what of the model's KV cache groups decides how a prefix hit is cut.
type prefixLayout struct {
	// known is false where the layout is not one this adapter maps; the hit then stays the
	// full-attention prefix and why is recorded in note.
	known bool
	note  string
	// v41 is DeepSeek-V4.1's layout: a full-attention group (compressed KV and indexer keys
	// at the engine block), sliding-window groups and compressor rings.
	v41                 bool
	window, windowBlock int
	// No group drops an EAGLE block: vLLM 3b3ffc97 removed EAGLE block dropping, and every block's
	// hash covers the tokens a drafter reads past it (7fb48d1567, vLLM PR 66234;
	// _resolve_num_hash_lookahead_tokens, vllm/config/vllm.py:757-766@3b3ffc97).
	pcp int
	// prefixCaching is cache_config.enable_prefix_caching, on unless the engine block turns it off.
	prefixCaching bool
}

func prefixLayoutOf(g *model.Graph, dep *deployment.Deployment, poolIndex int, pool deployment.Pool, engine engineconfig.Engine, family int, paging pagingRules) prefixLayout {
	l := prefixLayout{pcp: max(pool.Parallel.PCP, 1),
		prefixCaching: engine.EnablePrefixCaching == nil || *engine.EnablePrefixCaching}
	sp := engine.Speculative
	drafting := sp != nil && sp.NumSpecTokens > 0
	kinds := map[string]model.LayerKind{}
	for _, k := range g.LayerKinds {
		kinds[k.ID] = k
	}
	owned := func(ids []string) []model.Cache {
		var out []model.Cache
		for _, id := range ids {
			for _, n := range kinds[id].Nodes {
				for _, c := range n.Caches {
					if c.Owned {
						// The page of an owned cache is the engine's rule, which the graph does not
						// state, and it follows the chip's capability family.
						if paging != nil {
							if b, _, ok := paging.Paging(g.Global.Architecture, family, c.Name); ok {
								c.BlockSize = b
							}
						}
						out = append(out, c)
					}
				}
			}
		}
		return out
	}
	caches := owned(g.Stack.Expand())
	if drafting && g.Speculator != nil {
		// The drafter's layers register their caches beside the target's, in groups of their own
		// specs.
		caches = append(caches, owned(g.Speculator.Stack.Expand())...)
	}
	var windows, states []model.Cache
	for _, c := range caches {
		switch c.Kind {
		case model.CacheWindow:
			windows = append(windows, c)
		case model.CacheState:
			states = append(states, c)
		}
	}
	switch {
	case len(windows) == 0 && len(states) == 0:
		// Full-attention groups only (UnitaryKVCacheCoordinator, or several full-attention
		// groups looked up together, prefix_lookup_groups, vllm/v1/kv_cache_interface.py:924-937@3b3ffc97).
		l.known = true
	case g.Global.Architecture == "DeepseekV41ForCausalLM" && len(windows) > 0:
		w := windows[0]
		for _, c := range windows {
			if c.Window != w.Window || c.BlockSize != w.BlockSize {
				l.note = "the window caches differ in window or page"
				return l
			}
		}
		l.known, l.v41, l.window, l.windowBlock = true, true, w.Window, w.BlockSize
	default:
		l.note = fmt.Sprintf("the %s layout of window and state caches is not mapped", g.Global.Architecture)
	}
	return l
}

// ModelRunner is the model runner vLLM picks for the pool. vLLM 3b3ffc97 has one GPU model
// runner (aac1b2a4f3, vLLM PR 63373, "Remove Model Runner V1"), so it is always "v2" and nothing forces
// another: the features it does not support are refused at start-up instead
// (VllmConfig._validate_model_runner, vllm/config/vllm.py:3763-3767@3b3ffc97).
func (m *Model) ModelRunner() (runner string, forcedBy []string) {
	return "v2", nil
}

// PrefixHitResolution is how a pool's prefix hits are cut and why.
type PrefixHitResolution struct {
	Hit sim.KVPrefixHit
	// Runner is ModelRunner's answer, "v2", and RunnerForcedBy is empty (one runner at the pin).
	Runner         string
	RunnerForcedBy []string
	// BoundedReplay is DeepSeek-V4.1's SWA bounded replay as it resolved, nil for a model
	// without it; BoundedReplayFrom says what decided it.
	BoundedReplay     *bool
	BoundedReplayFrom string
	// Note says why the hit stays the full-attention prefix when the layout is not mapped.
	Note string
}

// PrefixHit is how the pool's KV cache groups cut a prefix-cache hit at vLLM 3b3ffc97.
// DeepSeek-V4.1's SWA bounded replay (cache.py:376@3b3ffc97, on by default) is turned off only by
// prefill context parallelism without prefix caching (deepseek_v41/attention.py:632-639@3b3ffc97;
// the V1-runner switch-off went with the V1 runner, aac1b2a4f3, and PCP gained bounded replay,
// c7476c7a6f). The ROCm CDNA check (:644-653) does not apply on CUDA.
// The pool's engine.swa_bounded_replay, when stated, is CacheConfig.swa_bounded_replay:
// false turns it off, and true still yields to that condition, as in vLLM. override
// (the --swa-bounded-replay flag), when non-nil, replaces the whole resolution (an engine
// build before the feature runs as false).
func (m *Model) PrefixHit(override *bool) PrefixHitResolution {
	l := m.id.prefix
	r := PrefixHitResolution{Note: l.note}
	r.Runner, r.RunnerForcedBy = m.ModelRunner()
	if !l.known {
		return r
	}
	if !l.v41 {
		// One full-attention group kind: the hit is the full-attention prefix.
		r.Hit = sim.KVPrefixHit{}
		return r
	}
	block := m.engine.BlockSize
	if l.windowBlock <= 0 {
		// The rules the pool was opened with fix no page for the window ring (they are not this
		// release's), so the scheduler block cannot be cut against one.
		r.Note = "the rules fix no page for the window cache, so the hit stays the full-attention prefix"
		return r
	}
	if block <= 0 || block%l.windowBlock != 0 {
		r.Note = fmt.Sprintf("engine block %d is not the scheduler block (the LCM with the "+
			"%d-token window page)", block, l.windowBlock)
		return r
	}
	bounded, from := true, "the default (vllm/config/cache.py:376@3b3ffc97)"
	if stated := m.engine.SWABoundedReplay; stated != nil {
		bounded, from = *stated, "engine.swa_bounded_replay"
	}
	switch {
	case override != nil:
		bounded, from = *override, "--swa-bounded-replay"
	case !bounded:
	case l.pcp > 1 && !l.prefixCaching:
		bounded, from = false, "prefill context parallelism without prefix caching (deepseek_v41/attention.py:632-639@3b3ffc97)"
	}
	r.BoundedReplay, r.BoundedReplayFrom = &bounded, from
	if bounded {
		// The window groups are not prefix-cacheable and drop out of the lookup
		// (prefix_lookup_groups, vllm/v1/kv_cache_interface.py:924-937@3b3ffc97).
		r.Hit = sim.KVPrefixHit{ReplayTokens: int64(l.window)}
		return r
	}
	r.Hit = sim.KVPrefixHit{Window: int64(l.window), WindowBlock: int64(l.windowBlock)}
	return r
}
