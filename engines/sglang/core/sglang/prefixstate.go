// Original to blis-sglang.

package sglang

// PrefixStateGrid states how the engine's prefix cache holds a hybrid model's recurrent state, for a
// caller that prices prefix-cache hits without running the cache (blis estimate): 0 when every
// cached prefix is reusable (no recurrent layers, or the radix cache disabled); else the grid a
// published state's depth lands on (mamba_checkpoint_grid, runtime_context.py:1998@c4af57ff, the lcm of
// mamba_cache_chunk_size and the page). A hit then ends at the deepest state on the matched path
// (finalize_match_result_in_tree_core, components/mamba.py:195-218@c4af57ff).
func (e *Engine) PrefixStateGrid() int {
	if e.cfg.Mamba == nil || e.cfg.Disable {
		return 0
	}
	t, p := e.cfg.Mamba.TreeSlotInterval, e.cfg.PageSize
	if t <= 0 || p <= 0 {
		return max(t, p, 1)
	}
	a, b := t, p
	for b != 0 {
		a, b = b, a%b
	}
	return t / a * p
}

// PrefixStateGrid of a data-parallel group is its ranks' (one configuration).
func (g *DPGroup) PrefixStateGrid() int {
	if len(g.ranks) == 0 {
		return 0
	}
	return g.ranks[0].PrefixStateGrid()
}

// PrefixStateSlots is the recurrent-state slots the engine's pool holds (the hybrid request table's
// mamba_size), which the running requests and the states the radix cache keeps share; 0 for an
// engine with no recurrent state.
func (e *Engine) PrefixStateSlots() int {
	if e.cfg.Mamba == nil {
		return 0
	}
	return e.cfg.Mamba.MambaSize
}

// PrefixStateSlots of a data-parallel group is one rank's (each rank keeps its own tree).
func (g *DPGroup) PrefixStateSlots() int {
	if len(g.ranks) == 0 {
		return 0
	}
	return g.ranks[0].PrefixStateSlots()
}
