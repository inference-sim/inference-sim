// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/single_type_kv_cache_manager.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408):
// DFlashSlidingWindowManager (:1346-1549), with the SingleTypeKVCacheManager hooks it overrides
// (_num_unbacked_leading_blocks :541-545, get_num_blocks_to_reserve :283-285, their callers
// get_num_blocks_to_allocate :287-381, allocate_external_computed_blocks :442-491 and
// allocate_new_blocks :493-539), SlidingWindowManager.max_admission_blocks (:1101-1129), and the
// selection of the manager for a drafter's sliding-window layer
// (vllm/model_executor/layers/attention/attention.py:731-745@3b3ffc97).

package kv

import "slices"

// DFlashParams are DFlashSlidingWindowManager.Params past the window
// (single_type_kv_cache_manager.py:1364-1380@3b3ffc97), as Attention.get_kv_cache_config fills them
// from the VllmConfig (attention.py:739-745@3b3ffc97). On is whether the manager is DFlash's at all.
type DFlashParams struct {
	On bool
	// NumSpeculativeTokens is vllm_config.num_speculative_tokens: the drafts each step verifies.
	NumSpeculativeTokens int
	// MaxInFlightSteps is vllm_config.max_concurrent_batches (vllm/config/vllm.py:660-666@3b3ffc97).
	MaxInFlightSteps int
	// NumLookaheadTokens is vllm_config.num_lookahead_tokens: the slots each allocation backs past
	// its target tokens for the drafts.
	NumLookaheadTokens int
}

// ProjectsContextKV is speculative_config.speculator_config.projects_context_kv for a method:
// true for DFlash and the speculator configs that subclass it, DSpark among them
// (vllm/v1/worker/gpu/spec_decode/dflash/config.py:23@3b3ffc97; dspark/config.py:30@3b3ffc97,
// dflash2/config.py:6@3b3ffc97, dspine/config.py:6@3b3ffc97, lilicorr/config.py:6@3b3ffc97, xpress/config.py:7@3b3ffc97), false for the rest
// (speculator_config.py:70@3b3ffc97). DFly is not one (dfly/config.py:14@3b3ffc97).
func ProjectsContextKV(method string) bool {
	switch method {
	case "dflash", "dflash2", "dspark", "dspine", "lilicorr", "xpress":
		return true
	}
	return false
}

// tailTokens is Params.tail_tokens (:1372-1380): the tokens below the last target token a draft
// step can still read, the window plus the drafts each in-flight step counts and may reject.
func (p DFlashParams) tailTokens(window int) int {
	return window + p.NumSpeculativeTokens*p.MaxInFlightSteps
}

// dflashLayers is the layers with the drafter's sliding-window layers marked DFlash's, when the
// drafter projects its context K/V: Attention.get_kv_cache_config returns
// DFlashSlidingWindowManager.layer_config for a draft layer (is_draft_layer) with a sliding window
// when speculator_config.projects_context_kv (attention.py:731-745@3b3ffc97). Only Attention's
// sliding window takes it; MLA has no sliding window there (:672-674).
func (o GroupOptions) dflashLayers(layers []Layer) []Layer {
	if !o.DFlash.On {
		return layers
	}
	out := slices.Clone(layers)
	for i, l := range out {
		if l.Draft && l.Spec == LayerSlidingWindow {
			out[i].DFlash = o.DFlash
		}
	}
	return out
}

// windowAdmissionBlocks is a sliding window's max_admission_blocks, the per-request cap that both
// the startup check and the runtime admission gate read (max_admission_blocks_per_request):
// SlidingWindowManager's cdiv(min(window - 1 + extra_retained + in_flight, max_model_len),
// block_size) + 1 (:1101-1129@3b3ffc97), and DFlashSlidingWindowManager's (:1381-1410), the lesser
// of the same bound over in_flight + lookahead tokens and one tail per in-flight step plus the
// processed prefix's, each tail cdiv(tail + extra_retained + lookahead, block_size) + 1.
func windowAdmissionBlocks(g Group, blockSize, extraRetained, inFlight, maxModelLen int) int {
	if !g.DFlash.On {
		return cdiv(min(g.Window-1+extraRetained+inFlight, maxModelLen), blockSize) + 1
	}
	p := g.DFlash
	windowBlocks := cdiv(min(g.Window-1+extraRetained+inFlight+p.NumLookaheadTokens, maxModelLen), blockSize) + 1
	tailBlocks := cdiv(p.tailTokens(g.Window)+extraRetained+p.NumLookaheadTokens, blockSize) + 1
	return min(windowBlocks, (p.MaxInFlightSteps+1)*tailBlocks)
}

// unbacked is _num_unbacked_leading_blocks (:541-545, :1447-1449@3b3ffc97): the leading blocks an
// allocation leaves null. A DFlash window backs only the blocks a draft step can read, those from
// num_tokens_main_model - tail_tokens on; every other group backs them all.
func (g *group) unbacked(main int) int {
	if !g.spec.DFlash.On {
		return 0
	}
	return max(main-g.spec.DFlash.tailTokens(g.spec.Window), 0) / g.blockSize
}

// padUnbacked appends null blocks to the request's table in g up to n entries: the nulls
// allocate_external_computed_blocks and allocate_new_blocks extend the table with before any new
// block (:483-487, :524-529@3b3ffc97). Nothing for n at or below the table's length.
func (m *Manager) padUnbacked(id string, g *group, n int) {
	if n <= len(m.GroupBlocks(int(g.id), id)) {
		return
	}
	sl := &m.ensure(id).slots[g.id]
	for len(sl.blocks) < n {
		sl.blocks = append(sl.blocks, g.pool.null)
	}
	sl.has = true
}

// dflashRemove is DFlashSlidingWindowManager._remove_blocks_in_range(id, 0, last) (:1420-1441@3b3ffc97):
// earlier chunks' tails sit above null runs, so the scan frees every non-null block below last
// down to the prefix known to be null, without stopping at the first null, and the known prefix
// grows to last.
func (m *Manager) dflashRemove(g *group, sl *slot, last int) {
	bs := sl.blocks
	last = min(last, len(bs))
	start := sl.nullPrefix
	var freed []*Block
	for i := last - 1; i >= start; i-- {
		if !bs[i].Null {
			freed = append(freed, bs[i])
			bs[i] = g.pool.null
		}
	}
	if len(freed) > 0 {
		g.pool.Free(freed)
	}
	sl.nullPrefix = max(start, last)
}

// dflashReserve is DFlashSlidingWindowManager.get_num_blocks_to_reserve (:1451-1461@3b3ffc97), which
// the full-sequence admission gate takes instead of get_num_blocks_to_allocate
// (kv_cache_coordinator.py:224-230@3b3ffc97): the request's span bounds a short prompt and the
// in-flight tails a long one (the admission cap), less the non-null blocks the request already
// holds past its known null prefix.
func (m *Manager) dflashReserve(st *reqState, g *group, numTokens int) int {
	var blocks []*Block
	start := 0
	if st != nil {
		blocks, start = st.slots[g.id].blocks, st.slots[g.id].nullPrefix
	}
	held := 0
	for i := start; i < len(blocks); i++ {
		if !blocks[i].Null {
			held++
		}
	}
	required := min(cdiv(numTokens, g.blockSize), windowAdmissionBlocks(g.spec, g.blockSize, g.extraRetained, m.maxInFlight, m.maxModelLen))
	return max(required-held, 0)
}

// dflashHit is DFlashSlidingWindowManager.find_longest_cache_hit (:1463-1517@3b3ffc97) over the spec
// group's groups at once: the longest hit whose blocks in [L - sliding_window + 1, hit) are all
// cached, L being numRequestTokens. The drafter reads only past the last target token and
// everything from the hit on is recomputed, so the blocks below L's window are null and need no
// hit. The coordinator passes L = max_cache_hit_length + 1 for several groups
// (kv_cache_coordinator.py:737-738@3b3ffc97); one group leaves it to the manager's default,
// max_length (:1491-1492). The hit is aligned to the scheduler block size.
func (m *Manager) dflashHit(hashes []BlockHash, maxLen, numRequestTokens int, sg specGroup) ([][]*Block, int) {
	g := m.groups[sg.ids[0]]
	bs := g.blockSize
	hashes = m.groupHashes(hashes, bs)
	maxBlocks := maxLen / bs
	reach := g.spec.Window - 1 + g.extraRetained // sliding_window_reach (:1095-1099)
	first := max(numRequestTokens-reach, 0) / bs
	computed := make([][]*Block, len(sg.ids))
	for j := range computed {
		computed[j] = make([]*Block, maxBlocks)
		for i := range computed[j] {
			computed[j][i] = m.groups[sg.ids[j]].pool.null
		}
	}
	n := min(first, maxBlocks)
	for n < maxBlocks && n < len(hashes) {
		row := make([]*Block, 0, len(sg.ids))
		for _, gi := range sg.ids {
			b := m.groups[gi].pool.CachedIn(hashes[n], m.groups[gi].id)
			if b == nil {
				row = nil
				break
			}
			row = append(row, b)
		}
		if row == nil {
			break
		}
		for j := range computed {
			computed[j][n] = row[j]
		}
		n++
	}
	n = n * bs / m.blockSize * (m.blockSize / bs)
	for j := range computed {
		computed[j] = computed[j][:n]
	}
	return computed, n * bs
}
