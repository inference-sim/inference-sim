// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/kv_cache_planning.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408),
// with `vllm-project/vllm#72024` at 6cec31a283237fa7de954aa80f7b370e25aa4c15 applied (build pr-72024):
// _private_pool_num_blocks (:647-694@6cec31a2), the size of the drafter's private block pool under
// --draft-kv-pool, and DFlashSlidingWindowManager.tail_blocks
// (vllm/v1/core/single_type_kv_cache_manager.py:1406-1421@6cec31a2), which the PR splits out of
// max_admission_blocks.

package kv

import (
	"fmt"
	"math"
)

// DraftPool is the configuration _private_pool_num_blocks reads (kv_cache_planning.py:670-675@6cec31a2).
type DraftPool struct {
	// MaxNumSeqs is scheduler_config.max_num_seqs.
	MaxNumSeqs int
	// MaxNumInflightKVLoads is scheduler_config.max_num_inflight_kv_loads; zero is None.
	MaxNumInflightKVLoads int
	// MaxConcurrentBatches is vllm_config.max_concurrent_batches.
	MaxConcurrentBatches int
	// MaxNumBatchedTokens is scheduler_config.max_num_batched_tokens.
	MaxNumBatchedTokens int
	// MaxInFlightTokens and MaxModelLen are what a group's max_allocated_blocks_per_request reads
	// (single_type_kv_cache_manager.py:121-139@6cec31a2): vllm_config.max_in_flight_tokens and
	// model_config.max_model_len.
	MaxInFlightTokens int
	MaxModelLen       int
	// CacheFraction is cache_config.draft_kv_pool_cache_fraction.
	CacheFraction float64
}

// DraftPoolGroup is one KV cache group of the drafter pool: a DFlashSlidingWindowManager group,
// its block size and its extra_retained_tokens.
type DraftPoolGroup struct {
	Group         Group
	BlockSize     int
	ExtraRetained int
}

// dflashTailBlocks is DFlashSlidingWindowManager.tail_blocks (:1406-1421@6cec31a2): the blocks of one
// tail, what a request holds outside prefill, +1 because the tail may not start on a block boundary.
func dflashTailBlocks(g Group, blockSize, extraRetained int) int {
	p := g.DFlash
	return cdiv(p.tailTokens(g.Window)+extraRetained+p.NumLookaheadTokens, blockSize) + 1
}

// NumBlocks is _private_pool_num_blocks (kv_cache_planning.py:647-694@6cec31a2): per group, one tail
// for each running request, the tails of the in-flight chunks and one admission's cap headroom,
// never more than every running request at its cap; on top, the async loads at their cap and the
// cached fraction of the running tails; and the null block once. A group not managed by
// DFlashSlidingWindowManager panics, as vLLM asserts (:684).
func (p DraftPool) NumBlocks(groups []DraftPoolGroup) int {
	maxSeqs, maxLoads, maxSteps := p.MaxNumSeqs, p.MaxNumInflightKVLoads, p.MaxConcurrentBatches
	numBlocks := 1
	for _, dg := range groups {
		g := dg.Group
		if !g.DFlash.On || !g.window() {
			panic(fmt.Sprintf("kv: the drafter pool holds DFlashSlidingWindowManager groups only, got %+v", g))
		}
		limit := windowAdmissionBlocks(g, dg.BlockSize, dg.ExtraRetained, p.MaxInFlightTokens, p.MaxModelLen)
		tail := min(dflashTailBlocks(g, dg.BlockSize, dg.ExtraRetained), limit)
		inFlight := maxSteps * (cdiv(p.MaxNumBatchedTokens, dg.BlockSize) + 2*maxSeqs)
		running := min(maxSeqs*tail+inFlight+limit-tail, maxSeqs*limit)
		cached := int(math.Ceil(float64(maxSeqs*tail) * p.CacheFraction))
		numBlocks += running + maxLoads*limit + cached
	}
	return numBlocks
}

// PlaceDraftPool is the grouping --draft-kv-pool gives (get_global_kv_cache_groups with
// _pop_draft_kv_pool_layers, vllm/v1/core/kv_cache_planning.py:1721-1779, 1853-1867@6cec31a2): the
// drafter's DFlashSlidingWindowManager layers leave the shared groups and become one group of their
// own in pool DraftPoolID, appended after the shared pool's groups. groups are the target's
// groups, grouped without the drafter's layers, followed by the drafter's own groups: vLLM pops the
// drafter's layers before grouping, so each pool unifies its own pages.
func PlaceDraftPool(groups []Group) ([]Group, error) {
	var shared, draft []Group
	for _, g := range groups {
		if g.DFlash.On && g.window() {
			g.PoolID = DraftPoolID
			draft = append(draft, g)
		} else {
			shared = append(shared, g)
		}
	}
	if len(draft) == 0 || len(shared) == 0 {
		return nil, fmt.Errorf("kv: --draft-kv-pool needs sliding-window drafter layers next to target layers. " +
			"(vllm/v1/core/kv_cache_planning.py:1771-1774@6cec31a2)")
	}
	if len(draft) > 1 {
		return nil, fmt.Errorf("kv: the drafter's sliding-window layers must be uniform. " +
			"(vllm/v1/core/kv_cache_planning.py:1775-1776@6cec31a2)")
	}
	return append(shared, draft...), nil
}
