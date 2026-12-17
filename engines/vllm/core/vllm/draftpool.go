// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/kv_cache_planning.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408),
// with `vllm-project/vllm#72024` at 6cec31a283237fa7de954aa80f7b370e25aa4c15 applied (build pr-72024):
// get_kv_cache_configs' private-pool step (:1584-1590@6cec31a2), _private_pool_bytes (:697-713),
// _pool_bytes_per_block and _max_memory_usage_bytes_from_groups without the private pools' groups
// (:169-200, 1274-1281), and get_global_kv_cache_groups' drafter pool (:1853-1867).

package vllm

import (
	"fmt"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
)

type draftPoolInput struct {
	seqs, budget, queue, maxLen, blockSize, prefillLookahead, pp int
	dflash                                                       kv.DFlashParams
}

// draftPoolPlan is the KV cache plan --draft-kv-pool gives: the groups with the drafter's window in
// pool kv.DraftPoolID, that pool's blocks, and the Config the shared pool is checked and run with:
// num_gpu_blocks and kv_available_bytes of the shared pool alone, over the target's layers.
type draftPoolPlan struct {
	groups      []kv.Group
	draftBlocks int
	shared      Config
}

// isDraftPoolRun is whether a layer run is the drafter's DFlashSlidingWindowManager window, the
// layers _pop_draft_kv_pool_layers moves (kv_cache_planning.py:1764-1770@6cec31a2).
func isDraftPoolRun(r KVLayerRun, dflash kv.DFlashParams) bool {
	return dflash.On && r.Draft && r.Spec == "sliding_window"
}

// draftPool plans --draft-kv-pool. The target's layers and the drafter's window are grouped apart,
// as get_global_kv_cache_groups pops the drafter's layers (_pop_draft_kv_pool_layers) before
// get_kv_cache_groups_from_builder groups the rest (kv_cache_planning.py:1853-1867@6cec31a2): each
// pool unifies its own pages, so the drafter's larger page does not widen the target's block sizes.
// The drafter pool is sized from specs alone
// (_private_pool_num_blocks, kv.DraftPool.NumBlocks). Its bytes, its group's bytes a block times
// its blocks (_private_pool_bytes), come off the worker's KV memory first. The shared pool is then
// that memory over the bytes a block of the target's groups (get_kv_cache_configs, :1584-1590,
// :169-200@6cec31a2), unless num_gpu_blocks was stated, which sizes the shared pool as vLLM's
// num_gpu_blocks_override does.
func draftPool(c Config, o kv.GroupOptions, in draftPoolInput) (draftPoolPlan, error) {
	e := c.Engine
	if in.pp > 1 {
		return draftPoolPlan{}, fmt.Errorf("vllm: --draft-kv-pool under pipeline parallelism is not modelled: each stage " +
			"plans its shared pool in the memory its own share of the drafter pool leaves " +
			"(_private_pool_bytes over the projected groups, vllm/v1/core/kv_cache_planning.py:1584-1590@6cec31a2)")
	}
	shared := c
	shared.KVLayers = nil
	var draftRuns []KVLayerRun
	for _, r := range c.KVLayers {
		if isDraftPoolRun(r, in.dflash) {
			draftRuns = append(draftRuns, r)
		} else {
			shared.KVLayers = append(shared.KVLayers, r)
		}
	}
	sharedGroups, err := KVGroupsWith(shared.KVLayers, o)
	if err != nil {
		return draftPoolPlan{}, err
	}
	draftGroups, err := KVGroupsWith(draftRuns, o)
	if err != nil {
		return draftPoolPlan{}, err
	}
	placed, err := kv.PlaceDraftPool(append(sharedGroups, draftGroups...))
	if err != nil {
		return draftPoolPlan{}, fmt.Errorf("vllm: %w", err)
	}
	frac := engineconfig.DefaultDraftKVPoolCacheFraction
	if f := e.DraftKVPoolCacheFraction; f != nil {
		frac = *f
	}
	var pool []kv.DraftPoolGroup
	for _, g := range placed {
		if g.PoolID == kv.DraftPoolID {
			bs := g.BlockSize
			if bs == 0 {
				bs = in.blockSize
			}
			pool = append(pool, kv.DraftPoolGroup{Group: g, BlockSize: bs, ExtraRetained: max(0, in.prefillLookahead-1)})
		}
	}
	// max_num_inflight_kv_loads is None: a KV connector beside the pool is refused (sched.New).
	draftBlocks := kv.DraftPool{MaxNumSeqs: in.seqs, MaxConcurrentBatches: in.queue, MaxNumBatchedTokens: in.budget,
		MaxInFlightTokens: in.queue * in.budget, MaxModelLen: in.maxLen, CacheFraction: frac}.NumBlocks(pool)

	switch {
	case c.KVAvailableBytes > 0 && c.KVPageBytes > 0:
	case c.KVPageBytes > 0:
		return draftPoolPlan{}, fmt.Errorf("vllm: --draft-kv-pool: kv_page_bytes is stated without kv_available_bytes, " +
			"so the shared pool cannot be planned in the memory the drafter pool leaves")
	case c.KVAvailableBytes > 0:
		// The caller sized num_gpu_blocks from memory over every layer, drafter included, but did not
		// say the page it cut them from: planning the drafter pool on top would count its memory twice.
		return draftPoolPlan{}, fmt.Errorf("vllm: --draft-kv-pool: num_gpu_blocks was sized from kv_available_bytes " +
			"without kv_page_bytes, so the drafter pool's memory would be counted twice; the caller states both " +
			"(get_kv_cache_configs, vllm/v1/core/kv_cache_planning.py:1584-1590@6cec31a2)")
	default:
		// A stated num_gpu_blocks with no memory: the shared pool's, as num_gpu_blocks_override sizes
		// it, and the drafter pool beside it.
		return draftPoolPlan{groups: placed, draftBlocks: draftBlocks, shared: shared}, nil
	}
	disable := e.DisableHybridKVCacheManager != nil && *e.DisableHybridKVCacheManager
	sharedPer, draftPer, err := kvDraftPoolBytesPerBlock(c.KVLayers, disable, in.blockSize, c.KVPageBytes, in.dflash)
	if err != nil {
		return draftPoolPlan{}, err
	}
	avail := c.KVAvailableBytes - draftPer*int64(draftBlocks)
	if avail <= 0 {
		return draftPoolPlan{}, fmt.Errorf("vllm: --draft-kv-pool: the drafter pool's %d blocks of %d bytes take all of the %d bytes of KV memory "+
			"(get_kv_cache_configs, vllm/v1/core/kv_cache_planning.py:1584-1590@6cec31a2)", draftBlocks, draftPer, c.KVAvailableBytes)
	}
	shared.KVAvailableBytes = avail
	shared.NumGPUBlocks = int(avail / sharedPer)
	return draftPoolPlan{groups: placed, draftBlocks: draftBlocks, shared: shared}, nil
}

// kvDraftPoolBytesPerBlock is the bytes a block of the shared pool, over the target's groups
// (_pool_bytes_per_block without the private pools' groups, kv_cache_planning.py:169-200@6cec31a2),
// and of the drafter's pool (_get_kv_cache_bytes_per_block of its groups, :697-713), the element
// sizes resolved once over every layer from kernelPerBlock as KVPoolBytesPerBlock resolves them.
func kvDraftPoolBytesPerBlock(runs []KVLayerRun, disableHybrid bool, blockSize int, kernelPerBlock int64,
	dflash kv.DFlashParams) (shared, draft int64, err error) {
	layers, err := KVLayers(runs)
	if err != nil {
		return 0, 0, err
	}
	if !statesBytes(layers) {
		if err := deriveElemBytes(layers, blockSize, kernelPerBlock); err != nil {
			return 0, 0, err
		}
	}
	var sharedLayers, draftLayers []kv.Layer
	for _, l := range layers {
		if dflash.On && l.Draft && l.Spec == kv.LayerSlidingWindow {
			draftLayers = append(draftLayers, l)
		} else {
			sharedLayers = append(sharedLayers, l)
		}
	}
	o := kv.GroupOptions{DisableHybrid: disableHybrid, DFlash: dflash}
	if shared, err = kv.PoolBytesPerBlock(sharedLayers, o, blockSize); err != nil {
		return 0, 0, fmt.Errorf("vllm: kv_layers: %w", err)
	}
	if draft, err = kv.PoolBytesPerBlock(draftLayers, o, blockSize); err != nil {
		return 0, 0, fmt.Errorf("vllm: kv_layers: %w", err)
	}
	return shared, draft, nil
}
