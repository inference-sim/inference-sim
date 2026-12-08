// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/kv_cache_utils.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408):
// get_kv_cache_groups (:2159-2253), which the engine core runs over the model's layer specs
// before it builds the scheduler (vllm/v1/engine/core.py:292-330), and _uses_trailing_mtp_layers
// (:1997-2013), which decides whether the drafter's group is the last layer's.

package vllm

import (
	"fmt"
	"slices"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// KVLayerRun is a run of a model's consecutive attention layers that build one KV cache spec,
// as an engine block's kv_layers states them in model order: the spec ("full", "sliding_window",
// "indexer", "mla", "sliding_window_mla" or "circular_buffer", kv.ParseLayerSpec), a sliding
// window's window, and each layer's KV heads per rank and head size. DeepSeek V4's specs also
// state their own block size, the tokens one state covers, a packed state's bytes, the dtype's
// bytes, the page alignment, the block stride alignment and the window's bounded replay
// (kv.Layer). An engine block without kv_layers is one full-attention group.
type KVLayerRun struct {
	Count           int    `yaml:"count"`
	Spec            string `yaml:"spec"`
	SlidingWindow   int    `yaml:"sliding_window,omitempty"`
	NumKVHeads      int    `yaml:"num_kv_heads"`
	HeadSize        int    `yaml:"head_size"`
	BlockSize       int    `yaml:"block_size,omitempty"`
	TokensPerState  int    `yaml:"tokens_per_state,omitempty"`
	StateBytes      int    `yaml:"state_bytes,omitempty"`
	ElemBytes       int    `yaml:"elem_bytes,omitempty"`
	Alignment       int    `yaml:"alignment,omitempty"`
	StrideAlignment int    `yaml:"stride_alignment,omitempty"`
	BoundedReplay   bool   `yaml:"bounded_replay,omitempty"`
	// BlockOutermost marks a layer whose backend supports block-outermost layouts only (kv.Layer).
	BlockOutermost bool `yaml:"block_outermost,omitempty"`
	// Draft marks a drafter's layers (KVCacheSpec.is_draft, vllm/v1/kv_cache_interface.py:215
	// @4ba787ec): the groups holding them are the drafter's (kv.GroupOptions.TagDraftGroups).
	Draft bool `yaml:"draft,omitempty"`
	// A "mamba" run is MambaSpec (kv.LayerMamba): StateBytes is its state_content_bytes per
	// rank, BlockSize its mamba_block_size, and the fields below the rest of the spec.
	PageSizePadded             int    `yaml:"page_size_padded,omitempty"`
	MambaCacheMode             string `yaml:"mamba_cache_mode,omitempty"`
	NumSpeculativeBlocks       int    `yaml:"num_speculative_blocks,omitempty"`
	NumPrefillCheckpointBlocks int    `yaml:"num_prefill_checkpoint_blocks,omitempty"`
	PrefillCheckpointAlignment int    `yaml:"prefill_checkpoint_alignment,omitempty"`
}

// KVGroups is the scheduler's KV cache groups for a model's layers, as vLLM groups them
// (kv.GroupLayers); nil for no layers. disableHybrid is disable_hybrid_kv_cache_manager, and
// tagDraftGroups is use_eagle_block_drop (TagsDraftGroups): the groups holding a run marked
// draft are then the drafter's (vllm/v1/core/kv_cache_planning.py:1650-1656@4ba787ec).
func KVGroups(runs []KVLayerRun, disableHybrid, tagDraftGroups bool) ([]kv.Group, error) {
	return KVGroupsWith(runs, kv.GroupOptions{DisableHybrid: disableHybrid, TagDraftGroups: tagDraftGroups})
}

// KVGroupsWith is KVGroups with every option get_kv_cache_groups reads (kv.GroupOptions), among
// them the engine's block size and the cache layout, which layers of unequal page sizes (a
// Mamba layer beside attention that the platform did not pad equal) are grouped by.
func KVGroupsWith(runs []KVLayerRun, o kv.GroupOptions) ([]kv.Group, error) {
	if len(runs) == 0 {
		return nil, nil
	}
	layers, err := KVLayers(runs)
	if err != nil {
		return nil, err
	}
	groups, err := kv.GroupLayers(layers, o)
	if err != nil {
		return nil, fmt.Errorf("vllm: kv_layers: %w", err)
	}
	return groups, nil
}

// KVPoolBlocks is the KV pool's block count over the layers' KV cache groups, as
// get_kv_cache_configs sizes it (vllm/v1/core/kv_cache_planning.py:1456-1461@3b3ffc97):
// availableBytes, the memory the KV cache may take, over the widest group's bytes per block
// (kv.PoolBytesPerBlock).
//
// A layer that states no bytes of its own (no state_content_bytes, no element size) takes the
// cache dtype's from the caller's memory model: kernelPerBlock is its bytes for one block of
// every layer's page, block_size x the layers' elements a token x each layer's dtype bytes. A
// layer that states its element size keeps it -- MiniMax-M3's indexer key cache, whose dtype is
// attention_config.indexer_kv_dtype rather than the cache dtype (bf16 unless stated,
// vllm/models/minimax_m3/nvidia/model.py:959-963@3b3ffc97) -- and the others share what remains
// of kernelPerBlock. One group of every layer is then kernelPerBlock exactly, so it keeps the
// memory model's count. A remainder that is not a whole number of bytes for each of the other
// layers' elements is refused, naming both, rather than sized from a guessed dtype. Layers that
// state a packed state's bytes, DeepSeek V4's, are sized as stated.
func KVPoolBlocks(runs []KVLayerRun, disableHybrid bool, blockSize int, kernelPerBlock, availableBytes int64) (int64, error) {
	per, err := KVPoolBytesPerBlock(runs, disableHybrid, blockSize, kernelPerBlock)
	if err != nil {
		return 0, err
	}
	return availableBytes / per, nil
}

// KVPoolBytesPerBlock is the bytes one block takes in the KV pool KVPoolBlocks sizes: the widest
// KV cache group's (kv.PoolBytesPerBlock), with the layers' element sizes resolved from
// kernelPerBlock as KVPoolBlocks resolves them. It is the worker_kv_bytes_per_block an
// OffloadingConnector sizes its CPU tier from (the KV tensor's bytes over its blocks,
// vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py:158-169@0fda86a3).
func KVPoolBytesPerBlock(runs []KVLayerRun, disableHybrid bool, blockSize int, kernelPerBlock int64) (int64, error) {
	layers, err := KVLayers(runs)
	if err != nil {
		return 0, err
	}
	if !statesBytes(layers) {
		if err := deriveElemBytes(layers, blockSize, kernelPerBlock); err != nil {
			return 0, err
		}
	}
	per, err := kv.PoolBytesPerBlock(layers, kv.GroupOptions{DisableHybrid: disableHybrid}, blockSize)
	if err != nil {
		return 0, fmt.Errorf("vllm: kv_layers: %w", err)
	}
	return per, nil
}

// KVStagePoolBytesPerBlock is each pipeline stage's pool bytes per block: the model's KV cache
// groups formed once over every layer and projected onto that stage's layers
// (kv.StagePoolBytesPerBlock), as vLLM sizes each worker's pool (_project_kv_cache_groups_to_worker,
// vllm/v1/core/kv_cache_planning.py:1298-1333, 1395-1401@3b3ffc97). stages[s] is the [lo, hi) of
// layers (one per layer, in model order, as KVLayers expands the runs) stage s holds. A stage
// holding no KV layer has none, 0.
//
// kernelPerBlock is the caller's bytes for one block of every layer, as KVPoolBlocks reads it:
// the element bytes are derived once over the whole model, so every stage pages them alike.
func KVStagePoolBytesPerBlock(runs []KVLayerRun, stages [][2]int, disableHybrid bool, blockSize int,
	kernelPerBlock int64) ([]int64, error) {
	layers, err := KVLayers(runs)
	if err != nil {
		return nil, err
	}
	if !statesBytes(layers) {
		if err := deriveElemBytes(layers, blockSize, kernelPerBlock); err != nil {
			return nil, err
		}
	}
	o := kv.GroupOptions{DisableHybrid: disableHybrid}
	out := make([]int64, len(stages))
	for s, span := range stages {
		if span[0] < 0 || span[1] > len(layers) || span[0] > span[1] {
			return nil, fmt.Errorf("vllm: kv_layers: stage %d holds layers [%d, %d) of %d", s, span[0], span[1], len(layers))
		}
		on := make([]bool, len(layers))
		for i := span[0]; i < span[1]; i++ {
			on[i] = true
		}
		if out[s], err = kv.StagePoolBytesPerBlock(layers, on, o, blockSize); err != nil {
			return nil, fmt.Errorf("vllm: kv_layers: %w", err)
		}
	}
	return out, nil
}

// KVStageGroupCopyBytes is, for each pipeline stage and each of the model's KV cache groups in
// scheduler order, the bytes that stage's worker copies for one block of the group when it
// offloads it (kv.StageGroupCopyBytes), with the layers' element sizes resolved from
// kernelPerBlock as KVStagePoolBytesPerBlock resolves them. stages are as KVStagePoolBytesPerBlock's.
func KVStageGroupCopyBytes(runs []KVLayerRun, stages [][2]int, disableHybrid bool, blockSize int,
	kernelPerBlock int64) ([][]int64, error) {
	layers, err := KVLayers(runs)
	if err != nil {
		return nil, err
	}
	if !statesBytes(layers) {
		if err := deriveElemBytes(layers, blockSize, kernelPerBlock); err != nil {
			return nil, err
		}
	}
	o := kv.GroupOptions{DisableHybrid: disableHybrid}
	out := make([][]int64, len(stages))
	for s, span := range stages {
		if span[0] < 0 || span[1] > len(layers) || span[0] > span[1] {
			return nil, fmt.Errorf("vllm: kv_layers: stage %d holds layers [%d, %d) of %d", s, span[0], span[1], len(layers))
		}
		on := make([]bool, len(layers))
		for i := span[0]; i < span[1]; i++ {
			on[i] = true
		}
		if out[s], err = kv.StageGroupCopyBytes(layers, on, o, blockSize); err != nil {
			return nil, fmt.Errorf("vllm: kv_layers: %w", err)
		}
	}
	return out, nil
}

// KVStagePoolBlocks is a pipeline-parallel pool's block count: each stage's available memory
// over its pool bytes per block (KVStagePoolBytesPerBlock), and the smallest of them, which the
// engine keeps for every worker (get_kv_cache_configs step 5, kv_cache_planning.py:1468-1483@
// 3b3ffc97). availableBytes[s] is stage s's memory for the KV cache. A stage holding no KV
// layer does not bound the others. It returns the pool and the stage that binds it.
func KVStagePoolBlocks(runs []KVLayerRun, stages [][2]int, disableHybrid bool, blockSize int,
	kernelPerBlock int64, availableBytes []int64) (int64, int, error) {
	if len(availableBytes) != len(stages) {
		return 0, 0, fmt.Errorf("vllm: kv_layers: %d stages and %d stage budgets", len(stages), len(availableBytes))
	}
	per, err := KVStagePoolBytesPerBlock(runs, stages, disableHybrid, blockSize, kernelPerBlock)
	if err != nil {
		return 0, 0, err
	}
	pool, binding := int64(-1), -1
	for s := range stages {
		if per[s] == 0 {
			continue
		}
		if blocks := availableBytes[s] / per[s]; pool < 0 || blocks < pool {
			pool, binding = blocks, s
		}
	}
	if pool < 0 {
		return 0, 0, fmt.Errorf("vllm: kv_layers: no pipeline stage holds a KV layer")
	}
	return pool, binding, nil
}

// statesBytes is whether a non-Mamba layer states its packed state's bytes (DeepSeek V4's), which
// are then sized as stated. A Mamba layer always states its state bytes and takes no part in the
// element sizes the others derive.
func statesBytes(layers []kv.Layer) bool {
	return slices.ContainsFunc(layers, func(l kv.Layer) bool { return l.Spec != kv.LayerMamba && l.StateBytes > 0 })
}

// StatesElemBytes is whether a layer other than a Mamba one states its element size while no
// layer states its packed state's bytes: the layers whose element sizes deriveElemBytes takes as
// stated and derives the rest around.
func StatesElemBytes(runs []KVLayerRun) bool {
	stated, packed := false, false
	for _, r := range runs {
		if r.Spec == "mamba" {
			continue
		}
		stated = stated || r.ElemBytes > 0
		packed = packed || r.StateBytes > 0
	}
	return stated && !packed
}

// KVModelPageBytes is the bytes one block of every KV layer of the model takes (the
// kernelPerBlock KVStagePoolBytesPerBlock reads), from stagePage, the bytes one block of the
// layers in span (one pipeline stage's [lo, hi) of KVLayers' layers) takes. A layer that states
// its element size (MiniMax-M3's indexer cache, at the indexer's dtype) takes its own bytes in
// both; every other layer is at the one cache dtype, so the stage's bytes left after its stated
// layers, over its other elements, is the bytes an element. Scaling the stage's whole page by
// elements instead counts a stated layer at the cache dtype's width, which is wrong wherever the
// stages hold stated layers out of proportion to the others. A model whose layers state their
// packed state (statesBytes) derives nothing from it.
func KVModelPageBytes(runs []KVLayerRun, span [2]int, blockSize int, stagePage int64) (int64, error) {
	layers, err := KVLayers(runs)
	if err != nil {
		return 0, err
	}
	if span[0] < 0 || span[1] > len(layers) || span[0] >= span[1] {
		return 0, fmt.Errorf("vllm: kv_layers: a stage holds layers [%d, %d) of %d", span[0], span[1], len(layers))
	}
	var statedAll, elemsAll, statedStage, elemsStage int64
	for i, l := range layers {
		if l.Spec == kv.LayerMamba {
			continue
		}
		bytes := l.ElemBytes
		l.BlockSize, l.ElemBytes = blockSize, max(l.ElemBytes, 1)
		one, err := kv.PoolBytesPerBlock([]kv.Layer{l}, kv.GroupOptions{}, blockSize)
		if err != nil {
			return 0, fmt.Errorf("vllm: kv_layers: %w", err)
		}
		in := i >= span[0] && i < span[1]
		switch {
		case bytes > 0:
			statedAll += one
			if in {
				statedStage += one
			}
		default:
			elemsAll += one
			if in {
				elemsStage += one
			}
		}
	}
	if statesBytes(layers) || elemsAll == 0 {
		return statedAll, nil
	}
	if elemsStage == 0 {
		return 0, fmt.Errorf("vllm: kv_layers: the stage of layers [%d, %d) holds only layers stating their dtype, "+
			"so its %d bytes a block size no other layer's element", span[0], span[1], stagePage)
	}
	rest := stagePage - statedStage
	if rest <= 0 || rest%elemsStage != 0 {
		return 0, fmt.Errorf("vllm: kv_layers: the stage's %d bytes a block, less the %d its layers stating their dtype "+
			"take, are not a whole number of bytes for each of its other layers' %d elements a block",
			stagePage, statedStage, elemsStage)
	}
	return statedAll + rest/elemsStage*elemsAll, nil
}

// deriveElemBytes gives every layer that states no element size the bytes kernelPerBlock leaves
// after the layers that state one, split evenly over their elements (KVPoolBlocks). With no
// layer stating one, each layer takes kernelPerBlock over every layer's elements, as before.
func deriveElemBytes(layers []kv.Layer, blockSize int, kernelPerBlock int64) error {
	var stated, elems int64
	for _, l := range layers {
		if l.Spec == kv.LayerMamba {
			continue
		}
		bytes := l.ElemBytes
		l.BlockSize, l.ElemBytes = blockSize, max(l.ElemBytes, 1)
		one, err := kv.PoolBytesPerBlock([]kv.Layer{l}, kv.GroupOptions{}, blockSize)
		if err != nil {
			return fmt.Errorf("vllm: kv_layers: %w", err)
		}
		if bytes > 0 {
			stated += one
		} else {
			elems += one
		}
	}
	if elems == 0 {
		return nil
	}
	rest := kernelPerBlock - stated
	if rest <= 0 || rest%elems != 0 {
		if stated > 0 {
			return fmt.Errorf("vllm: kv_layers: the memory model's %d bytes a block, less the %d the layers stating "+
				"their dtype take, are not a whole number of bytes for each of the other layers' %d elements a block",
				kernelPerBlock, stated, elems)
		}
		return fmt.Errorf("vllm: kv_layers: the memory model's %d bytes a block are not a whole number of bytes "+
			"for each of the layers' %d elements a block", kernelPerBlock, elems)
	}
	for i := range layers {
		if layers[i].Spec != kv.LayerMamba && layers[i].ElemBytes == 0 {
			layers[i].ElemBytes = int(rest / elems)
		}
	}
	return nil
}

// KVLayers is the runs' layers, one per layer in model order.
func KVLayers(runs []KVLayerRun) ([]kv.Layer, error) {
	var layers []kv.Layer
	for _, r := range runs {
		spec, err := kv.ParseLayerSpec(r.Spec)
		if err != nil {
			return nil, fmt.Errorf("vllm: kv_layers: %w", err)
		}
		windowed := spec == kv.LayerSlidingWindow || spec == kv.LayerSlidingWindowMLA
		if r.Count < 1 || windowed && r.SlidingWindow < 1 {
			return nil, fmt.Errorf("vllm: kv_layers: a run of %d %s layers with window %d", r.Count, r.Spec, r.SlidingWindow)
		}
		for range r.Count {
			layers = append(layers, kv.Layer{Spec: spec, Window: r.SlidingWindow, KVHeads: r.NumKVHeads,
				HeadSize: r.HeadSize, BlockSize: r.BlockSize, TokensPerState: r.TokensPerState,
				StateBytes: r.StateBytes, ElemBytes: r.ElemBytes, Alignment: r.Alignment,
				StrideAlignment: r.StrideAlignment, BoundedReplay: r.BoundedReplay, Draft: r.Draft, BlockOutermost: r.BlockOutermost,
				PageSizePadded: r.PageSizePadded, MambaCacheMode: r.MambaCacheMode,
				NumSpeculativeBlocks: r.NumSpeculativeBlocks, NumPrefillCheckpointBlocks: r.NumPrefillCheckpointBlocks,
				PrefillCheckpointAlignment: r.PrefillCheckpointAlignment})
		}
	}
	return layers, nil
}

// TagsDraftGroups is whether get_kv_cache_groups tags the drafter's groups for a speculative
// method: the speculative config's use_eagle_block_drop, which holds for eagle, eagle3 and mtp
// (needs_eagle_block_drop, vllm/config/speculative.py:2122-2149@4ba787ec;
// vllm/v1/core/kv_cache_planning.py:1650-1656). The drafter's groups are then the ones holding
// a run marked draft, whatever the model. v0.32.0 found the drafter's group by position instead,
// the one holding the model's last layer, for MTP and DeepSeek V4 drafters only
// (_uses_trailing_mtp_layers, vllm/v1/core/kv_cache_utils.py:1997-2013@5df63a72).
func TagsDraftGroups(method string) bool {
	switch method {
	case "eagle", "eagle3", "mtp":
		return true
	}
	return false
}

// ProjectsContextKV is speculative_config.speculator_config.projects_context_kv for a method:
// true for DFlash and the speculator configs that subclass it, DSpark among them
// (vllm/v1/worker/gpu/spec_decode/dflash/config.py:23; dspark/config.py:30, dflash2/config.py:6,
// dspine/config.py:6, lilicorr/config.py:6, xpress/config.py:7@3b3ffc97), false for the rest
// (speculator_config.py:70@3b3ffc97). DFly is not one (dfly/config.py:14).
func ProjectsContextKV(method string) bool {
	switch method {
	case "dflash", "dflash2", "dspark", "dspine", "lilicorr", "xpress":
		return true
	}
	return false
}

// DFlashManager is the DFlashSlidingWindowManager parameters a drafter's sliding-window layers take
// (Attention.get_kv_cache_config, vllm/model_executor/layers/attention/attention.py:731-745@3b3ffc97)
// when the method projects its context K/V: num_speculative_tokens, max_concurrent_batches as the
// in-flight steps and num_lookahead_tokens. The zero value, SlidingWindowManager, for any other
// method or none.
func DFlashManager(method string, spec sched.Spec, maxConcurrentBatches int) kv.DFlashParams {
	if !ProjectsContextKV(method) || spec.NumTokens == 0 {
		return kv.DFlashParams{}
	}
	return kv.DFlashParams{On: true, NumSpeculativeTokens: spec.NumTokens, MaxInFlightSteps: max(maxConcurrentBatches, 1),
		NumLookaheadTokens: spec.Lookahead}
}

// checkKVLayersFit is vLLM's start-up check over a model's KV cache groups (get_kv_cache_configs,
// vllm/v1/core/kv_cache_planning.py:1426-1447@3b3ffc97, kv.CheckEnoughKVCacheMemory): a rank's pool
// must hold one request of max_model_len tokens in every group at once, each sliding window at
// its admission cap of window - 1 + extra_retained_tokens + max_in_flight_tokens tokens.
// inFlight is max_in_flight_tokens (max_concurrent_batches x max_num_batched_tokens,
// vllm/config/vllm.py:589-598) and prefillLookahead num_prefill_lookahead_tokens (:644-664),
// whose extra_retained_tokens is one less. A block without kv_layers is one full-attention group,
// which resolve's own check covers.
func checkKVLayersFit(c Config, blockSize, maxModelLen, inFlight, prefillLookahead int, method string, dflash kv.DFlashParams) error {
	if len(c.KVLayers) == 0 {
		return nil
	}
	layers, err := KVLayers(c.KVLayers)
	if err != nil {
		return err
	}
	o := kv.GroupOptions{DisableHybrid: c.DisableHybridKVCacheManager != nil && *c.DisableHybridKVCacheManager,
		TagDraftGroups: TagsDraftGroups(method), DFlash: dflash}
	var perBlock int64
	if c.KVAvailableBytes > 0 {
		if _, err = kv.PoolBytesPerBlock(layers, o, blockSize); err != nil {
			return fmt.Errorf("vllm: kv_layers: %w", err)
		}
		// The pool's own bytes a block: the caller sized num_gpu_blocks from kv_available_bytes
		// (num_blocks = available // page_size, get_kv_cache_configs,
		// kv_cache_planning.py:1456-1461@3b3ffc97), at the cache dtype and per-rank width it prices.
		// The layer runs' element bytes are the engine's defaults, not the served cache dtype, so
		// they would put the needed and the available memory in different units.
		perBlock = c.KVAvailableBytes / int64(c.NumGPUBlocks)
	}
	limits := kv.RequestLimits{MaxModelLen: maxModelLen, MaxInFlightTokens: inFlight,
		ExtraRetained: max(0, prefillLookahead-1), DCP: c.DecodeContextParallelSize}
	if err := kv.CheckEnoughKVCacheMemory(layers, o, blockSize, limits, int64(c.NumGPUBlocks), perBlock,
		c.KVAvailableBytes); err != nil {
		return fmt.Errorf("vllm: %w", err)
	}
	return nil
}

// kvCapacityOf is the KV cache size an engine core logs at start-up for this block's pool
// (kv.KVCapacity): its num_gpu_blocks over the blocks one max_model_len request holds across the
// KV cache groups, times max_model_len. The zero Capacity when the block states no pool size.
func kvCapacityOf(c Config, blockSize, maxModelLen, inFlight, prefillLookahead int, method string, dflash kv.DFlashParams) (kv.Capacity, error) {
	if c.NumGPUBlocks <= 0 {
		return kv.Capacity{}, nil
	}
	var layers []kv.Layer
	if len(c.KVLayers) > 0 {
		var err error
		if layers, err = KVLayers(c.KVLayers); err != nil {
			return kv.Capacity{}, err
		}
	}
	o := kv.GroupOptions{DisableHybrid: c.DisableHybridKVCacheManager != nil && *c.DisableHybridKVCacheManager,
		TagDraftGroups: TagsDraftGroups(method), DFlash: dflash}
	limits := kv.RequestLimits{MaxModelLen: maxModelLen, MaxInFlightTokens: inFlight,
		ExtraRetained: max(0, prefillLookahead-1), DCP: c.DecodeContextParallelSize}
	cp, err := kv.KVCapacity(layers, o, blockSize, limits, int64(c.NumGPUBlocks))
	if err != nil {
		return kv.Capacity{}, fmt.Errorf("vllm: kv_layers: %w", err)
	}
	return cp, nil
}
