// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/kv_cache_utils.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408):
// get_kv_cache_groups (:2159-2253) and _get_kv_cache_groups_uniform_page_size (:1362-1502),
// with UniformTypeKVCacheSpecs.is_uniform_type (vllm/v1/kv_cache_interface.py:1282-1295), and
// the DeepSeek V4 specs: MLAAttentionSpec with tokens_per_state (:686-760),
// SlidingWindowMLASpec (:949-1033) and CircularBufferSpec (:909-946).

package kv

import (
	"errors"
	"fmt"
	"slices"
)

// LayerSpec is the KV cache spec class one attention layer builds.
type LayerSpec int

const (
	// LayerFull is FullAttentionSpec.
	LayerFull LayerSpec = iota
	// LayerSlidingWindow is SlidingWindowSpec.
	LayerSlidingWindow
	// LayerIndexer is a key-only MLAAttentionSpec with the INDEXER role, as a lightning
	// indexer builds it (vllm/models/minimax_m3/common/indexer.py:170-179@3b3ffc97). It is a
	// FullAttentionManager layer, so it shares full attention's bucket
	// (can_share_block_table, vllm/v1/core/kv_cache_planning.py:141-150@3b3ffc97).
	LayerIndexer
	// LayerMLA is a compressed MLAAttentionSpec: one latent per TokensPerState tokens, as
	// DeepSeek V4's attention and indexer key caches build it
	// (vllm/models/deepseek_v4/attention.py:822-847, 873-886@3b3ffc97, vllm/models/deepseek_v41/attention.py:
	// 1295-1325, 1370-1410@3b3ffc97). A FullAttentionManager layer, so it shares full attention's
	// bucket (can_share_block_table, vllm/v1/core/kv_cache_planning.py:141-150@3b3ffc97).
	LayerMLA
	// LayerSlidingWindowMLA is an MLAAttentionSpec under SlidingWindowManager: DeepSeek V4's
	// sliding-window KV (DeepseekV4SWACache, vllm/v1/attention/backends/mla/sparse_swa.py:
	// 120-148@3b3ffc97) and its compressor state (vllm/models/deepseek_v4/compressor.py:
	// 226-246@3b3ffc97). BLIS keeps it a type apart from SlidingWindowSpec; vLLM would bucket the
	// two together at one window, block size and replay setting, which no modelled model has.
	LayerSlidingWindowMLA
	// LayerCircularBuffer is a key-only AttentionSpec under CircularBufferManager: one ring block
	// per request, never prefix cached, as DeepSeek V4.1's compressor state builds it
	// (vllm/models/deepseek_v41/compressor.py:237-268@3b3ffc97).
	LayerCircularBuffer
	// LayerMamba is MambaSpec: the fixed-size recurrent state of a Mamba-2, GDN or KDA layer
	// (vllm/v1/kv_cache_interface.py:678-707@3b3ffc97, its page at :243-252). One state is
	// StateBytes (the sum of its conv and temporal tensors, per tensor-parallel rank), padded up
	// to PageSizePadded when the hybrid block-size alignment pads it to the attention page
	// (vllm/platforms/interface.py:1240-1248@3b3ffc97). Its own base spec: a MambaManager, a type
	// apart from every attention spec.
	LayerMamba
)

// Layer is one attention layer's KV cache spec, at the engine's one block size.
type Layer struct {
	Spec LayerSpec
	// Draft is KVCacheLayerConfig.is_draft (vllm/v1/kv_cache_interface.py:778-780@3b3ffc97): the
	// layer is a drafter's, registered by an attention module the model runner marks
	// is_draft_layer (vllm/v1/worker/gpu/attn_utils.py:152-153, 170-217@3b3ffc97).
	Draft bool
	// Window is SlidingWindowSpec.sliding_window, in tokens.
	Window int
	// KVHeads and HeadSize set the layer's page size with its spec.
	KVHeads, HeadSize int
	// BlockSize is the spec's block_size, in tokens; 0 is the engine's block size. DeepSeek
	// V4's sliding-window and compressor caches state their own.
	BlockSize int
	// TokensPerState is tokens_per_state, the tokens one stored state covers; 0 is 1.
	TokensPerState int
	// StateBytes is state_content_bytes, a packed state's bytes; 0 is HeadSize elements of
	// ElemBytes, keys and values for attention, one latent for MLA, an indexer and a ring.
	StateBytes int
	// ElemBytes is the dtype's size; 0 is 1 (the uint8 caches). Only the page byte size of
	// layers with unequal pages reads it.
	ElemBytes int
	// Alignment is the spec's alignment, which pads its page (MLAAttentionSpec.__post_init__,
	// vllm/v1/kv_cache_interface.py:662-667@3b3ffc97); 0 is none.
	Alignment int
	// BoundedReplay is SlidingWindowManager.Params.bounded_replay: DeepSeek V4.1's sliding window
	// kept out of prefix caching (vllm/v1/core/single_type_kv_cache_manager.py:1076,
	// 1084-1087@3b3ffc97).
	BoundedReplay bool
	// StrideAlignment is the spec's get_block_stride_alignment(), the bytes a stride between
	// physical blocks must be a multiple of (vllm/v1/kv_cache_interface.py:222-232@3b3ffc97),
	// which sizes the KV pool (PoolBytesPerBlock); 0 is 1.
	StrideAlignment int
	// BlockOutermost marks a layer whose attention backend supports only block-outermost layouts
	// (BLHNC), as Kimi-K3.1's indexer backend does (supported_kv_cache_layouts,
	// vllm/models/kimi_k3/common/dsa_cache.py): the engine resolves one layout for every backend
	// (get_resolved_kv_cache_layout), so the pool is block-outermost, and layers of unequal pages are
	// packed (_get_packed_kv_cache_groups) unless the hybrid manager is disabled.
	BlockOutermost bool
	// The fields below are MambaSpec's, read only by LayerMamba. StateBytes is
	// state_content_bytes and BlockSize is mamba_block_size, in tokens: the engine's block size
	// with prefix caching on, max_model_len with it off (MambaModelConfig, vllm/model_executor/
	// models/config.py:1361-1368@3b3ffc97).
	//
	// PageSizePadded is page_size_padded: 0 is the state's own bytes. An attention layer has it
	// too (AttentionSpec.page_size_padded), set where unify_kv_cache_spec_page_size pads its page
	// to the largest (unifyPageSizes); 0 is its own page.
	PageSizePadded int
	// MambaCacheMode is BLIS's name for the Mamba group's prefix caching, "none" (off) or
	// "align" (on); vLLM has no such field since 9a4930a797 ("all" is refused).
	MambaCacheMode string
	// NumSpeculativeBlocks is num_speculative_blocks, the draft tokens of speculative decoding
	// (get_mamba_num_speculative_blocks, vllm/model_executor/layers/mamba/abstract.py:119-125@3b3ffc97:
	// 0 under ReplaySSM).
	NumSpeculativeBlocks int
	// NumPrefillCheckpointBlocks and PrefillCheckpointAlignment are the spec's prefill
	// checkpoint: 1 and the lcm of every Mamba layer's alignment, with prefix caching on
	// (mamba/abstract.py:103-112, 128-147@3b3ffc97; Mamba-2's is 1, mamba_mixer2.py:1206-1211@3b3ffc97;
	// KDA's 16 with flashkda, 32 with flashinfer, 64 with triton, mamba/kda_checkpoint.py:22-33@3b3ffc97).
	// Read only in align mode.
	NumPrefillCheckpointBlocks int
	PrefillCheckpointAlignment int
	// DFlash is set on a drafter's sliding-window layer when the drafter projects its context
	// K/V (GroupOptions.DFlash): the layer is managed by DFlashSlidingWindowManager.
	DFlash DFlashParams
}

// GroupsOfLayers is get_kv_cache_groups (kv_cache_planning.py:943-1033@3b3ffc97) over a model's
// attention layers, in model order, all at one block size:
//
//   - one spec for every layer, or one uniform type (full attention and its MLA indexers, or
//     sliding windows of one size), is one group (:967-971);
//   - otherwise, at one page size, each spec type is a bucket in order of first appearance,
//     the group size is the fewest layers of a type (the most, when that is under 1.5 times
//     the fewest), a bucket of only a drafter's sliding-window layers not counted, and a bucket of
//     n layers is ceil(n / size) groups of its type, its last one padded
//     (_get_kv_cache_groups_uniform_page_size, :296-428).
//
// With disableHybrid (unify_hybrid_kv_cache_specs, :714-738) sliding windows are promoted to
// full attention when full attention is present, which leaves one group. Layers whose page
// bytes differ, DeepSeek V4's, are packed into groups of several block sizes, one block of each
// sharing a physical block (_get_packed_kv_cache_groups, :776-896, packedGroups); other
// layers whose pages differ are refused, as vLLM unifies their pages another way
// (unify_kv_cache_spec_page_size, :996-1003), which is not modelled.
func GroupsOfLayers(layers []Layer, disableHybrid bool) ([]Group, error) {
	return GroupLayers(layers, GroupOptions{DisableHybrid: disableHybrid})
}

// GroupOptions are what get_kv_cache_groups reads besides the layers.
type GroupOptions struct {
	// DisableHybrid is disable_hybrid_kv_cache_manager.
	DisableHybrid bool
	// BlockSize is the engine's block size, in tokens: the one a layer that states none has.
	// Layers whose pages are compared or packed in bytes (a Mamba layer beside attention, packed
	// groups) read it; 0 is unknown, and a comparison that needs it is then skipped or refused.
	// The sizing functions (PoolBytesPerBlock and the others) fill it from their blockSize.
	BlockSize int
	// BlockOutermost is cache_config.get_resolved_kv_cache_layout().is_block_outermost: the
	// layout on which _get_packed_kv_cache_groups packs layers of unequal page sizes
	// (kv_cache_planning.py:791-794@3b3ffc97). DeepSeek V4's layers imply it (see
	// PoolBytesPerBlock); a model with Mamba layers states it here.
	BlockOutermost bool
	// DFlash is speculative_config.speculator_config.projects_context_kv (DFlash and every
	// method that subclasses it, DSpark among them) with the manager's parameters: each drafter's
	// sliding-window layer is then DFlashSlidingWindowManager's, not SlidingWindowManager's
	// (Attention.get_kv_cache_config, vllm/model_executor/layers/attention/attention.py:
	// 731-745@3b3ffc97). The zero value is a drafter that does not.
	DFlash DFlashParams
}

// at is o with the engine's block size, when it states none.
func (o GroupOptions) at(blockSize int) GroupOptions {
	if o.BlockSize == 0 {
		o.BlockSize = blockSize
	}
	return o
}

// blockOuter is whether the pool's layout is block-outermost: stated, or implied by DeepSeek V4's
// layers, whose indexer backend declares it and which are then packed unless the hybrid manager
// is disabled.
func (o GroupOptions) blockOuter(layers []Layer) bool {
	return o.BlockOutermost || (deepseek(layers) || blockOutermostLayers(layers)) && !o.DisableHybrid
}

// blockOutermostLayers is whether a layer's backend supports block-outermost layouts only.
func blockOutermostLayers(layers []Layer) bool {
	return slices.ContainsFunc(layers, func(l Layer) bool { return l.BlockOutermost })
}

// GroupLayers is GroupsOfLayers with every option. No group is the drafter's: vLLM 7fb48d1567
// removed EAGLE block dropping, and with it KVCacheGroupSpec.is_eagle_group.
func GroupLayers(layers []Layer, o GroupOptions) ([]Group, error) {
	groups, _, err := groupLayers(layers, o)
	return groups, err
}

// groupLayers is GroupLayers with each group's layers, by index: vLLM's KVCacheGroupSpec
// layer_names, which get_kv_cache_config_from_groups sizes the pool from.
func groupLayers(layers []Layer, o GroupOptions) ([]Group, [][]int, error) {
	g, m, _, err := groupAndLayers(layers, o)
	return g, m, err
}

// groupAndLayers is groupLayers with the layers as grouped: after unify_kv_cache_spec_page_size a layer of a smaller page
// states a larger block size, and the pool is sized from those layers, not the ones the model registered.
func groupAndLayers(layers []Layer, o GroupOptions) ([]Group, [][]int, []Layer, error) {
	if len(layers) == 0 {
		return nil, nil, nil, errors.New("kv: a model with no KV cache layers")
	}
	layers = o.dflashLayers(layers)
	for _, l := range layers {
		if l.Spec == LayerMamba && l.MambaCacheMode != "" && l.MambaCacheMode != "none" && l.MambaCacheMode != "align" {
			return nil, nil, nil, fmt.Errorf("kv: mamba_cache_mode %q is not modelled: only \"none\" and \"align\" are", l.MambaCacheMode)
		}
	}
	all := make([]int, len(layers))
	for i := range all {
		all[i] = i
	}
	work := layers
	if o.DisableHybrid {
		var err error
		if work, err = unifyHybrid(layers); err != nil {
			return nil, nil, nil, err
		}
	}
	if uniformType(work) {
		return []Group{groupOf(work[0])}, [][]int{all}, work, nil
	}
	if deepseek(work) && o.DisableHybrid {
		promoted, err := promoteDeepseekLocal(work, o.BlockSize)
		if err != nil {
			return nil, nil, nil, err
		}
		return []Group{groupOf(promoted[0])}, [][]int{all}, promoted, nil
	}
	if o.blockOuter(work) {
		g, members, err := packedGroups(work, o.BlockSize)
		if err != nil {
			return nil, nil, nil, err
		}
		if g != nil {
			return g, members, work, nil
		}
	}
	if deepseek(work) {
		return nil, nil, nil, errors.New("kv: DeepSeek V4's KV layers of one page size are not modelled")
	}
	work, err := unifyPageSizes(work, o.BlockSize)
	if err != nil {
		return nil, nil, nil, err
	}
	if err := checkEqualPages(work, o.BlockSize); err != nil {
		return nil, nil, nil, err
	}
	var buckets []Group
	of := map[Group][]int{}
	for i, l := range work {
		g := groupOf(l)
		if len(of[g]) == 0 {
			buckets = append(buckets, g)
		}
		of[g] = append(of[g], i)
	}
	// The group size is taken without the draft-only sliding-window buckets (a tail-only DFlash or
	// DSpark drafter's): a small one would shrink it and pad the target's full-attention layers,
	// while padding it costs only its window; every bucket counts when all are such
	// (_get_kv_cache_groups_uniform_page_size, vllm/v1/core/kv_cache_planning.py:378-391@3b3ffc97;
	// 4092096fef).
	sizing := slices.DeleteFunc(slices.Clone(buckets), func(g Group) bool {
		return g.window() && !slices.ContainsFunc(of[g], func(i int) bool { return !work[i].Draft })
	})
	if len(sizing) == 0 {
		sizing = buckets
	}
	fewest, most := len(work), 0
	for _, g := range sizing {
		fewest, most = min(fewest, len(of[g])), max(most, len(of[g]))
	}
	size := fewest
	if 2*most < 3*fewest {
		size = most
	}
	var out []Group
	var members [][]int
	for _, g := range buckets {
		// The i-th of a bucket's n groups takes its layers [i::n] (:1495-1501).
		in := of[g]
		n := (len(in) + size - 1) / size
		for i := 0; i < n; i++ {
			out = append(out, g)
			var m []int
			for j := i; j < len(in); j += n {
				m = append(m, in[j])
			}
			members = append(members, m)
		}
	}
	return out, members, work, nil
}

// promoteDeepseekLocal is what disable_hybrid_kv_cache_manager does to DeepSeek V4's or V4.1's
// layers at vLLM 3b3ffc97: unify_hybrid_kv_cache_specs (kv_cache_planning.py:714-736@3b3ffc97)
// promotes them with _promote_local_kv_cache_specs (:615-672@3b3ffc97). Each local-attention
// layer (a sliding window or a sliding-window MLA) takes the full-attention manager and, when the
// full-attention layers state exactly one block size, that block size; its window and bounded
// replay are dropped, its page is its own spec's at the new block size. The layers then form one
// group when they share one manager and one block size (can_share_block_table, :141-150; a
// FullAttentionManager accepts any layouts side by side, single_type_kv_cache_manager.py:99-102@3b3ffc97):
// DeepSeek V4's do, one full-attention group of every layer. A ring (the V4.1 compressor's
// circular buffer) is not local attention and keeps its CircularBufferManager, so vLLM raises
// ValueError("Failed to promote local KV cache specs to one unified type.") (:669-670@3b3ffc97)
// and does not start that deployment.
func promoteDeepseekLocal(layers []Layer, engine int) ([]Layer, error) {
	local := func(l Layer) bool { return l.Spec == LayerSlidingWindow || l.Spec == LayerSlidingWindowMLA }
	blockOf := func(l Layer) int {
		if l.BlockSize == 0 {
			return engine
		}
		return l.BlockSize
	}
	fullSizes := map[int]bool{}
	hasLocal := false
	for _, l := range layers {
		switch {
		case local(l):
			hasLocal = true
		case l.Spec == LayerFull || l.Spec == LayerMLA || l.Spec == LayerIndexer:
			fullSizes[blockOf(l)] = true
		}
	}
	out := slices.Clone(layers)
	if len(fullSizes) > 0 && hasLocal {
		fullBlock := 0
		if len(fullSizes) == 1 {
			for b := range fullSizes {
				fullBlock = b
			}
		}
		for i, l := range out {
			if !local(l) {
				continue
			}
			if l.Spec == LayerSlidingWindowMLA {
				l.Spec = LayerMLA
			} else {
				l.Spec = LayerFull
			}
			l.Window, l.BoundedReplay, l.DFlash = 0, false, DFlashParams{}
			if fullBlock != 0 {
				l.BlockSize = fullBlock
			}
			out[i] = l
		}
	}
	first := groupOf(out[0])
	for _, l := range out {
		if g := groupOf(l); g.Kind != FullAttention || g != first {
			if slices.ContainsFunc(out, func(l Layer) bool { return l.Spec == LayerCircularBuffer }) {
				return nil, errors.New("vLLM does not start DeepSeek V4.1 with disable_hybrid_kv_cache_manager: true: " +
					"unify_hybrid_kv_cache_specs raises ValueError: Failed to promote local KV cache specs to one unified type. " +
					"(the circular-buffer compressor cannot share the promoted full-attention block table; " +
					"vllm/v1/core/kv_cache_planning.py:669-670@3b3ffc97), so there is no deployment to price; " +
					"drop disable_hybrid_kv_cache_manager from the engine block")
			}
			return nil, errors.New("vLLM does not start this model with disable_hybrid_kv_cache_manager: true: " +
				"unify_hybrid_kv_cache_specs raises ValueError: Failed to promote local KV cache specs to one unified type. " +
				"(its layers keep more than one manager or block size; vllm/v1/core/kv_cache_planning.py:669-670@3b3ffc97); " +
				"drop disable_hybrid_kv_cache_manager from the engine block")
		}
	}
	return out, nil
}

// unifyHybrid is unify_hybrid_kv_cache_specs (kv_cache_planning.py:714-738@3b3ffc97) with
// _promote_local_kv_cache_specs (:617-672): the layers are split into the replicated attention
// specs and the rest, Mamba's, and each part is promoted by itself. Attention gets its sliding
// windows promoted to full attention when full attention is present, which keeps every layer's
// page (the promoted spec has the same page bytes). A part that is neither one spec nor one
// uniform type afterwards raises "Failed to promote local KV cache specs to one unified type"
// (:669-670): for Mamba, layers of more than one MambaSpec, which no promotion merges. The
// DeepSeek V4 kinds are left to the caller, which refuses them under disableHybrid.
func unifyHybrid(layers []Layer) ([]Layer, error) {
	var mamba []Layer
	for _, l := range layers {
		if l.Spec == LayerMamba {
			mamba = append(mamba, l)
		}
	}
	if len(mamba) > 0 && !uniformType(mamba) {
		return nil, errors.New("kv: disable_hybrid_kv_cache_manager with Mamba layers of more than one spec: vLLM's " +
			"unify_hybrid_kv_cache_specs raises \"Failed to promote local KV cache specs to one unified type\" " +
			"(vllm/v1/core/kv_cache_planning.py:669-670@3b3ffc97)")
	}
	attn := make([]Layer, 0, len(layers))
	for _, l := range layers {
		if l.Spec != LayerMamba {
			attn = append(attn, l)
		}
	}
	hasFull := false
	for _, l := range attn {
		if l.Spec != LayerSlidingWindow {
			hasFull = true
		}
	}
	if len(attn) == 0 || !hasFull || deepseek(attn) {
		return layers, nil
	}
	out := slices.Clone(layers)
	for i, l := range out {
		if l.Spec == LayerSlidingWindow {
			out[i].Spec, out[i].Window, out[i].DFlash = LayerFull, 0, DFlashParams{}
		}
	}
	return out, nil
}

// unifyPageSizes is unify_kv_cache_spec_page_size (vllm/v1/core/kv_cache_planning.py:214-293@3b3ffc97) for the layers the
// grouping reaches when their pages differ (get_kv_cache_groups :943-1033: not one spec, not one uniform type, not
// block-outermost). As vLLM does, a layer of a smaller page whose page divides the largest takes the block size
// block_size * (max_page / page), whatever its kind (full attention, sliding windows, the MLA kinds, the circular buffer).
// Only when the page does not divide does vLLM differ by kind: any attention layer but an MLA-kind one keeps its block
// size and is padded to the largest page (page_size_padded, :278-279; Layer.PageSizePadded), and an MLA-kind layer (the
// compressed latent, the indexer and the sliding-window MLA, MLAAttentionSpec, :258-259) raises NotImplementedError in vLLM, which then tries the
// full-allocation fallback (:280-290), refused by name here. A Mamba layer is neither unified nor counted for the largest page (vLLM pads a smaller Mamba page and takes
// it into the maximum; the port refuses a Mamba page unequal to the attention page, checkEqualPages, as before). engine is
// the engine's block size, which a layer that states none has; without it the pages are not comparable and the layers
// are returned as they are (checkEqualPages then refuses unequal elements per token).
func unifyPageSizes(layers []Layer, engine int) ([]Layer, error) {
	if engine <= 0 {
		return layers, nil
	}
	maxPage := 0
	for _, l := range layers {
		if l.Spec != LayerMamba {
			maxPage = max(maxPage, pageAt(l, engine))
		}
	}
	equal := true
	for _, l := range layers {
		if l.Spec != LayerMamba && pageAt(l, engine) != maxPage {
			equal = false
		}
	}
	if equal {
		return layers, nil
	}
	out := slices.Clone(layers)
	for i, l := range out {
		p := pageAt(l, engine)
		if l.Spec == LayerMamba || p == maxPage {
			continue
		}
		if maxPage%p != 0 {
			if l.Spec == LayerMLA || l.Spec == LayerIndexer || l.Spec == LayerSlidingWindowMLA {
				return nil, fmt.Errorf("kv: an MLA-kind layer's page of %d bytes does not divide the largest page, %d: vLLM raises "+
					"NotImplementedError (unify_kv_cache_spec_page_size, vllm/v1/core/kv_cache_planning.py:280-290@3b3ffc97: padding is only for non-MLA attention layers) "+
					"and tries the full-allocation fallback, which is not modelled", p, maxPage)
			}
			// The layer keeps its block size and its page is padded to the largest.
			l.PageSizePadded = maxPage
			out[i] = l
			continue
		}
		if l.BlockSize == 0 {
			l.BlockSize = engine
		}
		l.BlockSize *= maxPage / p
		if got := pageAt(l, engine); got != maxPage {
			return nil, fmt.Errorf("kv: a layer of a page of %d bytes scaled to %d tokens a block has a page of %d bytes, not the largest, %d "+
				"(vLLM asserts the unified page equals the maximum): not modelled", p, l.BlockSize, got, maxPage)
		}
		out[i] = l
	}
	return out, nil
}

// checkEqualPages refuses what vLLM's uniform-page-size grouping assumes and this port does not
// unify: the attention layers are of one page in elements per token at the engine's one block
// size, and a Mamba layer's page, padded to the attention page at start-up
// (vllm/platforms/interface.py:1240-1248@3b3ffc97), is that page. Mamba against attention can be
// compared only where the engine's block size and every attention layer's element size are
// known; otherwise the padded page is taken as stated. Unequal pages are unify_kv_cache_spec_page_size's
// (:1304-1366), which pads a smaller Mamba page and scales an attention block: not modelled.
func checkEqualPages(layers []Layer, blockSize int) error {
	var first *Layer
	known := blockSize > 0
	attnPage := 0
	for i, l := range layers {
		if l.Spec == LayerMamba {
			continue
		}
		if first == nil {
			first = &layers[i]
		} else if blockSize > 0 {
			if pageAt(l, blockSize) != pageAt(*first, blockSize) {
				return fmt.Errorf("kv: KV layers of unequal page sizes (%d and %d bytes) remain after unify_kv_cache_spec_page_size: not modelled",
					pageAt(*first, blockSize), pageAt(l, blockSize))
			}
		} else if page(l) != page(*first) {
			return fmt.Errorf("kv: KV layers of unequal page sizes (%d and %d elements per token) "+
				"need vLLM's packed KV cache groups of several block sizes, which are not modelled",
				page(*first), page(l))
		}
		if l.ElemBytes <= 0 {
			known = false
		}
		if l.BlockSize == 0 {
			l.BlockSize = blockSize
		}
		attnPage = pageBytes(l)
	}
	if first == nil || !known {
		return nil
	}
	for _, l := range layers {
		if l.Spec == LayerMamba && pageBytes(l) != attnPage {
			return fmt.Errorf("kv: a Mamba layer's page of %d bytes beside attention pages of %d bytes: vLLM unifies "+
				"them with unify_kv_cache_spec_page_size (vllm/v1/core/kv_cache_planning.py:250-257@3b3ffc97), "+
				"which is not modelled", pageBytes(l), attnPage)
		}
	}
	return nil
}

// deepseek is whether the layers have DeepSeek V4's spec kinds, which vLLM groups by page
// bytes and block size (packedGroups) rather than by elements per token. A Mamba layer states
// its own block size and is not one.
func deepseek(layers []Layer) bool {
	for _, l := range layers {
		switch l.Spec {
		case LayerMLA:
			// A plain MLAAttentionSpec (one latent a token) is full attention to the grouping,
			// at whatever block size it states (its page is then compared in bytes);
			// DeepSeek V4's states more.
			if l.TokensPerState > 1 || l.StateBytes > 0 || l.Alignment > 0 {
				return true
			}
			continue
		case LayerSlidingWindowMLA:
			// A target's plain sliding-window MLA layer (Hy4-flash's: one latent a token, no stated
			// block, state or alignment) is a window to the uniform-page grouping; DeepSeek V4's states more.
			if l.TokensPerState <= 1 && l.StateBytes == 0 && l.Alignment == 0 && l.BlockSize == 0 && !l.Draft {
				continue
			}
			return true
		case LayerCircularBuffer:
			return true
		case LayerMamba:
			continue
		case LayerSlidingWindow:
			// A skipped-dtype window layer states the block its model-dtype page fits in the shared
			// page (kv_cache_dtype_skip_layers, core/kernelmodel/kvskip.go); its page is still
			// keys and values a token, compared in bytes.
			if l.BlockSize != 0 && l.ElemBytes > 0 && l.StateBytes == 0 {
				continue
			}
		}
		if l.BlockSize != 0 {
			return true
		}
	}
	return false
}

// uniformType is whether every layer can share one block table (can_share_block_table,
// vllm/v1/core/kv_cache_planning.py:141-150@3b3ffc97): one manager config and one block size,
// where full attention takes its indexers and a sliding window only windows of its own size.
func uniformType(layers []Layer) bool {
	for _, l := range layers {
		if groupOf(l) != groupOf(layers[0]) {
			return false
		}
	}
	return true
}

// groupOf is the group a layer's spec type makes: an indexer and a compressed MLA cache are
// full-attention layers.
func groupOf(l Layer) Group { return typeOf(l).group() }

// page is a layer's page in elements per token: keys and values for attention, keys only for
// an indexer (MLAAttentionSpec's single latent, vllm/v1/kv_cache_interface.py:653-668@3b3ffc97).
func page(l Layer) int {
	if l.Spec == LayerIndexer || l.Spec == LayerMLA || l.Spec == LayerSlidingWindowMLA {
		return l.KVHeads * l.HeadSize
	}
	return 2 * l.KVHeads * l.HeadSize
}

// layerSpecNames are the spec names of an engine block's kv_layers and of the oracle's
// "kv_layers" scenarios (oracle/run_scheduler.py layer_specs).
var layerSpecNames = map[string]LayerSpec{
	"full":               LayerFull,
	"sliding_window":     LayerSlidingWindow,
	"indexer":            LayerIndexer,
	"mla":                LayerMLA,
	"sliding_window_mla": LayerSlidingWindowMLA,
	"circular_buffer":    LayerCircularBuffer,
	"mamba":              LayerMamba,
}

// ParseLayerSpec is the LayerSpec a kv_layers spec name names.
func ParseLayerSpec(name string) (LayerSpec, error) {
	if s, ok := layerSpecNames[name]; ok {
		return s, nil
	}
	return 0, fmt.Errorf("kv: unknown KV layer spec %q", name)
}
