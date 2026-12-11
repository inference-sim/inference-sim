// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/kv_cache_manager.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/v1/core/single_type_kv_cache_manager.py (SingleTypeKVCacheManager,
// FullAttentionManager, SlidingWindowManager) and vllm/v1/core/kv_cache_coordinator.py
// (UnitaryKVCacheCoordinator, HybridKVCacheCoordinator) for full-attention and
// sliding-window KV cache groups over one block pool, and CircularBufferManager
// (single_type_kv_cache_manager.py:1552-1675@3b3ffc97) and groups of their own block sizes
// (resolve_kv_cache_block_sizes, vllm/v1/core/kv_cache_utils.py:859-984@3b3ffc97; BlockHashListWithBlockSize,
// kv_cache_utils.py:1228-1298@3b3ffc97) for DeepSeek V4's packed groups.

package kv

import "fmt"

// GroupKind is a KV cache group's kind (KVCacheSpecKind, vllm/v1/kv_cache_interface.py:156-166@3b3ffc97,
// from the group's manager: _MANAGER_KINDS, single_type_kv_cache_manager.py:3410-3422@3b3ffc97).
type GroupKind int

const (
	// FullAttention is FullAttentionSpec.
	FullAttention GroupKind = iota
	// SlidingWindow is SlidingWindowSpec.
	SlidingWindow
	// SlidingWindowMLA is KVCacheSpecKind.SLIDING_WINDOW_MLA, DeepSeek V4's sliding-window caches:
	// MLAAttentionSpec layers that vLLM manages with the SlidingWindowManager
	// (deepseek_v4/compressor.py:240-246@3b3ffc97; _MLA_KINDS, single_type_kv_cache_manager.py:3419-3422@3b3ffc97).
	SlidingWindowMLA
	// CircularBuffer is a CircularBufferManager group, one ring block per request
	// (single_type_kv_cache_manager.py:1552-1675@3b3ffc97).
	CircularBuffer
	// Mamba is MambaSpec, managed by the MambaManager (single_type_kv_cache_manager.py:1846-2824@3b3ffc97;
	// chosen by MambaManager.layer_config, mamba/abstract.py:103-112@3b3ffc97). Its mode and counts are
	// the Group's Mamba* fields.
	Mamba
)

// Group is one KV cache group: its attention type and, for a sliding window, the window.
type Group struct {
	Kind GroupKind
	// Window is SlidingWindowSpec.sliding_window, in tokens.
	Window int
	// BlockSize is the group's own block size, in tokens, when it differs from the engine's
	// (_get_packed_kv_cache_groups' groups, vllm/v1/core/kv_cache_planning.py:776-896@3b3ffc97);
	// 0 is the engine's.
	BlockSize int
	// BoundedReplay is a sliding-window MLA group kept out of prefix caching
	// (SlidingWindowManager.Params.bounded_replay and prefix_cacheable,
	// vllm/v1/core/single_type_kv_cache_manager.py:1076, 1084-1087@3b3ffc97).
	BoundedReplay bool
	// The fields below are a Mamba group's: its prefix caching (MambaCacheMode, "align" on and
	// "none" off), speculative and prefill-checkpoint blocks (Layer carries the same names). Two
	// Mamba layers are one group only when their manager configs agree (MambaManager.Params,
	// single_type_kv_cache_manager.py:1864-1869@3b3ffc97; can_share_block_table,
	// kv_cache_planning.py:141-150@3b3ffc97).
	MambaCacheMode           string
	MambaSpeculativeBlocks   int
	MambaCheckpointBlocks    int
	MambaCheckpointAlignment int
	// DFlash is a sliding window managed by DFlashSlidingWindowManager, a DSpark or DFlash
	// drafter's (dflash.go); the zero value is the plain SlidingWindowManager.
	DFlash DFlashParams
	// PoolID is KVCacheGroup.pool_id (vllm/v1/kv_cache_interface.py:818-821@6cec31a2, build pr-72024):
	// 0 is the shared pool; DraftPoolID is the drafter's private pool under --draft-kv-pool.
	PoolID int
}

// DraftPoolID is DRAFT_KV_POOL_ID (vllm/v1/core/kv_cache_planning.py:1718@6cec31a2).
const DraftPoolID = 1

// ResolveGroups is the grouping of a model's layer specs that the scheduler sees
// (get_kv_cache_groups, vllm/v1/core/kv_cache_planning.py:943-1033@3b3ffc97), for layers that
// are full attention or sliding windows of one block size. A model whose layers can all share
// one block table is one group (:967-971); with disableHybrid
// (disable_hybrid_kv_cache_manager, vllm/config/scheduler.py:223@3b3ffc97) every sliding window
// is first promoted to full attention when full attention is present
// (unify_hybrid_kv_cache_specs, :714-738), which leaves one group. A hybrid model's layers
// are taken as its groups, one each, in order: vLLM's split of a hybrid model into
// equal-size groups (_get_kv_cache_groups_uniform_page_size, :296-428) gives that for one
// layer per attention type, which is what the scenarios state.
func ResolveGroups(layers []Group, disableHybrid bool) []Group {
	if len(layers) == 0 {
		return nil
	}
	hasFull, uniform := false, true
	for _, l := range layers {
		if l.Kind == FullAttention {
			hasFull = true
		}
		if l != layers[0] {
			uniform = false
		}
	}
	if disableHybrid && hasFull {
		return []Group{{Kind: FullAttention}}
	}
	if uniform {
		return []Group{layers[0]}
	}
	return layers
}

// Manager is vLLM's KVCacheManager over its KV cache groups: per-request block tables per
// group over one Pool, prefix-cache lookup, slot allocation and freeing. One full-attention
// group is vLLM's UnitaryKVCacheCoordinator; more groups are its HybridKVCacheCoordinator.
type Manager struct {
	Pool *Pool
	// pools are KVCacheCoordinator.block_pools (vllm/v1/core/kv_cache_coordinator.py:136-151@6cec31a2,
	// build pr-72024): pools[0] is Pool, the shared pool; pools[DraftPoolID] the drafter's private
	// pool under --draft-kv-pool. watermarks are watermark_blocks_by_pool (kv_cache_manager.py:219-222).
	pools      []*Pool
	watermarks []int
	// blockSize is the scheduler block size: the engine's block size for one group, the LCM of
	// the groups' block sizes for several (resolve_kv_cache_block_sizes, kv_cache_utils.py:
	// 859-986@3b3ffc97). Hits and the hybrid coordinator's caching are aligned to it.
	blockSize int
	// hashBlockSize is the block size request block hashes are computed at: the GCD of the
	// prefix-cacheable groups' block sizes (:927-933); the scheduler block size for one group.
	hashBlockSize int
	maxModelLen   int
	caching       bool
	watermark     int // blocks kept free when admitting a waiting request
	// reprefillable is num_reprefillable_tokens, max(0, num_prefill_lookahead - 1)
	// (vllm/config/vllm.py:751-755@3b3ffc97): every sliding window's extra_retained_tokens
	// (get_global_kv_cache_groups, kv_cache_planning.py:1551-1562@3b3ffc97), tokens kept below the
	// window so a multi-module MTP drafter's re-prefill can still read them.
	reprefillable int
	groups        []*group
	retention     *int // prefix_cache_retention_interval, nil for dense
	// maxInFlight is max_in_flight_tokens, which bounds a sliding window's admission
	// reservation (SlidingWindowManager.max_admission_blocks, single_type_kv_cache_manager.py:1101-1128@3b3ffc97).
	maxInFlight int
	// reqs is each request's per-group block table and cached-block count, found once per call by the
	// request's ID; a request holds an entry from its first block until Free or PopBlocks.
	reqs map[string]*reqState
}

// slot is one request's state in one non-Mamba-align group: its block table (has is whether the group
// holds one, even an empty one) and the full blocks of it already cached (hasCached is whether that
// count is set: a running request has it).
type slot struct {
	blocks    []*Block
	has       bool
	cached    int
	hasCached bool
	// nullPrefix is a DFlash window's _num_null_prefix_blocks: the length of the block-table
	// prefix known to be all null (dflash.go).
	nullPrefix int
}

// reqState holds a request's slot in every group, indexed by group.id.
type reqState struct{ slots []slot }

// ensure returns the request's state, creating it.
func (m *Manager) ensure(id string) *reqState {
	st := m.reqs[id]
	if st == nil {
		st = &reqState{slots: make([]slot, len(m.groups))}
		m.reqs[id] = st
	}
	return st
}

// group is one SingleTypeKVCacheManager.
type group struct {
	id   uint32
	spec Group
	// blockSize is the group's own block size (SingleTypeKVCacheManager.block_size,
	// single_type_kv_cache_manager.py:222@3b3ffc97).
	blockSize int
	// reqBlocks and numCached are the state of a Mamba align group (mamba_manager_align.go), keyed by
	// request; every other group keeps its requests' state in Manager.reqs.
	reqBlocks map[string][]*Block
	numCached map[string]int // full blocks of the request already cached
	// extraRetained is a sliding window's extra_retained_tokens
	// (single_type_kv_cache_manager.py:1070-1075@3b3ffc97), 0 for full attention.
	extraRetained int
	// align is the MambaManager of a group with mamba_cache_mode "align", nil for every other
	// group (mamba_manager_align.go).
	align *mambaAlign
	// pool is the group's block pool, block_pools[pool_id] (kv_cache_coordinator.py:159@6cec31a2).
	pool *Pool
}

// Options are the parts of the KV manager's configuration a drafter or a hybrid model
// changes.
type Options struct {
	// PrefillLookahead is num_prefill_lookahead_tokens (vllm/config/vllm.py:734-750@3b3ffc97).
	PrefillLookahead int
	// HashLookahead is the block pool's num_hash_lookahead_tokens (block_pool.py, set from
	// Scheduler.__init__, vllm/v1/core/sched/scheduler.py:382-399@3b3ffc97, and resolved by
	// _resolve_num_hash_lookahead_tokens, vllm/config/vllm.py:757-766@3b3ffc97): the tokens past each
	// block its hash covers. A Mamba align group's prompt checkpoint leaves them uncomputed.
	HashLookahead int
	// Groups are the KV cache groups; none means one full-attention group.
	Groups []Group
	// MaxInFlightTokens is max_in_flight_tokens (vllm/config/vllm.py:668-677@3b3ffc97):
	// max_concurrent_batches times max_num_batched_tokens.
	MaxInFlightTokens int
	// RetentionInterval is CacheConfig.prefix_cache_retention_interval for a model with a Mamba
	// group: nil is dense retention and 0 vLLM's default; a positive value is refused beside a
	// Mamba group (vllm/config/cache.py:289-296@3b3ffc97, CheckRetention). Only a Mamba align
	// group reads it.
	RetentionInterval *int
	// PrefixMatchUnit is cache_config.prefix_match_unit: the hash block size when set
	// (resolve_kv_cache_block_sizes, vllm/v1/core/kv_cache_utils.py:932-935@3b3ffc97), 0 unset.
	PrefixMatchUnit int
	// DCP is parallel_config.decode_context_parallel_size, the ranks that shard a full-attention
	// group's token positions (vllm/config/parallel.py:553-557@3b3ffc97); 0 and 1 are off. A
	// sharded group's block spans block_size x DCP tokens (resolve_dcp_kv_block_size,
	// vllm/v1/core/kv_cache_utils.py:780-782@3b3ffc97; SingleTypeKVCacheManager.__init__,
	// single_type_kv_cache_manager.py:219-222@3b3ffc97), and the scheduler and hash block sizes follow
	// (resolve_kv_cache_block_sizes, :859-986@3b3ffc97). Only full-attention groups are sharded (dcpSharded).
	DCP int
	// DraftPoolBlocks is private_pool_num_blocks[DraftPoolID] (vllm/v1/kv_cache_interface.py:994-995@6cec31a2,
	// sized by DraftPool.NumBlocks), null block included; the groups of PoolID DraftPoolID draw from
	// it. Zero is no private pool (the pin, and build pr-72024 without --draft-kv-pool).
	DraftPoolBlocks int
	// DraftWatermark is the private pool's watermark_blocks_by_pool entry,
	// int(watermark * DraftPoolBlocks) (kv_cache_manager.py:219-222@6cec31a2).
	DraftWatermark int
}

// dcpSharded is the group spec's dcp_sharded: whether decode context parallelism shards the
// group's token positions across the DCP ranks, so its block spans block_size x dcp. This port
// shards full attention, the group kind the oracle checks (oracle/scenarios/dcp). Any other kind is
// replicated: blocks of block_size, as vLLM runs a group whose spec is not dcp_sharded
// (resolve_dcp_kv_block_size, kv_cache_utils.py:780-782@3b3ffc97). That is vLLM's own treatment of
// a Mamba group (it keeps its full per-rank state) and of the windows a model states replicated, but
// the oracle's vLLM 3b3ffc97 asserts "DCP not support sliding window attn now"
// (single_type_kv_cache_manager.py:1168@3b3ffc97), so a window or ring beside DCP is not checked
// against it, and Mamba beside DCP needs the copy-on-write path mamba_manager_align.go lists as
// unported (#2290).
func (g Group) dcpSharded() bool { return g.Kind == FullAttention }

// NewManager builds a manager over a fresh pool of numBlocks blocks. watermarkBlocks is the
// free blocks admission must leave: int(watermark * numBlocks) in vLLM.
func NewManager(numBlocks, blockSize, maxModelLen int, enableCaching bool, watermarkBlocks int) *Manager {
	return NewManagerWith(numBlocks, blockSize, maxModelLen, enableCaching, watermarkBlocks, Options{})
}

// NewManagerWith is NewManager with a drafter's or a hybrid model's options.
func NewManagerWith(numBlocks, blockSize, maxModelLen int, enableCaching bool, watermarkBlocks int, o Options) *Manager {
	specs := o.Groups
	if len(specs) == 0 {
		specs = []Group{{Kind: FullAttention}}
	}
	if err := CheckGroups(specs, enableCaching); err != nil {
		panic(err)
	}
	dcp := max(o.DCP, 1)
	m := &Manager{
		Pool: NewPool(numBlocks, enableCaching), blockSize: blockSize, maxModelLen: maxModelLen,
		caching: enableCaching, watermark: watermarkBlocks,
		retention: o.RetentionInterval, reprefillable: max(0, o.PrefillLookahead-1), maxInFlight: o.MaxInFlightTokens,
	}
	m.reqs = map[string]*reqState{}
	m.Pool.SetHashLookahead(o.HashLookahead)
	m.pools, m.watermarks = []*Pool{m.Pool}, []int{watermarkBlocks}
	if o.DraftPoolBlocks > 0 {
		// SharedEventQueueBlockPool (kv_cache_coordinator.py:140-151@6cec31a2): a private pool
		// publishes its KV events into the shared pool's queue (EnableEvents).
		dp := NewPool(o.DraftPoolBlocks, enableCaching)
		dp.SetHashLookahead(o.HashLookahead)
		m.pools, m.watermarks = append(m.pools, dp), append(m.watermarks, o.DraftWatermark)
	}
	for i, g := range specs {
		bs := g.BlockSize
		if bs == 0 {
			bs = blockSize
		}
		if dcp > 1 && g.dcpSharded() {
			bs *= dcp
		}
		if g.PoolID >= len(m.pools) || g.PoolID < 0 || (g.PoolID != 0 && !g.DFlash.On) {
			panic(fmt.Sprintf("kv: group %d names block pool %d; pools: %d, and only a DFlash window sits in a private pool", i, g.PoolID, len(m.pools)))
		}
		gr := &group{id: uint32(i), spec: g, blockSize: bs, reqBlocks: map[string][]*Block{}, numCached: map[string]int{},
			pool: m.pools[g.PoolID]}
		if g.Kind == SlidingWindow || g.Kind == SlidingWindowMLA {
			gr.extraRetained = m.reprefillable
		}
		m.groups = append(m.groups, gr)
	}
	m.blockSize, m.hashBlockSize = blockSizes(specs, blockSize, enableCaching, dcp)
	if o.PrefixMatchUnit > 0 && enableCaching {
		m.hashBlockSize = o.PrefixMatchUnit
	}
	if err := CheckRetention(specs, o.RetentionInterval); err != nil {
		panic(err)
	}
	for _, g := range m.groups {
		if g.spec.Kind == Mamba && g.spec.MambaCacheMode == "align" {
			// MambaManager.__init__ (single_type_kv_cache_manager.py:1941-1983@3b3ffc97).
			a, err := newMambaAlign(m.Pool, g, mambaAlignConfig{HashBlockSize: m.hashBlockSize,
				SchedulerBlockSize: m.blockSize, NumSpeculativeBlocks: g.spec.MambaSpeculativeBlocks,
				NumPrefillCheckpointBlocks: g.spec.MambaCheckpointBlocks,
				PrefillCheckpointAlignment: g.spec.MambaCheckpointAlignment,
				HashLookahead:              o.HashLookahead, RetentionInterval: o.RetentionInterval})
			if err != nil {
				panic(err)
			}
			g.align = a
		}
	}
	return m
}

// CheckRetention is the Mamba part of _validate_prefix_cache_retention_interval
// (kv_cache_coordinator.py:29-46@3b3ffc97): a positive prefix_cache_retention_interval is refused
// for a model with a Mamba KV cache group (a5777563e9), with vLLM's message; nil and 0 pass.
func CheckRetention(groups []Group, retention *int) error {
	if retention != nil {
		for _, g := range groups {
			if g.DFlash.On {
				// Under sparse retention DFlashSlidingWindowManager.reachable_block_mask keeps only
				// the boundary tails (single_type_kv_cache_manager.py:1519-1549@3b3ffc97), which is
				// not ported.
				return fmt.Errorf("kv: a DFlash or DSpark drafter's sliding window beside prefix_cache_retention_interval %d "+
					"(a model with a Mamba group) is not modelled (inference-sim/inference-sim#2646)", *retention)
			}
		}
	}
	if retention == nil || *retention == 0 {
		return nil
	}
	for _, g := range groups {
		if g.Kind == Mamba {
			return mambaRetentionError(*retention)
		}
	}
	return nil
}

// blockSizes is resolve_kv_cache_block_sizes (vllm/v1/core/kv_cache_utils.py:859-986@3b3ffc97)
// without a connector: one group runs at the engine's block size, times dcp when the group is
// DCP-sharded (:885-888); several at the LCM of their block sizes (each times dcp when sharded,
// resolve_dcp_kv_block_size :780-782), with hashes at the GCD of the prefix-cacheable ones' when
// prefix caching is on, at the LCM when it is off (:914-916, 927-933). The connector branch (:914-916) keeps
// hashing at the GCD with prefix caching off when a KV connector is configured; this port does not
// take it (several groups with a connector and no prefix caching only).
func blockSizes(groups []Group, engine int, caching bool, dcp int) (scheduler, hash int) {
	if len(groups) <= 1 {
		if len(groups) == 1 && dcp > 1 && groups[0].dcpSharded() {
			// cache_config.block_size * dcp (:840-843).
			return engine * dcp, engine * dcp
		}
		return engine, engine
	}
	scheduler, hash = 1, 0
	for _, g := range groups {
		bs := g.BlockSize
		if bs == 0 {
			bs = engine
		}
		if dcp > 1 && g.dcpSharded() {
			bs *= dcp
		}
		scheduler = scheduler / gcd(scheduler, bs) * bs
		if g.cacheable() {
			hash = gcd(hash, bs)
		}
	}
	if !caching || hash == 0 {
		return scheduler, scheduler
	}
	return scheduler, hash
}

func gcd(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// cacheable is the group spec's prefix_cacheable: a ring never is (CircularBufferManager.prefix_cacheable,
// vllm/v1/core/single_type_kv_cache_manager.py:1566-1568@3b3ffc97),
// nor a bounded-replay window (:1084-1087@3b3ffc97).
func (g Group) cacheable() bool {
	return g.Kind != CircularBuffer && !g.BoundedReplay
}

// window reports whether a group is a sliding window, of either spec, managed by the
// SlidingWindowManager (_MANAGER_KINDS, single_type_kv_cache_manager.py:3414, 3421@3b3ffc97).
func (g Group) window() bool { return g.Kind == SlidingWindow || g.Kind == SlidingWindowMLA }

// BlockSize is the scheduler block size, in tokens: the engine's block size for one group.
func (m *Manager) BlockSize() int { return m.blockSize }

// HashBlockSize is the block size request block hashes are computed at.
func (m *Manager) HashBlockSize() int { return m.hashBlockSize }

// SpecDecodeStepBlocks is _spec_decode_step_blocks (vllm/v1/core/sched/scheduler.py:404-415@3b3ffc97
// @3b3ffc97): the blocks one spec-decode step's tokens take in every group, at each group's
// block size.
func (m *Manager) SpecDecodeStepBlocks(tokens int) int {
	n := 0
	for _, g := range m.groups {
		if g.spec.Kind == Mamba {
			// Mamba managers already account for their speculative state blocks (:371-381).
			continue
		}
		n += cdiv(tokens, g.blockSize)
	}
	return n
}

// NumGroups is the number of KV cache groups.
func (m *Manager) NumGroups() int { return len(m.groups) }

// PrefixIndexable reports whether KV cache group g is one a router's prefix index takes: a full
// attention group. vLLM tags each event with its group's kv_cache_spec_kind
// (KVCacheManager.take_events, vllm/v1/core/kv_cache_manager.py:781-802@3b3ffc97), and llm-d's
// indexer skips the stores and removals of a sliding-window or ring group.
func (m *Manager) PrefixIndexable(g uint32) bool {
	return int(g) < len(m.groups) && m.groups[g].spec.Kind == FullAttention
}

// PrefixReplayTokens is the scheduler's prefix_replay_tokens (vllm/v1/core/sched/scheduler.py:
// 350-365@3b3ffc97): the window a bounded-replay group rebuilds after a prefix hit by recomputing
// its trailing tokens (SlidingWindowManager.prefix_replay_tokens, vllm/v1/core/single_type_kv_cache_manager.py:
// 1089-1093@3b3ffc97), 0 when no group replays. Every such group states one window.
func (m *Manager) PrefixReplayTokens() int {
	window := 0
	for _, g := range m.groups {
		if g.spec.Kind == SlidingWindowMLA && g.spec.BoundedReplay {
			if window != 0 && g.spec.Window != window {
				panic(fmt.Sprintf("kv: prefix replay windows should agree: %d and %d", window, g.spec.Window))
			}
			window = g.spec.Window
		}
	}
	return window
}

// Blocks returns the request's block table in group 0. The slice is the manager's own.
func (m *Manager) Blocks(id string) []*Block { return m.GroupBlocks(0, id) }

// GroupBlocks returns the request's block table in group g. The slice is the manager's own.
func (m *Manager) GroupBlocks(g int, id string) []*Block {
	if m.groups[g].align != nil {
		return m.groups[g].reqBlocks[id]
	}
	if st := m.reqs[id]; st != nil {
		return st.slots[g].blocks
	}
	return nil
}

// GroupBlockSize is group g's own block size, in tokens.
func (m *Manager) GroupBlockSize(g int) int { return m.groups[g].blockSize }

// GroupKind is KV cache group g's attention type.
func (m *Manager) GroupKind(g int) GroupKind { return m.groups[g].spec.Kind }

// PrefixCacheable is whether group g is prefix-cacheable (KVCacheSpec.prefix_cacheable): a ring and a
// bounded-replay window are not. A KV connector's hash-addressed stores take only these groups
// (KVCacheConfig.prefix_cacheable_group_ids, vllm/v1/kv_cache_interface.py:1010-1016@3b3ffc97).
func (m *Manager) PrefixCacheable(g int) bool { return m.groups[g].spec.cacheable() }

// GroupSpec is group g's spec.
func (m *Manager) GroupSpec(g int) Group { return m.groups[g].spec }

// RemoveSkipped is remove_skipped_blocks (kv_cache_manager.py:717-735@3b3ffc97): each sliding
// window frees the request's blocks wholly below its window for processed computed tokens, and a
// Mamba group with prefix caching retires the states it no longer needs. numPrompt is
// num_prompt_tokens, below 0 for None.
func (m *Manager) RemoveSkipped(id string, processed, numPrompt int) {
	m.removeSkipped(id, processed, numPrompt)
}

// ComputedBlocks is get_computed_blocks (kv_cache_manager.py:265-319@3b3ffc97): the longest prefix
// every group can serve from cached blocks, capped so the last token is always recomputed
// (max_cache_hit_length = num_tokens - 1), each group's blocks for it, and the tokens they
// cover. With one group it is that group's own lookup (UnitaryKVCacheCoordinator,
// kv_cache_coordinator.py:559-577@3b3ffc97): the full-attention scan, or for a model whose every layer
// is one sliding window, the window's; with several it is HybridKVCacheCoordinator's fixed
// point (kv_cache_coordinator.py:710-811@3b3ffc97).
func (m *Manager) ComputedBlocks(hashes []BlockHash, numTokens int) ([][]*Block, int) {
	blocks, n, _ := m.ComputedBlocksWithBoundary(hashes, numTokens)
	return blocks, n
}

// NumCachedTokens is get_num_cached_tokens (kv_cache_manager.py:264-284@3b3ffc97): how many of a
// request's tokens the prefix cache already holds, the last token always recomputed. It only
// probes: no reference, allocation or event. 0 with prefix caching off.
func (m *Manager) NumCachedTokens(hashes []BlockHash, numTokens int) int {
	_, n := m.ComputedBlocks(hashes, numTokens)
	return n
}

// ExtendCachedPrefix is extend_cached_prefix (kv_cache_manager.py:286-303@3b3ffc97): n, a cached
// prefix length of a request, extended by the hash blocks after it that every full-attention group
// at the hash block size (prefix_probe_group_ids, :197-204) caches. n with no such group or with
// prefix caching off.
func (m *Manager) ExtendCachedPrefix(hashes []BlockHash, numTokens, n int) int {
	if !m.caching {
		return n
	}
	var ids []uint32
	for _, g := range m.groups {
		if g.spec.Kind == FullAttention && g.blockSize == m.hashBlockSize {
			ids = append(ids, g.id)
		}
	}
	if len(ids) == 0 {
		return n
	}
	bs := m.hashBlockSize
	// The last token is always recomputed.
	maxBlocks := min(len(hashes), (numTokens-1)/bs)
	nb := n / bs
	for nb < maxBlocks && m.cachedInAll(hashes[nb], ids) {
		nb++
	}
	return nb * bs
}

// cachedInAll is get_cached_block (block_pool.py:175-201@3b3ffc97) is not None: every group caches h.
func (m *Manager) cachedInAll(h BlockHash, ids []uint32) bool {
	for _, g := range ids {
		if m.groups[g].pool.CachedIn(h, g) == nil {
			return false
		}
	}
	return true
}

// ComputedBlocksWithBoundary is ComputedBlocks with get_computed_blocks' third result, the
// shared_prefix_boundary (kv_cache_manager.py:369-377@3b3ffc97): where a sparse-retention
// group (Mamba) stops short of a longer hit another group has, num_new_computed_tokens plus
// the longest single-group hit beyond it (num_uncached_common_prefix_tokens,
// kv_cache_coordinator.py:804-807@3b3ffc97), 0 when there is none.
func (m *Manager) ComputedBlocksWithBoundary(hashes []BlockHash, numTokens int) ([][]*Block, int, int) {
	if !m.caching {
		return make([][]*Block, len(m.groups)), 0, 0
	}
	maxLen := numTokens - 1
	if g := m.groups[0]; len(m.groups) == 1 && g.align != nil {
		hit, n := mambaFindLongestHit(m.Pool, hashes, maxLen, []uint32{g.id}, g.blockSize, g.blockSize)
		return hit, n, 0
	}
	if len(m.groups) == 1 {
		if g := m.groups[0]; g.spec.DFlash.On {
			// UnitaryKVCacheCoordinator forwards num_request_tokens, the request's length
			// (kv_cache_coordinator.py:574@3b3ffc97, from kv_cache_manager.py:353-355).
			hit, n := m.dflashHit(hashes, maxLen, numTokens, specGroup{spec: g.spec, ids: []int{0}})
			return hit, n, 0
		}
		if g := m.groups[0]; g.spec.window() {
			hit, n := m.windowHit(hashes, maxLen, specGroup{spec: g.spec, ids: []int{0}})
			return hit, n, 0
		}
		hit := m.fullHit(hashes, maxLen, []int{0})
		return hit, len(hit[0]) * m.blockSize, 0
	}
	blocks, n, uncached := m.hybridHit(hashes, maxLen)
	if uncached > 0 {
		return blocks, n, n + uncached
	}
	return blocks, n, 0
}

// groupHashes is the request's block hashes at a group's block size: the hash at the last
// hash_block_size boundary of each of the group's blocks, which chains over its whole prefix
// (BlockHashListWithBlockSize, kv_cache_utils.py:1228-1298@3b3ffc97; resolve_block_hashes,
// :1304-1334@3b3ffc97).
func (m *Manager) groupHashes(hashes []BlockHash, blockSize int) []BlockHash {
	scale := blockSize / m.hashBlockSize
	if scale <= 1 {
		return hashes
	}
	out := make([]BlockHash, len(hashes)/scale)
	for i := range out {
		out[i] = hashes[(i+1)*scale-1]
	}
	return out
}

// specGroup is the coordinator's PrefixLookupGroup (vllm/v1/kv_cache_interface.py:911-921@3b3ffc97):
// groups with one manager policy, block size and DCP sharding, looked up together.
type specGroup struct {
	spec Group
	ids  []int
}

// specGroups is verify_and_split_kv_cache_groups (kv_cache_coordinator.py:671-700@3b3ffc97): groups
// with equal specs merged (prefix_lookup_groups, vllm/v1/kv_cache_interface.py:924-937@3b3ffc97),
// full attention first.
func (m *Manager) specGroups() []specGroup {
	var out []specGroup
	for i, g := range m.groups {
		// A group that opts out of prefix caching (a ring) takes no part in the lookup
		// (prefix_lookup_groups, vllm/v1/kv_cache_interface.py:930-931@3b3ffc97); its slot of the hit stays empty.
		if !g.spec.cacheable() {
			continue
		}
		found := false
		for j := range out {
			if out[j].spec == g.spec {
				out[j].ids = append(out[j].ids, i)
				found = true
				break
			}
		}
		if !found {
			out = append(out, specGroup{spec: g.spec, ids: []int{i}})
		}
	}
	// A stable sort with full attention first (kv_cache_coordinator.py:685-689@3b3ffc97).
	var fulls, others []specGroup
	for _, sg := range out {
		if sg.spec.Kind == FullAttention {
			fulls = append(fulls, sg)
		} else {
			others = append(others, sg)
		}
	}
	return append(fulls, others...)
}

// hybridHit is HybridKVCacheCoordinator.find_longest_cache_hit (kv_cache_coordinator.py:710-811@3b3ffc97):
// each spec group accepts the candidate length or shortens it, and when one
// shortens it every group is checked again, until none does. Full attention is looked up
// once and then only trimmed.
func (m *Manager) hybridHit(hashes []BlockHash, maxLen int) ([][]*Block, int, int) {
	sgs := m.specGroups()
	n := len(m.groups)
	hitLength, longest := maxLen, 0
	blocks := make([][]*Block, n)
	have := make([]bool, n)
	lengths := make([]int, n)
	simple := len(sgs) == 2 && sgs[0].spec.Kind == FullAttention
	for {
		curr := hitLength
		for _, sg := range sgs {
			first := sg.ids[0]
			if sg.spec.Kind == FullAttention && have[first] {
				curr = min(curr, lengths[first])
				continue
			}
			maxScan := curr
			var hit [][]*Block
			var got int
			if m.groups[first].align != nil {
				gids := make([]uint32, len(sg.ids))
				for j, gi := range sg.ids {
					gids[j] = m.groups[gi].id
				}
				hit, got = mambaFindLongestHit(m.Pool, hashes, maxScan, gids, m.groups[first].blockSize, m.blockSize)
			} else if sg.spec.Kind == FullAttention {
				hit = m.fullHit(hashes, maxScan, sg.ids)
				got = len(hit[0]) * m.groups[first].blockSize
			} else if sg.spec.DFlash.On {
				// num_request_tokens is max_cache_hit_length + 1 for every group and pass
				// (kv_cache_coordinator.py:737-738@3b3ffc97).
				hit, got = m.dflashHit(hashes, maxScan, maxLen+1, sg)
			} else {
				hit, got = m.windowHit(hashes, maxScan, sg)
			}
			curr = got
			longest = max(longest, curr)
			for j, gi := range sg.ids {
				blocks[gi], have[gi], lengths[gi] = hit[j], true, got
			}
		}
		if curr >= hitLength {
			break
		}
		hitLength = curr
		if simple {
			break
		}
	}
	// Full attention is cut to the final length (:906-919).
	for _, sg := range sgs {
		if sg.spec.Kind != FullAttention {
			continue
		}
		for _, gi := range sg.ids {
			if n := cdiv(hitLength, m.groups[gi].blockSize); len(blocks[gi]) > n {
				blocks[gi] = blocks[gi][:n]
			}
		}
	}
	return blocks, hitLength, longest - hitLength
}

// fullHit is FullAttentionManager.find_longest_cache_hit (single_type_kv_cache_manager.py:876-956@3b3ffc97)
// over full-attention groups at once: a block matches only if every group caches
// its hash (get_cached_block, block_pool.py:175-201@3b3ffc97).
func (m *Manager) fullHit(hashes []BlockHash, maxLen int, gis []int) [][]*Block {
	out := make([][]*Block, len(gis))
	bs := m.groups[gis[0]].blockSize
	hashes = m.groupHashes(hashes, bs)
	// row holds one position's blocks, one per group; it is reused across positions, and a position
	// is added to out only once every group has its block, as before.
	row := make([]*Block, len(gis))
	for i := 0; i < len(hashes) && i < maxLen/bs; i++ {
		hit := true
		for j, gi := range gis {
			b := m.groups[gi].pool.CachedIn(hashes[i], m.groups[gi].id)
			if b == nil {
				hit = false
				break
			}
			row[j] = b
		}
		if !hit {
			break
		}
		for j := range gis {
			out[j] = append(out[j], row[j])
		}
	}
	// The hit is rounded down to the alignment, the scheduler block size (:821-826).
	if n := len(out[0]) * bs / m.blockSize * m.blockSize / bs; n < len(out[0]) {
		for j := range out {
			out[j] = out[j][:n]
		}
	}
	return out
}

// windowHit is SlidingWindowManager.find_longest_cache_hit (single_type_kv_cache_manager.py:1152-1236@3b3ffc97)
// with block_size equal to the alignment, over the spec group's groups at once:
// scanning right to left for the window's contiguous cached blocks, with null blocks below
// the window.
func (m *Manager) windowHit(hashes []BlockHash, maxLen int, sg specGroup) ([][]*Block, int) {
	bs := m.groups[sg.ids[0]].blockSize
	hashes = m.groupHashes(hashes, bs)
	// aligned is whether i blocks end on the alignment, the scheduler block size (:1006-1012).
	aligned := func(i int) bool { return i*bs%m.blockSize == 0 }
	need := cdiv(sg.spec.Window-1, bs) // _contiguous_blocks_for_hit, :943-955
	maxBlocks := min(maxLen/bs, len(hashes))
	computed := make([][]*Block, len(sg.ids))
	for j := range computed {
		computed[j] = make([]*Block, maxBlocks)
		for i := range computed[j] {
			computed[j][i] = m.groups[sg.ids[j]].pool.null
		}
	}
	contiguous, found := 0, false
	for i := maxBlocks - 1; i >= 0; i-- {
		row := make([]*Block, 0, len(sg.ids))
		for _, gi := range sg.ids {
			b := m.groups[gi].pool.CachedIn(hashes[i], m.groups[gi].id)
			if b == nil {
				row = nil
				break
			}
			row = append(row, b)
		}
		if row == nil {
			contiguous = 0
			continue
		}
		// A run starts only where the hit ends on the alignment.
		if contiguous == 0 && bs != m.blockSize && !aligned(i+1) {
			continue
		}
		for j := range sg.ids {
			computed[j][i] = row[j]
		}
		contiguous++
		if contiguous >= need {
			for j := range computed {
				computed[j] = computed[j][:i+contiguous]
			}
			found = true
			break
		}
	}
	trimToAlignment := func() {
		for bs != m.blockSize && !aligned(len(computed[0])) {
			for j := range computed {
				computed[j] = computed[j][:len(computed[j])-1]
			}
		}
	}
	if !found {
		for j := range computed {
			computed[j] = computed[j][:contiguous]
		}
		trimToAlignment()
	}
	return computed, len(computed[0]) * bs
}

// Alloc is one allocate_slots call (kv_cache_manager.py:428-705@3b3ffc97).
type Alloc struct {
	// Computed is the request's num_computed_tokens before the call.
	Computed int
	// New is num_new_tokens: the tokens to compute this step, drafts included.
	New int
	// Lookahead is num_lookahead_tokens: slots past the scheduled tokens a drafter writes
	// (vllm/config/vllm.py:718-732@3b3ffc97).
	Lookahead int
	// NewComputed are the prefix-hit blocks to adopt, one list per group.
	NewComputed [][]*Block
	// NumNewComputed is the tokens the prefix hit covers (num_new_computed_tokens).
	NumNewComputed int
	// Hashes are the request's block hashes so far.
	Hashes []BlockHash
	// NumTokens is the request's num_tokens (prompt plus output, drafts excluded): caching
	// stops there, so an unverified draft is never cached.
	NumTokens int
	// InFlight is the request's num_in_flight_tokens: blocks a step still reads are freed
	// only once it settles (kv_cache_manager.py:608-621@3b3ffc97).
	InFlight int
	// Run is what a BlockStored event reports (its tokens and adapter); used only with
	// events on.
	Run StoredRun
	// Waiting is whether the request is WAITING or PREEMPTED, which with HasScheduled
	// applies the watermark.
	Waiting, HasScheduled bool
	// FullSequenceMustFit is scheduler_reserve_full_isl (vllm/config/scheduler.py:231@3b3ffc97,
	// default True; kv_cache_manager.py:579-601@3b3ffc97): admit a new request only if its whole
	// sequence fits.
	FullSequenceMustFit bool
	// External is num_external_computed_tokens: tokens a KV connector supplies past the
	// local hit, whose blocks are allocated here and filled by the connector's load.
	External int
	// Reserved is reserved_blocks: free blocks the call must leave for other in-flight
	// sequences (an asynchronous load's admission, kv_cache_manager.py:636-653@3b3ffc97).
	Reserved int
	// PrefillEnd is the scheduler's prefill_end, max(num_prompt_tokens, num_tokens - 1)
	// (kv_cache_manager.py:577@3b3ffc97), which a Mamba align group reads to tell a prefill
	// chunk from a decode.
	PrefillEnd int
	// DelayCache is delay_cache_blocks: the blocks are not cached yet, because an
	// asynchronous load fills them in a later step (kv_cache_manager.py:677-680@3b3ffc97).
	DelayCache bool
}

// AllocateSlots is allocate_slots (kv_cache_manager.py:428-704@3b3ffc97) for one full-attention
// group.
func (m *Manager) AllocateSlots(id string, computed, numNew int, newComputed []*Block, hashes []BlockHash,
	numTokens int, waiting, hasScheduled, fullSequenceMustFit bool) bool {
	return m.Allocate(id, Alloc{Computed: computed, New: numNew, NewComputed: [][]*Block{newComputed},
		NumNewComputed: len(newComputed) * m.blockSize, Hashes: hashes,
		NumTokens: numTokens, Waiting: waiting, HasScheduled: hasScheduled, FullSequenceMustFit: fullSequenceMustFit})
}

// Allocate is allocate_slots for one Alloc.
func (m *Manager) Allocate(id string, a Alloc) bool {
	newComputed := make([][]*Block, len(m.groups))
	copy(newComputed, a.NewComputed)
	adopting := 0
	for _, bs := range newComputed {
		adopting += len(bs)
	}
	if a.New == 0 && adopting == 0 && a.External == 0 {
		panic("kv: allocate_slots needs new tokens or computed tokens to adopt")
	}
	localComputed := a.Computed + a.NumNewComputed
	totalComputed := min(localComputed+a.External, m.maxModelLen)

	// apply_watermark (kv_cache_manager.py:571-576@6cec31a2); each pool keeps its own watermark
	// and its own free blocks, and any pool short refuses the allocation (_free_block_deficits,
	// :710-727; :599-605, :642-657@6cec31a2). With one pool this is the pin's check.
	applyWatermark := a.HasScheduled && a.Waiting
	if a.FullSequenceMustFit {
		full := min(a.NumTokens, m.maxModelLen)
		if m.anyDeficit(m.toAllocateByPool(id, full, full, newComputed, totalComputed, localComputed, true, a.PrefillEnd, a.Run.NumPromptTokens), applyWatermark, 0) {
			return false
		}
	}
	mainModel := totalComputed + a.New
	needSlots := min(mainModel+a.Lookahead, m.maxModelLen)
	// Out-of-window blocks are freed first, even if the allocation then fails, on the
	// processed-token basis (:545-557).
	m.removeSkipped(id, max(0, totalComputed-a.InFlight), a.Run.NumPromptTokens)
	if m.anyDeficit(m.toAllocateByPool(id, needSlots, mainModel, newComputed, localComputed+a.External, localComputed, false, a.PrefillEnd, a.Run.NumPromptTokens), applyWatermark, a.Reserved) {
		return false
	}
	// Adopt the prefix hit in every group before allocating any new block, then allocate
	// the blocks a connector's external tokens fill (kv_cache_manager.py:655-668@3b3ffc97,
	// kv_cache_coordinator.py:244-295@3b3ffc97); a running request has neither.
	if (adopting > 0 || a.External > 0) && !m.isRunning(id) {
		for i, g := range m.groups {
			if g.spec.Kind == CircularBuffer {
				// add_local_computed_blocks is a no-op for a ring (:1240-1247); it claims its
				// block with the new blocks below.
				continue
			}
			bs := newComputed[i]
			if g.align != nil {
				g.align.addLocalComputedBlocks(id, bs, localComputed, a.External)
				continue
			}
			skipped := g.skippedTokens(localComputed+a.External) / g.blockSize
			if skipped > 0 {
				bs = bs[min(skipped, len(bs)):]
			}
			if m.caching {
				g.pool.Touch(bs)
			}
			blocks := make([]*Block, 0, skipped+len(bs))
			for j := 0; j < skipped; j++ {
				blocks = append(blocks, g.pool.null)
			}
			sl := &m.ensure(id).slots[g.id]
			sl.blocks, sl.has = append(blocks, bs...), true
			sl.cached, sl.hasCached = len(sl.blocks), true
		}
		if a.External > 0 {
			// allocate_external_computed_blocks (single_type_kv_cache_manager.py:442-491@3b3ffc97).
			total := localComputed + a.External
			for _, g := range m.groups {
				if g.align != nil {
					g.align.allocateExternalComputedBlocks(id, localComputed, a.External)
					continue
				}
				if g.spec.Kind == CircularBuffer {
					// The ring's one block (allocate_external_computed_blocks, :1209-1216).
					m.claimRing(g, id)
					continue
				}
				if skipped := g.skippedTokens(total); skipped > 0 && total-skipped <= 0 {
					continue
				}
				// A connector skips the nulls a DFlash window leaves below its tail and loads only
				// the backed blocks (:483-487@3b3ffc97).
				m.padUnbacked(id, g, min(g.unbacked(mainModel), cdiv(total, g.blockSize)))
				if need := cdiv(total, g.blockSize) - len(m.GroupBlocks(int(g.id), id)); need > 0 {
					sl := &m.ensure(id).slots[g.id]
					sl.blocks, sl.has = append(sl.blocks, g.pool.New(need)...), true
				}
			}
		}
	}
	for _, g := range m.groups {
		if g.align != nil {
			g.align.allocateNewBlocks(id, mainModel)
			continue
		}
		if g.spec.Kind == CircularBuffer {
			m.claimRing(g, id)
			continue
		}
		// The nulls are new block-table entries the worker appends too (:524-529@3b3ffc97).
		m.padUnbacked(id, g, g.unbacked(mainModel))
		if need := g.slotBlocks(needSlots) - len(m.GroupBlocks(int(g.id), id)); need > 0 {
			sl := &m.ensure(id).slots[g.id]
			sl.blocks, sl.has = append(sl.blocks, g.pool.New(need)...), true
		}
	}
	if m.caching && !a.DelayCache {
		// prepare_prefill_checkpoint in every Mamba group before caching
		// (kv_cache_manager.py:682-692@3b3ffc97).
		for _, g := range m.groups {
			if g.align != nil {
				g.align.preparePrefillCheckpoint(mambaReq{ID: id, Hashes: a.Hashes, NumPromptTokens: a.Run.NumPromptTokens,
					Run: a.Run, SharedPrefixBoundary: a.Run.SharedPrefixBoundary}, localComputed+a.External, mainModel, a.PrefillEnd)
			}
		}
		for _, g := range m.groups {
			m.cache(g, id, a.Hashes, m.cacheable(g, min(mainModel, a.NumTokens)), a.Run)
		}
	}
	return true
}

// TakeMambaPrefillCheckpoints is take_mamba_prefill_checkpoints (kv_cache_manager.py:957-976@3b3ffc97):
// the detached prefill checkpoint blocks of this step, group after group, drained. The scheduler
// releases them once the step that writes them has run.
func (m *Manager) TakeMambaPrefillCheckpoints() []*Block {
	var out []*Block
	for _, g := range m.groups {
		if g.align != nil {
			out = append(out, g.align.takePendingPrefillCheckpoints()...)
		}
	}
	return out
}

// claimRing is CircularBufferManager._claim_ring_block (single_type_kv_cache_manager.py:
// 1592-1602@3b3ffc97): a request's ring is one block for its whole life, taken once.
func (m *Manager) claimRing(g *group, id string) {
	if len(m.GroupBlocks(int(g.id), id)) > 0 {
		return
	}
	sl := &m.ensure(id).slots[g.id]
	sl.blocks, sl.has = append(sl.blocks, g.pool.New(1)...), true
	if !sl.hasCached {
		// The ring never caches, but a request holding it is running: a later step must not
		// adopt a hit for it (allocate_new_computed_blocks' running check, :280-286).
		sl.cached, sl.hasCached = 0, true
	}
}

// RemainingBlocks is the scheduler's _request_remaining_blocks (sched/scheduler.py:3912-3929@3b3ffc97): the
// blocks a request still needs to hold numTokens, given numComputed, as the full-sequence
// admission gate counts them.
func (m *Manager) RemainingBlocks(id string, numTokens, numComputed int) int {
	return m.toAllocate(id, numTokens, make([][]*Block, len(m.groups)), numComputed, true)
}

// RemainingBlocksFor is RemainingBlocks with the main model's token count, the request's
// prefill_end and num_prompt_tokens, which a Mamba align group reads (scheduler.py:3912-3929@3b3ffc97).
func (m *Manager) RemainingBlocksFor(id string, numTokens, main, numComputed, prefillEnd, numPrompt int) int {
	return m.toAllocateMain(id, numTokens, main, make([][]*Block, len(m.groups)), numComputed, numComputed, true, prefillEnd, numPrompt)
}

func (m *Manager) isRunning(id string) bool {
	st := m.reqs[id]
	for _, g := range m.groups {
		if g.align != nil {
			if _, ok := g.numCached[id]; ok {
				return true
			}
		} else if st != nil && st.slots[g.id].hasCached {
			return true
		}
	}
	return false
}

// tableOf is the request's block table in g, nil without one.
func tableOf(st *reqState, g *group) []*Block {
	if st == nil {
		return nil
	}
	return st.slots[g.id].blocks
}

// cacheable is get_num_cacheable_tokens (kv_cache_coordinator.py:332-334@3b3ffc97 for one
// group, :702-708@3b3ffc97 for several): the computed tokens, rounded down to the scheduler block
// by a hybrid coordinator (partial hash hits, which keep it unrounded, are not modelled). Since
// 7fb48d1567 no tokens a multi-module MTP drafter may re-prefill are held back and no EAGLE group
// caches past the boundary: the block hashes cover the drafter's lookahead instead.
func (m *Manager) cacheable(g *group, numTokens int) int {
	if len(m.groups) == 1 {
		return numTokens
	}
	return numTokens / m.blockSize * m.blockSize
}

// skippedTokens is get_num_skipped_tokens (single_type_kv_cache_manager.py:856-867, 1311-1343@3b3ffc97
// and single_type_kv_cache_manager.py:2592-2597@3b3ffc97): the tokens below a sliding window less the extra ones it retains, all but the
// last computed token for Mamba, none for full attention.
func (g *group) skippedTokens(computed int) int {
	if g.spec.Kind == Mamba {
		// MambaManager.get_num_skipped_tokens (single_type_kv_cache_manager.py:2592-2597@3b3ffc97): only the last computed token's
		// state is needed, so every token before it is skipped.
		return max(0, computed-1)
	}
	if !g.spec.window() {
		return 0
	}
	return max(0, computed-g.spec.Window+1-g.extraRetained)
}

// removeSkipped is remove_skipped_blocks (single_type_kv_cache_manager.py:816-854@3b3ffc97): each
// sliding-window group frees the blocks wholly below its window, tail first, into null slots
// (_remove_blocks_in_range, single_type_kv_cache_manager.py:789-814@3b3ffc97).
func (m *Manager) removeSkipped(id string, processed, numPrompt int) {
	st := m.reqs[id]
	for _, g := range m.groups {
		if g.align != nil {
			g.align.removeSkippedBlocks(id, processed, numPrompt)
			continue
		}
		n := g.skippedTokens(processed)
		if n <= 0 {
			continue
		}
		if st == nil || !st.slots[g.id].has {
			continue
		}
		bs := st.slots[g.id].blocks
		last := min(n/g.blockSize, len(bs))
		if g.spec.DFlash.On {
			m.dflashRemove(g, &st.slots[g.id], last)
			continue
		}
		var freed []*Block
		for i := last - 1; i >= 0; i-- {
			if bs[i] == g.pool.null {
				break
			}
			freed = append(freed, bs[i])
			bs[i] = g.pool.null
		}
		if len(freed) > 0 {
			g.pool.Free(freed)
		}
	}
}

// toAllocate is the coordinator's get_num_blocks_to_allocate (kv_cache_coordinator.py:155-242@3b3ffc97)
// summed over groups, each group's single_type_kv_cache_manager.py:287-381@3b3ffc97: new
// blocks, plus prefix-hit blocks that are free (a touch takes them out of the free queue),
// not counting what a sliding window skips. admission applies a sliding window's
// recycling-aware cap, as the full-sequence gate does. A running request may need fewer
// blocks than it holds, after rejected drafts (single_type_kv_cache_manager.py:342-350@3b3ffc97); it then
// needs none.
func (m *Manager) toAllocate(id string, numTokens int, newComputed [][]*Block, totalComputed int, admission bool) int {
	return m.toAllocateMain(id, numTokens, numTokens, newComputed, totalComputed, totalComputed, admission, 0, -1)
}

// toAllocateMain is toAllocate with num_tokens_main_model, the tokens of the main model without
// a drafter's lookahead slots, which a Mamba align group counts instead of numTokens, and the
// prefill_end and num_prompt_tokens (below 0 for None) it selects a prefill checkpoint by.
func (m *Manager) toAllocateMain(id string, numTokens, main int, newComputed [][]*Block, totalComputed, localComputed int,
	admission bool, prefillEnd, numPrompt int) int {
	total := 0
	for _, n := range m.toAllocateByPool(id, numTokens, main, newComputed, totalComputed, localComputed, admission, prefillEnd, numPrompt) {
		total += n
	}
	return total
}

// anyDeficit is whether _free_block_deficits (kv_cache_manager.py:710-727@6cec31a2) leaves any pool
// short: its blocks to allocate, plus its watermark when applyWatermark, plus reserved for the
// shared pool, exceed its free blocks. reserved is the shared pool's reserved_blocks entry: an
// asynchronous load's, which beside a private pool is refused (Scheduler).
func (m *Manager) anyDeficit(need []int, applyWatermark bool, reserved int) bool {
	for p, n := range need {
		if applyWatermark {
			n += m.watermarks[p]
		}
		if p == 0 {
			n += reserved
		}
		if n-m.pools[p].NumFree() > 0 {
			return true
		}
	}
	return false
}

// Usage is KVCacheManager.usage (kv_cache_manager.py:240-249@6cec31a2): the fullest block pool's
// usage, since any pool running out blocks admission; the shared pool's with one pool.
func (m *Manager) Usage() float64 {
	u := m.pools[0].Usage()
	for _, p := range m.pools[1:] {
		u = max(u, p.Usage())
	}
	return u
}

// FullestPool is the block pool Usage reads: the fullest, the shared pool on a tie or with one pool.
func (m *Manager) FullestPool() *Pool {
	f := m.pools[0]
	for _, p := range m.pools[1:] {
		if p.Usage() > f.Usage() {
			f = p
		}
	}
	return f
}

// EnableEvents turns KV cache events on: the shared pool's queue, which a private pool publishes
// into (SharedEventQueueBlockPool, vllm/v1/hisparse/block_pool.py:8-27@6cec31a2).
func (m *Manager) EnableEvents() {
	m.Pool.EnableEvents()
	for _, p := range m.pools[1:] {
		p.events = m.Pool.events
	}
}

// NumPools is len(KVCacheCoordinator.block_pools).
func (m *Manager) NumPools() int { return len(m.pools) }

// toAllocateByPool is the coordinator's get_num_blocks_to_allocate by pool_id
// (kv_cache_coordinator.py:180-262@6cec31a2): each group's blocks counted in its own pool.
func (m *Manager) toAllocateByPool(id string, numTokens, main int, newComputed [][]*Block, totalComputed, localComputed int,
	admission bool, prefillEnd, numPrompt int) []int {
	byPool := make([]int, len(m.pools))
	st := m.reqs[id]
	for i, g := range m.groups {
		have := len(tableOf(st, g))
		if g.spec.Kind == CircularBuffer {
			// CircularBufferManager.get_num_blocks_to_allocate (:1190-1201): the ring's one
			// block, until the request holds it.
			if have == 0 {
				byPool[g.spec.PoolID]++
			}
			continue
		}
		if g.align != nil {
			// The coordinator passes prefill_end and num_prompt_tokens to a MambaManager
			// (kv_cache_coordinator.py:210-223@3b3ffc97).
			byPool[g.spec.PoolID] += g.align.numBlocksToAllocate(id, newComputed[i], totalComputed, localComputed, main, prefillEnd, numPrompt)
			continue
		}
		if admission && g.spec.DFlash.On {
			// The coordinator takes the manager's reservation under the admission cap
			// (kv_cache_coordinator.py:224-230@3b3ffc97).
			byPool[g.spec.PoolID] += m.dflashReserve(st, g, numTokens)
			continue
		}
		required := g.slotBlocks(numTokens)
		if admission && g.spec.window() {
			// max_admission_blocks_per_request (SlidingWindowManager.max_admission_blocks,
			// single_type_kv_cache_manager.py:1101-1129@3b3ffc97).
			required = min(required, windowAdmissionBlocks(g.spec, g.blockSize, g.extraRetained, m.maxInFlight, m.maxModelLen))
		}
		unbacked := g.unbacked(main)
		if st != nil && st.slots[g.id].hasCached {
			byPool[g.spec.PoolID] += max(required-max(have, unbacked), 0)
			continue
		}
		hit := newComputed[i]
		skippedBlocks := g.skippedTokens(totalComputed) / g.blockSize
		local := len(hit) + have
		newBlocks := max(required-max(skippedBlocks, local, unbacked), 0)
		evictable := 0
		for _, b := range hit[min(max(0, skippedBlocks-have), len(hit)):] {
			if b.RefCnt == 0 && !b.Null {
				evictable++
			}
		}
		byPool[g.spec.PoolID] += newBlocks + evictable
	}
	return byPool
}

// CacheUpTo is cache_blocks (kv_cache_manager.py:854-864@3b3ffc97; kv_cache_coordinator.py:336-359@3b3ffc97):
// it records the request's full blocks up to numTokens as prefix-cached in every group, less
// what a drafter may re-prefill, for a request that holds blocks. The scheduler calls it for a
// running request whose output lands, up to num_computed_tokens - num_in_flight_tokens
// (update_from_output, sched/scheduler.py:2717-2734@3b3ffc97).
func (m *Manager) CacheUpTo(id string, hashes []BlockHash, numTokens int, run StoredRun) {
	if !m.caching {
		return
	}
	// A running request holds blocks in every group (Allocate gives each group at least
	// one); one that holds none has nothing to cache. numCached is no test: it is unset
	// until a request's first block is full.
	if g0 := m.groups[0]; g0.align != nil {
		if _, holds := g0.reqBlocks[id]; !holds {
			return
		}
	} else if st := m.reqs[id]; st == nil || !st.slots[0].has {
		return
	}
	for _, g := range m.groups {
		m.cache(g, id, hashes, m.cacheable(g, numTokens), run)
	}
}

// CacheBlocks is cache_blocks (kv_cache_manager.py:854-864@3b3ffc97; kv_cache_coordinator.py:336-359@3b3ffc97)
// as a landed asynchronous load calls it (sched/scheduler.py:3991-4028@3b3ffc97): it records the request's
// full blocks up to numComputed as prefix-cached in every group, less what a drafter may
// re-prefill.
func (m *Manager) CacheBlocks(id string, hashes []BlockHash, numComputed int, run StoredRun) {
	if !m.caching {
		return
	}
	for _, g := range m.groups {
		m.cache(g, id, hashes, m.cacheable(g, numComputed), run)
	}
}

// cache records the request's full blocks up to numTokens as prefix-cached in one group
// (cache_blocks, single_type_kv_cache_manager.py:618-677@3b3ffc97).
// A group that opts out of prefix caching caches nothing (single_type_kv_cache_manager.py:641-642@3b3ffc97,
// the ring's no-op single_type_kv_cache_manager.py:1647-1655@3b3ffc97); a group of its own block size caches its blocks under the hashes at that size.
// A sliding window whose block size is below the scheduler block size caches only the blocks a
// hit at an aligned boundary can use (reachableWindowBlocks).
func (m *Manager) cache(g *group, id string, hashes []BlockHash, numTokens int, run StoredRun) {
	if !g.spec.cacheable() {
		return
	}
	if g.align != nil {
		g.align.cacheBlocks(mambaReq{ID: id, Hashes: hashes, NumPromptTokens: run.NumPromptTokens, Run: run,
			SharedPrefixBoundary: run.SharedPrefixBoundary}, numTokens)
		return
	}
	st := m.reqs[id]
	numCached := 0
	if st != nil {
		numCached = st.slots[g.id].cached
	}
	numFull := numTokens / g.blockSize
	if numCached >= numFull {
		return
	}
	hashes = m.groupHashes(hashes, g.blockSize)
	numFull = min(numFull, len(hashes))
	if numCached >= numFull {
		return
	}
	mask := m.reachableWindowBlocks(g, numCached, numFull)
	g.pool.CacheFullMaskedIn(g.id, tableOf(st, g), hashes, numCached, numFull, run, g.blockSize, mask)
	sl := &m.ensure(id).slots[g.id]
	sl.cached, sl.hasCached = numFull, true
}

// reachableWindowBlocks is SlidingWindowManager.reachable_block_mask
// (single_type_kv_cache_manager.py:1239-1309@3b3ffc97) for blocks [from, to) of a window
// group, with hits aligned to the scheduler block size and dense retention (a retention
// interval of None, which the oracle's KV cache config carries): a hit needs the window's
// contiguous blocks ending on an aligned boundary, so of each aligned segment only its last
// `need` blocks are kept. nil caches every block: full
// attention, and a window whose run covers its whole segment, as one at the scheduler block
// size always does.
func (m *Manager) reachableWindowBlocks(g *group, from, to int) []bool {
	if g.spec.DFlash.On {
		// Dense retention: only tails are ever backed, so a DFlash window caches all of them
		// (DFlashSlidingWindowManager.reachable_block_mask, :1519-1549@3b3ffc97). CheckRetention
		// refuses a retention interval beside one.
		return nil
	}
	if !g.spec.window() || m.blockSize%g.blockSize != 0 {
		return nil
	}
	perSegment := m.blockSize / g.blockSize
	need := cdiv(g.spec.Window-1, g.blockSize) // :1265@3b3ffc97
	if need >= perSegment {
		return nil
	}
	mask := make([]bool, to-from)
	for i := from; i < to; i++ {
		mask[i-from] = i%perSegment >= perSegment-need
	}
	return mask
}

// FreeInfo is the part of a Request that freeing it reads: a Mamba group's cache_blocks_on_free
// (single_type_kv_cache_manager.py:2658-2688@3b3ffc97).
type FreeInfo struct {
	// NumComputed and InFlight are num_computed_tokens and num_in_flight_tokens.
	NumComputed, InFlight int
	// Hashes are request.block_hashes.
	Hashes []BlockHash
	// Finished is whether the request finished stopped, length-capped or by repetition.
	Finished bool
	// Run carries num_prompt_tokens, shared_prefix_boundary and what a BlockStored event reports.
	Run StoredRun
}

func (r FreeInfo) mamba(id string) mambaFreeReq {
	return mambaFreeReq{mambaReq: mambaReq{ID: id, Hashes: r.Hashes, NumPromptTokens: r.Run.NumPromptTokens, Run: r.Run,
		SharedPrefixBoundary: r.Run.SharedPrefixBoundary}, Processed: max(0, r.NumComputed-r.InFlight), Finished: r.Finished}
}

// Free releases the request's blocks, each group's tail first, so tail blocks are evicted
// first (free, single_type_kv_cache_manager.py:726-734@3b3ffc97; kv_cache_coordinator.py:384-393@3b3ffc97),
// for a request whose state nothing reads (FreeRequest with no FreeInfo).
func (m *Manager) Free(id string) { m.FreeRequest(id, FreeInfo{}) }

// FreeRequest is the coordinator's free (kv_cache_coordinator.py:384-393@3b3ffc97): each group
// first caches what it keeps only once the request is freed (cache_blocks_on_free), then frees.
func (m *Manager) FreeRequest(id string, r FreeInfo) {
	st := m.reqs[id]
	for _, g := range m.groups {
		if g.align != nil {
			g.align.cacheBlocksOnFree(r.mamba(id))
			g.align.free(id)
			continue
		}
		bs := trimNullHead(tableOf(st, g))
		rev := make([]*Block, len(bs))
		for i, b := range bs {
			rev[len(bs)-1-i] = b
		}
		g.pool.Free(rev)
	}
	delete(m.reqs, id)
}

// trimNullHead is trim_null_head (vllm/v1/core/kv_cache_utils.py:217-240@3b3ffc97): a
// request's blocks without their leading null blocks (a sliding-window table's skipped prefix),
// which pop_blocks_for_free drops at 3b3ffc97 (single_type_kv_cache_manager.py:706-724@3b3ffc97), so
// freeing a table never touches the null block.
func trimNullHead(bs []*Block) []*Block {
	n := 0
	for n < len(bs) && bs[n].Null {
		n++
	}
	return bs[n:]
}

// PopBlocks is PopBlocksRequest for a request whose state nothing reads.
func (m *Manager) PopBlocks(id string) []*Block { return m.PopBlocksRequest(id, FreeInfo{}) }

// PopBlocksRequest is pop_blocks_for_free (kv_cache_coordinator.py:395-413@3b3ffc97): each group
// caches what it keeps once the request is freed, then drops the request's bookkeeping and
// returns its blocks without freeing them, each group's in allocation order, group after group.
// The caller frees them later, reversed.
func (m *Manager) PopBlocksRequest(id string, r FreeInfo) []*Block {
	var out []*Block
	st := m.reqs[id]
	for _, g := range m.groups {
		if g.align != nil {
			g.align.cacheBlocksOnFree(r.mamba(id))
			out = append(out, g.align.popBlocksForFree(id)...)
			continue
		}
		out = append(out, trimNullHead(tableOf(st, g))...)
	}
	delete(m.reqs, id)
	return out
}

// NewStepStarts is new_step_starts (kv_cache_manager.py:1025-1027@3b3ffc97), which the scheduler
// calls at the start of each step: a Mamba align group forgets the hashes cached in the last
// step, so a request hitting one of them is no longer deferred.
func (m *Manager) NewStepStarts() {
	for _, g := range m.groups {
		if g.align != nil {
			g.align.newStepStarts()
		}
	}
}

// OfferBoundaryStates makes the Mamba align groups collect the boundary states they hand a KV
// connector (_pending_boundary_state_offloads); a connector that stores them calls it once.
func (m *Manager) OfferBoundaryStates() {
	for _, g := range m.groups {
		if g.align != nil {
			g.align.offer = true
		}
	}
}

// BoundaryRequest is one request's entry of take_boundary_state_offloads' dict.
type BoundaryRequest struct {
	Req     string
	Entries []BoundaryOffload
}

// TakeBoundaryStateOffloads is take_boundary_state_offloads (kv_cache_manager.py): this step's
// hand-offs, drained, one row per request in the order the dict gets its keys: the groups' managers
// in order, each one's entries in the order it made them.
func (m *Manager) TakeBoundaryStateOffloads() []BoundaryRequest {
	var out []BoundaryRequest
	at := map[string]int{}
	for _, g := range m.groups {
		if g.align == nil {
			continue
		}
		for _, o := range g.align.pending {
			i, ok := at[o.Req]
			if !ok {
				i = len(out)
				at[o.Req] = i
				out = append(out, BoundaryRequest{Req: o.Req})
			}
			out[i].Entries = append(out[i].Entries, o)
		}
		g.align.pending = nil
	}
	return out
}

// EnablePartialHashHits is the coordinator's enable_partial_hash_hits
// (kv_cache_coordinator.py:647-669@3b3ffc97). It is always false here: a manager whose Mamba
// block exceeds the hash block size, the only case where vLLM enables it, is refused at
// construction.
func (m *Manager) EnablePartialHashHits() bool { return false }

func cdiv(a, b int) int { return (a + b - 1) / b }
