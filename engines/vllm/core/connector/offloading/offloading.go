// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py (the scheduler-role
// dispatch), offloading/common.py (TransferJob, OffloadingWorkerMetadata), offloading/config.py
// (blocks_per_chunk) and vllm/v1/core/single_type_kv_cache_manager.py (the sliding window's
// reachable_block_mask the store path calls).

// Package offloading is the scheduler side of vLLM's OffloadingConnector
// (vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py:56@3b3ffc97) over the CPU
// tier: OffloadingConnectorScheduler (offloading/scheduler.py:325-2075@3b3ffc97) with
// CPUOffloadingManager and its LRU policy (vllm/v1/kv_offload/cpu/manager.py:63@3b3ffc97,
// cpu/policies/lru.py:137@3b3ffc97). It decides which prompt chunks a request finds offloaded (a hit
// loaded asynchronously into the request's blocks), which computed chunks are stored to the CPU
// tier each step, which CPU chunks are evicted for them, and which in-flight jobs the worker
// must flush first; it keeps the engine stepping while jobs are in flight. The worker, which
// moves the bytes, is the caller's: each step's Meta lists the jobs it must run, and Completed
// reports the ones it finished (OffloadingWorkerMetadata.completed_jobs).
//
// Modelled and diff-tested: KV cache groups of full attention and sliding windows of one block
// size, any blocks_per_chunk, several workers, dense prefix-cache retention, LRU eviction,
// offload_prompt_only, the batch queue (async scheduling, pipeline parallelism) and drafters
// whose layers vLLM does not flag as their own group. The rest is refused, by Check
// (configuration) or New: see both.
package offloading

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sort"
	"strconv"

	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// Issue tracks the OffloadingConnector configurations this package does not model yet: the
// tier-4 connector and offload work. GroupIssue tracks KV cache groups of several block sizes,
// which are part of the hybrid KV work.
const (
	Issue      = "https://github.com/inference-sim/inference-sim/issues/2596"
	GroupIssue = "https://github.com/inference-sim/inference-sim/issues/2597"
	// BlockSizeIssue tracks a KV cache group whose block is not a multiple of the hash block.
	BlockSizeIssue = "https://github.com/inference-sim/inference-sim/issues/2433"
)

// Group is one KV cache group as the connector sees it (GroupOffloadConfig,
// offloading/state.py:34-73@3b3ffc97): its block size, and for a sliding window the window and its
// extra retained tokens.
type Group struct {
	BlockSize     int
	Window        int // 0 is full attention
	ExtraRetained int
	// Mamba is a MambaSpec group with prefix caching (is_mamba_prefix_caching_group,
	// vllm/v1/core/kv_cache_utils.py:791-799@3b3ffc97, read as requires_cow_source at offloading/state.py:182@3b3ffc97). Its state is one chunk wide
	// (get_sliding_window_size_in_chunks, offloading/config.py), so the lookup treats it as a window
	// of one chunk, and its chunks are stored only from the KV cache manager's boundary-state
	// hand-offs (requires_cow_source), never from the request's block table.
	Mamba bool
}

// Config is the connector's configuration (SchedulerOffloadConfig.from_spec,
// offloading/state.py:129-256@3b3ffc97, over CPUOffloadingSpec).
type Config struct {
	// Groups are the offloaded KV cache groups, in the order the connector keeps them.
	Groups []Group
	// KVGroups is the engine's KV cache group id of each offloaded group, so Groups[i] is group
	// KVGroups[i] of the blocks the scheduler passes. vLLM offloads only the prefix-cacheable groups
	// (get_offloading_group_ids, offloading/config.py:38-45@3b3ffc97),
	// so a model with a ring or a bounded-replay window (DeepSeek V4.1) offloads some of
	// its groups. nil is every group, in order.
	KVGroups []int
	// BlocksPerChunk is blocks_per_chunk (offloading/config.py:107-145@3b3ffc97); 0 means 1.
	BlocksPerChunk int
	// TokensPerHash is the scheduler's hash block size.
	TokensPerHash int
	// NumChunks is the CPU tier's capacity in chunks (NumChunks).
	NumChunks int
	// EvictionPolicy is eviction_policy (cpu/spec.py:238@3b3ffc97): "lru" (default, empty means lru)
	// or "arc". It selects the CPU tier's cache policy (cpu.go / arc.go). Check refuses anything else.
	EvictionPolicy string
	// OffloadPromptOnly is offload_prompt_only (vllm/v1/kv_offload/base.py:877-883@3b3ffc97, default true).
	OffloadPromptOnly bool
	// PrefixCaching is enable_prefix_caching: with it, a chunk being loaded is tracked so a
	// second request does not load it again (offloading/scheduler.py:413-415@3b3ffc97).
	PrefixCaching bool
	// Workers is num_workers, the engine's world size (offloading/state.py:234@3b3ffc97); 0 means 1. A job is
	// pending on every worker until each reports it (TransferJobStatus.pending_count,
	// offloading/common.py:74-76@3b3ffc97).
	Workers int
	// RetentionInterval is prefix_cache_retention_interval: nil is dense retention, 0 vLLM's default
	// for a model with Mamba groups. Only the shared-prefix junction reads it here; New refuses a
	// value beside a sliding-window group, whose store mask it changes (reachable_block_mask).
	RetentionInterval *int
	// Manager builds the OffloadingManager over the CPU tier: TieringOffloadingSpec's
	// TieringOffloadingManager with its secondary tiers (vllm/v1/kv_offload/tiering/spec.py@3b3ffc97).
	// nil is the CPU tier alone (CPUOffloadingSpec, or TieringOffloadingSpec with no secondary tier).
	Manager func(cpu *CPUPrimary) (Manager, error)
}

// selected is the offloaded groups' entries of per, which holds one entry per KV cache group of the
// engine (the connector sees only the groups it offloads, as vLLM's does).
func selected[T any](cfg Config, per []T) []T {
	if cfg.KVGroups == nil {
		return per
	}
	out := make([]T, len(cfg.KVGroups))
	for i, g := range cfg.KVGroups {
		out[i] = per[g]
	}
	return out
}

// groupCfg is GroupOffloadConfig with its derived sizes.
type groupCfg struct {
	Group
	tokensPerChunk int
	hashesPerChunk int
	// windowChunks is sliding_window_size_in_chunks; 0 for full attention.
	windowChunks int
}

func (g groupCfg) sliding() bool { return g.Window > 0 || g.Mamba }

// loadWindowChunks is load_window_size_in_chunks (offloading/state.py:55-73@3b3ffc97).
func (g groupCfg) loadWindowChunks(numTokens int) int {
	if !g.sliding() {
		return 0
	}
	if g.Mamba {
		// Only a SlidingWindowSpec widens the window (GroupOffloadConfig.load_window_size_in_chunks).
		return g.windowChunks
	}
	right := mod(-numTokens, g.tokensPerChunk)
	return max(g.windowChunks, cdiv(g.Window-1+g.ExtraRetained+right, g.tokensPerChunk))
}

// Job is a TransferJob (offloading/common.py:54-67@3b3ffc97): one load or store between the GPU blocks
// and the CPU chunks.
type Job struct {
	ID    int
	Req   string
	Store bool
	// CPU are the CPU chunk ids (CPULoadStoreSpec).
	CPU []int
	// GPU are the GPU block ids, GroupSizes how many belong to each group in order, and
	// BlockIndices each group's first block's index in the request (GPULoadStoreSpec,
	// vllm/v1/kv_offload/base.py:615-646@3b3ffc97).
	GPU, GroupSizes, BlockIndices []int
}

// Meta is OffloadingConnectorMetadata (offloading/common.py:93-100@3b3ffc97): the step's jobs, each
// ordered by job id, and the in-flight jobs the worker must wait for before the step runs.
type Meta struct {
	Loads, Stores []Job
	Flush         []int
}

// jobStatus is TransferJobStatus (offloading/common.py:70-90@3b3ffc97).
type jobStatus struct {
	req      string
	pending  int
	keys     []Key
	store    bool
	deferred []int // deferred_fence_block_ids
	fenced   []int // fenced_block_ids
	// failed is a job a worker reported in failed_jobs (fa3b9d1377 #69962).
	failed bool
}

// groupState is RequestGroupState (offloading/state.py:305-315@3b3ffc97).
type groupState struct {
	keys       []Key
	blockIDs   []int
	nextStored int
}

// reqState is RequestOffloadState (offloading/state.py:317-452@3b3ffc97).
type reqState struct {
	req      *sched.Request
	access   *Access
	groups   []*groupState
	localHit int // num_locally_computed_tokens
	jobs     map[int]bool
	signaled bool
	// policy is offloading_context.policy, the manager's answer to on_new_request.
	policy Policy
	// maxLoad and maxOffload are the request's max_load_tokens and max_offload_tokens
	// (kv_transfer_params, offloading/state.py:371-395@3b3ffc97); -1 is unstated.
	maxLoad, maxOffload int
	// loadRanges are load_key_ranges: each loaded key with the token range it covers.
	loadRanges []loadRange
	// memo is the last answer of lookupComplete and the inputs it was computed from.
	memo lookupMemo
	// loadSources are load_sources: the committed hit's keys with the tier each comes from
	// (commit_hits, cc5f57ab40 #70759).
	loadSources map[Key]string
	// loadFailed is load_failed: a load of the request failed, so it never loads from the
	// offloaded cache again (fa3b9d1377 #69962).
	loadFailed bool
}

// lookupMemo is a request's last lookupComplete answer with everything the answer depends on:
// the request's tokens and local hit, the length of each group's keys (which only grow), the CPU
// tier's chunks and their readiness (chunkSet.epoch), and the chunks being loaded (keySet.epoch).
// While all of these are unchanged the scan would give the same answer, so it is reused. A
// request waiting on a store is asked again every step, and with many KV cache groups each scan
// reads tens of thousands of keys.
type lookupMemo struct {
	valid            bool
	numTokens, local int
	keyLens          []int
	epoch, loadEpoch uint64
	hit, faBoundary  int
	deferred         bool
}

// loadRange is one entry of load_key_ranges (scheduler.py:1382-1398@3b3ffc97).
type loadRange struct {
	lo, hi int
	key    Key
}

// LookupResult is LookupResult (vllm/v1/kv_offload/base.py:168-174@3b3ffc97).
type LookupResult int

const (
	Miss LookupResult = iota
	Hit
	// HitPending is found but not yet readable: its store is in flight.
	HitPending
	// Retry is a lookup the manager has not resolved yet (a tier's asynchronous lookup): the
	// request is deferred and asked again at a later step.
	Retry
)

// Policy is OffloadPolicy (base.py:187-194@3b3ffc97).
type Policy int

const (
	// ChunkLevel offloads only the chunks a request computes; its prefix hits are not stored again.
	ChunkLevel Policy = iota
	// RequestLevel offloads every chunk of the request, its prefix hits included.
	RequestLevel
)

// ScheduleEnd is ScheduleEndContext (base.py:201-207@3b3ffc97): the requests a step scheduled
// for the first time, those it preempted, and those whose committed plan must keep its pins
// (live_plan_req_ids, 025fef082a #71363).
type ScheduleEnd struct {
	NewReqIDs, PreemptedReqIDs, LivePlanReqIDs []string
}

// StoreOutput is PrepareStoreOutput (vllm/v1/kv_offload/base.py@3b3ffc97): the keys stored, the
// chunk ids they are stored to, the keys evicted for room, and the offered keys the manager could
// not take now (keys_to_retry, e72fc9ae50 #66719), which the connector offers again.
type StoreOutput struct {
	Stored   []Key
	ChunkIDs []int
	Evicted  []Key
	Retry    []Key
}

// Transfer is CompletedTransfer (vllm/v1/kv_offload/base.py@3b3ffc97): a load (Store false) or a
// store of one request's keys that every worker finished, and whether it succeeded.
type Transfer struct {
	Keys    []Key
	Access  *Access
	Store   bool
	Success bool
}

// Manager is the OffloadingManager (vllm/v1/kv_offload/base.py@3b3ffc97) as the connector's
// scheduler side calls it (offloading/scheduler.py@3b3ffc97). The CPU tier is one (the default);
// TieringOffloadingManager, which fronts the CPU tier with secondary tiers, is another, supplied
// through Config.Manager. Every call about one request gets that request's Access.
type Manager interface {
	// OnNewRequest is on_new_request: how the request's chunks are offloaded.
	OnNewRequest(a *Access) Policy
	Lookup(k Key, a *Access) LookupResult
	// CommitHits is commit_hits (cc5f57ab40 #70759): the keys a load will read are committed, each
	// with the CacheHitSource member's name (vllm/v1/metrics/cache_hit_source.py@3b3ffc97) of the
	// tier it comes from; ok false (None) when they cannot all be served. An empty commit releases
	// whatever an earlier commit of the request took.
	CommitHits(keys []Key, a *Access) (sources map[Key]string, ok bool)
	PrepareLoad(keys []Key, a *Access) []int
	// PrepareStore is prepare_store with the ON_COMPUTE trigger; ok false is None.
	PrepareStore(keys []Key, a *Access) (out StoreOutput, ok bool)
	// OnStepEnd is on_step_end (2bb7eba339 #70192): the transfers the workers finished this step, in
	// the order they completed; it answers StepResult.pending, whether the engine must keep stepping
	// for the manager's own work.
	OnStepEnd(ts []Transfer) (pending bool)
	OnRequestFinished(a *Access)
	// OnScheduleEnd is on_schedule_end, the last manager call of each step; it answers the same
	// pending flag.
	OnScheduleEnd(e ScheduleEnd) (pending bool)
}

// cpuTier is the CPU tier as the connector's Manager (CPUOffloadingManager,
// vllm/v1/kv_offload/cpu/manager.py@3b3ffc97): each method is the cpuManager method it names. It
// never answers Retry, offloads at chunk level, and keeps no work of its own.
type cpuTier struct{ m *cpuManager }

func (c cpuTier) OnNewRequest(a *Access) Policy {
	c.m.onNewRequest(a.a)
	return ChunkLevel
}

func (c cpuTier) Lookup(k Key, _ *Access) LookupResult {
	switch c.m.lookup(k) {
	case hit:
		return Hit
	case hitPending:
		return HitPending
	}
	return Miss
}

func (c cpuTier) CommitHits(keys []Key, _ *Access) (map[Key]string, bool) {
	src, ok := c.m.commitHits(keys)
	if !ok {
		return nil, false
	}
	out := make(map[Key]string, len(keys))
	for _, k := range keys {
		out[k] = src
	}
	return out, true
}

func (c cpuTier) PrepareLoad(keys []Key, a *Access) []int {
	return c.m.prepareLoad(keys, a.a, true)
}

func (c cpuTier) PrepareStore(keys []Key, a *Access) (StoreOutput, bool) {
	o, ok := c.m.prepareStore(keys, a.a, true)
	return StoreOutput{Stored: o.stored, ChunkIDs: o.chunkIDs, Evicted: o.evicted, Retry: o.retry}, ok
}

func (c cpuTier) OnStepEnd(ts []Transfer) bool {
	c.m.onStepEnd(internalTransfers(ts))
	return false
}

func (c cpuTier) OnRequestFinished(a *Access)    { c.m.requestFinished(a.a) }
func (c cpuTier) OnScheduleEnd(ScheduleEnd) bool { return false }

// internalTransfers is the transfers as the CPU manager reads them.
func internalTransfers(ts []Transfer) []transfer {
	out := make([]transfer, len(ts))
	for i, t := range ts {
		out[i] = transfer{keys: t.Keys, store: t.Store, success: t.Success}
	}
	return out
}

// Scheduler is OffloadingConnectorScheduler for one engine.
type Scheduler struct {
	cfg       Config
	groups    []groupCfg
	full, swa []int // _full_attention_groups, _sliding_window_groups (largest window first)
	alignment int   // alignment_tokens
	// mambaAlign is resolve_mamba_align_size: the Mamba groups' chunk size, 0 with none.
	mambaAlign int
	manager    Manager
	// params are the kv_transfer_params of requests not yet started (SetRequestParams).
	params     map[string]map[string]any
	cpu        *cpuManager // the CPU tier, which manager is or fronts
	reqs       map[string]*reqState
	loadJobs   []Job
	flush      map[int]bool
	allocated  map[int]bool // _current_batch_allocated_block_ids
	loading    *keySet      // _chunks_being_loaded; nil without prefix caching
	memoReused int          // lookups answered from a request's lookupMemo
	jobCounter int
	jobs       map[int]*jobStatus
	pendingOf  map[int]map[int]bool // _block_id_to_pending_jobs
	// managerPending is _manager_results.pending: the manager's last answer from on_schedule_end or
	// on_step_end, true until the first, so the engine steps once to ask (scheduler.py:242-265@3b3ffc97).
	managerPending bool
}

// New builds the connector's scheduler side.
func New(cfg Config) (*Scheduler, error) {
	if len(cfg.Groups) == 0 {
		return nil, errors.New("offloading: no KV cache groups")
	}
	if cfg.BlocksPerChunk == 0 {
		cfg.BlocksPerChunk = 1
	}
	if cfg.Workers == 0 {
		cfg.Workers = 1
	}
	cpu, err := newCPUManagerPolicy(cfg.NumChunks, cfg.EvictionPolicy)
	if err != nil {
		return nil, err
	}
	var mgr Manager = cpuTier{cpu}
	if cfg.Manager != nil {
		var err error
		if mgr, err = cfg.Manager(&CPUPrimary{m: cpu}); err != nil {
			return nil, err
		}
	}
	s := &Scheduler{cfg: cfg, manager: mgr, cpu: cpu, reqs: map[string]*reqState{},
		flush: map[int]bool{}, allocated: map[int]bool{}, jobs: map[int]*jobStatus{}, pendingOf: map[int]map[int]bool{},
		managerPending: true}
	if cfg.PrefixCaching {
		s.loading = &keySet{m: map[Key]bool{}}
	}
	if cfg.RetentionInterval != nil {
		for _, g := range cfg.Groups {
			if g.Window > 0 {
				return nil, fmt.Errorf("offloading: prefix_cache_retention_interval %d beside a sliding-window group is not "+
					"modelled: it changes which window blocks are stored (reachable_block_mask, %s)", *cfg.RetentionInterval, GroupIssue)
			}
		}
	}
	if cfg.KVGroups != nil && len(cfg.KVGroups) != len(cfg.Groups) {
		return nil, fmt.Errorf("offloading: %d KV group ids for %d offloaded groups", len(cfg.KVGroups), len(cfg.Groups))
	}
	fullChunk := map[int]bool{}
	mambaChunks := map[int]bool{}
	for _, g := range cfg.Groups {
		// Groups of several block sizes are accepted. The paths the earlier refusal named, the
		// partial-tail hand-off and the Mamba alignment, are reached only through a Mamba group in
		// align mode (supports_partial_tail needs has_partial_recurrent_group, offloading/state.py:186-208@3b3ffc97
		// and resolve_mamba_align_size, state.py:76-95@3b3ffc97), and this port has neither. A connector
		// whose groups are attention and sliding-window groups of their own block sizes (DeepSeek V4,
		// MiniMax-M3.1-Flash) runs the same code each group already runs alone: tokens_per_chunk,
		// hashes_per_chunk and the window are per group, and alignment_tokens is the full-attention
		// groups' single chunk size, taken below. Not diff-tested against vLLM's oracle.
		if g.Mamba && g.BlockSize > cfg.TokensPerHash && cfg.BlocksPerChunk == 1 {
			// supports_partial_tail (offloading/state.py:186-208@3b3ffc97): a Mamba block larger than the
			// hash block makes the connector look up and store a state inside a block, which needs the
			// KV cache manager's fine-grained partial hash hits and copy-on-write hand-off
			// (kv/mamba_manager_align.go refuses a group whose block exceeds the hash block).
			return nil, fmt.Errorf("offloading: a Mamba group of block size %d beside hash block size %d needs the partial-tail "+
				"lookup and copy-on-write hand-off, which are not modelled (%s)", g.BlockSize, cfg.TokensPerHash, GroupIssue)
		}
		if g.BlockSize%cfg.TokensPerHash != 0 {
			// Whether vLLM accepts a group whose block is smaller than the hash block, and how it sizes
			// its offload block then, is https://github.com/inference-sim/inference-sim/issues/2433.
			return nil, fmt.Errorf("offloading: block size %d is not a multiple of the hash block size %d (%s)", g.BlockSize,
				cfg.TokensPerHash, BlockSizeIssue)
		}
		gc := groupCfg{Group: g, tokensPerChunk: g.BlockSize * cfg.BlocksPerChunk}
		gc.hashesPerChunk = gc.tokensPerChunk / cfg.TokensPerHash
		if g.Mamba {
			// get_sliding_window_size_in_chunks: a Mamba state is one chunk.
			gc.windowChunks = 1
			mambaChunks[gc.tokensPerChunk] = true
			if g.Window > 0 {
				return nil, errors.New("offloading: a Mamba group states no window")
			}
		} else if g.Window > 0 {
			// get_sliding_window_size_in_chunks (offloading/config.py:48-61@3b3ffc97).
			gc.windowChunks = max(cdiv(g.Window, gc.tokensPerChunk), cdiv(g.Window-1+g.ExtraRetained, gc.tokensPerChunk))
		} else {
			fullChunk[gc.tokensPerChunk] = true
		}
		s.groups = append(s.groups, gc)
	}
	// alignment_tokens (offloading/state.py:140-160@3b3ffc97).
	if len(fullChunk) == 1 {
		for t := range fullChunk {
			s.alignment = t
		}
	} else if len(fullChunk) == 0 {
		for _, g := range s.groups {
			s.alignment = max(s.alignment, g.tokensPerChunk)
		}
	}
	// resolve_mamba_align_size (offloading/state.py:76-95@3b3ffc97): the Mamba groups agree on one chunk size,
	// which the hit window is rounded down to.
	if len(mambaChunks) > 1 {
		return nil, fmt.Errorf("offloading: Mamba groups of several chunk sizes (%v) are not modelled: vLLM asserts they agree "+
			"(resolve_mamba_align_size, offloading/state.py:93@3b3ffc97)", mambaChunks)
	}
	for t := range mambaChunks {
		s.mambaAlign = t
	}
	for i, g := range s.groups {
		if g.sliding() {
			s.swa = append(s.swa, i)
		} else {
			s.full = append(s.full, i)
		}
	}
	sort.SliceStable(s.swa, func(a, b int) bool { return s.groups[s.swa[a]].windowChunks > s.groups[s.swa[b]].windowChunks })
	return s, nil
}

// tierEventSource is a Manager that also publishes its secondary tiers' KV events — the tiering
// manager (core/connector/tiering); the plain CPU tier has no secondary tiers and does not
// implement it. The CPU tier's own events always come from s.cpu, so the two paths never
// double-count the primary tier. The engine enables each secondary tier itself (it knows each
// tier's enable_kv_events), so this is a collection seam only.
type tierEventSource interface {
	TierEvents() []Event
}

// EnableEvents starts recording the CPU tier's KV cache events, so the engine can publish them
// beside the GPU block pool's (OffloadingConnector.take_events, offloading_connector.py:250-252@3b3ffc97).
// The engine calls it when the global enable_kv_cache_events is on; idempotent. Secondary tiers are
// enabled separately by the engine, which holds each tier's enable_kv_events.
func (s *Scheduler) EnableEvents() { s.cpu.enableEvents() }

// TakeEvents returns the connector's KV cache events since the last call, in vLLM's order: the CPU
// tier's stores and removals, then each secondary tier's stores, each tagged with its medium. nil
// when events are off.
func (s *Scheduler) TakeEvents() []Event {
	ev := s.cpu.takeEvents()
	if t, ok := s.manager.(tierEventSource); ok {
		ev = append(ev, t.TierEvents()...)
	}
	return ev
}

// Options are the kv_connector_extra_config keys and engine settings Check refuses beside the
// OffloadingConnector, with the vLLM code each would reach.
type Options struct {
	// SpecName is spec_name (vllm/v1/kv_offload/factory.py:31@3b3ffc97, default CPUOffloadingSpec).
	SpecName string
	// SecondaryTiers is len(secondary_tiers) (vllm/v1/kv_offload/tiering/spec.py:367@3b3ffc97).
	SecondaryTiers int
	// Manager is whether the caller supplies Config.Manager, the TieringOffloadingManager that
	// builds the secondary tiers; the caller builds or refuses each by its type.
	Manager bool
	// EvictionPolicy is eviction_policy (cpu/spec.py:238@3b3ffc97, default lru).
	EvictionPolicy string
	// StoreThreshold is store_threshold (cpu/spec.py:139@3b3ffc97, default 0).
	StoreThreshold int
	// RetentionInterval is prefix_cache_retention_interval; nil is dense retention.
	RetentionInterval *int
}

// Check refuses a configuration this package does not model, naming the vLLM code it would
// reach. TieringOffloadingSpec with no secondary tiers is the CPU tier: its manager forwards every
// call the connector's scheduler side makes to its CPU primary tier, a CPUOffloadingManager with
// the same policy: a primary miss has no secondary tier to try (lookup, commit_hits, prepare_load,
// prepare_store, vllm/v1/kv_offload/tiering/manager.py:901-991, 994-1057, 1269-1293,
// 1309-1380@3b3ffc97), which is what this package models.
func Check(o Options) error {
	switch {
	case o.SpecName != "" && o.SpecName != "CPUOffloadingSpec" && o.SpecName != "TieringOffloadingSpec":
		return fmt.Errorf("offloading: spec_name %q is not modelled; CPUOffloadingSpec and TieringOffloadingSpec are (%s)", o.SpecName, Issue)
	case o.SecondaryTiers > 0 && !o.Manager:
		// The secondary tiers' lookups, stores and promotions (tiering/manager.py@3b3ffc97) run in
		// the TieringOffloadingManager the caller supplies (Config.Manager), which builds or
		// refuses each tier by its type. Without one only the CPU primary tier is modelled
		// (https://github.com/inference-sim/inference-sim/issues/2621).
		return fmt.Errorf("offloading: TieringOffloadingSpec with %d secondary tier(s) is not modelled, only its CPU "+
			"primary tier (https://github.com/inference-sim/inference-sim/issues/2621)", o.SecondaryTiers)
	case o.EvictionPolicy != "" && o.EvictionPolicy != "lru" && o.EvictionPolicy != "arc":
		// lru (cpu.go) and arc (arc.py:26@3b3ffc97 / arc.go, #2481) are the two in-tree policies the
		// CPUOffloadingSpec registers (cpu/policies/factory.py:85-91@3b3ffc97); an out-of-tree policy
		// (cache_policy_module_path) is not modelled.
		return fmt.Errorf("offloading: eviction_policy %q is not modelled, only lru and arc "+
			"(%s)", o.EvictionPolicy, Issue)
	case o.StoreThreshold >= 2:
		// The admission tracker (cpu/manager.py:152-178, 363-372@3b3ffc97); TieringOffloadingSpec
		// refuses it itself (tiering/spec.py:441-444@3b3ffc97).
		return fmt.Errorf("offloading: store_threshold %d is not modelled (%s)", o.StoreThreshold, Issue)
	case o.RetentionInterval != nil:
		// Sparse retention (reachable_block_mask with retention_interval, single_type_kv_cache_manager.py:1269-1309@3b3ffc97;
		// store_triggers/candidates.py:77-84@3b3ffc97) is https://github.com/inference-sim/inference-sim/issues/2597.
		return fmt.Errorf("offloading: prefix_cache_retention_interval %d is not modelled, only dense retention "+
			"(https://github.com/inference-sim/inference-sim/issues/2597)", *o.RetentionInterval)
	}
	return nil
}

// ConnectorModels states what the connector is diff-tested beside (sched.Capabilities): several
// KV cache groups (it is SupportsHMA, offloading_connector.py:56@3b3ffc97), the batch queue and drafters
// (oracle/run_offloading.py run_queued; fuzz seeds 60000+).
func (s *Scheduler) ConnectorModels() sched.Capabilities {
	return sched.Capabilities{HybridGroups: true, ConcurrentBatches: true, Drafters: true, PackedGroups: true,
		MambaGroups: true}
}

// ReadsBoundaryStates implements sched.BoundaryStateReader: the connector stores the Mamba boundary
// states the KV cache manager hands off, so it asks for them when a group needs them.
func (s *Scheduler) ReadsBoundaryStates() bool {
	for _, g := range s.groups {
		if g.Mamba {
			return true
		}
	}
	return false
}

// LoadedGroups implements sched.GroupLoader: the offloading connector states no
// get_loaded_kv_cache_group_ids of its own, so its load restores the prefix-cacheable groups
// (KVConnectorBase_V1.get_loaded_kv_cache_group_ids, vllm/distributed/kv_transfer/kv_connector/v1/
// base.py:597-607@3b3ffc97), which are the groups it offloads: a bounded-replay window is never one.
func (s *Scheduler) LoadedGroups(_ *sched.Request, all []int) []int {
	if s.cfg.KVGroups == nil {
		return all
	}
	return append([]int(nil), s.cfg.KVGroups...)
}

// RequiresKVDelivery is requires_kv_delivery (offloading_connector.py:76-80@3b3ffc97): a best-effort
// cache, false.
func (s *Scheduler) RequiresKVDelivery() bool { return false }

func (s *Scheduler) newJob() int {
	id := s.jobCounter
	s.jobCounter++
	return id
}

// updateKeys is RequestGroupState.offload_keys, which vLLM derives lazily from the request's hashes
// (_ChunkKeys, offloading/state.py:257-302, 353-368@3b3ffc97): each group's keys for every whole
// chunk of the request's hashes, with the key's end position.
func (s *Scheduler) updateKeys(st *reqState) {
	hs := st.req.BlockHashes()
	for gi, g := range s.groups {
		gs := st.groups[gi]
		for i := g.hashesPerChunk*len(gs.keys) + g.hashesPerChunk - 1; i < len(hs); i += g.hashesPerChunk {
			k := makeKey(hs[i], gi)
			gs.keys = append(gs.keys, k)
			st.access.a.positions[k] = len(gs.keys) * g.tokensPerChunk
		}
	}
}

// SetRequestParams states a request's kv_transfer_params (Request.kv_transfer_params) before it is
// added to the scheduler: the connector reads max_load_tokens and max_offload_tokens from them
// (offloading/state.py:371-395@3b3ffc97, get_max_offload_tokens at kv_connector/utils.py:82-91@3b3ffc97)
// and hands them to the manager's tiers (ReqContext).
func (s *Scheduler) SetRequestParams(id string, params map[string]any) {
	if s.params == nil {
		s.params = map[string]map[string]any{}
	}
	s.params[id] = params
}

// tokenLimit is a request's max_load_tokens or max_offload_tokens: the stated value when it is a
// non-negative int, else -1 (a negative value, or one that is not an int, is ignored with a
// warning, offloading/state.py:373-395@3b3ffc97 and kv_connector/utils.py:82-91@3b3ffc97). A JSON number is an int when it has no fraction or
// exponent, as Python's json.loads reads it.
func tokenLimit(params map[string]any, key string) int {
	switch v := params[key].(type) {
	case int:
		if v >= 0 {
			return v
		}
	case int64:
		if v >= 0 {
			return int(v)
		}
	case json.Number:
		if n, err := strconv.ParseInt(string(v), 10, 64); err == nil && n >= 0 {
			return int(n)
		}
	}
	return -1
}

// OnNewRequest is on_new_request (scheduler.py:1012-1032@3b3ffc97): the manager's
// on_new_request, whose answer is the request's offload policy.
func (s *Scheduler) OnNewRequest(r *sched.Request) {
	a := newAccess(r.ID)
	params := s.params[r.ID]
	delete(s.params, r.ID)
	a.params = params
	st := &reqState{req: r, access: a, jobs: map[int]bool{}, policy: s.manager.OnNewRequest(a),
		maxLoad: tokenLimit(params, "max_load_tokens"), maxOffload: tokenLimit(params, "max_offload_tokens")}
	for range s.groups {
		st.groups = append(st.groups, &groupState{})
	}
	s.reqs[r.ID] = st
}

// MatchedTokens is get_num_new_matched_tokens without a deferral (sched.Connector).
func (s *Scheduler) MatchedTokens(r *sched.Request, local int) (int, bool) {
	n, async, _ := s.MatchedTokensOrDefer(r, local)
	return n, async
}

// MatchedTokensOrDefer is get_num_new_matched_tokens (offloading/scheduler.py:1034-1113@3b3ffc97): the offloaded
// tokens beyond the local hit, loaded asynchronously; deferred while the request has jobs in
// flight or a hit chunk is still being loaded for another request.
func (s *Scheduler) MatchedTokensOrDefer(r *sched.Request, local int) (int, bool, bool) {
	st := s.reqs[r.ID]
	for _, gs := range st.groups {
		gs.blockIDs = gs.blockIDs[:0]
		// Restarting at token 0: every chunk is offered again (get_num_new_matched_tokens'
		// on_request_restarted, offloading/scheduler.py:1068-1069@3b3ffc97 and store_triggers/on_compute.py:74-77@3b3ffc97).
		gs.nextStored = 0
	}
	if len(st.jobs) > 0 {
		return 0, false, true
	}
	s.updateKeys(st)
	st.localHit = local
	if st.loadFailed {
		// skip_reading_external_kv / load_failed (scheduler.py:1080-1090@3b3ffc97): no hit.
		return 0, false, false
	}
	n, deferred, boundary := s.lookupComplete(st)
	if deferred {
		return 0, false, true
	}
	if n > 0 {
		n = s.commitLoad(st, n)
	}
	s.registerSharedPrefixJunction(st, boundary, n)
	return n, n > 0, false
}

// commitLoad is _commit_load (scheduler.py:1116-1139@3b3ffc97): the keys the load reads are
// committed (commit_hits); a refused commit is no hit.
func (s *Scheduler) commitLoad(st *reqState, hit int) int {
	keys := s.keysToCommit(st, st.localHit+hit)
	if len(keys) == 0 {
		return 0
	}
	sources, ok := s.manager.CommitHits(keys, st.access)
	if !ok {
		st.loadSources = nil
		return 0
	}
	st.loadSources = sources
	return hit
}

// keysToCommit is _keys_to_commit (scheduler.py:1141-1166@3b3ffc97): each group's keys from the
// local hit's chunk, a sliding group's only within its load window, up to cached tokens.
func (s *Scheduler) keysToCommit(st *reqState, cached int) []Key {
	var keys []Key
	for gi, g := range s.groups {
		start := st.localHit / g.tokensPerChunk
		n := cdiv(cached, g.tokensPerChunk)
		if g.sliding() {
			start = max(start, n-g.loadWindowChunks(cached))
		}
		gk := st.groups[gi].keys
		for c := start; c < n && c < len(gk); c++ {
			keys = append(keys, gk[c])
		}
	}
	return keys
}

// prefixLookup is _maximal_prefix_lookup (scheduler.py:549-579@3b3ffc97): the leading run of
// hits; deferred if one is still being stored (HIT_PENDING) or the manager has not resolved one
// (RETRY). A RETRY is not a hit, and the scan goes on past it, so the manager is asked about
// every key up to the first miss and can start each one's lookup.
func (s *Scheduler) prefixLookup(keys []Key, a *Access) (int, bool) {
	n, deferred := 0, false
	for _, k := range keys {
		switch s.manager.Lookup(k, a) {
		case Hit:
			n++
		case HitPending:
			deferred = true
			n++
		case Retry:
			deferred = true
		case Miss:
			return n, deferred
		}
	}
	return n, deferred
}

// windowLookup is _sliding_window_lookup (scheduler.py:581-623@3b3ffc97): scanning from the
// end, the end index of the last run of window consecutive hits, the first run allowed a larger
// window; deferred when a pending chunk is in the run found, or when the manager answered RETRY
// for any key scanned. A RETRY breaks the run as a miss does, and the scan goes on past it.
func (s *Scheduler) windowLookup(keys []Key, window, initial int, a *Access) (int, bool) {
	pending, retry := false, false
	run := 0
	need := window
	if initial > 0 {
		need = initial
	}
	for i := len(keys) - 1; i >= 0; i-- {
		switch s.manager.Lookup(keys[i], a) {
		case Hit:
			run++
		case HitPending:
			pending = true
			run++
		case Retry:
			retry = true
			run = 0
			pending = false
			need = window
		case Miss:
			run = 0
			pending = false
			need = window
		}
		if run == need {
			return i + need, pending || retry
		}
	}
	return run, pending || retry
}

// lookupComplete is _lookup_complete_chunks (offloading/scheduler.py:625-828@3b3ffc97) without an
// external bound (max_num_new_tokens); max_load_tokens bounds the hit (offloading/scheduler.py:653-657,
// 696-699@3b3ffc97). With the CPU tier as
// the manager, whose lookups read only its chunks, an answer is reused while its inputs are
// unchanged (lookupMemo). Any other manager is asked every time, since its lookups can start work.
func (s *Scheduler) lookupComplete(st *reqState) (hit int, deferred bool, faBoundary int) {
	if _, pure := s.manager.(cpuTier); !pure || !reuseLookups {
		return s.scanComplete(st)
	}
	m := &st.memo
	if m.valid && m.numTokens == st.req.NumTokens() && m.local == st.localHit && m.epoch == s.cpu.pol.epoch() &&
		m.loadEpoch == s.loading.version() && sameKeyLens(m.keyLens, st.groups) {
		s.memoReused++
		return m.hit, m.deferred, m.faBoundary
	}
	hit, deferred, faBoundary = s.scanComplete(st)
	m.valid, m.numTokens, m.local, m.epoch, m.loadEpoch = true, st.req.NumTokens(), st.localHit, s.cpu.pol.epoch(), s.loading.version()
	m.keyLens = m.keyLens[:0]
	for _, gs := range st.groups {
		m.keyLens = append(m.keyLens, len(gs.keys))
	}
	m.hit, m.deferred, m.faBoundary = hit, deferred, faBoundary
	return hit, deferred, faBoundary
}

// keySet is _chunks_being_loaded: the keys of loads in flight. Every change is made by add and
// del, and each advances epoch, which lookupMemo compares. A nil keySet (no prefix caching) holds
// nothing and ignores both.
type keySet struct {
	m     map[Key]bool
	epoch uint64
}

func (s *keySet) add(keys []Key) {
	if s == nil {
		return
	}
	for _, k := range keys {
		s.m[k] = true
	}
	s.epoch++
}

func (s *keySet) del(keys []Key) {
	if s == nil {
		return
	}
	for _, k := range keys {
		delete(s.m, k)
	}
	s.epoch++
}

func (s *keySet) version() uint64 {
	if s == nil {
		return 0
	}
	return s.epoch
}

// reuseLookups is whether lookupComplete reuses answers; a test turns it off to compare.
var reuseLookups = memoOn

func sameKeyLens(lens []int, groups []*groupState) bool {
	if len(lens) != len(groups) {
		return false
	}
	for i, gs := range groups {
		if lens[i] != len(gs.keys) {
			return false
		}
	}
	return true
}

// scanComplete is lookupComplete's scan.
func (s *Scheduler) scanComplete(st *reqState) (hit int, deferred bool, faBoundary int) {
	local := st.localHit
	maxHit := st.req.NumTokens()
	if st.maxLoad >= 0 {
		maxHit = min(maxHit, local+st.maxLoad)
	}
	if len(s.swa) > 0 {
		maxHit--
	}
	if len(s.swa) > 0 && s.mambaAlign > 0 {
		// Constrain the hit window to the Mamba chunk (scheduler.py:658-662@3b3ffc97).
		maxHit -= maxHit % s.mambaAlign
	}
	hitTokens := 0
	// faBoundary is the hit boundary the full-attention groups proved before the first window or
	// Mamba group narrowed it, -1 until one is reached (full_attention_hit_boundary, :955-972).
	faBoundary = -1
	order := append(append([]int(nil), s.full...), s.swa...)
	for len(order) > 0 {
		lookedUpSWA := false
		groups := order
		order = nil
		for _, gi := range groups {
			g := s.groups[gi]
			keys := st.groups[gi].keys
			maxHit = min(maxHit, len(keys)*g.tokensPerChunk)
			if st.maxLoad >= 0 {
				maxHit -= maxHit % g.tokensPerChunk
			}
			if maxHit-local < g.tokensPerChunk {
				return 0, false, faBoundary
			}
			if g.sliding() && faBoundary < 0 {
				// Groups before the first sparse group are full attention.
				faBoundary = 0
				if len(s.full) > 0 && !deferred {
					faBoundary = maxHit
				}
			}
			numChunks := min(cdiv(maxHit, g.tokensPerChunk), len(keys))
			start := local / g.tokensPerChunk
			ks := keys[start:numChunks]
			var n int
			var pend bool
			if !g.sliding() {
				n, pend = s.prefixLookup(ks, st.access)
			} else {
				end := min(maxHit, numChunks*g.tokensPerChunk)
				n, pend = s.windowLookup(ks, g.windowChunks, g.loadWindowChunks(end), st.access)
			}
			if n == 0 && !pend {
				return 0, false, faBoundary
			}
			if pend {
				deferred = true
			} else {
				maxHit = min(maxHit, g.tokensPerChunk*(start+n))
			}
			newHit := maxHit - local
			if newHit < g.tokensPerChunk {
				return 0, false, faBoundary
			}
			if newHit < hitTokens {
				if deferred {
					deferred = false
					order = append(append([]int(nil), s.full...), s.swa...)
				} else if lookedUpSWA && len(order) == 0 {
					order = append([]int(nil), s.swa...)
				}
			}
			lookedUpSWA = lookedUpSWA || g.sliding()
			hitTokens = newHit
		}
	}
	if deferred {
		return 0, true, faBoundary
	}
	if s.loading != nil && len(s.loading.m) > 0 {
		for gi, g := range s.groups {
			keys := st.groups[gi].keys
			end := cdiv(local+hitTokens, g.tokensPerChunk)
			ks := keys[local/g.tokensPerChunk : end]
			if w := g.loadWindowChunks(local + hitTokens); w > 0 && len(ks) > w {
				ks = ks[len(ks)-w:]
			}
			for _, k := range ks {
				if s.loading.m[k] {
					return 0, true, faBoundary
				}
			}
		}
	}
	return hitTokens, false, faBoundary
}

// registerSharedPrefixJunction is _maybe_register_shared_prefix_junction (offloading/scheduler.py:989-1002@3b3ffc97
// @3b3ffc97): where a sparse group (a window or a Mamba state) cut the hit below what the
// full-attention groups proved, the request pins that boundary as its shared-prefix junction, as
// get_computed_blocks does for a local hit, so the recompute retains the state there.
func (s *Scheduler) registerSharedPrefixJunction(st *reqState, boundary, hit int) {
	if s.cfg.RetentionInterval == nil || boundary < 0 || boundary <= st.localHit+hit {
		return
	}
	st.req.SetSharedPrefixBoundary(boundary)
}

// recordAllocations adds each KV cache group's blocks past its local prefix to the step's write
// candidates (_current_batch_write_candidate_block_ids), null slots excluded: the blocks a step may
// write, whose pending stores it must flush first (offloading/scheduler.py:1298-1309, 1473-1481@3b3ffc97
// @3b3ffc97, bf6047487b #68860).
func (s *Scheduler) recordAllocations(groups [][]int, localPrefix int) {
	for kvg, ids := range groups {
		for _, id := range ids[min(s.numPrefixBlocks(kvg, localPrefix), len(ids)):] {
			if id != 0 {
				s.allocated[id] = true
			}
		}
	}
}

// numPrefixBlocks is _num_prefix_blocks (scheduler.py:1284-1291@3b3ffc97): the leading blocks of a
// KV cache group a local hit covers, leading nulls included; 0 for a Mamba group, whose state stays a
// write candidate, and for a group the connector does not offload.
func (s *Scheduler) numPrefixBlocks(kvGroup, localPrefix int) int {
	gi := kvGroup
	if s.cfg.KVGroups != nil {
		gi = -1
		for i, g := range s.cfg.KVGroups {
			if g == kvGroup {
				gi = i
			}
		}
	}
	if gi < 0 || gi >= len(s.groups) || s.groups[gi].Mamba {
		return 0
	}
	return localPrefix / s.groups[gi].BlockSize
}

// AfterAlloc is update_state_after_alloc (scheduler.py:1292-1441@3b3ffc97). With no external hit
// the blocks past the local prefix are write candidates; with one, the load's destination blocks.
func (s *Scheduler) AfterAlloc(r *sched.Request, blocks sched.AllocatedBlocks, external int) {
	if external == 0 {
		local := 0
		if st := s.reqs[r.ID]; st != nil {
			local = st.localHit
		}
		s.recordAllocations(blocks.Groups, local)
		// The core dropped a committed hit, or there was none: release whatever the commit took
		// (scheduler.py:1310-1315@3b3ffc97).
		if st := s.reqs[r.ID]; st != nil {
			s.manager.CommitHits(nil, st.access)
			st.loadSources = nil
		}
		return
	}
	blocks.Groups = selected(s.cfg, blocks.Groups)
	st := s.reqs[r.ID]
	st.loadRanges = st.loadRanges[:0]
	local := st.localHit
	cached := local + external
	var keys []Key
	job := Job{Req: r.ID}
	bpc := s.cfg.BlocksPerChunk
	for gi, g := range s.groups {
		gb := blocks.Groups[gi]
		numGPU := cdiv(cached, g.BlockSize)
		first := cdiv(local, g.BlockSize)
		start := numGPU
		// The first block past the local hit that is neither null nor cached, for an async load (a
		// sync load matches by position; offloading/scheduler.py:1348-1357@3b3ffc97). The local hit
		// is block-aligned (offloading/scheduler.py:1359@3b3ffc97), so every block from first on is
		// one allocate_slots took fresh off the free queue, which drops a cached hash (get_new_blocks,
		// v1/core/block_pool.py:673-714@3b3ffc97), or a sliding window's null slot.
		for i := first; i < numGPU; i++ {
			if gb[i] != 0 {
				start = i
				break
			}
		}
		pendingBlocks := numGPU - start
		numChunks := cdiv(cached, g.tokensPerChunk)
		if pendingBlocks > 0 {
			gk := st.groups[gi].keys[start/bpc : numChunks]
			keys = append(keys, gk...)
			// load_key_ranges (:1382-1398@3b3ffc97): each key's tokens, from the load's first block.
			for i, k := range gk {
				c := start/bpc + i
				if g.Mamba {
					// A recurrent state supports the whole reused prefix (:1596-1600).
					st.loadRanges = append(st.loadRanges, loadRange{lo: local, hi: cached, key: k})
					continue
				}
				st.loadRanges = append(st.loadRanges, loadRange{lo: max(start*g.BlockSize, c*g.tokensPerChunk),
					hi: min(cached, (c+1)*g.tokensPerChunk), key: k})
			}
		}
		job.GPU = append(job.GPU, gb[start:numGPU]...)
		job.GroupSizes = append(job.GroupSizes, pendingBlocks)
		job.BlockIndices = append(job.BlockIndices, start)
		// CHUNK_LEVEL: the chunks the load filled whole are not stored again, rounded down so a
		// chunk it filled in part is offered again; REQUEST_LEVEL stores every chunk of the request,
		// the hit's too (on_load_scheduled, store_triggers/on_compute.py:53-68@3b3ffc97).
		if st.policy == ChunkLevel {
			st.groups[gi].nextStored = cached / g.tokensPerChunk
		}
	}
	job.CPU = s.manager.PrepareLoad(keys, st.access)
	// Null slots preserve transfer offsets and are excluded from fences (:1415-1418).
	s.recordAllocations([][]int{job.GPU}, 0)
	job.ID = s.newJob()
	s.loadJobs = append(s.loadJobs, job)
	st.jobs[job.ID] = true
	s.jobs[job.ID] = &jobStatus{req: r.ID, pending: s.cfg.Workers, keys: keys}
	s.loading.add(keys)
}

// Finished is request_finished for one group (sched.Connector).
func (s *Scheduler) Finished(r *sched.Request, _ []int) bool { return s.finished(r) }

// FinishedAllGroups is request_finished_all_groups (offloading_connector.py:236-243@3b3ffc97).
func (s *Scheduler) FinishedAllGroups(r *sched.Request, _ [][]int) bool { return s.finished(r) }

// finished is request_finished (offloading/scheduler.py:1907-1956@3b3ffc97): the blocks are never held; the
// request's last chunks are stored at the next step, and the blocks its in-flight stores read
// are watched for reuse from now on.
func (s *Scheduler) finished(r *sched.Request) bool {
	st := s.reqs[r.ID]
	if st == nil {
		// An untracked request (:1937-1943@3b3ffc97): the manager sees it start and finish.
		a := newAccess(r.ID)
		a.params = s.params[r.ID]
		delete(s.params, r.ID)
		s.manager.OnNewRequest(a)
		s.manager.OnRequestFinished(a)
		return false
	}
	s.updateKeys(st)
	for id := range st.jobs {
		for _, b := range s.jobs[id].deferred {
			s.watch(b, id)
		}
	}
	return false
}

func (s *Scheduler) watch(block, job int) {
	if s.pendingOf[block] == nil {
		s.pendingOf[block] = map[int]bool{}
	}
	s.pendingOf[block][job] = true
}

func (s *Scheduler) unwatch(job int, blocks []int) {
	for _, b := range blocks {
		delete(s.pendingOf[b], job)
		if len(s.pendingOf[b]) == 0 {
			delete(s.pendingOf, b)
		}
	}
}

// updateReqStates is _update_req_states (offloading/scheduler.py:1443-1535@3b3ffc97).
func (s *Scheduler) updateReqStates(step sched.StepOutput, full map[string]bool) {
	ends := map[string][]int{}
	for _, rq := range step.Reqs {
		st := s.reqs[rq.ID]
		s.updateKeys(st)
		if rq.NewBlocks == nil {
			continue
		}
		// A full table (a new or resumed request) replaces the one held and skips its local prefix,
		// which the core may have shortened after the lookup; a bounded replay (replay_start) moves
		// the execution start without dropping the full-attention prefix (:1453-1472@3b3ffc97).
		local := 0
		if full[rq.ID] {
			for _, gs := range st.groups {
				gs.blockIDs = gs.blockIDs[:0]
			}
			local = st.localHit
			if st.req.ReplayStart == 0 {
				local = min(local, st.req.NumComputed)
			}
		}
		s.recordAllocations(rq.NewBlocks, local)
		newBlocks := selected(s.cfg, rq.NewBlocks)
		if len(s.swa) > 0 {
			e := make([]int, len(s.swa))
			for i, gi := range s.swa {
				e[i] = len(st.groups[gi].blockIDs)
			}
			ends[rq.ID] = e
		}
		for gi := range s.groups {
			st.groups[gi].blockIDs = append(st.groups[gi].blockIDs, newBlocks[gi]...)
		}
	}
	// The step's detached Mamba prefill checkpoints are written too (offloading/scheduler.py:1489-1491@3b3ffc97).
	for _, id := range step.Checkpoints {
		if id != 0 {
			s.allocated[id] = true
		}
	}
	if len(s.swa) == 0 || len(s.allocated) == 0 {
		return
	}
	bpc := s.cfg.BlocksPerChunk
	for _, id := range s.sortedReqIDs() {
		st := s.reqs[id]
		e := ends[id]
		for i, gi := range s.swa {
			gs := st.groups[gi]
			end := len(gs.blockIDs)
			if e != nil {
				end = e[i]
			}
			for j := gs.nextStored * bpc; j < end; j++ {
				if s.allocated[gs.blockIDs[j]] {
					gs.blockIDs[j] = 0
				}
			}
		}
	}
}

func (s *Scheduler) sortedReqIDs() []string {
	out := make([]string, 0, len(s.reqs))
	for id := range s.reqs {
		out = append(out, id)
	}
	sort.Strings(out)
	return out
}

// offloadable is RequestOffloadState.num_offloadable_tokens (offloading/state.py:422-438@3b3ffc97):
// only hashed tokens can be keyed, and a drafter's hash lookahead makes the hashes lag the tokens.
func (s *Scheduler) offloadable(r *sched.Request, computed int) int {
	n := min(computed, r.NumTokens(), len(r.BlockHashes())*s.cfg.TokensPerHash)
	if st := s.reqs[r.ID]; st != nil && st.maxOffload >= 0 {
		n = min(n, st.maxOffload)
	}
	if s.cfg.OffloadPromptOnly {
		n = min(n, r.NumPromptTokens())
	}
	return n
}

// storable is storable_chunks (offloading/state.py:408-420@3b3ffc97).
func (s *Scheduler) storable(g groupCfg, gs *groupState, tokens int) int {
	n := tokens / g.tokensPerChunk
	return min(n, len(gs.blockIDs)/s.cfg.BlocksPerChunk, len(gs.keys))
}

func (s *Scheduler) advanceStored(st *reqState, tokens int) {
	for gi, g := range s.groups {
		gs := st.groups[gi]
		gs.nextStored = max(gs.nextStored, s.storable(g, gs, tokens))
	}
}

// reachable is _reachable_store_block_mask (store_triggers/candidates.py:208-246@3b3ffc97) over the managers'
// reachable_block_mask with dense retention (retention_interval None): nil (every block) for full
// attention (single_type_kv_cache_manager.py:680-704@3b3ffc97); for a sliding window, each
// alignment segment's last blocks a hit can need, plus the final segment's tail
// (SlidingWindowManager.reachable_block_mask, single_type_kv_cache_manager.py:1239-1309@3b3ffc97).
func (s *Scheduler) reachable(g groupCfg, start, end, finalEnd int) []bool {
	if !g.sliding() || s.alignment == 0 || s.alignment%g.BlockSize != 0 {
		return nil
	}
	bpc := s.cfg.BlocksPerChunk
	window := g.Window + g.ExtraRetained
	need := cdiv(window-1, g.BlockSize)
	per := s.alignment / g.BlockSize
	if need >= per {
		return nil
	}
	sb, eb := start*bpc, end*bpc
	mask := make([]bool, eb-sb)
	for i := sb; i < eb; i++ {
		if i%per >= per-need {
			mask[i-sb] = true
		}
	}
	if finalEnd >= 0 {
		fe := finalEnd * bpc
		if size := fe % per; size > 0 {
			from := max(fe-size, fe-need)
			for i := max(sb, from); i < min(eb, fe); i++ {
				mask[i-sb] = true
			}
		}
	}
	return mask
}

// storeRange is one group's [start, end) chunk range of a store.
type storeRange struct{ start, end int }

// buildStores is OnComputeStoreHandler.build_store_jobs
// (store_triggers/on_compute.py:125-268@3b3ffc97) over select_store_candidates (store_triggers/candidates.py:37-206@3b3ffc97), with
// dense retention.
func (s *Scheduler) buildStores(step sched.StepOutput) []Job {
	bpc := s.cfg.BlocksPerChunk
	var out []Job
	ids := append(append([]string(nil), step.Order...), step.Finished...)
	for _, id := range ids {
		st := s.reqs[id]
		if st == nil {
			continue
		}
		r := st.req
		var after int
		switch {
		case r.Status == sched.FinishedAborted:
			after = r.NumComputed
		case r.IsFinished():
			after = max(r.NumPromptTokens(), r.NumTokens()-1)
		default:
			after = r.NumComputed + step.Scheduled[id]
		}
		tokens := s.offloadable(r, after)
		prompt := s.offloadable(r, r.NumPromptTokens())
		var newKeys []Key
		// keyChunks is each offered key's group and chunk (candidates.key_chunks).
		var keyChunks [][2]int
		ranges := make([]storeRange, len(s.groups))
		for gi, g := range s.groups {
			gs := st.groups[gi]
			n := s.storable(g, gs, tokens)
			start := gs.nextStored
			horizon := prompt / g.tokensPerChunk
			finalAlign := 0
			if g.sliding() && !g.Mamba && s.alignment > 0 && s.alignment%g.BlockSize == 0 {
				finalAlign = s.alignment / g.BlockSize
			}
			reconsider := r.IsFinished() && n != horizon && finalAlign > 0
			finalEnd := -1
			switch {
			case r.IsFinished():
				finalEnd = n
			case n <= horizon:
				finalEnd = horizon
			}
			if reconsider {
				hb := n * bpc
				start = min(start, (hb-hb%finalAlign)/bpc)
			}
			ranges[gi] = storeRange{start, n}
			if g.Mamba {
				// requires_cow_source: the state comes from the KV cache manager's hand-off, not the
				// block table (:1992-1993).
				continue
			}
			if n <= start {
				continue
			}
			mask := s.reachable(g, start, n, finalEnd)
			var promptMask []bool
			if reconsider {
				promptMask = s.reachable(g, start, n, horizon)
			}
			for k := start; k < n; k++ {
				if gs.blockIDs[k*bpc+bpc-1] == 0 {
					continue
				}
				idx := k - start
				if reconsider && k < gs.nextStored && (promptMask == nil || anyIn(promptMask, idx*bpc, bpc)) {
					continue
				}
				if mask != nil && !anyIn(mask, idx*bpc, bpc) {
					continue
				}
				// A reachable null block would leave part of the chunk unwritten
				// (store_triggers/candidates.py:189-195@3b3ffc97).
				if nullReachable(gs.blockIDs[k*bpc:(k+1)*bpc], mask, idx*bpc) {
					continue
				}
				newKeys = append(newKeys, gs.keys[k])
				keyChunks = append(keyChunks, [2]int{gi, k})
			}
		}
		if len(newKeys) == 0 {
			s.advanceStored(st, tokens)
			continue
		}
		so, ok := s.manager.PrepareStore(newKeys, st.access)
		if !ok {
			// "cannot store chunks" (store_triggers/on_compute.py:162-165@3b3ffc97): nothing
			// advances; the chunks are offered again.
			continue
		}
		if len(so.Retry) > 0 {
			// Each group's range ends at its first chunk to retry, which is offered again on the next
			// step (on_compute.py:167-192@3b3ffc97, e72fc9ae50 #66719).
			at := make(map[Key][2]int, len(newKeys))
			for i, k := range newKeys {
				at[k] = keyChunks[i]
			}
			for _, k := range so.Retry {
				gc, offered := at[k]
				if !offered {
					panic("offloading: a key to retry was not offered")
				}
				ranges[gc[0]].end = min(ranges[gc[0]].end, gc[1])
			}
		}
		stored, chunkIDs := so.Stored, so.ChunkIDs
		if len(stored) == 0 {
			for gi, gs := range st.groups {
				gs.nextStored = max(gs.nextStored, ranges[gi].end)
			}
			continue
		}
		storing := map[Key]bool{}
		for _, k := range stored {
			storing[k] = true
		}
		job := Job{Req: id, Store: true, CPU: chunkIDs}
		var fenced, deferred []int
		for gi, g := range s.groups {
			gs := st.groups[gi]
			rg := ranges[gi]
			cnt, first := 0, -1
			for k := rg.start; k < rg.end; k++ {
				if !storing[gs.keys[k]] {
					continue
				}
				// Null pages inside the chunk stay in the job as placeholders, so later blocks keep their
				// offsets in the CPU chunk; a null page is not fenced
				// (store_triggers/on_compute.py:212-238@3b3ffc97). The group's first block index is its first stored chunk's.
				if first < 0 {
					first = k * bpc
				}
				for b := 0; b < bpc; b++ {
					bid := gs.blockIDs[k*bpc+b]
					job.GPU = append(job.GPU, bid)
					cnt++
					if bid == 0 {
						continue
					}
					if g.sliding() {
						fenced = append(fenced, bid)
					} else {
						deferred = append(deferred, bid)
					}
				}
			}
			job.GroupSizes = append(job.GroupSizes, cnt)
			job.BlockIndices = append(job.BlockIndices, max(first, 0))
			gs.nextStored = max(gs.nextStored, rg.end)
		}
		job.ID = s.newJob()
		st.jobs[job.ID] = true
		for _, b := range fenced {
			s.watch(b, job.ID)
		}
		s.jobs[job.ID] = &jobStatus{req: id, pending: s.cfg.Workers, keys: stored, store: true, deferred: deferred, fenced: fenced}
		out = append(out, job)
		if r.IsFinished() {
			for _, b := range deferred {
				s.watch(b, job.ID)
				if s.allocated[b] {
					s.flush[job.ID] = true
				}
			}
		}
	}
	return out
}

// nullReachable reports whether a chunk's blocks hold a null block (id 0) that the reachable mask
// keeps (every block when the mask is nil).
func nullReachable(blocks []int, mask []bool, off int) bool {
	for b, id := range blocks {
		if id == 0 && (mask == nil || mask[off+b]) {
			return true
		}
	}
	return false
}

func anyIn(mask []bool, from, n int) bool {
	for i := from; i < from+n; i++ {
		if mask[i] {
			return true
		}
	}
	return false
}

// BuildMeta is build_connector_meta (scheduler.py:1602-1711@3b3ffc97). Its last manager call is
// on_schedule_end, with the requests the step scheduled for the first time and those it preempted.
func (s *Scheduler) BuildMeta(step sched.StepOutput) any {
	end := ScheduleEnd{PreemptedReqIDs: step.Preempted}
	full := map[string]bool{}
	for _, rq := range step.Reqs {
		// scheduled_new_reqs, new and resumed requests alike (yield_req_data's is_full_table,
		// kv_connector/utils.py:395-412; new_req_ids, offloading/scheduler.py:1631@3b3ffc97).
		if rq.Full {
			full[rq.ID] = true
			end.NewReqIDs = append(end.NewReqIDs, rq.ID)
		}
	}
	s.updateReqStates(step, full)
	for _, id := range step.Preempted {
		if st := s.reqs[id]; st != nil {
			for j := range st.jobs {
				s.flush[j] = true
			}
		}
	}
	for b := range s.allocated {
		for j := range s.pendingOf[b] {
			s.flush[j] = true
		}
	}
	// The hand-off store handler runs before the on-compute one (offloading/scheduler.py:446-453,
	// 1673-1675@3b3ffc97): the hand-offs' jobs take the lower ids.
	stores := s.buildBoundaryStores(step)
	m := Meta{Loads: s.loadJobs, Stores: append(stores, s.buildStores(step)...)}
	for j := range s.flush {
		m.Flush = append(m.Flush, j)
	}
	sort.Ints(m.Flush)
	for _, id := range step.Finished {
		st := s.reqs[id]
		if st == nil {
			continue
		}
		st.signaled = true
		s.manager.OnRequestFinished(st.access)
		if len(st.jobs) == 0 {
			delete(s.reqs, id)
		}
	}
	end.LivePlanReqIDs = s.livePlanReqIDs(step)
	s.loadJobs = nil
	s.flush = map[int]bool{}
	s.allocated = map[int]bool{}
	s.managerPending = s.manager.OnScheduleEnd(end)
	return m
}

// livePlanReqIDs is _live_plan_req_ids (offloading/scheduler.py:1586-1600@3b3ffc97): the requests
// the step scheduled, and those with a committed load that wait for it (WAITING_FOR_REMOTE_KVS). It is
// a set; its order decides nothing.
func (s *Scheduler) livePlanReqIDs(step sched.StepOutput) []string {
	live := make([]string, 0, len(step.Scheduled))
	for id := range step.Scheduled {
		live = append(live, id)
	}
	for id, st := range s.reqs {
		if _, in := step.Scheduled[id]; !in && len(st.loadSources) > 0 && st.req.Status == sched.WaitingForRemoteKVs {
			live = append(live, id)
		}
	}
	sort.Strings(live)
	return live
}

// HasPendingPushWork is has_pending_push_work (scheduler.py:1713-1729@3b3ffc97): jobs in flight,
// or the pending flag the manager last reported (on_schedule_end or on_step_end). The port has no
// cache-reset fence.
func (s *Scheduler) HasPendingPushWork() bool { return len(s.jobs) > 0 || s.managerPending }

// Completion is one job's count in OffloadingWorkerMetadata.completed_jobs: how many workers
// reported it (offloading/common.py, merged across workers as KVOutputAggregator merges them,
// vllm/distributed/kv_transfer/kv_connector/utils.py@3b3ffc97), and whether a worker reported it
// in failed_jobs (fa3b9d1377 #69962).
type Completion struct {
	Job, Workers int
	Failed       bool
}

// Completed is update_connector_output's worker metadata (scheduler.py:1742-1874@3b3ffc97): each
// job the workers reported, in job-id order (the transport's order, oracle/mocks.json). A job
// completes once every worker has; the step's completed transfers go to the manager's on_step_end
// in that order, which it calls every step, and a request whose last job completed is removed
// after it.
func (s *Scheduler) Completed(done []Completion) {
	var transfers []Transfer
	var doneReqs []string
	for _, c := range done {
		j := c.Job
		js := s.jobs[j]
		if js == nil || c.Workers < 1 || c.Workers > js.pending {
			panic(fmt.Sprintf("offloading: job %d reported by %d worker(s), %d pending", j, c.Workers, s.pendingOfJob(j)))
		}
		if c.Failed {
			js.failed = true
		}
		js.pending -= c.Workers
		if js.pending > 0 {
			continue
		}
		st := s.reqs[js.req]
		if !js.store && js.failed {
			// The request will not load from the offloaded cache again.
			st.loadFailed = true
		}
		transfers = append(transfers, Transfer{Keys: js.keys, Access: st.access, Store: js.store, Success: !js.failed})
		if !js.store {
			s.loading.del(js.keys)
		}
		if len(s.pendingOf) > 0 {
			s.unwatch(j, js.fenced)
			if st.req.IsFinished() {
				s.unwatch(j, js.deferred)
			}
		}
		delete(s.jobs, j)
		delete(st.jobs, j)
		if st.signaled && len(st.jobs) == 0 {
			doneReqs = append(doneReqs, js.req)
		}
	}
	s.managerPending = s.manager.OnStepEnd(transfers)
	for _, id := range doneReqs {
		delete(s.reqs, id)
	}
}

// AfterOutput is update_connector_output (scheduler.py:1731-1874@3b3ffc97): the worker metadata is
// the jobs the workers completed this step ([]Completion, in job-id order; none when it is not one).
func (s *Scheduler) AfterOutput(o sched.TransferOutcome) {
	done, _ := o.WorkerMeta.([]Completion)
	s.Completed(done)
}

func (s *Scheduler) pendingOfJob(j int) int {
	if js := s.jobs[j]; js != nil {
		return js.pending
	}
	return 0
}

// Workers is num_workers.
func (s *Scheduler) Workers() int { return s.cfg.Workers }

// Jobs lists the jobs in flight (_jobs), by id.
func (s *Scheduler) Jobs() []int {
	out := make([]int, 0, len(s.jobs))
	for j := range s.jobs {
		out = append(out, j)
	}
	sort.Ints(out)
	return out
}

// LoadReq is the request a job loads for, and whether it is a load.
func (s *Scheduler) LoadReq(j int) (string, bool) {
	js := s.jobs[j]
	if js == nil || js.store {
		return "", false
	}
	return js.req, true
}

// CPUChunk is one chunk of the CPU tier: its key's hash prefix and group, its chunk id and its
// reference count (-1 while its store is in flight).
type CPUChunk struct {
	Key    Key
	ID     int
	RefCnt int
}

// ExternalHitSources is get_external_cache_hit_sources (scheduler.py:1220-1280@3b3ffc97): the
// request's accepted external hit of external tokens, split by the CacheHitSource of the tier
// each loaded key came from (the sources commit_hits returned, load_sources). Where keys overlap, the tier farthest from the
// accelerator counts; tokens no loaded key covers are EXTERNAL_UNSPECIFIED. Keys are CacheHitSource
// member names.
func (s *Scheduler) ExternalHitSources(r *sched.Request, external int) map[string]int {
	out := map[string]int{}
	if external == 0 {
		return out
	}
	st := s.reqs[r.ID]
	start := st.localHit
	end := start + external
	type edge struct {
		at, delta int
		src       string
	}
	edges := []edge{{end, 0, unspecifiedSource}}
	for _, lr := range st.loadRanges {
		lo, hi := max(start, lr.lo), min(end, lr.hi)
		if lo >= hi {
			continue
		}
		src, ok := st.loadSources[lr.key]
		if !ok {
			src = unspecifiedSource
		}
		edges = append(edges, edge{lo, 1, src}, edge{hi, -1, src})
	}
	// The sweep below reads the active sources only at the first edge of a new position, before
	// that position's edges are applied, and their sum there does not depend on their order, so
	// the edges need ordering by position alone.
	slices.SortFunc(edges, func(a, b edge) int { return cmp.Compare(a.at, b.at) })
	active := map[string]int{}
	pos := start
	for _, e := range edges {
		if e.at > pos {
			tier, rank := unspecifiedSource, -1
			for src, n := range active {
				if n > 0 && sourceRank(src) > rank {
					tier, rank = src, sourceRank(src)
				}
			}
			out[tier] += e.at - pos
		}
		active[e.src] += e.delta
		pos = e.at
	}
	return out
}

// unspecifiedSource is CacheHitSource.EXTERNAL_UNSPECIFIED.
const unspecifiedSource = "EXTERNAL_UNSPECIFIED"

// sourceRank is a CacheHitSource's order (vllm/v1/metrics/cache_hit_source.py:10-32@3b3ffc97),
// by member name, accelerator first; outermost is the highest. A source the enum does not name
// ranks with EXTERNAL_UNSPECIFIED.
func sourceRank(src string) int {
	switch src {
	case "DEVICE":
		return 0
	case "HOST":
		return 1
	case "P2P":
		return 2
	case "DISK":
		return 3
	}
	return 4
}

// CPU is the CPU tier, least recent first, with its free and evictable chunk counts.
func (s *Scheduler) CPU() (chunks []CPUChunk, free, evictable int) {
	for _, k := range s.cpu.pol.inRankOrder() {
		c := s.cpu.pol.get(k)
		chunks = append(chunks, CPUChunk{Key: k, ID: c.id, RefCnt: c.refCnt})
	}
	return chunks, s.cpu.numFree(), s.cpu.numEvictable
}

// Group returns the key's group.
func (k Key) Group() int { return k.group() }

// HashPrefix is the key's hash, its first 8 bytes.
func (k Key) HashPrefix() []byte { return []byte(k)[:min(8, len(k)-4)] }

var _ sched.Connector = (*Scheduler)(nil)
var _ sched.SupportsHMA = (*Scheduler)(nil)
var _ sched.MetaBuilder = (*Scheduler)(nil)
var _ sched.PushWork = (*Scheduler)(nil)
var _ sched.Deferrer = (*Scheduler)(nil)

func cdiv(a, b int) int { return (a + b - 1) / b }

func mod(a, b int) int { return ((a % b) + b) % b }

// buildBoundaryStores is _build_aligned_boundary_store_jobs (store_triggers/on_handoff.py:73-134@3b3ffc97,
// reached through build_store_jobs, store_triggers/on_handoff.py:59-71@3b3ffc97): each Mamba boundary state the KV cache manager
// handed off at a chunk boundary the request may offload is offered to the manager as one chunk and
// stored from its exact block. The partial-tail jobs that follow in vLLM are not modelled (New).
func (s *Scheduler) buildBoundaryStores(step sched.StepOutput) []Job {
	var out []Job
	byKV := map[int]int{}
	for i, kvg := range s.cfg.KVGroups {
		byKV[kvg] = i
	}
	for _, br := range step.BoundaryStates {
		st := s.reqs[br.Req]
		if st == nil {
			continue
		}
		r := st.req
		maxBoundary := s.offloadable(r, r.NumTokens())
		for _, e := range br.Entries {
			gi, ok := e.Group, true
			if s.cfg.KVGroups != nil {
				gi, ok = byKV[e.Group]
			}
			if !ok || gi >= len(s.groups) {
				continue
			}
			g := s.groups[gi]
			if e.Block == 0 || e.Boundary > maxBoundary || e.Boundary%g.tokensPerChunk != 0 {
				continue
			}
			key := makeKey(r.BlockHashes()[e.Boundary/s.cfg.TokensPerHash-1], gi)
			st.access.a.positions[key] = e.Boundary
			so, ok := s.manager.PrepareStore([]Key{key}, st.access)
			stored, chunkIDs := so.Stored, so.ChunkIDs
			if !ok || len(stored) == 0 {
				continue
			}
			job := Job{Req: br.Req, Store: true, CPU: chunkIDs, GPU: []int{e.Block}}
			job.GroupSizes = make([]int, len(s.groups))
			job.BlockIndices = make([]int, len(s.groups))
			job.GroupSizes[gi] = 1
			job.BlockIndices[gi] = e.Boundary/g.BlockSize - 1
			job.ID = s.newJob()
			st.jobs[job.ID] = true
			s.watch(e.Block, job.ID)
			s.jobs[job.ID] = &jobStatus{req: br.Req, pending: s.cfg.Workers, keys: stored, store: true, fenced: []int{e.Block}}
			out = append(out, job)
		}
	}
	return out
}

// OffloadGroups are the offloaded KV cache groups as the CPU tier's config_info reads them
// (OffloadingConfig.groups, vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py:147-160@3b3ffc97):
// each group's tokens a block and its sliding_window_size_in_chunks (get_sliding_window_size_in_chunks,
// :46-70@3b3ffc97), nil for a full-attention group. New computed the window the same way.
func (s *Scheduler) OffloadGroups() []OffloadGroup {
	out := make([]OffloadGroup, len(s.groups))
	for i, g := range s.groups {
		out[i].TokensPerBlock = g.BlockSize
		if g.sliding() {
			w := g.windowChunks
			out[i].WindowChunks = &w
		}
	}
	return out
}
