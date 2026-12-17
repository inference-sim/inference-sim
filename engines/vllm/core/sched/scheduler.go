// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/sched/scheduler.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/v1/core/sched/request_queue.py, vllm/v1/core/sched/utils.py (check_stop) and
// vllm/v1/core/sched/async_scheduler.py (AsyncScheduler). SWA bounded replay:
// sched/scheduler.py:350-365, 1302-1321, 1368-1406, 1560-1563, 3971-3989@3b3ffc97.

// Package sched is vLLM's v1 Scheduler: schedule() and update_from_output() for a
// full-attention model, with chunked prefill, the long-prefill cap, FCFS and priority
// policies, recompute preemption, prefix caching, speculative decoding (acceptance supplied)
// and the max_loras batch limit, and the AsyncScheduler's output placeholders and
// pipeline-parallel decode spacing (Config.Async). Connectors are separate; the batch queue
// that keeps several batches in flight is core/engine's.
package sched

import (
	"fmt"
	"sort"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
)

// Policy is SchedulerConfig.policy (vllm/config/scheduler.py:20,200@3b3ffc97).
type Policy string

const (
	FCFS     Policy = "fcfs"
	Priority Policy = "priority"
)

// Config is the scheduler's slice of vLLM's configuration.
type Config struct {
	// RetentionInterval is prefix_cache_retention_interval for a model with Mamba groups: nil is
	// dense retention (CacheConfig's dataclass default), 0 vLLM's engine default.
	RetentionInterval *int
	// PrefixMatchUnit is cache_config.prefix_match_unit, the hash block size when set (0 unset).
	PrefixMatchUnit     int
	MaxNumSeqs          int // max_num_seqs
	MaxNumActiveSeqs    int // max_num_active_seqs; 0 = MaxNumSeqs
	MaxNumBatchedTokens int // max_num_batched_tokens
	// MaxNumScheduledTokens is max_num_scheduled_tokens; 0 = MaxNumBatchedTokens.
	MaxNumScheduledTokens     int
	LongPrefillTokenThreshold int  // long_prefill_token_threshold
	LongPrefillAdaptive       bool // long_prefill_token_threshold_adaptive
	EnableChunkedPrefill      bool
	Policy                    Policy
	MaxModelLen               int
	BlockSize                 int
	NumBlocks                 int // the fixed KV capacity
	EnablePrefixCaching       bool
	// KVTransfer is whether the engine has a kv_transfer_config, a KV connector or offload that
	// SetConnector will install. With one the block hashes cover the drafter's lookahead even with
	// prefix caching off (num_hash_lookahead_tokens, vllm/config/vllm.py:757-766@3b3ffc97), which is
	// why it is known at construction: the hashes are fixed before the first request.
	KVTransfer bool
	Watermark  float64
	// ReserveFullSequence is scheduler_reserve_full_isl (vllm/config/scheduler.py:231@3b3ffc97,
	// default true): admit a new request only if its whole sequence fits.
	ReserveFullSequence bool
	// Spec is speculative decoding; its zero value is off. ResolveSpec derives it.
	Spec Spec
	// MaxLoRAs is LoRAConfig.max_loras (vllm/config/lora.py:42@3b3ffc97); 0 = LoRA off.
	MaxLoRAs int
	// KVEvents is kv_events_config.enable_kv_cache_events (vllm/config/kv_events.py:65@3b3ffc97):
	// the KV cache records BlockStored and BlockRemoved events, taken each step by
	// TakeKVEvents.
	KVEvents bool
	// KVGroups are a hybrid model's KV cache groups (full attention, sliding windows); none
	// means one full-attention group.
	KVGroups []kv.Group
	// DraftPoolBlocks is the drafter's private block pool under --draft-kv-pool (build pr-72024):
	// private_pool_num_blocks[DRAFT_KV_POOL_ID], kv.DraftPool.NumBlocks, for the KVGroups of
	// PoolID kv.DraftPoolID (kv.PlaceDraftPool). Zero is none.
	DraftPoolBlocks int
	// DCP is decode_context_parallel_size (vllm/config/parallel.py:553-557@3b3ffc97): the ranks that
	// shard a full-attention group's token positions. Above 1 each such group's block spans
	// BlockSize x DCP tokens, and the scheduler and hash block sizes follow (kv.Options.DCP). 0 and
	// 1 are off.
	DCP int
	// MaxConcurrentBatches is max_concurrent_batches (vllm/config/vllm.py:659-666@3b3ffc97);
	// 0 means 1, this scheduler's synchronous case.
	MaxConcurrentBatches int
	// Async selects vLLM's AsyncScheduler (vllm/v1/core/sched/async_scheduler.py:10@3b3ffc97), which
	// scheduler_config.async_scheduling picks (vllm/config/scheduler.py:328-336@3b3ffc97): a request
	// scheduled to the end of its known tokens counts the token it will sample as an output
	// placeholder, so the next step can schedule it again before that token returns.
	Async bool
	// DecodeStagger is the AsyncScheduler's decode_stagger, pipeline_parallel_size
	// (async_scheduler.py:13-16@3b3ffc97): a request's next decode waits that many steps
	// (next_decode_eligible_step, async_scheduler.py:53-55@3b3ffc97). The pin has only the V2
	// model runner (vLLM commit aac1b2a4f3), whose rules this scheduler runs.
	DecodeStagger int
	// SkipIdleSteps is skip_idle_steps (scheduler.py:420-426@3b3ffc97): pipeline_parallel_size > 1
	// with data_parallel_size 1 (DP's busy loop runs a dummy batch on idle steps). An empty step no
	// request needs then blocks ShouldSchedule until a step with tokens, that step's output or a new
	// request (249e652909).
	SkipIdleSteps bool
	// PipelineParallelSize is pipeline_parallel_size; 0 means 1.
	PipelineParallelSize int
	// PPMicrobatchMinTokens is pp_microbatch_min_tokens (vllm/config/scheduler.py:118-121@3b3ffc97,
	// default 4096; 0 disables): with PP the floor of a step's prefill microbatch (ppMicrobatchCap).
	PPMicrobatchMinTokens int
}

// Status is RequestStatus (vllm/v1/request.py:429@3b3ffc97).
type Status int

const (
	Waiting Status = iota
	Running
	Preempted
	// WaitingForRemoteKVs is a request whose prompt KV a connector is loading
	// asynchronously (vllm/v1/request.py:434@3b3ffc97).
	WaitingForRemoteKVs
	FinishedStopped
	FinishedLength
	FinishedAborted
	// FinishedError is a request the engine failed, such as a KV load under
	// kv_load_failure_policy "fail".
	FinishedError
)

// Request is vLLM's Request (vllm/v1/request.py:63@3b3ffc97) for a token-only prompt.
type Request struct {
	ID          string
	Priority    int
	ArrivalTime float64
	Prompt      []int64
	// MaxTokens is sampling_params.max_tokens.
	MaxTokens int
	// EOS is the token that stops the request (sampling_params.eos_token_id).
	EOS  int64
	Keys kv.BlockKeys
	// LoRA is the adapter's lora_int_id, 0 for the base model.
	LoRA int
	// LoRAName is the adapter's lora_name, reported in KV events.
	LoRAName string

	Status         Status
	Output         []int64
	NumComputed    int
	NumPreemptions int
	IsPrefillChunk bool
	// SpecTokens are spec_token_ids: the drafts proposed for the next step.
	SpecTokens []int64
	// Transfer is the request's KV-transfer parameters, which a connector reads and updates
	// (Request.kv_transfer_params); nil for a request no connector moves.
	Transfer    *TransferParams
	fetchStage  FetchStage
	hashes      []kv.BlockHash
	root        kv.BlockHash // the chain's NONE_HASH under Keys.Seed, set with the first hash
	numInFlight int
	// prefillProbe is the waiting-prefill estimator's memo of this request's prefix-cache probe.
	prefillProbe prefillProbe
	// sharedPrefixBoundary is request.shared_prefix_boundary (vllm/v1/request.py:223@3b3ffc97):
	// where a Mamba group's cached prefix stops short of another group's, set by the prefix
	// lookup of a fresh admission and read by the aligned split.
	sharedPrefixBoundary int
	seq                  int // FIFO tie-break within a priority queue
	// Placeholders is num_output_placeholders: tokens scheduled to be sampled whose output
	// has not returned yet (async scheduling only).
	Placeholders int
	// placeholderSteps is num_output_placeholder_steps (vllm/v1/request.py:176@3b3ffc97): the
	// in-flight steps that added placeholders.
	placeholderSteps int
	// gone is set when the scheduler drops the request from its table (freeBlocks).
	gone bool
	// numStale is num_stale_output_tokens: the in-flight tokens a preemption made stale,
	// whose outputs still return but must not move the reset counters (sched/scheduler.py:1982-1993@3b3ffc97).
	numStale int
	// nextDecodeStep is next_decode_eligible_step.
	nextDecodeStep int
	// lastSchedSeq is last_sched_seq: the step sequence that last scheduled the request, kept
	// with defer_block_free (sched/scheduler.py:2019-2021@3b3ffc97).
	lastSchedSeq int
	// dropStale is drop_stale_output: the in-flight output a preemption made stale is dropped
	// rather than delivered (sched/scheduler.py:1989-1991@3b3ffc97), as a connector requiring KV delivery asks.
	dropStale bool
	// ReplayStart is replay_start (vllm/v1/request.py:226@3b3ffc97): where a bounded-replay
	// prefix hit's recomputed window begins, 0 when nothing is replayed (markPrefixReplay).
	ReplayStart int
}

// Live reports whether the scheduler still holds the request: it has not been freed by a finish or
// an abort, which is when Scheduler.Request stops returning it.
func (r *Request) Live() bool { return !r.gone }

// NumTokens is len(all_token_ids): prompt plus output.
func (r *Request) NumTokens() int { return len(r.Prompt) + len(r.Output) }

// numTokensWithSpec is num_tokens_with_spec (vllm/v1/request.py:343-345@3b3ffc97).
func (r *Request) numTokensWithSpec() int { return r.NumTokens() + len(r.SpecTokens) }

// updateHashes appends the hashes of newly full blocks (update_block_hashes), with each
// block's extra keys from kv.BlockKeys.ExtraFor, as kv.BlockHashes keys them. It reads only
// the new blocks' tokens, so a decode step costs one block, not the whole context.
//
// With lookahead L > 0 (num_hash_lookahead_tokens, vllm/config/vllm.py:757-766@3b3ffc97) a
// block's hash also covers the L tokens after it, so it is emitted only once they exist
// (get_request_block_hasher, vllm/v1/core/kv_cache_utils.py:1013-1099@3b3ffc97).
func (r *Request) updateHashes(blockSize, lookahead int) {
	for (len(r.hashes)+1)*blockSize <= r.NumTokens()-lookahead {
		i := len(r.hashes)
		var parent kv.BlockHash
		if i > 0 {
			parent = r.hashes[i-1]
		}
		if r.root == nil {
			r.root = kv.NoneHashFor(r.Keys.Seed)
		}
		end := (i + 1) * blockSize
		if lookahead > 0 {
			r.hashes = append(r.hashes, kv.HashBlockLookahead(r.root, parent, r.tokenRange(i*blockSize, end),
				r.Keys.ExtraFor(i), r.tokenRange(end, end+lookahead)))
			continue
		}
		r.hashes = append(r.hashes, kv.HashBlockUnder(r.root, parent, r.tokenRange(i*blockSize, end), r.Keys.ExtraFor(i)))
	}
}

// tokenRange is all_token_ids[from:to] without copying the whole sequence: the prompt's
// slice when the range lies in it, else a copy of just the range.
func (r *Request) tokenRange(from, to int) []int64 {
	if to <= len(r.Prompt) {
		return r.Prompt[from:to]
	}
	if from >= len(r.Prompt) {
		return r.Output[from-len(r.Prompt) : to-len(r.Prompt)]
	}
	return append(append(make([]int64, 0, to-from), r.Prompt[from:]...), r.Output[:to-len(r.Prompt)]...)
}

// Output is SchedulerOutput's decision fields.
type Output struct {
	// Scheduled is num_scheduled_tokens.
	Scheduled map[string]int
	// Order lists the scheduled requests: running ones in running order, then new ones.
	Order []string
	// Reqs are the requests of Order, aligned with it, so that a reader of the step does not look
	// each up by ID. A request that finishes or is aborted before the step completes is no longer
	// Live.
	Reqs []*Request
	// Preempted is preempted_req_ids, in preemption order.
	Preempted []string
	// NewIDs are requests admitted from the waiting queue this step.
	NewIDs []string
	// PrefixHit is the locally cached tokens of each request whose admission took a prefix
	// lookup this step: a request admitted to run, and one parked on an asynchronous KV load
	// (WAITING_FOR_REMOTE_KVS), which is admitted to the KV cache at this step and runs in a
	// later one (scheduler.py:1336-1343, 1636-1670@3b3ffc97). Only the first is in NewIDs.
	PrefixHit map[string]int
	// PrefixExternal is num_external_computed_tokens of each such request: the tokens the KV
	// connector supplies beyond the local hit (scheduler.py:1336-1342@3b3ffc97). It is set, even
	// at zero, for every request in PrefixHit when a KV connector is configured, and nil
	// without one.
	PrefixExternal map[string]int
	// SpecDecode is scheduled_spec_decode_tokens: the drafts each request verifies this step
	// (-1 for first-decode padding).
	SpecDecode map[string][]int64
	// KVConnectorMetadata is kv_connector_metadata: what a MetaBuilder connector's
	// build_connector_meta returned for the step (sched/scheduler.py:1898-1901@3b3ffc97), nil otherwise.
	KVConnectorMetadata any
	// SkipDrafts is skip_drafts (vllm/v1/core/sched/output.py:357@3b3ffc97): no request this
	// step schedules can use the drafts proposed after it, so the V2 model runner proposes none
	// (K=0, vllm/v1/worker/gpu/model_runner.py:2250-2268@3b3ffc97), on every DP rank only when
	// all ranks allow it (vllm/v1/worker/gpu/dp_utils.py:76,106-107@3b3ffc97). It is set only for a drafter
	// with its own forward pass (num_lookahead_tokens > 0) on the V2 runner. The engine states it
	// on its batch (engine.Batch.SkipDrafts), a DPGroup ANDed across its ranks, and the cost model
	// prices the step without the passes that propose.
	SkipDrafts bool
	// Step is schedule()'s current_step for this output: the output's identity, which
	// update_from_output compares with the idle step (scheduler.py:2541-2545@3b3ffc97).
	Step int
}

// Finished is one request update_from_output finished.
type Finished struct {
	ID     string
	Status Status
	Output int
}

// Scheduler is vLLM's Scheduler.
type Scheduler struct {
	// reuse is the hashes of recently finished requests, for a new request to start its chain from (hash_reuse.go).
	reuse prefixReuse

	cfg Config
	// hashLookahead is num_hash_lookahead_tokens: the tokens after each block its hash covers.
	hashLookahead int
	KV            *kv.Manager
	// mamba is the aligned split's state (scheduler.py:461-499@3b3ffc97).
	mamba    *MambaSplit
	requests map[string]*Request
	running  []*Request
	waiting  queue
	// holding is kv_holding_waiting: waiting requests that hold KV blocks, always drained
	// before waiting (sched/scheduler.py:261-265, 1139-1143@3b3ffc97).
	holding queue
	seq     int
	// The KV connector and its state (sched/scheduler.py:184-224, 292-294, 526-541@3b3ffc97); connector is
	// nil without one.
	connector   Connector
	conf        ConnectorConfig
	recvDone    map[string]bool // finished_recving_kv_req_ids
	recvFailed  map[string]bool // failed_recving_kv_req_ids
	fetchCounts [4]int          // _kv_fetch_counts, indexed by FetchStage
	// inflight is _inflight_prefills: requests still prefilling, chunks and asynchronous
	// loads, whose remaining blocks an asynchronous load must leave free.
	inflight map[*Request]bool
	// currentStep is schedule()'s current_step (sched/scheduler.py:430, 745@3b3ffc97).
	currentStep int
	// ppCap is pp_microbatch_cap (scheduler.py:466-468@3b3ffc97), nil when off.
	ppCap *ppMicrobatchCap
	// idleStep is _idle_step (scheduler.py:426@3b3ffc97): the Step of the in-flight empty output
	// no request needs, 0 for none; it blocks ShouldSchedule.
	idleStep int
	// finishedPending is finished_req_ids: requests finished since the last schedule(),
	// which keep has_requests() true until schedule() hands them to the runner
	// (sched/interface.py:205-208@3b3ffc97; sched/scheduler.py:2037-2040, 3627-3629@3b3ffc97).
	finishedPending int
	// deferred is deferred_waiting: requests skipped in a waiting pass (sched/scheduler.py:271@3b3ffc97,
	// sched/scheduler.py:1114@3b3ffc97, sched/scheduler.py:1673@3b3ffc97).
	deferred map[string]bool
	// capacityBound is prefill_capacity_bound (sched/scheduler.py:434, 1750-1754@3b3ffc97).
	capacityBound bool
	// deferBlockFree is defer_block_free: a KV consumer, or a connector that states
	// has_unordered_loads, with more than one batch in flight defers freeing a request's blocks
	// while a step that may write them is in flight, since a load may refill them unordered
	// against that write (sched/scheduler.py:208-216@3b3ffc97). schedSeq and processedSeq are
	// sched_step_seq and processed_step_seq, the non-empty steps scheduled and processed
	// (sched/scheduler.py:501-507@3b3ffc97), and deferredFrees the blocks waiting for their fence.
	deferBlockFree         bool
	schedSeq, processedSeq int
	deferredFrees          []deferredFree
	// requiresKVDelivery is requires_kv_delivery (sched/scheduler.py:190-192, 224@3b3ffc97): a preempted request's
	// in-flight output is dropped, not delivered (_preempt_request's drop_stale_output, sched/scheduler.py:1013@3b3ffc97).
	requiresKVDelivery bool
	// tableLens and finishedIDs are what a MetaBuilder connector's step output is built from
	// (connector_offload.go): each running request's block table lengths before the step's
	// allocation, and finished_req_ids.
	tableLens   map[string][]int
	finishedIDs []string
}

// New builds a scheduler.
func New(cfg Config) (*Scheduler, error) {
	if cfg.MaxNumSeqs < 1 || cfg.MaxNumBatchedTokens < 1 || cfg.BlockSize < 1 || cfg.NumBlocks < 2 || cfg.MaxModelLen < 1 {
		return nil, fmt.Errorf("sched: invalid config %+v", cfg)
	}
	if cfg.Policy == "" {
		cfg.Policy = FCFS
	}
	if cfg.Policy != FCFS && cfg.Policy != Priority {
		return nil, fmt.Errorf("sched: unknown policy %q; vLLM accepts fcfs and priority", cfg.Policy)
	}
	if cfg.DraftPoolBlocks > 0 && cfg.KVTransfer {
		// A KV connector's loads reserve blocks per pool (scheduler.py:1532-1547@6cec31a2) and free
		// blocks of either pool; BLIS's connectors free into the shared pool only.
		return nil, fmt.Errorf("sched: --draft-kv-pool beside a KV connector or offload is not modelled: " +
			"build pr-72024 reserves an asynchronous load's blocks per device pool (vllm/v1/core/sched/scheduler.py:1532-1547@6cec31a2)")
	}
	// KVCacheCoordinator.__init__ refuses a positive retention interval beside a Mamba group
	// (_validate_prefix_cache_retention_interval, kv_cache_coordinator.py:29-46@3b3ffc97).
	if err := kv.CheckRetention(cfg.KVGroups, cfg.RetentionInterval); err != nil {
		return nil, err
	}
	// VllmConfig._set_max_num_scheduled_tokens (vllm/config/vllm.py:2556-2585@3b3ffc97) refuses a
	// budget no larger than num_lookahead_tokens, which is at least every method's draft slots
	// and covers the DFlash/DSpark draft pass's query rows.
	if cfg.Spec.NumTokens > 0 && cfg.MaxNumBatchedTokens <= cfg.Spec.Lookahead {
		return nil, fmt.Errorf("sched: max_num_batched_tokens %d leaves no room beside %d lookahead tokens "+
			"(vllm/config/vllm.py:2557-2563@3b3ffc97)", cfg.MaxNumBatchedTokens, cfg.Spec.Lookahead)
	}
	// Then DFlash and DSpark lower max_num_active_seqs to the requests whose draft pass fits in
	// max_num_batched_tokens, num_lookahead_tokens query rows each (max_num_draft_seqs, :2565-2585@3b3ffc97).
	if cfg.Spec.DraftQueryPass && cfg.Spec.Lookahead > 0 {
		active := cfg.MaxNumActiveSeqs
		if active == 0 {
			active = cfg.MaxNumSeqs
		}
		if d := cfg.MaxNumBatchedTokens / cfg.Spec.Lookahead; d < active {
			cfg.MaxNumActiveSeqs = d
		}
	}
	wm := int(cfg.Watermark * float64(cfg.NumBlocks))
	// num_hash_lookahead_tokens (VllmConfig._resolve_num_hash_lookahead_tokens,
	// vllm/config/vllm.py:757-766@3b3ffc97): each block's hash covers the drafter's lookahead
	// tokens after it when prefix caching is on or a KV connector is configured. Every connector
	// BLIS models takes lookahead block hashes (KVConnectorBase_V1.supports_lookahead_block_hashes,
	// kv_connector/v1/base.py:209-215@3b3ffc97; 75be138428). vLLM has no EAGLE block drop (7fb48d1567).
	lookahead := 0
	if cfg.EnablePrefixCaching || cfg.KVTransfer {
		lookahead = cfg.Spec.HashLookahead
	}
	s := &Scheduler{
		cfg: cfg, hashLookahead: lookahead,
		KV: kv.NewManagerWith(cfg.NumBlocks, cfg.BlockSize, cfg.MaxModelLen, cfg.EnablePrefixCaching, wm,
			kv.Options{RetentionInterval: cfg.RetentionInterval, PrefixMatchUnit: cfg.PrefixMatchUnit, PrefillLookahead: cfg.Spec.PrefillLookahead, HashLookahead: lookahead,
				Groups: cfg.KVGroups, DCP: cfg.DCP, MaxInFlightTokens: max(cfg.MaxConcurrentBatches, 1) * cfg.MaxNumBatchedTokens,
				DraftPoolBlocks: cfg.DraftPoolBlocks, DraftWatermark: int(cfg.Watermark * float64(cfg.DraftPoolBlocks))}),
		requests: map[string]*Request{},
		waiting:  queue{priority: cfg.Policy == Priority},
		holding:  queue{priority: cfg.Policy == Priority},
		deferred: map[string]bool{},
		recvDone: map[string]bool{}, recvFailed: map[string]bool{}, inflight: map[*Request]bool{},
	}
	s.mamba = NewMambaSplit(MambaSplitConfig{Groups: cfg.KVGroups, EnablePrefixCaching: cfg.EnablePrefixCaching,
		BlockSize: cfg.BlockSize, HashBlockSize: s.KV.HashBlockSize(), MaxNumScheduledTokens: s.maxScheduled(),
		LongPrefillTokenThreshold: cfg.LongPrefillTokenThreshold, HashLookahead: lookahead,
		PartialHashHits: s.KV.EnablePartialHashHits()})
	s.ppCap = newPPMicrobatchCap(cfg, s.mamba.Needed())
	if cfg.KVEvents {
		s.KV.EnableEvents()
	}
	return s, nil
}

// EnableKVEvents turns KV cache events on after construction, as Config.KVEvents does at it: a
// simulator switches them on when a router consumes them.
func (s *Scheduler) EnableKVEvents() {
	s.cfg.KVEvents = true
	s.KV.EnableEvents()
}

// TakeKVEvents returns the KV cache events of the last step, in the order vLLM queues them
// (kv_cache_manager.take_events, scheduler.py:2962@3b3ffc97).
func (s *Scheduler) TakeKVEvents() []kv.Event { return s.KV.Pool.TakeEvents() }

// HashLookahead is num_hash_lookahead_tokens: the tokens after each block its hash covers.
func (s *Scheduler) HashLookahead() int { return s.hashLookahead }

// Add is add_request.
func (s *Scheduler) Add(r *Request) error {
	s.idleStep = 0 // add_request (scheduler.py:3367@3b3ffc97)
	if _, dup := s.requests[r.ID]; dup {
		return fmt.Errorf("sched: request %s added twice", r.ID)
	}
	r.Status = Waiting
	s.seq++
	r.seq = s.seq
	s.reuse.seed(r, s.KV.HashBlockSize(), s.hashLookahead)
	r.updateHashes(s.KV.HashBlockSize(), s.hashLookahead)
	// The connector's on_new_request runs before the request is queued and recorded ("Before
	// enqueueing: may_load_async can use what this records", sched/scheduler.py:3384-3388@3b3ffc97).
	if s.connector != nil {
		s.connector.OnNewRequest(r)
	}
	// A new request holds no blocks, so _enqueue_waiting_request queues it in waiting (async_kv_waiting,
	// with max_num_inflight_kv_loads or max_async_kv_loads_per_step, is not modelled) (sched/scheduler.py:3080-3095, 3387@3b3ffc97).
	s.waiting.add(r)
	s.requests[r.ID] = r
	if s.connector != nil {
		// A P/D request counts from arrival: connector matching is skipped while all run
		// slots are taken (sched/scheduler.py:3393-3398@3b3ffc97).
		if r.Transfer != nil && r.Transfer.DoRemotePrefill {
			s.setFetchStage(r, FetchWaitingToStart)
		}
	}
	return nil
}

// SetConnector installs a KV connector (KVConnectorFactory.create_connector,
// sched/scheduler.py:185-202@3b3ffc97). Call before any request is added. A connector is modelled beside
// what its Capabilities (ConnectorCapabilities) state it is diff-tested beside; one that states
// none is modelled for one full-attention KV cache group, synchronous scheduling and no
// drafter. The rest is refused, citing connectorCapabilityIssue or connectorGroupIssue
// (docs/feature-matrix.md, "KV connectors and offload").
func (s *Scheduler) SetConnector(c Connector, conf ConnectorConfig) error {
	if !s.cfg.KVTransfer && s.cfg.Spec.HashLookahead > 0 {
		// The block hashes were fixed for an engine with no kv_transfer_config; with one they cover
		// the drafter's lookahead even with prefix caching off (vllm/config/vllm.py:757-766@3b3ffc97).
		return fmt.Errorf("sched: a KV connector on a scheduler built for no kv_transfer_config; set Config.KVTransfer")
	}
	var caps Capabilities
	if cc, ok := c.(ConnectorCapabilities); ok {
		caps = cc.ConnectorModels()
	}
	if n := s.KV.NumGroups(); n > 1 {
		if _, hma := c.(SupportsHMA); !hma || !caps.HybridGroups {
			// vLLM turns the hybrid manager off for a connector that is not SupportsHMA
			// (vllm/config/vllm.py:2452-2474@3b3ffc97) and asserts one group (sched/scheduler.py:3892-3897@3b3ffc97).
			return fmt.Errorf("sched: a KV connector with %d KV cache groups is not modelled for this connector (%s)",
				n, connectorCapabilityIssue)
		}
	}
	for g := 0; g < s.KV.NumGroups(); g++ {
		spec := s.KV.GroupSpec(g)
		mamba := spec.Kind == kv.Mamba
		packed := !mamba && (spec.Kind == kv.SlidingWindowMLA || spec.Kind == kv.CircularBuffer || spec.BlockSize != 0)
		if (spec.Kind != kv.FullAttention && spec.Kind != kv.SlidingWindow && !packed && !mamba) ||
			(packed && !caps.PackedGroups) || (mamba && !caps.MambaGroups) {
			// A connector not diff-tested beside a bounded-replay window, a ring or a group of its own
			// block size reaches code its oracle has not run: the replay window a load restores
			// (_load_restores_replay_window, sched/scheduler.py:3962-3969@3b3ffc97) and the per-group transfer
			// clipping; a Mamba group reaches the state-block clip and the external allocation.
			return fmt.Errorf("sched: a KV connector beside KV cache group %d (%+v) is not modelled for this connector: "+
				"only full attention and sliding windows at the engine's block size are (%s)", g, spec, connectorGroupIssue)
		}
		if packed || mamba {
			if _, ok := c.(GroupLoader); !ok {
				return fmt.Errorf("sched: a KV connector beside KV cache group %d (%+v) must state the groups its load "+
					"restores (get_loaded_kv_cache_group_ids)", g, spec)
			}
		}
	}
	switch {
	case (s.cfg.Async || s.cfg.MaxConcurrentBatches > 1) && !caps.ConcurrentBatches:
		// defer_block_free and requires_kv_delivery (sched/scheduler.py:208-224@3b3ffc97) apply there.
		return fmt.Errorf("sched: a KV connector with async scheduling or concurrent batches is not modelled "+
			"for this connector (%s)", connectorCapabilityIssue)
	case s.cfg.Spec.NumTokens > 0 && !caps.Drafters:
		return fmt.Errorf("sched: a KV connector with speculative decoding is not modelled for this connector (%s)",
			connectorCapabilityIssue)
	}
	s.connector, s.conf = c, conf
	if b, ok := c.(BoundaryStateReader); ok && b.ReadsBoundaryStates() {
		s.KV.OfferBoundaryStates()
	}
	// defer_block_free and requires_kv_delivery (vllm/v1/core/sched/scheduler.py:208-224@3b3ffc97):
	// with several batches in flight a connector that receives KV, or loads it unordered, defers
	// freeing blocks (has_unordered_loads, vLLM commit eebc0751f7, vLLM PR 69905).
	unordered := false
	if u, ok := c.(UnorderedLoads); ok {
		unordered = u.HasUnorderedLoads()
	}
	s.deferBlockFree = max(s.cfg.MaxConcurrentBatches, 1) > 1 && (conf.Consumer || unordered)
	s.requiresKVDelivery = conf.Producer
	if d, ok := c.(KVDelivery); ok {
		s.requiresKVDelivery = d.RequiresKVDelivery()
	}
	return nil
}

// The issues SetConnector's refusals cite. connectorGroupIssue covers a connector beside a KV
// cache group other than full attention or a sliding window at the engine's block size (Mamba
// groups, bounded-replay windows, a group of its own block size). connectorCapabilityIssue
// covers a connector that does not state a capability (hybrid groups, concurrent batches,
// drafters): both modelled connectors state all three, so it applies to a connector not yet
// ported, which the tier-4 connector work covers.
const (
	connectorGroupIssue      = "https://github.com/inference-sim/inference-sim/issues/2597"
	connectorCapabilityIssue = "https://github.com/inference-sim/inference-sim/issues/2596"
)

// Counts is get_request_counts: (running, waiting) (sched/scheduler.py:3351-3357@3b3ffc97).
func (s *Scheduler) Counts() (int, int) { return len(s.running), s.waiting.len() + s.holding.len() }

// HasUnfinished is has_unfinished_requests.
func (s *Scheduler) HasUnfinished() bool { return len(s.running)+s.waiting.len()+s.holding.len() > 0 }

// HasRequests is has_requests (sched/scheduler.py:3660-3676@3b3ffc97): unfinished requests, finished ones
// the next schedule() still has to report, or, with a connector, finished ones whose blocks
// it still holds (has_finished_requests, sched/scheduler.py:3627-3635@3b3ffc97).
func (s *Scheduler) HasRequests() bool {
	if s.HasUnfinished() || s.finishedPending > 0 {
		return true
	}
	return s.connector != nil && (len(s.requests) > len(s.running)+s.waiting.len()+s.holding.len() || s.hasPushWork())
}

// Deferred is how many waiting requests the last waiting pass skipped (deferred_waiting).
func (s *Scheduler) Deferred() int { return len(s.deferred) }

// Running returns the running requests' IDs in running order.
func (s *Scheduler) Running() []string {
	out := make([]string, len(s.running))
	for i, r := range s.running {
		out[i] = r.ID
	}
	return out
}

// Request returns a request by ID.
func (s *Scheduler) Request(id string) *Request { return s.requests[id] }

// MaxModelLen is the scheduler's max_model_len.
func (s *Scheduler) MaxModelLen() int { return s.cfg.MaxModelLen }

// MaxNumBatchedTokens is max_num_batched_tokens, read by the SimpleCPUOffloadConnector's lazy store
// to size its per-step target of available GPU blocks (_estimate_lazy_target_blocks).
func (s *Scheduler) MaxNumBatchedTokens() int { return s.cfg.MaxNumBatchedTokens }

// BlockSize is the scheduler block size, in tokens: the KV cache's block size, or with groups of
// several block sizes their LCM (resolve_kv_cache_block_sizes, vllm/v1/core/kv_cache_utils.py:
// 859-916@3b3ffc97), which vLLM's EngineCore hands the Scheduler as block_size.
func (s *Scheduler) BlockSize() int { return s.KV.BlockSize() }

// PrefixCaching reports whether prefix-cache lookups run (enable_prefix_caching).
func (s *Scheduler) PrefixCaching() bool { return s.cfg.EnablePrefixCaching }

// DefersBlockFree is defer_block_free (vllm/v1/core/sched/scheduler.py:208-216@3b3ffc97): a finished
// request's blocks return to the pool only once every step that scheduled it has been processed.
func (s *Scheduler) DefersBlockFree() bool { return s.deferBlockFree }

func (s *Scheduler) maxScheduled() int {
	if s.cfg.MaxNumScheduledTokens > 0 {
		return s.cfg.MaxNumScheduledTokens
	}
	return s.cfg.MaxNumBatchedTokens
}

func (s *Scheduler) maxActive() int {
	if s.cfg.MaxNumActiveSeqs > 0 {
		return s.cfg.MaxNumActiveSeqs
	}
	return s.cfg.MaxNumSeqs
}

// reservePrefillLookahead is _reserve_prefill_lookahead (sched/scheduler.py:723-742@3b3ffc97): never end a
// prefill chunk within the drafter's prefill lookahead of the prefill end.
func (s *Scheduler) reservePrefillLookahead(r *Request, computed, numNew int) int {
	remaining := r.NumTokens() - computed - numNew
	if la := s.cfg.Spec.PrefillLookahead; 0 < remaining && remaining < la {
		numNew -= la - remaining
	}
	return max(numNew, 0)
}

// markPrefixReplay is _mark_prefix_replay (sched/scheduler.py:3971-3989@3b3ffc97): it records where a prefix
// hit's replay starts and returns the hit tokens to recompute, the hit's last
// prefix_replay_tokens, whose sliding-window KV the worker rebuilds while their cached KV stays.
// A hit whose KV load carries the window (windowLoaded) replays nothing.
func (s *Scheduler) markPrefixReplay(r *Request, hitTokens int, windowLoaded bool) int {
	window := s.KV.PrefixReplayTokens()
	if window == 0 {
		return 0
	}
	if windowLoaded {
		r.ReplayStart = 0
		return 0
	}
	n := min(window, hitTokens)
	r.ReplayStart = hitTokens - n
	return n
}

// loadRestoresReplayWindow is _load_restores_replay_window (sched/scheduler.py:3962-3969@3b3ffc97): whether the
// connector's load for r restores every bounded-replay group, as a P/D transfer of the request's
// own blocks does and a prefix-cache store (which holds no window) does not. A connector that
// does not state the groups it loads (GroupLoader) loads the prefix-cacheable ones, which no
// bounded-replay group is (get_loaded_kv_cache_group_ids, kv_connector/v1/base.py:597-605@3b3ffc97).
func (s *Scheduler) loadRestoresReplayWindow(r *Request) bool {
	var replay []int
	all := make([]int, s.KV.NumGroups())
	for g := range all {
		all[g] = g
		if spec := s.KV.GroupSpec(g); spec.Kind == kv.SlidingWindowMLA && spec.BoundedReplay {
			replay = append(replay, g)
		}
	}
	gl, ok := s.connector.(GroupLoader)
	if len(replay) == 0 || !ok {
		return false
	}
	loaded := map[int]bool{}
	for _, g := range gl.LoadedGroups(r, all) {
		loaded[g] = true
	}
	for _, g := range replay {
		if !loaded[g] {
			return false
		}
	}
	return true
}

// Schedule is schedule() (sched/scheduler.py:744-1941@3b3ffc97) for this configuration.
func (s *Scheduler) Schedule() Output { return s.ScheduleThrottled(false) }

// ScheduleThrottled is schedule(throttle_prefills): on a step the engine core throttles (between
// prefill_schedule_interval multiples, engine.Core), every prefill (a new admission or a running
// chunk) is deferred unless the last release step was capacity-bound, while decodes still run
// (scheduler.py:799-806, 837, 1752-1755@3b3ffc97). The Scheduler keeps no cadence of its own.
func (s *Scheduler) ScheduleThrottled(throttle bool) Output {
	s.currentStep++
	// kv_cache_manager.new_step_starts (scheduler.py:798@3b3ffc97): a Mamba state cached in this
	// step is not yet filled, so no other request hits it until the next one.
	s.KV.NewStepStarts()
	// finished_req_ids are handed to the runner with this output (sched/scheduler.py:1878, 2037-2040@3b3ffc97).
	s.finishedPending = 0
	deferPrefills := false
	if throttle && !s.capacityBound {
		for _, r := range s.running {
			if !r.IsPrefillChunk {
				deferPrefills = true
				break
			}
		}
	}
	out := Output{Scheduled: make(map[string]int, len(s.running)), PrefixHit: map[string]int{}, SpecDecode: map[string][]int64{}}
	tokenBudget := s.maxScheduled()
	if s.ppCap != nil && tokenBudget > 0 {
		tokenBudget = s.ppCap.apply(s, tokenBudget) // scheduler.py:777-778@3b3ffc97
	}
	inputBudget := s.cfg.MaxNumBatchedTokens
	draftSlots := s.cfg.Spec.DraftSlots
	k := s.cfg.Spec.NumTokens
	prefillScheduled := false
	// drafts_needed (vllm/v1/core/sched/scheduler.py:787-789@3b3ffc97): whether a request this
	// step schedules can use the drafts proposed after it. It stays set if that request is
	// preempted later in the step. It starts as not can_skip_drafts: only a drafter with its own
	// forward pass, which reserves lookahead slots, skips (:367-370@3b3ffc97).
	canSkipDrafts := s.cfg.Spec.Lookahead > 0
	draftsNeeded := !canSkipDrafts

	// The long-prefill cap applies only with chunked prefill on, and is waived when one
	// request is all there is (scheduler.py:809-815, 3405-3415@3b3ffc97): with chunked prefill
	// off a prompt is scheduled whole or not at all, so the cap would only starve it.
	nr, nw := s.Counts()
	eligible := nr + nw
	threshold := 0
	if s.cfg.EnableChunkedPrefill && eligible > 1 {
		threshold = s.cfg.LongPrefillTokenThreshold
	}
	if threshold > 0 && s.cfg.LongPrefillAdaptive {
		threshold = max(threshold, inputBudget/eligible)
	}

	// Running requests (sched/scheduler.py:817-1087@3b3ffc97).
	scheduledRunning := make([]*Request, 0, len(s.running))
	var preempted []*Request
	reqIndex := 0
	for reqIndex < len(s.running) && tokenBudget > 0 {
		r := s.running[reqIndex]
		if inputBudget <= draftSlots {
			break
		}
		if r.needsNoMoreSteps() {
			// Async: the steps in flight already reach max_tokens (sched/scheduler.py:824-829, 3637-3647@3b3ffc97).
			reqIndex++
			continue
		}
		if s.currentStep < r.nextDecodeStep {
			// PP + async: pp_size steps between a request's decodes (sched/scheduler.py:831-835@3b3ffc97).
			reqIndex++
			continue
		}
		if deferPrefills && r.IsPrefillChunk {
			// DP prefill balancing defers a running prefill chunk (sched/scheduler.py:837-841@3b3ffc97).
			reqIndex++
			continue
		}
		numNew := r.numTokensWithSpec() + r.Placeholders - r.NumComputed
		if 0 < threshold && threshold < numNew {
			numNew = threshold
		}
		numNew = min(numNew, tokenBudget, inputBudget-draftSlots)
		// The input position must stay within max_model_len (sched/scheduler.py:859-866@3b3ffc97): one slot is the
		// token this step samples.
		numNew = min(numNew, s.cfg.MaxModelLen-r.NumComputed-1)
		if s.mamba.Needed() {
			// Apply Mamba alignment before encoder caps (sched/scheduler.py:869-871@3b3ffc97).
			numNew = s.mamba.Split(r.mambaSplitRequest(), numNew, 0, 0)
		}
		numNew = s.reservePrefillLookahead(r, r.NumComputed, numNew)
		if numNew <= 0 {
			// Skipped, not a stop: a later request may still fit (sched/scheduler.py:907-925@3b3ffc97).
			reqIndex++
			continue
		}
		ok := false
		if s.connector != nil {
			s.noteTable(r)
		}
		for {
			if s.KV.Allocate(r.ID, kv.Alloc{Computed: r.NumComputed, New: numNew, Lookahead: s.cfg.Spec.Lookahead,
				Hashes: r.hashes, NumTokens: r.NumTokens(), InFlight: r.numInFlight, HasScheduled: true, Run: s.run(r), PrefillEnd: r.prefillEnd()}) {
				ok = true
				break
			}
			var victim *Request
			if s.cfg.Policy == Priority {
				victim = maxRunning(s.running)
			} else {
				victim = s.running[len(s.running)-1]
			}
			if !s.canFreeBlocks(victim) {
				// A deferred free will not help with immediate allocation (sched/scheduler.py:955-958@3b3ffc97).
				break
			}
			if s.cfg.Policy == Priority {
				vi := indexOf(s.running, victim)
				s.running = append(s.running[:vi], s.running[vi+1:]...)
				if vi < reqIndex {
					reqIndex--
				}
				if j := indexOf(scheduledRunning, victim); j >= 0 {
					scheduledRunning = append(scheduledRunning[:j], scheduledRunning[j+1:]...)
					restored := out.Scheduled[victim.ID]
					delete(out.Scheduled, victim.ID)
					delete(out.SpecDecode, victim.ID)
					tokenBudget += restored
					inputBudget += restored + draftSlots
				}
			} else {
				s.running = s.running[:len(s.running)-1]
			}
			s.preempt(victim)
			preempted = append(preempted, victim)
			if victim == r {
				break
			}
		}
		if !ok {
			if s.cfg.Policy == Priority && r.Status == Preempted {
				// The request was the lowest-priority running one and preempted itself. The
				// requests after it have higher priority and may fit in the blocks it just freed;
				// it left s.running, so reqIndex already names the next one
				// (vllm/v1/core/sched/scheduler.py:1020-1030@3b3ffc97).
				continue
			}
			break
		}
		scheduledRunning = append(scheduledRunning, r)
		prefillScheduled = prefillScheduled || r.IsPrefillChunk
		out.Scheduled[r.ID] = numNew
		tokenBudget -= numNew
		inputBudget -= numNew + draftSlots
		reqIndex++
		draftsNeeded = draftsNeeded || !draftsUnused(r, r.NumComputed, numNew) // sched/scheduler.py:1248-1250@3b3ffc97
		// Speculative decode (sched/scheduler.py:1047-1063@3b3ffc97): the drafts this step verifies are those beyond the
		// request's known tokens; the rest wait for update_draft_token_ids.
		if len(r.SpecTokens) > 0 {
			if n := numNew + r.NumComputed - r.NumTokens() - r.Placeholders; n > 0 {
				drafts := r.SpecTokens
				if len(drafts) > n {
					drafts = drafts[:n]
				}
				out.SpecDecode[r.ID] = append([]int64(nil), drafts...)
			}
			r.SpecTokens = nil
		}
	}

	// The LoRAs every running request holds, scheduled this step or not: one left out of this
	// step can join a later batch (vllm/v1/core/sched/scheduler.py:1089-1098@3b3ffc97).
	scheduledLoRAs := map[int]bool{}
	if s.cfg.MaxLoRAs > 0 {
		for _, r := range s.running {
			if r.LoRA > 0 {
				scheduledLoRAs[r.LoRA] = true
			}
		}
	}

	// Waiting requests, only when nothing was preempted (sched/scheduler.py:1100-1748@3b3ffc97). Requests holding KV blocks
	// (kv_holding_waiting) are drained before the rest (sched/scheduler.py:1139-1143@3b3ffc97). A request skipped this step
	// is set aside and put back at the front of its queue afterwards, in its order (sched/scheduler.py:1740-1748@3b3ffc97).
	var admitted []*Request
	if len(preempted) == 0 {
		var skipped, skippedHolding []*Request
		skip := func(q *queue) {
			r := q.pop()
			s.deferred[r.ID] = true
			if holdsKVBlocks(r) {
				skippedHolding = append(skippedHolding, r)
			} else {
				skipped = append(skipped, r)
			}
		}
		for tokenBudget > 0 {
			q := &s.holding
			if q.len() == 0 {
				q = &s.waiting
			}
			if q.len() == 0 || inputBudget <= draftSlots {
				break
			}
			if len(s.running) >= s.maxActive() {
				break
			}
			r := q.peek()
			if !s.handleBlockedWaiting(r) {
				skip(q)
				continue
			}
			if r.numStale > 0 && !r.dropStale {
				// Deliverable stale output still in flight: resuming now could resample a
				// position it later delivers (sched/scheduler.py:1167-1171@3b3ffc97).
				skip(q)
				continue
			}
			// max_loras (sched/scheduler.py:1172-1184@3b3ffc97): a request whose adapter would make one too many in this
			// batch is skipped this step, and those behind it still run.
			if s.cfg.MaxLoRAs > 0 && r.LoRA > 0 && len(scheduledLoRAs) == s.cfg.MaxLoRAs && !scheduledLoRAs[r.LoRA] {
				skip(q)
				continue
			}
			var hit [][]*kv.Block
			numComputed := r.NumComputed
			// newLocal is num_new_local_computed_tokens; external is the connector's tokens
			// beyond it, and async whether they load between steps.
			newLocal, external, async := 0, 0, false
			lookedUp, loadedWindow := false, false
			if r.NumComputed == 0 {
				lookedUp = true
				hit, newLocal, r.sharedPrefixBoundary = s.KV.ComputedBlocksWithBoundary(r.hashes, r.NumTokens())
				if s.connector != nil {
					// The connector sees the block-aligned local hit (sched/scheduler.py:1211-1223@3b3ffc97). A hit here is
					// always whole blocks, so the partial-tail cases (sched/scheduler.py:1243-1270@3b3ffc97) never arise.
					var deferred bool
					external, async, deferred = s.matchedTokens(r, newLocal-newLocal%s.KV.BlockSize())
					if deferred {
						// The connector cannot size the hit yet (None, sched/scheduler.py:1229-1233@3b3ffc97).
						skip(q)
						continue
					}
				}
				// SWA bounded replay (sched/scheduler.py:1236-1253@3b3ffc97): a hit that carries no window is recomputed from
				// the block holding its last window's first token, and the sliding windows retire
				// whole blocks below the window of the hit's next token, so a hit must end on a
				// block boundary or it would retire the block the replay starts in. A load that
				// restores the window replays nothing and keeps its exact count.
				windowLoaded := external > 0 && s.loadRestoresReplayWindow(r)
				if s.KV.PrefixReplayTokens() > 0 && !windowLoaded {
					external -= external % s.KV.BlockSize()
					async = async && external > 0
				}
				numComputed = newLocal + external
				// A hit no longer than the replayed window, and no load of it, would be recomputed in
				// full and save nothing, so it is dropped (sched/scheduler.py:1302-1321@3b3ffc97).
				if replay := s.KV.PrefixReplayTokens(); !windowLoaded && 0 < numComputed && numComputed <= replay {
					hit, newLocal, external, async, numComputed = nil, 0, 0, false, 0
				}
				loadedWindow = windowLoaded
				if async {
					s.setFetchStage(r, FetchWaitingToStart)
				} else {
					s.setFetchStage(r, fetchNone)
				}
			}
			numNew, pad, replayed := 0, false, 0
			if !async {
				if deferPrefills && numComputed < r.NumTokens()-1 {
					// DP prefill balancing defers this step's prefill (sched/scheduler.py:1392-1398@3b3ffc97): the pass
					// stops.
					break
				}
				room := min(tokenBudget, inputBudget-draftSlots)
				if lookedUp {
					// A fresh admission recomputes its hit's last window (sched/scheduler.py:1399-1406@3b3ffc97).
					replayed = s.markPrefixReplay(r, numComputed, loadedWindow)
					numComputed -= replayed
				}
				numNew = r.NumTokens() - numComputed
				// First-decode padding (sched/scheduler.py:1412-1434@3b3ffc97): a request whose first step is a single
				// decode token runs as 1 + K, so the batch keeps the speculative decodes' shape.
				if k > 0 && numNew == 1 && !prefillScheduled && (len(scheduledRunning) > 0 || numComputed > 0) &&
					numComputed+1+k+1 <= s.cfg.MaxModelLen {
					if 1+k > room {
						break
					}
					numNew, pad = 1+k, true
				}
				if 0 < threshold && threshold < numNew {
					numNew = threshold
				}
				if !s.cfg.EnableChunkedPrefill && numNew > room {
					break
				}
				numNew = min(numNew, room)
				if s.mamba.Needed() {
					// Apply Mamba alignment before encoder caps (sched/scheduler.py:1454-1472@3b3ffc97). The split aligns
					// prefill chunks: a padded request whose rows it clipped drops the padding
					// rather than keep a shorter one.
					if numNew = s.mamba.Split(r.mambaSplitRequest(), numNew, newLocal, external); numNew == 0 {
						break
					}
					if pad && numNew != 1+k {
						numNew, pad = 1, false
					}
				}
				numNew = s.reservePrefillLookahead(r, numComputed, numNew)
				if numNew <= 0 {
					// A request the lookahead leaves nothing to schedule is requeued, so it does not
					// stall the requests behind it (vllm/v1/core/sched/scheduler.py:1512-1526@3b3ffc97;
					// the encoder-cache release there has no counterpart: no encoder inputs here).
					skip(q)
					continue
				}
			}
			// An asynchronous load computes nothing this step, allocates no lookahead slots
			// yet, and must leave the blocks the in-flight prefills still need (sched/scheduler.py:1528-1558@3b3ffc97).
			lookahead, reserved := s.cfg.Spec.Lookahead, 0
			if async {
				lookahead, reserved = 0, s.inflightReserved()
			}
			// The replayed tokens are already counted in the adopted hit; a chunk that ends inside
			// them needs no new slots (sched/scheduler.py:1560-1563@3b3ffc97).
			if !s.KV.Allocate(r.ID, kv.Alloc{Computed: r.NumComputed, New: max(numNew-replayed, 0), Lookahead: lookahead, NewComputed: hit,
				NumNewComputed: newLocal, External: external, Reserved: reserved, DelayCache: async,
				Hashes: r.hashes, NumTokens: r.NumTokens(), InFlight: r.numInFlight, Waiting: true,
				HasScheduled: len(s.running) > 0, FullSequenceMustFit: s.cfg.ReserveFullSequence, Run: s.run(r), PrefillEnd: r.prefillEnd()}) {
				break
			}
			if s.connector != nil {
				s.connector.AfterAlloc(r, s.allocatedBlocks(r.ID), external)
			}
			if lookedUp {
				// The admission's prefix lookup is recorded here, once the blocks are allocated and
				// whether the request runs now or waits for its load (sched/scheduler.py:1560-1564, 1637-1641@3b3ffc97).
				out.PrefixHit[r.ID] = newLocal
				if s.connector != nil {
					if out.PrefixExternal == nil {
						out.PrefixExternal = map[string]int{}
					}
					out.PrefixExternal[r.ID] = external
				}
			}
			if async {
				// WAITING_FOR_REMOTE_KVS (sched/scheduler.py:1643-1670@3b3ffc97): the blocks are allocated, the load runs
				// between steps, and the request waits in kv_holding_waiting.
				r.Status = WaitingForRemoteKVs
				r.NumComputed = numComputed
				s.inflight[r] = true
				s.setFetchStage(r, FetchInProgress)
				skip(q)
				continue
			}
			q.pop()
			delete(s.deferred, r.ID)
			s.running = append(s.running, r)
			admitted = append(admitted, r)
			if s.cfg.MaxLoRAs > 0 && r.LoRA > 0 {
				scheduledLoRAs[r.LoRA] = true
			}
			out.Scheduled[r.ID] = numNew
			tokenBudget -= numNew
			inputBudget -= numNew + draftSlots
			r.Status = Running
			r.NumComputed = numComputed
			draftsNeeded = draftsNeeded || !draftsUnused(r, numComputed, numNew) // sched/scheduler.py:1960-1962@3b3ffc97
			s.setFetchStage(r, fetchNone)
			if pad {
				drafts := make([]int64, k)
				for i := range drafts {
					drafts[i] = -1
				}
				out.SpecDecode[r.ID] = drafts
			}
			// Only requests still prefilling after this chunk stay in flight (sched/scheduler.py:1710-1716@3b3ffc97;
			// a promoted asynchronous load, already in flight, stays there until _update_after_schedule).
			if numComputed+numNew < r.NumTokens() {
				s.inflight[r] = true
			}
		}
		// prepend_requests (sched/scheduler.py:1740-1748@3b3ffc97): extendleft on a deque reverses, which restores the
		// skipped requests' order at the front; a priority queue re-sorts.
		for i := len(skippedHolding) - 1; i >= 0; i-- {
			s.holding.prepend(skippedHolding[i])
		}
		for i := len(skipped) - 1; i >= 0; i-- {
			s.waiting.prepend(skipped[i])
		}
		if !deferPrefills {
			// On a step that released prefills, whether it was capacity-bound (sched/scheduler.py:1750-1754@3b3ffc97).
			_, nw := s.Counts()
			s.capacityBound = nw > len(s.deferred)
		}
	}

	out.Order = make([]string, 0, len(scheduledRunning)+len(admitted))
	out.Reqs = make([]*Request, 0, len(scheduledRunning)+len(admitted))
	for _, r := range scheduledRunning {
		out.Order = append(out.Order, r.ID)
		out.Reqs = append(out.Reqs, r)
	}
	for _, r := range admitted {
		out.Order = append(out.Order, r.ID)
		out.Reqs = append(out.Reqs, r)
		out.NewIDs = append(out.NewIDs, r.ID)
	}
	for _, r := range preempted {
		out.Preempted = append(out.Preempted, r.ID)
	}
	// The detached Mamba prefill checkpoints run with this step: the first non-empty step at or
	// after it gets seq schedSeq + 1, and its completion implies they have run
	// (scheduler.py:1843-1854@3b3ffc97). schedule() takes them before build_connector_meta
	// (:1900@3b3ffc97), whose SchedulerOutput carries them (mamba_prefill_checkpoints, :1889@3b3ffc97).
	var ckptIDs []int
	if ckpts := s.KV.TakeMambaPrefillCheckpoints(); len(ckpts) > 0 {
		for _, b := range ckpts {
			ckptIDs = append(ckptIDs, b.ID)
		}
		s.freeRetained(ckpts, s.schedSeq+1)
	}
	if s.connector != nil {
		s.buildConnectorMeta(&out, scheduledRunning, admitted, ckptIDs)
	}
	out.SkipDrafts = !draftsNeeded // skip_drafts=not drafts_needed (sched/scheduler.py:2163@3b3ffc97)
	// The fence advances only for steps that write KV (sched/scheduler.py:1926-1929@3b3ffc97).
	if s.deferBlockFree && len(out.Scheduled) > 0 {
		s.schedSeq++
	}
	// _update_after_schedule (sched/scheduler.py:2004-2041@3b3ffc97): advance computed tokens now, so a prefill can
	// be scheduled again next step.
	for id, n := range out.Scheduled {
		r := s.requests[id]
		r.NumComputed += n
		r.numInFlight += n
		if s.deferBlockFree {
			r.lastSchedSeq = s.schedSeq
		}
		r.IsPrefillChunk = r.NumComputed < r.NumTokens()+r.Placeholders
		if s.cfg.Async && !r.IsPrefillChunk {
			// AsyncScheduler._update_after_schedule (async_scheduler.py:18-62@3b3ffc97): the token this
			// step samples, and the drafts it verifies, are placeholders until the output
			// returns.
			r.Placeholders += 1 + len(out.SpecDecode[id])
			r.placeholderSteps++ // async_scheduler.py:48@3b3ffc97
			// The next step's drafts are num_spec_tokens_to_schedule placeholders (async_scheduler.py:21-22@3b3ffc97,
			// async_scheduler.py:49-51@3b3ffc97): the worker proposes the real ones itself, and EngineCore.post_step
			// never calls update_draft_token_ids under async scheduling
			// (vllm/v1/engine/core.py:765-772@3b3ffc97). num_spec_tokens_to_schedule is
			// num_spec_tokens without dynamic speculative decoding (sched/scheduler.py:1859-1863@3b3ffc97),
			// which no deployment this engine builds turns on.
			if k := s.cfg.Spec.NumTokens; k > 0 {
				r.SpecTokens = placeholderDrafts(k)
			}
			r.nextDecodeStep = s.currentStep + max(s.cfg.DecodeStagger, 1)
		}
		if !r.IsPrefillChunk {
			delete(s.inflight, r)
		}
	}
	out.Step = s.currentStep
	// An empty step that no running request's decode cadence needs is the idle step
	// (scheduler.py:1934-1940@3b3ffc97).
	if s.cfg.SkipIdleSteps && len(out.Scheduled) == 0 && !s.hasDecodeAwaitingCadence() {
		s.idleStep = out.Step
	}
	return out
}

// needsNoMoreSteps is _needs_no_more_steps (scheduler.py:3637-3647@3b3ffc97): under async
// scheduling, the steps in flight already reach max_tokens even if every draft is rejected.
func (r *Request) needsNoMoreSteps() bool {
	return r.Placeholders > 0 && r.NumComputed+1+r.minInFlightOutput()-r.Placeholders >= len(r.Prompt)+r.MaxTokens
}

// minInFlightOutput is _min_in_flight_output_tokens (vllm/v1/core/sched/scheduler.py:590-595@3b3ffc97):
// the output tokens the in-flight steps add even if every draft is rejected, one a step and at
// least one. num_sampled_tokens_per_step is 1: it is 0 only for pooling and diffusion models
// (:171-178@3b3ffc97), which this scheduler does not run.
func (r *Request) minInFlightOutput() int { return max(1, r.placeholderSteps) }

// hasDecodeAwaitingCadence is _has_decode_awaiting_cadence (scheduler.py:3649-3655@3b3ffc97): a
// running request still needs a decode but waits for its next_decode_eligible_step.
func (s *Scheduler) hasDecodeAwaitingCadence() bool {
	for _, r := range s.running {
		if s.currentStep < r.nextDecodeStep && !r.needsNoMoreSteps() {
			return true
		}
	}
	return false
}

// ShouldSchedule is should_schedule (scheduler.py:3657-3658@3b3ffc97): whether the engine
// schedules another step now rather than wait for one in flight.
func (s *Scheduler) ShouldSchedule() bool { return s.idleStep == 0 && s.HasRequests() }

// draftsUnused is Scheduler._drafts_unused (vllm/v1/core/sched/scheduler.py:547-588@3b3ffc97):
// whether the drafts proposed for r after a step that runs numNew tokens from computed are sure
// to go unused. They are when the step is a non-final prefill chunk, which samples nothing, or
// when it samples r's last output token: drafts may all be rejected, so only the output tokens
// r is sure to have count, and reaching max_tokens finishes r before any step verifies them.
// Stop tokens also end requests but cannot be known in advance.
func draftsUnused(r *Request, computed, numNew int) bool {
	if computed+numNew < r.NumTokens() {
		return true
	}
	minOutput := len(r.Output) + 1
	if r.Placeholders > 0 {
		// Async scheduling: steps that sample are still in flight.
		minOutput += r.minInFlightOutput()
	}
	return minOutput >= r.MaxTokens
}

// inflightReserved is _inflight_prefill_reserved_blocks plus _spec_decode_step_blocks
// (sched/scheduler.py:3941-3945, 405-415@3b3ffc97, _request_remaining_blocks sched/scheduler.py:3912-3929@3b3ffc97): the blocks the
// in-flight prefills still need to hold their whole sequences, which an asynchronous load
// must leave free.
func (s *Scheduler) inflightReserved() int {
	extra := 0
	if k := s.cfg.Spec.NumTokens; k > 0 {
		extra = 1 + k + s.cfg.Spec.Lookahead
	}
	n := s.KV.SpecDecodeStepBlocks(extra)
	for r := range s.inflight {
		full := min(r.NumTokens(), s.cfg.MaxModelLen)
		n += s.KV.RemainingBlocksFor(r.ID, full+extra, full, r.NumComputed, r.prefillEnd(), len(r.Prompt))
	}
	return n
}

// allocatedBlocks is the request's block table as update_state_after_alloc sees it.
func (s *Scheduler) allocatedBlocks(id string) AllocatedBlocks {
	bs := s.KV.Blocks(id)
	out := AllocatedBlocks{IDs: make([]int, len(bs)), Hashed: make([]bool, len(bs)), Groups: make([][]int, s.KV.NumGroups())}
	for i, b := range bs {
		out.IDs[i] = b.ID
		out.Hashed[i] = b.Hash != nil && !b.Null
	}
	out.Unhashed = make([][]int, s.KV.NumGroups())
	for g := range out.Groups {
		gb := s.KV.GroupBlocks(g, id)
		out.Groups[g] = make([]int, len(gb))
		for i, b := range gb {
			out.Groups[g][i] = b.ID
			if b.Hash == nil && !b.Null {
				out.Unhashed[g] = append(out.Unhashed[g], b.ID)
			}
		}
	}
	return out
}

func cdiv(a, b int) int { return (a + b - 1) / b }

// run is what a KV event reports about r's blocks; nothing is built with events off.
func (s *Scheduler) run(r *Request) kv.StoredRun {
	if !s.cfg.KVEvents {
		return kv.StoredRun{NumPromptTokens: len(r.Prompt), SharedPrefixBoundary: r.sharedPrefixBoundary}
	}
	return kv.StoredRun{Tokens: r.Prompt, Output: r.Output, LoRA: r.LoRAName, LoRAID: r.LoRA, Keys: r.Keys, NumPromptTokens: len(r.Prompt),
		SharedPrefixBoundary: r.sharedPrefixBoundary}
}

// prefillEnd is max(num_prompt_tokens, num_tokens - 1) (kv_cache_manager.py:577@3b3ffc97).
func (r *Request) prefillEnd() int { return max(len(r.Prompt), r.NumTokens()-1) }

// mambaSplitRequest is the request's part of the aligned split's input.
func (r *Request) mambaSplitRequest() MambaSplitRequest {
	return MambaSplitRequest{NumComputed: r.NumComputed, NumPrompt: len(r.Prompt), NumTokens: r.NumTokens(),
		SharedPrefixBoundary: r.sharedPrefixBoundary}
}

// preempt is _preempt_request (sched/scheduler.py:1956-2002@3b3ffc97) for recompute preemption. Under async
// scheduling the request's in-flight output becomes stale: it still returns, but must not
// move the counters the preemption reset (sched/scheduler.py:1982-1993@3b3ffc97).
func (s *Scheduler) preempt(r *Request) {
	s.freeRequestBlocks(r)
	r.Status = Preempted
	r.NumComputed = 0
	r.SpecTokens = nil
	// An undrained drop-mode share stays dropped: its positions have been resampled (sched/scheduler.py:1982-1991@3b3ffc97).
	r.dropStale = s.requiresKVDelivery || (r.dropStale && r.numStale > 0)
	r.numStale = r.numInFlight
	r.Placeholders = 0
	r.placeholderSteps = 0 // scheduler.py:1993-1994@3b3ffc97
	r.NumPreemptions++
	delete(s.inflight, r)
	s.waiting.prepend(r)
}

// Update is update_from_output (sched/scheduler.py:2535-3033@3b3ffc97): each scheduled request
// that completed its known tokens samples the tokens in sampled (none means it sampled nothing):
// one, plus the drafts the target accepted. Rejected drafts roll num_computed_tokens back
// (sched/scheduler.py:2651-2680@3b3ffc97). A request stops on EOS, at max_tokens, or at
// max_model_len (check_stop, sched/utils.py:98-140@3b3ffc97), checked after each token, the rest
// discarded (_update_request_with_output, sched/scheduler.py:3187-3213@3b3ffc97).
//
// Requests are visited in num_scheduled_tokens' insertion order (sched/scheduler.py:2618@3b3ffc97), which is out.Order:
// the scheduled running requests in running order, then the admitted ones. The order is not
// cosmetic: a request that stops frees its blocks there and then (_free_request), so it
// decides which freed prefix blocks sit nearer the free queue's head and are evicted first.
func (s *Scheduler) Update(out Output, sampled map[string][]int64) []Finished {
	return s.UpdateWith(out, sampled, TransferOutcome{})
}

// UpdateWith is Update with the worker side's report of the step's KV transfers
// (ModelRunnerOutput.kv_connector_output). Failed loads are handled before the requests are
// visited (sched/scheduler.py:2588-2601@3b3ffc97), the requests a "fail" policy fails are finished as errors
// after them (sched/scheduler.py:2894-2915@3b3ffc97), and finished transfers are applied last (sched/scheduler.py:2933-2934@3b3ffc97).
func (s *Scheduler) UpdateWith(out Output, sampled map[string][]int64, o TransferOutcome) []Finished {
	return s.update(out, func(_ int, id string) []int64 { return sampled[id] }, o)
}

// UpdateOrdered is UpdateWith for a worker that reports each request's sampled tokens in a slice
// aligned with out.Order, nil for a request that sampled none: the same update without a map of
// every request in the step.
func (s *Scheduler) UpdateOrdered(out Output, sampled [][]int64, o TransferOutcome) []Finished {
	return s.update(out, func(i int, _ string) []int64 { return sampled[i] }, o)
}

func (s *Scheduler) update(out Output, tokensOf func(i int, id string) []int64, o TransferOutcome) []Finished {
	var finished []Finished
	var stopped []*Request
	var skip map[string]bool
	var fail []string
	// A step with tokens can make schedule() produce work again (scheduler.py:2541-2545@3b3ffc97).
	if len(out.Scheduled) > 0 || (out.Step != 0 && out.Step == s.idleStep) {
		s.idleStep = 0
	}
	// Every GPU write this and earlier steps enqueued has completed: deferred blocks whose fence
	// has passed go back to the pool (sched/scheduler.py:2568-2572@3b3ffc97).
	if s.deferBlockFree && len(out.Scheduled) > 0 {
		s.processedSeq++
		s.drainDeferredFrees()
	}
	if !o.empty() {
		skip, fail = s.failedLoads(o, out.Scheduled)
	}
	for i, id := range out.Order {
		r := out.Reqs[i]
		if r.gone {
			r = nil
		}
		stale := false
		if r != nil {
			r.numInFlight -= out.Scheduled[id]
			if r.numStale > 0 {
				stale = true
				r.numStale -= out.Scheduled[id]
			}
		}
		if skip[id] {
			// A failed or rescheduled KV load (sched/scheduler.py:2628-2630@3b3ffc97).
			continue
		}
		if r == nil || r.Status >= FinishedStopped {
			continue
		}
		if stale && r.dropStale {
			// Drop-mode stale output is discarded entirely (sched/scheduler.py:2642-2644@3b3ffc97).
			continue
		}
		toks := tokensOf(i, id)
		if !stale && r.placeholderSteps > 0 && (len(toks) > 0 || len(out.SpecDecode[id]) > 0) {
			// Not a prefill chunk, so this step added placeholders
			// (vllm/v1/core/sched/scheduler.py:2654-2658@3b3ffc97).
			r.placeholderSteps--
		}
		if drafts := out.SpecDecode[id]; len(drafts) > 0 && len(toks) > 0 && !stale {
			// A stale rejection count predates the preemption's rollback (sched/scheduler.py:2669-2680@3b3ffc97).
			rejected := len(drafts) - max(len(toks)-1, 0)
			if r.NumComputed > 0 {
				r.NumComputed -= rejected
			}
			if r.Placeholders > 0 {
				r.Placeholders -= rejected
			}
		}
		if len(toks) == 0 {
			continue
		}
		running := r.Status == Running
		hadPlaceholders := r.Placeholders > 0
		var status Status
		stop := false
		emitted := 0
		for _, tok := range toks {
			r.Output = append(r.Output, tok)
			r.updateHashes(s.KV.HashBlockSize(), s.hashLookahead)
			emitted++
			switch {
			case tok == r.EOS:
				status, stop = FinishedStopped, true
			case r.NumTokens() >= s.cfg.MaxModelLen || len(r.Output) >= r.MaxTokens:
				status, stop = FinishedLength, true
			}
			if stop {
				break
			}
		}
		// Scheduler._update_request_with_output (vllm/v1/core/sched/scheduler.py:3187-3213@3b3ffc97):
		// a stop trims the tokens after it and
		// uncounts them from num_computed_tokens, so a resumable request resumes from what it
		// kept; every returned token, trimmed or not, resolves its placeholder; stale output
		// changes neither.
		if !stale {
			if stop {
				r.NumComputed -= len(toks) - emitted
			}
			if r.Placeholders > 0 {
				r.Placeholders -= len(toks)
			}
		}
		// update_from_output then caches the blocks the now-known tokens fill, for a request
		// that was running and had output placeholders, whenever speculative decoding is on, or
		// for a synchronous Mamba model with prefix caching, which publishes the checkpoints the
		// output finalizes (vLLM commit 750cad1973, vLLM PR 55688), up to what is computed and no
		// longer in flight (vllm/v1/core/sched/scheduler.py:2711-2734@3b3ffc97).
		syncMamba := s.mamba.Needed() && !s.cfg.Async
		if !stale && running && (hadPlaceholders || s.cfg.Spec.NumTokens > 0 || syncMamba) {
			s.KV.CacheUpTo(r.ID, r.hashes, r.NumComputed-r.numInFlight, s.run(r))
		}
		if !stop {
			continue
		}
		r.Status = status
		r.SpecTokens = nil
		stopped = append(stopped, r)
		finished = append(finished, Finished{ID: r.ID, Status: status, Output: len(r.Output)})
		s.freeRequest(r, false)
	}
	if len(stopped) > 0 {
		keep := s.running[:0]
		for _, r := range s.running {
			if indexOf(stopped, r) < 0 {
				keep = append(keep, r)
			}
		}
		s.running = keep
		for _, r := range stopped {
			// A request stopped by stale output while preempted leaves the waiting queue
			// (sched/scheduler.py:2881-2885@3b3ffc97).
			s.waiting.remove(r)
			s.holding.remove(r)
			delete(s.deferred, r.ID)
		}
	}
	for _, r := range s.finishRequests(fail, FinishedError) {
		finished = append(finished, Finished{ID: r.ID, Status: FinishedError, Output: len(r.Output)})
	}
	if !o.empty() {
		s.transfersFinished(o)
	}
	return finished
}

// placeholderDrafts are k draft placeholders, -1 each: the AsyncScheduler's
// spec_token_placeholders (async_scheduler.py:22, 51@3b3ffc97). The rejection sampler always
// rejects one, as a real draft it never verified (vllm/v1/sample/rejection_sampler.py:829-830).
func placeholderDrafts(k int) []int64 {
	d := make([]int64, k)
	for i := range d {
		d[i] = -1
	}
	return d
}

// UpdateDrafts is update_draft_token_ids (sched/scheduler.py:3303-3322@3b3ffc97): the drafter's proposals after a step,
// for each request it ran. A request still prefilling takes none.
func (s *Scheduler) UpdateDrafts(drafts map[string][]int64) {
	for id, d := range drafts {
		r := s.requests[id]
		if r == nil || r.Status >= FinishedStopped {
			continue
		}
		if r.IsPrefillChunk {
			r.SpecTokens = nil
			continue
		}
		r.SpecTokens = append([]int64(nil), d...)
	}
}

func maxRunning(rs []*Request) *Request {
	best := rs[0]
	for _, r := range rs[1:] {
		if r.Priority > best.Priority || (r.Priority == best.Priority && r.ArrivalTime > best.ArrivalTime) {
			best = r
		}
	}
	return best
}

func indexOf(rs []*Request, r *Request) int {
	for i, x := range rs {
		if x == r {
			return i
		}
	}
	return -1
}

// queue is FCFSRequestQueue or PriorityRequestQueue (request_queue.py:76-264@3b3ffc97).
type queue struct {
	priority bool
	items    []*Request
}

func (q *queue) len() int { return len(q.items) }

func (q *queue) add(r *Request) {
	q.items = append(q.items, r)
	if q.priority {
		q.sort()
	}
}

// prepend is prepend_request: the front for FCFS; for priority, ordering decides.
func (q *queue) prepend(r *Request) {
	if q.priority {
		q.add(r)
		return
	}
	q.items = append([]*Request{r}, q.items...)
}

func (q *queue) peek() *Request { return q.items[0] }

// remove is remove_requests for one request; absent is a no-op.
func (q *queue) remove(r *Request) {
	for i, x := range q.items {
		if x == r {
			q.items = append(q.items[:i], q.items[i+1:]...)
			return
		}
	}
}

func (q *queue) pop() *Request {
	r := q.items[0]
	q.items = q.items[1:]
	return r
}

// sort orders by Request.__lt__ (vllm/v1/request.py:416-426@3b3ffc97): priority, arrival time,
// request ID.
func (q *queue) sort() {
	sort.SliceStable(q.items, func(i, j int) bool {
		a, b := q.items[i], q.items[j]
		if a.Priority != b.Priority {
			return a.Priority < b.Priority
		}
		if a.ArrivalTime != b.ArrivalTime {
			return a.ArrivalTime < b.ArrivalTime
		}
		return a.ID < b.ID
	})
}
