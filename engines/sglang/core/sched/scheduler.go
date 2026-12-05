// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/managers/scheduler.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package sched

import (
	"fmt"
	"math"
	"slices"

	"github.com/inference-sim/inference-sim/engines/sglang/core/cache"
	"github.com/inference-sim/inference-sim/engines/sglang/core/hicache"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// NewTokenRatioConfig is NewTokenRatioTracker.from_config's result (scheduler_components/
// new_token_ratio_tracker.py@297e54fd).
type NewTokenRatioConfig struct {
	Init  float64 `json:"init"`
	Min   float64 `json:"min"`
	Decay float64 `json:"decay"`
}

// Config is what the scheduler reads of SGLang's resolved settings. T1 (config/) resolves them;
// the T2 replay takes them from the oracle's own resolution.
type Config struct {
	PageSize           int    `json:"page_size"`
	Policy             string `json:"policy"`
	MaxTotalNumTokens  int    `json:"max_total_num_tokens"`
	MaxPrefillTokens   int    `json:"max_prefill_tokens"`
	ChunkedPrefillSize *int   `json:"chunked_prefill_size"`
	MaxRunningRequests int    `json:"max_running_requests"`
	ReqPoolSize        int    `json:"req_pool_size"`
	MaxContextLen      int    `json:"max_context_len"`
	// PPMaxMicroBatchSize bounds the requests running and admitted together: max_running_requests
	// divided by the pipeline size (scheduler.py:1237-1244@297e54fd). PPSize above 1 is refused.
	PPMaxMicroBatchSize int `json:"pp_max_micro_batch_size"`
	PPSize              int `json:"pp_size"`
	// PPAsyncBatchDepth is pp_async_batch_depth; only 0 is modelled (pp.go).
	PPAsyncBatchDepth  int                 `json:"pp_async_batch_depth,omitempty"`
	MaxReqLen          int                 `json:"max_req_len"`
	MaxReqInputLen     int                 `json:"max_req_input_len"`
	IsMixedChunk       bool                `json:"is_mixed_chunk"`
	Disable            bool                `json:"radix_cache_disabled"`
	NeedSort           bool                `json:"need_sort"`
	EOSTokenIDs        []int64             `json:"eos_token_ids"`
	VocabSize          int                 `json:"vocab_size"`
	NewTokenRatio      NewTokenRatioConfig `json:"new_token_ratio"`
	RetractDecodeSteps int                 `json:"retract_decode_steps"`
	ClipMaxNewTokens   int                 `json:"clip_max_new_tokens"`
	// InBatchPrefixCheckThreshold and InBatchPrefixDeprioritizeThreshold are the module constants
	// of schedule_policy.py:106-117@297e54fd.
	InBatchPrefixCheckThreshold        int    `json:"in_batch_prefix_check_threshold"`
	InBatchPrefixDeprioritizeThreshold int    `json:"in_batch_prefix_deprioritize_threshold"`
	EnablePriorityScheduling           bool   `json:"enable_priority_scheduling"`
	PrefillDecodeInterval              int    `json:"prefill_decode_interval"`
	PrefillDecodeIntervalMinBs         int    `json:"prefill_decode_interval_min_bs"`
	Allocator                          string `json:"allocator"`
	TreeCache                          string `json:"tree_cache"`
	DisaggregationMode                 string `json:"disaggregation_mode"`
	EnableOverlap                      bool   `json:"enable_overlap"`
	// DisableOverlapAfterPrefill is SGLANG_DISABLE_OVERLAP_AFTER_PREFILL
	// (environ.py:770@c4af57ff, default off; it replaces SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP):
	// the result of an extend batch is processed before the next batch is formed.
	DisableOverlapAfterPrefill bool `json:"disable_overlap_after_prefill"`
	// EnableMetrics and DecodeLogInterval are --enable-metrics and --decode-log-interval: the
	// scheduler makes its Reports only when metrics are on (SchedulerMetricsReporter.
	// current_scheduler_metrics_enabled), and a decode batch logs every interval-th time.
	EnableMetrics bool `json:"enable_metrics"`
	// AllowAutoTruncate is --allow-auto-truncate (get_serving().allow_auto_truncate).
	AllowAutoTruncate bool `json:"allow_auto_truncate"`
	// EnableKVEvents is --kv-events-config naming a publisher on this rank: the scheduler takes the
	// tree cache's events at the points SchedulerKvEventsPublisher.publish_kv_events is called.
	EnableKVEvents bool `json:"enable_kv_events"`
	// KVEventsDynamo is the dynamo event format (KVEventsConfig.format): block hashes carry the
	// request's extra_key and cache_salt.
	KVEventsDynamo bool `json:"kv_events_dynamo"`
	// ContextLen is the model's context length (model_config.context_len), which the context_len
	// gauge reports; MaxContextLen is the request pool's row length.
	ContextLen        int `json:"context_len"`
	DecodeLogInterval int `json:"decode_log_interval"`
	// RadixEvictionPolicy is the tree's eviction policy; empty is lru, SGLang's default.
	RadixEvictionPolicy string `json:"radix_eviction_policy"`
	// RetractionPolicy is --retraction-policy; empty is "length", the default the port models.
	RetractionPolicy string `json:"retraction_policy"`
	// RandomSeed seeds the random policy's stream (server_args.random_seed).
	RandomSeed int `json:"random_seed"`
	// ScheduleLowPriorityValuesFirst, PriorityPreemptionThreshold and EnablePriorityPreemption are
	// the priority-scheduling settings (scheduler.py:486-494, 1469-1472@297e54fd).
	ScheduleLowPriorityValuesFirst bool `json:"schedule_low_priority_values_first"`
	PriorityPreemptionThreshold    int  `json:"priority_scheduling_preemption_threshold"`
	EnablePriorityPreemption       bool `json:"enable_priority_preemption"`
	AbortOnPriorityWhenDisabled    bool `json:"abort_on_priority_when_disabled"`
	// MaxQueuedRequests bounds the waiting queue; nil is unbounded.
	MaxQueuedRequests *int `json:"max_queued_requests"`
	// PrefillMaxRequests bounds the requests one prefill batch admits; nil is unbounded.
	PrefillMaxRequests *int `json:"prefill_max_requests"`
	// SpecNumSteps and SpecNumDraftTokens are speculative_num_steps and speculative_num_draft_tokens
	// of the EAGLE family at top-k 1 (a chain: num_draft_tokens is steps+1). Zero draft tokens is
	// no speculation. A verify pass feeds the request's pending token and SpecNumDraftTokens-1
	// drafts.
	SpecNumSteps int `json:"speculative_num_steps,omitempty"`
	// HiCache is the hierarchical cache (--enable-hierarchical-cache) or a host KV tier of the pool's
	// deployment being on. Neither is modelled at this pin: the scheduler refuses it.
	HiCache bool `json:"hicache,omitempty"`
	// Host is the host tier's settings when HiCache is on and the engine runs it (core/hicache); nil
	// builds a scheduler over a tree the caller gives, which must itself have a host tier.
	Host *hicache.TierConfig `json:"host_tier,omitempty"`
	// Mamba is the recurrent-state settings of a hybrid model; nil is a model with none.
	Mamba *MambaConfig `json:"mamba,omitempty"`
	// MambaChunkGrid is mamba_prefill_chunk_grid (schedule_policy.py:1031): the grid a truncated prefill cut
	// lands on, 1 to leave the cut alone. Only 1 is modelled.
	MambaChunkGrid     int `json:"mamba_chunk_grid,omitempty"`
	SpecNumDraftTokens int `json:"speculative_num_draft_tokens,omitempty"`
	// PD is the disaggregation settings ("pd" of the oracle's configuration); a node of mode
	// prefill or decode needs it.
	PD *PDConfig `json:"pd,omitempty"`
	// SchedulerRecvInterval is --scheduler-recv-interval: above 1 the scheduler polls for new requests
	// only when the recv skipper lets an iteration through (recvSkipper). 0 and 1 poll every iteration.
	SchedulerRecvInterval int `json:"scheduler_recv_interval,omitempty"`
}

// HiCacheRefusal is the open issue that ports HiCache (the hierarchical cache and a host KV tier) to the
// pinned SGLang: until it lands, a configuration that enables either is refused by name.
const HiCacheRefusal = "inference-sim/inference-sim#2719"

// SpecRefusal is the open issue the speculation the port does not model cites (X28).
const SpecRefusal = "inference-sim/inference-sim#2355"

// speculative reports whether decode passes verify drafts.
func (c Config) speculative() bool { return c.SpecNumDraftTokens > 0 }

// specAllocReserve is get_alloc_reserve_per_decode (speculative/allocation_sizing.py:64-70@297e54fd):
// twice the KV one request may allocate in a decode step, max(topk*num_steps, num_draft_tokens) =
// num_draft_tokens at top-k 1. The doubling absorbs the committed length's lag under overlap.
func (c Config) specAllocReserve() int { return 2 * max(c.SpecNumSteps, c.SpecNumDraftTokens) }

func (c Config) radixEvictionPolicy() string {
	if c.RadixEvictionPolicy == "" {
		return "lru"
	}
	return c.RadixEvictionPolicy
}

type refusal struct{ what, issue string }

func refused(what string) refusal { return refusal{what, Refusal} }

// RetractionRefusal is the open issue the priority retraction policy and the abort of the last
// request cite (X28).
const RetractionRefusal = "inference-sim/inference-sim#2363"

func refusedAt(what, issue string) refusal { return refusal{what, issue} }

func (r refusal) Error() string {
	if r.issue == "" {
		return fmt.Sprintf("sched: %s", r.what)
	}
	return fmt.Sprintf("sched: %s is not modelled (%s)", r.what, r.issue)
}

// ErrRefused is wrapped by every error that names a feature the port refuses.
var ErrRefused = engine.ErrRefused

// Scheduler is the state of Scheduler (managers/scheduler.py@297e54fd) the normal loop keeps
// between iterations.
type Scheduler struct {
	cfg    Config
	policy Policy
	tree   cache.PrefixCache
	alloc  cache.Allocator
	pool   cache.ReqToTokenPool
	// host is the tree when it has a host tier (HiCache), else nil.
	host HostCache
	// hybrid is pool when it is the hybrid model's request pool, which holds the state slots.
	hybrid *cache.HybridRequestPool

	waiting []*Req
	// recvPending are the requests the scheduler has been sent and not yet polled; recvCounter is the recv
	// skipper's running sum (SchedulerRecvInterval above 1).
	recvPending []*Req
	recvCounter int
	running     *Batch
	last        *Batch
	// pp is the micro-batch state of a pipeline-parallel loop (pp.go); nil without pipeline parallelism.
	pp            *ppState
	chunkedReq    *Req
	newTokenRatio struct{ current float64 }
	waitTree      simTree
	// Shuffle orders the waiting queue for the random policy: it receives the request ids and returns
	// them in the order to schedule. The default draws from the stream named
	// "sched/random-policy/waiting-queue"; the replay test supplies SGLang's order.
	Shuffle func(rids []string) []string
	stream  *Stream

	waitingPrefixRefreshCalls int
	// bounded is the bounded longest-prefix-match batch (bounded_lpm.go).
	bounded boundedLPM

	// prefillDecodeIntervalRemaining is _prefill_decode_interval_remaining (scheduler.py:1354@297e54fd):
	// the rounds in which prefill is still held back.
	prefillDecodeIntervalRemaining int

	// resultQueue is Scheduler.result_queue (scheduler.py:2064@297e54fd): the launched batches
	// whose results the overlap loop has not processed. At scheduling time it holds at most one.
	resultQueue []*Batch

	// reports are the Reports made this step; numRetracted and forwardCtDecode are the
	// reporter's counters (metrics_reporter.py: num_retracted_reqs, forward_ct_decode).
	reports []Report
	// abortedSinceTake are requests finished at ingest, for TakeAborted.
	abortedSinceTake []string
	// preemptedSinceTake are the requests retracted or preempted since the last TakeReports.
	preemptedSinceTake []string
	numRetracted       int
	forwardCtDecode    int

	// accepted is the drafts the verify of the result being processed accepted, by request.
	accepted map[string]int
	// pd is the P/D machinery of a node whose disaggregation mode is prefill or decode.
	pd *pdState
	// AcceptedFor, when set, gives the drafts the verify of the result being processed accepted for a
	// request that accepted gives none for: the replay test supplies the oracle scenario's counts.
	AcceptedFor func(rid string) int

	processedTokens  int
	forwardCt        int
	step             int
	sampledToken     int64
	finishedThisStep []string
	// pdFinished are the requests a P/D node finished since the engine last took them, with the
	// reason and the output each had (disagg_engine.go); pdByRID are its live requests by id.
	pdFinished []FinishedReq
	pdByRID    map[string]*Req
}

// New builds the scheduler over a tree cache, an allocator and a request pool (Scheduler.__init__,
// scheduler.py:470-735@297e54fd, with the cache pieces made by the caller). It refuses, by name,
// what the normal loop does not model.
func New(cfg Config, tree cache.PrefixCache, alloc cache.Allocator, pool cache.ReqToTokenPool, sampledToken int64, opts ...Option) (*Scheduler, error) {
	var o options
	for _, f := range opts {
		f(&o)
	}
	switch {
	case cfg.RetractionPolicy != "" && cfg.RetractionPolicy != "length" && cfg.RetractionPolicy != "priority":
		return nil, fmt.Errorf("sched: the %s retraction policy does not exist in SGLang v0.5.23 (choices: length, priority)", cfg.RetractionPolicy)
	case cfg.DisaggregationMode != "null" && cfg.DisaggregationMode != "" && cfg.pdMode() == "":
		return nil, fmt.Errorf("sched: disaggregation mode %q does not exist in SGLang (choices: null, prefill, decode)", cfg.DisaggregationMode)
	case cfg.TreeCache != "UnifiedRadixCache":
		return nil, refused("tree cache " + cfg.TreeCache)
	case cfg.Allocator != "TokenToKVPoolAllocator" && cfg.Allocator != "PagedTokenToKVPoolAllocator":
		return nil, refused("allocator " + cfg.Allocator)
	case cfg.ChunkedPrefillSize != nil && *cfg.ChunkedPrefillSize <= 0:
		return nil, fmt.Errorf("sched: a non-positive chunked prefill size is chunked prefill off, which SGLang spells None")
	}
	if err := validatePP(cfg); err != nil {
		return nil, err
	}
	if cfg.pdMode() != "" {
		if err := validatePD(cfg); err != nil {
			return nil, err
		}
	}
	if err := validateSpec(cfg); err != nil {
		return nil, err
	}
	p, err := validatePolicy(cfg.Policy, cfg.Disable)
	if err != nil {
		return nil, err
	}
	s := &Scheduler{cfg: cfg, policy: p, tree: tree, alloc: alloc, pool: pool, sampledToken: sampledToken,
		running: &Batch{}}
	s.newTokenRatio.current = cfg.NewTokenRatio.Init
	if cfg.PPSize > 1 {
		s.pp = newPPState(cfg)
	}
	if hp, ok := pool.(*cache.HybridRequestPool); ok {
		if cfg.Mamba == nil {
			return nil, fmt.Errorf("sched: a hybrid request pool needs the mamba settings")
		}
		s.hybrid = hp
	} else if cfg.Mamba != nil {
		return nil, fmt.Errorf("sched: the mamba settings need the hybrid request pool")
	}
	if cfg.HiCache {
		h, ok := tree.(HostCache)
		if !ok {
			return nil, refusedAt("HiCache (the hierarchical cache or a host KV tier) on a tree with no host tier", HiCacheRefusal)
		}
		s.host = h
	}
	if cfg.Mamba != nil && cfg.EnableMetrics {
		// The reporter's state-pool gauges (mamba_usage, mamba_used_tokens, ...) are not modelled.
		return nil, refusedAt("the metrics of a hybrid model's state pool", "inference-sim/inference-sim#2451")
	}
	if cfg.MambaChunkGrid > 1 {
		return nil, refused("a mamba prefill chunk grid above 1")
	}
	s.stream = NewStream(int64(cfg.RandomSeed), "sched/random-policy/waiting-queue")
	if cfg.pdMode() != "" {
		if err := s.initPD(o.backend); err != nil {
			return nil, err
		}
	}
	return s, nil
}

// validateSpec refuses the speculation the port does not model. The chain the port models is the
// EAGLE family at top-k 1: a verify pass of SpecNumSteps+1 tokens whose accepted prefix is the
// scenario's. A wider verify is tree verification, and a mixed chunked-prefill batch would decode
// speculating requests inside an extend.
func validateSpec(cfg Config) error {
	switch {
	case cfg.SpecNumSteps == 0 && cfg.SpecNumDraftTokens == 0:
		return nil
	case cfg.SpecNumSteps < 1 || cfg.SpecNumDraftTokens != cfg.SpecNumSteps+1:
		return fmt.Errorf("sched: speculative_num_steps %d with speculative_num_draft_tokens %d is not a top-k 1 chain (num_draft_tokens = num_steps + 1): tree verification is not modelled (%s)",
			cfg.SpecNumSteps, cfg.SpecNumDraftTokens, SpecRefusal)
	case cfg.IsMixedChunk:
		return fmt.Errorf("sched: mixed chunked prefill with speculative decoding is not modelled (%s)", SpecRefusal)
	}
	return nil
}

// matchKVCache is match_kv_cache (mem_cache/common.py:221-268): match tokenIDs, up to maxPrefix,
// and adopt the hit as the request's prefix.
func (s *Scheduler) matchKVCache(r *Req, tokenIDs []int64, maxPrefix *int, cowMamba bool) cache.MatchResult {
	toks := tokenIDs
	if maxPrefix != nil && *maxPrefix < len(toks) {
		toks = toks[:*maxPrefix]
	}
	res := s.tree.MatchPrefix(cache.MatchPrefixParams{
		Key: cache.Key{Tokens: slices.Clone(toks), ExtraKey: r.C.ExtraKey, CacheSalt: r.C.CacheSalt}, CowMamba: cowMamba, Req: &r.C})
	r.C.PrefixLen = res.DevicePrefixLen
	last := res.LastDeviceNode
	r.C.LastNode = &last
	if res.HostHitLength != 0 && s.host == nil {
		panic(refused("a host-tier hit"))
	}
	r.HostHitLength, r.HostLoadedLength, r.BestMatchNode = res.HostHitLength, 0, res.BestMatchNode
	r.NumMatchedPrefixTokens = min(r.C.PrefixLen+r.HostHitLength, r.ComputeMaxPrefixLen(len(tokenIDs)))
	// A probe match keeps what it did not report; a new round resets it (common.py:214-217).
	if res.MambaBranchingSeqlen != nil {
		r.C.MambaBranchingSeqlen = res.MambaBranchingSeqlen
	}
	if res.CacheProtectedLen != nil {
		r.C.KV.CacheProtectedLen = *res.CacheProtectedLen
	}
	return res
}

// initNextRoundInput is init_next_round_input (:1692-1764): refresh the fill ids and, given a
// tree, match them for a new round.
func (s *Scheduler) initNextRoundInput(r *Req, withTree bool) {
	r.RefreshFillIDs()
	if withTree {
		limit := r.ComputeMaxPrefixLen(r.InputLen())
		// A hybrid model's request takes its own copy of the matched state (cow_mamba defaults to
		// supports_mamba, schedule_batch.py:1215).
		res := s.matchKVCache(r, r.C.FillIDs, &limit, s.tree.SupportsMamba())
		r.C.MambaBranchingSeqlen = res.MambaBranchingSeqlen
		if res.CacheProtectedLen == nil {
			r.C.KV.CacheProtectedLen = r.C.PrefixLen
		}
	}
}

// handleGenerateRequest is _handle_generate_request (scheduler.py:2959-3300) for a text-only
// request with no session, grammar, logprobs or multimodal input. A request SGLang rejects at
// ingest is not refused: it is aborted the way SGLang aborts it (an input too long, a prompt past
// the KV budget, a priority sent to a server that has none, a full queue).
func (s *Scheduler) handleGenerateRequest(a Arrival) {
	for _, t := range a.Prompt {
		if t < 0 || int(t) >= s.cfg.VocabSize {
			// SGLang does not abort it; the embedding lookup of a real model fails.
			panic(refused("a prompt token outside the vocabulary"))
		}
	}
	r := &Req{MaxNewTokens: a.MaxNewTokens, IgnoreEOS: a.IgnoreEOS, RoutingKey: a.RoutingKey, Script: a.Script,
		BootstrapRoom: a.BootstrapRoom, MetadataBufferIndex: -1}
	if a.Priority != nil {
		r.Priority = *a.Priority
		r.HasPriority = true
	}
	r.C = cache.Req{ID: a.RID, OriginInputIDs: slices.Clone(a.Prompt)}
	if a.CacheSalt != "" {
		salt := a.CacheSalt
		r.C.CacheSalt = &salt
	}
	if s.pd != nil && r.BootstrapRoom == nil && s.cfg.PD.TransferBackend != "fake" {
		// Invalid request for disaggregated mode (scheduler.py:3469-3482@c4af57ff): rejected at the door.
		prepareAbort(r)
		s.retireUnadmitted(r)
		return
	}
	s.initReqMaxNewTokens(r)
	// validate_input_length (managers/utils.py:259-289@297e54fd): an input at or past the limit is cut
	// to it under --allow-auto-truncate, and aborted otherwise.
	if len(r.C.OriginInputIDs) >= s.cfg.MaxReqInputLen {
		if s.cfg.AllowAutoTruncate {
			r.C.OriginInputIDs = r.C.OriginInputIDs[:s.cfg.MaxReqInputLen]
		} else {
			r.setFinishWithAbort()
		}
	}
	s.addRequestToQueue(r)
}

// setFinishWithAbort is set_finish_with_abort (schedule_batch.py:2221-2238): the request shrinks to
// one token, so its prefill is as cheap as possible, and finishes with an abort when that token is
// processed.
func (r *Req) setFinishWithAbort() {
	r.C.OriginInputIDs = []int64{0}
	r.ToFinish = "abort"
}

// initReqMaxNewTokens is init_req_max_new_tokens (:3074-3150@c4af57ff). max_req_len is the most
// tokens one request can forward; the last token generated is sampled and never forwarded, so a
// request may generate max_req_len - input_len + 1 of them.
func (s *Scheduler) initReqMaxNewTokens(r *Req) {
	if s.pd != nil && s.pd.mode == "prefill" {
		// PD prefill never decodes: budget the single handoff token and return before the clamps
		// (scheduler.py:3079-3089@c4af57ff).
		r.MaxNewTokens = 1
		return
	}
	inputLen := len(r.C.OriginInputIDs)
	maxNew := max(0, min(r.MaxNewTokens, s.cfg.MaxReqLen-inputLen+1))
	capacity := s.cfg.MaxTotalNumTokens
	m, ok := s.alloc.MaxNewTokensForMemory(inputLen, maxNew, capacity, nil, s.cfg.ChunkedPrefillSize)
	if !ok {
		r.setFinishWithAbort()
		m = 0
	}
	r.MaxNewTokens = max(0, m)
}

// setOrValidatePriority is _set_or_validate_priority (:3534-3555): false when the request is
// answered with an abort instead of being queued.
func (s *Scheduler) setOrValidatePriority(r *Req) bool {
	if s.cfg.EnablePriorityScheduling && !r.HasPriority {
		if s.cfg.ScheduleLowPriorityValuesFirst {
			r.Priority = math.MaxInt64
		} else {
			r.Priority = math.MinInt64
		}
		r.HasPriority = true
	} else if !s.cfg.EnablePriorityScheduling && r.HasPriority && s.cfg.AbortOnPriorityWhenDisabled {
		s.noteFinished(r)
		return false
	}
	return true
}

// abortOnQueuedLimit is _abort_on_queued_limit (:3552-3596): when the queue is full, the incoming
// request is aborted, or under priority scheduling the least preferred waiting request if the
// incoming one is strictly better. It reports whether the incoming request was aborted.
func (s *Scheduler) abortOnQueuedLimit(in *Req) bool {
	if s.cfg.MaxQueuedRequests == nil || len(s.waiting)+1 <= *s.cfg.MaxQueuedRequests {
		return false
	}
	victim := in
	if s.cfg.EnablePriorityScheduling {
		// The least preferred waiting request: the largest (priority*direction, queue time), the
		// first of equals.
		idx := 0
		for i, c := range s.waiting {
			w := s.waiting[idx]
			if s.priorityBefore(w.Priority, c.Priority) || (w.Priority == c.Priority && c.WaitQueueEntryStep > w.WaitQueueEntryStep) {
				idx = i
			}
		}
		if cand := s.waiting[idx]; s.priorityBefore(in.Priority, cand.Priority) {
			s.waiting = slices.Delete(s.waiting, idx, idx+1)
			victim = cand
		}
	}
	s.noteFinished(victim)
	return victim == in
}

// addRequestToQueue is the request's arrival at _add_request_to_queue (:3480-3502, by mode :3956-3983@c4af57ff). With
// --scheduler-recv-interval above 1 the request sits in the scheduler's inbound socket until a poll the recv skipper
// lets through (request_receiver.py:114-116@c4af57ff), and everything _add_request_to_queue does (the priority
// check, the queue limit, the mode's own queue) happens at that poll.
func (s *Scheduler) addRequestToQueue(r *Req) {
	if s.cfg.SchedulerRecvInterval > 1 {
		s.recvPending = append(s.recvPending, r)
		return
	}
	s.admitReceived(r)
}

// admitReceived is _add_request_to_queue for a request the scheduler has received.
func (s *Scheduler) admitReceived(r *Req) {
	if !s.setOrValidatePriority(r) {
		return
	}
	if s.pd != nil {
		// _add_request_to_queue by mode (scheduler.py:3956-3983@c4af57ff): a P/D node's requests join its own queue.
		if s.pd.mode == "prefill" {
			s.pdPrefillAdd(r)
		} else {
			s.pdDecodeAdd(r)
		}
		return
	}
	if s.abortOnQueuedLimit(r) {
		return
	}
	// The tree records the request's priority on the nodes it inserts (unified_radix_cache.py:1186@297e54fd).
	r.C.Priority = r.Priority
	s.enterWaitingQueue(r)
}

// enterWaitingQueue puts a received request in the waiting queue.
func (s *Scheduler) enterWaitingQueue(r *Req) {
	s.waiting = append(s.waiting, r)
	r.WaitQueueEntryStep = s.step
	r.ArrivalProcessedTokens = s.processedTokens
}

// The recv skipper (scheduler_components/recv_skipper.py@c4af57ff, used by the request receiver at
// request_receiver.py:114-116). With --scheduler-recv-interval N above 1 each loop iteration adds a
// weight that depends on the batch the last iteration ran, and the scheduler polls for requests only when the
// sum reaches N, then resets it. The environment's weights are the defaults (environ.py:741-744): 1000 for any
// batch that is not a decode, a target-verify or no batch (so the poll follows every extend at once), and 1 for
// those three (so a decode-only stretch polls every N-th iteration).
const (
	recvWeightDefault = 1000
	recvWeightDecode  = 1
	recvWeightNone    = 1
)

// recvSkipperHandle is SchedulerRecvSkipper.handle: whether this iteration polls.
func (s *Scheduler) recvSkipperHandle() bool {
	w := recvWeightDefault
	switch {
	case s.last == nil:
		w = recvWeightNone
	case s.last.Mode == Decode:
		w = recvWeightDecode
	}
	s.recvCounter += w
	if s.recvCounter >= s.cfg.SchedulerRecvInterval {
		s.recvCounter = 0
		return true
	}
	return false
}

// recvRequests is the poll of one loop iteration: the pending requests enter the waiting queue when
// the skipper lets the iteration through.
func (s *Scheduler) recvRequests() {
	if s.cfg.SchedulerRecvInterval <= 1 {
		return
	}
	if s.recvSkipperHandle() {
		s.flushRecv()
	}
}

func (s *Scheduler) flushRecv() {
	s.recvCounter = 0
	pending := s.recvPending
	s.recvPending = nil
	for _, r := range pending {
		s.admitReceived(r)
	}
}

// nextBatch is one iteration's poll and batch. A loop with nothing to run spins: the SGLang scheduler
// iterates in microseconds when idle, so a request waiting for a poll is received within N such
// iterations, which the port takes as at once (the iteration that finds nothing to run flushes).
func (s *Scheduler) nextBatch() *Batch {
	s.recvRequests()
	return s.batchAfterPoll()
}

// batchAfterPoll is nextBatch after the iteration's poll.
func (s *Scheduler) batchAfterPoll() *Batch {
	b := s.getNextBatchToRun()
	if b == nil && len(s.recvPending) > 0 {
		s.flushRecv()
		b = s.getNextBatchToRun()
	}
	return b
}

// pdSpin is the spin of a P/D node's loop after an iteration that ran no batch. SGLang's disaggregation loops are
// busy loops: with nothing to run (a node waiting for a transfer or for a destination, or with nothing at all) the next
// iteration follows at once, and each adds the recv skipper's weight for no last batch (recv_skipper.py:50-61; the
// default weight 1, environ.py:741-744), so the poll comes within N iterations, microseconds later. The port takes it as
// at once, as the plain loop's batchAfterPoll does: the pending requests are received before the next iteration.
func (s *Scheduler) pdSpin(batch *Batch) {
	if batch == nil && len(s.recvPending) > 0 {
		s.flushRecv()
	}
}

// isFullyIdle is is_fully_idle (:5337-5365) outside pipeline parallelism and disaggregation.
func (s *Scheduler) isFullyIdle() bool {
	if s.pp != nil {
		return s.ppIdle()
	}
	return s.running.IsEmpty() && s.chunkedReq == nil && (s.last == nil || s.last.IsEmpty()) &&
		(!s.cfg.EnableOverlap || len(s.resultQueue) == 0) && len(s.waiting) == 0
}

// getNextBatchToRun is get_next_batch_to_run (:3894-4050).
func (s *Scheduler) getNextBatchToRun() *Batch {
	s.checkHicacheEvents()
	running, last := s.running, s.last
	exclude := map[*Req]bool{}
	if s.chunkedReq != nil {
		// Move the chunked request out of the batch so that we can merge only finished requests
		// to running_batch.
		exclude[s.chunkedReq] = true
		if s.chunkedReq.ExtendEnd > s.chunkedReq.C.PrefixLen {
			s.stashChunkedRequest(s.chunkedReq)
		}
	}
	if last != nil && (last.Mode == Extend || last.Mode == Mixed) {
		if last.ChunkedReq != nil {
			exclude[last.ChunkedReq] = true
		}
		lastBS := last.Size()
		last.FilterBatch(exclude)
		if last.Size() < lastBS {
			running.BatchIsFull = false
		}
		// Merge the new batch into the running batch.
		if !last.IsEmpty() && last != running {
			if running.IsEmpty() {
				running = last
			} else {
				running.MergeBatch(last)
			}
		}
	}
	// Every step, not only after a merge.
	runningBS := running.Size()
	running.FilterBatch(nil)
	if running.Size() < runningBS {
		running.BatchIsFull = false
	}
	var newBatch *Batch
	if !s.shouldDeferPrefill(running) {
		newBatch, running = s.getNewBatchPrefill(running)
	}
	s.running = running
	var ret *Batch
	if newBatch != nil {
		// Run prefill first if possible.
		ret = newBatch
	} else if !running.IsEmpty() {
		if d := s.updateRunningBatch(running); d != nil && !d.IsEmpty() {
			ret = d
		}
	}
	s.armPrefillDecodeInterval(ret)
	return ret
}

// shouldDeferPrefill is _should_defer_prefill (scheduler.py:1506-1524@c4af57ff). A running batch
// below the minimum size admits prefill every round so that it can grow. With nothing decoding
// there is no decode to protect, and waiting would only idle the GPU between chunks (data
// parallel attention, which keeps the synchronized cadence, is refused by cfg).
func (s *Scheduler) shouldDeferPrefill(running *Batch) bool {
	if s.prefillDecodeIntervalRemaining == 0 {
		return false
	}
	if running.Size() < s.cfg.PrefillDecodeIntervalMinBs || running.IsEmpty() {
		s.prefillDecodeIntervalRemaining = 0
		return false
	}
	s.prefillDecodeIntervalRemaining--
	return true
}

// armPrefillDecodeInterval is _arm_prefill_decode_interval (scheduler.py:1413-1426@297e54fd),
// without the data-parallel-attention branch that cfg refuses.
func (s *Scheduler) armPrefillDecodeInterval(b *Batch) {
	if s.cfg.PrefillDecodeInterval == 0 || b == nil {
		return
	}
	if b.Mode == Extend || b.Mode == Mixed {
		s.prefillDecodeIntervalRemaining = s.cfg.PrefillDecodeInterval
	}
}

// stashChunkedRequest is stash_chunked_request (:3772-3776): publish the chunk's KV.
func (s *Scheduler) stashChunkedRequest(r *Req) { s.checkpointKVCache(r) }

// checkpointKVCache is checkpoint_kv_cache (common.py:271-280).
func (s *Scheduler) checkpointKVCache(r *Req) {
	if r.Finished() {
		panic("checkpointing finished request " + r.RID())
	}
	s.tree.Checkpoint(&r.C, r.ExtendEnd)
	// The next extend resumes after this one.
	r.C.PrefixLen = r.ExtendEnd
}

// allocatableReqs is get_num_allocatable_reqs (:4025-4049) with no beams: the micro-batch's free
// seats, or the free request rows plus those the counted requests already hold, whichever is less.
func (s *Scheduler) allocatableReqs(runningBS, heldRows int) int {
	ppBudget := s.cfg.PPMaxMicroBatchSize - runningBS
	rowBudget := max(s.pool.AvailableSize()+heldRows, 0)
	return min(ppBudget, rowBudget)
}

// getNewBatchPrefill is get_new_batch_prefill and _get_new_batch_prefill_raw (:4052-4457).
func (s *Scheduler) getNewBatchPrefill(running *Batch) (*Batch, *Batch) {
	if s.cfg.EnablePriorityPreemption || running.IsEmpty() {
		// Preemption can make room, so a full batch is not final; an empty batch has no request
		// left to leave, and admission would stay shut.
		running.BatchIsFull = false
	}
	if (running.BatchIsFull || len(s.waiting) == 0) && s.chunkedReq == nil {
		return nil, running
	}
	runningBS := len(running.Reqs)
	// A chunked request skips this check: it keeps its row across chunks.
	if s.allocatableReqs(runningBS, 0) <= 0 && s.chunkedReq == nil && !s.cfg.EnablePriorityPreemption {
		running.BatchIsFull = true
		return nil, running
	}
	s.calcPriority(s.waiting, running)

	mixedDecode := 0
	if s.cfg.IsMixedChunk {
		mixedDecode = runningBS
	}
	a := s.newAdder(running, mixedDecode)
	if s.chunkedReq != nil {
		s.initNextRoundInput(s.chunkedReq, false)
		var rem int
		if a.remChunkTokens != nil {
			rem = *a.remChunkTokens
		}
		a.chunkedReqLimit = s.shortestPrefillChunkLimit(s.chunkedReq, s.waiting, rem)
		s.chunkedReq = a.addChunkedReq(s.chunkedReq)
	}
	// A parked chunk found no KV in this pass: admit no one ahead of it, so that no batch carries a
	// chunked request it does not run.
	chunkParked := s.chunkedReq != nil && !slices.Contains(a.canRunList, s.chunkedReq)
	// Get requests from the waiting queue to a new prefill batch.
	candidates := s.waiting
	if s.bounded.active {
		// Only the members of the bounded batch are visited (admission_candidates); no request here
		// is skipped for a temporary prerequisite, so the fallback batch is never exposed.
		candidates = slices.Clone(s.bounded.members)
	}
	if s.hybrid != nil {
		// Take the state slots the matches will need ahead, one pass over the queue (scheduler.py:4784-4786).
		s.hybrid.Mamba.AllocGroupBegin(len(s.waiting))
	}
	for _, r := range candidates {
		// A spent pass budget admits no one, even before the first candidate: the resumed chunk or
		// the mixed decode rows can spend it.
		if chunkParked || a.budgetState() == Other {
			break
		}
		runningBS = len(running.Reqs)
		held := 0
		for _, c := range a.canRunList {
			if c.C.KV.ReqPoolIdx != nil {
				held++
			}
		}
		if len(a.canRunList) >= s.allocatableReqs(runningBS, held) {
			running.BatchIsFull = true
		}
		if running.BatchIsFull && (!s.cfg.EnablePriorityPreemption || !a.preemptToSchedule(r)) {
			break
		}
		s.initNextRoundInput(r, true)
		res := a.addOneReq(r, s.chunkedReq != nil)
		if res != Continue {
			if res == NoToken {
				// Set batch_is_full after making sure there are requests that can be served.
				running.BatchIsFull = len(a.canRunList) > 0 || !running.IsEmpty()
			}
			// Revert the matched state slot to avoid a leak, if the request is not added.
			if n := len(a.canRunList); n == 0 || a.canRunList[n-1] != r {
				s.dropUnadmittedMatch(r)
			}
			break
		}
	}
	if s.hybrid != nil {
		s.hybrid.Mamba.AllocGroupEnd()
	}
	// Update waiting queue.
	if len(a.canRunList) == 0 {
		for _, r := range a.preemptList {
			s.preemptedSinceTake = append(s.preemptedSinceTake, r.RID())
			s.addRequestToQueue(r)
		}
		return nil, running
	}
	admitted := map[*Req]bool{}
	for _, r := range a.canRunList {
		admitted[r] = true
	}
	var rest []*Req
	for _, r := range s.waiting {
		if !admitted[r] {
			rest = append(rest, r)
		}
	}
	s.waiting = rest
	for _, r := range a.preemptList {
		s.preemptedSinceTake = append(s.preemptedSinceTake, r.RID())
		s.addRequestToQueue(r)
	}
	if a.newChunkedReq != nil {
		if s.chunkedReq != nil {
			panic("a second chunked request")
		}
		s.chunkedReq = a.newChunkedReq
	}
	if s.chunkedReq != nil {
		s.chunkedReq.InflightMiddleChunks++
	}
	nb := &Batch{Reqs: a.canRunList, ChunkedReq: s.chunkedReq}
	nb.ContainsLastPrefillChunk = s.chunkedReq == nil || len(a.canRunList) != 1
	s.readyToLoadHostCache(nb)
	nb.PrepareForExtend(s)
	nb.Prefill = s.prefillStats(a, running)

	// Mixed-style chunked prefill.
	if s.cfg.IsMixedChunk && !running.IsEmpty() {
		finishing := s.reqsFinishingInflight(running)
		running.FilterBatch(finishing)
		if len(finishing) > 0 {
			running.BatchIsFull = false
		}
		// The prefill admitted above may leave no KV room for the decode rows. They then sit out
		// this step and decode on the next decode step, which fits them.
		if !running.IsEmpty() && running.CheckDecodeMem(s, nil) {
			running.PrepareForDecode(s)
			nb.MixWithRunning(s, running)
			nb.DecodingReqs = slices.Clone(running.Reqs)
			running = &Batch{BatchIsFull: running.BatchIsFull}
		}
	}
	return nb, running
}

// updateRunningBatch is update_running_batch (:4459-4560): retract if the decode step does not
// fit, then prepare it.
func (s *Scheduler) updateRunningBatch(b *Batch) *Batch {
	initial := b.Size()
	finishing := s.reqsFinishingInflight(b)
	b.FilterBatch(finishing)
	if b.IsEmpty() {
		b.BatchIsFull = false
		return b
	}
	retract := !b.CheckDecodeMem(s, nil)
	if retract && len(finishing) > 0 {
		// The queued result frees the finishing requests' KV at the end of this step; decode the
		// rest next step instead of retracting them (:4472-4477).
		b.BatchIsFull = false
		return nil
	}
	if retract && s.pd != nil {
		// Decode retraction restores the KV from a backup backend (retraction_backup, arg_groups/fields/disagg.py:92-108@c4af57ff).
		panic(refusedAt("decode KV exhaustion needs retraction, which is not modelled: the decode node's KV pool cannot take "+
			"the next decode step of its running requests, and SGLang would retract one to its retraction backup", ""))
	}
	if retract {
		retracted, ratio := b.RetractDecode(s)
		s.numRetracted = len(retracted)
		for _, r := range retracted {
			s.preemptedSinceTake = append(s.preemptedSinceTake, r.RID())
		}
		s.newTokenRatio.current = ratio
		for _, r := range retracted {
			s.addRequestToQueue(r)
		}
	} else {
		s.newTokenRatio.current = max(s.newTokenRatio.current-s.cfg.NewTokenRatio.Decay, s.cfg.NewTokenRatio.Min)
	}
	if b.Size() < initial {
		b.BatchIsFull = false
	}
	if b.IsEmpty() {
		return b
	}
	b.PrepareForDecode(s)
	return b
}

// Forward is what one forward pass was asked to run (the oracle's batch_record).
type Forward struct {
	Mode            Mode     `json:"mode"`
	BatchSize       int      `json:"batch_size"`
	SeqLens         []int    `json:"seq_lens"`
	ExtendSeqLens   []int    `json:"extend_seq_lens,omitempty"`
	ExtendPrefixLen []int    `json:"extend_prefix_lens,omitempty"`
	RIDs            []string `json:"rids"`
	ReqPoolIndices  []int    `json:"req_pool_indices"`
	Chunked         *string  `json:"chunked"`
	Decoding        []string `json:"decoding"`
	AvailableTokens int      `json:"available_tokens"`
	// Mamba is the tracking arrays of the pass, under a hybrid model.
	Mamba *MambaBatch `json:"mamba_batch,omitempty"`
}

// RunningReq is a running request as the state records it.
type RunningReq struct {
	RID         string `json:"rid"`
	OutputLen   int    `json:"output_len"`
	KVCommitted int    `json:"kv_committed"`
	KVAllocated int    `json:"kv_allocated"`
	PrefixLen   int    `json:"prefix_len"`
}

// State is what the scheduler holds between two loop iterations.
type State struct {
	Waiting         []string     `json:"waiting"`
	Running         []RunningReq `json:"running"`
	BatchIsFull     bool         `json:"batch_is_full"`
	Chunked         *string      `json:"chunked"`
	AvailableTokens int          `json:"available_tokens"`
	Evictable       int          `json:"evictable"`
	Protected       int          `json:"protected"`
	ReqPoolAvail    int          `json:"req_pool_available"`
	NewTokenRatio   float64      `json:"new_token_ratio"`
	ForwardCt       int          `json:"forward_ct"`
	ProcessedTokens int          `json:"processed_tokens"`
	// Mamba is the recurrent state held, under a hybrid model.
	Mamba *MambaState `json:"mamba,omitempty"`
	// PD is the P/D state of a prefill or decode node.
	PD *PDState `json:"pd,omitempty"`
}

// StepRecord is one loop iteration.
type StepRecord struct {
	Forwards []Forward `json:"forwards"`
	Finished []string  `json:"finished"`
	After    State     `json:"after"`
	// Reports are the calls the metrics reporter received this step, in order (EnableMetrics).
	Reports []Report `json:"reports,omitempty"`
	// Sends, Metadata and Polls are the calls a P/D node's backend saw, in call order.
	Sends    []SendRecord     `json:"sends,omitempty"`
	Metadata []MetadataRecord `json:"metadata,omitempty"`
	Polls    []PollRecord     `json:"polls,omitempty"`
}

func ridOrNil(r *Req) *string {
	if r == nil {
		return nil
	}
	id := r.RID()
	return &id
}

// runBatch is run_batch (:4614-4900) with the model replaced: it counts the pass, and every
// request's next token is the scenario's.
func (s *Scheduler) runBatch(b *Batch) Forward {
	s.forwardCt++
	// The counter that HRRN and shortest-prefill-first age by counts the tokens extend batches
	// compute. A batch reused for decode keeps its stale ExtendNumTokens, so only extend batches count
	// (_on_step_launch, scheduler.py:5167-5181@c4af57ff).
	if (b.Mode == Extend || b.Mode == Mixed) && b.ExtendNumTokens > 0 {
		s.processedTokens += b.ExtendNumTokens
	}
	mode := b.Mode
	if mode == Decode && s.cfg.speculative() {
		mode = TargetVerify
	}
	f := Forward{Mode: mode, BatchSize: b.Size(), SeqLens: slices.Clone(b.SeqLens),
		ReqPoolIndices: slices.Clone(b.ReqPoolIndices), Chunked: ridOrNil(b.ChunkedReq),
		AvailableTokens: s.alloc.AvailableSize()}
	for _, r := range b.Reqs {
		f.RIDs = append(f.RIDs, r.RID())
	}
	if s.hybrid != nil {
		if mode == TargetVerify {
			f.Mamba = b.specVerifyRecord(s)
		} else {
			f.Mamba = b.Mamba.record()
		}
	}
	if b.Mode == Extend || b.Mode == Mixed {
		f.ExtendSeqLens = slices.Clone(b.ExtendLens)
		f.ExtendPrefixLen = slices.Clone(b.PrefixLens)
	}
	if b.DecodingReqs != nil {
		f.Decoding = []string{}
		for _, r := range b.DecodingReqs {
			f.Decoding = append(f.Decoding, r.RID())
		}
	}
	return f
}

// processBatchResult is process_batch_result (:5074-5110): a decode pass or an extend pass.
func (s *Scheduler) processBatchResult(b *Batch) {
	if b.Mode == Decode {
		s.processDecode(b)
	} else {
		s.processPrefill(b)
	}
}

func (s *Scheduler) noteFinished(r *Req) {
	s.finishedThisStep = append(s.finishedThisStep, r.RID())
	if s.pd != nil {
		s.pdFinished = append(s.pdFinished, FinishedReq{ID: r.RID(), Reason: r.FinishedReason, Output: len(r.C.OutputIDs),
			ScriptEnded: len(r.Script) > 0 && len(r.C.OutputIDs) >= len(r.Script)})
		delete(s.pdByRID, r.RID())
	}
}

// processPrefill is process_batch_result_prefill (batch_result_processor.py:258-515).
func (s *Scheduler) processPrefill(b *Batch) {
	s.alloc.FreeGroupBegin()
	for _, r := range b.Reqs {
		if (r.Finished() && r.InflightMiddleChunks <= 0) || r.IsRetracted {
			continue
		}
		if r.InflightMiddleChunks <= 0 {
			r.C.OutputIDs = append(r.C.OutputIDs, s.tokenFor(r))
			r.UpdateFinishState(s.cfg.EOSTokenIDs)
			if r.Finished() {
				s.noteFinished(r)
				s.releaseKVCache(r, true)
			} else if b.DecodingReqs == nil || !slices.Contains(b.DecodingReqs, r) {
				s.checkpointKVCache(r)
			}
		} else {
			r.InflightMiddleChunks--
		}
	}
	s.alloc.FreeGroupEnd()
	if s.cfg.EnableMetrics || s.cfg.EnableKVEvents {
		s.reportPrefill(b)
	}
}

// processDecode is process_batch_result_decode (batch_result_processor.py:952-1109).
func (s *Scheduler) processDecode(b *Batch) {
	if s.cfg.speculative() {
		s.processSpecDecode(b)
		return
	}
	s.alloc.FreeGroupBegin()
	for i, r := range b.Reqs {
		if r.Finished() || r.IsRetracted {
			// A row that finished (or was retracted) while this pass ran reappears for one tick;
			// release_kv_cache already freed its over-allocated tokens (:1022-1027). Without
			// overlap only an external end (Finish) can make a row of the pass finished.
			continue
		}
		r.C.OutputIDs = append(r.C.OutputIDs, s.tokenFor(r))
		r.UpdateFinishState(s.cfg.EOSTokenIDs)
		s.mambaDecodeResult(b, i, r)
		if r.Finished() {
			s.noteFinished(r)
			s.releaseKVCache(r, true)
		}
	}
	s.alloc.FreeGroupEnd()
	if s.cfg.EnableMetrics || s.cfg.EnableKVEvents {
		s.reportDecode(b)
	}
}

// processSpecDecode is the result of a verify pass (process_batch_result_decode with spec-v2
// results, batch_result_processor.py:952-1109, and _resolve_spec_v2_tokens, eagle_worker_v2.py@297e54fd):
// a request takes the drafts the verify accepted and the token the target samples after them, and
// commits that many positions. update_finish_state then ends it at the first stop token or at its
// length budget; the tokens past that are not its output, and their KV is released with the rest
// that lies past the owned length.
func (s *Scheduler) processSpecDecode(b *Batch) {
	s.alloc.FreeGroupBegin()
	drafts := s.cfg.SpecNumDraftTokens - 1
	for i, r := range b.Reqs {
		if r.Finished() || r.IsRetracted {
			continue
		}
		accepted := min(max(s.acceptedDrafts(r.RID()), 0), drafts)
		acceptLen := accepted + 1
		appended := 0
		for appended < acceptLen && !r.Finished() {
			r.C.OutputIDs = append(r.C.OutputIDs, s.tokenFor(r))
			r.UpdateFinishState(s.cfg.EOSTokenIDs)
			appended++
		}
		r.OverAccepted += acceptLen - appended
		r.C.KV.KVCommittedLen += acceptLen
		s.mambaSpecResult(b, i, r, accepted)
		if r.Finished() {
			s.noteFinished(r)
			s.releaseKVCache(r, (s.hybrid == nil || !s.cfg.Mamba.Lazy || !r.NoLazyCheckpoint))
		}
	}
	s.alloc.FreeGroupEnd()
	if s.cfg.EnableMetrics || s.cfg.EnableKVEvents {
		s.reportDecode(b)
	}
}

// onIdle is on_idle (:5241-5335) when the scheduler is fully idle: the events are published and
// new_token_ratio resets.
func (s *Scheduler) onIdle() {
	s.publishKVEvents(nil)
	s.newTokenRatio.current = s.cfg.NewTokenRatio.Init
}

// Step runs one iteration of event_loop_normal (scheduler.py:2026-2059), or of event_loop_overlap
// (:2061-2134) when overlap scheduling is on, with the given arrivals.
// A refused feature is returned as an error wrapping ErrRefused.
func (s *Scheduler) Step(arrivals []Arrival) (rec StepRecord, err error) {
	if s.pd != nil {
		return rec, fmt.Errorf("sched: a %s node runs StepPrefill or StepDecode", s.pd.mode)
	}
	if s.pp != nil {
		return rec, fmt.Errorf("sched: a pipeline-parallel scheduler runs Launch and Complete, not Step (%s)", PPRefusal)
	}
	defer func() {
		if p := recover(); p != nil {
			if rf, ok := p.(refusal); ok {
				err = fmt.Errorf("%w: %s", ErrRefused, rf.Error())
				return
			}
			panic(p)
		}
	}()
	s.finishedThisStep = nil
	s.reports = nil
	for _, a := range arrivals {
		s.handleGenerateRequest(a)
	}
	var batch *Batch
	if s.cfg.EnableOverlap {
		batch = s.overlapIteration(&rec)
	} else {
		batch = s.nextBatch()
		if batch != nil {
			rec.Forwards = append(rec.Forwards, s.runBatch(batch))
			s.processBatchResult(batch)
		} else if s.isFullyIdle() {
			s.onIdle()
		}
	}
	s.last = batch
	rec.Finished = s.finishedThisStep
	rec.Reports = s.reports
	rec.After = s.State()
	s.step++
	return rec, nil
}

// State reads what the scheduler holds now.
func (s *Scheduler) State() State {
	running := s.running
	if s.pp != nil {
		running = &Batch{Reqs: s.ppRunning(), BatchIsFull: s.pp.running[s.pp.ptr].BatchIsFull}
	}
	st := State{BatchIsFull: running.BatchIsFull, Chunked: ridOrNil(s.chunkedReq),
		AvailableTokens: s.alloc.AvailableSize(), Evictable: s.tree.EvictableSize(),
		Protected: s.tree.ProtectedSize(), ReqPoolAvail: s.pool.AvailableSize(),
		NewTokenRatio: s.newTokenRatio.current, ForwardCt: s.forwardCt, ProcessedTokens: s.processedTokens,
		Waiting: []string{}, Running: []RunningReq{}}
	for _, r := range s.waiting {
		st.Waiting = append(st.Waiting, r.RID())
	}
	for _, r := range running.Reqs {
		st.Running = append(st.Running, RunningReq{r.RID(), len(r.C.OutputIDs) + r.OverAccepted, r.C.KV.KVCommittedLen,
			r.C.KV.KVAllocatedLen, r.C.PrefixLen})
	}
	if s.hybrid != nil {
		st.Mamba = s.mambaState()
	}
	st.PD = s.pdStateOf()
	return st
}

// acceptedDrafts is the drafts the verify pass accepted for a request: the engine's statement, or the
// replay's.
func (s *Scheduler) acceptedDrafts(rid string) int {
	if n, ok := s.accepted[rid]; ok || s.AcceptedFor == nil {
		return n
	}
	return s.AcceptedFor(rid)
}
