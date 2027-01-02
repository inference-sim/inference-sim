// Package cluster provides multi-replica cluster simulation capabilities.
//
// This package wraps the single-instance simulator (sim.Simulator) to enable
// multi-replica coordination via ClusterSimulator.
package cluster

import (
	"fmt"
	"sort"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"

	"github.com/inference-sim/inference-sim/sim"
)

// InstanceID uniquely identifies a simulator instance within a cluster.
// Uses distinct type (not alias) to prevent accidental string mixing.
type InstanceID string

// InstanceSimulator is one engine instance in a cluster: its engine, reached through
// blis-schemas' engine.Engine contract (sim.EngineDriver), and the cluster's lifecycle and
// placement state for it. It is the interception point for cluster-level coordination.
//
// Thread-safety: NOT thread-safe. All methods must be called from the same goroutine.
type InstanceSimulator struct {
	// onTransition, when set, is called after every lifecycle transition.
	onTransition func(*InstanceSimulator)
	id           InstanceID
	// drv is the instance's engine, driven through blis-schemas' engine.Engine contract: the
	// engine its release builds (engines/vllm/core/vllm for vLLM, engines/sglang for SGLang).
	// nil only for an instance a test builds with no engine.
	drv    *sim.EngineDriver
	hasRun bool

	// Phase 1A: lifecycle and placement fields.
	// All zero-value safe (backward-compatible with no-node-pool mode).
	Model            string            // target model identifier (empty = default/single-model)
	State            sim.InstanceState // lifecycle state; empty = untracked (backward-compat)
	warmUpRemaining  int               // requests remaining in warm-up phase; 0 = no warm-up
	warmUpRequestIDs []string          // IDs of requests served during warm-up (for TTFT factor)
	nodeID           string            // primary node this instance is placed on (empty = unplaced). For a multi-node TP instance (#1529) this is only the lowest-index node; the full node set is PlacementManager.distinctNodesForGPUs(allocatedGPUIDs).
	allocatedGPUIDs  []string          // GPU IDs allocated to this instance (spans >1 node for multi-node TP)
	endpointTopology EndpointTopology  // captured at placement; never inferred from the primary nodeID
	gpu              string            // GPU type used for this instance (set from pool gpu_type, or config.GPU)

	// Phase 1C: hardware variant fields (set at placement time in cluster.go).
	// Read by buildClusterState() into InstanceStatus for the autoscaler Collector.
	// GPUType is available via inst.GPU(); TPDegree and CostPerHour are autoscaler-specific.
	TPDegree    int     // tensor-parallel degree; 0 = unplaced/unknown
	CostPerHour float64 // $/hr from NodePool.CostPerHour; 0 = unplaced/free tier

	// maxNumSeqs stores the instance's configured MaxNumSeqs at construction time.
	// Exposed via MaxBatchSize() for the autoscaler pipeline.
	maxNumSeqs int64
}

// NewEngineInstance creates an InstanceSimulator whose engine is reached through the
// engine.Engine contract (sim.EngineDriver), with its configuration's GPU and MaxNumSeqs.
func NewEngineInstance(id InstanceID, cfg sim.InstanceConfig, drv *sim.EngineDriver) *InstanceSimulator {
	return &InstanceSimulator{id: id, drv: drv, gpu: cfg.GPU, maxNumSeqs: cfg.MaxNumSeqs}
}

// GPU returns the GPU type this instance was constructed with.
// When NodePools are configured, this reflects the pool's gpu_type (authoritative).
// When NodePools are absent, this reflects config.GPU (the CLI flag).
func (i *InstanceSimulator) GPU() string { return i.gpu }

// gpusHeld is the GPUs the instance occupies: those its node pool allocated to it, else its
// tensor-parallel degree when it was not placed through a pool.
func (i *InstanceSimulator) gpusHeld() int {
	if len(i.allocatedGPUIDs) > 0 {
		return len(i.allocatedGPUIDs)
	}
	return i.TPDegree
}

// Run executes the simulation to completion.
// Delegates directly to wrapped Simulator.Run().
//
// Postconditions:
//   - Metrics() returns populated metrics
//   - Clock() returns final simulation time
//
// Panics if called more than once (run-once semantics).
func (i *InstanceSimulator) Run() {
	if i.hasRun {
		panic("InstanceSimulator.Run() called more than once")
	}
	i.hasRun = true
	i.drv.Run()
}

// ID returns the instance identifier.
func (i *InstanceSimulator) ID() InstanceID {
	return i.id
}

// Clock returns the current simulation clock (in ticks).
func (i *InstanceSimulator) Clock() int64 {
	return i.drv.Clock
}

// Metrics returns the simulation metrics.
// Returns pointer to wrapped Simulator's Metrics (not a copy).
func (i *InstanceSimulator) Metrics() *sim.Metrics {
	return i.drv.Metrics
}

// Horizon returns the simulation horizon (in ticks).
func (i *InstanceSimulator) Horizon() int64 {
	return i.drv.Horizon
}

// PostDecodeFixedOverhead returns the fixed per-request post-decode overhead (µs)
// from the instance's underlying latency model. Used by detectDecodeCompletions
// to stamp parent.CompletionTime with the correct client-visible completion time.
func (i *InstanceSimulator) PostDecodeFixedOverhead() int64 {
	return i.drv.PostDecodeFixedOverhead()
}

// InjectRequest delegates to sim.InjectArrival. Panics if called after Run().
func (i *InstanceSimulator) InjectRequest(req *sim.Request) {
	if i.hasRun {
		panic("InstanceSimulator.InjectRequest() called after Run()")
	}
	i.drv.InjectArrival(req)
}

// HasPendingEvents returns true if the instance has pending events.
func (i *InstanceSimulator) HasPendingEvents() bool {
	return i.drv.HasPendingEvents()
}

// WakesPastHorizon reports whether the instance's engine next asks to be woken after the
// horizon (sim.EngineDriver.WakesPastHorizon).
func (i *InstanceSimulator) WakesPastHorizon() bool {
	return i.drv != nil && i.drv.WakesPastHorizon()
}

// PeekNextEventTime returns the timestamp of the earliest pending event.
// Caller MUST check HasPendingEvents() first; panics on empty queue.
func (i *InstanceSimulator) PeekNextEventTime() int64 {
	return i.drv.PeekNextEventTime()
}

// HeadIsNoop reports whether the earliest pending event does no work when processed (a superseded
// wake or a completed request's timeout). Caller MUST check HasPendingEvents() first.
func (i *InstanceSimulator) HeadIsNoop() bool {
	return i.drv.HeadIsNoop()
}

// ProcessNextEvent pops and executes the earliest event, returning it.
// Caller MUST check HasPendingEvents() first; panics on empty queue.
func (i *InstanceSimulator) ProcessNextEvent() sim.Event {
	return i.drv.ProcessNextEvent()
}

// StallErr is the progress watchdog's error for this instance's engine, nil while it makes
// progress (sim.EngineDriver.StallErr, SIM-7).
func (i *InstanceSimulator) StallErr() error { return i.drv.StallErr() }

// Refusal is the refusal that ended this instance's engine mid-run, nil while it ran to the horizon
// (sim.EngineDriver.Refusal).
func (i *InstanceSimulator) Refusal() *sim.EngineRefusal {
	if i.drv == nil {
		return nil
	}
	return i.drv.Refusal()
}

// Finalize sets SimEndedTime, captures KV metrics, and logs completion.
func (i *InstanceSimulator) Finalize() {
	i.drv.Finalize()
}

// QueueDepth returns the number of requests in the wait queue.
func (i *InstanceSimulator) QueueDepth() int {
	return i.drv.QueueDepth()
}

// BatchSize returns the number of requests in the running batch, or 0 if nil.
func (i *InstanceSimulator) BatchSize() int {
	return i.drv.BatchSize()
}

// ResidentAdapterIDs returns the ids of LoRA adapters currently resident on this
// instance, or nil when the LoRA subsystem is inert.
func (i *InstanceSimulator) ResidentAdapterIDs() []string {
	if i.drv == nil {
		return nil
	}
	return i.drv.ResidentAdapterIDs()
}

// KVUtilization returns the fraction of KV cache blocks in use.
// Returns 0 when TotalCapacity is 0 to avoid division by zero (R11 defensive guard).
func (i *InstanceSimulator) KVUtilization() float64 {
	s := i.drv.Snapshot()
	if s.KVBlocksTotal <= 0 {
		return 0
	}
	return float64(s.KVBlocksUsed) / float64(s.KVBlocksTotal)
}

// FreeKVBlocks returns the number of free KV cache blocks.
func (i *InstanceSimulator) FreeKVBlocks() int64 {
	s := i.drv.Snapshot()
	return s.KVBlocksTotal - s.KVBlocksUsed
}

// CacheHitRate returns the cumulative cache hit rate.
func (i *InstanceSimulator) CacheHitRate() float64 {
	return i.drv.Metrics.PromptCacheHitRate()
}

// TotalKvCapacityTokens returns total KV cache capacity in tokens.
// Returns 0 for an instance with no engine, or when the engine's pool is empty.
// Loading instances have correct non-zero capacity from construction: the engine is built
// with its KV pool before any lifecycle transition.
func (i *InstanceSimulator) TotalKvCapacityTokens() int64 {
	if i.drv == nil {
		return 0
	}
	s := i.drv.Snapshot()
	return s.KVBlocksTotal * int64(s.KVBlockSize)
}

// ReportedKVCapacityTokens is the KV cache size the instance's engine reports in vLLM's own
// definition (reportedKVTokens), for the Result's kv_capacity_tokens_per_replica. An engine that
// reports none gives TotalKvCapacityTokens, the pool's blocks x block size. The scheduler, the
// autoscaler and the saturation analyzer keep reading TotalKvCapacityTokens, which is the pool.
func (i *InstanceSimulator) ReportedKVCapacityTokens() int64 {
	if i.drv == nil {
		return 0
	}
	if t, ok := reportedKVTokens(i.drv.Engine()); ok {
		return t
	}
	return i.TotalKvCapacityTokens()
}

// KvTokensInUse returns current KV cache occupancy in tokens.
// Returns 0 when the KV cache is not yet initialized.
func (i *InstanceSimulator) KvTokensInUse() int64 {
	if i.drv == nil {
		return 0
	}
	s := i.drv.Snapshot()
	return s.KVBlocksUsed * int64(s.KVBlockSize)
}

// TotalKVBlocks returns the total number of KV cache blocks for this instance.
func (i *InstanceSimulator) TotalKVBlocks() int64 {
	if i.drv == nil {
		return 0
	}
	return i.drv.Snapshot().KVBlocksTotal
}

// PerRankKVBlocks returns one data-parallel rank's usable KV cache blocks for this instance.
// An instance holding a multi-rank DP group sums KVBlocksTotal across its ranks in Snapshot(),
// so this divides by the group's rank count.
func (i *InstanceSimulator) PerRankKVBlocks() int64 {
	if i.drv == nil {
		return 0
	}
	n := i.drv.Snapshot().KVBlocksTotal
	if r, ok := i.drv.Engine().(interface{ Ranks() int }); ok && r.Ranks() > 1 {
		return n / int64(r.Ranks())
	}
	return n
}

// PreemptionCount returns the cumulative number of preemption events on this instance.
func (i *InstanceSimulator) PreemptionCount() int64 {
	return i.Metrics().PreemptionCount
}

// InstanceLatencyStats holds cumulative averages of per-instance latency and throughput from completed requests.
// Units: TTFT and ITL are in microseconds (ticks = µs in the simulator clock).
// DispatchRate is in req/s; AvgInTokens and AvgOutTokens are per-request averages.
// All fields are zero when no requests have completed.
type InstanceLatencyStats struct {
	TTFT         float64 // µs
	ITL          float64 // µs
	DispatchRate float64 // req/s
	AvgInTokens  float64
	AvgOutTokens float64
}

// LatencyStats returns aggregate latency and throughput statistics from completed requests.
// All fields are 0 when no requests have completed.
// TTFT and ITL are in microseconds; DispatchRate is in req/s.
func (i *InstanceSimulator) LatencyStats() InstanceLatencyStats {
	if i.drv == nil {
		return InstanceLatencyStats{}
	}
	m := i.Metrics()
	if m == nil || m.CompletedRequests == 0 {
		return InstanceLatencyStats{}
	}
	n := float64(m.CompletedRequests)

	// DispatchRate: when simulation has ended, use SimEndedTime as the denominator
	// (exact throughput, matches ResponsesPerSec in metrics.go:SaveResults).
	// Mid-simulation fallback: span between first and last completion time (growing window —
	// rate decreases over time even at steady throughput). Final fallback: current clock.
	// INV-6 note: min/max reduction is order-independent (unlike float sums), so this map
	// range is exempt from the R2 sort requirement.
	var minCT, maxCT float64
	first := true
	for _, ct := range m.RequestCompletionTimes {
		if first || ct < minCT {
			minCT = ct
		}
		if first || ct > maxCT {
			maxCT = ct
		}
		first = false
	}
	var dispatchRate float64
	if m.SimEndedTime > 0 {
		dispatchRate = n / (float64(m.SimEndedTime) / 1e6)
	} else if span := maxCT - minCT; span > 0 {
		dispatchRate = n / (span / 1e6)
	} else if clockUs := i.Clock(); clockUs > 0 {
		dispatchRate = n / (float64(clockUs) / 1e6)
	}

	// Compute ITL from RequestITLs (per-request average ITL in µs).
	// Sort keys before accumulating to satisfy INV-6 determinism (R2).
	// ITLSum is never populated by the simulator; RequestITLs is the authoritative source.
	reqIDs := make([]string, 0, len(m.RequestE2Es))
	for id := range m.RequestE2Es {
		reqIDs = append(reqIDs, id)
	}
	sort.Strings(reqIDs)
	// TTFT is derived from the same per-request samples (DEV-9): each completed request's
	// entry in RequestTTFTs, which has no separate accumulator to drift from it (P/D preemption is a state of the request machine, sim/fate.go, ae551d14).
	var itlSum, ttftSum float64
	itlCount := 0
	for _, id := range reqIDs {
		if itl, ok := m.RequestITLs[id]; ok {
			itlSum += itl
			itlCount++
		}
		ttftSum += m.RequestTTFTs[id]
	}
	// A request with fewer than two output tokens has no ITL (#1894): the mean is over those
	// that do.
	itlMean := 0.0
	if itlCount > 0 {
		itlMean = itlSum / float64(itlCount)
	}

	return InstanceLatencyStats{
		TTFT:         ttftSum / n,
		ITL:          itlMean,
		DispatchRate: dispatchRate,
		AvgInTokens:  float64(m.TotalInputTokens) / n,
		AvgOutTokens: float64(m.TotalOutputTokens) / n,
	}
}

// LatencyTotals returns the instance's cumulative completed-request totals (the windowed collector
// differences them between ticks). The per-request samples are summed in sorted order (R2).
func (i *InstanceSimulator) LatencyTotals() LatencyTotals {
	if i.drv == nil {
		return LatencyTotals{}
	}
	m := i.Metrics()
	if m == nil || m.CompletedRequests == 0 {
		return LatencyTotals{}
	}
	// TTFT is summed over every completed request, ITL over those that have a sample: a request
	// with fewer than two output tokens has a TTFT and no ITL (#1894), as LatencyStats counts them.
	ids := make([]string, 0, len(m.RequestE2Es))
	for id := range m.RequestE2Es {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	t := LatencyTotals{Completed: m.CompletedRequests, InTokens: int64(m.TotalInputTokens), OutTokens: int64(m.TotalOutputTokens)}
	for _, id := range ids {
		t.TTFTSumUs += m.RequestTTFTs[id]
		if itl, ok := m.RequestITLs[id]; ok {
			t.ITLSumUs += itl
			t.ITLCount++
		}
	}
	return t
}

// MaxBatchSize returns the simulator's configured maximum number of concurrent requests
// (BatchConfig.MaxNumSeqs). Returns 0 when the instance has no underlying simulator.
func (i *InstanceSimulator) MaxBatchSize() int {
	if i.drv == nil {
		return 0
	}
	return int(i.maxNumSeqs)
}

// InjectRequestOnline injects a request during the event loop (online routing mode).
// Unlike InjectRequest, this does NOT check hasRun, allowing injection during simulation.
func (i *InstanceSimulator) InjectRequestOnline(req *sim.Request, eventTime int64) {
	i.drv.InjectArrivalAt(req, eventTime)
}

// IsRoutable returns true if this instance should appear in routing snapshots.
// Active and WarmingUp instances are routable.
// When State is empty (no lifecycle tracking), all instances are treated as routable
// for backward compatibility with pre-Phase-1A cluster tests.
func (i *InstanceSimulator) IsRoutable() bool {
	switch i.State {
	case sim.InstanceStateActive, sim.InstanceStateWarmingUp:
		return true
	case "": // untracked — backward-compat
		return true
	default:
		return false
	}
}

// HasSim returns true if the instance has an underlying simulator (false in test-only scenarios).
func (i *InstanceSimulator) HasSim() bool {
	return i.drv != nil
}

// IsWarmingUp returns true if the warm-up TTFT penalty should be applied.
func (i *InstanceSimulator) IsWarmingUp() bool {
	return i.State == sim.InstanceStateWarmingUp && i.warmUpRemaining > 0
}

// RecordWarmUpRequest marks a request ID as having been served during warm-up.
// Called at routing time when the instance IsWarmingUp(). The TTFT for these
// requests will be multiplied by WarmUpTTFTFactor in aggregateMetrics().
func (i *InstanceSimulator) RecordWarmUpRequest(reqID string) {
	i.warmUpRequestIDs = append(i.warmUpRequestIDs, reqID)
}

// WarmUpRequestIDs returns the IDs of requests that were routed during warm-up.
func (i *InstanceSimulator) WarmUpRequestIDs() []string {
	return i.warmUpRequestIDs
}

// clearWarmUpRequestIDs frees the warm-up request ID slice after the TTFT factor
// has been applied in aggregateMetrics(), preventing unbounded memory growth.
func (i *InstanceSimulator) clearWarmUpRequestIDs() {
	i.warmUpRequestIDs = nil
}

// ConsumeWarmUpRequest decrements the warm-up counter.
// When it reaches zero, automatically transitions WarmingUp → Active.
func (i *InstanceSimulator) ConsumeWarmUpRequest() {
	if i.warmUpRemaining <= 0 {
		return
	}
	i.warmUpRemaining--
	if i.warmUpRemaining == 0 && i.State == sim.InstanceStateWarmingUp {
		i.TransitionTo(sim.InstanceStateActive)
	}
}

// validInstanceTransitions maps valid source → target pairs for instance lifecycle.
// This table IS INV-14 (see .github/agent-prompts/standards/invariants.md#inv-14): the
// legal edge set, which is also monotone — every edge advances the instance along
// Scheduling < Loading < WarmingUp < Active < Draining < Terminated and none regresses.
// Adding a backward edge here fails TestInstanceStateMachine_NoBackwardTransitions.
var validInstanceTransitions = map[sim.InstanceState]map[sim.InstanceState]struct{}{
	sim.InstanceStateScheduling: {sim.InstanceStateLoading: {}, sim.InstanceStateTerminated: {}},
	sim.InstanceStateLoading:    {sim.InstanceStateWarmingUp: {}, sim.InstanceStateActive: {}, sim.InstanceStateTerminated: {}},
	sim.InstanceStateWarmingUp:  {sim.InstanceStateActive: {}, sim.InstanceStateDraining: {}, sim.InstanceStateTerminated: {}},
	sim.InstanceStateActive:     {sim.InstanceStateDraining: {}, sim.InstanceStateTerminated: {}},
	sim.InstanceStateDraining:   {sim.InstanceStateTerminated: {}},
	sim.InstanceStateTerminated: {},
}

// TransitionTo validates and applies an instance state transition. It is the only
// writer of State outside construction, which is what makes validInstanceTransitions
// load-bearing rather than advisory.
//
// Panics on an invalid transition — INV-14 clause 1 (invariant violation per
// Principle V). Initializes State on first call when State is empty: INV-14
// clause 2, the seeding carve-out for runs with lifecycle tracking disabled, so
// clause 1 constrains an instance's second and later transitions.
func (i *InstanceSimulator) TransitionTo(state sim.InstanceState) {
	if i.State == "" {
		// INV-14 clause 2: lifecycle tracking not enabled — accept this one
		// transition unvalidated to seed State. Subsequent calls are validated.
		i.State = state
		return
	}
	targets, ok := validInstanceTransitions[i.State]
	if !ok {
		panic(fmt.Sprintf("TransitionTo %s: unknown source state %q — INV-14 violation", i.id, i.State))
	}
	if _, valid := targets[state]; !valid {
		panic(fmt.Sprintf("TransitionTo %s: invalid transition %q → %q — INV-14 violation", i.id, i.State, state))
	}
	i.State = state
	if i.onTransition != nil {
		i.onTransition(i)
	}
}

// ReleaseReservedKV frees KV blocks previously reserved via ReserveTransferredKV.
// Used when a reservation must be undone (e.g., decode instance transitioned
// to a non-routable state mid-transfer). Safe to call when the request holds
// no blocks.
func (i *InstanceSimulator) ReleaseReservedKV(req *sim.Request, now int64) {
	i.drv.FailRemote(req, now)
}

// ReleaseHeldKV frees the KV blocks a finished request kept past completion
// (sim.Request.RetainKVOnFinish): a P/D prefill sub-request's, once the decode side has pulled
// them (INV-PD-7). The blocks go back to the free list with their prefix hashes, as any
// finished request's do.
func (i *InstanceSimulator) ReleaseHeldKV(req *sim.Request, now int64) {
	if !req.RetainKVOnFinish || req.State != sim.StateCompleted {
		panic(fmt.Sprintf("ReleaseHeldKV %s: request %s is not a finished request that retains its KV",
			i.id, req.ID))
	}
	i.drv.ReleaseHandoff(req, now)
}

// HandoffAt is where this instance's engine says req's held KV sits (engine.Handoff.At), in its
// pool's numbering; nil when it states nothing.
func (i *InstanceSimulator) HandoffAt(req *sim.Request) *plan.Endpoint { return i.drv.HandoffAt(req) }

// HandoffTokens are the prompt tokens this instance's engine says req's prefill computed
// (engine.Handoff.Tokens); 0 when it states none.
func (i *InstanceSimulator) HandoffTokens(req *sim.Request) int { return i.drv.HandoffTokens(req) }

// KVBlocksOf returns the GPU blocks req holds on this instance (the store's own slice).
func (i *InstanceSimulator) KVBlocksOf(req *sim.Request) []int64 {
	return i.drv.HandoffBlocks(req) // the KV its engine holds for the pull (Result.Handoffs)
}

// AbortReservedKV cancels a reservation whose transfer was evicted before it completed at time
// now: its blocks are freed (their hashes were never registered, ReserveTransferredKV), and the
// engine publishes its state after the abort.
func (i *InstanceSimulator) AbortReservedKV(req *sim.Request, now int64) {
	i.drv.AbortRemote(req, now)
}

// InjectDecodeOnline injects a decode sub-request with pre-allocated KV.
// Bypasses the normal ArrivalEvent → QueuedEvent → EnqueueRequest chain to avoid
// the oversized-request guard (KV already allocated) and TotalInputTokens double-counting.
// Registers request in metrics and directly enqueues into wait queue.
// clusterTime is the cluster clock at the time of injection (from KVTransferCompletedEvent).
func (i *InstanceSimulator) InjectDecodeOnline(req *sim.Request, clusterTime int64) {
	// The pull has landed: the engine runs the request from its pulled KV.
	i.drv.Metrics.Requests[req.ID] = sim.NewRequestMetrics(req, float64(req.ArrivalTime)/1e6)
	i.drv.LandRemote(req, clusterTime)
}

// DrainWaitQueue extracts the pending (queued, never started) requests from the instance's
// wait queue, except those keep names, and returns them (sim.EngineDriver.DrainWaiting).
// Used by DrainRedirect to re-inject requests elsewhere.
func (i *InstanceSimulator) DrainWaitQueue(keep func(*sim.Request) bool) []*sim.Request {
	return i.drv.DrainWaiting(i.drv.Clock, keep)
}

// Abandon ends the instance's requests at an IMMEDIATE drain and returns the
// number dropped, excluding admissions that timed out (sim.EngineDriver.Abandon).
func (i *InstanceSimulator) Abandon(now int64) int { return i.drv.Abandon(now) }

// EvictRequest removes a request from this instance due to gateway-level eviction.
// Searches WaitQ first, then RunningBatch. Frees KV blocks if allocated.
// Sets req.State to StateCompleted to prevent dangling TimeoutEvents from double-counting.
// Returns true if found and removed, false otherwise (idempotent for already-completed).
//
// INV-2 (request lifecycle): this is the one semantically anomalous StateCompleted
// write in the codebase — a TOMBSTONE, not a completion. The request produced no
// output and is counted as gatewayEvicted (sim/cluster/cluster_event.go), never via
// the sole CompletedRequests++ in sim/simulator.go. So INV-2's `-> completed` edge
// does not describe this line; reading StateCompleted as "completed" here would
// double-count an evicted request.
func (i *InstanceSimulator) EvictRequest(req *sim.Request, now int64) bool {
	return i.drv.Evict(req, now)
}

// AddRemote hands the instance's engine a decode sub-request whose transfer may start, at now
// (sim.EngineDriver.AddRemote): the engine holds it and starts its pull by its own admission
// rule, from the prefill instance at peer, which computed remoteTokens of the prompt.
func (i *InstanceSimulator) AddRemote(req *sim.Request, peer plan.Endpoint, remoteTokens int, now int64) {
	i.drv.AddRemote(req, peer, remoteTokens, now)
}

// setPullPriced installs the cluster's handling of a pull the instance's engine starts, which the
// driver has already priced.
func (i *InstanceSimulator) setPullPriced(f func(req *sim.Request, pulledTokens, blocks int64, demand kernel.TransferDemand, at int64)) {
	if i.drv != nil {
		i.drv.OnPullPriced = f
	}
}

// setTierPriced installs the cluster's handling of an offload-tier copy the instance's engine starts:
// the copy joins the cluster's link arbiter, and the instance is told when it lands (TierLanded).
func (i *InstanceSimulator) setTierPriced(f func(id engine.TransferID, demand kernel.TransferDemand, at int64)) {
	if i.drv != nil {
		i.drv.OnTierPriced = f
	}
}

// setPeerWritePriced installs the cluster's handling of a WRITE to a peer: it joins the link arbiter.
func (i *InstanceSimulator) setPeerWritePriced(f func(id engine.TransferID, request string, demand kernel.TransferDemand, at int64)) {
	if i.drv != nil {
		i.drv.OnPeerWritePriced = f
	}
}

// tierLanded reports that the instance's tier copy id landed at now.
func (i *InstanceSimulator) tierLanded(id engine.TransferID, now int64) { i.drv.TierLanded(id, now) }

// UsedKVBlocks returns the KV blocks the instance's engine has allocated.
func (i *InstanceSimulator) UsedKVBlocks() int64 {
	return i.drv.Snapshot().KVBlocksUsed
}

// EngineMetricsAt returns the metrics a scrape of this instance's model server at time t sees.
func (i *InstanceSimulator) EngineMetricsAt(t int64) sim.EngineMetrics {
	return i.drv.EngineMetricsAt(t)
}

// CachedBlockHashes returns the hashes of the blocks the instance's prefix cache can serve,
// sorted (nil for a KV cache that does not track them).
func (i *InstanceSimulator) CachedBlockHashes() []string {
	return i.drv.CachedBlockHashes()
}

// CPUBlockHashes returns the hashes of the blocks the instance's CPU KV tier holds, sorted (nil
// without one).
func (i *InstanceSimulator) CPUBlockHashes() []string {
	return i.drv.CPUBlockHashes()
}

// TierBlockHashes returns the hashes of the blocks the secondary KV-offload tiers publishing as
// medium (e.g. "shared_storage" for a filesystem tier) hold, sorted (nil without one).
func (i *InstanceSimulator) TierBlockHashes(name string) []string {
	return i.drv.TierBlockHashes(name)
}

// SetKVEventSink makes the instance's engine publish its KV events (sim.Simulator.SetKVEventSink).
func (i *InstanceSimulator) SetKVEventSink(sink func(at int64, events []sim.KVEvent)) {
	if err := i.drv.SetKVEventSink(sink); err != nil {
		panic(fmt.Sprintf("instance %s: %v", i.id, err))
	}
}

// KVEventsRefusal is why a router cannot index the engine's KV events, nil when it can
// (sim.EngineDriver.KVEventsRefusal).
func (i *InstanceSimulator) KVEventsRefusal() error {
	if i.drv == nil {
		return nil
	}
	return i.drv.KVEventsRefusal()
}

// KVEventsCarryIdentity reports whether the engine's KV events name the adapter of the blocks they
// store (sim.EngineDriver.KVEventsCarryIdentity).
func (i *InstanceSimulator) KVEventsCarryIdentity() bool {
	return i.drv != nil && i.drv.KVEventsCarryIdentity()
}

// HasWork reports whether the engine has running or waiting requests.
func (i *InstanceSimulator) HasWork() bool {
	return i.drv.HasWork()
}

// BusyUntil is when the engine's last executed step ends.
func (i *InstanceSimulator) BusyUntil() int64 {
	return i.drv.BusyUntil()
}

// SetCallbacks installs the engine's first-token and request-done callbacks.
func (i *InstanceSimulator) SetCallbacks(onFirstToken func(*sim.Request, int64), onRequestDone func(*sim.Request, int64) []*sim.Request) {
	i.drv.OnFirstToken = onFirstToken
	i.drv.OnRequestDone = onRequestDone
}

// SetRunStateHook installs the callback that hears each time the engine starts running a
// request or preempts it back to its queue (sim.EngineDriver.OnRunState).
func (i *InstanceSimulator) SetRunStateHook(h func(req *sim.Request, running bool)) {
	i.drv.OnRunState = h
}

// AdapterCapacity returns the adapter cache capacity (vLLM max_cpu_loras), 0 when LoRA is inert.
func (i *InstanceSimulator) AdapterCapacity() int {
	return i.drv.AdapterCapacity()
}

// AdapterBatchLimit returns the maximum number of distinct adapters in one batch.
func (i *InstanceSimulator) AdapterBatchLimit() int { return i.drv.AdapterBatchLimit() }

// AdapterPins is how many of the instance's requests pin each LoRA adapter's resident slot (nil
// when LoRA is inert): an eviction must release its victim's pin (INV-L5).
func (i *InstanceSimulator) AdapterPins() map[string]int { return i.drv.AdapterPins() }

// Driver returns the instance's engine driver, nil for an instance built with no engine. A
// caller that reads an instance's host facts (sim.EngineDriver.HostFacts) or summarizes its
// engine's schedule (sim.SummarizeEngine) reaches the instance's engine through it.
func (i *InstanceSimulator) Driver() *sim.EngineDriver { return i.drv }
