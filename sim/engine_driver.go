// sim/engine_driver.go: the host half of an instance whose engine is reached only through
// blis-schemas' engine.Engine contract (#2021 B3, GOAL.md). The host keeps the clock, the event
// queue, the timeouts and the report; the engine makes every scheduling, KV-cache and output
// decision and prices its own steps.
package sim

import (
	"container/heap"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"sort"
	"strings"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/env"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/metrics"
)

// EngineDriverConfig is the host side of an engine-driven instance.
type EngineDriverConfig struct {
	// PriorityOf is the engine priority of an SLO class, in the engine contract's convention
	// (engine.Request.Priority: lower is more urgent). The driver sends it as the request's
	// Priority; an engine under a priority policy orders its queue and picks its preemption
	// victim by it, and an engine under fcfs ignores it. Nil sends every request at priority 0.
	// The class map lives at the build site (cmd), which knows the run's overrides.
	PriorityOf func(sloClass string) int
	// Environment is the cost model the driver asks what each transfer the engine starts
	// demands of the fabric (design 6.2, 6.3): for every engine.Transfer in a batch's
	// TransfersStarted the driver calls env.DemandFor(Environment, engine.Plan(), t), so an
	// offload-tier copy and a P/D pull are priced by one path, from the Move the engine states.
	// Required by an engine that starts a transfer, which must also implement engine.Planned;
	// an engine that starts none may leave it nil.
	Environment env.Environment
	// Horizon ends the run: no event after it runs.
	Horizon int64
	// PostDecodeFixedOverhead is the host's fixed per-request work at completion, in µs (the
	// latency backend's PostDecodeFixedOverhead), which a completion's end-to-end latency
	// includes, as the compatibility engine's report does.
	PostDecodeFixedOverhead int64
	// OutputTokenProcessingTime is the host's per-emitted-token work in µs (detokenization and
	// streaming), which delays the client's view of a token.
	OutputTokenProcessingTime int64
	// QueueingTime is the host work before a request reaches the engine (tokenization and
	// prompt preprocessing), in µs; nil means none.
	QueueingTime func(req *Request) int64
	// Acceptance is the run's mean draft acceptance rate α in [0, 1], an input the simulator
	// owns (#2021 B3: spec-decode acceptance is an input). A request that verifies drafts in a
	// batch is told how many of them the target accepted (engine.Outcome.Accepted), by the
	// compatibility engine's deterministic carry: a mean of α x drafts per step, no RNG
	// (commitDecodeTokens). Zero accepts none.
	Acceptance float64
	// ResumeGapFromLastToken measures the gap before a preempted request's first token after it
	// resumes from its last token's emission (its arrival plus its TTFT and ITL so far), as the
	// compatibility engine's executeBatchStep does for a resumed prefill; off, from the end of
	// the last step that emitted for it. Only the compatibility engine's contract build sets it.
	ResumeGapFromLastToken bool
	// ScrapeEngineMetrics reads the engine's exported request counts, KV usage,
	// preemptions, LoRA adapters and five vLLM prompt and prefix-cache families
	// at their publication time. In snapshot mode, only engines with a direct
	// counter reader supply the prompt and prefix-cache counts.
	ScrapeEngineMetrics bool
	// ApplyAtStepStart applies a batch's results when its step starts, as the compatibility
	// engine's own host loop does (Simulator.Step executes a whole step at its start, so its
	// completions, first tokens and finishes reach the cluster then, stamped with the step's
	// end): the driver completes the batch at once, passing the step's end, as the contract allows
	// a simulator that applies results at a step's start. Only the compatibility engine's
	// contract build sets it.
	ApplyAtStepStart bool
	// StallSteps is the progress watchdog's limit (SIM-7), for each of its two counts: the run fails
	// when this many engine steps in a row emit no token and finish no request while the engine
	// holds work, or when this many schedules in a row run no forward pass while the engine still
	// asks to be stepped, with no token, finish, landed transfer or new request between them
	// (noteIdle). Zero means DefaultStallSteps.
	StallSteps int
	// StreamInterval is the API server's stream_interval (vllm/config/scheduler.py:313@3b3ffc97):
	// the client is sent a request's tokens in groups, not at every step. Zero and one deliver
	// at every step. Above one, the client sees the first output at once, then a group each time
	// StreamInterval tokens have accumulated since the last, and what is left when the request
	// finishes (RequestState.make_request_output, vllm/v1/engine/output_processor.py:406-425@3b3ffc97,
	// streaming in delta mode). What the client is sent is Request.ClientFirstTokens,
	// ClientITL and ClientChunk at every value, and the Result's itl_* series is read from them. The
	// engine's steps, sampling, TTFT, end-to-end latency and per-step ITL entries (Request.ITL)
	// are as without it.
	StreamInterval int
}

// DefaultStallSteps is the progress watchdog's limit when EngineDriverConfig.StallSteps is
// zero. A step that only computes prefill emits nothing, so the limit is far above the
// chunked-prefill steps of the longest prompt a model serves (a 10M-token prompt in 512-token
// chunks is about 20,000 steps). For schedules that run nothing it is about 1,000 s of an
// engine's 1 ms idle poll with nothing landing and nothing arriving, far above a wait on a
// transfer, which ends with its landing, or a wave's end of dummy steps.
const DefaultStallSteps = 1_000_000

// EngineDriver drives one engine.Engine from the host's event loop. It is the engine.Engine
// counterpart of Simulator: the same events reach it (arrivals, steps, timeouts), and it records
// the same report, but every engine decision is the engine's, through the contract only.
type EngineDriver struct {
	eng engine.Engine
	cfg EngineDriverConfig

	// lastEM is the last metrics state EngineMetricsAt returned and emSeq its publication number
	// (EngineMetrics.Seq); emSeen is false until the first.
	lastEM EngineMetrics
	emSeq  uint64
	emSeen bool

	Clock   int64
	Horizon int64
	Metrics *Metrics

	eventQueue EventQueue
	seqCounter int64

	// reqs are the requests the engine holds, by ID.
	reqs map[string]*driverReq
	// inFlight are the batches scheduled and not yet completed, oldest first, each with when its
	// step ends.
	inFlight []driverBatch
	// gpuFreeAt is when the GPU finishes the last batch scheduled: the next one starts no earlier.
	gpuFreeAt int64
	// stageFreeAt is when each pipeline stage finishes the batch it holds, for an engine that
	// splits its steps by stage (engine.Pipelined); nil for one stage, where gpuFreeAt is the
	// one device's.
	stageFreeAt []int64
	// tierFreeAt is when the engine's offload-tier streams finish the transfers they hold, by
	// stream (direction, and owning rank for a data-parallel group): vLLM's CPU offload worker runs
	// stores and loads on separate handlers, each chaining its own transfers, and each DP rank runs
	// its own OffloadingConnector, so a rank's stream is its own (startTierTransfer, tierStreamOf).
	tierFreeAt map[tierStream]int64
	// tierQueue, tierRunning and tierOf serve a host that shares link capacity among tier copies
	// (OnTierPriced): the copies waiting for their stream, the copy each stream runs, and the
	// stream of each copy in flight.
	tierQueue   map[tierStream][]queuedTier
	tierRunning map[tierStream]bool
	tierOf      map[engine.TransferID]tierStream
	// recentStages are the last pipelined runner steps, newest last, at most one per stage: each
	// one's sampling requests, the requests its schedule freed and when it leaves the last stage
	// (timeBatch's T-pp dependency). Through an engine that counts its runner steps (RunnerSteps)
	// they include the schedules that ran nothing, which advance vLLM's slot ring too.
	recentStages []stagedBatch
	// runnerSteps is the engine's RunnerSteps after its last Schedule.
	runnerSteps int
	// emptyWait is when the slot an empty runner step waited on leaves the last stage: its
	// wait_event holds the main stream, so the next forward starts no earlier (noteEmptyStep).
	emptyWait int64
	// freedPending are the requests the engine finished since its last schedule, which the next
	// schedule's finished_req_ids frees on the runner (model_runner.py:1283-1297@3b3ffc97).
	freedPending map[string]bool
	// pipelineDrainsAt is when the last batch scheduled leaves the last stage, under a
	// pipelined engine.
	pipelineDrainsAt int64
	// unserved are the requests the engine failed before they emitted anything, dropped as
	// unservable (finish), whose pending deadline no longer applies.
	unserved map[string]bool
	// pendingWake is the wake the engine last reported (0 = none).
	pendingWake *driverWakeEvent
	// wakePastHorizon is whether the engine's last reported wake falls after the horizon, which
	// the driver does not schedule (WakesPastHorizon).
	wakePastHorizon bool
	// stage is the queue requests wait in before the engine admits them (INV-R1), nil when the
	// engine states none; admissionPlan is the plan its shape came from, which prices a request's
	// demand on it.
	stage         *AdmissionStage
	admissionPlan plan.PoolPlan
	// stepPending is set while a step is queued for after the current instant's arrivals.
	stepPending bool

	// OnRequestDone and OnFirstToken are the cluster's callbacks, as on Simulator.
	OnRequestDone func(req *Request, tick int64) []*Request
	OnFirstToken  func(req *Request, at int64)
	// OnRunState tells the cluster each time the engine starts running a request (running true)
	// or preempts it back to its queue (running false), the transitions of SIM-8's machine that
	// only the engine sees. Nil for a driver used without a cluster.
	OnRunState func(req *Request, running bool)

	stepIdx int
	// preEventClock is the clock before the event running now (a group's dummy-only step restores
	// it, kickGroup).
	preEventClock int64
	// kvEventSink receives the engine's prefix-cache changes (SetKVEventSink); nil when none.
	kvEventSink func(at int64, events []KVEvent)

	// P/D handoffs (engine_driver_handoff.go): remote are the decode sub-requests the engine
	// holds before their pull lands, pulls the pulls in flight, and holds the KV the engine keeps
	// for a peer's pull, all by request ID. OnPullPriced receives a pull the engine started,
	// already priced: its demand on the fabric (the Environment's answer to the engine's Move),
	// which the host shares among the pulls in flight and completes (LandRemote). The driver
	// prices; the host only decides when the pull ends.
	remote       map[string]*Request
	pulls        map[string]engine.TransferID
	holds        map[string]engine.Handoff
	OnPullPriced func(req *Request, pulledTokens, blocks int64, demand kernel.TransferDemand, at int64)
	// OnTierPriced, when set, receives an offload-tier copy at the instant it starts moving, with
	// its demand on the fabric: the host shares link capacity among the copies and the pulls in
	// flight, and reports the copy landed (TierLanded). Copies of one kind still move one after
	// another, as the engine's stream does. Unset, a copy takes its demand alone (TierTicks).
	OnTierPriced func(id engine.TransferID, demand kernel.TransferDemand, at int64)
	// OnPeerWritePriced, when set, receives an engine's WRITE to a peer at the instant it starts,
	// with its demand: the host shares link capacity with it and reports it landed
	// (PeerWriteLanded). request is the request the WRITE serves (engine.Transfer.Request): for a
	// disaggregated handoff over the p2p tier, the kv_request_id the orchestrator allocated. Unset,
	// a WRITE takes its demand alone (TierTicks).
	OnPeerWritePriced func(id engine.TransferID, request string, demand kernel.TransferDemand, at int64)
	// peerRouter carries the engine's peer messages (engine.Peered).
	peerRouter PeerRouter
	// peerWrites are the WRITEs in flight, each with the request it serves; a WRITE whose request
	// was aborted keeps its entry with "" so that its landing is not reported to the engine.
	peerWrites map[engine.TransferID]string
	// legs are the push-model legs (engine_driver_push.go) injected and not yet handed to the engine.
	legs map[string]*pushLeg

	// stalledSteps counts the steps since one last emitted a token or finished a request, and
	// stallErr is the watchdog's error once the count passes the limit (SIM-7).
	stalledSteps int
	stallErr     error
	// idleSteps counts the schedules in a row that ran no forward pass, since the engine last ran
	// one, emitted a token, finished a request, saw a transfer land or took a new request: an
	// engine that only polls idle while it asks to be stepped makes no progress that stalledSteps
	// sees (SIM-7, inference-sim#2927).
	idleSteps int
	// refused is the engine's refusal that ended its run (engineRefused): nothing is scheduled after it.
	refused error
	// refusal is what engineRefused recorded for the Result: when, the cause and how many it held and how many it dropped.
	refusal *EngineRefusal

	// A data-parallel group with one instance per rank (engine_driver_group.go): leader is rank
	// 0's driver for a member, nil for the leader or an engine of its own; members are the
	// leader's other ranks' drivers, in rank order. groupInFlight are the leader's lockstep steps
	// scheduled and not yet completed, oldest first (the group analog of inFlight): the leader
	// keeps each step's batch in flight and completes it at its step's end (driverGroupStepEnd),
	// mirroring the normal driver's inFlight/driverStepEnd.
	leader        *EngineDriver
	members       []*EngineDriver
	groupInFlight []groupBatch
}

type driverReq struct {
	req *Request
	// timeout is the request's pending client-deadline event, nil without one (dropReq).
	timeout *driverTimeoutEvent
	// prefillLen is the runner's prefill_len for the request, its prompt plus the outputs before
	// its last admission (states.py:104-110@3b3ffc97); 0 until the driver times a batch for it.
	prefillLen   int
	scheduledIdx int
	lastEnd      int64 // the end of the last step that emitted a token for the request
	emitted      int
	sent         int     // tokens delivered to the client (StreamInterval groups them)
	clientEnd    int64   // the end of the step that delivered the last of them
	acceptCarry  float64 // the fraction of an accepted draft the request is owed
	resumed      bool    // preempted after its first token, not yet emitting again
	lookedUp     bool    // its first admission's prefix-cache lookup is recorded
	prefillLeg   bool    // the prefill leg of a push-model pair: it ends with its transfer, not as a client response
	remote       bool    // a decode sub-request whose prompt a peer's prefill computed (LandRemote)
}

type driverBatch struct {
	b   engine.Batch
	end int64
}

// stagedBatch is a pipelined runner step's sampling requests, the requests its schedule freed
// (preempted, or finished since the schedule before), and when it left the last stage.
type stagedBatch struct {
	reqs, freed map[string]bool
	end         int64
}

// NewEngineDriver wraps an engine for the host's event loop. When the engine is Planned and its
// plan states an admission queue (plan.HostPlan.Admission), requests queue on it (INV-R1).
func NewEngineDriver(eng engine.Engine, cfg EngineDriverConfig) *EngineDriver {
	d := &EngineDriver{eng: eng, cfg: cfg, Horizon: cfg.Horizon, Metrics: NewMetrics(),
		reqs: map[string]*driverReq{}}
	// The engine states the admission queue in its plan; an engine that states none, or one with
	// no servers, has requests wait only their delay.
	if p, ok := eng.(engine.Planned); ok {
		d.admissionPlan = p.Plan()
		if q := d.admissionPlan.Host.Admission; q.Enabled() {
			stage, err := NewAdmissionStage(q)
			if err != nil {
				panic(fmt.Sprintf("engine driver: the engine's admission queue: %v", err))
			}
			d.stage = stage
		}
	}
	return d
}

// HostFacts are the host-side facts an instance's driver was built with: the plan its engine
// states (when it is Planned), the cost model that prices the host's demands, and the host's
// per-token and per-request work. A reduced evaluator reads them from here and holds no copy of
// how the driver applies them (SIM-21).
type HostFacts struct {
	Plan    plan.PoolPlan
	Planned bool
	// Environment prices the plan's admission demands (env.Environment.HostDemand); nil when the
	// driver has none.
	Environment env.Environment
	// PostDecodeFixedOverhead and OutputTokenProcessingTime are the driver's, in microseconds.
	PostDecodeFixedOverhead, OutputTokenProcessingTime int64
	// StreamInterval is the API server's stream_interval, 0 or 1 for every step.
	StreamInterval int
	// Acceptance is the mean draft acceptance rate the driver applies.
	Acceptance float64
}

// HostFacts returns the host-side facts the driver was built with.
func (d *EngineDriver) HostFacts() HostFacts {
	_, planned := d.eng.(engine.Planned)
	return HostFacts{Plan: d.admissionPlan, Planned: planned, Environment: d.cfg.Environment,
		PostDecodeFixedOverhead: d.cfg.PostDecodeFixedOverhead, OutputTokenProcessingTime: d.cfg.OutputTokenProcessingTime,
		StreamInterval: d.cfg.StreamInterval, Acceptance: d.cfg.Acceptance}
}

// Engine returns the engine the driver holds.
func (d *EngineDriver) Engine() engine.Engine { return d.eng }

// AdmissionStage is the queue requests wait in before the engine admits them (INV-R1), nil when
// the engine states none.
func (d *EngineDriver) AdmissionStage() *AdmissionStage { return d.stage }

// DriverEvent is an event of an engine-driven instance.
type DriverEvent interface {
	Timestamp() int64
	Priority() int
	run(d *EngineDriver)
}

// The driver's queue orders its events by EventQueue's (timestamp, priority, seqID), by
// wrapping each driver event in an Event shim, which the cluster loop handles as any instance
// event: a driver event runs on its driver.
type driverShim struct {
	ev DriverEvent
	d  *EngineDriver
}

func (s *driverShim) Timestamp() int64 { return s.ev.Timestamp() }
func (s *driverShim) Priority() int    { return s.ev.Priority() }
func (s *driverShim) Execute()         { s.ev.run(s.d) }

func (d *EngineDriver) schedule(ev DriverEvent) {
	d.seqCounter++
	heap.Push(&d.eventQueue, eventEntry{event: &driverShim{ev: ev, d: d}, seqID: d.seqCounter})
}

// inPipeline counts the requests whose arrival or render is still a queued event: accepted by
// the host and not yet handed to the engine, and not timed out (a timeout is its own bucket).
func (d *EngineDriver) inPipeline() int {
	n := 0
	for _, e := range d.eventQueue {
		if d.liveAdmission(e) != nil {
			n++
		}
	}
	return n
}

// liveAdmission returns the request waiting to reach the engine, if the event
// still represents one. A timed-out request or a cancelled push leg has ended.
func (d *EngineDriver) liveAdmission(e eventEntry) *Request {
	var req *Request
	switch ev := e.event.(*driverShim).ev.(type) {
	case *driverArrivalEvent:
		req = ev.req
	case *driverQueuedEvent:
		req = ev.req
	}
	if req == nil || req.State == StateTimedOut || d.legAborted(req.ID) {
		return nil
	}
	return req
}

// HasPendingEvents reports whether an event is queued.
func (d *EngineDriver) HasPendingEvents() bool { return len(d.eventQueue) > 0 }

// WakesPastHorizon reports whether the engine's next wake falls after the horizon. The driver
// does not schedule such a wake, so a run whose only remaining work waits for it drains before
// its horizon, and a host reads this to end that run at its horizon rather than as a stall
// (#2685).
func (d *EngineDriver) WakesPastHorizon() bool { return d.wakePastHorizon }

// PeekNextEventTime is the earliest queued event's time. Callers check HasPendingEvents first.
func (d *EngineDriver) PeekNextEventTime() int64 { return d.eventQueue[0].event.Timestamp() }

// ProcessNextEvent pops the earliest event, advances the clock and runs it. A superseded wake, or
// the timeout of a request that already completed, is returned without advancing the clock, as
// Simulator drops a superseded idle wake and an orphaned timeout (lazy cancellation); Skipped
// reports it.
func (d *EngineDriver) ProcessNextEvent() Event {
	entry := heap.Pop(&d.eventQueue).(eventEntry)
	shim := entry.event.(*driverShim)
	if shim.Skipped() {
		return entry.event
	}
	d.preEventClock = d.Clock
	d.Clock = shim.Timestamp()
	shim.ev.run(d)
	d.drainPeer(d.Clock)
	return entry.event
}

// HeadIsNoop reports whether the earliest queued event is one ProcessNextEvent drops without
// running: a superseded wake, or the timeout of a request that already left the engine. Both stay
// no-ops, so a host may treat the queue as holding no work before the next event after it (#2072).
// Callers check HasPendingEvents first.
func (d *EngineDriver) HeadIsNoop() bool {
	return d.eventQueue[0].event.(*driverShim).Skipped()
}

// Skipped reports whether ev, an event ProcessNextEvent returned, was dropped without running
// (lazy cancellation), so a caller that advanced its own clock to ev's time restores it, as it
// does for the compatibility engine's dropped events.
func (s *driverShim) Skipped() bool {
	switch e := s.ev.(type) {
	case *driverWakeEvent:
		return e.cancelled
	case *driverTimeoutEvent:
		return e.dead(s.d)
	}
	return false
}

// Run runs the instance alone to its horizon or until no event remains.
func (d *EngineDriver) Run() {
	for d.HasPendingEvents() {
		if d.PeekNextEventTime() > d.Horizon {
			break
		}
		d.ProcessNextEvent()
	}
	d.Finalize()
}

// Finalize records end-of-run state. A request the host accepted that the horizon caught in the
// pipeline before the engine -- its arrival or its render still an event -- is waiting too: it is
// in the host's records and in no other INV-1 bucket.
func (d *EngineDriver) Finalize() {
	waiting, running := 0, 0
	for _, r := range d.reqs {
		if r.req.State == StateRunning {
			running++
		} else {
			waiting++
		}
	}
	waiting += d.inPipeline()
	d.Metrics.StillQueued = waiting
	d.Metrics.StillRunning = running
	if q, ok := d.eng.(interface {
		QueueSnapshots() (waiting, running []int)
	}); ok {
		// The engine's per-step queue lengths, which the cluster's head-of-line blocking
		// detector averages (the compatibility engine records them at each step).
		d.Metrics.NumWaitQRequests, d.Metrics.NumRunningBatchRequests = q.QueueSnapshots()
	}
	if k, ok := d.eng.(interface {
		KVThrashing() (rate float64, events, opportunities int64, counted bool)
	}); ok {
		// The KV store's thrash counts, which the cluster aggregates (the compatibility engine's
		// offload stores count them).
		rate, events, opportunities, counted := k.KVThrashing()
		d.Metrics.KVThrashingRate = rate
		if counted {
			d.Metrics.KVThrashEvents, d.Metrics.KVThrashOpportunities = events, opportunities
		}
	}
	if a, ok := d.eng.(interface {
		AdapterEvents() (loads, evictions map[string]int64)
	}); ok {
		// The engine's cold LoRA adapter loads and evictions (INV-L3), which the report prints
		// per adapter.
		loads, evictions := a.AdapterEvents()
		maps.Copy(d.Metrics.AdapterLoadCounts, loads)
		maps.Copy(d.Metrics.AdapterEvictionCounts, evictions)
	}
	d.Metrics.SimEndedTime = min(d.Clock, d.Horizon)
	logrus.Infof("[tick %07d] Simulation ended", d.Clock)
}

// ResidentAdapterIDs are the LoRA adapters resident on the engine, for an engine that reports
// them; nil otherwise.
func (d *EngineDriver) ResidentAdapterIDs() []string {
	if a, ok := d.eng.(interface{ ResidentAdapterIDs() []string }); ok {
		return a.ResidentAdapterIDs()
	}
	return nil
}

// AdapterCapacity returns the engine's LoRA cache capacity, or zero if unavailable.
func (d *EngineDriver) AdapterCapacity() int {
	if a, ok := d.eng.(interface{ AdapterCapacity() int }); ok {
		return a.AdapterCapacity()
	}
	return 0
}

// AdapterBatchLimit returns the maximum number of distinct adapters per batch.
// Engines that report a single capacity use it for both the cache and the batch.
func (d *EngineDriver) AdapterBatchLimit() int {
	if a, ok := d.eng.(interface{ AdapterBatchLimit() int }); ok {
		return a.AdapterBatchLimit()
	}
	return d.AdapterCapacity()
}

// AdapterPins is how many of the engine's requests pin each LoRA adapter's resident slot, for an
// engine that reports it (an AdapterPins query); nil otherwise.
func (d *EngineDriver) AdapterPins() map[string]int {
	if a, ok := d.eng.(interface{ AdapterPins() map[string]int }); ok {
		return a.AdapterPins()
	}
	return nil
}

// InjectArrival schedules a request's arrival and registers it in the report.
func (d *EngineDriver) InjectArrival(req *Request) {
	d.InjectArrivalAt(req, req.ArrivalTime)
}

// InjectArrivalAt schedules a request's arrival at eventTime, keeping its own ArrivalTime.
func (d *EngineDriver) InjectArrivalAt(req *Request, eventTime int64) {
	d.schedule(&driverArrivalEvent{at: eventTime, req: req})
	d.Metrics.Requests[req.ID] = NewRequestMetrics(req, float64(req.ArrivalTime)/1e6)
}

// driverArrivalEvent delivers a request after the host's queueing work: its render, on the
// front end's render stage when there is one (Simulator.QueuedAt's rule).
type driverArrivalEvent struct {
	at  int64
	req *Request
}

func (e *driverArrivalEvent) Timestamp() int64 { return e.at }
func (e *driverArrivalEvent) Priority() int    { return PriorityArrival }
func (e *driverArrivalEvent) run(d *EngineDriver) {
	service, delay := d.hostDemand(e.req)
	at := e.at + service + delay
	if d.stage != nil {
		// Only the demand on a server queues; the delay is waited out after the server is free.
		at = d.stage.Admit(e.at, service) + delay
	}
	d.schedule(&driverQueuedEvent{at: at, req: e.req})
}

// hostDemand is what a request asks of the admission queue, in ticks: the time it holds a server
// and the time it only waits. The cost model answers (env.Environment.HostDemand, for the plan
// the engine states); a driver with no Environment has the host's QueueingTime, all of it a
// delay. Service plus delay is the whole admission time, truncated once, as it always was.
func (d *EngineDriver) hostDemand(r *Request) (service, delay int64) {
	if d.cfg.Environment == nil {
		if d.cfg.QueueingTime != nil {
			delay = d.cfg.QueueingTime(r)
		}
		return 0, delay
	}
	h, err := d.cfg.Environment.HostDemand(d.admissionPlan, int(r.InputLen()))
	if err != nil {
		panic(fmt.Sprintf("engine driver: the admission demand of %q: %v", r.ID, err))
	}
	total := h.Total().Microseconds()
	service = min(h.Service.Microseconds(), total)
	return service, total - service
}

// driverQueuedEvent hands a request to the engine.
type driverQueuedEvent struct {
	at  int64
	req *Request
}

func (e *driverQueuedEvent) Timestamp() int64 { return e.at }
func (e *driverQueuedEvent) Priority() int    { return PriorityQueued }
func (e *driverQueuedEvent) run(d *EngineDriver) {
	req := e.req
	leg := d.takeLeg(req.ID)
	if leg != nil && leg.aborted {
		return
	}
	if req.State == StateTimedOut || d.expireAdmission(req, e.at) {
		return
	}
	if d.refused != nil {
		d.dropRefused(req, d.refused, e.at)
		return
	}
	er := d.engineRequest(req)
	// A disaggregated prefill keeps its KV for the decode side's pull (Result.Handoffs).
	er.RemoteDecode = req.RetainKVOnFinish
	leg.apply(&er)
	if err := d.addToEngine(er, e.at); err != nil {
		logrus.Warnf("dropping request %s: the engine refused it: %v", req.ID, err)
		d.Metrics.DroppedUnservable++
		d.Metrics.RecordUnserved(req, false)
		delete(d.Metrics.Requests, req.ID)
		d.done(req, e.at)
		return
	}
	// A push-model decode leg's prompt is counted where its prefill leg ran, as a pulled one's is.
	if !leg.isDecode() {
		d.Metrics.TotalInputTokens += len(req.InputTokens)
		d.Metrics.EngineAccepted++
	}
	req.State = StateQueued
	dr := &driverReq{req: req, prefillLeg: leg != nil && leg.prefill}
	if leg.isDecode() {
		dr.remote, dr.lookedUp = true, true
	}
	d.reqs[req.ID] = dr
	if req.Deadline > 0 && req.Deadline <= d.Horizon {
		dr.timeout = &driverTimeoutEvent{at: req.Deadline, req: req}
		d.schedule(dr.timeout)
	}
	d.stepAfterArrivals(e.at)
}

// expireAdmission checks the client deadline before handing off or dropping a
// request. Until admission ends there is no driverTimeoutEvent for it.
func (d *EngineDriver) expireAdmission(req *Request, now int64) bool {
	if req.Deadline <= 0 || req.Deadline > now {
		return false
	}
	req.State = StateTimedOut
	d.Metrics.TimedOutRequests++
	d.Metrics.RecordTimeout(req)
	d.done(req, now)
	return true
}

// KVTransferParamsTag is the engine.Request tag that carries a request's kv_transfer_params
// (the vLLM engine core/vllm TagKVTransferParams).
const KVTransferParamsTag = "kv_transfer_params"

// engineRequest is req as the engine is told it.
func (d *EngineDriver) engineRequest(req *Request) engine.Request {
	er := engine.Request{
		ID:              req.ID,
		Prompt:          int32s(req.InputTokens),
		Output:          int32s(req.OutputTokens),
		MaxOutputTokens: req.MaxOutputLen,
		ArrivalTime:     req.ArrivalTime,
		Adapter:         req.Adapter,
	}
	if d.cfg.PriorityOf != nil {
		er.Priority = d.cfg.PriorityOf(req.SLOClass)
	}
	if req.SLOClass != "" {
		// The request's SLO class, an opaque fact for an engine whose priority policy reads it.
		er.Tags = map[string]string{"slo_class": req.SLOClass}
	}
	if req.KVTransferParams != "" {
		// The request's kv_transfer_params, as the P/D gateway sets them for a p2p handoff.
		if er.Tags == nil {
			er.Tags = map[string]string{}
		}
		er.Tags[KVTransferParamsTag] = req.KVTransferParams
	}
	return er
}

// stepAfterArrivals answers an Add: it asks the engine when to wake, and, when no batch is in
// flight, queues a step at now that runs after every arrival of this instant (the contract's
// same-instant order, arrivals before steps; the compatibility engine's scheduleStepBy), so
// requests that reach the engine together share its next batch. With a batch in flight, vLLM's
// loop waits on that batch's output, and its Complete steps the engine.
func (d *EngineDriver) stepAfterArrivals(now int64) {
	if d.leader != nil {
		// A member's step is its group's, which its leader runs.
		d.kickMember(now)
		return
	}
	d.rearmWake(now)
	// The leader keeps its lockstep steps in groupInFlight, not inFlight, so a step in flight for
	// the group is gated here too: without this a leader arrival would queue a redundant step that
	// kickGroup's StepDue guard only drops. The next step is scheduled when the in-flight one ends
	// (driverGroupStepEnd re-kicks the leader).
	if len(d.inFlight) > 0 || len(d.groupInFlight) > 0 || d.stepPending {
		return
	}
	d.stepPending = true
	d.schedule(&driverArrivalStep{at: now})
}

// driverArrivalStep is the step stepAfterArrivals queued.
type driverArrivalStep struct {
	at int64
}

func (e *driverArrivalStep) Timestamp() int64 { return e.at }
func (e *driverArrivalStep) Priority() int    { return PriorityStep }
func (e *driverArrivalStep) run(d *EngineDriver) {
	d.stepPending = false
	d.kick(e.at)
}

// driverStepEnd completes the oldest in-flight batch at its step's end; for a batch already
// applied at its start (ApplyAtStepStart), it only steps the engine again.
type driverStepEnd struct {
	at      int64
	applied bool
}

func (e *driverStepEnd) Timestamp() int64 { return e.at }
func (e *driverStepEnd) Priority() int    { return PriorityStep }
func (e *driverStepEnd) run(d *EngineDriver) {
	if d.refused != nil {
		// The engine's run ended in a refusal (engineRefused); the steps it had in flight are not completed.
		return
	}
	if e.applied {
		d.kick(e.at)
		return
	}
	if len(d.inFlight) == 0 {
		panic(fmt.Sprintf("engine driver: a step ended at %d with no batch in flight", e.at))
	}
	fb := d.inFlight[0]
	d.inFlight = d.inFlight[1:]
	res, err := d.eng.Complete(fb.b.ID, d.outcome(fb.b), e.at)
	if err != nil {
		if d.engineRefused(err, e.at) {
			return
		}
		panic(fmt.Sprintf("engine driver: Complete(%d) at %d: %v", fb.b.ID, e.at, err))
	}
	d.apply(fb.b, res, e.at)
	d.kick(e.at)
}

// outcome is what executing b produced that the engine does not decide: for each request that
// verified drafts, how many the target accepted. The count is the compatibility engine's carry
// rule (commitDecodeTokens): the request accrues α x drafts each step it verifies, and is told
// the whole part, so the long-run mean is exactly α of the drafts, deterministically (INV-6).
func (d *EngineDriver) outcome(b engine.Batch) engine.Outcome {
	var out engine.Outcome
	if d.cfg.Acceptance <= 0 {
		return out
	}
	for _, s := range b.Reqs {
		r := d.reqs[s.ID]
		if r == nil || s.Drafts <= 0 {
			continue
		}
		r.acceptCarry += float64(d.cfg.Acceptance * float64(s.Drafts))
		n := min(int(r.acceptCarry), s.Drafts)
		r.acceptCarry -= float64(n)
		if n > 0 {
			if out.Accepted == nil {
				out.Accepted = map[string]int{}
			}
			out.Accepted[s.ID] = n
		}
	}
	return out
}

// driverWakeEvent steps the engine at an instant it asked for.
type driverWakeEvent struct {
	at        int64
	cancelled bool
}

func (e *driverWakeEvent) Timestamp() int64 { return e.at }
func (e *driverWakeEvent) Priority() int    { return PriorityStep }
func (e *driverWakeEvent) run(d *EngineDriver) {
	if d.pendingWake == e {
		d.pendingWake = nil
	}
	d.kick(e.at)
}

// driverTimeoutEvent ends a request at its client deadline.
type driverTimeoutEvent struct {
	at  int64
	req *Request
}

func (e *driverTimeoutEvent) Timestamp() int64 { return e.at }
func (e *driverTimeoutEvent) Priority() int    { return PriorityTimeout }
func (e *driverTimeoutEvent) run(d *EngineDriver) {
	req := e.req
	if req == nil || req.State == StateTimedOut || e.dead(d) {
		return
	}
	if err := d.eng.Finish(req.ID, engine.FinishTimeout, e.at); err != nil {
		panic(fmt.Sprintf("engine driver: Finish(%s): %v", req.ID, err))
	}
	d.noteFreed(req.ID)
	d.abandonWrites(req.ID, e.at)
	req.State = StateTimedOut
	d.Metrics.TimedOutRequests++
	d.Metrics.RecordTimeout(req)
	d.dropReq(req.ID)
	d.done(req, e.at)
	d.kick(e.at)
}

// dead reports a timeout whose request already left the engine: completed, or failed by the
// engine before it emitted anything (finish).
func (e *driverTimeoutEvent) dead(d *EngineDriver) bool {
	return e.req == nil || e.req.State == StateCompleted || d.unserved[e.req.ID]
}

// dropReq removes a request from the driver's books and lets go of its pending deadline event's
// hold on it. The event stays in the queue until its time, which for a request that completed long
// before can be hours of simulated time away (aiperf's default client timeout is 6 h); a held
// *Request keeps its prompt alive for all of it, which grew a long agentic replay's memory without
// bound (inference-sim#2201).
func (d *EngineDriver) dropReq(id string) {
	if r := d.reqs[id]; r != nil && r.timeout != nil {
		r.timeout.req = nil
		r.timeout = nil
	}
	delete(d.reqs, id)
}

// kick schedules as many batches as the engine admits at now, each starting when the GPU is
// free, then asks the engine when to wake. Batches are scheduled only when the GPU has a free
// in-flight slot: Schedule returns ErrNoCapacity at the engine's limit.
func (d *EngineDriver) kick(now int64) {
	if d.refused != nil {
		return
	}
	if d.leader != nil {
		d.kickMember(now)
		return
	}
	if len(d.members) > 0 {
		d.kickGroup(now)
		return
	}
	for {
		b, err := d.eng.Schedule(now)
		if errors.Is(err, engine.ErrNoCapacity) {
			break
		}
		if err != nil {
			if d.engineRefused(err, now) {
				return
			}
			panic(fmt.Sprintf("engine driver: Schedule at %d: %v", now, err))
		}
		d.notePreempted(b, now)
		d.finishUnrun(b.Finished, now)
		if b.Empty() {
			d.noteEmptyStep(b)
			d.noteIdle(now)
			d.startTransfers(b.TransfersStarted, now)
			break
		}
		start, end, classes := d.timeBatchClasses(b, now, true)
		d.Metrics.Busy.Record(d.eng, b, start, end)
		d.Metrics.Classes.RecordNanos(b, classes, start, end)
		// The worker submits a step's offload copies after its forward pass, and each copy's
		// stream waits on the compute stream (startTierTransfer): they start when the step ends.
		d.startTransfersAfter(b.TransfersStarted, now, end)
		d.stepIdx++
		d.noteStep(now)
		d.admit(b, now, start)
		if d.cfg.ApplyAtStepStart {
			res, err := d.eng.Complete(b.ID, d.outcome(b), end)
			if err != nil {
				if d.engineRefused(err, now) {
					return
				}
				panic(fmt.Sprintf("engine driver: Complete(%d) at %d: %v", b.ID, now, err))
			}
			d.apply(b, res, end)
			d.schedule(&driverStepEnd{at: end, applied: true})
			continue
		}
		d.inFlight = append(d.inFlight, driverBatch{b: b, end: end})
		d.schedule(&driverStepEnd{at: end})
	}
	d.rearmWake(now)
}

// timeBatch is when a batch scheduled at now starts and ends. On one device it starts when the
// one before it ends. Through an engine that splits its steps by pipeline stage
// (engine.Pipelined, vLLM at pipeline_parallel_size > 1), each stage is its own device: stage s
// of the batch starts once the batch has left stage s-1 and stage s has finished the batch
// ahead of it, and the batch ends when its last stage does -- the overlap vLLM's batch queue
// keeps max_concurrent_batches batches in flight for (batch_queue_size, step_with_batch_queue,
// vllm/v1/engine/core.py:235-241, 774-903@3b3ffc97).
// The contract is blis-schemas engine.Pipelined; its stages sum to StepTime.
func (d *EngineDriver) timeBatch(b engine.Batch, now int64) (start, end int64) {
	start, end, _ = d.timeBatchClasses(b, now, false)
	return start, end
}

// timeBatchClasses is timeBatch that, when withClasses is set, also returns the step's class times from the estimate that priced it (engine.ClassPriced), so the cost model prices the step
// once; nil for an engine that states none.
func (d *EngineDriver) timeBatchClasses(b engine.Batch, now int64, withClasses bool) (start, end int64, classes map[string]int64) {
	start = max(now, d.gpuFreeAt)
	var total int64
	switch cp, priced := d.eng.(engine.ClassPriced); {
	case withClasses && priced:
		total, classes = cp.StepTimeClasses(b)
		total = max(total, 1)
	case withClasses:
		total = max(d.eng.StepTime(b), 1)
		if ct, ok := d.eng.(engine.ClassTimed); ok {
			classes = ct.StepClassNanos(b)
		}
	default:
		total = max(d.eng.StepTime(b), 1)
	}
	p, ok := d.eng.(engine.Pipelined)
	if !ok {
		d.gpuFreeAt = start + total
		return start, d.gpuFreeAt, classes
	}
	stages := p.StageTimes(b)
	if len(stages) <= 1 && d.stageFreeAt == nil {
		d.gpuFreeAt = start + total
		return start, d.gpuFreeAt, classes
	}
	if len(stages) <= 1 {
		// A batch the engine did not split, behind pipelined ones, holds every stage: it starts
		// when the first frees and ends no earlier than the pipeline drains, since batches
		// complete in the order they were scheduled (the step end completes inFlight[0]).
		start = max(now, d.stageFreeAt[0])
		end = max(start+total, d.pipelineDrainsAt)
		for i := range d.stageFreeAt {
			d.stageFreeAt[i] = end
		}
		d.gpuFreeAt, d.pipelineDrainsAt = end, end
		d.noteStaged(b, end, len(d.stageFreeAt))
		return start, end, classes
	}
	if len(d.stageFreeAt) != len(stages) {
		d.stageFreeAt = make([]int64, len(stages))
	}
	start = max(now, d.stageFreeAt[0])
	// vLLM's V2 runner holds a non-last pipeline rank's step T until step T-pp's sampled tokens
	// are broadcast (update_pp_decode_requests before the forward, model_runner.py:1304-1310,
	// 1883@3b3ffc97; PPHandler.get_prev_sampled_outputs' wait_event on the slot pp steps back,
	// pp_utils.py:323-347@3b3ffc97). The wait is on the step, not on a shared request: it is
	// skipped only when that step sampled for no request still live, its requests all non-final
	// prefill chunks (compute_need_sampled_mask, gpu/pp_utils.py:43-57@3b3ffc97) or freed since (a preempted
	// request's slot is freed by finish_requests, model_runner.py:1283-1297@3b3ffc97). So the first stage of
	// this batch waits for the batch pp steps back to leave the last stage when it sampled for a
	// request not preempted since. The async scheduler's own stagger (a decode is eligible again
	// only pp steps later, async_scheduler.py:53-55@3b3ffc97) is the engine's.
	pp := len(stages)
	start = max(start, d.ppWait(pp), d.emptyWait)
	d.emptyWait = 0
	at := start
	for i, st := range stages {
		at = max(at, d.stageFreeAt[i]) + max(st, 1)
		d.stageFreeAt[i] = at
	}
	// The next batch may enter as soon as the first stage frees; BusyUntil reports when the
	// whole pipeline drains.
	d.gpuFreeAt = d.stageFreeAt[0]
	d.pipelineDrainsAt = at
	d.noteStaged(b, at, pp)
	return start, at, classes
}

// ppWait is when the runner step pp back leaves the last stage, if the step about to run waits on
// it: it sampled for a request no step since has freed; 0 otherwise.
func (d *EngineDriver) ppWait(pp int) int64 {
	n := len(d.recentStages)
	if n < pp {
		return 0
	}
	prev := d.recentStages[n-pp]
	for id := range prev.reqs {
		if !d.preemptedSince(id, n-pp) {
			return prev.end
		}
	}
	return 0
}

// noteStaged records a runner step scheduled through the pipeline and when it leaves the last
// stage, keeping the last pp (timeBatch's T-pp dependency): the requests it sampled for and those
// its schedule freed. A request samples when its step reaches the end of its prefill, computed +
// scheduled >= prefill_len, and is not a final prefill chunk whose one token reaches its length
// cap (compute_need_sampled_mask, pp_utils.py:42-56@3b3ffc97). prefill_len is the prompt plus the
// outputs before the request's admission, so a resumed request's recompute samples only at its
// end (states.py:104-110@3b3ffc97); the cap is max_tokens, 1 for a disaggregated prefill.
func (d *EngineDriver) noteStaged(b engine.Batch, end int64, pp int) {
	if rs, ok := d.eng.(runnerStepper); ok {
		d.runnerSteps = rs.RunnerSteps()
	}
	ids := map[string]bool{}
	for _, s := range b.Reqs {
		prefillLen, maxTokens := s.PromptLen, 0
		if r := d.reqs[s.ID]; r != nil {
			if r.req.State != StateRunning || r.prefillLen == 0 {
				// Admitted by this schedule: the runner adds it with every token so far
				// (add_requests, model_runner.py:1312-1328@3b3ffc97).
				r.prefillLen = s.PromptLen + r.emitted
			}
			prefillLen, maxTokens = r.prefillLen, r.req.MaxOutputLen
			if r.req.RetainKVOnFinish {
				maxTokens = 1
			}
		}
		prefilling := s.Computed < prefillLen
		capped := maxTokens > 0 && prefilling && prefillLen+1 >= s.PromptLen+maxTokens
		if s.Computed+s.Tokens >= prefillLen && !capped {
			ids[s.ID] = true
		}
	}
	d.pushStage(stagedBatch{reqs: ids, end: end}, b.Preempted, pp)
}

// pushStage appends one runner step, with the requests its schedule preempted and those finished
// since the schedule before, keeping the last pp.
func (d *EngineDriver) pushStage(sb stagedBatch, preempted []string, pp int) {
	if len(preempted) > 0 || len(d.freedPending) > 0 {
		sb.freed = d.freedPending
		if sb.freed == nil {
			sb.freed = make(map[string]bool, len(preempted))
		}
		for _, id := range preempted {
			sb.freed[id] = true
		}
		d.freedPending = nil
	}
	d.recentStages = append(d.recentStages, sb)
	if len(d.recentStages) > pp {
		d.recentStages = d.recentStages[len(d.recentStages)-pp:]
	}
}

// runnerStepper is an engine that counts its runner steps: the vLLM engine core/vllm's RunnerSteps, the
// execute_model calls it has made, one per schedule, including those that ran no tokens. It is
// optional, outside blis-schemas' contract; without it the driver counts the batches it times.
type runnerStepper interface{ RunnerSteps() int }

// noteEmptyStep records a schedule that ran nothing as a pipelined runner step when the engine
// counts one. vLLM's execute_model still pops the slot pp steps back, waits on it and reserves an
// empty one before it returns early (update_pp_decode_requests, model_runner.py:1880-1903@3b3ffc97;
// pp_utils.py:323-347@3b3ffc97; no sample_tokens follows, core.py:811-813@3b3ffc97), so the step pp after
// it waits on nothing, and its wait_event holds the main stream for the next forward.
func (d *EngineDriver) noteEmptyStep(b engine.Batch) {
	rs, ok := d.eng.(runnerStepper)
	if !ok {
		return
	}
	n := rs.RunnerSteps()
	if pp := len(d.stageFreeAt); pp > 0 {
		for range n - d.runnerSteps {
			d.emptyWait = max(d.emptyWait, d.ppWait(pp))
			d.pushStage(stagedBatch{}, b.Preempted, pp)
			b.Preempted = nil
		}
	}
	d.runnerSteps = n
}

// noteFreed records a request the engine finished: the next schedule's finished_req_ids frees its
// runner state (model_runner.py:1283-1297@3b3ffc97), so a later step no longer waits on its token.
func (d *EngineDriver) noteFreed(id string) {
	if d.stageFreeAt == nil {
		return
	}
	if d.freedPending == nil {
		d.freedPending = map[string]bool{}
	}
	d.freedPending[id] = true
}

// preemptedSince reports whether a schedule after recentStages[i] freed request id (preempted or
// finished it), which frees its runner state, so recentStages[i]'s token for it no longer gates a
// step.
func (d *EngineDriver) preemptedSince(id string, i int) bool {
	for _, sb := range d.recentStages[i+1:] {
		if sb.freed[id] {
			return true
		}
	}
	return false
}

// admit records a batch scheduled at now whose step starts at start: each request's first
// scheduling (its state, scheduling delay and admission prefix lookup), at the current step index.
func (d *EngineDriver) admit(b engine.Batch, now, start int64) {
	for _, s := range b.Reqs {
		if r := d.reqs[s.ID]; r != nil && r.req.State != StateRunning {
			if r.remote && r.emitted == 0 {
				// A remote-prefilled request's first token is a decode step's: its gap runs
				// from the step's start.
				r.lastEnd = start
			}
			r.req.State = StateRunning
			if d.OnRunState != nil {
				d.OnRunState(r.req, true)
			}
			r.scheduledIdx = d.stepIdx
			var lookup PrefixLookup
			if s.PrefixLookup && !r.lookedUp {
				// The first admission's prefix-cache lookup, as the engine reports it
				// (Scheduled.PrefixLookup). Engines with a connector report their own split.
				// Without one, the scheduled cache hit is entirely local. The report's
				// hit rate is vLLM's prefix-cache stat over first admissions: a preempted
				// request's lookup again is not counted (PrefixCacheStats.record,
				// vllm/v1/metrics/stats.py:139-156@3b3ffc97).
				r.lookedUp = true
				hits := metrics.CacheHits{Device: int64(s.CachedTokens)}
				if o, ok := d.eng.(interface {
					CachedTokensBySource(string) metrics.CacheHits
				}); ok {
					hits = o.CachedTokensBySource(s.ID)
				}
				lookup = PrefixLookup{QueryTokens: r.req.InputLen(), Hits: hits}
			}
			d.Metrics.RecordScheduled(r.req, now, lookup)
		}
	}
}

// notePreempted counts each request the step at now preempted, and records now as the time
// of that preemption against the request (Metrics.RequestPreemptions).
func (d *EngineDriver) notePreempted(b engine.Batch, now int64) {
	for _, id := range b.Preempted {
		d.Metrics.PreemptionCount++
		d.Metrics.RequestPreemptions[id] = append(d.Metrics.RequestPreemptions[id], now)
		if r := d.reqs[id]; r != nil {
			r.req.State = StateQueued
			if d.OnRunState != nil {
				d.OnRunState(r.req, false)
			}
			r.resumed = r.emitted > 0
		}
	}
}

// rearmWake follows the contract's wake protocol: an earlier instant than the pending wake
// supersedes it, a later one or none replaces it, and a wake already due at now is left alone.
// The guard reads at <= now: events run in time order, so a pending wake before now does not
// arise, and the < side only keeps such a wake rather than lose it.
func (d *EngineDriver) rearmWake(now int64) {
	at, ok := d.eng.NextWake(now)
	d.wakePastHorizon = ok && at > d.Horizon
	if d.pendingWake != nil {
		// A wake already due at this instant has not run yet: a call at the same instant reached
		// rearmWake first, because a cluster event runs before the instance's own events at a tick
		// (BC-4) — AddRemote starting a handoff's pull, say. It will fire this instant and step the
		// engine, which re-arms the next wake, so leave it: NextWake reports only wakes strictly
		// after now (the engine's idle wake is now the current instant, no longer > now), so
		// cancelling the due one here would strand the step it stands for and the run would stall
		// with work outstanding and no event to move it (#2788, SIM-7).
		if d.pendingWake.at <= now {
			return
		}
		if ok && at == d.pendingWake.at {
			return
		}
		d.pendingWake.cancelled = true
		d.pendingWake = nil
	}
	if !ok || at > d.Horizon {
		return
	}
	w := &driverWakeEvent{at: at}
	d.pendingWake = w
	d.schedule(w)
}

// apply records what a completed batch made visible: first tokens, inter-token latencies and
// finishes, in the host's report terms.
func (d *EngineDriver) apply(b engine.Batch, res engine.Result, end int64) {
	d.noteHandoffs(res.Handoffs)
	if d.kvEventSink != nil && len(res.KVEvents) > 0 {
		events := make([]KVEvent, len(res.KVEvents))
		for i, e := range res.KVEvents {
			events[i] = KVEvent{Removed: e.Removed, Hash: e.Hash, Parent: e.Parent, Tokens: tokenIDs(e.Tokens), Tier: e.Tier,
				Cleared: e.Cleared, LoRAID: e.LoRAID, LoRAName: e.LoRAName, ExtraKeys: e.ExtraKeys,
				CacheSalt: e.CacheSalt, GroupIdx: e.GroupIdx, SpecKind: e.SpecKind, SlidingWindow: e.SlidingWindow}
		}
		d.kvEventSink(end, events)
	}
	tokenAt := end + d.cfg.OutputTokenProcessingTime
	// The ids of the step's first tokens; most steps have none, and a nil map reads as empty.
	var firsts map[string]bool
	if len(res.FirstTokens) > 0 {
		firsts = make(map[string]bool, len(res.FirstTokens))
		for _, id := range res.FirstTokens {
			firsts[id] = true
		}
	}
	ids := res.EmittedOrder
	if !emittedOrderNames(ids, res.Emitted) {
		ids = make([]string, 0, len(res.Emitted))
		for id := range res.Emitted {
			ids = append(ids, id)
		}
		sort.Strings(ids)
	}
	for _, id := range ids {
		r := d.reqs[id]
		if r == nil {
			continue
		}
		emittedNow := res.Emitted[id]
		n := emittedNow
		grouped := d.cfg.StreamInterval > 1
		firstStep := false
		if n > 0 {
			d.noteProgress()
		}
		if firsts[id] && (r.emitted == 0 || r.remote && !r.req.TTFTSet) {
			// A remote-prefilled request's decode steps emit before any first token; preempted, it
			// prefills again here, and that prefill's token is its first, as the compatibility
			// engine stamps it.
			r.resumed = false
			r.req.FirstTokenTime = tokenAt - r.req.ArrivalTime
			r.req.TTFTSet = true
			d.Metrics.RequestTTFTs[id] = float64(r.req.FirstTokenTime)
			if d.OnFirstToken != nil {
				d.OnFirstToken(r.req, r.req.ArrivalTime+r.req.FirstTokenTime)
			}
			r.lastEnd = end
			n-- // the first token's latency is TTFT, not an ITL entry
			firstStep = true
		}
		if n > 0 {
			// A step emitting n tokens is one ITL entry: the step's advance since the
			// request's last emitting step plus n tokens of output processing (end - lastEnd +
			// n x OutputTokenProcessingTime). The first token's own output processing is TTFT's.
			gap := end - r.lastEnd + int64(n)*d.cfg.OutputTokenProcessingTime
			if d.cfg.ResumeGapFromLastToken && r.resumed {
				// A resumed prefill's sampled token: its gap runs from the last token emitted
				// before the preemption.
				last := r.req.ArrivalTime + r.req.FirstTokenTime
				for _, v := range r.req.ITL {
					last += v
				}
				gap = max(end+d.cfg.OutputTokenProcessingTime-last, 0)
			}
			r.resumed = false
			r.req.ITL = append(r.req.ITL, gap)
			r.lastEnd = end
			if !grouped && !firstStep {
				// Without grouping each emitting step is one chunk of the step's tokens.
				r.req.ClientITL = append(r.req.ClientITL, gap)
				r.req.ClientChunk = append(r.req.ClientChunk, n)
			}
		}
		if !grouped && firstStep {
			// The first chunk is the step's tokens, the first output and whatever else it emitted.
			r.req.ClientFirstTokens = emittedNow
		}
		if grouped {
			stepGap := int64(0)
			if n > 0 {
				stepGap = r.req.ITL[len(r.req.ITL)-1]
			}
			d.deliver(r, emittedNow, end, firstStep, stepGap)
		}
		r.emitted += emittedNow
		if emittedNow > 0 {
			if rm, ok := d.Metrics.Requests[id]; ok {
				rm.emittedTokens = r.emitted
				d.Metrics.Requests[id] = rm
			}
		}
	}
	for _, f := range res.Finished {
		d.noteProgress()
		d.noteFreed(f.ID)
		r := d.reqs[f.ID]
		if r == nil {
			continue
		}
		d.flushUndelivered(r, f, end)
		d.finish(r, f, end)
	}
}

// deliver is the client's view of a request's tokens under StreamInterval (vLLM's output
// processor, output_processor.py:406-425@3b3ffc97): the first output is sent at once, then a
// group each time StreamInterval tokens have accumulated since the last send, and the finish
// sends what is left (flushUndelivered). Each send after the first is one entry of the request's
// ClientITL, the gap since the previous send plus the group's output processing, with its
// token count in ClientChunk. The engine's own per-step ITL entries are not touched: the engine
// schedules and samples as without it. stepGap is the step's own ITL entry, the gap of a first
// send that is not this request's first output (the decode half of a disaggregated request).
func (d *EngineDriver) deliver(r *driverReq, emittedNow int, end int64, firstStep bool, stepGap int64) {
	total := r.emitted + emittedNow
	if firstStep {
		r.sent, r.clientEnd = total, end
		r.req.ClientFirstTokens = total
		return
	}
	if emittedNow == 0 {
		return
	}
	if r.sent == 0 {
		// The first send of a request whose first output is another engine's.
		r.req.ClientITL = append(r.req.ClientITL, stepGap)
		r.req.ClientChunk = append(r.req.ClientChunk, total)
		r.sent, r.clientEnd = total, end
		return
	}
	if total-r.sent < d.cfg.StreamInterval {
		return
	}
	m := total - r.sent
	r.req.ClientITL = append(r.req.ClientITL, end-r.clientEnd+int64(m)*d.cfg.OutputTokenProcessingTime)
	r.req.ClientChunk = append(r.req.ClientChunk, m)
	r.sent, r.clientEnd = total, end
}

// flushUndelivered sends the client the tokens a finishing request still holds under
// StreamInterval: those emitted and not yet delivered, including the finishing step's own
// (output_processor.py:413-418@3b3ffc97).
func (d *EngineDriver) flushUndelivered(r *driverReq, f engine.Finished, end int64) {
	if d.cfg.StreamInterval <= 1 || f.Reason == engine.FinishError || r.sent >= r.emitted || !r.req.TTFTSet {
		return
	}
	m := r.emitted - r.sent
	r.req.ClientITL = append(r.req.ClientITL, end-r.clientEnd+int64(m)*d.cfg.OutputTokenProcessingTime)
	r.req.ClientChunk = append(r.req.ClientChunk, m)
	r.sent, r.clientEnd = r.emitted, end
}

// stallLimit is the progress watchdog's limit (EngineDriverConfig.StallSteps), for each of its counts.
func (d *EngineDriver) stallLimit() int {
	if d.cfg.StallSteps <= 0 {
		return DefaultStallSteps
	}
	return d.cfg.StallSteps
}

// noteStep counts a step that ran requests toward the progress watchdog (SIM-7). It ran a forward
// pass, so it ends a run of idle schedules (noteIdle).
func (d *EngineDriver) noteStep(now int64) {
	d.stalledSteps++
	d.idleSteps = 0
	if d.stalledSteps > d.stallLimit() && d.stallErr == nil {
		d.stallErr = fmt.Errorf("%w: %d engine steps in a row, to %d µs, emitted no token and finished no request while %d request(s) waited",
			ErrNoProgress, d.stalledSteps-1, now, len(d.reqs))
	}
}

// noteIdle counts a schedule that ran no forward pass (a dummy-only or empty batch) toward the
// progress watchdog (SIM-7, inference-sim#2927). Such schedules continue only while the engine asks
// to be stepped again (NextWake), so the count passes the limit only when an engine polls for ever
// with nothing new to act on: legitimate idle polling ends in a forward pass, a token, a finish, a
// transfer landing or a new request, each of which resets it.
func (d *EngineDriver) noteIdle(now int64) {
	d.idleSteps++
	if d.idleSteps > d.stallLimit() && d.stallErr == nil {
		// A group's leader counts for the group, so it names what every rank's driver holds.
		held, by := len(d.reqs), "the driver"
		if len(d.members) > 0 {
			by = "the group's drivers"
			for _, m := range d.members {
				held += len(m.reqs)
			}
		}
		d.stallErr = fmt.Errorf("%w: %d schedules in a row, to %d µs, ran no forward pass while the engine still asked to be stepped; %d request(s) held by %s",
			ErrNoProgress, d.idleSteps-1, now, held, by)
	}
}

// resetIdle ends a run of idle schedules (noteIdle): the engine has something new to act on. A
// group member's news is the group's, whose leader counts its idle steps (kickGroup).
func (d *EngineDriver) resetIdle() {
	d.idleSteps = 0
	if d.leader != nil {
		d.leader.idleSteps = 0
	}
}

// noteProgress resets the progress watchdog: a request emitted a token or finished.
func (d *EngineDriver) noteProgress() { d.stalledSteps, d.idleSteps = 0, 0 }

// addToEngine adds er to the engine at now. A new request is something new for an engine to act on,
// so it ends a run of idle schedules (noteIdle), when the engine takes it.
func (d *EngineDriver) addToEngine(er engine.Request, now int64) error {
	if err := d.eng.Add(er, now); err != nil {
		// A refused Add leaves no trace in the engine (engine.Engine.Add), so it is no news either.
		return err
	}
	d.resetIdle()
	return nil
}

// transferLanded tells the engine that transfer id landed at now: a tier copy, a pull, a peer
// WRITE or a released handoff hold. A landing is something new for an engine to act on, so it ends
// a run of idle schedules (noteIdle).
func (d *EngineDriver) transferLanded(id engine.TransferID, now int64) error {
	d.resetIdle()
	return d.eng.TransferDone(id, true, now)
}

// StallErr is the progress watchdog's error, nil while the engine makes progress (SIM-7). The
// host checks it after each event and fails the run on it.
func (d *EngineDriver) StallErr() error { return d.stallErr }

// finishUnrun ends the requests a scheduling decision finished without running them
// (engine.Batch.Finished, blis-schemas 45f1d4e), at now: vLLM's update_from_output of a step that
// ran nothing finishes a failed KV load under kv_load_failure_policy "fail" as FINISHED_ERROR
// (vllm/v1/core/sched/scheduler.py:2894-2917@3b3ffc97). Such a request never appears in a Result,
// so without this it would stay on the driver's books, never done. An ID the driver does not hold
// is skipped, as apply skips one: a decode handoff whose pull the host failed (FailRemote) left
// the books when the cluster dropped it.
func (d *EngineDriver) finishUnrun(fs []engine.Finished, now int64) {
	for _, f := range fs {
		if r := d.reqs[f.ID]; r != nil {
			d.finish(r, f, now)
		}
	}
}

// finish ends a request the engine finished at end. One the engine failed before it emitted
// anything (engine.FinishError: vLLM answers it with an error, no token, vllm/v1/engine/
// __init__.py:85-86@3b3ffc97) is unservable, as a request the engine refuses at Add is: it is
// dropped, not completed, so it adds no latency sample. Any other finish is a completion.
func (d *EngineDriver) finish(r *driverReq, f engine.Finished, end int64) {
	if f.Reason != engine.FinishError || r.emitted > 0 {
		d.complete(r, f, end)
		return
	}
	req := r.req
	d.Metrics.DroppedUnservable++
	d.Metrics.RecordUnserved(req, false)
	delete(d.Metrics.Requests, req.ID)
	d.dropReq(req.ID)
	if d.unserved == nil {
		d.unserved = map[string]bool{}
	}
	// Its deadline, if one is pending, no longer applies (driverTimeoutEvent).
	d.unserved[req.ID] = true
	// A drop reaches the done callback as StateQueued, as a request the engine refuses at Add
	// does: SessionManager.OnComplete cancels the session on it (BC-17) and the cluster reports
	// it DoneDropped. A request the engine had admitted is StateRunning here, which both would
	// read as a completion, so a session would go on to its next round.
	req.State = StateQueued
	d.done(req, end)
}

// complete records a finished request as the compatibility engine's recordRequestCompletion
// does, with the engine's own output count.
func (d *EngineDriver) complete(r *driverReq, f engine.Finished, end int64) {
	req := r.req
	req.State = StateCompleted
	req.DepartureTime = end
	req.GeneratedTokens = f.OutputTokens
	// The computed-token count the host's session manager reads for the output a turn actually
	// produced (ProgressIndex - InputLen), as the compatibility engine leaves it: the prompt plus
	// every sampled token but the last, which is never fed back.
	req.ProgressIndex = req.InputLen() + int64(max(f.OutputTokens-1, 0))
	// A push-model prefill leg ends by length (FINISH_LENGTH(0)) when its transfer is done; it is not a
	// client response capped at a budget, so it is not a length cap of the run.
	if f.Reason == engine.FinishLength && !r.prefillLeg {
		req.LengthCapped = true
		d.Metrics.RecordLengthCapped(req)
	}
	var itlSum int64
	for _, v := range req.ITL {
		itlSum += v
	}
	var overhead int64
	if len(req.OutputTokens) > 0 {
		overhead = d.cfg.PostDecodeFixedOverhead
	}
	e2e := req.FirstTokenTime + itlSum + overhead
	var itl float64
	if f.OutputTokens > 0 {
		itl = float64(itlSum) / float64(max(f.OutputTokens-1, 1))
	}
	// The completion is ordered by the clock it is processed at (Completion.Clock): the step's end,
	// or its start for a batch applied at its start, as the compatibility engine's host loop
	// processes it.
	clock := end
	if d.cfg.ApplyAtStepStart {
		clock = d.Clock
	}
	d.Metrics.RecordCompletion(Completion{
		Req: req, TTFT: req.FirstTokenTime, OutputTokens: f.OutputTokens, E2E: e2e, ITL: itl,
		Steps: d.stepIdx - r.scheduledIdx, Clock: clock, Overhead: overhead,
	})
	d.dropReq(req.ID)
	d.done(req, end)
}

func (d *EngineDriver) done(req *Request, at int64) {
	if d.OnRequestDone != nil {
		for _, next := range d.OnRequestDone(req, at) {
			d.InjectArrival(next)
		}
	}
}

// Evict ends a request the gateway evicts in flight, waiting or running, at now: the engine frees
// it (Finish with FinishAbort), and it leaves the instance's books without a completion, as a
// gateway-evicted request does on the compatibility path (counted by the cluster). It reports
// whether the instance held req.
func (d *EngineDriver) Evict(req *Request, now int64) bool {
	defer d.drainPeer(now)
	r := d.reqs[req.ID]
	if r == nil || req.State == StateCompleted || req.State == StateTimedOut {
		return false
	}
	if err := d.eng.Finish(req.ID, engine.FinishAbort, now); err != nil {
		panic(fmt.Sprintf("engine driver: Finish(%s, abort): %v", req.ID, err))
	}
	d.noteFreed(req.ID)
	d.abandonWrites(req.ID, now)
	// The cluster counts this failure. A partial response can outlive the evicted leg.
	d.Metrics.markFailed(req.ID)
	req.State = StateCompleted
	d.dropReq(req.ID)
	d.kick(now)
	return true
}

// DrainWaiting removes the requests waiting in the engine's queue that it has not started (never
// scheduled, or preempted before emitting a token), except those keep names (nil keeps none), in
// queue order (arrival time, then request ID; R2), for a drained instance whose cluster re-routes
// them: the engine ends each (Finish, abort), which frees what it holds, and it leaves the
// instance's books without a completion or a drop. Its per-request records here (its request
// record and its scheduling delay) go with it, so the instance it is routed to records them
// alone; its own fields (ArrivalTime) are kept. The instance's counters keep what happened on it
// (its admission, prefix-cache lookups and preemptions). A request that has emitted a token, a
// decode leg whose prompt a peer computed, and the prefill leg of a push pair stay: they finish
// where they are.
func (d *EngineDriver) DrainWaiting(now int64, keep func(*Request) bool) []*Request {
	defer d.drainPeer(now)
	drained := make([]*driverReq, 0, len(d.reqs))
	for _, r := range d.reqs {
		if r.req.State == StateQueued && r.emitted == 0 && !r.resumed && !r.remote && !r.prefillLeg &&
			(keep == nil || !keep(r.req)) {
			drained = append(drained, r)
		}
	}
	sort.Slice(drained, func(i, j int) bool { // queue order: arrival, then ID for a tie (R2)
		a, b := drained[i].req, drained[j].req
		if a.ArrivalTime != b.ArrivalTime {
			return a.ArrivalTime < b.ArrivalTime
		}
		return a.ID < b.ID
	})
	out := make([]*Request, len(drained))
	for i, r := range drained {
		out[i] = r.req
	}
	for _, req := range out {
		id := req.ID
		if err := d.eng.Finish(id, engine.FinishAbort, now); err != nil {
			panic(fmt.Sprintf("engine driver: Finish(%s, abort) to drain it: %v", id, err))
		}
		d.noteFreed(id)
		d.abandonWrites(id, now)
		d.dropReq(id)
		delete(d.Metrics.Requests, id)
		delete(d.Metrics.RequestSchedulingDelays, id)
	}
	if len(out) > 0 {
		d.kick(now)
	}
	return out
}

// SetKVEventSink makes the engine publish its prefix-cache changes to sink, each batch's at the
// instant its step ends, as the router's precise-prefix producer ingests them. The engine must be
// able to publish them (an EnableKVEvents method); otherwise it is refused, naming it.
func (d *EngineDriver) SetKVEventSink(sink func(at int64, events []KVEvent)) error {
	p, ok := d.eng.(interface{ EnableKVEvents() })
	if !ok {
		return fmt.Errorf("engine driver: the engine %T does not publish KV events", d.eng)
	}
	p.EnableKVEvents()
	d.kvEventSink = sink
	return nil
}

// KVEventsCarryIdentity reports whether the engine's stored-block events name the adapter and the
// extra keys that keyed each block's hash (a KVEventsCarryIdentity method on the engine). An engine
// that does not say publishes events a router cannot tell an adapter's blocks apart by.
func (d *EngineDriver) KVEventsCarryIdentity() bool {
	q, ok := d.eng.(interface{ KVEventsCarryIdentity() bool })
	return ok && q.KVEventsCarryIdentity()
}

// KVEventsRefusal is why a router cannot index the engine's KV events, for an engine that says
// (a KVEventsRefusal method, the vLLM engine for a full-attention group at a block size
// other than its hash block size); nil otherwise.
func (d *EngineDriver) KVEventsRefusal() error {
	if q, ok := d.eng.(interface{ KVEventsRefusal() error }); ok {
		return q.KVEventsRefusal()
	}
	return nil
}

func tokenIDs(in []int32) []TokenID {
	out := make([]TokenID, len(in))
	for i, v := range in {
		out[i] = TokenID(v)
	}
	return out
}

// ServerSeriesSpan is the bin width of the engine's server time series and the last instant it
// recorded anything (0, 0 for an engine that records none: one without a ServerSeriesSpan query).
func (d *EngineDriver) ServerSeriesSpan() (interval, end int64) {
	if q, ok := d.eng.(interface{ ServerSeriesSpan() (int64, int64) }); ok {
		return q.ServerSeriesSpan()
	}
	return 0, 0
}

// ServerSeriesBlock is the engine's server time series as id, binned to end, as a block holding
// this one engine; nil for an engine that records none.
func (d *EngineDriver) ServerSeriesBlock(id string, end int64) (*ServerSeriesOutput, error) {
	q, ok := d.eng.(interface {
		ServerSeriesBlock(id string, end int64) ([]byte, error)
	})
	if !ok {
		return nil, nil
	}
	b, err := q.ServerSeriesBlock(id, end)
	if err != nil || b == nil {
		return nil, err
	}
	var out ServerSeriesOutput
	if err := json.Unmarshal(b, &out); err != nil {
		return nil, fmt.Errorf("engine driver: the engine's server series: %w", err)
	}
	return &out, nil
}

// CachedBlockHashes, CPUBlockHashes and TierBlockHashes are the hashes of the blocks the engine's
// prefix cache, its CPU KV tier and its secondary offload tiers publishing as medium name hold,
// sorted, for an engine that reports them; nil otherwise.
func (d *EngineDriver) CachedBlockHashes() []string {
	if q, ok := d.eng.(interface{ CachedBlockHashes() []string }); ok {
		return q.CachedBlockHashes()
	}
	return nil
}

func (d *EngineDriver) CPUBlockHashes() []string {
	if q, ok := d.eng.(interface{ CPUBlockHashes() []string }); ok {
		return q.CPUBlockHashes()
	}
	return nil
}

func (d *EngineDriver) TierBlockHashes(name string) []string {
	if q, ok := d.eng.(interface{ TierBlockHashes(string) []string }); ok {
		return q.TierBlockHashes(name)
	}
	return nil
}

// PostDecodeFixedOverhead is the host's fixed per-request work at completion.
func (d *EngineDriver) PostDecodeFixedOverhead() int64 { return d.cfg.PostDecodeFixedOverhead }

// Snapshot is the engine's state, for routing.
func (d *EngineDriver) Snapshot() engine.State { return d.eng.Snapshot() }

// QueueDepth and BatchSize are the engine's waiting and running counts.
func (d *EngineDriver) QueueDepth() int { return d.eng.Snapshot().Waiting }
func (d *EngineDriver) BatchSize() int  { return d.eng.Snapshot().Running }

// HasWork reports whether the engine holds a request.
func (d *EngineDriver) HasWork() bool { return len(d.reqs) > 0 }

// BusyUntil is when the GPU finishes the batches in flight.
func (d *EngineDriver) BusyUntil() int64 { return max(d.gpuFreeAt, d.pipelineDrainsAt) }

// EngineMetricsAt is what a scrape of the model server at t sees, from the engine's state.
func (d *EngineDriver) EngineMetricsAt(t int64) EngineMetrics {
	em := d.engineMetricsAt(t)
	if !d.emSeen || !em.sameState(d.lastEM) {
		d.emSeq++
		d.emSeen = true
		d.lastEM = em
	}
	em.Seq = d.emSeq
	return em
}

func (d *EngineDriver) engineMetricsAt(t int64) EngineMetrics {
	em := d.engineGaugesAt(t)
	// Use the engine's current publication on both scrape paths. Prometheus
	// retains old label sets, even two with the same update timestamp.
	if q, ok := d.eng.(interface{ PublishedLoRA() (string, int64, bool) }); ok {
		if names, at, published := q.PublishedLoRA(); published {
			em.AdapterUpdatedAt = at
			em.RunningAdapters = adapterList(names)
			sort.Strings(em.RunningAdapters)
			em.WaitingAdapters = append([]string(nil), em.RunningAdapters...)
		}
	}
	// The KV offload series, for an engine that reports them (an OffloadMetrics query). The info
	// series is static once published, so its count stands for it in sameState.
	if q, ok := d.eng.(interface {
		OffloadMetrics() ([]string, []map[string]string, int64, int64)
	}); ok {
		em.OffloadInfoKeys, em.OffloadInfo, em.OffloadLoadBytes, em.OffloadStoreBytes = q.OffloadMetrics()
	}
	// The tiering manager's own published series, for an engine that runs a tiering secondary tier.
	if q, ok := d.eng.(interface{ OffloadTieringMetrics() []engine.Family }); ok {
		em.OffloadTiering = q.OffloadTieringMetrics()
	}
	return em
}

func (d *EngineDriver) engineGaugesAt(t int64) EngineMetrics {
	if d.cfg.ScrapeEngineMetrics {
		// The engine's own published view (the compatibility engine's, at its last step end).
		m := d.eng.Metrics(t)
		v := func(name string) float64 {
			x, _ := m.Value(name)
			return x
		}
		em := EngineMetrics{PublishedAt: m.At, Waiting: int(v("num_requests_waiting")), Prompt: scrapedPromptCounters(m),
			Running: int(v("num_requests_running")), KVUsage: v("kv_cache_usage_perc"),
			Preemptions: int64(v("num_preemptions"))}
		if f, ok := m.Family("lora_requests_info"); ok && len(f.Samples) == 1 {
			// The adapters with a running or waiting request, as the engine's
			// lora_requests_info labels list them.
			em.AdapterUpdatedAt = m.At
			em.RunningAdapters = adapterList(f.Samples[0].Labels["running_lora_adapters"])
			em.WaitingAdapters = adapterList(f.Samples[0].Labels["waiting_lora_adapters"])
		}
		return em
	}
	s := d.eng.Snapshot()
	usage := 0.0
	if s.KVBlocksTotal > 0 {
		usage = float64(s.KVBlocksUsed) / float64(s.KVBlocksTotal)
	}
	var prompt PromptCounters
	if q, ok := d.eng.(publishedCounter); ok {
		prompt = readPromptCounters(q.PublishedCounter)
	}
	return EngineMetrics{PublishedAt: t, Waiting: s.Waiting, Running: s.Running, KVUsage: usage, Prompt: prompt,
		Preemptions: d.Metrics.PreemptionCount}
}

// adapterList splits a comma-joined adapter list; nil for none.
func adapterList(s string) []string {
	if s == "" {
		return nil
	}
	return strings.Split(s, ",")
}

func int32s(ts []TokenID) []int32 {
	out := make([]int32, len(ts))
	for i, t := range ts {
		out[i] = int32(t)
	}
	return out
}

// engineRefused ends the run of an engine whose Schedule or Complete returned an error wrapping engine.ErrRefused,
// at now: the engine met a state its model refuses by name. The driver stops scheduling on it and gives every
// request it holds a fate, dropped as unservable, naming the cause (SIM-7); a request that arrives later is
// dropped the same way. It reports whether err was such a refusal; any other error is a failure of the run.
func (d *EngineDriver) engineRefused(err error, now int64) bool {
	if !errors.Is(err, engine.ErrRefused) {
		return false
	}
	if d.refused != nil {
		return true
	}
	d.refused = err
	d.refusal = &EngineRefusal{AtUs: now, Cause: refusalCause(err)}
	ids := make([]string, 0, len(d.reqs))
	for id := range d.reqs {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	logrus.Warnf("engine refused at %d µs, ending its run: %v; its %d request(s) are dropped as unservable", now, err, len(ids))
	for _, id := range ids {
		if r := d.reqs[id]; r != nil {
			req := r.req
			d.dropReq(id)
			d.unserved = markUnserved(d.unserved, id)
			d.dropRefused(req, err, now)
		}
	}
	d.refusal.Held = len(ids)
	d.inFlight = nil
	return true
}

func markUnserved(m map[string]bool, id string) map[string]bool {
	if m == nil {
		m = map[string]bool{}
	}
	m[id] = true
	return m
}

// dropRefused records req as dropped unservable because the engine refused (engineRefused), and reports it done.
func (d *EngineDriver) dropRefused(req *Request, err error, at int64) {
	if d.refusal != nil {
		d.refusal.Dropped++ // by request: those held at the refusal and every arrival after it, in the same microsecond or later
	}
	d.Metrics.DroppedUnservable++
	d.Metrics.RecordUnserved(req, false)
	delete(d.Metrics.Requests, req.ID)
	// A drop reaches the done callback as StateQueued, as a request the engine refuses at Add does.
	req.State = StateQueued
	d.done(req, at)
}

// EngineRefusal is the engine's mid-run refusal as the driver recorded it (engineRefused).
type EngineRefusal struct {
	AtUs  int64
	Cause string
	// Held is the requests the engine held when it refused; Dropped is every request the refusal dropped: those
	// held and each that arrived after, in the same microsecond or later.
	Held    int
	Dropped int
}

// Refusal is the refusal that ended the engine's run, nil when it ran on.
func (d *EngineDriver) Refusal() *EngineRefusal { return d.refusal }

// refusalCause is the engine's statement of what it refuses, without the sentinel's own word in front.
func refusalCause(err error) string {
	return strings.TrimPrefix(err.Error(), engine.ErrRefused.Error()+": ")
}

// emittedOrderNames says whether order names as many requests as emitted holds and each of them
// is in it: then it is the engine's batch order and is followed; otherwise the driver sorts the
// ids itself. It allocates nothing, since it runs every step; an order that repeats one id while
// leaving another out is an engine fault its own tests catch.
func emittedOrderNames[V any](order []string, emitted map[string]V) bool {
	if len(order) != len(emitted) {
		return false
	}
	for _, id := range order {
		if _, ok := emitted[id]; !ok {
			return false
		}
	}
	return true
}
