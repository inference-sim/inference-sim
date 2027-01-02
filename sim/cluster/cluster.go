package cluster

import (
	"container/heap"
	"fmt"
	"math"
	"math/rand"
	"slices"
	"sort"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/trace"
	"github.com/sirupsen/logrus"
)

// ClusterSimulator orchestrates N InstanceSimulator replicas behind a shared clock.
// Events from all instances are processed in global timestamp order;
// ties are broken by lowest instance index for determinism.
type ClusterSimulator struct {
	// abortErr is the error the gateway aborted the run with (GatewayHost.Abort).
	abortErr  error
	config    DeploymentConfig
	instances []*InstanceSimulator
	// byID finds an instance by its ID without a scan (DEV-5). addInstance keeps it with instances;
	// instanceByID rebuilds it when the slice was replaced under it.
	byID              map[InstanceID]*InstanceSimulator
	clock             int64
	hasRun            bool
	aggregatedMetrics *sim.Metrics

	// maxNodesSpanned is the largest number of physical nodes any single instance has
	// occupied (#1530). 0/1 = every instance is single-node. Exported via
	// MaxNodesSpanned() so `blis run --trace-output` can record it in the trace header;
	// replay refuses a trace whose fleet spanned nodes, because it cannot reconstruct
	// one (node pools are run-only) and would otherwise silently replay the workload at
	// single-node speed.
	maxNodesSpanned int

	// Request pipeline: arrivals go to the gateway, which dispatches or rejects them.
	clusterEvents ClusterEventQueue
	// queuedKeys holds the key of every queued cluster event, so schedule can refuse a
	// second event with the same key (DEV-2).
	queuedKeys map[eventKey]struct{}
	// The cluster's senders of events (eventKey): each counts only the events it sent.
	lifecycleSender   eventSender
	workloadSender    eventSender
	routerSender      eventSender
	kvConnectorSender eventSender
	autoscalerSender  eventSender
	// clusterAutoscaler decides node counts from the pending-placement queue (cluster_autoscaler.go);
	// nil for none.
	clusterAutoscaler ClusterAutoscaler
	// lastDemandAt is when each model last had a request arrive (scale to zero, #909).
	lastDemandAt map[string]int64
	// heldSince is when each request held for a cold start was first held, and coldStarted the
	// models a request has started a replica for and that have none serving yet (scale from zero, #908).
	heldSince       map[string]int64
	coldStarted     map[string]bool
	instanceSenders map[InstanceID]*eventSender
	// testSender is the sender of events tests schedule by hand (senderTest).
	testSender *eventSender
	// plugins hosts the plugin instances of the run on its clock (plugin_host.go); nil when none
	// is hosted, and then nothing of it runs.
	plugins *pluginHost
	// pluginWakeGuard is the plugin wake guard's bound (SetPluginWakeGuard); zero means
	// DefaultPluginWakeGuard.
	pluginWakeGuard int
	// pluginsHeld is the work hosted plugins held when the run ended (PluginsHeldAtEnd).
	pluginsHeld []PluginHeldWork
	// loops is the pool hosted control loops scale (control_loop_host.go); nil when no loop is
	// hosted, and then nothing of it runs.
	loops *loopPool
	// permuteSchedule, set only by the permutation test, gives every queued event a random
	// salt that orders events of equal key (eventKey). Equal keys never occur, so a run's
	// Result must not depend on it.
	permuteSchedule *rand.Rand
	// observePop, set only by tests, sees the key of every event the loop takes.
	observePop        func(eventKey)
	gateway           Gateway
	daemonQueued      int            // daemon events in clusterEvents: gateway callbacks and plugin wakes (they do not keep the run alive)
	ffStack           []int          // nextRequestWork's scratch stack of heap indices
	rejectedRequests  int            // INV-1: requests an admission check refused
	routingRejections int            // INV-1: requests no endpoint could serve
	gatewayRejected   int            // INV-1: requests flow control rejected at capacity
	shedByTier        map[string]int // per-SLOClass shedding: admission rejections + flow-control rejections and expiries + in-flight evictions
	// injectedByClass: per-SLOClass arrival counter. Incremented in ClusterArrivalEvent.Execute
	// before any drop/route/admission decision. Goodput denominator (issue #1409, BC-5).
	injectedByClass map[string]int64
	// arrivals counts the requests that arrived at the cluster (ClusterArrivalEvent passed the
	// arrival gate), each once: a drain redirect re-arrives a request and is not counted again.
	// It is observed independently of INV-1's terminal buckets, so generated == arrivals and
	// injected == arrivals - rejected can be checked against their sum (#1871).
	arrivals int
	// fates is the run's fate ledger (DEV-9, SIM-8): every request created, and the one fate
	// each ends with. liveRequests are the requests that have arrived and have no fate yet, by
	// ID; fateErr is the first ledger error, which fails the run.
	fates *sim.FateLedger
	// requestFacts are what a request row states that no metric keeps: each created request's
	// arrival, prompt length and tags, by ID (RequestFacts).
	requestFacts  map[string]RequestFact
	liveRequests  map[string]*sim.Request
	fateErr       error
	trace         *trace.SimulationTrace // nil when trace-level is "none" (BC-1: zero overhead)
	requestSource RequestSource          // Source of requests to inject as arrival events. Drained once by Run().
	// inInstanceEvent is true while an instance's own event runs: its terminal counters are compared around
	// the event (afterInstanceEvent). A push-model leg that ends outside it (a WRITE landing, a peer message)
	// is not in that comparison, so pushLegDone releases its in-flight slot itself.
	inInstanceEvent  bool
	inFlightRequests map[string]int // instance ID → dispatched-but-not-completed count (#463)
	// inFlightSamples is the step function of the in-flight total across instances, one
	// sample per change, and measuredUnserved the measured-phase requests the cluster itself
	// never served (rejected, shed, dropped at decode KV). Both feed the --metrics-path
	// measured-window aggregates (#1938).
	inFlightSamples  []sim.InFlightSample
	measuredUnserved int
	gatewayEvicted   int                 // INV-1: requests the gateway evicted in flight
	gatewayExpired   int                 // INV-1: requests that expired in flow control
	gatewayTimedOut  int                 // INV-1: requests whose client deadline passed in the gateway (counted in TimedOutRequests)
	poolMembership   map[string]PoolRole // instance ID → pool role (nil when disaggregation disabled)

	// PD disaggregation state (PR2)
	parentRequests            map[string]*ParentRequest // parent request ID → tracking record
	pendingPrefillCompletions map[string]string         // prefill sub-req ID → parent ID
	pendingDecodeCompletions  map[string]string         // decode sub-req ID → parent ID
	finishedParents           []*ParentRequest          // parents ended in the current event; the loop drops their tokens next (releaseParentTokens)
	// pendingPrefillByInstance and pendingDecodeByInstance index the two maps above by the instance
	// that serves the sub-request (the parent's PrefillInstanceID, DecodeInstanceID), so the detectors
	// that run after each instance's event visit that instance's pending sub-requests and not every
	// pending sub-request of the cluster. Kept in step by the set and clear methods.
	pendingPrefillByInstance map[string]map[string]string
	pendingDecodeByInstance  map[string]map[string]string
	pdEvictedAfterPrefill    int // INV-1: parents the gateway evicted in transfer or decode (counted gatewayEvicted)
	// drainWatches are the P/D pods a WAIT or REDIRECT drain set Draining, in the order their drains
	// began, with the handoffs open to or from them (pd_drain.go); empty unless a P/D pod drains.
	drainWatches []*drainWatch
	// The push-model pairs' own counts (pd_push.go): their prefill completions (included in
	// pdPrefillCompletedCount, which corrects the completed total), their decode sub-requests in
	// pendingDecodeCompletions (a push decode sub-request is pending from dispatch, not from the
	// end of the transfer), requests refused for want of a routable decode instance, and the rooms in use.
	pushPrefillCompleted int
	pushDecodePending    int
	pushDroppedUnrouted  int
	pushRooms            map[int64]string
	// transfersInitiated counts every request that reaches
	// KVTransferStartedEvent (issue #1343: both successful reservations
	// that enter the transfer pipeline AND drop-at-start cases where the
	// decode pod was unroutable or reservation failed — dropAtStart also
	// bumps this counter). This preserves the pre-#1343 "attempts"
	// semantics so INV-PD-3 (initiated == completed) still holds: every
	// drop-at-start also schedules a zero-duration
	// KVTransferCompletedEvent that increments transfersCompleted.
	transfersInitiated int
	// transfersCompleted counts every KVTransferCompletedEvent that fires —
	// successful promotions, late drops (decode pod became non-routable
	// mid-transfer), and degenerate completions scheduled by dropAtStart.
	transfersCompleted      int
	pdPrefillCompletedCount int // prefill sub-requests that completed (for INV-1 correction)
	// pdPrefillOutputTokens are the tokens completed prefill sub-requests sampled (the proxy's
	// max_tokens 1 leg, PDPrefillSamplesFirstToken): the prefill instance generated them, but the
	// client receives the decode leg's output only, so the cluster's output count excludes them.
	pdPrefillOutputTokens  int
	pdDecodeCompletedCount int // decode sub-requests that completed (for INV-1 in-flight tracking)
	pdDecodeTimedOutCount  int // decode sub-requests that timed out (for INV-1 in-flight tracking)
	droppedAtDecodeKV      int // requests dropped due to insufficient KV at decode
	gatewayUnservable      int // requests refused before dispatch because they cannot be served
	// pdLinks arbitrates the links concurrent transfers share: the offload-tier copies of every
	// engine always (#2108), and the handoffs when pdContention is set (PDTransferContention, #1922;
	// otherwise they are priced as if alone). pdLinkFlows maps each handoff in it to its
	// parent, and pdLinkWakeGen invalidates every wake but the latest scheduled.
	pdLinks       *LinkArbiter
	pdContention  bool
	tierCopies    int // offload-tier copies admitted to pdLinks
	pdLinkFlows   map[FlowID]*ParentRequest
	pdLinkWakeGen int64
	// tierLinkFlows maps each offload-tier copy in the arbiter to the instance whose engine started
	// it: the copies share the arbiter's links with the handoffs and with each other (#2108).
	tierLinkFlows map[FlowID]tierCopy
	// peers carries the messages of Peered engines (peer_network.go); nil until one registers.
	peers *peerNetwork
	// prefillHolds maps each parent whose prefill KV a prefill instance still holds for the
	// decode pull (DeploymentConfig.PDPrefillKVHold, INV-PD-7) to the blocks held;
	// heldBlockRefs counts, per prefill instance, how many holds pin each block, and
	// heldKVPeakTokens is each instance's peak of distinct held tokens.
	prefillHolds     map[string][]int64
	heldBlockRefs    map[string]map[int64]int
	heldKVPeakTokens map[string]int64
	// remotePulls are the handoffs an engine driven through engine.Engine holds before it starts
	// their pull, by decode sub-request ID (startPull).
	remotePulls map[string]*ParentRequest

	// Phase 1A: node/GPU placement manager. Nil when NodePools is empty (backward-compat).
	placement *PlacementManager

	// Phase 1C: model autoscaler pipeline. Nil when ModelAutoscalerIntervalUs == 0 (backward-compat, INV-6).
	autoscaler      *autoscalerPipeline
	pendingArrivals int // count of ClusterArrivalEvents not yet executed; used by scheduleNextTick to stop ticking when all work is done

	// sessionCallback is the raw onRequestDone parameter for session follow-up
	// generation in PD mode. Called from detectDecodeCompletions with the original
	// request (which carries SessionID). Separate from the per-instance closure to
	// avoid double-notifying tenantTracker (issue #884). Nil for non-session workloads.
	sessionCallback func(*sim.Request, int64) []*sim.Request
	// plannedRounds names the session rounds planned and never issued (SetPlannedRounds).
	plannedRounds func() []sim.PlannedRound
	// gate sends the later phases of a phased workload (SetGate).
	gate RequestGate
	// horizonReached is set when the horizon ends the requests still held.
	horizonReached bool

	// Data-parallel lockstep replicas (#1909). replicaOf maps each rank's instance ID to
	// its replica; both nil when every instance is an independent engine.
	dpReplicas []*dpReplica
	replicaOf  map[string]*dpReplica

	// liveBuilt counts the instances built while the cluster runs (addLiveInstance), which take
	// engine-factory indices past the deployment's NumInstances.
	liveBuilt int
	// pdRanks is which rank of each P/D pool a pod holds (pd_ranks.go); nil until the run's
	// first P/D scale-up.
	pdRanks *pdRanks
	// Scratch for the event loop's per-event bookkeeping, reused to avoid an allocation
	// per event.
	memberScratch  [1]*InstanceSimulator
	counterScratch []instanceCounters
	// startupErr is why construction could not build the deployment faithfully (an
	// ungroupable DP replica); Run returns it before simulating anything.
	startupErr error

	progressHook               sim.ProgressHook
	simClockProgressIntervalUs int64
	nextSnapshotClockUs        int64

	// arrivalHook fires once per fresh arrival (initial workload and
	// follow-ups from closed-loop sessions). It does NOT fire for requests
	// re-injected by the REDIRECT drain policy — whether or not a prior
	// ClusterArrivalEvent fired, emitting here would duplicate or create
	// a spurious record. Nil unless SetArrivalHook was called.
	//
	// Contract:
	//   - Fires at most once per (logical) request.
	//   - Called from ClusterArrivalEvent.Execute on the cluster's single
	//     Run() goroutine (no concurrency). Firing at execute time — not
	//     push time — is what makes the hook's stream non-decreasing in
	//     arrival time (INV-15; the clock invariant it used to cite is INV-3,
	//     which is about the clock the loop advances, not this input stream).
	//   - Must be cheap (recording-only). Heavy work belongs in Run finalization.
	//   - Receives the *sim.Request pointer the cluster will inject. The hook
	//     must not mutate the request — it is shared with the cluster pipeline.
	//
	// Determinism (INV-6): the hook sees requests in the same monotonic
	// non-decreasing ArrivalTime order the cluster enqueues them.
	// fireArrivalHook() panics on a regression.
	arrivalHook func(*sim.Request)
	// arrivalGate, when set, decides at each arrival whether the client sends it
	// (arrival_gate.go). Nil for every workload but the agentic replay.
	arrivalGate ArrivalGate
	// unservedHook, when set, is told of every request the cluster refuses or drops
	// (arrival_gate.go). Nil for every workload but the agentic replay.
	unservedHook        func(req *sim.Request, now int64) []*sim.Request
	lastArrivalHookTime int64 // monotonicity guard for arrivalHook (us)
}

// effectiveAnalyzerConfig applies WVA reference defaults to zero-valued fields.
// Zero values mean "not configured by caller" — fill with defaults so callers
// only need to set ModelAutoscalerIntervalUs to enable the autoscaler.
func effectiveAnalyzerConfig(cfg V2SaturationAnalyzerConfig) V2SaturationAnalyzerConfig {
	if cfg.KvCacheThreshold == 0 {
		cfg.KvCacheThreshold = 0.8
	}
	if cfg.ScaleUpThreshold == 0 {
		cfg.ScaleUpThreshold = 0.8
	}
	if cfg.ScaleDownBoundary == 0 {
		cfg.ScaleDownBoundary = 0.4
	}
	if cfg.AvgInputTokens == 0 {
		cfg.AvgInputTokens = 512
	}
	if cfg.MinReplicas == 0 {
		cfg.MinReplicas = 1
	}
	return cfg
}

// NewClusterSimulator creates a ClusterSimulator with N instances.
// Requests are pulled from requestSource (which yields in non-decreasing
// ArrivalTime order, exactly once each) at the start of Run().
//
// onRequestDone is an optional callback invoked when a request reaches a terminal state
// (completed, length-capped, timed out, or dropped). The callback returns follow-up
// requests which are routed through the cluster pipeline (not injected locally).
// Pass nil for non-session workloads.
//
// Panics if config.NumInstances < 1 or if requestSource is nil.
func NewClusterSimulator(config DeploymentConfig, requestSource RequestSource, onRequestDone func(*sim.Request, int64) []*sim.Request) *ClusterSimulator {
	cs, err := BuildClusterSimulator(config, requestSource, onRequestDone)
	if err != nil {
		panic(fmt.Sprintf("ClusterSimulator: %v", err))
	}
	return cs
}

// BuildClusterSimulator is NewClusterSimulator for a caller that reports a refusal to its user:
// it returns the error when an instance's engine cannot be built from the scenario (a combination
// the engine refuses, such as KV transfer with data parallelism), and still panics on a
// programmer error (a nil source, an invalid pool topology). The engines are built at startup,
// before any event runs, so the error is a startup refusal and no simulation has begun.
func BuildClusterSimulator(config DeploymentConfig, requestSource RequestSource, onRequestDone func(*sim.Request, int64) []*sim.Request) (*ClusterSimulator, error) {
	if config.NumInstances < 1 {
		panic("ClusterSimulator: NumInstances must be >= 1")
	}
	if requestSource == nil {
		panic("ClusterSimulator: requestSource must not be nil (use NewSliceRequestSource(nil) for an empty workload)")
	}

	// Validate pool topology and overrides early (before instance construction).
	if config.PrefillInstances > 0 || config.DecodeInstances > 0 || config.SharedInstances > 0 || config.EncodeInstances > 0 {
		if err := ValidatePoolTopology(config.PrefillInstances, config.DecodeInstances, config.SharedInstances, config.EncodeInstances, config.NumInstances); err != nil {
			panic(fmt.Sprintf("ClusterSimulator: %v", err))
		}
	}

	// A KV handoff is priced by the decode driver's Environment from the move its engine states
	// (engine.Transfer.Move); the simulator owns only when it happens and has no transfer
	// formula of its own. But the decode engine learns where it pulls from only through its
	// request (engine.Request.Peer), so refuse a PD-enabled deployment that cannot say where a
	// prefill instance sits here, so KVTransferStartedEvent never meets that at runtime (R1).
	// Covers pure-shared clusters too (issue #1276): a shared-role pod can perform prefill and
	// therefore source a KV transfer.
	if config.PrefillInstances > 0 || config.SharedInstances > 0 {
		if config.InstanceEndpoint == nil {
			panic("ClusterSimulator: PD disaggregation requires DeploymentConfig.InstanceEndpoint: " +
				"a decode engine pulls from the prefill instance's node and rack, which only the " +
				"deployment knows, and the simulator has no placement of its own")
		}
	}
	// With contention on, concurrent handoffs share the links their demands cross (INV-P2-2,
	// #1922); the links and their rates are the Environment's, and the simulator has none of its own.
	if config.PDTransferContention {
		if config.PrefillInstances == 0 && config.SharedInstances == 0 {
			panic("ClusterSimulator: PDTransferContention is set but the deployment is not disaggregated")
		}
	}

	// Build pre-construction pool membership so instance construction can resolve per-pool config.
	// When disaggregation is disabled (all pool counts are 0), prePoolMembership is nil
	// and all instances use the global config (backward-compatible).
	var prePoolMembership map[string]PoolRole
	if config.PrefillInstances > 0 || config.DecodeInstances > 0 || config.SharedInstances > 0 || config.EncodeInstances > 0 {
		prePoolMembership = BuildPoolMembershipFromIndices(config.NumInstances, config.PrefillInstances, config.DecodeInstances, config.SharedInstances, config.EncodeInstances)
	}

	// instances and instanceMap are populated by the unified construction+placement loop below.
	// Declared here so they are available throughout NewClusterSimulator.
	instanceMap := make(map[InstanceID]*InstanceSimulator, config.NumInstances)

	// Initialize trace collector if tracing is enabled (BC-1: nil when none)
	var simTrace *trace.SimulationTrace
	if config.TraceLevel != "" && trace.TraceLevel(config.TraceLevel) != trace.TraceLevelNone {
		simTrace = trace.NewSimulationTrace(trace.TraceConfig{
			Level:           trace.TraceLevel(config.TraceLevel),
			CounterfactualK: config.CounterfactualK,
		})
	}

	cs := &ClusterSimulator{
		config:            config,
		instances:         make([]*InstanceSimulator, 0, config.NumInstances),
		requestSource:     requestSource,
		clusterEvents:     make(ClusterEventQueue, 0),
		lifecycleSender:   eventSender{id: senderLifecycle},
		workloadSender:    eventSender{id: senderWorkload},
		routerSender:      eventSender{id: senderRouter},
		kvConnectorSender: eventSender{id: senderKVConnector},
		autoscalerSender:  eventSender{id: senderAutoscaler},
		trace:             simTrace,
		inFlightRequests:  make(map[string]int, config.NumInstances),
		shedByTier:        make(map[string]int),
		injectedByClass:   make(map[string]int64),
		fates:             sim.NewFateLedger(),
		requestFacts:      make(map[string]RequestFact),
		liveRequests:      make(map[string]*sim.Request),
	}

	// PD disaggregation: set pool membership (topology already validated above). The gateway
	// decides per request whether and where to disaggregate.
	if config.PrefillInstances > 0 || config.DecodeInstances > 0 || config.SharedInstances > 0 {
		cs.poolMembership = prePoolMembership
		cs.parentRequests = make(map[string]*ParentRequest)
		cs.pendingPrefillCompletions = make(map[string]string)
		cs.pendingDecodeCompletions = make(map[string]string)
		cs.pendingPrefillByInstance = make(map[string]map[string]string)
		cs.pendingDecodeByInstance = make(map[string]map[string]string)
		cs.prefillHolds = make(map[string][]int64)
		if config.PDTransferContention {
			cs.pdContention = true
		}
		cs.heldBlockRefs = make(map[string]map[int64]int)
		cs.heldKVPeakTokens = make(map[string]int64)

		logrus.Infof("[cluster] PD disaggregation enabled: %d prefill, %d decode, %d shared (prefill-decode) instances",
			config.PrefillInstances, config.DecodeInstances, config.SharedInstances)

		// Issue #1276 D-2: shared-role pods resolve config via decode-wins precedence.
		// Note when the prefill pool's own configuration would have applied but is discarded.
		if config.SharedInstances > 0 && config.Roles.Prefill != nil && config.Roles.Prefill != config.Roles.Decode {
			logrus.Infof("[cluster] shared-role pods use the decode pool's configuration (the prefill pool's is ignored per PR1276 decode-wins rule)")
		}
	}

	// Phase 1A: initialize PlacementManager when node pools are configured.
	// Must happen BEFORE the unified construction loop so cs.placement is set.
	if len(config.NodePools) > 0 {
		provisionRng := sim.NewStream(config.Seed, streamNodeProvisioning)
		loadingRng := sim.NewStream(config.Seed, streamInstanceLoading)
		cs.placement = NewPlacementManager(config.NodePools, provisionRng, loadingRng, 0)
	}

	// Unified construction+placement loop: construct each InstanceSimulator AFTER placement
	// so the pool's GPU type (authoritative) is used instead of the CLI flag (SC-004).
	// TP=0 in ModelHardwareConfig means "not configured" — treat as 1 GPU per instance.
	// Each instance is placed, billed and sized at its own role's TP (#1543): a P/D pool's
	// tensor-parallel degree may differ from the global one.
	// Deferral accounting (#1529): count instances that fail startup placement so we
	// warn once after the loop instead of once per instance. A deferred instance waits in
	// the pending queue until a node becomes Ready or a pod's release frees room (#3100),
	// which may never happen — surface it (R1).
	var unplacedCount int
	var unplacedFirstErr error
	for idx := 0; idx < config.NumInstances; idx++ {
		id := InstanceID(fmt.Sprintf("instance_%d", idx))
		role := PoolRole(0)
		if prePoolMembership != nil {
			role = prePoolMembership[string(id)]
		}
		simCfg := config.resolveConfigForRole(role)
		tpDegree := max(simCfg.TP, 1) // R3: TP unset (0) means one GPU per instance
		gpus := simCfg.GPUFootprint() // the whole parallel group the instance's engine runs (#2260)

		if cs.placement != nil {
			// NodePools path: placement determines GPU type (authoritative).
			// Pass "" as gpuType so PlacementManager selects any available pool
			// (the pool's gpu_type is the authoritative source, not the CLI --gpu flag).
			nodeID, gpuIDs, matchedGPUType, err := cs.placement.PlaceInstance(id, config.Model, "", gpus)
			if err != nil {
				// No capacity — defer construction until the pending queue is retried
				// (placePending: a node becomes Ready, or a pod's release frees room).
				// Pass "" as gpuType (any pool) to match AddPending's placement semantics.
				// Collect deferrals here and warn ONCE after the loop (a cluster with
				// InitialNodes=0 defers every instance — one summary, not N copies).
				// Keep the FIRST error: instance_0's error is the most actionable (e.g.
				// the structurally-unsatisfiable "regardless of capacity" message would
				// otherwise be masked by a later instance's generic capacity error).
				unplacedCount++
				if unplacedFirstErr == nil {
					unplacedFirstErr = err
				}
				cs.placement.AddPendingAt(id, config.Model, "", tpDegree, gpus, simCfg, 0)
				continue
			}
			// Placement succeeded: use pool's GPU type (SC-004: pool-authoritative, not CLI flag).
			simCfg.GPU = matchedGPUType
			// Record how many nodes this instance spans, for the trace header (#1530).
			cs.recordNodeSpan(gpuIDs)
			inst, err := cs.buildInstance(idx, id, simCfg)
			if err != nil {
				return nil, err
			}
			inst.Model = config.Model
			inst.nodeID = nodeID
			inst.allocatedGPUIDs = gpuIDs
			if config.ScenarioEndpointTopology != nil {
				inst.endpointTopology.MixedSources = true
			}
			inst.TPDegree = tpDegree
			// #1529: cost = distinct-nodes-spanned × pool cost_per_hour. Single-node
			// instances are 1× (unchanged); a multi-node TP instance is billed per node.
			inst.CostPerHour = cs.placement.PlacedInstanceCostPerHour(gpuIDs)
			inst.warmUpRemaining = config.InstanceLifecycle.WarmUpRequestCount
			if config.InstanceLifecycle.WarmStartInitialInstances {
				// Pre-deployed cluster: startup instances skip loading delay and start Active.
				// Autoscaler-added instances (via direct_actuator.go) still use LoadingDelay.
				if inst.warmUpRemaining > 0 {
					inst.TransitionTo(sim.InstanceStateWarmingUp)
				} else {
					inst.TransitionTo(sim.InstanceStateActive)
				}
			} else {
				inst.TransitionTo(sim.InstanceStateLoading)
				cs.scheduleInstanceLoadedEvent(inst)
			}
			cs.addInstance(inst)
			instanceMap[id] = inst
			cs.inFlightRequests[string(id)] = 0
		} else {
			// No NodePools: the CLI --gpu flag (config.GPU) is the authoritative source
			// (backward-compat); resolveConfigForRole keeps it for the default role.
			inst, err := cs.buildInstance(idx, id, simCfg)
			if err != nil {
				return nil, err
			}
			inst.Model = config.Model
			if config.ScenarioEndpointTopology != nil {
				inst.endpointTopology = config.ScenarioEndpointTopology(id)
			}
			inst.warmUpRemaining = config.InstanceLifecycle.WarmUpRequestCount
			if inst.warmUpRemaining > 0 {
				inst.TransitionTo(sim.InstanceStateWarmingUp)
			} else {
				inst.TransitionTo(sim.InstanceStateActive)
			}
			cs.addInstance(inst)
			instanceMap[id] = inst
			cs.inFlightRequests[string(id)] = 0
		}
	}

	// One summary warning for all startup placement deferrals (#1529). The first
	// error text distinguishes a structurally-unsatisfiable request ("unsatisfiable
	// regardless of capacity" — a config error worth fixing) from a transient
	// shortfall; a shortfall is placed later only if a node becomes Ready or a pod's
	// release frees room (#3100).
	if unplacedCount > 0 {
		logrus.Warnf("[cluster] %d of %d instance(s) not placed at startup (first error: %v) — deferred to "+
			"pending; they are placed when a node becomes ready or a pod's release frees room",
			unplacedCount, config.NumInstances, unplacedFirstErr)
	}

	// Bind each data-parallel replica's ranks into a lockstep group (#1909).
	cs.startupErr = cs.buildDPReplicas(config, instanceMap)

	// Phase 1C: initialize autoscaler pipeline when ModelAutoscalerIntervalUs > 0 (issue #692).
	// Zero interval disables the autoscaler entirely (INV-6 backward-compat).
	// The default WVA pipeline (DefaultCollector → V2SaturationAnalyzer → UnlimitedEngine →
	// DirectActuator) is wired here. Tests that need custom components replace cs.autoscaler
	// after construction via same-package access.
	// R3: validate autoscaler float64 fields — NaN/Inf/negative values are configuration errors.
	if math.IsNaN(config.ModelAutoscalerIntervalUs) || math.IsInf(config.ModelAutoscalerIntervalUs, 0) {
		panic("ModelAutoscalerIntervalUs must not be NaN or Inf")
	}
	if config.ModelAutoscalerIntervalUs < 0 {
		panic("ModelAutoscalerIntervalUs must be ≥0 (0 = disabled)")
	}
	if math.IsNaN(config.ScaleUpStabilizationWindowUs) || math.IsInf(config.ScaleUpStabilizationWindowUs, 0) || config.ScaleUpStabilizationWindowUs < 0 {
		panic("ScaleUpStabilizationWindowUs must be a finite non-negative number")
	}
	if math.IsNaN(config.ScaleDownStabilizationWindowUs) || math.IsInf(config.ScaleDownStabilizationWindowUs, 0) || config.ScaleDownStabilizationWindowUs < 0 {
		panic("ScaleDownStabilizationWindowUs must be a finite non-negative number")
	}
	if math.IsNaN(config.HPAScrapeDelay.Mean) || math.IsInf(config.HPAScrapeDelay.Mean, 0) || config.HPAScrapeDelay.Mean < 0 {
		panic("HPAScrapeDelay.Mean must be a finite non-negative number")
	}
	if math.IsNaN(config.HPAScrapeDelay.Stddev) || math.IsInf(config.HPAScrapeDelay.Stddev, 0) || config.HPAScrapeDelay.Stddev < 0 {
		panic("HPAScrapeDelay.Stddev must be a finite non-negative number")
	}
	if config.ModelAutoscalerIntervalUs > 0 {
		// Wire the default WVA pipeline: DefaultCollector → V2SaturationAnalyzer → UnlimitedEngine → DirectActuator.
		// effectiveAnalyzerConfig fills zero fields with WVA reference defaults so callers only need interval_us.
		// Tests that need custom components (stubs, nopActuator) replace cs.autoscaler after construction (same-package access).
		analyzerCfg := effectiveAnalyzerConfig(config.AutoscalerAnalyzerConfig)
		var analyzer Analyzer = NewV2SaturationAnalyzer(analyzerCfg)
		if err := config.AutoscalerAnalyzer.Validate(); err != nil {
			cs.startupErr = err
		} else if config.AutoscalerAnalyzer.Kind == AnalyzerKindThreshold {
			analyzer = NewThresholdAnalyzer(config.AutoscalerAnalyzer, analyzerCfg.MinReplicas)
		}
		var collector Collector = &DefaultCollector{}
		if config.CollectorWindowSize < 0 {
			cs.startupErr = fmt.Errorf("autoscaler collector_window_size must be >= 0, got %d", config.CollectorWindowSize)
		} else if config.CollectorWindowSize > 0 {
			collector = NewWindowedCollector(collector, config.CollectorWindowSize, cs.instanceTotals)
		}
		cs.autoscaler = newAutoscalerPipeline(
			collector,
			analyzer,
			&UnlimitedEngine{},
			NewDirectActuator(cs),
			sim.NewStream(config.Seed, streamAutoscaler),
		)
	}

	if err := config.ClusterAutoscaler.Validate(); err != nil && cs.startupErr == nil {
		cs.startupErr = err
	}
	cs.clusterAutoscaler = newClusterAutoscaler(config.ClusterAutoscaler)

	// Store raw callback for PD session follow-up (issue #884).
	cs.sessionCallback = onRequestDone

	cs.pdLinks = NewLinkArbiter()
	cs.pdLinkFlows = make(map[FlowID]*ParentRequest)
	for _, inst := range cs.instances {
		cs.wireInstance(inst)
	}
	return cs, nil
}

// buildInstance builds instance id's engine through the deployment's engine factory
// (DeploymentConfig.NewEngine), from its configuration resolved for its pool role, and wraps it
// in the cluster's instance. Every instance's engine is built this way, at startup and when the
// autoscaler or a node coming up adds one; index is its position among the deployment's
// instances, which the factory may group by (a data-parallel replica's ranks).
func (cs *ClusterSimulator) buildInstance(index int, id InstanceID, cfg sim.InstanceConfig) (*InstanceSimulator, error) {
	if cs.config.NewEngine == nil {
		panic(fmt.Sprintf("ClusterSimulator: instance %s: DeploymentConfig.NewEngine is nil, and every instance's engine is built through it", id))
	}
	drv, err := cs.config.NewEngine(index, cfg)
	if err != nil {
		return nil, fmt.Errorf("instance %s: %w", id, err)
	}
	return NewEngineInstance(id, cfg, drv), nil
}

// wireInstance connects an instance's request lifecycle to the gateway and to session
// follow-ups. Follow-ups route through the cluster pipeline, never injected locally (BC-9).
//
// NOTE: When ClusterSubsystem hooks are introduced (see discussion #1033 PR D), the
// OnRequestDone wiring here is the one site to replace with the subsystem dispatch; the startup
// loop and addLiveInstance both call it, so it cannot be dispatched twice.
func (cs *ClusterSimulator) wireInstance(inst *InstanceSimulator) {
	onFirstToken := func(req *sim.Request, at int64) {
		if parent := cs.parentOf(req); parent != nil {
			// A disaggregated response streams from the decode instance.
			if req.IsDecodeSubRequest && parent.OriginalRequest != nil {
				cs.gateway.OnFirstToken(parent.OriginalRequest, at)
			}
			return
		}
		cs.gateway.OnFirstToken(req, at)
	}
	onRequestDone := func(req *sim.Request, tick int64) []*sim.Request {
		// Phase workers and session rounds both follow the last content chunk (#2130, #3169).
		clientAt := tick
		if cs.gate != nil || cs.sessionCallback != nil {
			clientAt = clientDoneTime(inst, req, tick)
		}
		parent := cs.parentOf(req)
		if parent != nil && parent.Push {
			// A push pair's legs report here, as they end (pd_push.go).
			cs.pushLegDone(inst, parent, req, tick)
		} else if parent != nil {
			// Decode completions report in detectDecodeCompletions, at parent granularity; a
			// prefill that does not complete ends its parent here.
			switch {
			case !req.IsDecodeSubRequest && req.State != sim.StateCompleted:
				// Its prefill engine timed it out or could not serve it.
				cs.endFailedRequest(parent.OriginalRequest, doneOutcome(req), tick)
				cs.parentDone(parent, tick, doneOutcome(req))
			case req.IsDecodeSubRequest && doneOutcome(req) == DoneDropped:
				// Its decode engine failed it before it emitted anything (the decode instance
				// counts it dropped_unservable); no detector below reports it.
				cs.endFailedRequest(parent.OriginalRequest, DoneDropped, tick)
				cs.parentDone(parent, tick, DoneDropped)
			}
		} else {
			at, outcome := doneTime(inst, req, tick), doneOutcome(req)
			if outcome == DoneCompleted {
				cs.endRequestSeen(req, sim.FateCompleted, "", at, clientAt)
			} else {
				cs.endFailedRequest(req, outcome, at)
			}
			cs.gateway.OnDone(req, at, outcome)
		}
		if cs.sessionCallback == nil {
			return nil
		}
		if parent != nil && req.State != sim.StateCompleted {
			if req.IsDecodeSubRequest && req.State == sim.StateTimedOut {
				// decodeTimedOut reports this timeout to the session.
				return nil
			}
			// Only the parent carries the session ID. Report a failed round
			// without changing the original request shared with the gateway.
			failed := *parent.OriginalRequest
			failed.State = sim.StateQueued
			if req.State == sim.StateTimedOut {
				failed.State = sim.StateTimedOut
			}
			req = &failed
		}
		for _, next := range cs.sessionCallback(req, clientAt) {
			cs.pushArrival(next, next.ArrivalTime, &cs.workloadSender)
		}
		return nil // don't inject locally — route through cluster pipeline
	}
	inst.SetCallbacks(onFirstToken, onRequestDone)
	inst.SetRunStateHook(cs.noteRunState)
	inst.setPullPriced(cs.startPull)
	inst.setTierPriced(func(id engine.TransferID, demand kernel.TransferDemand, at int64) {
		cs.startTierCopy(inst, id, demand, at)
	})
	// A WRITE to a peer is a transfer like a tier copy: it shares the links it crosses.
	inst.setPeerWritePriced(func(id engine.TransferID, request string, demand kernel.TransferDemand, at int64) {
		alone := AloneTicks(FlowOf(demand))
		push := cs.pushParentOfWrite(request)
		if push != nil {
			cs.pushWriteStarted(push, at)
		}
		cs.admitTierFlow(demand, at, func(land int64) {
			if push != nil {
				cs.pushWriteLanded(push, at, land, alone)
			} else {
				cs.recordP2PWrite(request, at, land, alone)
			}
			inst.drv.PeerWriteLanded(id, land)
		})
	})
	cs.registerPeer(inst)
	inst.onTransition = func(inst *InstanceSimulator) {
		if cs.gateway != nil {
			cs.gateway.OnInstanceChange(inst)
		}
	}
}

// doneTime is the fate and gateway timestamp, including any post-decode overhead.
func doneTime(inst *InstanceSimulator, req *sim.Request, tick int64) int64 {
	if req.State == sim.StateCompleted {
		if t, ok := inst.Metrics().RequestCompletionTimes[req.ID]; ok {
			return max(tick, int64(t))
		}
	}
	return tick
}

// clientDoneTime is when the client has a request's whole response: for a completed request the
// last content chunk, before the completion overhead; for any other the instant it ended.
func clientDoneTime(inst *InstanceSimulator, req *sim.Request, tick int64) int64 {
	if req.State == sim.StateCompleted {
		if t, ok := inst.Metrics().ClientCompletionTime(req.ID); ok {
			return max(tick, t)
		}
	}
	return tick
}

func doneOutcome(req *sim.Request) DoneOutcome {
	switch req.State {
	case sim.StateCompleted:
		return DoneCompleted
	case sim.StateTimedOut:
		return DoneTimedOut
	default:
		return DoneDropped
	}
}

// pushArrival enqueues a ClusterArrivalEvent and increments pendingArrivals
// as a paired operation. All ClusterArrivalEvent pushes MUST go through this
// method — it is the single enforcement point for the pendingArrivals
// co-invariant used by scheduleNextTick (autoscaler.go). Direct heap.Push of
// ClusterArrivalEvent outside this method is prohibited.
// The paired decrement occurs in ClusterArrivalEvent.Execute (cluster_event.go).
//
// NOTE: When ClusterSubsystem hooks are introduced (see discussion #1033 PR D),
// OnRequestDone hooks that generate follow-ups should return them to the
// coordinator rather than calling pushArrival directly, preserving this method
// as the single enforcement point. See also issue #1041.
// from is the arrival's sender: the workload generator (workloadSender) for a request the
// workload produced, or the drained instance for a request a drain redirects.
func (cs *ClusterSimulator) pushArrival(req *sim.Request, timeUs int64, from *eventSender) {
	cs.createRequest(req)
	cs.schedule(&ClusterArrivalEvent{time: timeUs, request: req}, from)
	cs.pendingArrivals++
}

// fireArrivalHook is called from ClusterArrivalEvent.Execute on the single
// path that all fresh arrivals (initial workload and closed-loop follow-ups)
// traverse at their effective arrival time. Firing here — rather than at
// pushArrival — gives the hook a stream that is non-decreasing in arrival
// time (INV-15), so trace records emerge already in arrival order without a
// downstream sort.
// REDIRECT re-injections are skipped: req.Redirected=true marks requests
// the drain policy is rerouting internally. Whether or not a prior
// ClusterArrivalEvent fired for this request, emitting a trace record
// here would either duplicate an existing record or create a spurious
// one for internally-rerouted work.
//
// Horizon semantics: ClusterArrivalEvents whose timestamp exceeds
// config.Horizon never execute (cluster.go event loop short-circuits past
// Horizon), so the hook does NOT see beyond-horizon follow-ups. This is
// intentional — a request that never arrived to the cluster has no place
// in the exported trace, and excluding it strengthens INV-13 (replay reads
// the same trace the run produced).
func (cs *ClusterSimulator) fireArrivalHook(req *sim.Request, timeUs int64) {
	if cs.arrivalHook == nil || req.Redirected {
		return
	}
	if timeUs < cs.lastArrivalHookTime {
		// INV-15, not INV-3 or INV-6 (the IDs this guard cited before #1772):
		// this is a precondition on the arrival stream the cluster is GIVEN, so
		// the repair is in the arrival source, not in the clock or in output
		// ordering. See .github/agent-prompts/standards/invariants.md#inv-15.
		panic(fmt.Sprintf("ClusterSimulator: arrival hook received out-of-order request %q (timeUs=%d < last=%d) — INV-15 violation: arrivals must be non-decreasing in ArrivalTime",
			req.ID, timeUs, cs.lastArrivalHookTime))
	}
	cs.lastArrivalHookTime = timeUs
	cs.arrivalHook(req)
}

// SetArrivalHook installs a callback fired once per fresh request arrival
// (initial workload + closed-loop session follow-ups). The hook does NOT
// fire for requests re-injected by the REDIRECT drain policy.
//
// Must be called before Run(); panics otherwise. Pass nil to clear; the
// monotonicity guard (lastArrivalHookTime) is reset to zero on clear so
// a subsequently installed hook starts from a clean baseline.
//
// Used by `blis run` to capture TraceV2 records at the arrival boundary
// (issue #1440), replacing the eager post-run RequestsToTraceRecords pass.
func (cs *ClusterSimulator) SetArrivalHook(hook func(*sim.Request)) {
	if cs.hasRun {
		panic("ClusterSimulator: SetArrivalHook must be called before Run()")
	}
	cs.arrivalHook = hook
	if hook == nil {
		// Reset the monotonicity floor so a future hook installation does
		// not inherit the previous hook's timestamp watermark.
		cs.lastArrivalHookTime = 0
	}
}

// MaxNodesSpanned returns the largest number of physical nodes any single model
// instance in this cluster occupies (#1530). Returns 0 when no node pools are
// configured (no placement), and 1 when every instance fits on one node.
//
// `blis run --trace-output` records it in the trace header so `blis replay` can refuse
// a trace whose fleet spanned nodes: cross-node collective traffic is charged to step
// time, but replay cannot reconstruct a multi-node fleet (node pools are run-only), so
// replaying such a trace would silently be faster than the run it came from.
func (cs *ClusterSimulator) MaxNodesSpanned() int { return cs.maxNodesSpanned }

// CheckStartup runs Run's start-up and no step: the refusal construction recorded, the gateway's
// start (then its stop) and the hosted plugins' start, each refusing as Run would (blis run
// --check, #3012). The cluster cannot run afterwards: Run panics, as on a second call.
func (c *ClusterSimulator) CheckStartup() error {
	stop, err := c.begin()
	if stop != nil {
		stop()
	}
	return err
}

// begin is Run's start-up, before any arrival is scheduled or any event runs: the refusal
// construction recorded, the gateway's start, the autoscaler's first tick and the hosted plugins'
// start. stop, when not nil, stops the gateway it started.
func (c *ClusterSimulator) begin() (stop func(), err error) {
	if c.hasRun {
		panic("ClusterSimulator.Run() called more than once")
	}
	c.hasRun = true
	if c.startupErr != nil {
		return nil, c.startupErr
	}

	// 1. Schedule ClusterArrivalEvents (NC-1: no pre-dispatch before event loop)
	heap.Init(&c.clusterEvents)
	if c.gateway == nil && newDefaultGateway != nil {
		c.gateway = newDefaultGateway()
	}
	if c.gateway == nil {
		panic("ClusterSimulator.Run: no gateway installed (SetGateway)")
	}
	if err := c.gateway.Start(c); err != nil {
		return nil, fmt.Errorf("gateway: %w", err)
	}
	stop = c.gateway.Stop

	// Phase 1C: schedule the first ScalingTickEvent when the autoscaler is enabled (T015).
	// The autoscaler is enabled when ModelAutoscalerIntervalUs > 0 AND cs.autoscaler is non-nil.
	// Zero-interval guard: no tick is ever scheduled when interval is 0 (INV-6).
	if c.autoscaler != nil && c.config.ModelAutoscalerIntervalUs > 0 {
		c.schedule(&ScalingTickEvent{At: c.clock}, &c.autoscalerSender)
	}
	// #2888 H4: the hosted plugins take their senders and name their first wakes.
	if c.plugins != nil {
		if err := c.plugins.start(); err != nil {
			return stop, err
		}
	}
	return stop, nil
}

// Run executes the cluster simulation using online routing pipeline: drains the
// configured RequestSource into ClusterArrivalEvents, runs a shared-clock event
// loop processing cluster events before instance events, then finalizes.
// Panics if called more than once.
func (c *ClusterSimulator) Run() error {
	stop, err := c.begin()
	if stop != nil {
		defer stop()
	}
	if err != nil {
		return err
	}

	// 2. Drain the request source to schedule arrival events. The source is
	// required to yield in non-decreasing ArrivalTime order (RequestSource
	// contract — caller obligation, not verified here); we count emissions to
	// preserve today's "no requests" warning.
	arrivalCount := 0
	for {
		req, ok := c.requestSource.Next()
		if !ok {
			break
		}
		if req == nil {
			panic("ClusterSimulator: RequestSource.Next() returned (nil, true) — implementation contract violation (Next must never return ok=true with a nil request)")
		}
		c.pushArrival(req, req.ArrivalTime, &c.workloadSender)
		arrivalCount++
	}
	if arrivalCount == 0 {
		logrus.Warn("[cluster] no requests provided — simulation will produce zero results")
	}

	// 3. Shared-clock event loop (BC-4: cluster events before instance events)
	var lastProgress int64
	stoppedAtHorizon := false
	for {
		c.releaseParentTokens()
		// Find earliest cluster event time
		clusterTime := int64(math.MaxInt64)
		if len(c.clusterEvents) > 0 {
			clusterTime = c.clusterEvents[0].event.Timestamp()
		}

		// Find earliest instance event time
		instanceTime := int64(math.MaxInt64)
		instanceIdx := -1
		for idx, inst := range c.instances {
			if inst.HasPendingEvents() {
				t := inst.PeekNextEventTime()
				if t < instanceTime {
					instanceTime = t
					instanceIdx = idx
				}
			}
		}

		// Done when no instance work and no request work remain. Daemon events (router
		// background loops) never keep the run alive on their own.
		if instanceIdx == -1 && len(c.clusterEvents) == c.daemonQueued {
			if c.gateway.Pending() == 0 {
				break
			}
			// The gateway still holds requests and only its own timers can release them. A run that
			// cannot make progress is an error, never a result (R1).
			if len(c.clusterEvents) == 0 {
				return fmt.Errorf("gateway holds %d request(s) and no event can release them", c.gateway.Pending())
			}
			if c.clock-lastProgress > gatewayStallLimitUs && c.clock > c.gatewayHeldUntil(lastProgress) {
				return fmt.Errorf("gateway holds %d request(s) and nothing but its own timers has happened for %d µs of simulated time",
					c.gateway.Pending(), gatewayStallLimitUs)
			}
		} else if clusterTime == math.MaxInt64 && instanceIdx == -1 {
			break
		}

		// BC-4: Cluster events at time T processed before instance events at time T
		// Using <= ensures cluster events drain first when timestamps are equal
		if instanceIdx == -1 && clusterTime != math.MaxInt64 {
			c.maybeFastForward(math.MaxInt64)
			clusterTime = c.clusterEvents[0].event.Timestamp()
		} else if instanceIdx != -1 && clusterTime <= instanceTime && c.instances[instanceIdx].HeadIsNoop() {
			// The earliest instance event does no work (a superseded wake or a completed
			// request's timeout, #2072). Every other instance event is at or after instanceTime,
			// so no engine works before it: the gateway's idle loops may be advanced up to it.
			c.maybeFastForward(instanceTime)
			clusterTime = c.clusterEvents[0].event.Timestamp()
		}
		if c.abortErr != nil {
			return fmt.Errorf("gateway: %w", c.abortErr)
		}
		if clusterTime <= instanceTime {
			entry := c.popEvent()
			c.clock = entry.event.Timestamp()
			if c.clock > c.config.Horizon {
				stoppedAtHorizon = true
				break
			}
			if !isDaemon(entry.event) {
				lastProgress = c.clock
			}
			entry.event.Execute(c)
		} else {
			prevClusterClock := c.clock
			c.clock = instanceTime
			if c.clock > c.config.Horizon {
				stoppedAtHorizon = true
				break
			}
			inst := c.instances[instanceIdx]
			lastProgress = c.clock
			// A lockstep data-parallel step (#1909) runs in the leader's queue but advances
			// every rank of its replica, so each rank's completions are accounted.
			members := c.eventMembers(inst)
			before := c.counterScratch[:0]
			for _, m := range members {
				before = append(before, countersOf(m))
			}
			c.counterScratch = before

			c.inInstanceEvent = true
			ev := inst.ProcessNextEvent()
			c.inInstanceEvent = false

			// If ProcessNextEvent() skipped a superseded wake or the timeout of a request that
			// already completed (lazy cancellation: the instance clock was not advanced), restore
			// c.clock. A no-op event must not advance the cluster clock (sim.EngineDriver reports
			// its own dropped events).
			if sk, ok := ev.(interface{ Skipped() bool }); ok && sk.Skipped() {
				c.clock = prevClusterClock
			}

			for i, m := range members {
				c.afterInstanceEvent(m, before[i])
				if err := m.StallErr(); err != nil {
					return fmt.Errorf("instance %s: %w", m.ID(), err)
				}
			}
		}

		// A draining P/D pod can be left with nothing to finish by a cluster event (a pull
		// completing) or by another instance's event; no-op unless a P/D pod drains.
		c.checkDrains()
		if c.plugins != nil && c.plugins.err != nil {
			return c.plugins.err
		}

		c.recordInFlight()
		c.maybeDeliverProgressSnapshot(false)
	}
	if c.abortErr != nil {
		return fmt.Errorf("gateway: %w", c.abortErr)
	}
	// #2888 H4: a run that went quiescent before its horizon while a plugin holds work and names
	// no wake has no result; work held otherwise is reported.
	if c.plugins != nil {
		if !stoppedAtHorizon {
			if err := c.plugins.quiescent(c.clock); err != nil {
				return err
			}
		}
		c.pluginsHeld = c.plugins.heldAtEnd()
	}

	c.maybeDeliverProgressSnapshot(true)

	// 4. Finalize all instances (populates StillQueued/StillRunning)
	for _, inst := range c.instances {
		inst.Finalize()
	}

	// 5. Post-simulation invariant: inFlightRequests should match StillQueued + StillRunning
	// MUST be after Finalize() — StillQueued/StillRunning are zero until Finalize populates them.
	// NOTE: A mismatch can occur legitimately if requests were routed near the horizon but their
	// ArrivalEvent/QueuedEvent hadn't fired yet (request is in the instance event queue, not in
	// WaitQ or RunningBatch). This is an edge case, not a bookkeeping bug.
	for _, inst := range c.instances {
		instID := string(inst.ID())
		inflight := c.inFlightRequests[instID]
		m := inst.Metrics()
		expectedInFlight := m.StillQueued + m.StillRunning
		if inflight != expectedInFlight {
			logrus.Warnf("post-simulation: inFlightRequests[%s] = %d, expected %d (StillQueued=%d + StillRunning=%d) — may indicate bookkeeping bug or requests in event pipeline at horizon",
				instID, inflight, expectedInFlight, m.StillQueued, m.StillRunning)
		}
	}

	c.aggregatedMetrics = c.aggregateMetrics()
	c.aggregatedMetrics.TimedOutRequests += c.gatewayTimedOut // client deadlines that passed while the gateway held the request

	// R1/INV-1: PD disaggregation conservation correction.
	// Each disaggregated request generates two sub-requests (prefill + decode) that
	// complete on separate instances. aggregateMetrics() naively sums CompletedRequests
	// across all instances, double-counting: prefill completion + decode completion = 2
	// for each original request. Subtract prefill completions to restore correct count.
	if c.pdPrefillCompletedCount > 0 {
		c.aggregatedMetrics.CompletedRequests -= c.pdPrefillCompletedCount
	}
	// Likewise the prefill leg's sampled token: the decode leg generates the client's full output
	// (INV-9), so counting the prefill's token as well would count the first token twice.
	c.aggregatedMetrics.TotalOutputTokens -= c.pdPrefillOutputTokens
	// Requests dropped at decode KV allocation: the prefill sub-request already
	// completed (counted above and subtracted), but the original request is lost.
	// Count as DroppedUnservable for INV-1 conservation.
	if c.droppedAtDecodeKV > 0 {
		c.aggregatedMetrics.DroppedUnservable += c.droppedAtDecodeKV
	}
	c.aggregatedMetrics.DroppedUnservable += c.gatewayUnservable + c.pushDroppedUnrouted
	c.countPushLegsOnce()
	// In-flight PD transfers: requests whose prefill completed but decode hasn't
	// finished or been dropped yet (e.g., simulation ended at bounded horizon while
	// KV transfer was in progress). These requests were subtracted from CompletedRequests
	// but don't appear in any instance's StillQueued/StillRunning/DroppedUnservable.
	// Count them as StillRunning for conservation.
	//
	// Distinguish five sub-states of "prefill completed but decode not done":
	// - pendingDecodeCompletions: decode sub-requests already injected into instances
	//   (appear in instance StillQueued/StillRunning via Finalize — do NOT add again)
	// - pdInTransfer: requests still in KV transfer or cluster event queue
	//   (not on any instance — must be added to StillRunning)
	// - timed-out prefills: entries may remain in pendingPrefillCompletions but
	//   pdPrefillCompletedCount was NOT incremented; the timeout is already counted
	//   in instance TimedOutRequests → aggregated via aggregateMetrics(). No correction needed.
	// - timed-out decodes: counted in pdDecodeTimedOutCount; already in instance
	//   TimedOutRequests via aggregateMetrics(). Subtracted here to keep pdInTransfer = 0.
	// - gateway-evicted in transfer or decode: counted in pdEvictedAfterPrefill and in
	//   gatewayEvicted. Subtracted here.
	pdInTransfer := c.pdInTransfer()
	if pdInTransfer > 0 {
		c.aggregatedMetrics.StillRunning += pdInTransfer
	} else if pdInTransfer < 0 {
		logrus.Warnf("[cluster] pdInTransfer = %d (negative): prefillCompleted=%d, decodeCompleted=%d, decodeTimedOut=%d, droppedAtDecodeKV=%d, evictedAfterPrefill=%d, pendingDecode=%d — bookkeeping bug in PD disaggregation accounting",
			pdInTransfer, c.pdPrefillCompletedCount, c.pdDecodeCompletedCount, c.pdDecodeTimedOutCount, c.droppedAtDecodeKV, c.pdEvictedAfterPrefill, len(c.pendingDecodeCompletions))
	}

	// INV-PD-6: Project sub-request metrics to parent-request granularity.
	// aggregateMetrics() merges per-instance maps keyed by sub-request IDs
	// (req_N_prefill, req_N_decode). Replace with parent-keyed entries so
	// user-facing distributions reflect the full request lifecycle.
	c.projectPDMetrics()

	// DEV-9: the requests the horizon caught take their fate from where they are, and the fates
	// must account for every request created, in agreement with INV-1's buckets. A run that
	// drained without reaching its horizon leaves no request without a fate.
	if stoppedAtHorizon || c.waitsPastHorizon() {
		if !stoppedAtHorizon {
			logrus.Debugf("[cluster] drained at %d µs with %d request(s) held, each engine holding work waking past the horizon: ending at the horizon %d µs",
				c.clock, len(c.fates.Held()), c.config.Horizon)
			c.clock = c.config.Horizon // the reported clock agrees with the horizon fates
		}
		c.endAtHorizon()
		c.endUnissuedRounds(c.config.Horizon)
	} else if err := c.stalled(); err != nil {
		return err
	} else {
		c.endUnissuedRounds(c.clock)
	}
	if err := c.checkFates(); err != nil {
		return err
	}

	if n := c.GatewayQueueDepth(); n > 0 {
		logrus.Warnf("[cluster] %d requests remain in the gateway at simulation end", n)
	}

	// Post-simulation diagnostic warnings (BC-2, BC-3).
	// A timeout is reported whenever ANY request times out, not only when every
	// request fails (#2064): heavy sessions that silently time out past a deadline
	// were previously invisible in the log when most requests completed.
	if c.aggregatedMetrics.TimedOutRequests > 0 {
		logrus.Warnf("[cluster] %d request(s) timed out (client deadline exceeded, likely KV pressure or a deadline shorter than the request's service time)",
			c.aggregatedMetrics.TimedOutRequests)
	}
	if c.aggregatedMetrics.CompletedRequests == 0 {
		// With zero completions every request that arrived ended in a non-completion
		// bucket. An absolute "all requests <cause>" claim is only correct when a single
		// bucket accounts for the ENTIRE non-completion total — otherwise a mixed run
		// (e.g. one timeout + one request still held in the gateway) would be mislabeled.
		// `total` spans the full canonical ledger: every arrival is either admission-
		// rejected or injected, and every injected request ends in one of INV-1's ten
		// non-completion terminal buckets (the ten-term form minus `completed`; see
		// sim/cluster/metrics.go and .github/agent-prompts/standards/invariants.md). Keep this
		// in sync with that ledger — a missing term silently makes the absolute claim
		// over-fire (#2064 review). gatewayTimedOut is already folded into TimedOutRequests
		// above; GatewayQueueDepth counts requests still held at the horizon.
		admissionRej := c.rejectedRequests
		timedOut := c.aggregatedMetrics.TimedOutRequests
		total := admissionRej + timedOut +
			c.aggregatedMetrics.DroppedUnservable +
			c.aggregatedMetrics.StillQueued +
			c.aggregatedMetrics.StillRunning +
			c.routingRejections +
			c.gatewayRejected +
			c.gatewayExpired +
			c.gatewayEvicted +
			c.GatewayQueueDepth()
		switch {
		case total > 0 && admissionRej == total:
			logrus.Warnf("[cluster] all %d requests rejected by the router's admission checks — no requests completed",
				admissionRej)
		case total > 0 && timedOut == total:
			// The timeout count is already reported above; here it is the sole cause.
			logrus.Warnf("[cluster] no requests completed — every request timed out before finishing")
		default:
			logrus.Warnf("[cluster] no requests completed — horizon may be too short, the workload too small, or requests timed out / were rejected, dropped, or still held before finishing")
		}
	}

	// #2888 H4: a plugin failure the loop has not yet returned (one after the last event) ends
	// the run too.
	if c.plugins != nil && c.plugins.err != nil {
		return c.plugins.err
	}
	return nil
}

// pdInTransfer is the disaggregated parents whose prefill completed and whose decode is on no
// instance and not yet terminal: in KV transfer, or in the cluster event queue (see Run).
func (c *ClusterSimulator) pdInTransfer() int {
	// A push pair is on both engines from its dispatch and never in transfer between them, so it is
	// outside this count (pd_push.go).
	return c.pdPrefillCompletedCount - c.pushPrefillCompleted - c.pdDecodeCompletedCount - c.pdDecodeTimedOutCount -
		c.droppedAtDecodeKV - c.pdEvictedAfterPrefill - (len(c.pendingDecodeCompletions) - c.pushDecodePending)
}

// instanceCounters is the terminal-request counters of one instance before an event.
type instanceCounters struct {
	completed, dropped, timedOut int
}

func countersOf(inst *InstanceSimulator) instanceCounters {
	m := inst.Metrics()
	return instanceCounters{completed: m.CompletedRequests, dropped: m.DroppedUnservable, timedOut: m.TimedOutRequests}
}

// afterInstanceEvent does the cluster's bookkeeping for one instance after an event that
// may have advanced it: in-flight decrement, warm-up, drain, and P/D completion detection.
func (c *ClusterSimulator) afterInstanceEvent(inst *InstanceSimulator, before instanceCounters) {
	instID := string(inst.ID())
	// Completion-based decrement (#463, BC-3, BC-7): InFlightRequests tracks the full
	// dispatch-to-completion window. Decrement by the number of newly completed,
	// dropped-unservable, or timed-out requests.
	completedAfter := inst.Metrics().CompletedRequests
	droppedAfter := inst.Metrics().DroppedUnservable
	timedOutAfter := inst.Metrics().TimedOutRequests
	completedBefore, droppedBefore, timedOutBefore := before.completed, before.dropped, before.timedOut
	delta := (completedAfter - completedBefore) + (droppedAfter - droppedBefore) + (timedOutAfter - timedOutBefore)
	if delta > 0 {
		c.inFlightRequests[instID] -= delta
		if c.inFlightRequests[instID] < 0 {
			// Warn-and-clamp: inFlightRequests is a best-effort routing signal
			// (INV-7); it recovers from delta mis-accounting and does not corrupt
			// deterministic metrics.
			logrus.Warnf("inFlightRequests[%s] went negative (%d) after delta=%d (completed=%d, dropped=%d, timedOut=%d) — bookkeeping bug",
				instID, c.inFlightRequests[instID], delta, completedAfter-completedBefore, droppedAfter-droppedBefore, timedOutAfter-timedOutBefore)
			c.inFlightRequests[instID] = 0
		}
		// T042: consume warm-up slots for newly completed requests (Phase 1A).
		// Each completion on a WarmingUp instance counts against the warm-up budget.
		completionDelta := int(completedAfter - completedBefore)
		for i := 0; i < completionDelta; i++ {
			if inst.IsWarmingUp() {
				inst.ConsumeWarmUpRequest()
			}
		}

	}

	// T042: drain completion accounting (Phase 1A).
	// When a Draining instance has no more queued or running requests (and, for a P/D pod, no
	// request in flight and no handoff to or from it open, pd_drain.go), transition it to
	// Terminated and release its GPU allocations.
	if c.drainDone(inst) {
		c.finishDrain(inst)
	}

	// PD disaggregation: detect prefill/decode sub-request completions.
	// Set-membership (.Has) so a shared-role pod (PoolRolePrefillDecode)
	// fires both detectors — issue #1276 BC-5.
	if c.poolsConfigured() {
		role := c.poolMembership[instID]
		if role.Has(PoolRolePrefill) {
			c.detectPrefillCompletions(inst)
		}
		if role.Has(PoolRoleDecode) {
			c.detectDecodeCompletions(inst)
		}
	}
}

// maybeFastForward lets an idle gateway advance its background work to the next request work
// when nothing but gateway background events comes before it. bound caps the target: no
// instance does work before it.
func (c *ClusterSimulator) maybeFastForward(bound int64) {
	ff, ok := c.gateway.(IdleFastForwarder)
	if !ok {
		return
	}
	if cb, ok := c.clusterEvents[0].event.(*CallbackEvent); !ok || !cb.daemon {
		return
	}
	if next := c.nextRequestWork(bound); next != math.MaxInt64 && next > c.clock {
		ff.FastForwardIdle(next)
	}
}

// nextRequestWork is the time of the earliest cluster event that is not a daemon callback, or
// bound when none comes before it. A hosted plugin's wake, even a daemon or a cancelled one,
// counts as request work here and so caps the gateway's idle fast-forward: a wake may read the
// router's state (a control loop reads its metrics), which must then be the state the router's
// own idle loops give, as without the fast-forward. This is conservative: it costs speed, never
// a different result (#2888 H4). It walks the heap from the root and stops at the first such
// event on each path and at bound: heap order puts every event below a node no earlier than it,
// so only the daemon events before both are visited, not the whole queue (#2072). Gateway client
// deadlines are daemon events cancelled lazily, so without bound an unbounded walk would visit
// one per request.
func (c *ClusterSimulator) nextRequestWork(bound int64) int64 {
	next := bound
	stack := append(c.ffStack[:0], 0)
	for len(stack) > 0 {
		i := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if i >= len(c.clusterEvents) {
			continue
		}
		e := c.clusterEvents[i].event
		if e.Timestamp() >= next {
			continue
		}
		if cb, ok := e.(*CallbackEvent); ok && cb.daemon {
			stack = append(stack, 2*i+1, 2*i+2)
			continue
		}
		next = e.Timestamp()
	}
	c.ffStack = stack
	return next
}

// gatewayHeldUntil is the latest time the gateway's own timers can still release a request it
// holds (0 when it does not say).
func (c *ClusterSimulator) gatewayHeldUntil(since int64) int64 {
	if h, ok := c.gateway.(GatewayHoldHorizon); ok {
		return h.HeldUntil(since)
	}
	return 0
}

// gatewayStallLimitUs bounds how long a run continues on router timers alone while the gateway
// holds requests and nothing else can happen: one simulated hour.
const gatewayStallLimitUs = int64(3600 * 1e6)

// SetProgressHook registers an optional hook that receives periodic state
// snapshots during cluster simulation execution. Must be called before Run().
// When hook is nil (default), there is zero behavioral or performance impact.
// simClockIntervalUs controls the minimum simulation-clock interval (microseconds)
// between periodic snapshots. If simClockIntervalUs <= 0, only the final snapshot
// is delivered.
func (c *ClusterSimulator) SetProgressHook(hook sim.ProgressHook, simClockIntervalUs int64) {
	c.progressHook = hook
	if simClockIntervalUs > 0 {
		c.simClockProgressIntervalUs = simClockIntervalUs
		c.nextSnapshotClockUs = simClockIntervalUs
	}
}

func (c *ClusterSimulator) maybeDeliverProgressSnapshot(isFinal bool) {
	if c.progressHook == nil {
		return
	}
	if !isFinal && (c.simClockProgressIntervalUs <= 0 || c.clock < c.nextSnapshotClockUs) {
		return
	}

	activeCount := 0
	instanceSnaps := make([]sim.InstanceSnapshot, 0, len(c.instances))
	for _, inst := range c.instances {
		if inst.State == sim.InstanceStateTerminated {
			continue
		}
		if inst.State == sim.InstanceStateActive || inst.State == sim.InstanceStateWarmingUp {
			activeCount++
		}
		instanceSnaps = append(instanceSnaps, sim.InstanceSnapshot{
			ID:                string(inst.ID()),
			QueueDepth:        inst.QueueDepth(),
			BatchSize:         inst.BatchSize(),
			KVUtilization:     inst.KVUtilization(),
			KVFreeBlocks:      inst.FreeKVBlocks(),
			KVTotalBlocks:     inst.TotalKVBlocks(),
			CacheHitRate:      inst.CacheHitRate(),
			PreemptionCount:   inst.PreemptionCount(),
			CompletedRequests: inst.Metrics().CompletedRequests,
			InFlightRequests:  c.inFlightRequests[string(inst.ID())],
			TimedOutRequests:  inst.Metrics().TimedOutRequests,
			State:             inst.State,
			Model:             inst.Model,
		})
	}

	clock := c.clock
	if isFinal {
		clock = min(c.clock, c.config.Horizon)
	}

	snap := sim.ProgressSnapshot{
		Clock:             clock,
		TotalCompleted:    c.completedRequestsTotal(),
		TotalTimedOut:     c.timedOutRequestsTotal(),
		TotalDropped:      c.droppedRequestsTotal(),
		TotalInputTokens:  c.inputTokensTotal(),
		TotalOutputTokens: c.outputTokensTotal(),
		TotalPreemptions:  c.preemptionsTotal(),
		InstanceSnapshots: instanceSnaps,
		RejectedRequests:  c.rejectedRequests,
		RoutingRejections: c.routingRejections,
		GatewayQueueDepth: c.GatewayQueueDepth(),
		GatewayEvicted:    c.gatewayEvicted,
		GatewayExpired:    c.gatewayExpired,
		ActiveInstances:   activeCount,
		TotalInstances:    len(c.instances),
		IsFinal:           isFinal,
	}
	if len(c.shedByTier) > 0 {
		snap.ShedByTier = make(map[string]int, len(c.shedByTier))
		for k, v := range c.shedByTier {
			snap.ShedByTier[k] = v
		}
	}
	c.progressHook.OnProgress(snap)
	if !isFinal {
		c.nextSnapshotClockUs += c.simClockProgressIntervalUs
	}
}

func (c *ClusterSimulator) completedRequestsTotal() int {
	total := 0
	for _, inst := range c.instances {
		total += inst.Metrics().CompletedRequests
	}
	return total
}

// timedOutRequestsTotal counts timeouts in the instances and client deadlines that passed while
// the gateway held the request (INV-1's timed_out term).
func (c *ClusterSimulator) timedOutRequestsTotal() int {
	total := c.gatewayTimedOut
	for _, inst := range c.instances {
		total += inst.Metrics().TimedOutRequests
	}
	return total
}

func (c *ClusterSimulator) droppedRequestsTotal() int {
	total := c.gatewayUnservable
	for _, inst := range c.instances {
		total += inst.Metrics().DroppedUnservable
	}
	return total
}

func (c *ClusterSimulator) inputTokensTotal() int {
	total := 0
	for _, inst := range c.instances {
		total += inst.Metrics().TotalInputTokens
	}
	return total
}

func (c *ClusterSimulator) outputTokensTotal() int {
	total := -c.pdPrefillOutputTokens // the client's output, as the aggregate counts it
	for _, inst := range c.instances {
		total += inst.Metrics().TotalOutputTokens
	}
	return total
}

func (c *ClusterSimulator) preemptionsTotal() int64 {
	var total int64
	for _, inst := range c.instances {
		total += inst.Metrics().PreemptionCount
	}
	return total
}

// addLiveInstance constructs, registers, and activates an InstanceSimulator for a
// placement that succeeded while the cluster is already running.
// Called from placePending (deferred placement, when a NodeReadyEvent or a pod's release in
// releaseInstanceGPUs retries the pending queue) and DirectActuator.scaleUp (autoscaler direct
// placement). NOT used by the NewClusterSimulator startup path,
// which builds its instances in one pass.
//
// simCfg must already have GPU set (pool-authoritative, SC-004). It cannot fail: a build
// refusal here is an invariant break and panics.
//
// Maintenance note: if you add a new field to instance initialisation here, also
// check NewClusterSimulator's construction loop (which does NOT call this method).
func (cs *ClusterSimulator) addLiveInstance(
	id InstanceID,
	model string,
	simCfg sim.InstanceConfig,
	nodeID string,
	gpuIDs []string,
	tpDegree int,
	costPerHour float64,
) {
	// A live instance's engine is built as a startup one's is, at the next index past every
	// instance the cluster has built.
	cs.liveBuilt++
	cs.addLiveInstanceAt(cs.config.NumInstances+cs.liveBuilt-1, id, model, simCfg, nodeID, gpuIDs, tpDegree, costPerHour)
}

// addLiveInstanceAt is addLiveInstance with the engine built at the given engine-factory index.
func (cs *ClusterSimulator) addLiveInstanceAt(index int, id InstanceID, model string, simCfg sim.InstanceConfig,
	nodeID string, gpuIDs []string, tpDegree int, costPerHour float64) {
	inst, err := cs.buildInstance(index, id, simCfg)
	if err != nil {
		// A scale-up at run time: the startup build of the same pool succeeded, so a refusal here
		// is an invariant break and not a scenario the user can fix.
		panic(fmt.Sprintf("ClusterSimulator: %v", err))
	}
	inst.Model = model
	inst.nodeID = nodeID
	inst.allocatedGPUIDs = gpuIDs
	if cs.config.ScenarioEndpointTopology != nil {
		inst.endpointTopology.MixedSources = true
	}
	inst.TPDegree = tpDegree
	inst.CostPerHour = costPerHour
	inst.warmUpRemaining = cs.config.InstanceLifecycle.WarmUpRequestCount
	cs.wireInstance(inst)
	inst.TransitionTo(sim.InstanceStateLoading)

	cs.scheduleInstanceLoadedEvent(inst)
	cs.addInstance(inst)
	cs.inFlightRequests[string(id)] = 0
	if cs.gateway != nil {
		cs.gateway.OnInstanceChange(inst)
	}
}

// poolsConfigured returns true if PD disaggregation pool topology is active.
func (c *ClusterSimulator) poolsConfigured() bool {
	return c.poolMembership != nil
}

// PoolMembership returns a copy of the pool role membership map (R8: no exported mutable maps).
// Returns nil when disaggregation is disabled.
//
// The copy is also how INV-PD-5 (pool membership fixed at construction) holds against
// callers outside this package: none of them can reach c.poolMembership to reassign a
// role mid-run. In-package callers do receive the raw map (see buildPoolFilteredSnapshots)
// and read it only.
func (c *ClusterSimulator) PoolMembership() map[string]PoolRole {
	if c.poolMembership == nil {
		return nil
	}
	result := make(map[string]PoolRole, len(c.poolMembership))
	for k, v := range c.poolMembership {
		result[k] = v
	}
	return result
}

// ParentRequests returns a sorted slice of defensive copies of parent request tracking records.
// Each ParentRequest struct is copied by value so callers cannot mutate lifecycle timestamps (R8).
// Note: OriginalRequest and DecodeSubReq are *sim.Request pointers — callers must not mutate via them.
// After Run, an ended parent's OriginalRequest is a copy of the client's request, and it and the
// sub-requests hold no InputTokens (releaseParentTokens); mid-run, a parent ended in the current event
// still points at the client's request.
// Panics if called before Run() starts; it is meant for after Run returns. Returns an empty (non-nil) slice when disaggregation is disabled,
// allowing callers to range over the result without a nil check.
func (c *ClusterSimulator) ParentRequests() []*ParentRequest {
	if !c.hasRun {
		panic("ClusterSimulator.ParentRequests() called before Run()")
	}
	result := make([]*ParentRequest, 0, len(c.parentRequests))
	for _, pr := range c.parentRequests {
		cp := *pr
		result = append(result, &cp)
	}
	sort.Slice(result, func(i, j int) bool { return result[i].ID < result[j].ID })
	return result
}

// detectPrefillCompletions checks for newly completed prefill sub-requests on the given instance
// and schedules KV transfer events for each.
// R2/INV-6: Collects completed IDs into a sorted slice before processing to ensure
// a deterministic order of the KV connector's sends regardless of Go's random map iteration order.
func (c *ClusterSimulator) detectPrefillCompletions(inst *InstanceSimulator) {
	instID := string(inst.ID())
	// Phase 1: collect completed sub-request IDs (sorted for determinism)
	var completedIDs []string
	for subReqID, parentID := range c.pendingPrefillByInstance[instID] {
		parent := c.parentRequests[parentID]
		if parent == nil {
			continue
		}
		if _, completed := inst.Metrics().RequestCompletionTimes[subReqID]; completed {
			completedIDs = append(completedIDs, subReqID)
		}
	}
	sort.Strings(completedIDs)

	// Phase 2: process in deterministic order
	for _, subReqID := range completedIDs {
		parentID := c.pendingPrefillCompletions[subReqID]
		parent := c.parentRequests[parentID]
		// The prefill completes at the END of the step that computed its KV, not at the
		// cluster clock, which reads that step's START when this detector runs right after
		// the step event (#1903): the handoff cannot begin before the KV it moves exists.
		parent.PrefillCompleteTime = parent.PrefillSubReq.DepartureTime
		c.clearPendingPrefill(subReqID)
		c.advanceRequest(parent.OriginalRequest, sim.LifecycleWaitingDecodeKV)
		c.pdPrefillCompletedCount++
		c.pdPrefillOutputTokens += parent.PrefillSubReq.GeneratedTokens
		c.startPrefillHold(parent)

		// Schedule the KV transfer. The KV connector sends it: it starts every handoff, in the
		// order the prefills that need one were detected.
		c.schedule(&KVTransferStartedEvent{time: parent.PrefillCompleteTime, parentReq: parent}, &c.kvConnectorSender)
	}
}

// detectDecodeCompletions checks for newly completed or timed-out decode sub-requests
// on the given instance and sets the parent request's CompletionTime.
// R2/INV-6: Collects IDs into sorted slices before processing for determinism.
func (c *ClusterSimulator) detectDecodeCompletions(inst *InstanceSimulator) {
	instID := string(inst.ID())
	// Phase 1: collect completed and timed-out sub-request IDs (sorted for determinism)
	var completedIDs []string
	var timedOutIDs []string
	for subReqID, parentID := range c.pendingDecodeByInstance[instID] {
		parent := c.parentRequests[parentID]
		if parent == nil {
			continue
		}
		if _, completed := inst.Metrics().RequestCompletionTimes[subReqID]; completed {
			completedIDs = append(completedIDs, subReqID)
		} else if parent.DecodeSubReq != nil && parent.DecodeSubReq.State == sim.StateTimedOut {
			timedOutIDs = append(timedOutIDs, subReqID)
		}
	}
	sort.Strings(completedIDs)
	sort.Strings(timedOutIDs)

	// Phase 2: process completions in deterministic order
	for _, subReqID := range completedIDs {
		c.decodeCompleted(inst, subReqID)
	}

	// Phase 3: process timed-out decode sub-requests (INV-11 session completeness).
	// Non-PD equivalent: TimeoutEvent.Execute calls OnRequestDone with StateTimedOut →
	// SessionManager cancels the session. The PD path needs the same treatment.
	for _, subReqID := range timedOutIDs {
		c.decodeTimedOut(subReqID, c.clock)
	}
}

// decodeCompleted ends the parent of the decode sub-request subReqID, which completed on inst.
func (c *ClusterSimulator) decodeCompleted(inst *InstanceSimulator, subReqID string) {
	parent := c.parentRequests[c.pendingDecodeCompletions[subReqID]]
	// The end of the decode sub-request's final step -- not the cluster clock, which
	// reads that step's START when this detector runs (#1903) -- plus
	// PostDecodeFixedOverhead, so the parent's fate includes the same overhead as a
	// colocated request's (issue #846). No zero-output guard needed: decode
	// sub-requests always carry the full output token list (set in
	// KVTransferCompletedEvent.Execute).
	//
	// This line IS INV-PD-6b (parent completion includes post-decode overhead).
	parent.CompletionTime = parent.DecodeSubReq.DepartureTime + inst.PostDecodeFixedOverhead()
	// The E2E the request reports also carries each token's output-processing time,
	// which the sub-request's last step does not. A follow-up round is released when
	// the client has the response, so it waits for the later of the two.
	if e2e, ok := pdReportedE2E(inst.Metrics(), subReqID, parent); ok {
		parent.CompletionTime = max(parent.CompletionTime, parent.ArrivalTime+int64(e2e))
	}
	c.clearPendingDecode(subReqID)
	if !parent.Push {
		c.pdDecodeCompletedCount++
	}
	clientAt := parent.CompletionTime - inst.PostDecodeFixedOverhead()
	c.endRequestSeen(parent.OriginalRequest, sim.FateCompleted, "", parent.CompletionTime, clientAt)
	c.parentDone(parent, parent.CompletionTime, DoneCompleted)

	// Issue #884: trigger session follow-up for the original (parent) request.
	// The per-instance OnRequestDone fires for the decode sub-request (no
	// SessionID), so SessionManager never sees PD completions. We call
	// sessionCallback directly with the original request to generate follow-ups.
	if c.sessionCallback != nil {
		// Value copy to avoid mutating the shared *sim.Request pointer
		// (contract at ParentRequests: callers must not mutate via OriginalRequest).
		origCopy := *parent.OriginalRequest
		origCopy.State = sim.StateCompleted
		// The session manager grows the context by the tokens the round emitted, which
		// parentDone has copied from the decode sub-request onto the original request
		// (GeneratedTokens), so a length-capped round contributes what it emitted and not
		// its sampled length. The decode sub-request's final ProgressIndex is still handed to
		// the callback, as the colocated path hands its own, for a callback that reads it;
		// the session manager does not.
		// (blis replay passes onRequestDone=nil, so this code never runs in replay mode.)
		origCopy.ProgressIndex = parent.DecodeSubReq.ProgressIndex
		nextReqs := c.sessionCallback(&origCopy, clientAt)
		for _, next := range nextReqs {
			c.pushArrival(next, next.ArrivalTime, &c.workloadSender)
		}
	}

}

// decodeTimedOut ends the parent of the decode sub-request subReqID, which timed out, at now.
func (c *ClusterSimulator) decodeTimedOut(subReqID string, now int64) {
	parent := c.parentRequests[c.pendingDecodeCompletions[subReqID]]
	// No PostDecodeFixedOverhead here, unlike the INV-PD-6b line above: a
	// timed-out parent never finished decoding, so it never pays the
	// post-decode overhead.
	//
	// Note for anyone reconciling this against the doc: these timed-out parents
	// DO satisfy INV-PD-6b's parenthetical `DecodeInstanceID != ""`
	// (detectDecodeCompletions reaches them by decode-instance match), so read
	// on its own that gloss appears to cover this line. It does not: the
	// statement's governing qualifier is "successfully decoded" parent
	// requests, and a parent whose decode sub-request timed out is by
	// definition not successfully decoded. The parenthetical is loose; the
	// statement is correctly scoped and must NOT be narrowed on the strength
	// of this line.
	parent.CompletionTime = now
	c.clearPendingDecode(subReqID)
	if !parent.Push {
		c.pdDecodeTimedOutCount++
	}
	c.endRequest(parent.OriginalRequest, sim.FateTimedOut, "", now)
	c.parentDone(parent, now, DoneTimedOut)

	if c.sessionCallback != nil {
		origCopy := *parent.OriginalRequest
		origCopy.State = sim.StateTimedOut
		origCopy.ProgressIndex = parent.DecodeSubReq.ProgressIndex
		// SessionManager.OnComplete cancels the session for StateTimedOut (session.go:112).
		// No follow-ups expected, but handle defensively.
		nextReqs := c.sessionCallback(&origCopy, parent.CompletionTime)
		for _, next := range nextReqs {
			c.pushArrival(next, next.ArrivalTime, &c.workloadSender)
		}
	}
}

// pdReportedE2E is the arrival-to-last-token span projectPDMetrics reports for a completed
// P/D parent, read from the decode sub-request's own measurements. The decode instance
// measures it from the decode schedule instant, unless a preemption re-prefilled the
// sub-request, which makes it arrival-relative already.
func pdReportedE2E(m *sim.Metrics, dec string, parent *ParentRequest) (float64, bool) {
	own, okOwn := m.RequestE2Es[dec]
	delay, okDelay := m.RequestSchedulingDelays[dec]
	if !okOwn || !okDelay || parent.DecodeSubReq == nil {
		return 0, false
	}
	if parent.DecodeSubReq.FirstTokenTime == 0 {
		own += float64(delay)
	}
	return own, own >= 0
}

// Clock returns the cluster's current simulation clock.
func (c *ClusterSimulator) Clock() int64 {
	return c.clock
}

// Instances returns the slice of InstanceSimulators.
func (c *ClusterSimulator) Instances() []*InstanceSimulator {
	return c.instances
}

// EngineRefusals lists the instances whose engine ended its run in a mid-run refusal, in instance order:
// the instance, its pool role ("" outside a disaggregated run), and what the driver recorded.
func (c *ClusterSimulator) EngineRefusals() []InstanceRefusal {
	var out []InstanceRefusal
	for _, inst := range c.instances {
		if r := inst.Refusal(); r != nil {
			role := ""
			if pr, ok := c.poolMembership[string(inst.ID())]; ok {
				role = pr.String()
			}
			out = append(out, InstanceRefusal{Member: string(inst.ID()), Pool: role, Refusal: *r})
		}
	}
	return out
}

// InstanceRefusal is one instance's mid-run engine refusal (ClusterSimulator.EngineRefusals).
type InstanceRefusal struct {
	Member  string
	Pool    string
	Refusal sim.EngineRefusal
}

// AggregatedMetrics returns the merged metrics across all instances.
// Panics if called before Run() has completed.
func (c *ClusterSimulator) AggregatedMetrics() *sim.Metrics {
	if !c.hasRun {
		panic("ClusterSimulator.AggregatedMetrics() called before Run()")
	}
	return c.aggregatedMetrics
}

// Arrivals returns the number of requests that arrived at the cluster, each counted once
// (a drain redirect is not a new arrival). Every arrival is either rejected at admission
// (RejectedRequests) or injected, and every injected request ends in one of INV-1's ten
// terminal buckets. Panics if called before Run() completes.
func (c *ClusterSimulator) Arrivals() int {
	if !c.hasRun {
		panic("ClusterSimulator.Arrivals() called before Run()")
	}
	return c.arrivals
}

// RejectedRequests returns the count of requests an admission check of the embedded router
// refused (an admitter plugin, or the legacy admission controller shedding a sheddable
// request from a saturated pool) (EC-2).
func (c *ClusterSimulator) RejectedRequests() int {
	return c.rejectedRequests
}

// RoutingRejections returns the count of requests rejected at routing because no
// routable instances were available (I13). Distinct from admission rejections.
func (c *ClusterSimulator) RoutingRejections() int {
	return c.routingRejections
}

// ShedByTier returns a copy of per-SLOClass rejection counts recorded during admission.
// Populated unconditionally for every admission rejection, regardless of policy.
// Returns a defensive copy so callers cannot mutate the internal counter (R8).
// Panics if called before Run() completes.
func (c *ClusterSimulator) ShedByTier() map[string]int {
	if !c.hasRun {
		panic("ClusterSimulator.ShedByTier() called before Run()")
	}
	result := make(map[string]int, len(c.shedByTier))
	for k, v := range c.shedByTier {
		result[k] = v
	}
	return result
}

// InjectedByClass returns a defensive copy of the per-SLOClass arrival counter.
// Incremented in ClusterArrivalEvent.Execute before any drop/route/admission
// decision; used as the goodput denominator (issue #1409, BC-5/BC-6).
// Panics if called before Run() completes (R8 mirror of ShedByTier).
func (c *ClusterSimulator) InjectedByClass() map[string]int64 {
	if !c.hasRun {
		panic("ClusterSimulator.InjectedByClass() called before Run()")
	}
	result := make(map[string]int64, len(c.injectedByClass))
	for k, v := range c.injectedByClass {
		result[k] = v
	}
	return result
}

// gpuInventory computes the current GPU inventory for Engine.Optimize().
// Phase 1C (T012): returns free GPU slots per VariantSpec.
//
// Free slots for a variant = total GPUs of that GPU type on Ready nodes
//   - GPUs held by Loading instances of that GPU type
//   - GPUs held by Active/WarmingUp instances of that GPU type
//   - GPUs held by Draining instances of that GPU type (hold GPUs until drain completes)
//
// Pending (Scheduling) instances are NOT subtracted.
// Terminated instances are NOT subtracted.
//
// Returns an empty inventory when cs.placement is nil (no NodePools configured, backward-compat).
func (c *ClusterSimulator) gpuInventory() GPUInventory {
	if c.placement == nil {
		return GPUInventory{byVariant: make(map[VariantSpec]int)}
	}

	// Step 1: count total GPUs on Ready nodes per GPUType.
	totalByGPUType := make(map[string]int)
	for _, node := range c.placement.nodesByID {
		if node.State == NodeStateReady {
			totalByGPUType[node.GPUType] += node.TotalGPUs
		}
	}

	// Step 2: subtract GPUs used by Loading, Active (incl. WarmingUp), and Draining instances.
	// Also populate seenVariants so every GPU type with Ready capacity appears in the result,
	// even when there are no active instances of that GPU type (enables scale-up from zero).
	clusterTPDegree := c.config.TP
	if clusterTPDegree < 1 {
		clusterTPDegree = 1
	}
	usedByGPUType := make(map[string]int)
	seenVariants := make(map[VariantSpec]struct{})
	// Seed from Ready node GPU types so zero-instance pools appear in inventory.
	for gpuType, total := range totalByGPUType {
		if total > 0 {
			seenVariants[VariantSpec{GPUType: gpuType, TPDegree: clusterTPDegree}] = struct{}{}
		}
	}
	for _, inst := range c.instances {
		switch inst.State {
		case sim.InstanceStateLoading, sim.InstanceStateWarmingUp, sim.InstanceStateActive, sim.InstanceStateDraining:
			if inst.GPU() != "" {
				usedByGPUType[inst.GPU()] += inst.gpusHeld()
				if inst.TPDegree > 0 {
					seenVariants[VariantSpec{GPUType: inst.GPU(), TPDegree: inst.TPDegree}] = struct{}{}
				}
			}
		}
	}

	// Step 3: build byVariant — same raw free count for each variant of the same GPUType.
	// Callers must use Variants() to iterate (R2: map iteration is non-deterministic).
	byVariant := make(map[VariantSpec]int, len(seenVariants))
	for v := range seenVariants {
		free := totalByGPUType[v.GPUType] - usedByGPUType[v.GPUType]
		if free < 0 {
			logrus.Warnf("[autoscaler] gpuInventory: variant %+v has negative free slots (%d) — bookkeeping inconsistency; clamping to 0", v, free)
			free = 0
		}
		byVariant[v] = free
	}
	return GPUInventory{byVariant: byVariant}
}

// GatewayQueueDepth returns the number of requests still in the gateway queue
// at simulation end. Returns 0 when flow control is disabled.
func (c *ClusterSimulator) GatewayQueueDepth() int {
	if c.gateway == nil {
		return 0
	}
	return c.gateway.Pending()
}

// GatewayQueueRejected returns the number of requests rejected from the gateway queue
// (queue full, incoming could not displace any entry). Returns 0 when flow control is disabled.
func (c *ClusterSimulator) GatewayQueueRejected() int {
	return c.gatewayRejected
}

// GatewayEvicted returns the number of requests evicted in-flight from instances
// due to gateway-level eviction (INV-1: gw_evicted bucket).
func (c *ClusterSimulator) GatewayEvicted() int {
	return c.gatewayEvicted
}

// GatewayExpired returns the number of requests expired from the gateway queue
// via TTL (INV-1: gw_expired bucket).
func (c *ClusterSimulator) GatewayExpired() int {
	return c.gatewayExpired
}

// Trace returns the decision trace collected during simulation.
// Returns nil if trace-level was "none" (default).
func (c *ClusterSimulator) Trace() *trace.SimulationTrace {
	return c.trace
}

// PerInstanceMetrics returns the metrics for each individual instance.
// Panics if called before Run() has completed.
func (c *ClusterSimulator) PerInstanceMetrics() []*sim.Metrics {
	if !c.hasRun {
		panic("ClusterSimulator.PerInstanceMetrics() called before Run()")
	}
	metrics := make([]*sim.Metrics, len(c.instances))
	for i, inst := range c.instances {
		metrics[i] = inst.Metrics()
	}
	return metrics
}

// PerInstanceMetricsByID returns a map of instance ID → *sim.Metrics.
// Panics if called before Run() completes (R1).
// The returned map is a new map (R8), but the *sim.Metrics values are live pointers to
// instance-owned structs — callers must not mutate fields through them.
func (c *ClusterSimulator) PerInstanceMetricsByID() map[string]*sim.Metrics {
	if !c.hasRun {
		panic("ClusterSimulator.PerInstanceMetricsByID() called before Run()")
	}
	result := make(map[string]*sim.Metrics, len(c.instances))
	for _, inst := range c.instances {
		result[string(inst.ID())] = inst.Metrics()
	}
	return result
}

// recordInFlight appends a sample when the cluster-wide in-flight total has changed since
// the last one. Called once per processed event, so the samples are a step function of
// time (#1938).
func (c *ClusterSimulator) recordInFlight() {
	total := 0
	for _, n := range c.inFlightRequests {
		total += n
	}
	if k := len(c.inFlightSamples); k > 0 {
		last := &c.inFlightSamples[k-1]
		if last.Count == total {
			return
		}
		if last.AtUs == c.clock {
			last.Count = total
			return
		}
	} else if total == 0 {
		return
	}
	c.inFlightSamples = append(c.inFlightSamples, sim.InFlightSample{AtUs: c.clock, Count: total})
}

// recordUnserved counts a request the cluster itself never served toward the measured
// window's failed_requests, when its phase is measured (#1938).
func (c *ClusterSimulator) recordUnserved(req *sim.Request) {
	if req != nil && req.Phase.Measured() {
		c.measuredUnserved++
	}
	c.notifyUnserved(req)
}

// mergeFloat64Map merges src into dst, logging a warning on duplicate keys.
func mergeFloat64Map(dst, src map[string]float64, mapName string) {
	for k, v := range src {
		if _, exists := dst[k]; exists {
			logrus.Warnf("aggregateMetrics: duplicate request ID %q in %s", k, mapName)
		}
		dst[k] = v
	}
}

// mergeInt64Map merges src into dst, logging a warning on duplicate keys.
func mergeInt64Map(dst, src map[string]int64, mapName string) {
	for k, v := range src {
		if _, exists := dst[k]; exists {
			logrus.Warnf("aggregateMetrics: duplicate request ID %q in %s", k, mapName)
		}
		dst[k] = v
	}
}

func (c *ClusterSimulator) aggregateMetrics() *sim.Metrics {
	merged := sim.NewMetrics()
	// The per-step series are appended instance after instance; sized once to their total, the
	// merged slices hold exactly what they carry, where growth by append leaves up to a doubling of
	// slack behind. Grow leaves a series nil when it has nothing to hold, as the appends did. The
	// per-token series (inter-token, client gaps, chunk gaps) are not copied at all: the merged
	// series joins the instances' segment lists, which are the requests' own slices (sim.IntSeries).
	var nWait, nRun, nCounters, nOwners, nITLSegs, nGapSegs, nChunkSegs int
	for _, inst := range c.instances {
		m := inst.Metrics()
		nWait += len(m.NumWaitQRequests)
		nRun += len(m.NumRunningBatchRequests)
		nITLSegs += m.AllITLs.Segments()
		nCounters += len(m.RequestStepCounters)
		nOwners += len(m.StepOwners)
		nGapSegs += m.ClientGaps.Segments()
		nChunkSegs += m.ClientChunkGaps.Segments()
	}
	merged.NumWaitQRequests = slices.Grow(merged.NumWaitQRequests, nWait)
	merged.NumRunningBatchRequests = slices.Grow(merged.NumRunningBatchRequests, nRun)
	merged.AllITLs.Grow(nITLSegs)
	merged.RequestStepCounters = slices.Grow(merged.RequestStepCounters, nCounters)
	merged.StepOwners = slices.Grow(merged.StepOwners, nOwners)
	merged.ClientGaps.Grow(nGapSegs)
	merged.ClientChunkGaps.Grow(nChunkSegs)
	for _, inst := range c.instances {
		m := inst.Metrics()
		merged.CompletedRequests += m.CompletedRequests
		merged.TotalInputTokens += m.TotalInputTokens
		merged.EngineAccepted += m.EngineAccepted
		merged.TotalOutputTokens += m.TotalOutputTokens
		merged.ITLSum += m.ITLSum
		if m.SimEndedTime > merged.SimEndedTime {
			merged.SimEndedTime = m.SimEndedTime
		}
		merged.KVBlocksUsed += m.KVBlocksUsed
		if m.PeakKVBlocksUsed > merged.PeakKVBlocksUsed {
			merged.PeakKVBlocksUsed = m.PeakKVBlocksUsed
		}
		merged.NumWaitQRequests = append(merged.NumWaitQRequests, m.NumWaitQRequests...)
		merged.NumRunningBatchRequests = append(merged.NumRunningBatchRequests, m.NumRunningBatchRequests...)

		// Merge per-request maps. IDs are globally unique (centrally generated as "request_N").
		// Duplicate IDs indicate a workload generation bug.
		mergeFloat64Map(merged.RequestTTFTs, m.RequestTTFTs, "RequestTTFTs")
		mergeFloat64Map(merged.RequestE2Es, m.RequestE2Es, "RequestE2Es")
		mergeFloat64Map(merged.RequestITLs, m.RequestITLs, "RequestITLs")
		mergeInt64Map(merged.RequestSchedulingDelays, m.RequestSchedulingDelays, "RequestSchedulingDelays")
		mergeFloat64Map(merged.RequestCompletionTimes, m.RequestCompletionTimes, "RequestCompletionTimes")
		for k, v := range m.RequestPreemptions {
			merged.RequestPreemptions[k] = append(merged.RequestPreemptions[k], v...)
		}

		for k, v := range m.Requests {
			if _, exists := merged.Requests[k]; exists {
				logrus.Warnf("aggregateMetrics: duplicate request ID %q in Requests", k)
			}
			merged.Requests[k] = v
		}
		merged.AllITLs.AddAll(m.AllITLs)
		merged.RequestStepCounters = append(merged.RequestStepCounters, m.RequestStepCounters...)

		// Per-adapter resident-set counts are keyed by adapter id, which — unlike the
		// globally-unique request ids above — legitimately recurs across instances (the
		// same adapter can be loaded on many instances). Sum them for a cluster-wide
		// total per adapter rather than merging (which would warn and overwrite).
		for k, v := range m.AdapterLoadCounts {
			merged.AdapterLoadCounts[k] += v
		}
		for k, v := range m.AdapterEvictionCounts {
			merged.AdapterEvictionCounts[k] += v
		}
		merged.PreemptionCount += m.PreemptionCount
		merged.KVAllocationFailures += m.KVAllocationFailures
		merged.DroppedUnservable += m.DroppedUnservable
		merged.LengthCappedRequests += m.LengthCappedRequests
		merged.TimedOutRequests += m.TimedOutRequests
		merged.PrefixCacheQueryTokens += m.PrefixCacheQueryTokens
		merged.PrefixCacheHitTokens += m.PrefixCacheHitTokens
		merged.CPUTierHitTokens += m.CPUTierHitTokens
		merged.MeasuredPrefixCacheQueryTokens += m.MeasuredPrefixCacheQueryTokens
		merged.MeasuredCacheHits.Add(m.MeasuredCacheHits)
		merged.KVThrashEvents += m.KVThrashEvents
		merged.KVThrashOpportunities += m.KVThrashOpportunities
		merged.StepOwners = append(merged.StepOwners, m.StepOwners...)
		merged.ClientGaps.AddAll(m.ClientGaps)
		merged.ClientChunkGaps.AddAll(m.ClientChunkGaps)
		merged.MeasuredContextOverflows += m.MeasuredContextOverflows
		merged.MeasuredFailures += m.MeasuredFailures
		merged.StillQueued += m.StillQueued
		merged.StillRunning += m.StillRunning
		if kv := inst.ReportedKVCapacityTokens(); kv > 0 &&
			(merged.KVCapacityTokensPerReplica == 0 || kv < merged.KVCapacityTokensPerReplica) {
			merged.KVCapacityTokensPerReplica = kv
		}
	}
	// Prompt hits over prompt queries summed across instances, not a mean of per-instance
	// rates, so an idle or decode-only instance does not dilute the cluster figure (#1904).
	merged.CacheHitRate = merged.PromptCacheHitRate()
	if merged.KVThrashOpportunities > 0 {
		merged.KVThrashingRate = float64(merged.KVThrashEvents) / float64(merged.KVThrashOpportunities)
	}
	merged.MeasuredFailures += c.measuredUnserved
	merged.InFlightSamples = c.inFlightSamples

	// T042: apply warm-up TTFT factor to requests served during warm-up (Phase 1A, R23).
	// C4 (known simplification): The penalty is applied post-hoc to recorded TTFTs rather than
	// during token generation. This means scheduling decisions during warm-up don't see inflated
	// TTFTs. Acceptable for Phase 1A; a pre-hoc model would require latency model integration.
	// Applied uniformly across all TTFT recording paths.
	// warmUpRequestIDs is cleared unconditionally to prevent unbounded memory growth,
	// even when factor <= 1.0 (e.g., default config where effectiveWarmUpFactor returns 1.0).
	factor := c.config.InstanceLifecycle.effectiveWarmUpFactor()
	for _, inst := range c.instances {
		if factor > 1.0 {
			for _, reqID := range inst.WarmUpRequestIDs() {
				if ttft, ok := merged.RequestTTFTs[reqID]; ok {
					// Guard against propagating corrupt TTFT values (R3, R11)
					if !math.IsNaN(ttft) && !math.IsInf(ttft, 0) {
						newTTFT := ttft * factor
						// I34: Guard against Inf from large factor * large TTFT
						if math.IsInf(newTTFT, 0) {
							continue
						}
						merged.RequestTTFTs[reqID] = newTTFT
					}
				}
			}
		}
		inst.clearWarmUpRequestIDs()
	}

	return merged
}

// projectPDMetrics replaces sub-request entries in per-request metric maps
// with parent-level entries. For each ParentRequest:
//   - Parents whose decode sub-request emitted tokens:
//     sub-request entries are replaced with parent-keyed entries using
//     user-facing values. An unfinished parent retains its partial output and
//     first-token time. Its end-to-end latency is only recorded on completion.
//   - Parents whose decode sub-request emitted no tokens have no projected
//     output or latency entry (issue #1511, INV-PD-6).
//
// This is a no-op when disaggregation is not active (parentRequests is empty).
func (c *ClusterSimulator) projectPDMetrics() {
	if len(c.parentRequests) == 0 {
		return
	}
	m := c.aggregatedMetrics

	for _, parent := range c.parentRequests {
		pfx := parent.PrefillSubReqID // "req_N_prefill"
		dec := parent.DecodeSubReqID  // "req_N_decode"
		pid := parent.ID              // "req_N"
		// Preemptions of either sub-request belong to the parent's row, in time order, so the
		// rows' counts still sum to PreemptionCount. A parent ID is never independently
		// populated in RequestPreemptions before this fold (matching the rekeys below).
		if times := append(slices.Clone(m.RequestPreemptions[pfx]), m.RequestPreemptions[dec]...); len(times) > 0 {
			slices.Sort(times)
			delete(m.RequestPreemptions, pfx)
			delete(m.RequestPreemptions, dec)
			m.RequestPreemptions[pid] = times
		}

		// A one-token response has a first-token stamp but no inter-token gap.
		// A timeout or the run horizon can leave either kind of partial response.
		decode := parent.DecodeSubReq
		served := decode != nil && (len(decode.ITL) > 0 || decode.TTFTSet)
		if served && decode.TTFTSet && (decode.State == sim.StateTimedOut || parent.CompletionTime == 0) {
			// Host processing can put the first token after a deadline or run cutoff
			// even when the engine step that produced it happened before that time.
			first := decode.ArrivalTime + decode.FirstTokenTime
			var outcome sim.FateRecord
			if parent.gatewayDone {
				// A drain can end either leg before the token reaches the client.
				outcome, _ = c.fates.Fate(pid)
			}
			switch {
			case outcome.Fate == sim.FateDropped:
				served = first <= outcome.At
			case decode.State == sim.StateTimedOut:
				served = first <= parent.CompletionTime
			case c.config.Horizon > 0:
				served = first <= c.config.Horizon
			default:
				logrus.Warnf("[cluster] projectPDMetrics: unfinished parent %s has no positive horizon; keeping observed output", pid)
			}
		}

		// Read the decode sub-request's own per-instance measurements before the
		// per-metric delete/rekey blocks below consume them (R1: no silent data
		// loss). Both the E2E fix (issue #1513) and the TTFT fix (issue #1510) are
		// built from these instance-frame values:
		//   - decodeDelay  = RequestSchedulingDelays[dec] = arrival → decode-schedule span
		//   - decodeOwnE2E = RequestE2Es[dec]             = decode-schedule → completion span
		// Because the decode sub-request's ArrivalTime is the parent's original
		// arrival (pd_events.go), decodeDelay spans prefill_queue + prefill_step +
		// kv_transfer + decode_queue_wait. RequestSchedulingDelays[dec] is not
		// deleted until the scheduling-delay block below; read it here so the E2E
		// and TTFT blocks share one value.
		decodeDelay, hasDecodeDelay := m.RequestSchedulingDelays[dec]
		decodeOwnE2E, hasDecodeOwnE2E := m.RequestE2Es[dec]

		// E2E: user-visible arrival → last-token span for PD disaggregation
		// (issue #1513). The decode sub-request's own per-instance E2E
		// (decodeOwnE2E = FirstTokenTime + Σ ITL + PostDecodeFixedOverhead, all
		// measured relative to the decode sub-request's ArrivalTime = the parent's
		// original arrival, pd_events.go) correctly captures the decode execution
		// span INCLUDING the decode step's own advance. Two clock frames apply,
		// discriminated by whether the decode sub-request ever ran prefill:
		//
		//   - Normal PD decode sub-request: it starts at ProgressIndex == InputLen
		//     (batch_formation.go), so the FirstTokenTime block (simulator.go) never
		//     fires and FirstTokenTime stays 0. Its own E2E is therefore measured
		//     from the decode SCHEDULE instant and omits the arrival → decode-schedule
		//     wait. Add decodeDelay to reconstitute the full arrival → completion span:
		//
		//       E2E = decodeSchedulingDelay + decodeOwnE2E
		//
		//   - Preempted-and-re-prefilled decode sub-request: preemption resets
		//     ProgressIndex to 0 and clears TTFTSet (batch_formation.go), so on
		//     re-prefill the FirstTokenTime block fires and stamps FirstTokenTime as
		//     an ARRIVAL-relative offset (simulator.go: now + step + OTPT − ArrivalTime).
		//     decodeOwnE2E is then ALREADY the full arrival → completion span, and
		//     decodeDelay (re-stamped to reschedule − arrival on re-admission,
		//     simulator.go) must NOT be added or E2E double-counts the pre-decode wait.
		//     Discriminate on FirstTokenTime != 0 and use decodeOwnE2E directly.
		//
		// This is the E2E-analog of the TTFT fix below and guarantees INV-5 by
		// construction: decodeOwnE2E ≥ ITL[0] = firstDecodeStep, so E2E ≥ TTFT. Only a
		// decode sub-request that completed has an own E2E, so only a completed parent
		// gets one.
		//
		// The previous formula (parent.CompletionTime − ArrivalTime) under-counted:
		// parent.CompletionTime was then stamped on the CLUSTER clock at the
		// completion-DETECTION tick and omitted the decode step's own advance, so for
		// short outputs the reported E2E fell below a single decode step (ITL[0]) — and
		// below the parent TTFT — violating INV-5. (Since #1903 it is stamped at the
		// final step's end.)
		//
		// parentE2E / haveParentE2E are captured for reuse by the completion-time
		// block below (metric consistency: completion == arrival + E2E).
		delete(m.RequestE2Es, pfx)
		delete(m.RequestE2Es, dec)
		var parentE2E float64
		var haveParentE2E bool
		if served {
			if hasDecodeDelay && hasDecodeOwnE2E {
				// decodeOwnE2E is schedule-relative on the normal path (FirstTokenTime
				// unset) and arrival-relative after a re-prefill (FirstTokenTime set);
				// only add decodeDelay in the former case (issue #1513 preemption fix).
				e2e := decodeOwnE2E
				preempted := parent.DecodeSubReq != nil && parent.DecodeSubReq.FirstTokenTime != 0
				if !preempted {
					e2e += float64(decodeDelay)
				}
				if e2e < 0 {
					// Defensive parity with the TTFT block: never emit a negative E2E
					// (a headline SLO metric). Unreachable in normal operation
					// (decodeDelay ≥ 0 by shared-clock event ordering, decodeOwnE2E > 0),
					// but guards a hypothetical clock regression rather than silently
					// reporting a negative value.
					logrus.Errorf("[cluster] projectPDMetrics: negative reconstructed E2E for %s (decodeDelay=%d decodeOwnE2E=%.0f preempted=%v); skipping",
						pid, decodeDelay, decodeOwnE2E, preempted)
				} else {
					parentE2E = e2e
					haveParentE2E = true
				}
			} else if hasDecodeOwnE2E {
				// A completed decode sub-request is always scheduled first, so it has a
				// scheduling delay; without one the span cannot be reconstructed.
				logrus.Errorf("[cluster] projectPDMetrics: completed decode sub-request %s has no scheduling delay; no E2E for %s",
					dec, pid)
			}
			// A decode sub-request with no own E2E did not complete: it emitted a first
			// token and then timed out mid-generation (recordRequestCompletion never ran).
			// Like a non-P/D request timed out mid-generation (simulator.go records E2E only
			// on completion), it keeps its TTFT -- the user did receive that token -- but no
			// E2E, completion time or completion index: it is a timeout (TimedOutRequests),
			// not a completion, and its deadline is not an end-to-end latency.
			if haveParentE2E {
				m.RequestE2Es[pid] = parentE2E
			}
		}

		// TTFT: user-visible time-to-first-token for PD disaggregation (issue #1510,
		// correcting the earlier #930 composition). In llm-d the first token reaches the
		// user from the decode pod, not prefill: prefill completes → KV transfers →
		// decode pod queues, recomputes the last prompt token, and samples the first
		// output token. The correct user-visible TTFT is the arrival → first-token-emitted
		// span:
		//
		//   TTFT = decodeSchedulingDelay + firstDecodeStep
		//
		// where decodeSchedulingDelay = RequestSchedulingDelays[decodeSubReqID] = the
		// decode sub-request's (schedule − arrival). Because the decode sub-request's
		// ArrivalTime is the parent's original arrival time (pd_events.go), that delay
		// already spans prefill_queue + prefill_step + kv_transfer + decode_queue_wait —
		// including the decode-queue wait that the previous
		// (prefillTTFT + transferDuration + firstDecodeStep) formula omitted. It also
		// carries exactly ONE OutputTokenProcessingTime: prefillTTFT (dropped here) held a
		// second, phantom copy; firstDecodeStep = ITL[0] contributes the single legitimate
		// one (the decode pod streams the first real token exactly once). This is
		// structurally identical to the non-PD TTFT (scheduling_delay + first-token step).
		//
		// Read prefill TTFT before deleting sub-request keys (R1: no silent data loss).
		// Every TTFT sample is the fate-derived RequestTTFTs entry (DEV-9): there is no
		// separate aggregate to keep in step, so a decode sub-request that was preempted and
		// prefilled again (re-stamping its FirstTokenTime) leaves no residual here (a preempted decode sub-request is a state of the request machine, sim/fate.go, ae551d14).
		// decodeDelay/hasDecodeDelay were read
		// above (shared with the E2E block); RequestSchedulingDelays[dec] is not
		// deleted until the scheduling-delay block below.
		//
		// Gate on `served` (the decode sub-request emitted at least one token). A
		// terminal-but-no-token parent — a decode-side drop (nil DecodeSubReq, both the
		// transfer-start and late-drop paths) or a decode-timeout-while-queued (non-nil
		// DecodeSubReq with empty ITL) — contributes NO parent TTFT (issue #1511,
		// INV-PD-6). The prefill-only fallback would give it a phantom TTFT.
		prefillTTFT, hasPrefillTTFT := m.RequestTTFTs[pfx]
		delete(m.RequestTTFTs, pfx)
		delete(m.RequestTTFTs, dec)
		if served {
			// `served` guarantees DecodeSubReq != nil and a surviving first token (an ITL
			// entry, or a stamped first-token time for a one-token output), so the decode
			// sub-request emitted a first token — including the case where it emitted that
			// token and THEN timed out mid-generation (a genuine arrival→first-token span;
			// the user did receive the token). The primary branch additionally needs the
			// recorded decode scheduling delay; without it, fall back to the prefill-only
			// TTFT (defensive — decode data partially unavailable).
			if len(parent.DecodeSubReq.ITL) == 0 || parent.DecodeSubReq.FirstTokenTime != 0 {
				// The decode engine stamped the client's first token (an arrival-relative time, since the decode
				// sub-request arrives with the parent, and the frame the preempted branch of the E2E above reads),
				// so that is the TTFT. A one-token output has no first-step gap to rebuild it from. The sum below
				// approximates it by the decode scheduling delay plus the first ITL entry, which is the gap after
				// the first token: a decode sub-request preempted after its first token resumes much later, and
				// re-admission re-stamps the scheduling delay, so the sum could pass the request's own E2E (a
				// Result the validator refuses).
				m.RequestTTFTs[pid] = float64(parent.DecodeSubReq.FirstTokenTime)
			} else if hasPrefillTTFT && hasDecodeDelay {
				firstDecodeStep := float64(parent.DecodeSubReq.ITL[0])
				newTTFT := float64(decodeDelay) + firstDecodeStep
				if newTTFT < 0 {
					// Defensive parity with the E2E block above: never emit a negative
					// TTFT (a headline SLO metric). Unreachable in normal operation —
					// decodeDelay ≥ 0 by shared-clock event ordering and firstDecodeStep > 0
					// — but guards against a hypothetical clock regression rather than
					// silently reporting a negative value.
					logrus.Errorf("[cluster] projectPDMetrics: negative TTFT for %s (decodeDelay=%d firstDecodeStep=%.0f); using prefill TTFT",
						pid, decodeDelay, firstDecodeStep)
					m.RequestTTFTs[pid] = prefillTTFT
				} else {
					m.RequestTTFTs[pid] = newTTFT
				}
			} else if hasPrefillTTFT {
				// Defensive fallback: served a token but the decode scheduling delay is
				// unavailable; use the prefill-only TTFT.
				m.RequestTTFTs[pid] = prefillTTFT
				logrus.Warnf("[cluster] projectPDMetrics: parent %s served a token but is missing its decode scheduling delay; using prefill TTFT", pid)
			} else {
				logrus.Warnf("[cluster] projectPDMetrics: served parent %s has no prefill TTFT (key %s)", pid, pfx)
			}
		}
		// A terminal parent with no token contributes no TTFT sample: its prefill entry was
		// deleted above, and nothing else holds its value (#1511).

		// Scheduling delay = prefill sub-request's delay
		// (the real user-facing delay, not the decode pipeline cumulative latency).
		// Gated on `served`: a no-token terminal parent contributes no scheduling-delay
		// sample either, so it does not pollute the scheduling-delay distribution (#1511).
		prefillDelay, hasPrefillDelay := m.RequestSchedulingDelays[pfx]
		delete(m.RequestSchedulingDelays, pfx)
		delete(m.RequestSchedulingDelays, dec)
		if served && hasPrefillDelay {
			m.RequestSchedulingDelays[pid] = prefillDelay
		}

		// Requests metadata keyed by parent ID, HandledBy set to decode instance.
		// Gated on `served`: a no-token terminal parent (drop/timeout) contributes no
		// entry (INV-PD-6); it is represented by the drop/timeout counters (#1511).
		decodeEntry := m.Requests[dec]
		prefillEntry, prefillRow := m.Requests[pfx]
		_, decodeRow := m.Requests[dec]
		delete(m.Requests, pfx)
		delete(m.Requests, dec)
		// A parent that leaves no row and reached no terminal outcome -- one that would
		// have been counted already, as a timeout (RecordTimeout) or a drop (RecordUnserved,
		// recordUnserved) -- was still in the pipeline at the horizon: queued, running or in
		// KV transfer. It is cancelled in the measured window (INV-M1).
		if !served && (prefillRow || decodeRow) && !pdParentTerminal(parent) &&
			parent.OriginalRequest != nil && parent.OriginalRequest.Phase.Measured() {
			m.MeasuredPipelineCancellations++
		}
		if served {
			if parent.OriginalRequest == nil {
				panic(fmt.Sprintf("projectPDMetrics: parent %s has nil OriginalRequest", pid))
			}
			rm := sim.NewRequestMetrics(parent.OriginalRequest, float64(parent.ArrivalTime)/1e6)
			rm.HandledBy = string(parent.DecodeInstanceID)
			rm.NumPrefillTokens = int(parent.promptTokens) // its tokens are released (releaseParentTokens)
			// The prompt's cache hit is the prefill instance's lookup.
			rm.CacheHits = prefillEntry.CacheHits
			// The parent completes when its decode sub-request does, on the decode instance,
			// so it takes that completion's place in the completion order.
			m.Requests[pid] = rm.WithCompletionOf(decodeEntry)
		}

		// ITL from decode sub-request (prefill ITL is 0 noise).
		decodeITL, hasDecodeITL := m.RequestITLs[dec]
		delete(m.RequestITLs, pfx)
		delete(m.RequestITLs, dec)
		if served && hasDecodeITL {
			m.RequestITLs[pid] = decodeITL
		}

		// Completion-time METRIC. Kept consistent with the projected E2E so the
		// non-PD identity completion_metric == ArrivalTime + E2E holds (non-PD sets
		// both from the same `lat`, simulator.go). Without this, the E2E fix (issue
		// #1513) and the parent.CompletionTime-based completion metric would disagree
		// by the decode step advance, and computeSessionMetrics (metrics.go), which
		// derives session duration from RequestCompletionTimes, would inherit the same
		// under-count.
		//
		// This adjusts only the METRIC, not the lifecycle field parent.CompletionTime,
		// which is intentionally left untouched: it drives session follow-up arrival
		// scheduling (sessionCallback in detectDecodeCompletions) and phase-causality
		// checks (INV-10). A parent with no E2E (it timed out mid-generation) gets no
		// completion time either, as in the non-P/D path.
		delete(m.RequestCompletionTimes, pfx)
		delete(m.RequestCompletionTimes, dec)
		if served && haveParentE2E {
			m.RequestCompletionTimes[pid] = float64(parent.ArrivalTime) + parentE2E
		}
	}
}

// pdParentTerminal reports whether a disaggregated parent reached an outcome its sub-requests
// already accounted for. A terminated pair can leave a row for its other leg.
func pdParentTerminal(parent *ParentRequest) bool {
	if parent.gatewayDone {
		return true
	}
	if parent.PrefillSubReq != nil && parent.PrefillSubReq.State == sim.StateTimedOut {
		return true
	}
	if parent.DecodeSubReq != nil && parent.DecodeSubReq.State == sim.StateTimedOut {
		return true
	}
	return parent.CompletionTime > 0 && parent.DecodeSubReq == nil
}

// ServerSeries is the per-engine server time series of every instance, one engine per
// instance as vLLM labels one per EngineCore; nil when the feature is off.
func (c *ClusterSimulator) ServerSeries() *sim.ServerSeriesOutput {
	driven := make([]*InstanceSimulator, 0, len(c.instances))
	for _, inst := range c.instances {
		if inst.drv != nil {
			driven = append(driven, inst)
		}
	}
	return serverSeriesOfEngines(driven)
}

// serverSeriesOfEngines joins the server time series of engine-driven instances into one block,
// every engine binned to the latest instant any of them recorded or reached (each instance's
// clock), as the compatibility engine's own report bins them; nil when none records one.
func serverSeriesOfEngines(insts []*InstanceSimulator) *sim.ServerSeriesOutput {
	var interval, end int64
	for _, inst := range insts {
		if iv, e := inst.drv.ServerSeriesSpan(); iv > 0 {
			interval, end = iv, max(end, e, inst.drv.Clock)
		}
	}
	if interval <= 0 {
		return nil
	}
	var out *sim.ServerSeriesOutput
	for _, inst := range insts {
		block, err := inst.drv.ServerSeriesBlock(string(inst.ID()), end)
		if err != nil {
			panic(fmt.Sprintf("instance %s: %v", inst.ID(), err))
		}
		if block == nil {
			continue
		}
		if out == nil {
			out = &sim.ServerSeriesOutput{IntervalS: block.IntervalS, Origin: block.Origin}
		}
		out.Engines = append(out.Engines, block.Engines...)
	}
	return out
}

// setPendingPrefill registers a prefill sub-request for completion detection on the instance its
// parent names.
func (c *ClusterSimulator) setPendingPrefill(subReqID, parentID string) {
	c.pendingPrefillCompletions[subReqID] = parentID
	if parent := c.parentRequests[parentID]; parent != nil && !parent.Push {
		inst := string(parent.PrefillInstanceID)
		if c.pendingPrefillByInstance[inst] == nil {
			c.pendingPrefillByInstance[inst] = map[string]string{}
		}
		c.pendingPrefillByInstance[inst][subReqID] = parentID
	}
}

// clearPendingPrefill removes a prefill sub-request from detection.
func (c *ClusterSimulator) clearPendingPrefill(subReqID string) {
	if parentID, ok := c.pendingPrefillCompletions[subReqID]; ok {
		if parent := c.parentRequests[parentID]; parent != nil && !parent.Push {
			delete(c.pendingPrefillByInstance[string(parent.PrefillInstanceID)], subReqID)
		}
		delete(c.pendingPrefillCompletions, subReqID)
	}
}

// setPendingDecode registers a decode sub-request for completion detection on the instance its
// parent names.
func (c *ClusterSimulator) setPendingDecode(subReqID, parentID string) {
	c.pendingDecodeCompletions[subReqID] = parentID
	if parent := c.parentRequests[parentID]; parent != nil && parent.Push {
		c.pushDecodePending++
	} else if parent != nil {
		inst := string(parent.DecodeInstanceID)
		if c.pendingDecodeByInstance[inst] == nil {
			c.pendingDecodeByInstance[inst] = map[string]string{}
		}
		c.pendingDecodeByInstance[inst][subReqID] = parentID
	}
}

// clearPendingDecode removes a decode sub-request from detection.
func (c *ClusterSimulator) clearPendingDecode(subReqID string) {
	if parentID, ok := c.pendingDecodeCompletions[subReqID]; ok {
		if parent := c.parentRequests[parentID]; parent != nil && parent.Push {
			c.pushDecodePending--
		} else if parent != nil {
			delete(c.pendingDecodeByInstance[string(parent.DecodeInstanceID)], subReqID)
		}
		delete(c.pendingDecodeCompletions, subReqID)
	}
}
