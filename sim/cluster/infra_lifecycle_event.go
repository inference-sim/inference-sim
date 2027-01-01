// infra_lifecycle_event.go defines DES events and drain policies for node and
// instance lifecycle transitions. Phase 1A.
package cluster

import (
	"fmt"
	"time"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/sim"
)

// Event priority constants for lifecycle events.
// Lifecycle events process before request events (Arrival=0, Admission=1, Routing=2)
// at the same timestamp to ensure infrastructure state updates complete first (I6).
const (
	priorityNodeLifecycle     = -2 // Node provisioning/draining events
	priorityInstanceLifecycle = -1 // Instance loading/warm-up events
)

// ─── Node lifecycle events ──────────────────────────────────────────────────

// NodeReadyEvent fires when a provisioning delay elapses and a node becomes Ready.
type NodeReadyEvent struct {
	timestamp int64
	nodeID    string
}

func (e *NodeReadyEvent) Timestamp() int64 { return e.timestamp }
func (e *NodeReadyEvent) Priority() int    { return priorityNodeLifecycle }

// Execute transitions the node Provisioning → Ready and retries any pending instances.
// Deferred construction: pending instances have no InstanceSimulator yet — construct them
// here using the pool's GPU type (SC-003: pool-authoritative, not CLI flag).
func (e *NodeReadyEvent) Execute(cs *ClusterSimulator) {
	if cs.placement == nil {
		return
	}
	if err := cs.placement.MarkNodeReady(e.nodeID); err != nil {
		// Two cases: (1) node terminated before becoming ready (a legitimate race), or
		// (2) unknown node ID (a bookkeeping bug). Either way, pending instances awaiting
		// this node are not retried here — log it rather than return silently (R1). Debug
		// level: case (1) is expected and can be frequent under churn.
		logrus.Debugf("[cluster] NodeReadyEvent: MarkNodeReady(%s): %v — pending retries skipped", e.nodeID, err)
		return
	}

	// Retry pending instances that may now fit on the newly-ready node.
	cs.placePending()
}

// NodeDrainedEvent fires when a draining node has no more allocated instances.
// Priority -2: lifecycle events process before request events (I6).
type NodeDrainedEvent struct {
	timestamp int64
	nodeID    string
}

func (e *NodeDrainedEvent) Timestamp() int64 { return e.timestamp }
func (e *NodeDrainedEvent) Priority() int    { return priorityNodeLifecycle }

// Execute transitions the node Draining → Terminated and releases GPU inventory.
func (e *NodeDrainedEvent) Execute(cs *ClusterSimulator) {
	if cs.placement == nil {
		return
	}
	if err := cs.placement.MarkNodeTerminated(e.nodeID); err != nil {
		// R1: log rather than silently discard — aids debugging placement issues
		logrus.Debugf("[cluster] NodeDrainedEvent: MarkNodeTerminated(%s): %v", e.nodeID, err)
	}
}

// ─── Instance lifecycle events ──────────────────────────────────────────────

// InstanceLoadedEvent fires when an instance finishes loading model weights.
// Priority -1: instance lifecycle after node events (-2) but before request events (0+) (I6).
type InstanceLoadedEvent struct {
	timestamp  int64
	instanceID InstanceID
}

func (e *InstanceLoadedEvent) Timestamp() int64 { return e.timestamp }
func (e *InstanceLoadedEvent) Priority() int    { return priorityInstanceLifecycle }

// Execute transitions the instance Loading → WarmingUp (or Active if no warm-up configured).
func (e *InstanceLoadedEvent) Execute(cs *ClusterSimulator) {
	if inst := cs.instanceByID(e.instanceID); inst != nil {
		if cs.loops != nil && inst.State == sim.InstanceStateTerminated {
			return // removed before it loaded by a control loop's scale-down (#2826 H2)
		}
		warmUpCount := cs.config.InstanceLifecycle.WarmUpRequestCount
		if warmUpCount <= 0 {
			// Skip WarmingUp phase entirely — go directly to Active
			inst.TransitionTo(sim.InstanceStateActive)
		} else {
			inst.TransitionTo(sim.InstanceStateWarmingUp)
		}
		return
	}
	// R1: log when target instance not found (should not happen unless instance was removed)
	logrus.Warnf("[cluster] InstanceLoadedEvent: instance %s not found — event dropped", e.instanceID)
}

// ─── scheduleInstanceLoadedEvent ────────────────────────────────────────────

// scheduleInstanceLoadedEvent schedules an InstanceLoadedEvent for inst based on
// the configured loading delay. If the delay is zero, transitions immediately to
// Loading → WarmingUp (or Active).
func (cs *ClusterSimulator) scheduleInstanceLoadedEvent(inst *InstanceSimulator) {
	delay := cs.placement.SampleLoadingDelay(&cs.config.InstanceLifecycle) + cs.weightLoadDelay(inst)
	readyTime := cs.clock + delay

	if delay == 0 {
		// I7 (deliberate optimization): No delay — transition inline instead of scheduling
		// an event at the same timestamp. Avoids unnecessary heap push/pop overhead.
		warmUpCount := cs.config.InstanceLifecycle.WarmUpRequestCount
		if warmUpCount <= 0 {
			inst.TransitionTo(sim.InstanceStateActive)
		} else {
			inst.TransitionTo(sim.InstanceStateWarmingUp)
		}
		return
	}

	cs.schedule(&InstanceLoadedEvent{timestamp: readyTime, instanceID: inst.ID()}, &cs.lifecycleSender)
}

// ─── DrainPolicy interface and implementations ──────────────────────────────

// DrainPolicy defines the behavior when an instance is drained. (R13: ≥2 implementations)
//
// Phase 1A Note: DrainPolicy implementations are infrastructure for Phase 1C (autoscaler).
// They are tested in instance_lifecycle_test.go but not yet wired into the simulation event
// loop. The autoscaler (Phase 1C) will call these policies when scaling down instances.
//
// Extension recipe — adding a new drain policy:
//  1. Add a new DrainPolicyName constant in infra_config.go (e.g. DrainPolicyGraceful).
//  2. Add it to the validDrainPolicies map in infra_config.go.
//  3. Implement the DrainPolicy interface (this file) as a new unexported struct.
//  4. Add a case to NewDrainPolicy() below.
//  5. Add a test in instance_lifecycle_test.go.
type DrainPolicy interface {
	// Drain initiates drain on the given instance within the cluster simulation.
	Drain(inst *InstanceSimulator, cs *ClusterSimulator)
}

// NewDrainPolicy returns the DrainPolicy implementation for the named policy.
// Panics on unknown policy name (constructor invariant per Principle V).
func NewDrainPolicy(name DrainPolicyName) DrainPolicy {
	switch name {
	case DrainPolicyImmediate:
		return &drainImmediate{}
	case DrainPolicyWait:
		return &drainWait{}
	case DrainPolicyRedirect:
		return &drainRedirect{}
	default:
		panic("NewDrainPolicy: unknown policy " + string(name))
	}
}

// drainImmediate terminates the instance at once. Every request it holds, waiting or running, is
// dropped as unservable (the instance's DroppedUnservable counts them, and each request's fate is
// written, SIM-8); new requests are no longer routed to it, and its GPUs are released.
type drainImmediate struct{}

func (d *drainImmediate) Drain(inst *InstanceSimulator, cs *ClusterSimulator) {
	inst.TransitionTo(sim.InstanceStateDraining)

	if cs != nil && inst.HasSim() {
		// The drops are counted on the instance, and the cluster's books follow its counters as
		// they do after any instance event (in-flight decrement, then the drain-completion check
		// that terminates an empty draining instance and releases its GPUs).
		before := countersOf(inst)
		// The counter delta below owns the release of a dropped push leg.
		wasInInstanceEvent := cs.inInstanceEvent
		cs.inInstanceEvent = true
		inst.Abandon(cs.clock)
		cs.inInstanceEvent = wasInInstanceEvent
		cs.afterInstanceEvent(inst, before)
	}

	if inst.State != sim.InstanceStateTerminated {
		inst.TransitionTo(sim.InstanceStateTerminated)
		if cs != nil {
			cs.releaseInstanceGPUs(inst)
		}
	}
	if cs != nil {
		// A p2p decode that is loading its prompt from this pod has nothing to load (pd_drain.go).
		cs.dropP2PHandoffsFrom(inst)
	}
}

// drainWait stops routing new requests to the instance and waits for in-flight
// requests to complete before transitioning to Terminated. A P/D pod also waits for every
// handoff open to or from it, and a draining decode pod takes the handoffs routed to it
// (pd_drain.go, #2826 H3a).
type drainWait struct{}

func (d *drainWait) Drain(inst *InstanceSimulator, cs *ClusterSimulator) {
	inst.TransitionTo(sim.InstanceStateDraining)
	// The gateway removes the endpoint when it observes the transition.
	if cs != nil {
		cs.watchDrain(inst)
	}

	// I3: If the instance is already idle (no queued or running requests, and for a P/D pod
	// nothing in flight and no handoff open), transition immediately to Terminated and release
	// GPUs. Otherwise the drain completion check in the main event loop (afterInstanceEvent,
	// T042 marker, and checkDrains for a P/D pod) handles the transition when work finishes.
	// This ensures GPUs are always released (INV-4 conservation).
	if cs != nil && inst.HasSim() && cs.drainDone(inst) {
		cs.finishDrain(inst)
	}
}

// drainRedirect stops routing new requests and re-injects the queued requests that have not
// started (never scheduled, or preempted before their first token) as new ClusterArrivalEvents,
// in queue order, so they can be routed elsewhere, then waits for the rest as drainWait does. On a P/D pod, the sub-requests of a disaggregated
// request are not re-routed: the router placed the pair, and they finish as their handoff
// does (pd_drain.go, #2826 H3a).
type drainRedirect struct{}

func (d *drainRedirect) Drain(inst *InstanceSimulator, cs *ClusterSimulator) {
	inst.TransitionTo(sim.InstanceStateDraining)
	cs.watchDrain(inst)
	// The instance remains alive while processing in-flight and late-arriving requests.
	// Cleanup happens via the T042 drain-completion check in the main event loop
	// (cluster.go), which transitions the instance to Terminated.

	// Extract queued requests from the instance WaitQ and re-inject into the cluster.
	// Simulation simplification: re-injected at current clock (cs.clock), not original ArrivalTime.
	// The request's ArrivalTime field is preserved, so E2E latency correctly accounts for the
	// full wait time including the pre-drain queue time. INV-5 (arrival ≤ enqueue ≤ schedule ≤
	// completion) is preserved because the new ClusterArrivalEvent fires at cs.clock ≥ ArrivalTime.
	queued := inst.DrainWaitQueue(func(req *sim.Request) bool { return cs.parentOf(req) != nil })

	// C1 (INV-1 conservation): Decrement inFlightRequests for re-injected requests.
	// These requests are leaving this instance and will get fresh inFlight counts
	// when re-routed through the cluster pipeline.
	instID := string(inst.ID())
	if len(queued) > 0 {
		cs.inFlightRequests[instID] -= len(queued)
		if cs.inFlightRequests[instID] < 0 {
			cs.inFlightRequests[instID] = 0
		}
	}

	// I10 (intentional): Re-injected requests go through admission again.
	// This is deliberate — re-validates capacity after the drain event rather than
	// assuming the cluster can absorb the redirected load.
	for _, req := range queued {
		// The drain took the request's per-request records off the source (DrainWaiting), so
		// aggregateMetrics() sees each once; the destination records them when it serves it.
		req.Redirected = true
		cs.pushArrival(req, cs.clock, cs.instanceSender(inst))
	}

	// I5 (known edge case): Arrival events already in the instance event queue for
	// previously-routed requests may still enqueue into this draining instance. The
	// drain completion check in the main event loop will eventually transition the
	// instance to Terminated once those requests complete.

	// Then as WAIT: an instance left with nothing to finish terminates now.
	if inst.HasSim() && cs.drainDone(inst) {
		cs.finishDrain(inst)
	}
}

// ─── Helper: releaseInstanceGPUs ────────────────────────────────────────────

// releaseInstanceGPUs releases the GPU allocations for a terminated instance, and a P/D pod's rank,
// and places the pods waiting for the room either freed, in arrival order, at the same instant
// (#741, #3100). Logs at debug level if the GPU release fails (the instance was never placed,
// as for one still in Scheduling state).
func (cs *ClusterSimulator) releaseInstanceGPUs(inst *InstanceSimulator) {
	if cs.placement == nil {
		return
	}
	freedGPUs := true
	if err := cs.placement.ReleaseInstance(inst.ID()); err != nil {
		// Instance may never have been placed (still in Scheduling state) — not a bug.
		// Log at debug level so placement bugs surface during investigation.
		logrus.Debugf("[cluster] releaseInstanceGPUs %s: %v", inst.ID(), err)
		freedGPUs = false
	}
	// A P/D pod frees its pool's rank too (#2826 H3b).
	freedRank := cs.releasePDRank(inst)
	// Freed GPUs or a freed rank may let a waiting pod fit: retry the queue once for both. On a
	// pool without P/D roles the GPUs are the only room, and no node event follows a release.
	if freedGPUs || freedRank {
		cs.placePending()
	}
}

// weightLoadDelay is the time, in ticks, to read inst's resident weights from the configured
// weight source (#1215), 0 when none is configured. A weight source the build site cannot price
// for the instance's chip was refused at startup, so an error here is a bug and panics (R1).
func (cs *ClusterSimulator) weightLoadDelay(inst *InstanceSimulator) int64 {
	tier := cs.config.InstanceLifecycle.WeightSource
	if tier == "" {
		return 0
	}
	if cs.config.WeightLoadTime == nil {
		panic(fmt.Sprintf("ClusterSimulator: instance %s: weight_source %q is set, but the host supplies no WeightLoadTime", inst.ID(), tier))
	}
	d, err := cs.config.WeightLoadTime(inst.GPU(), tier, inst.TPDegree)
	if err != nil {
		panic(fmt.Sprintf("ClusterSimulator: instance %s: %v", inst.ID(), err))
	}
	return int64((d + time.Microsecond - 1) / time.Microsecond)
}
