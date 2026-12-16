// direct_actuator.go implements DirectActuator — applies scale decisions directly
// to the cluster by calling PlacementManager for scale-up and transitioning instances
// to Draining for scale-down (WaitDrain semantics).
package cluster

import (
	"errors"
	"fmt"
	"sort"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/trace"
	"github.com/sirupsen/logrus"
)

// DirectActuator applies scale decisions to the cluster. Scale-up calls
// PlacementManager.PlaceInstance(). Scale-down transitions the oldest active
// instance for the target model+variant to Draining. Must not block.
type DirectActuator struct {
	cluster     *ClusterSimulator
	nextInstSeq int // monotonic counter for generating unique instance IDs
	// drainPolicy is how scale-down drains an instance (InstanceLifecycleConfig.DrainPolicy),
	// resolved once at construction; WAIT when the config states none (#910).
	drainPolicy DrainPolicy
	// refusalsLogged is the refusals (model and reason) already logged: an autoscaler repeats a
	// refused decision every tick, and the actuator logs it once (Apply still returns it).
	refusalsLogged map[string]bool
	// counted is set for a control loop's actuator (#2826 H2, newCountActuator): a decision's
	// delta is against a replica count that already holds the role's Pending pods, so every pod
	// a scale-up adds is queued when it cannot be placed (no repeat of a decision to discount)
	// and reserves the pod's whole layout (GPUFootprint); a scale-down may name its P/D role and
	// removes pods in a ReplicaSet's order (scaleDownCounted), with no minimum but the count. The
	// loop pool records what a counted actuator applied, so it records nothing itself.
	counted bool
}

// NewDirectActuator constructs a DirectActuator. Panics if cluster is nil.
func NewDirectActuator(cluster *ClusterSimulator) *DirectActuator {
	if cluster == nil {
		panic("NewDirectActuator: cluster must not be nil")
	}
	name := DrainPolicyName(cluster.config.InstanceLifecycle.DrainPolicy)
	if name == "" {
		name = DrainPolicyWait
	}
	return &DirectActuator{cluster: cluster, drainPolicy: NewDrainPolicy(name)}
}

// newCountActuator is the actuator of a pool the control loops scale (#2826 H2): the same
// placement, pending queue and drain as the built-in autoscaler's, driven by deltas against a
// replica count (DirectActuator.counted).
func newCountActuator(cluster *ClusterSimulator) *DirectActuator {
	a := NewDirectActuator(cluster)
	a.counted = true
	return a
}

// Apply processes scale decisions. For Delta > 0, places new instances.
// For Delta < 0, drains existing instances. Returns an error if any sub-operation
// fails; partial success is possible (some decisions applied, others failed).
// Individual failures are always logged (R1, INV-A2).
func (a *DirectActuator) Apply(decisions []ScaleDecision) error {
	var errs, refused []error
	for _, d := range decisions {
		before := a.modelReplicas(d.ModelID)
		if d.Role != 0 && (!a.pdDeployment() || (d.Delta < 0 && !a.counted)) {
			why := fmt.Errorf("names pool role %v: a role is read only by a scale-up "+
				"of a prefill/decode deployment (per-role scale-down is inference-sim#2969)", d.Role)
			if a.counted {
				why = fmt.Errorf("names pool role %v, and the deployment has no prefill/decode pools", d.Role)
			}
			refused = append(refused, a.refuse(d, why))
			continue
		}
		if d.Delta > 0 && a.pdDeployment() {
			if reason := a.pdScaleUpRefusal(d); reason != nil {
				// A refused decision changes nothing, so it is not recorded as applied (#743).
				refused = append(refused, a.refuse(d, reason))
				continue
			}
			if err := a.scaleUpPD(d); err != nil {
				errs = append(errs, err)
			}
		} else if d.Delta > 0 {
			if err := a.scaleUp(d); err != nil {
				errs = append(errs, err)
			}
		} else if d.Delta < 0 {
			if err := a.scaleDown(d); err != nil {
				errs = append(errs, err)
			}
		}
		a.recordScale(d, before)
	}
	if len(errs) > 0 {
		return fmt.Errorf("actuator: %d operation(s) failed; first: %w", len(errs), errs[0])
	}
	if len(refused) > 0 {
		return fmt.Errorf("actuator: %d decision(s) refused; first: %w", len(refused), refused[0])
	}
	return nil
}

// ErrDecisionRefused is wrapped by the error Apply returns when every failing decision was refused
// before anything was applied (the actuator has logged each refusal once already).
var ErrDecisionRefused = errors.New("scale decision refused")

// modelReplicas counts the model's instances that are serving or coming up: not draining or terminated.
func (a *DirectActuator) modelReplicas(model string) int {
	n := 0
	for _, inst := range a.cluster.instances {
		if inst.Model == model && inst.State != sim.InstanceStateDraining && inst.State != sim.InstanceStateTerminated {
			n++
		}
	}
	return n
}

// recordScale writes the decision, as applied, to the decision trace (level decisions) (#743).
func (a *DirectActuator) recordScale(d ScaleDecision, before int) {
	if a.cluster.trace == nil || d.Delta == 0 || a.counted {
		return
	}
	trigger := "required_capacity"
	if d.Delta < 0 {
		trigger = "spare_capacity"
	}
	a.cluster.trace.RecordModelScale(trace.ModelScaleRecord{Clock: a.cluster.clock, ModelID: d.ModelID,
		GPUType: d.Variant.GPUType, TPDegree: d.Variant.TPDegree, Delta: d.Delta, OldReplicas: before,
		NewReplicas: a.modelReplicas(d.ModelID), Trigger: trigger, Utilization: d.Utilization,
		RequiredCapacity: d.RequiredCapacity, SpareCapacity: d.SpareCapacity})
}

// scaleUp places new instance(s) for the given decision. Returns error if any placement fails.
func (a *DirectActuator) scaleUp(d ScaleDecision) error {
	if a.cluster.placement == nil {
		err := fmt.Errorf("scale-up for model %q: PlacementManager not available (INV-A2)", d.ModelID)
		logrus.Errorf("[actuator] %v", err)
		return err
	}

	// A counted pod reserves its whole parallel layout, as a startup pod does; the built-in
	// autoscaler's reserves its tensor-parallel degree.
	gpus := d.Variant.TPDegree
	if a.counted {
		gpus = a.cluster.config.resolveConfigForRole(PoolRole(0)).GPUFootprint()
	}
	var lastErr error
	for i := 0; i < d.Delta; i++ {
		// The sequence number is committed only once the placement succeeds, so a refused
		// placement leaves no gap in the autoscale-<model>-NNNNNN IDs.
		id := InstanceID(fmt.Sprintf("autoscale-%s-%06d", d.ModelID, a.nextInstSeq+1))

		// Reserve GPU slots. GPUType comes from the scale decision (variant-authoritative).
		nodeID, gpuIDs, matchedGPU, err := a.cluster.placement.PlaceInstance(
			id, d.ModelID, d.Variant.GPUType, gpus,
		)
		if err != nil {
			if errors.Is(err, ErrNoCapacity) {
				// No Ready node has room: the replica waits in the pending queue (#741), and is
				// placed, in arrival order, when a node becomes Ready or a terminated pod's release
				// frees room (#3100). It is not dropped.
				// The queued replica keeps this number for when it is placed; a repeat of a decision
				// the model already has enough placements waiting for queues nothing and uses none.
				if a.queuePending(id, d, gpus, err) {
					a.nextInstSeq++
				}
				continue
			}
			logrus.Errorf("[actuator] scale-up for model %q variant %v: PlaceInstance failed: %v (INV-A2)", d.ModelID, d.Variant, err)
			lastErr = err
			continue
		}
		a.nextInstSeq++

		// Build simCfg: start from the cluster default, then apply the pool-authoritative GPU
		// type (SC-004, mirrors NewClusterSimulator startup path).
		// A deployment without prefill/decode pools: every pod takes the global configuration
		// (a P/D scale-up is scaleUpPD's).
		simCfg := a.cluster.config.resolveConfigForRole(PoolRole(0))
		simCfg.GPU = matchedGPU

		// Record the instance's node span (mirrors the startup + deferred paths).
		a.cluster.recordNodeSpan(gpuIDs)

		// #1529: cost = distinct-nodes-spanned × pool cost_per_hour (mirrors startup +
		// deferred paths). Single-node instances are unchanged (1×).
		instCost := a.cluster.placement.PlacedInstanceCostPerHour(gpuIDs)

		// Construct, register, and activate the instance; the gateway sees its pod when it
		// becomes ready.
		a.cluster.addLiveInstance(id, d.ModelID, simCfg, nodeID, gpuIDs, d.Variant.TPDegree, instCost)

		logrus.Infof("[actuator] scale-up: placed instance %s for model %q on node %s (gpu=%s, tp=%d)",
			id, d.ModelID, nodeID, matchedGPU, d.Variant.TPDegree)
	}
	return lastErr
}

// queuePending queues one replica of d in the placement manager's pending queue, unless the queue
// already holds as many placements for the same model and variant as d's remaining demand asks
// for. It reports whether it queued one.
func (a *DirectActuator) queuePending(id InstanceID, d ScaleDecision, gpus int, cause error) bool {
	waiting := 0
	for _, p := range a.cluster.placement.Pending() {
		if p.ModelID == d.ModelID && p.Variant == d.Variant {
			waiting++
		}
	}
	if waiting >= d.Delta && !a.counted {
		logrus.Debugf("[actuator] scale-up for model %q variant %v: %d placement(s) already pending", d.ModelID, d.Variant, waiting)
		return false
	}
	simCfg := a.cluster.config.resolveConfigForRole(PoolRole(0))
	a.cluster.placement.AddPendingAt(id, d.ModelID, d.Variant.GPUType, d.Variant.TPDegree, gpus, simCfg, a.cluster.clock)
	logrus.Infof("[actuator] scale-up for model %q variant %v: %v; queued as pending placement %s", d.ModelID, d.Variant, cause, id)
	// The cluster autoscaler hears of the new placement at once (#740).
	a.cluster.runClusterAutoscaler()
	return true
}

// scaleDown removes instance(s) for the given decision: a Pending pod of the model first, newest
// first, as a ReplicaSet deletes an unscheduled pod before a running one, then the oldest Active
// replica, drained. Returns error if any iteration finds no active instance to drain. Were a ready
// pod drained while one waited, its release would place the waiting pod at once (#3100), and the
// model would trade a warm replica for a cold one without shrinking.
//
// The decision was computed from the cluster as it stood at its tick; with an HPA scrape delay
// it is applied later, after other decisions computed from the same view may have drained
// replicas already. So the actuator applies the minimum again, on the replicas still routable
// now: it drains none that would leave the model below the analyzer's MinReplicas, and logs
// each removal it declines (#2015).
func (a *DirectActuator) scaleDown(d ScaleDecision) error {
	minReplicas := effectiveAnalyzerConfig(a.cluster.config.AutoscalerAnalyzerConfig).MinReplicas
	// On a P/D pool, a Pending pod is removed before a placed one, as a ReplicaSet deletes an
	// unscheduled pod first; otherwise the drained pod's rank would start a Pending one at once
	// and the pool would not shrink (#2826 H3b; the rest of the order is #2969).
	pdRole := PoolRole(0)
	if a.pdDeployment() && a.cluster.placement != nil {
		pdRole, _ = a.decisionRole(d)
	}
	if a.counted {
		return a.scaleDownCounted(d, pdRole)
	}
	var lastErr error
	for i := 0; i < -d.Delta; i++ {
		if pdRole != 0 && a.cluster.placement.cancelNewestPendingPD(d.ModelID, pdRole) {
			logrus.Infof("[actuator] scale-down for model %q: cancelled a Pending %s pod", d.ModelID, pdRoleName(pdRole))
			continue
		}
		if pdRole == 0 && a.cancelNewestPendingOf(d) {
			logrus.Infof("[actuator] scale-down for model %q variant %v: cancelled a Pending pod", d.ModelID, d.Variant)
			continue
		}
		if n := a.routableReplicas(d.ModelID); n <= minReplicas {
			logrus.Warnf("[actuator] scale-down for model %q: %d of %d removals not applied; %d routable replica(s) "+
				"remain and the minimum is %d (the decision predates earlier removals)", d.ModelID, -d.Delta-i, -d.Delta, n, minReplicas)
			break
		}
		inst := a.findOldestActive(d.ModelID, d.Variant)
		if inst == nil {
			err := fmt.Errorf("scale-down for model %q variant %v: no active instance found", d.ModelID, d.Variant)
			logrus.Warnf("[actuator] %v", err)
			lastErr = err
			continue // keep trying remaining iterations (next iteration may find different variant match)
		}
		a.drainPolicy.Drain(inst, a.cluster)
		logrus.Infof("[actuator] scale-down: draining instance %s for model %q (%T)", inst.ID(), d.ModelID, a.drainPolicy)
	}
	return lastErr
}

// cancelNewestPendingOf removes the newest Pending pod of d's model that d's variant names, or that
// names no GPU type (a startup pod deferred for room, which takes any pool), and has no P/D role,
// reporting whether there was one.
func (a *DirectActuator) cancelNewestPendingOf(d ScaleDecision) bool {
	cs := a.cluster
	if cs.placement == nil {
		return false
	}
	return cs.placement.cancelNewestPending(func(p pendingInstance) bool {
		return p.model == d.ModelID && cs.pendingRole(p) == 0 &&
			(p.gpuType == "" || p.gpuType == d.Variant.GPUType && p.tpDegree == d.Variant.TPDegree)
	})
}

// routableReplicas counts the model's instances the router can send requests to now.
func (a *DirectActuator) routableReplicas(model string) int {
	n := 0
	for _, inst := range a.cluster.instances {
		if inst.Model == model && inst.IsRoutable() {
			n++
		}
	}
	return n
}

// findOldestActive returns the first (oldest) active instance for the given model+variant.
// Candidates are sorted by sequence number embedded in the ID for determinism (R2).
func (a *DirectActuator) findOldestActive(model string, variant VariantSpec) *InstanceSimulator {
	var candidates []*InstanceSimulator
	for _, inst := range a.cluster.instances {
		if inst.Model != model {
			continue
		}
		if inst.State != sim.InstanceStateActive {
			continue
		}
		gpuType := inst.GPU()
		tp := inst.TPDegree
		if tp < 1 {
			tp = 1
		}
		if gpuType == variant.GPUType && tp == variant.TPDegree {
			candidates = append(candidates, inst)
		}
	}

	if len(candidates) == 0 {
		return nil
	}

	// Sort by ID for determinism (R2). Zero-padded sequence numbers (%06d) ensure
	// lexicographic order matches creation order.
	sort.Slice(candidates, func(i, j int) bool {
		return string(candidates[i].ID()) < string(candidates[j].ID())
	})
	return candidates[0]
}

// scaleDownCounted removes -d.Delta pods of role's pool (role 0: every pod of the model) in a
// ReplicaSet's order (#2826 H3): Pending pods first, then pods not yet ready (Scheduling,
// Loading), then ready ones (WarmingUp, which already serves, and Active), each newest first in
// creation order (creationLess). A Pending pod is cancelled and one that has not loaded is
// terminated at once, since neither holds a request; a ready pod is drained through the drain
// policy. A Pending startup pod
// of a P/D pool is queued with no role, so a pod's role is its queued role or, for none, its
// pool membership.
func (a *DirectActuator) scaleDownCounted(d ScaleDecision, role PoolRole) error {
	cs := a.cluster
	for i := 0; i < -d.Delta; i++ {
		if cs.placement != nil && cs.placement.cancelNewestPending(func(p pendingInstance) bool {
			return p.model == d.ModelID && cs.pendingRole(p) == role
		}) {
			logrus.Infof("[actuator] scale-down for model %q: cancelled a Pending %s pod", d.ModelID, LoopRoleName(role))
			continue
		}
		var next *InstanceSimulator
		rank := func(inst *InstanceSimulator) int {
			if inst.State == sim.InstanceStateScheduling || inst.State == sim.InstanceStateLoading {
				return 0
			}
			return 1
		}
		for _, inst := range cs.instances {
			if inst.Model != d.ModelID || inst.State == sim.InstanceStateDraining || inst.State == sim.InstanceStateTerminated ||
				cs.poolMembership[string(inst.ID())] != role {
				continue
			}
			if next == nil || rank(inst) < rank(next) || rank(inst) == rank(next) && creationLess(podName(next.ID()), podName(inst.ID())) {
				next = inst
			}
		}
		if next == nil {
			return fmt.Errorf("scale-down for model %q %s: %d of %d pods could not be removed; the role has none left", d.ModelID, LoopRoleName(role), -d.Delta-i, -d.Delta)
		}
		switch next.State {
		case sim.InstanceStateScheduling, sim.InstanceStateLoading:
			next.TransitionTo(sim.InstanceStateTerminated)
			cs.releaseInstanceGPUs(next)
			logrus.Infof("[actuator] scale-down: removed %s pod %s for model %q before it loaded", LoopRoleName(role), next.ID(), d.ModelID)
		default:
			a.drainPolicy.Drain(next, cs)
			logrus.Infof("[actuator] scale-down: draining instance %s for model %q (%T)", next.ID(), d.ModelID, a.drainPolicy)
		}
	}
	return nil
}

// pdDeployment reports whether the deployment has prefill or decode pools, whose scale-ups place
// a pod on a free rank of its pool (scaleUpPD).
func (a *DirectActuator) pdDeployment() bool {
	return a.cluster.config.PrefillInstances > 0 || a.cluster.config.DecodeInstances > 0
}

// scaleUpPD adds d.Delta pods to a prefill or decode pool (#2826 H3b), as a Kubernetes
// Deployment of that role would: each pod is built from its pool's configuration, labelled with
// its role, and placed on the lowest free rank of its pool and on free GPUs. A pod that finds no
// free rank (the pool holds DeploymentConfig.PDPoolCapacity pods) or no free GPUs waits in the
// pending queue (#741), and is placed, in arrival order, when both free.
func (a *DirectActuator) scaleUpPD(d ScaleDecision) error {
	cs := a.cluster
	role, _ := a.decisionRole(d) // pdScaleUpRefusal has resolved it
	t := cs.pdRankTable()
	simCfg := cs.config.resolveConfigForRole(role)
	tp := max(simCfg.TP, 1)
	gpus := simCfg.GPUFootprint()
	var lastErr error
	for i := 0; i < d.Delta; i++ {
		name := InstanceID(fmt.Sprintf("autoscale-%s-%06d", d.ModelID, a.nextInstSeq+1))
		rank, free := t.freeRank(role)
		if !free {
			cause := fmt.Errorf("the %s pool holds %d pods, its capacity", pdRoleName(role), t.capacity[role])
			if a.queuePendingPD(name, role, d, tp, gpus, simCfg, cause) {
				a.nextInstSeq++
			}
			continue
		}
		id := PDRankID(string(name), role, rank)
		nodeID, gpuIDs, matchedGPU, err := cs.placement.PlaceInstance(id, d.ModelID, d.Variant.GPUType, gpus)
		if err != nil {
			if errors.Is(err, ErrNoCapacity) {
				if a.queuePendingPD(name, role, d, tp, gpus, simCfg, err) {
					a.nextInstSeq++
				}
				continue
			}
			logrus.Errorf("[actuator] scale-up for model %q %s pool: PlaceInstance failed: %v (INV-A2)", d.ModelID, pdRoleName(role), err)
			lastErr = err
			continue
		}
		a.nextInstSeq++
		t.take(role, rank, id)
		podCfg := simCfg
		podCfg.GPU = matchedGPU
		cs.recordNodeSpan(gpuIDs)
		cs.addLivePDInstance(id, role, d.ModelID, podCfg, nodeID, gpuIDs, tp, cs.placement.PlacedInstanceCostPerHour(gpuIDs))
		logrus.Infof("[actuator] scale-up: placed %s pod %s for model %q on %s rank %d, node %s (gpu=%s, tp=%d)",
			pdRoleName(role), id, d.ModelID, pdRoleName(role), rank, nodeID, matchedGPU, tp)
	}
	return lastErr
}

// refuse logs a refused decision, once per model and reason, and returns the refusal.
func (a *DirectActuator) refuse(d ScaleDecision, reason error) error {
	err := fmt.Errorf("%w: model %q (delta %d): %w", ErrDecisionRefused, d.ModelID, d.Delta, reason)
	key := d.ModelID + "\x00" + reason.Error()
	if !a.refusalsLogged[key] {
		if a.refusalsLogged == nil {
			a.refusalsLogged = map[string]bool{}
		}
		a.refusalsLogged[key] = true
		logrus.Warnf("[actuator] %v", err)
	}
	return err
}

// pdScaleUpRefusal is why a scale-up of a P/D deployment cannot be applied, or nil. (A deployment
// of data-parallel lockstep replicas never gets here: BuildClusterSimulator refuses it with an
// autoscaler, dp_replica.go.)
func (a *DirectActuator) pdScaleUpRefusal(d ScaleDecision) error {
	if a.cluster.placement == nil {
		return errors.New("PlacementManager not available (INV-A2)")
	}
	if a.cluster.config.PDPush {
		return errors.New("a push-model (SGLang) P/D pool cannot be scaled up yet")
	}
	_, err := a.decisionRole(d)
	return err
}

// decisionRole is the P/D pool a scale-up decision adds pods to: its Role, or for a decision that
// names none, the one prefill or decode pool whose pods of the model have the decision's variant.
func (a *DirectActuator) decisionRole(d ScaleDecision) (PoolRole, error) {
	if d.Role != 0 {
		if d.Role != PoolRolePrefill && d.Role != PoolRoleDecode {
			return 0, fmt.Errorf("decision for model %q names pool role %v; only a prefill or decode pool is scaled", d.ModelID, d.Role)
		}
		return d.Role, nil
	}
	// The pools' configured shapes, not their live pods, so a pool with no pod left (scaled to
	// zero, or drained to the model's minimum) is still found. A pod's GPU type is its node pool's,
	// which the configuration does not state, so the tensor-parallel degree decides.
	var roles []PoolRole
	for _, role := range []PoolRole{PoolRolePrefill, PoolRoleDecode} {
		if max(a.cluster.config.resolveConfigForRole(role).TP, 1) == d.Variant.TPDegree {
			roles = append(roles, role)
		}
	}
	if len(roles) != 1 {
		return 0, fmt.Errorf("decision for model %q variant %v names no pool role, and %d of the prefill and decode pools "+
			"are configured with its tensor-parallel degree: the decision must name the pool it scales", d.ModelID, d.Variant, len(roles))
	}
	return roles[0], nil
}

// queuePendingPD is queuePending for a pod of role's pool: it queues one, under its name, unless
// the queue already holds as many pods of the model's pool as d asks for. It reports whether it
// queued one.
func (a *DirectActuator) queuePendingPD(name InstanceID, role PoolRole, d ScaleDecision, tp, gpus int, simCfg sim.InstanceConfig, cause error) bool {
	waiting := 0
	for _, p := range a.cluster.placement.Pending() {
		if p.ModelID == d.ModelID && p.Role == role {
			waiting++
		}
	}
	if waiting >= d.Delta && !a.counted {
		logrus.Debugf("[actuator] scale-up for model %q %s pool: %d pod(s) already pending", d.ModelID, pdRoleName(role), waiting)
		return false
	}
	a.cluster.placement.addPendingPD(name, role, d.ModelID, d.Variant.GPUType, tp, gpus, simCfg, a.cluster.clock)
	logrus.Infof("[actuator] scale-up for model %q %s pool: %v; %s left Pending", d.ModelID, pdRoleName(role), cause, name)
	// The cluster autoscaler hears of the new placement at once (#740).
	a.cluster.runClusterAutoscaler()
	return true
}
