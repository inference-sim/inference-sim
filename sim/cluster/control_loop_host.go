package cluster

// The control-loop host's cluster side (inference-sim/inference-sim#2826, hole H2). A control
// loop is a plugin of the seam control_loops, hosted by the plugin host (plugin_host.go) on the
// simulated clock; this file is what the cluster does for it, in the cluster's own terms, so
// sim/cluster does not import the control-loop contract (whose initializer declares its seam,
// which stock blis must not). The contract's side, which turns a PoolSnapshot into the
// contract's View and its Decision into ReplicaCounts, is sim/cluster/controlloophost.
//
// The rules:
//
//   - Event order (DEV-2). A loop's wake runs in the scaling-tick class (8), and the replica
//     counts it returns apply in the scale-actuation class (9) of the same instant, each loop
//     with its own sender after the built-in autoscaler's, in the order the deployment lists
//     the loops. So a loop sees every request-path change of its instant, as the built-in
//     autoscaler does, and its counts apply after every wake of the instant.
//   - Liveness. A loop holds no work the run waits on, so its wakes never hold a run open (the
//     plugin host's daemon wakes). In a request-bounded run (no horizon), once no arrival is
//     pending and no request that arrived is without its fate, the loop is not woken again
//     (HostedPlugin.Retire): nothing it does could reach a request, and a loop that kept
//     adding pods would keep the run alive. A wake past the horizon is not scheduled.
//   - The view. A loop sees the whole pool, every role, from published values only (DEV-1,
//     DEV-4): each pod's stable ID and state, what its engine last published, the gateway's
//     request counter and the router's flow-control queue length.
//   - Actions. A count is the role's Pending, Loading and Ready pods (Draining pods do not
//     count). It is applied through the built-in autoscaler's actuator (direct_actuator.go,
//     newCountActuator), so a pod is placed, left Pending, loaded and drained as one the
//     built-in autoscaler adds or removes, reserving its whole layout. A scale-down removes
//     pods in a ReplicaSet's order: Pending, then pods not yet ready, then ready ones, each
//     newest first. A count above what the nodes hold leaves the extra pods Pending; the
//     same count again creates and removes nothing. The decision trace records each change as
//     it happened; a count the actuator cannot reach ends the run naming the loop.
//   - Scale from zero. On a pool a loop scales, the hold (#908) still holds requests while the
//     pool has no routable pod, but starts no pod (scale_from_zero.go).
//   - Start-up refusals, naming the loop: a pool the built-in model autoscaler also scales; a
//     deployment the view cannot show or the actuator cannot scale (data-parallel replicas,
//     encode pools, prefill-decode (shared) pods, push-model P/D pools, no node pools,
//     node pools of more than one GPU type); a role the pool does not have; a role controlled
//     twice.
//   - Run-time refusals, ending the run with an error naming the loop: a count for a role the
//     loop does not control, a negative count, and two counts for one role in one wake.

import (
	"fmt"
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/trace"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// ControlLoopSeamName is the control-loop seam's name (controlloop.SeamName, held equal by
// controlloophost's tests).
const ControlLoopSeamName = "control_loops"

// ControlLoopSeam is the control-loop seam as the plugin host hosts it: wakes in the
// scaling-tick class, through the call Wake, with senders after the built-in autoscaler's.
func ControlLoopSeam() PluginSeam {
	return PluginSeam{Name: ControlLoopSeamName, WakeClass: 8, WakeCall: "Wake", Senders: SendersAfterAutoscaler}
}

// scaleActuationClass is the cluster event class of a scale actuation (ScaleActuationEvent).
const scaleActuationClass = 9

// The role names a control loop uses (the contract's, the llm-d.ai/role values).
const (
	loopRoleColocated = "prefill-decode"
	loopRolePrefill   = "prefill"
	loopRoleDecode    = "decode"
)

// LoopRoleName is the name a control loop gives role: prefill-decode for the pods of a
// deployment without P/D pools (role 0), prefill or decode; "" for any other role.
func LoopRoleName(role PoolRole) string {
	switch role {
	case 0:
		return loopRoleColocated
	case PoolRolePrefill:
		return loopRolePrefill
	case PoolRoleDecode:
		return loopRoleDecode
	}
	return ""
}

// LoopRole is the role a control loop's role name names, and whether it names one.
func LoopRole(name string) (PoolRole, bool) {
	switch name {
	case loopRoleColocated:
		return 0, true
	case loopRolePrefill:
		return PoolRolePrefill, true
	case loopRoleDecode:
		return PoolRoleDecode, true
	}
	return 0, false
}

// PodState is a pod's state as a control loop sees it.
type PodState int

const (
	// PodPending: the pod waits for a node (the pending queue, #741).
	PodPending PodState = iota
	// PodLoading: placed, loading its model (an instance in Scheduling or Loading).
	PodLoading
	// PodReady: routable (Active, or WarmingUp, which already serves requests).
	PodReady
	// PodDraining: on its way out.
	PodDraining
)

// LoopPod is one pod of a pool role, as a loop sees it.
type LoopPod struct {
	// ID is the pod's stable ID: its name, kept from Pending to its removal (a P/D pod keeps its
	// name, not the ID its rank gives it, PDRankID), never reused.
	ID    string
	State PodState
	// Metrics is what the pod's engine published last, as a scrape at the wake reads it
	// (InstanceSimulator.EngineMetricsAt), for a pod that serves (Ready or Draining); nil
	// otherwise.
	Metrics *sim.EngineMetrics
}

// LoopRolePods are one role's pods, oldest first (in the order they were created).
type LoopRolePods struct {
	Role PoolRole
	Pods []LoopPod
}

// PoolSnapshot is the pool as a loop sees it at a wake: published values only.
type PoolSnapshot struct {
	// Name is the pool's name: the deployment's.
	Name string
	// At is the wake's instant; the gateway's and router's values are published at it.
	At int64
	// Roles are the pool's roles in the order the pool was declared with (ControlLoopSpec.Roles).
	Roles []LoopRolePods
	// Arrivals is the gateway's count of requests that arrived for the pool: cumulative for the
	// run, each request once (a drain redirect is not counted again).
	Arrivals int64
	// FlowControlQueued is the number of the pool's requests the router's flow control holds
	// queued (GatewayQueueDepth).
	FlowControlQueued int
}

// ReplicaCount is a loop's action in the cluster's terms: the replica count of one role of the
// pool.
type ReplicaCount struct {
	Role     PoolRole
	Replicas int
}

// ControlLoopSpec is what the cluster hosts a loop for.
type ControlLoopSpec struct {
	// Pool is the pool's name: the deployment's.
	Pool string
	// Roles are every role of the pool, which the loop sees; the same for every loop.
	Roles []PoolRole
	// Controls are the roles the loop sets the counts of.
	Controls []PoolRole
}

// ControlLoopWake is a control loop's wake in the cluster's terms: at now, with the pool as it
// stands, it calls the loop (through hp.Call) and returns the counts it set, in the order
// returned. An error ends the run naming the loop.
type ControlLoopWake[I Hostable[R], R any] func(hp *HostedPlugin[I, R], now int64, pool PoolSnapshot) ([]ReplicaCount, error)

// loopPool is the one pool of the deployment that control loops scale; nil when none does.
type loopPool struct {
	cs    *ClusterSimulator
	name  string
	roles []PoolRole
	// owner is the loop that controls each role.
	owner map[PoolRole]plugin.InstanceID
	// act applies every loop's counts: one actuator, so the pods it names are numbered once.
	act     *DirectActuator
	gpuType string
	// seq numbers each pod in the order the pool's loops first saw it, which is its creation
	// order (creationKey): a role's pods are listed by it.
	seq  map[string]int
	next int
}

// HostControlLoop hosts in, a control loop built through the control-loop seam's registry, on
// cs, with wake running its wakes. It refuses, naming the loop, what the package's start-up
// rules refuse. It must be called before Run.
func HostControlLoop[I Hostable[R], R any](cs *ClusterSimulator, in *plugin.Instance[I, R], spec ControlLoopSpec, wake ControlLoopWake[I, R]) (*HostedPlugin[I, R], error) {
	if in == nil || wake == nil {
		return nil, fmt.Errorf("HostControlLoop: a control loop needs an instance and a wake")
	}
	id := in.ID()
	p, err := cs.controlPool(spec)
	if err != nil {
		return nil, fmt.Errorf("control loop %s: %w", id, err)
	}
	if len(spec.Controls) == 0 {
		return nil, fmt.Errorf("control loop %s controls no role of pool %q", id, spec.Pool)
	}
	for _, r := range spec.Controls {
		if !slices.Contains(p.roles, r) {
			return nil, fmt.Errorf("control loop %s controls role %q of pool %q, which has roles %s", id, LoopRoleName(r), p.name, roleNames(p.roles))
		}
		if o, ok := p.owner[r]; ok {
			return nil, fmt.Errorf("control loops %s and %s both control role %q of pool %q; one loop controls each role", o, id, LoopRoleName(r), p.name)
		}
	}
	controls := slices.Clone(spec.Controls)
	hp, err := HostPlugin(cs, ControlLoopSeam(), in, func(hp *HostedPlugin[I, R], now int64) (bool, error) {
		return p.wake(hp.slot, now, controls, func(s PoolSnapshot) ([]ReplicaCount, error) { return wake(hp, now, s) },
			func(ev ClusterEvent) { hp.Send(ev) }, hp.Retire)
	})
	if err != nil {
		return nil, err
	}
	for _, r := range controls {
		p.owner[r] = id
	}
	cs.loops = p
	return hp, nil
}

// controlPool is the pool loops scale, set up by the first loop: it refuses a spec that differs
// from the first loop's, and a deployment loops cannot scale.
func (cs *ClusterSimulator) controlPool(spec ControlLoopSpec) (*loopPool, error) {
	if cs.hasRun {
		return nil, fmt.Errorf("the run has already started; control loops are hosted before Run")
	}
	if p := cs.loops; p != nil {
		if spec.Pool != p.name || !slices.Equal(spec.Roles, p.roles) {
			return nil, fmt.Errorf("it is hosted on pool %q with roles %s, but the loops before it on pool %q with roles %s; a deployment has one pool",
				spec.Pool, roleNames(spec.Roles), p.name, roleNames(p.roles))
		}
		return p, nil
	}
	c := cs.config
	if spec.Pool == "" {
		return nil, fmt.Errorf("its pool has no name")
	}
	pd := c.PrefillInstances > 0 || c.DecodeInstances > 0
	switch {
	case c.ModelAutoscalerIntervalUs > 0 || cs.autoscaler != nil:
		return nil, fmt.Errorf("pool %q is also scaled by the built-in model-autoscaler (the policy's autoscaler interval_us is %g); "+
			"a pool has one autoscaler: remove the autoscaler block or the control loop", spec.Pool, c.ModelAutoscalerIntervalUs)
	case c.DPLockstepRanks > 1:
		return nil, fmt.Errorf("pool %q runs data-parallel replicas of %d ranks, which a replica count does not scale (dp > 1 is out of scope, as for the built-in autoscaler)",
			spec.Pool, c.DPLockstepRanks)
	case c.EncodeInstances > 0:
		return nil, fmt.Errorf("pool %q has encode pods, which a control loop does not see or scale (E/P/D encode pools are out of scope)", spec.Pool)
	case c.SharedInstances > 0:
		return nil, fmt.Errorf("pool %q has prefill-decode pods, which serve both roles in one pod and which the contract's view cannot show", spec.Pool)
	case c.PDPush:
		return nil, fmt.Errorf("pool %q is a push-model (SGLang) P/D pool, which cannot be scaled up yet", spec.Pool)
	case cs.placement == nil:
		return nil, fmt.Errorf("the deployment has no node pools, so a pod a control loop adds has no node to wait for or be placed on; " +
			"state node_pools in the deployment's control_loops block")
	}
	var gpuTypes []string
	for _, np := range c.NodePools {
		if !slices.Contains(gpuTypes, np.GPUType) {
			gpuTypes = append(gpuTypes, np.GPUType)
		}
	}
	if len(gpuTypes) != 1 || gpuTypes[0] == "" {
		return nil, fmt.Errorf("the node pools have GPU types %q; a replica count does not say which a new pod takes, so a scaled pool's node pools have one", gpuTypes)
	}
	want := []PoolRole{0}
	if pd {
		want = nil
		if c.PrefillInstances > 0 {
			want = append(want, PoolRolePrefill)
		}
		if c.DecodeInstances > 0 {
			want = append(want, PoolRoleDecode)
		}
	}
	if !sameRoles(spec.Roles, want) {
		return nil, fmt.Errorf("pool %q is declared with roles %s, and the cluster's pods have roles %s", spec.Pool, roleNames(spec.Roles), roleNames(want))
	}
	return &loopPool{cs: cs, name: spec.Pool, roles: slices.Clone(spec.Roles), owner: map[PoolRole]plugin.InstanceID{},
		act: newCountActuator(cs), gpuType: gpuTypes[0], seq: map[string]int{}}, nil
}

// sameRoles reports whether a and b hold the same roles, each once.
func sameRoles(a, b []PoolRole) bool {
	if len(a) != len(b) {
		return false
	}
	for i, r := range a {
		if !slices.Contains(b, r) || slices.Index(a, r) != i {
			return false
		}
	}
	return true
}

func roleNames(roles []PoolRole) string {
	names := make([]string, len(roles))
	for i, r := range roles {
		names[i] = LoopRoleName(r)
	}
	return "[" + strings.Join(names, " ") + "]"
}

// pendingRole is the pool role of a Pending pod: the role it was queued with, or, for a startup
// pod that waits for a node (queued with none), its pool membership.
func (cs *ClusterSimulator) pendingRole(p pendingInstance) PoolRole {
	if p.role != 0 {
		return p.role
	}
	return cs.poolMembership[string(p.id)]
}

// requestWorkRemains reports whether a request is still to come or still without its fate: an
// arrival is pending, or a request that arrived (in the gateway, on an engine, in a handoff) has
// not ended.
func (cs *ClusterSimulator) requestWorkRemains() bool {
	return cs.pendingArrivals > 0 || len(cs.liveRequests) > 0
}

// wake runs one wake of the loop of slot s at now: in a request-bounded run with no request work
// left it retires the loop; otherwise it takes the snapshot, has call run the loop, checks the
// counts it returns, records the wake in the decision trace and sends the counts, in the
// scale-actuation class at now, through send.
func (p *loopPool) wake(s *pluginSlot, now int64, controls []PoolRole, call func(PoolSnapshot) ([]ReplicaCount, error), send func(ClusterEvent), retire func()) (bool, error) {
	cs := p.cs
	if cs.config.Horizon == math.MaxInt64 && !cs.requestWorkRemains() {
		logrus.Debugf("[control-loop] %s: no request is pending or in flight at %d µs; the loop is not woken again", s.id, now)
		retire()
		return false, nil
	}
	snap := p.snapshot(now)
	counts, err := call(snap)
	if err != nil {
		return false, err
	}
	seen := map[PoolRole]int{}
	for i, c := range counts {
		if !slices.Contains(controls, c.Role) {
			return false, fmt.Errorf("action %d sets role %q of pool %q, which the loop does not control; it controls %s", i, LoopRoleName(c.Role), p.name, roleNames(controls))
		}
		if c.Replicas < 0 {
			return false, fmt.Errorf("action %d sets role %q of pool %q to %d replicas; a count is not negative", i, LoopRoleName(c.Role), p.name, c.Replicas)
		}
		if j, dup := seen[c.Role]; dup {
			return false, fmt.Errorf("actions %d and %d both set role %q of pool %q; a wake sets each role at most once", j, i, LoopRoleName(c.Role), p.name)
		}
		seen[c.Role] = i
	}
	if cs.trace != nil {
		rec := trace.ControlLoopWakeRecord{Clock: now, Loop: s.id.String()}
		for _, g := range snap.Roles {
			sum := trace.ControlLoopPoolSummary{Pool: p.name, Role: LoopRoleName(g.Role)}
			for _, pod := range g.Pods {
				switch pod.State {
				case PodPending:
					sum.Pending++
				case PodLoading:
					sum.Loading++
				case PodReady:
					sum.Ready++
				case PodDraining:
					sum.Draining++
				}
			}
			rec.Pools = append(rec.Pools, sum)
		}
		for _, c := range counts {
			rec.Actions = append(rec.Actions, trace.ControlLoopActionRecord{Pool: p.name, Role: LoopRoleName(c.Role), Replicas: c.Replicas})
		}
		cs.trace.RecordControlLoopWake(rec)
	}
	if len(counts) > 0 {
		send(&loopActuationEvent{at: now, pool: p, loop: s.id, counts: slices.Clone(counts)})
	}
	return len(counts) > 0, nil
}

// loopActuationEvent applies the counts one wake of a loop returned, in the order returned, in
// the scale-actuation class of the wake's instant, sent by the loop.
type loopActuationEvent struct {
	at     int64
	pool   *loopPool
	loop   plugin.InstanceID
	counts []ReplicaCount
}

func (e *loopActuationEvent) Timestamp() int64 { return e.at }
func (e *loopActuationEvent) Priority() int    { return scaleActuationClass }

// Execute applies each count; a count it cannot apply ends the run.
func (e *loopActuationEvent) Execute(cs *ClusterSimulator) {
	for _, c := range e.counts {
		if err := e.pool.setReplicas(e.loop, c.Role, c.Replicas); err != nil {
			_ = cs.plugins.fail(err) // the event loop ends the run on it
			return
		}
	}
}

// replicas is role's count: its Pending, Loading and Ready pods.
func (p *loopPool) replicas(role PoolRole) int {
	n := 0
	for _, g := range p.snapshot(p.cs.clock).Roles {
		if g.Role != role {
			continue
		}
		for _, pod := range g.Pods {
			if pod.State != PodDraining {
				n++
			}
		}
	}
	return n
}

// setReplicas brings role's count to n through the actuator: a scale-up or a scale-down by the
// difference, nothing when they are equal. A pod the nodes cannot hold waits Pending. The change
// is recorded in the decision trace as it happened, with the count before and after; a count the
// actuator leaves other than n (a placement no node pool's shape can ever hold) is an error
// naming the loop, which ends the run.
func (p *loopPool) setReplicas(loop plugin.InstanceID, role PoolRole, n int) error {
	before := p.replicas(role)
	if n == before {
		return nil
	}
	cfg := p.cs.config.resolveConfigForRole(role)
	v := NewVariantSpec(p.gpuType, max(cfg.TP, 1))
	err := p.act.Apply([]ScaleDecision{{ModelID: p.cs.config.Model, Variant: v, Delta: n - before, Role: role}})
	after := p.replicas(role)
	if t := p.cs.trace; t != nil && after != before {
		t.RecordModelScale(trace.ModelScaleRecord{Clock: p.cs.clock, ModelID: p.cs.config.Model, GPUType: v.GPUType, TPDegree: v.TPDegree,
			Delta: after - before, OldReplicas: before, NewReplicas: after, Trigger: "control_loop " + loop.String()})
	}
	if after != n {
		err2 := fmt.Errorf("control loop %s set role %q of pool %q to %d replicas, and the pool holds %d", loop, LoopRoleName(role), p.name, n, after)
		if err != nil {
			err2 = fmt.Errorf("%w: %w", err2, err)
		}
		return err2
	}
	return nil
}

// snapshot is the pool at now, as its loops see it.
func (p *loopPool) snapshot(now int64) PoolSnapshot {
	cs := p.cs
	model := cs.config.Model
	type pod struct {
		LoopPod
		role PoolRole
	}
	var pods []pod
	for _, inst := range cs.instances {
		if inst.Model != model || inst.State == sim.InstanceStateTerminated {
			continue
		}
		lp := LoopPod{ID: podName(inst.ID())}
		switch inst.State {
		case sim.InstanceStateScheduling, sim.InstanceStateLoading:
			lp.State = PodLoading
		case sim.InstanceStateDraining:
			lp.State = PodDraining
		default: // Active, WarmingUp, or untracked: routable
			lp.State = PodReady
		}
		if (lp.State == PodReady || lp.State == PodDraining) && inst.HasSim() {
			m := inst.EngineMetricsAt(now)
			m.RunningAdapters, m.WaitingAdapters = slices.Clone(m.RunningAdapters), slices.Clone(m.WaitingAdapters)
			lp.Metrics = &m
		}
		pods = append(pods, pod{lp, cs.poolMembership[string(inst.ID())]})
	}
	for _, pi := range cs.placement.pendingInsts {
		if pi.model != model {
			continue
		}
		pods = append(pods, pod{LoopPod{ID: string(pi.id), State: PodPending}, cs.pendingRole(pi)})
	}
	// Number the pods not seen before, in their creation order.
	var fresh []string
	for _, pd := range pods {
		if _, ok := p.seq[pd.ID]; !ok && !slices.Contains(fresh, pd.ID) {
			fresh = append(fresh, pd.ID)
		}
	}
	sort.Slice(fresh, func(i, j int) bool { return creationLess(fresh[i], fresh[j]) })
	for _, id := range fresh {
		p.seq[id] = p.next
		p.next++
	}
	snap := PoolSnapshot{Name: p.name, At: now, Arrivals: int64(cs.arrivals), FlowControlQueued: cs.GatewayQueueDepth()}
	for _, r := range p.roles {
		g := LoopRolePods{Role: r}
		for _, pd := range pods {
			if pd.role == r {
				g.Pods = append(g.Pods, pd.LoopPod)
			}
		}
		sort.Slice(g.Pods, func(i, j int) bool { return p.seq[g.Pods[i].ID] < p.seq[g.Pods[j].ID] })
		snap.Roles = append(snap.Roles, g)
	}
	for _, pd := range pods {
		if !slices.Contains(p.roles, pd.role) {
			panic(fmt.Sprintf("control loops: pod %s of pool %q has role %v, which the pool was not hosted with", pd.ID, p.name, pd.role))
		}
	}
	return snap
}

// podName is a pod's stable ID: its instance ID, less the rank suffix a P/D pod an autoscaler
// added takes when it is placed (PDRankID), so it keeps the name it had while Pending.
func podName(id InstanceID) string {
	s := string(id)
	if role, rank, ok := ParsePDRankID(id); ok {
		return strings.TrimSuffix(s, fmt.Sprintf("-%s-r%d", pdRoleName(role), rank))
	}
	return s
}

// creationLess orders two pod names by creation: the deployment's startup pods (instance_<k>,
// by k), then the pods the actuator added (<prefix>-<NNNNNN>, by their number), then any other
// by name.
func creationLess(a, b string) bool {
	ka, na := creationKey(a)
	kb, nb := creationKey(b)
	if ka != kb {
		return ka < kb
	}
	if na != nb {
		return na < nb
	}
	return a < b
}

func creationKey(name string) (kind, n int) {
	if rest, ok := strings.CutPrefix(name, "instance_"); ok {
		if k, err := strconv.Atoi(rest); err == nil {
			return 0, k
		}
	}
	if at := strings.LastIndexByte(name, '-'); at >= 0 {
		if k, err := strconv.Atoi(name[at+1:]); err == nil {
			return 1, k
		}
	}
	return 2, 0
}
