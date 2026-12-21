package cluster

import (
	"fmt"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// pendingFixture is a cluster whose only pool has one node of 2 GPUs, both free, no instances, and
// room to provision a second node.
func pendingFixture(t *testing.T) *ClusterSimulator {
	t.Helper()
	d := newTestDeploymentConfig(1)
	d.Model = "test-model"
	d.NodePools = []NodePoolConfig{{Name: "p", GPUType: "A100-80", GPUsPerNode: 2, InitialNodes: 1, MaxNodes: 2, GPUMemoryGiB: 80}}
	cs := newTestCluster(d, NewSliceRequestSource(nil), nil)
	for _, inst := range cs.instances { // the startup instance gives its GPU back
		if err := cs.placement.ReleaseInstance(inst.ID()); err != nil {
			t.Fatal(err)
		}
	}
	cs.instances = nil
	return cs
}

// A pod deferred at startup can use either pool. A later request for an A100
// must wait for that GPU type even when the other pool adds a node (#3103).
func TestPendingPlacement_StartupPodCanUseAnotherPoolAfterScaleUp(t *testing.T) {
	d := newTestDeploymentConfig(2)
	d.TP, d.GPUs = 2, 4 // one startup pod fills the A100 node
	d.NodePools = []NodePoolConfig{newTestPool("a", "A100", 4, 1), newTestPool("b", "B200", 8, 0)}
	d.NodePools[0].MaxNodes = 1 // only the B200 pool can grow
	d.ClusterAutoscaler.Policy = ClusterAutoscalerPendingDriven
	cs := newTestCluster(d, NewSliceRequestSource(nil), nil)

	cs.clock = 10
	add := ScaleDecision{ModelID: d.Model, Variant: NewVariantSpec("A100", 2), Delta: 1}
	if err := NewDirectActuator(cs).Apply([]ScaleDecision{add}); err != nil {
		t.Fatal(err)
	}
	q := cs.placement.Pending()
	if len(q) != 2 || q[0].ModelID != d.Model || q[0].Variant.GPUType != "" || q[0].Variant.TPDegree != 2 || q[0].GPUs != 4 || q[0].RequestedAt != 0 {
		t.Fatalf("pending = %+v, want the startup pod (any GPU, TP 2, four GPUs) first of two", q)
	}
	if q[1].Variant != add.Variant || q[1].RequestedAt != cs.clock {
		t.Fatalf("second placement = %+v, want the A100 request at %d", q[1], cs.clock)
	}

	// Only the startup pod can trigger provisioning in pool b. The new node
	// has room for both pods, but the A100 request must stay queued.
	mustRun(t, cs)
	inst := cs.instanceByID("instance_1")
	if inst == nil {
		t.Fatal("the deferred startup pod was never placed")
	}
	if inst.GPU() != "B200" || inst.TPDegree != 2 || len(inst.allocatedGPUIDs) != 4 {
		t.Errorf("startup pod holds %d %s GPUs at TP %d, want 4 B200 GPUs at TP 2", len(inst.allocatedGPUIDs), inst.GPU(), inst.TPDegree)
	}
	if left := cs.placement.Pending(); len(left) != 1 || left[0] != q[1] {
		t.Errorf("pending after provisioning = %+v, want only %+v", left, q[1])
	}
	if err := cs.placement.VerifyConservation(); err != nil {
		t.Fatal(err)
	}
}

// The startup decode pod already owns its rank. A prefill scale-up waiting for
// GPUs keeps its role alongside that pod in the same queue.
func TestPendingPlacement_PDScaleUpWithDeferredStartupPod(t *testing.T) {
	cs := pdScaleFixture(3, 1, 2) // two prefill pods fit, the decode pod waits
	add := scaleUp(PoolRolePrefill, 1)
	if err := NewDirectActuator(cs).Apply([]ScaleDecision{add}); err != nil {
		t.Fatal(err)
	}
	q := cs.placement.Pending()
	if len(q) != 2 || q[0].Variant.GPUType != "" || q[0].Role != 0 || q[1].Variant != add.Variant || q[1].Role != PoolRolePrefill {
		t.Fatalf("pending = %+v, want the startup pod then the new prefill pod", q)
	}
}

func TestNewVariantSpec_RequiresGPUType(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("a concrete variant needs a GPU type")
		}
	}()
	NewVariantSpec("", 1)
}

// A scale-up with no room is queued, not dropped (#741): it appears in the queue with its model,
// variant and the time it was requested, a repeat of the same decision does not queue it twice, and
// the queue is in arrival order.
func TestPendingPlacement_ScaleUpWithoutRoomIsQueuedOnce(t *testing.T) {
	cs := pendingFixture(t)
	cs.clock = 1234
	a := NewDirectActuator(cs)
	want := ScaleDecision{ModelID: "test-model", Variant: NewVariantSpec("A100-80", 2), Delta: 2}
	// One 2-GPU replica fits; the second does not.
	if err := a.Apply([]ScaleDecision{want}); err != nil {
		t.Fatal(err)
	}
	if len(cs.instances) != 1 {
		t.Fatalf("%d instance(s) placed, want the one that fits", len(cs.instances))
	}
	q := cs.placement.Pending()
	if len(q) != 1 || q[0].ModelID != "test-model" || q[0].Variant != want.Variant || q[0].RequestedAt != 1234 {
		t.Fatalf("pending queue = %+v, want one entry for test-model %v requested at 1234", q, want.Variant)
	}
	cs.clock = 5678
	// The next tick sees one more replica, so it still wants the one that is waiting.
	again := ScaleDecision{ModelID: "test-model", Variant: want.Variant, Delta: 1}
	if err := a.Apply([]ScaleDecision{again}); err != nil {
		t.Fatal(err)
	}
	if q := cs.placement.Pending(); len(q) != 1 || q[0].RequestedAt != 1234 {
		t.Errorf("a repeated decision changed the queue to %+v; the waiting placement already covers it", q)
	}
}

// When a node becomes Ready the queue is retried in arrival order, the placed replicas leave it,
// and the instance serves the model that asked for it (the integration path: autoscaler asks, no
// room, node provisioned, placement retried).
func TestPendingPlacement_NodeReadyPlacesInArrivalOrder(t *testing.T) {
	cs := pendingFixture(t)
	a := NewDirectActuator(cs)
	two := NewVariantSpec("A100-80", 2)
	if err := a.Apply([]ScaleDecision{{ModelID: "m-first", Variant: two, Delta: 1}}); err != nil { // fills the node
		t.Fatal(err)
	}
	cs.clock = 10
	_ = a.Apply([]ScaleDecision{{ModelID: "m-second", Variant: two, Delta: 1}})
	cs.clock = 20
	_ = a.Apply([]ScaleDecision{{ModelID: "m-third", Variant: two, Delta: 1}})
	q := cs.placement.Pending()
	if len(q) != 2 || q[0].ModelID != "m-second" || q[1].ModelID != "m-third" {
		t.Fatalf("queue = %+v, want m-second then m-third", q)
	}

	// One new node has room for one more replica: the earlier request is served, the later waits.
	node, _ := cs.placement.ProvisionNode("p", cs.clock)
	(&NodeReadyEvent{timestamp: cs.clock, nodeID: node.ID}).Execute(cs)
	q = cs.placement.Pending()
	if len(q) != 1 || q[0].ModelID != "m-third" {
		t.Errorf("queue after the node came up = %+v, want only m-third", q)
	}
	served := map[string]bool{}
	for _, inst := range cs.instances {
		served[inst.Model] = true
	}
	if !served["m-second"] || served["m-third"] {
		t.Errorf("models served = %v, want m-second placed on the new node and m-third still waiting", served)
	}
	if err := cs.placement.VerifyConservation(); err != nil {
		t.Errorf("GPU conservation after the retry: %v", err)
	}
}

// A request no pool can ever hold is an error at once, not a placement that waits forever.
func TestPendingPlacement_UnsatisfiableIsNotQueued(t *testing.T) {
	cs := pendingFixture(t)
	a := NewDirectActuator(cs)
	err := a.Apply([]ScaleDecision{{ModelID: "test-model", Variant: NewVariantSpec("A100-80", 3), Delta: 1}})
	if err == nil {
		t.Error("TP 3 on 2-GPU nodes is unsatisfiable in any pool and must be reported")
	}
	if n := len(cs.placement.Pending()); n != 0 {
		t.Errorf("%d placement(s) queued for a request that can never be placed", n)
	}
}

// watchTerminations wraps the transition hook of every pod cs holds at time at so that each
// termination schedules a check of the pending queue at the same instant.
type watchTerminations struct {
	at  int64
	log *[]string
}

func (e *watchTerminations) Timestamp() int64 { return e.at }
func (e *watchTerminations) Priority() int    { return 10 }
func (e *watchTerminations) Execute(cs *ClusterSimulator) {
	for _, inst := range cs.instances {
		prev := inst.onTransition
		inst.onTransition = func(i *InstanceSimulator) {
			if prev != nil {
				prev(i)
			}
			if i.State != sim.InstanceStateTerminated {
				return
			}
			id, at := i.ID(), cs.clock
			cs.scheduleTestEvent(&pendingProbe{at: at, do: func(cs *ClusterSimulator) {
				*e.log = append(*e.log, fmt.Sprintf("%s@%d:pending=%d", id, at, len(cs.placement.pendingInsts)))
			}})
		}
	}
}

// pendingProbe runs do at time at, in a class after the lifecycle and actuation events.
type pendingProbe struct {
	at int64
	do func(*ClusterSimulator)
}

func (e *pendingProbe) Timestamp() int64             { return e.at }
func (e *pendingProbe) Priority() int                { return 10 }
func (e *pendingProbe) Execute(cs *ClusterSimulator) { e.do(cs) }

// #3100: on a pool without P/D roles, a pod waiting Pending for room is placed at the instant a
// drained pod releases its GPUs, not when a node next becomes Ready (here none ever does: the
// pool's one node is its maximum). The cluster holds exactly 4 pods; the pool is scaled to 4,
// down to 3 (a busy pod drains, keeping its GPUs while it finishes its requests) and, 10 µs
// later, back to 4: the new pod waits Pending until the drain ends, and is placed then. Both
// actuation paths are covered: a control loop's counts (newCountActuator) and the built-in
// autoscaler's decisions (NewDirectActuator), which drain through the same release.
func TestPendingPlacement_AReleasedPodsGPUsPlaceAWaitingPodAtOnce(t *testing.T) {
	const up, down, again = 500_000, 1_000_000, 1_000_010
	for _, loop := range []bool{true, false} {
		name := map[bool]string{true: "control loop", false: "built-in autoscaler"}[loop]
		t.Run(name, func(t *testing.T) {
			const n = 400
			cs := loopFixture(4, 0, spread(n, 5_000)) // 2 startup pods on a node of 4 GPUs, busy throughout
			if loop {
				wakes := []int64{up, down, again}
				counts := map[int64]int{up: 4, down: 3, again: 4}
				mustHostLoop(t, cs, 0, colocatedSpec, &scriptLoop{script: atTimes(counts),
					status: func(l *scriptLoop, _ int64) plugin.Status {
						if k := len(l.wakes); k < len(wakes) {
							return plugin.Status{NextWake: wakes[k], HasWake: true}
						}
						return plugin.Status{}
					}})
			} else {
				cs.autoscaler = newTestPipeline(&countingCollector{}, &nopAnalyzer{}, &nopEngine{}, NewDirectActuator(cs))
				v := NewVariantSpec("A100", 1)
				for _, d := range []struct {
					at    int64
					delta int
				}{{up, +2}, {down, -1}, {again, +1}} {
					cs.schedule(&ScaleActuationEvent{At: d.at, Decisions: []ScaleDecision{{ModelID: "test-model", Variant: v, Delta: d.delta}}}, &cs.autoscalerSender)
				}
			}
			var terminations []string
			cs.scheduleTestEvent(&watchTerminations{at: up + 1, log: &terminations})
			var atAgain string
			cs.scheduleTestEvent(&pendingProbe{at: again, do: func(cs *ClusterSimulator) { atAgain = podStates(cs) }})
			mustRun(t, cs)

			// The case exercises a scale-up beyond the room while a drain holds GPUs.
			if strings.Count(atAgain, ":Pending") != 1 || strings.Count(atAgain, ":Draining") != 1 {
				t.Fatalf("pods after the second scale-up: %s; want one Draining and one Pending, or the case does not exercise #3100", atAgain)
			}
			if len(terminations) != 1 {
				t.Fatalf("terminations %v, want the one drained pod's", terminations)
			}
			if !strings.HasSuffix(terminations[0], ":pending=0") {
				t.Errorf("at the drained pod's release (%s) a pod still waited Pending beside its freed GPUs", terminations[0])
			}
			if q := cs.placement.Pending(); len(q) != 0 {
				t.Errorf("the run ended with %d pod(s) Pending on a node with room", len(q))
			}
			live := 0
			for _, inst := range cs.instances {
				if inst.State == sim.InstanceStateActive {
					live++
				}
			}
			if live != 4 {
				t.Errorf("%d pods Active at the end, want the pool's 4: %s", live, podStates(cs))
			}
			assertClusterINV1Conservation(t, cs, n, noRejections, name)
			if err := cs.placement.VerifyConservation(); err != nil {
				t.Errorf("GPU conservation: %v", err)
			}
		})
	}
}

// fullPoolWithAWaitingPod is loopFixture's pool of one 4-GPU node with its 2 startup pods Active,
// filled by a built-in scale-up of +3: two pods placed and the third, autoscale-test-model-000003,
// Pending. loadS is the added pods' load time.
func fullPoolWithAWaitingPod(t *testing.T, loadS float64) (*ClusterSimulator, *DirectActuator) {
	t.Helper()
	cs := loopFixture(4, loadS, nil)
	cs.gateway = newDefaultGateway()
	a := NewDirectActuator(cs)
	if err := a.Apply([]ScaleDecision{{ModelID: "test-model", Variant: NewVariantSpec("A100", 1), Delta: 3}}); err != nil {
		t.Fatal(err)
	}
	if q := cs.placement.pendingInsts; len(q) != 1 || q[0].id != "autoscale-test-model-000003" {
		t.Fatalf("pending %+v, want autoscale-test-model-000003 alone", q)
	}
	return cs, a
}

// A built-in scale-down cancels a Pending pod of the model, newest first, before it drains a placed
// one, as a ReplicaSet deletes an unscheduled pod first: draining a ready pod would release room
// that places the waiting pod at once (#3100), trading a warm replica for a cold one without
// shrinking. A startup pod deferred for room (queued with no GPU type) is cancelled the same way.
func TestPendingPlacement_BuiltInScaleDownCancelsAWaitingPodFirst(t *testing.T) {
	cs, a := fullPoolWithAWaitingPod(t, 0)
	before := podStates(cs)
	if err := a.Apply([]ScaleDecision{{ModelID: "test-model", Variant: NewVariantSpec("A100", 1), Delta: -1}}); err != nil {
		t.Fatal(err)
	}
	want := strings.TrimSuffix(before, " autoscale-test-model-000003:Pending")
	if got := podStates(cs); got != want {
		t.Errorf("after a scale-down of 1 with a pod Pending:\n got  %s\n want %s (the Pending pod cancelled, no ready pod drained)", got, want)
	}

	// A startup pod deferred for room: 5 startup pods on a node of 4 GPUs leave instance_4 Pending.
	d := loopFixture(4, 0, nil).config
	d.NumInstances = 5
	st := newTestCluster(d, NewSliceRequestSource(nil), nil)
	st.gateway = newDefaultGateway()
	if q := st.placement.pendingInsts; len(q) != 1 || q[0].id != "instance_4" || q[0].gpuType != "" {
		t.Fatalf("pending %+v, want the startup pod instance_4 queued with no GPU type", q)
	}
	if err := NewDirectActuator(st).Apply([]ScaleDecision{{ModelID: "test-model", Variant: NewVariantSpec("A100", 1), Delta: -1}}); err != nil {
		t.Fatal(err)
	}
	if got, want := podStates(st), "instance_0:Active instance_1:Active instance_2:Active instance_3:Active"; got != want {
		t.Errorf("after a scale-down of 1 with a startup pod Pending: %s, want %s", got, want)
	}
}

// Each release site retries the pending queue (#3100): an IMMEDIATE drain, which terminates a
// ready pod at once, and a control loop's removal of a pod still loading. The counted removal
// cancels a Pending pod of its own model first, so the pod it places here is another model's.
func TestPendingPlacement_EveryReleaseSiteRetriesTheQueue(t *testing.T) {
	cs, _ := fullPoolWithAWaitingPod(t, 0)
	NewDrainPolicy(DrainPolicyImmediate).Drain(cs.instances[0], cs)
	if got := podStates(cs); strings.Contains(got, "Pending") || !strings.Contains(got, "autoscale-test-model-000003:Active") {
		t.Errorf("after an IMMEDIATE drain: %s, want autoscale-test-model-000003 placed in the room it freed", got)
	}

	lo := loopFixture(4, 5, nil) // added pods load for 5 s
	lo.gateway = newDefaultGateway()
	act := newCountActuator(lo)
	v := NewVariantSpec("A100", 1)
	if err := act.Apply([]ScaleDecision{{ModelID: "test-model", Variant: v, Delta: 2}}); err != nil {
		t.Fatal(err)
	}
	lo.placement.AddPendingAt("other-model-pod", "other-model", "A100", 1, 1, lo.config.resolveConfigForRole(0), lo.clock)
	if err := act.Apply([]ScaleDecision{{ModelID: "test-model", Variant: v, Delta: -1}}); err != nil {
		t.Fatal(err)
	}
	if got := podStates(lo); strings.Contains(got, "Pending") || !strings.Contains(got, "other-model-pod:Loading") {
		t.Errorf("after a counted removal of a loading pod: %s, want other-model-pod placed in the room it freed", got)
	}
	for _, c := range []*ClusterSimulator{cs, lo} {
		if err := c.placement.VerifyConservation(); err != nil {
			t.Errorf("GPU conservation: %v", err)
		}
	}
}
