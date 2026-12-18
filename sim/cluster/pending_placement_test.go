package cluster

import (
	"testing"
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
