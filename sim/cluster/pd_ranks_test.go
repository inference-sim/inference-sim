package cluster

import (
	"fmt"
	"strings"
	"testing"

	"pgregory.net/rapid"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/trace"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// pdScaleFixture is a 2-prefill, 1-decode deployment of test-model whose prefill pool has room
// for prefillCap pods and decode pool for decodeCap, on one node of gpus TP1 GPUs.
func pdScaleFixture(prefillCap, decodeCap, gpus int) *ClusterSimulator {
	return pdScaleFixtureWith(prefillCap, decodeCap, gpus, nil)
}

func pdScaleFixtureWith(prefillCap, decodeCap, gpus int, requests []*sim.Request) *ClusterSimulator {
	d := newTestDisaggDeploymentConfig(3, 2, 1)
	d.Model = "test-model"
	d.PDPoolCapacity = PDPoolCapacity{Prefill: prefillCap, Decode: decodeCap}
	d.NodePools = []NodePoolConfig{{Name: "p", GPUType: "H100", GPUsPerNode: gpus, InitialNodes: 1, MaxNodes: 2, GPUMemoryGiB: 80}}
	d.InstanceEndpoint = pdRankTestEndpoint
	// The engine of a pod placed at run time is built at its rank's index (PDRankIndex), as the
	// binary's factory reads it; the compatibility engine is placed on node 10 + rank.
	base := compatEngineFactory(true)
	d.NewEngine = func(index int, ic sim.InstanceConfig) (*sim.EngineDriver, error) {
		if _, rank, ok := ParsePDRankIndex(index); ok {
			index = 10 + rank
		}
		return base(index, ic)
	}
	return newTestCluster(d, NewSliceRequestSource(requests), nil)
}

// pdRankTestEndpoint places startup instance_N on node N and a run-time pod on node 10 + rank.
func pdRankTestEndpoint(id InstanceID) plan.Endpoint {
	if _, rank, ok := ParsePDRankID(id); ok {
		return plan.Endpoint{Node: 10 + rank}
	}
	return testInstanceEndpoint(id)
}

func scaleUp(role PoolRole, n int) ScaleDecision {
	return ScaleDecision{ModelID: "test-model", Variant: NewVariantSpec("H100", 1), Delta: n, Role: role}
}

// placedOf is the pods of role that are placed (not terminated), by ID.
func placedOf(cs *ClusterSimulator, role PoolRole) []*InstanceSimulator {
	var out []*InstanceSimulator
	for _, inst := range cs.instances {
		if inst.State != sim.InstanceStateTerminated && cs.PoolRole(inst.ID()) == role {
			out = append(out, inst)
		}
	}
	return out
}

// BC-1: a scale-up of a prefill or decode pool places the pod on the lowest free rank of that
// pool, labelled with its role, built from its pool's configuration; its ID names the rank.
func TestPDScaleUp_PlacesOnLowestFreeRankWithRole(t *testing.T) {
	cs := pdScaleFixture(4, 2, 8)
	a := NewDirectActuator(cs)
	if err := a.Apply([]ScaleDecision{scaleUp(PoolRolePrefill, 1), scaleUp(PoolRoleDecode, 1)}); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		id   InstanceID
		role PoolRole
		rank int
	}{
		{"autoscale-test-model-000001-prefill-r2", PoolRolePrefill, 2}, // startup prefill holds ranks 0, 1
		{"autoscale-test-model-000002-decode-r1", PoolRoleDecode, 1},   // startup decode holds rank 0
	} {
		inst := cs.instanceByID(tc.id)
		if inst == nil {
			t.Fatalf("no pod %s; instances %v", tc.id, instanceIDs(cs))
		}
		if got := cs.PoolRole(tc.id); got != tc.role {
			t.Errorf("%s: role %v, want %v (the router reads the role label)", tc.id, got, tc.role)
		}
		if role, rank, ok := ParsePDRankID(tc.id); !ok || role != tc.role || rank != tc.rank {
			t.Errorf("%s: ID names %v rank %d (ok %t), want %v rank %d", tc.id, role, rank, ok, tc.role, tc.rank)
		}
		if !inst.IsRoutable() {
			t.Errorf("%s: state %s, want routable", tc.id, inst.State)
		}
		if got, want := pdRankTestEndpoint(tc.id), (plan.Endpoint{Node: 10 + tc.rank}); got != want {
			t.Errorf("%s: endpoint %+v, want its rank's %+v", tc.id, got, want)
		}
	}
	if err := cs.placement.VerifyConservation(); err != nil {
		t.Errorf("INV-A: %v", err)
	}
}

// BC-1: the pod is built from its pool's own configuration, not the deployment's.
func TestPDScaleUp_BuildsFromItsPoolsConfiguration(t *testing.T) {
	cs := pdScaleFixture(4, 2, 8)
	var built []sim.InstanceConfig
	inner := cs.config.NewEngine
	cs.config.NewEngine = func(index int, ic sim.InstanceConfig) (*sim.EngineDriver, error) {
		built = append(built, ic)
		return inner(index, ic)
	}
	prefill := cs.config.InstanceConfig
	prefill.Horizon = 777 // a marker the deployment's configuration lacks
	cs.config.Roles.Prefill = &prefill
	if err := NewDirectActuator(cs).Apply([]ScaleDecision{scaleUp(PoolRolePrefill, 1)}); err != nil {
		t.Fatal(err)
	}
	if len(built) != 1 || built[0].Horizon != 777 {
		t.Errorf("built %d engine(s) %+v; want one, from the prefill pool's configuration", len(built), built)
	}
}

// BC-2: a decision that names no role adds to the one pool configured with its variant's
// tensor-parallel degree, also when that pool has no pod left; when both pools are configured
// with it the decision names no pool, and nothing is added.
func TestPDScaleUp_RoleFromVariant(t *testing.T) {
	cs := pdScaleFixture(4, 2, 8)
	decode := cs.config.InstanceConfig
	decode.TP = 2 // the decode pool runs TP2: the TP1 variant is the prefill pool's
	cs.config.Roles.Decode = &decode
	for _, id := range []InstanceID{"instance_0", "instance_1"} { // the prefill pool drains to zero
		NewDrainPolicy(DrainPolicyWait).Drain(cs.instanceByID(id), cs)
	}
	if err := NewDirectActuator(cs).Apply([]ScaleDecision{scaleUp(0, 1)}); err != nil {
		t.Fatal(err)
	}
	if n := len(placedOf(cs, PoolRolePrefill)); n != 1 {
		t.Errorf("%d prefill pods, want 1: the TP1 variant is the prefill pool's, which has no pod left", n)
	}

	cs = pdScaleFixture(4, 2, 8) // both pools are configured TP1
	before := len(cs.instances)
	if err := NewDirectActuator(cs).Apply([]ScaleDecision{scaleUp(0, 1)}); err == nil || !strings.Contains(err.Error(), "must name the pool") {
		t.Errorf("err = %v, want a refusal: both pools are configured with the variant", err)
	}
	if len(cs.instances) != before || len(cs.placement.Pending()) != 0 {
		t.Errorf("an ambiguous decision added %d pod(s) and queued %d", len(cs.instances)-before, len(cs.placement.Pending()))
	}
}

// BC-3: a pool never places more pods than its capacity; the rest wait Pending in the placement
// queue with their role, and ask the cluster autoscaler for no node.
func TestPDScaleUp_CapacityLimitsPlacedPods(t *testing.T) {
	cs := pdScaleFixture(3, 1, 8)
	if err := NewDirectActuator(cs).Apply([]ScaleDecision{scaleUp(PoolRolePrefill, 3), scaleUp(PoolRoleDecode, 2)}); err != nil {
		t.Fatal(err)
	}
	if p, d := len(placedOf(cs, PoolRolePrefill)), len(placedOf(cs, PoolRoleDecode)); p != 3 || d != 1 {
		t.Errorf("placed %d prefill, %d decode; want the capacities 3 and 1", p, d)
	}
	q := cs.placement.Pending()
	roles := map[PoolRole]int{}
	for _, p := range q {
		roles[p.Role]++
	}
	if roles[PoolRolePrefill] != 2 || roles[PoolRoleDecode] != 2 || len(q) != 4 {
		t.Errorf("pending %+v, want 2 prefill and 2 decode pods", q)
	}
	if w := cs.waitingForNodes(cs.placement.Pending()); len(w) != 0 {
		t.Errorf("%d pod(s) with no free rank ask for a node: %+v", len(w), w)
	}
}

// BC-4: when a pod of a full pool terminates, the pool's oldest Pending pod is placed on the
// rank it freed, and the next waits.
func TestPDScaleUp_PendingPlacedInArrivalOrderWhenRankFrees(t *testing.T) {
	cs := pdScaleFixture(2, 1, 8) // the prefill pool is full at startup
	a := NewDirectActuator(cs)
	cs.clock = 10
	_ = a.Apply([]ScaleDecision{scaleUp(PoolRolePrefill, 1)})
	cs.clock = 20
	_ = a.Apply([]ScaleDecision{scaleUp(PoolRolePrefill, 2)})
	if q := cs.placement.Pending(); len(q) != 2 || q[0].RequestedAt != 10 || q[1].RequestedAt != 20 {
		t.Fatalf("pending %+v, want the pods of t=10 and t=20", q)
	}
	NewDrainPolicy(DrainPolicyWait).Drain(cs.instanceByID("instance_1"), cs) // idle: terminates, frees rank 1
	if inst := cs.instanceByID("autoscale-test-model-000001-prefill-r1"); inst == nil || cs.PoolRole(inst.ID()) != PoolRolePrefill {
		t.Fatalf("the first Pending pod is not placed on the freed rank 1; instances %v", instanceIDs(cs))
	}
	if q := cs.placement.Pending(); len(q) != 1 || q[0].RequestedAt != 20 {
		t.Errorf("pending %+v, want only the pod of t=20", q)
	}
	if n := len(placedOf(cs, PoolRolePrefill)); n != 2 {
		t.Errorf("%d prefill pods placed, want the capacity 2", n)
	}
	if err := cs.placement.VerifyConservation(); err != nil {
		t.Errorf("INV-A: %v", err)
	}
}

// BC-5: a pod with a free rank but no free GPU waits, and is placed on a free rank when a node
// becomes Ready.
func TestPDScaleUp_WaitsForGPUsThenTakesAFreeRank(t *testing.T) {
	cs := pdScaleFixture(4, 2, 3) // the startup pods fill the node's 3 GPUs
	if err := NewDirectActuator(cs).Apply([]ScaleDecision{scaleUp(PoolRoleDecode, 1)}); err != nil {
		t.Fatal(err)
	}
	q := cs.placement.Pending()
	if len(q) != 1 || q[0].Role != PoolRoleDecode {
		t.Fatalf("pending %+v, want one decode pod waiting for GPUs", q)
	}
	if w := cs.waitingForNodes(q); len(w) != 1 {
		t.Errorf("a pod waiting for GPUs asks the cluster autoscaler for no node")
	}
	node, _ := cs.placement.ProvisionNode("p", cs.clock)
	(&NodeReadyEvent{timestamp: cs.clock, nodeID: node.ID}).Execute(cs)
	if inst := cs.instanceByID("autoscale-test-model-000001-decode-r1"); inst == nil || cs.PoolRole(inst.ID()) != PoolRoleDecode {
		t.Fatalf("the decode pod is not placed on decode rank 1; instances %v", instanceIDs(cs))
	}
	if err := cs.placement.VerifyConservation(); err != nil {
		t.Errorf("INV-A: %v", err)
	}
}

// BC-6: a role is read only by a P/D scale-up: a scale-down or a colocated decision that names
// one is refused by name and changes nothing.
func TestPDScaleUp_RoleOutsideAPDScaleUpIsRefused(t *testing.T) {
	cs := pdScaleFixture(4, 2, 8)
	if err := NewDirectActuator(cs).Apply([]ScaleDecision{scaleUp(PoolRolePrefill, -1)}); err == nil || !strings.Contains(err.Error(), "2969") {
		t.Errorf("a per-role scale-down: err = %v, want a refusal naming #2969", err)
	}
	co := pendingFixture(t)
	if err := NewDirectActuator(co).Apply([]ScaleDecision{{ModelID: "test-model", Variant: NewVariantSpec("A100-80", 1), Delta: 1, Role: PoolRoleDecode}}); err == nil {
		t.Error("a colocated deployment's decision naming a role was applied")
	}
	if len(co.instances) != 0 {
		t.Errorf("%d pod(s) added by a refused decision", len(co.instances))
	}
}

// The ID and index a run-time pod is built with carry its role and rank back to the build site.
func TestPDRankIDAndIndex_RoundTrip(t *testing.T) {
	rapid.Check(t, func(rt *rapid.T) {
		role := rapid.SampledFrom([]PoolRole{PoolRolePrefill, PoolRoleDecode}).Draw(rt, "role")
		rank := rapid.IntRange(0, pdRankIndexMaxRank).Draw(rt, "rank")
		name := rapid.StringMatching(`autoscale-[a-z0-9.\-]{1,20}-[0-9]{6}`).Draw(rt, "name")
		if r, k, ok := ParsePDRankID(PDRankID(name, role, rank)); !ok || r != role || k != rank {
			rt.Fatalf("ID %q read back as %v %d %t", PDRankID(name, role, rank), r, k, ok)
		}
		if r, k, ok := ParsePDRankIndex(PDRankIndex(role, rank)); !ok || r != role || k != rank {
			rt.Fatalf("index %d read back as %v %d %t", PDRankIndex(role, rank), r, k, ok)
		}
		n := rapid.IntRange(0, 1<<20).Draw(rt, "startup index")
		if _, _, ok := ParsePDRankIndex(n); ok {
			rt.Fatalf("index %d of a startup or colocated instance read as a P/D rank", n)
		}
		if _, _, ok := ParsePDRankID(InstanceID(fmt.Sprintf("instance_%d", n))); ok {
			rt.Fatalf("instance_%d read as a P/D rank", n)
		}
	})
}

// Property (BC-3, BC-4, BC-5): over random scale-ups and pod terminations on a P/D deployment,
// including terminations before the first scale-up, no pool places more pods than its capacity;
// every placed pod has its role and a rank of its pool no other pod holds; a pool's Pending pods
// are placed in arrival order; no pod waits while its pool has a free rank and a node has room
// for it (liveness); and GPUs are conserved (INV-A).
func TestPDScaleUp_RandomSequencesKeepCapacityRanksAndOrder(t *testing.T) {
	rapid.Check(t, func(rt *rapid.T) {
		capP, capD := rapid.IntRange(2, 5).Draw(rt, "prefill capacity"), rapid.IntRange(1, 4).Draw(rt, "decode capacity")
		gpus := rapid.IntRange(3, 8).Draw(rt, "gpus per node")
		cs := pdScaleFixture(capP, capD, gpus)
		decode := cs.config.InstanceConfig
		decode.TP = 2 // distinct pool shapes, so a role-less scale-down names one pool
		cs.config.Roles.Decode = &decode
		a := NewDirectActuator(cs)
		capacity := map[PoolRole]int{PoolRolePrefill: capP, PoolRoleDecode: capD}
		// placedSeq is each placed pod's sequence number (its name's), per pool: arrival order.
		lastPlaced := map[PoolRole]int{}
		steps := rapid.IntRange(1, 25).Draw(rt, "steps")
		for s := 0; s < steps; s++ {
			cs.clock = int64(s+1) * 100
			role := rapid.SampledFrom([]PoolRole{PoolRolePrefill, PoolRoleDecode}).Draw(rt, "role")
			switch rapid.IntRange(0, 3).Draw(rt, "op") {
			case 0, 1:
				_ = a.Apply([]ScaleDecision{scaleUp(role, rapid.IntRange(1, 3).Draw(rt, "n"))})
			case 3:
				// A role-less scale-down: the prefill pool is configured TP1 and the decode pool TP2.
				v := NewVariantSpec("H100", 1)
				if role == PoolRoleDecode {
					v = NewVariantSpec("H100", 2)
				}
				pendingBefore := pendingOf(cs, role)
				placedBefore := len(placedOf(cs, role))
				_ = a.Apply([]ScaleDecision{{ModelID: "test-model", Variant: v, Delta: -1}})
				if pendingBefore > 0 && (pendingOf(cs, role) != pendingBefore-1 || len(placedOf(cs, role)) != placedBefore) {
					rt.Fatalf("step %d: a %v scale-down with %d Pending pod(s) left %d Pending and %d of %d placed; "+
						"want one Pending pod cancelled and none drained", s, role, pendingBefore, pendingOf(cs, role), len(placedOf(cs, role)), placedBefore)
				}
			case 2:
				pods := placedOf(cs, role)
				if len(pods) == 0 {
					continue
				}
				inst := pods[rapid.IntRange(0, len(pods)-1).Draw(rt, "victim")]
				NewDrainPolicy(DrainPolicyWait).Drain(inst, cs)
			}
			for _, r := range []PoolRole{PoolRolePrefill, PoolRoleDecode} {
				pods := placedOf(cs, r)
				if len(pods) > capacity[r] {
					rt.Fatalf("step %d: %d %v pods placed, capacity %d", s, len(pods), r, capacity[r])
				}
				ranks := map[int]InstanceID{}
				for _, inst := range pods {
					rank, ok := podRank(cs, inst.ID())
					if !ok || rank >= capacity[r] {
						rt.Fatalf("step %d: %s holds no rank of the %v pool (rank %d)", s, inst.ID(), r, rank)
					}
					if other, dup := ranks[rank]; dup {
						rt.Fatalf("step %d: %s and %s both hold %v rank %d", s, inst.ID(), other, r, rank)
					}
					ranks[rank] = inst.ID()
					if seq := podSeq(inst.ID()); seq > lastPlaced[r] {
						lastPlaced[r] = seq
					}
				}
				for _, p := range cs.placement.pendingInsts {
					if p.role == r && podSeq(p.id) < lastPlaced[r] {
						rt.Fatalf("step %d: %v pod %s still waits after a later pod of its pool was placed", s, r, p.id)
					}
					if p.role == r && len(pods) < capacity[r] && nodeHasRoom(cs, p.gpus) {
						rt.Fatalf("step %d: %v pod %s waits while its pool has %d of %d ranks taken and a node has room",
							s, r, p.id, len(pods), capacity[r])
					}
				}
			}
			if err := cs.placement.VerifyConservation(); err != nil {
				rt.Fatalf("step %d: INV-A: %v", s, err)
			}
		}
	})
}

// pendingOf counts the Pending pods of role's pool.
func pendingOf(cs *ClusterSimulator, role PoolRole) int {
	n := 0
	for _, p := range cs.placement.pendingInsts {
		if p.role == role {
			n++
		}
	}
	return n
}

// nodeHasRoom reports whether a Ready node has gpus free GPUs.
func nodeHasRoom(cs *ClusterSimulator, gpus int) bool {
	for _, n := range cs.placement.nodesByID {
		if n.State == NodeStateReady && n.freeCount() >= gpus {
			return true
		}
	}
	return false
}

// A startup pod that terminates before the run's first P/D scale-up frees its rank: the first
// scale-up places a pod on it (#2972 review).
func TestPDScaleUp_RankOfAPodDrainedBeforeTheFirstScaleUpIsReused(t *testing.T) {
	cs := pdScaleFixture(0, 0, 8) // each pool's capacity is its startup count: prefill 2, decode 1
	NewDrainPolicy(DrainPolicyWait).Drain(cs.instanceByID("instance_1"), cs)
	if err := NewDirectActuator(cs).Apply([]ScaleDecision{scaleUp(PoolRolePrefill, 2)}); err != nil {
		t.Fatal(err)
	}
	if cs.instanceByID("autoscale-test-model-000001-prefill-r1") == nil {
		t.Errorf("the freed prefill rank 1 is not reused; instances %v", instanceIDs(cs))
	}
	if q := cs.placement.Pending(); len(q) != 1 {
		t.Errorf("pending %+v, want the one pod the full pool has no rank for", q)
	}
}

// BC-8: a scale-down of a P/D pool with a Pending pod cancels the newest Pending pod and drains no
// placed one, so the pool shrinks (a ReplicaSet deletes an unscheduled pod first).
func TestPDScaleDown_CancelsANewestPendingPodBeforeDrainingAPlacedOne(t *testing.T) {
	cs := pdScaleFixture(3, 1, 8)
	a := NewDirectActuator(cs)
	if err := a.Apply([]ScaleDecision{scaleUp(0, 3)}); err == nil {
		t.Fatal("fixture: both pools are TP1, so a role-less decision must be refused")
	}
	if err := a.Apply([]ScaleDecision{scaleUp(PoolRolePrefill, 3)}); err != nil {
		t.Fatal(err)
	}
	decode := cs.config.InstanceConfig
	decode.TP = 2 // makes the TP1 variant name the prefill pool for the role-less scale-down
	cs.config.Roles.Decode = &decode
	placed := len(placedOf(cs, PoolRolePrefill))
	if q := cs.placement.Pending(); placed != 3 || len(q) != 2 {
		t.Fatalf("fixture: %d prefill placed, %d pending; want 3 and 2", placed, len(q))
	}
	if err := a.Apply([]ScaleDecision{{ModelID: "test-model", Variant: NewVariantSpec("H100", 1), Delta: -1}}); err != nil {
		t.Fatal(err)
	}
	for _, inst := range cs.instances {
		if inst.State == sim.InstanceStateDraining || inst.State == sim.InstanceStateTerminated {
			t.Errorf("%s was drained; the Pending pod should have been removed instead", inst.ID())
		}
	}
	q := cs.placement.Pending()
	if len(q) != 1 || podSeq(InstanceID(cs.placement.pendingInsts[0].id)) != 2 {
		t.Errorf("pending %+v (%v), want only the older Pending pod, 000002", q, cs.placement.pendingInsts)
	}
	if n := len(placedOf(cs, PoolRolePrefill)); n != 3 {
		t.Errorf("%d prefill pods placed, want 3", n)
	}
}

// A push-model (SGLang) P/D pool is not scaled up: the decision is refused by name and adds nothing.
func TestPDScaleUp_PushModelPoolIsRefused(t *testing.T) {
	cs := pdScaleFixture(4, 2, 8)
	cs.config.PDPush = true
	before := len(cs.instances)
	err := NewDirectActuator(cs).Apply([]ScaleDecision{scaleUp(PoolRolePrefill, 1)})
	if err == nil || !strings.Contains(err.Error(), "push-model") {
		t.Errorf("err = %v, want a refusal naming the push-model pool", err)
	}
	if len(cs.instances) != before || len(cs.placement.Pending()) != 0 {
		t.Errorf("a refused decision added %d pod(s) and queued %d", len(cs.instances)-before, len(cs.placement.Pending()))
	}
}

// A refused decision changes nothing, so the decision trace records no scale for it.
func TestPDScaleUp_RefusedDecisionIsNotRecorded(t *testing.T) {
	cs := pdScaleFixture(4, 2, 8) // both pools run TP1: a role-less decision names no pool
	cs.trace = trace.NewSimulationTrace(trace.TraceConfig{Level: trace.TraceLevelDecisions})
	a := NewDirectActuator(cs)
	for tick := 0; tick < 3; tick++ {
		if err := a.Apply([]ScaleDecision{scaleUp(0, 1)}); err == nil {
			t.Fatal("an ambiguous decision was applied")
		}
	}
	if err := a.Apply([]ScaleDecision{scaleUp(PoolRolePrefill, -1)}); err == nil {
		t.Fatal("a per-role scale-down was applied")
	}
	if n := len(cs.trace.ModelScales); n != 0 {
		t.Errorf("%d scale record(s) for refused decisions: %+v", n, cs.trace.ModelScales)
	}
}

// A refusal the autoscaler repeats every tick is logged once, as a warning, and the pipeline
// logs no error for it.
func TestPDScaleUp_RepeatedRefusalLogsOneWarning(t *testing.T) {
	cs := pdScaleFixture(4, 2, 8) // both pools are configured TP1: a role-less decision names no pool
	p := &autoscalerPipeline{actuator: NewDirectActuator(cs)}
	out := captureLogOutput(func() {
		for tick := 0; tick < 3; tick++ {
			p.actuate(cs, []ScaleDecision{scaleUp(0, 1)})
		}
	})
	if n := strings.Count(out, "level=warning"); n != 1 || strings.Contains(out, "level=error") {
		t.Errorf("three refused ticks logged %d warning(s) and errors %t, want one warning and no error:\n%s",
			n, strings.Contains(out, "level=error"), out)
	}
}

// Only as many of a pool's pending pods as it has free ranks ask the cluster autoscaler for a node,
// the earliest first.
func TestPDScaleUp_PodsAskForNodesUpToTheirPoolsFreeRanks(t *testing.T) {
	cs := pdScaleFixture(3, 1, 3) // one free prefill rank; the startup pods fill the node
	cs.clock = 7
	if err := NewDirectActuator(cs).Apply([]ScaleDecision{scaleUp(PoolRolePrefill, 3)}); err != nil {
		t.Fatal(err)
	}
	q := cs.placement.Pending()
	if len(q) != 3 {
		t.Fatalf("pending %+v, want 3 prefill pods waiting for GPUs", q)
	}
	w := cs.waitingForNodes(cs.placement.Pending())
	if len(w) != 1 || w[0] != q[0] {
		t.Errorf("asking for a node: %+v, want only the earliest pod %+v (the pool has one free rank)", w, q[0])
	}
}

// podRank is the rank a placed pod holds: a startup pod's from its number, a run-time pod's from its ID.
func podRank(cs *ClusterSimulator, id InstanceID) (int, bool) {
	if _, rank, ok := ParsePDRankID(id); ok {
		return rank, true
	}
	var n int
	if _, err := fmt.Sscanf(string(id), "instance_%d", &n); err != nil {
		return 0, false
	}
	if n >= cs.config.PrefillInstances {
		n -= cs.config.PrefillInstances
	}
	return n, true
}

// podSeq is the sequence number in an autoscaled pod's name (0 for a startup pod).
func podSeq(id InstanceID) int {
	var seq int
	if _, err := fmt.Sscanf(strings.TrimPrefix(string(id), "autoscale-test-model-"), "%06d", &seq); err != nil {
		return 0
	}
	return seq
}

func instanceIDs(cs *ClusterSimulator) []InstanceID {
	ids := make([]InstanceID, len(cs.instances))
	for i, inst := range cs.instances {
		ids[i] = inst.ID()
	}
	return ids
}

// BC-7 (scenario): pods added under load serve their role's traffic: the new prefill pod runs
// prefills and the new decode pod decodes, each handoff to or from them completes, and INV-1
// and INV-PD-3 hold.
func TestPDScaleUp_UnderLoadNewPodsServeTheirRole(t *testing.T) {
	requests := newTestRequests(40)
	cs := pdScaleFixtureWith(3, 2, 8, requests)
	a := NewDirectActuator(cs)
	at := requests[5].ArrivalTime
	cs.scheduleTestEvent(&CallbackEvent{at: at, priority: 9, fn: func() {
		if err := a.Apply([]ScaleDecision{scaleUp(PoolRolePrefill, 1), scaleUp(PoolRoleDecode, 1)}); err != nil {
			t.Errorf("scale-up under load: %v", err)
		}
	}})
	mustRun(t, cs)
	newPrefill, newDecode := InstanceID("autoscale-test-model-000001-prefill-r2"), InstanceID("autoscale-test-model-000002-decode-r1")
	prefills, decodes := 0, 0
	for _, p := range cs.parentRequests {
		if p.PrefillInstanceID == newPrefill {
			prefills++
		}
		if p.DecodeInstanceID == newDecode {
			decodes++
		}
		if p.PrefillInstanceID == newDecode || p.DecodeInstanceID == newPrefill {
			t.Errorf("request %s: prefill on %s, decode on %s: a new pod served the other role", p.ID, p.PrefillInstanceID, p.DecodeInstanceID)
		}
		if (p.PrefillInstanceID == newPrefill || p.DecodeInstanceID == newDecode) && p.CompletionTime == 0 {
			t.Errorf("request %s through a new pod did not complete", p.ID)
		}
	}
	if prefills == 0 || decodes == 0 {
		t.Errorf("the new prefill pod ran %d prefills and the new decode pod %d decodes; want both to serve", prefills, decodes)
	}
	assertClusterINV1Conservation(t, cs, len(requests), noRejections, "P/D scale-up under load")
	if cs.transfersInitiated != cs.transfersCompleted {
		t.Errorf("INV-PD-3: %d transfers initiated, %d completed", cs.transfersInitiated, cs.transfersCompleted)
	}
}
