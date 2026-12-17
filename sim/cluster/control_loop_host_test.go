package cluster

import (
	"fmt"
	"math/rand"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/trace"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// The control-loop host's cluster side (#2826 H2) is tested with stub loops in the cluster's own
// terms: a loop here is an instance of a stub seam named control_loops, whose wake is handed the
// PoolSnapshot and returns ReplicaCounts. sim/cluster/controlloophost tests the contract's side.

// loopStub is the stub loops' instance interface.
type loopStub interface {
	plugin.Finisher[struct{}]
	plugin.Hosted
	Wake(now int64, s PoolSnapshot) ([]ReplicaCount, error)
}

// scriptLoop wakes at first, then every period µs, and returns script's counts.
type scriptLoop struct {
	first, period int64
	script        func(now int64, s PoolSnapshot) []ReplicaCount
	// status, when set, replaces the Status the loop would give.
	status func(l *scriptLoop, now int64) plugin.Status
	err    error

	woken bool
	next  int64
	wakes []int64
	snaps []PoolSnapshot
}

func (l *scriptLoop) Wake(now int64, s PoolSnapshot) ([]ReplicaCount, error) {
	l.woken = true
	l.wakes = append(l.wakes, now)
	l.snaps = append(l.snaps, s)
	l.next = now + l.period
	if l.err != nil {
		return nil, l.err
	}
	if l.script == nil {
		return nil, nil
	}
	return l.script(now, s), nil
}

func (l *scriptLoop) Status(now int64) plugin.Status {
	if l.status != nil {
		return l.status(l, now)
	}
	if !l.woken {
		return plugin.Status{NextWake: l.first, HasWake: true}
	}
	return plugin.Status{NextWake: l.next, HasWake: true}
}

func (l *scriptLoop) Finish() (struct{}, error) { return struct{}{}, nil }

// hostLoop builds l as plugin "stub" at position pos of a stub control_loops seam and hosts it
// on cs with spec.
func hostLoop(t *testing.T, cs *ClusterSimulator, pos int, spec ControlLoopSpec, l *scriptLoop) (*HostedPlugin[loopStub, struct{}], error) {
	t.Helper()
	reg := plugin.NewSeam[loopStub, struct{}, struct{}, struct{}](ControlLoopSeamName, nil)
	reg.Register("stub", func(plugin.Build[struct{}]) (loopStub, error) { return l, nil }, struct{}{})
	in, err := reg.New("stub", pos, nil, PluginStreams(42, plugin.InstanceID{Seam: ControlLoopSeamName, Name: "stub", Position: pos}), struct{}{})
	if err != nil {
		t.Fatal(err)
	}
	return HostControlLoop(cs, in, spec, func(hp *HostedPlugin[loopStub, struct{}], now int64, s PoolSnapshot) ([]ReplicaCount, error) {
		var out []ReplicaCount
		err := hp.Call("Wake", func(p loopStub) error {
			var err error
			out, err = p.Wake(now, s)
			return err
		})
		return out, err
	})
}

func mustHostLoop(t *testing.T, cs *ClusterSimulator, pos int, spec ControlLoopSpec, l *scriptLoop) *HostedPlugin[loopStub, struct{}] {
	t.Helper()
	hp, err := hostLoop(t, cs, pos, spec, l)
	if err != nil {
		t.Fatal(err)
	}
	return hp
}

// colocatedSpec is a loop controlling the one role of a deployment without P/D pools.
var colocatedSpec = ControlLoopSpec{Pool: "llama", Roles: []PoolRole{0}, Controls: []PoolRole{0}}

// loopFixture is a two-pod deployment of test-model, its pods up at the start, on one node of
// gpus GPUs, whose pods load in loadS seconds, serving requests.
func loopFixture(gpus int, loadS float64, requests []*sim.Request) *ClusterSimulator {
	d := newTestDeploymentConfig(2)
	d.Model = "test-model"
	d.InstanceLifecycle = InstanceLifecycleConfig{LoadingDelay: DelaySpec{Mean: loadS}, WarmStartInitialInstances: true}
	d.NodePools = []NodePoolConfig{{Name: "p", GPUType: "A100", GPUsPerNode: gpus, InitialNodes: 1, MaxNodes: 1, GPUMemoryGiB: 80}}
	d.TraceLevel = string(trace.TraceLevelDecisions)
	return newTestCluster(d, NewSliceRequestSource(requests), nil)
}

// spread is n test requests, one every gapUs µs.
func spread(n int, gapUs int64) []*sim.Request {
	reqs := newTestRequests(n)
	for i, r := range reqs {
		r.ArrivalTime = int64(i) * gapUs
	}
	return reqs
}

// atTimes returns a script that sets the one colocated role to counts[t] at the wake at t.
func atTimes(counts map[int64]int) func(int64, PoolSnapshot) []ReplicaCount {
	return func(now int64, _ PoolSnapshot) []ReplicaCount {
		if n, ok := counts[now]; ok {
			return []ReplicaCount{{Role: 0, Replicas: n}}
		}
		return nil
	}
}

// podStates is "id:state" of each instance of cs that is not terminated, and each pending pod.
func podStates(cs *ClusterSimulator) string {
	var out []string
	for _, inst := range cs.instances {
		if inst.State != sim.InstanceStateTerminated {
			out = append(out, fmt.Sprintf("%s:%s", inst.ID(), inst.State))
		}
	}
	if cs.placement != nil {
		for _, p := range cs.placement.pendingInsts {
			out = append(out, string(p.id)+":Pending")
		}
	}
	return strings.Join(out, " ")
}

// sampleEvent records podStates every period µs, in a class after the scale actuation.
type sampleEvent struct {
	at, period, until int64
	log               *[]string
}

func (e *sampleEvent) Timestamp() int64 { return e.at }
func (e *sampleEvent) Priority() int    { return 10 }
func (e *sampleEvent) Execute(cs *ClusterSimulator) {
	*e.log = append(*e.log, fmt.Sprintf("%d %s", e.at, podStates(cs)))
	if e.at+e.period <= e.until {
		cs.scheduleTestEvent(&sampleEvent{at: e.at + e.period, period: e.period, until: e.until, log: e.log})
	}
}

// BC-1 (differential): a stub loop's counts produce the same pod transitions as the built-in
// autoscaler's actuator applying the same decisions at the same instants: a scale-up placed at
// once, a scale-up beyond the node's room that leaves pods Pending, the same count again. The
// requests' outcomes and the scale records' instants and deltas agree too. Decisions differ by
// design elsewhere: the built-in path discounts a scale-up by the pods already Pending (it
// repeats a decision every tick) and on a scale-down drains the oldest Active pod by the text of
// its ID (#2969), where a count adds every pod it asks for and removes pods in a ReplicaSet's
// order (TestControlLoop_TheCountIsPendingLoadingAndReadyPods, TestControlLoop_ScaleDownOrder).
func TestControlLoop_StubLoopMovesPodsAsTheBuiltInActuator(t *testing.T) {
	const until = 9_000_000
	steps := []struct {
		at    int64
		count int // the loop's count
		delta int // the built-in decision
	}{{1_000_000, 3, +1}, {3_000_000, 6, +3}, {5_000_000, 6, 0}}
	run := func(loop bool) (*ClusterSimulator, []string) {
		cs := loopFixture(4, 0.5, spread(80, 100_000))
		var log []string
		cs.scheduleTestEvent(&sampleEvent{at: 0, period: 250_000, until: until, log: &log})
		if loop {
			counts := map[int64]int{}
			for _, s := range steps {
				counts[s.at] = s.count
			}
			mustHostLoop(t, cs, 0, colocatedSpec, &scriptLoop{first: 1_000_000, period: 1_000_000, script: atTimes(counts)})
		} else {
			cs.autoscaler = newTestPipeline(&countingCollector{}, &nopAnalyzer{}, &nopEngine{}, NewDirectActuator(cs))
			for _, s := range steps {
				if s.delta != 0 {
					cs.schedule(&ScaleActuationEvent{At: s.at, Decisions: []ScaleDecision{{ModelID: "test-model", Variant: NewVariantSpec("A100", 1), Delta: s.delta}}}, &cs.autoscalerSender)
				}
			}
		}
		mustRun(t, cs)
		return cs, log
	}
	builtIn, want := run(false)
	looped, got := run(true)
	if !slices.Equal(got, want) {
		for i := range min(len(got), len(want)) {
			if got[i] != want[i] {
				t.Fatalf("pod states differ first at sample %d:\n loop:     %s\n built-in: %s", i, got[i], want[i])
			}
		}
		t.Fatalf("%d samples with the loop, %d with the built-in actuator", len(got), len(want))
	}
	if !strings.Contains(strings.Join(want, "\n"), "Pending") {
		t.Fatal("no pod was ever Pending: the case does not exercise a count above the node's room")
	}
	a, b := looped.AggregatedMetrics(), builtIn.AggregatedMetrics()
	if a.CompletedRequests != b.CompletedRequests || !reflect.DeepEqual(a.RequestE2Es, b.RequestE2Es) {
		t.Errorf("requests: loop completed %d, built-in %d, or their latencies differ", a.CompletedRequests, b.CompletedRequests)
	}
	scales := func(cs *ClusterSimulator) []string {
		var out []string
		for _, r := range cs.trace.ModelScales {
			out = append(out, fmt.Sprintf("%d %+d", r.Clock, r.Delta))
		}
		return out
	}
	if g, w := scales(looped), scales(builtIn); !slices.Equal(g, w) {
		t.Errorf("scale records: loop %v, built-in %v", g, w)
	}
	for _, r := range looped.trace.ModelScales {
		if r.Trigger != "control_loop control_loops/stub#0" {
			t.Errorf("a loop's scale record has trigger %q, want the loop's", r.Trigger)
		}
	}
	assertClusterINV1Conservation(t, looped, 80, noRejections, "a loop scaling the pool")
	if err := looped.placement.VerifyConservation(); err != nil {
		t.Errorf("GPU conservation: %v", err)
	}
}

// BC-2 (DEV-2): a loop's wake runs in the scaling-tick class and its counts in the
// scale-actuation class of the same instant, both sent by the loop's own sender after the
// built-in autoscaler's; two loops take the senders after it in the order listed.
func TestControlLoop_WakeAndActuationClassesAndSenders(t *testing.T) {
	cs := pdScaleFixtureWith(4, 2, 8, spread(20, 100_000))
	cs.config.TraceLevel = string(trace.TraceLevelDecisions)
	roles := []PoolRole{PoolRolePrefill, PoolRoleDecode}
	decode := &scriptLoop{first: 500_000, period: 500_000, script: func(now int64, _ PoolSnapshot) []ReplicaCount {
		return []ReplicaCount{{Role: PoolRoleDecode, Replicas: 1}}
	}}
	prefill := &scriptLoop{first: 500_000, period: 500_000, script: func(now int64, _ PoolSnapshot) []ReplicaCount {
		return []ReplicaCount{{Role: PoolRolePrefill, Replicas: 2}}
	}}
	mustHostLoop(t, cs, 1, ControlLoopSpec{Pool: "pd", Roles: roles, Controls: []PoolRole{PoolRoleDecode}}, decode)
	mustHostLoop(t, cs, 0, ControlLoopSpec{Pool: "pd", Roles: roles, Controls: []PoolRole{PoolRolePrefill}}, prefill)
	var keys []eventKey
	cs.observePop = func(k eventKey) {
		if k.time == 500_000 && (k.class == 8 || k.class == 9) {
			keys = append(keys, k)
		}
	}
	mustRun(t, cs)
	var got []string
	for _, k := range keys {
		got = append(got, fmt.Sprintf("class %d sender +%d", k.class, k.sender-senderAutoscaler))
	}
	want := []string{"class 8 sender +1", "class 8 sender +2", "class 9 sender +1", "class 9 sender +2"}
	if !slices.Equal(got, want) {
		t.Errorf("events at the first wake: %v, want %v (position 0 first, wakes before counts)", got, want)
	}
}

// BC-3 (liveness): in a request-bounded run a loop is not woken once no arrival is pending and
// no request is without its fate, even while pods it added still load; its wakes never hold the
// run open, and a loop that adds a pod at every wake does not keep the run alive. In a run with a
// horizon no wake is past it.
func TestControlLoop_NoWakeOutlivesTheWork(t *testing.T) {
	for _, gap := range []int64{50_000, 300_000, 1_000_000} {
		cs := loopFixture(64, 3, spread(10, gap))
		grow := &scriptLoop{first: 100_000, period: 200_000, script: func(now int64, s PoolSnapshot) []ReplicaCount {
			n := 0
			for _, p := range s.Roles[0].Pods {
				if p.State != PodDraining {
					n++
				}
			}
			return []ReplicaCount{{Role: 0, Replicas: n + 1}}
		}}
		mustHostLoop(t, cs, 0, colocatedSpec, grow)
		var lastWork int64
		cs.observePop = func(k eventKey) {
			if cs.requestWorkRemains() {
				lastWork = k.time
			}
		}
		mustRun(t, cs)
		if len(grow.wakes) == 0 {
			t.Fatal("the loop never woke")
		}
		if last := grow.wakes[len(grow.wakes)-1]; last > lastWork {
			t.Errorf("gap %d: the loop woke at %d µs, after the last request work at %d µs", gap, last, lastWork)
		}
		if cs.requestWorkRemains() {
			t.Errorf("gap %d: the run ended with request work left", gap)
		}
		assertClusterINV1Conservation(t, cs, 10, noRejections, "a growing loop")
	}
	h := loopFixture(4, 0.5, spread(10, 100_000))
	h.config.Horizon = 2_000_000
	idle := &scriptLoop{first: 0, period: 300_000}
	mustHostLoop(t, h, 0, colocatedSpec, idle)
	mustRun(t, h)
	for _, w := range idle.wakes {
		if w > 2_000_000 {
			t.Errorf("a wake at %d µs, past the horizon", w)
		}
	}
}

// BC-4 (idempotence): setting the count it already has creates and removes nothing, including
// when some of the counted pods are Pending.
func TestControlLoop_TheSameCountAgainChangesNothing(t *testing.T) {
	cs := loopFixture(3, 0.5, spread(40, 100_000))
	var states []string
	l := &scriptLoop{first: 500_000, period: 500_000, script: func(now int64, s PoolSnapshot) []ReplicaCount {
		if now >= 1_000_000 {
			states = append(states, podStates(cs))
		}
		return []ReplicaCount{{Role: 0, Replicas: 5}} // 3 fit the node, 2 wait Pending
	}}
	mustHostLoop(t, cs, 0, colocatedSpec, l)
	mustRun(t, cs)
	if len(states) < 3 {
		t.Fatalf("%d wakes after the first count", len(states))
	}
	for i, s := range states {
		if s != states[0] {
			t.Errorf("wake %d after the first count: pods %s, want %s as after the first", i, s, states[0])
		}
	}
	if strings.Count(states[0], "Pending") != 2 {
		t.Errorf("pods %s: want 2 of the 5 Pending", states[0])
	}
	if n := len(cs.trace.ModelScales); n != 1 {
		t.Errorf("%d scale records, want the 1 of the first count", n)
	}
}

// BC-5: the count is the role's Pending, Loading and Ready pods: a scale-down below it cancels
// the newest Pending pod first, a scale-up while pods are Pending adds every pod the difference
// asks for, a loop may take the pool to zero (no minimum but its own), and a draining pod does
// not count.
func TestControlLoop_TheCountIsPendingLoadingAndReadyPods(t *testing.T) {
	cs := loopFixture(3, 0.5, spread(40, 100_000))
	l := &scriptLoop{first: 500_000, period: 500_000, script: atTimes(map[int64]int{500_000: 5, 1_000_000: 4, 1_500_000: 6, 2_500_000: 0})}
	mustHostLoop(t, cs, 0, colocatedSpec, l)
	mustRun(t, cs)
	count := func(s PoolSnapshot, st PodState) int {
		n := 0
		for _, p := range s.Roles[0].Pods {
			if p.State == st {
				n++
			}
		}
		return n
	}
	at := func(now int64) PoolSnapshot {
		for i, w := range l.wakes {
			if w == now {
				return l.snaps[i]
			}
		}
		t.Fatalf("no wake at %d", now)
		return PoolSnapshot{}
	}
	if s := at(1_000_000); count(s, PodPending) != 2 {
		t.Errorf("at 1 s: %d Pending, want 2 of the count of 5", count(s, PodPending))
	}
	if s := at(1_500_000); count(s, PodPending) != 1 || count(s, PodReady)+count(s, PodLoading) != 3 {
		t.Errorf("at 1.5 s, after a count of 4: %d Pending and %d placed, want the newest Pending pod cancelled", count(s, PodPending), count(s, PodReady)+count(s, PodLoading))
	}
	if s := at(2_000_000); count(s, PodPending) != 3 {
		t.Errorf("at 2 s, after a count of 6 with one pod Pending: %d Pending, want 3 (a count adds every pod it asks for)", count(s, PodPending))
	}
	final := l.snaps[len(l.snaps)-1]
	for _, p := range final.Roles[0].Pods {
		if p.State != PodDraining {
			t.Errorf("after a count of 0, pod %s is %v", p.ID, p.State)
		}
	}
	assertClusterINV1Conservation(t, cs, 40, cs.RejectedRequests(), "a loop scaling to zero")
}

// BC-6 (scale from zero): on a pool a loop scales, a request that finds no routable pod is held,
// but the hold starts no pod; when the loop raises the count the held request is served. Without
// the loop's scale-up it is rejected when the hold ends.
func TestControlLoop_TheHoldHoldsButStartsNoPod(t *testing.T) {
	run := func(upAt int64) (*ClusterSimulator, *sim.Request) {
		reqs := spread(4, 100_000)
		late := reqs[3]
		late.ArrivalTime = 5_000_000
		cs := loopFixture(4, 0.5, reqs)
		cs.config.ScaleFromZeroHoldUs = 3_000_000
		counts := map[int64]int{2_000_000: 0}
		if upAt > 0 {
			counts[upAt] = 1
		}
		mustHostLoop(t, cs, 0, colocatedSpec, &scriptLoop{first: 1_000_000, period: 1_000_000, script: atTimes(counts)})
		mustRun(t, cs)
		return cs, late
	}
	cs, late := run(6_000_000)
	m := cs.AggregatedMetrics()
	if m.CompletedRequests != 4 {
		t.Fatalf("%d of 4 completed; the held request must be served once the loop scales up", m.CompletedRequests)
	}
	if e2e := m.RequestE2Es[late.ID]; e2e < 1_000_000 {
		t.Errorf("the held request's end-to-end time is %.0f µs, want at least the second it waited for the loop", e2e)
	}
	for _, r := range cs.trace.ModelScales {
		if r.Trigger != "control_loop control_loops/stub#0" {
			t.Errorf("a pod was started by %q, not by the loop", r.Trigger)
		}
	}
	never, _ := run(0)
	if got := never.AggregatedMetrics().CompletedRequests; got != 3 {
		t.Errorf("with no scale-up %d completed, want 3: the hold must not start a pod itself", got)
	}
	assertClusterINV1Conservation(t, never, 4, never.RejectedRequests(), "held and rejected")
}

// BC-7: the snapshot holds each pod once, by its stable name, oldest first, Pending pods with no
// metrics and serving pods with what their engines published; a P/D pod keeps the name it had
// while Pending once its rank names its instance.
func TestControlLoop_SnapshotPodsAreStableAndOldestFirst(t *testing.T) {
	cs := pdScaleFixtureWith(4, 3, 3, spread(60, 100_000))
	roles := []PoolRole{PoolRolePrefill, PoolRoleDecode}
	l := &scriptLoop{first: 500_000, period: 500_000}
	l.script = func(now int64, s PoolSnapshot) []ReplicaCount {
		if now == 500_000 {
			return []ReplicaCount{{Role: PoolRoleDecode, Replicas: 3}} // room for 3 GPUs: 3 placed, 2 Pending
		}
		if now == 1_500_000 {
			return []ReplicaCount{{Role: PoolRolePrefill, Replicas: 1}} // frees a GPU for a Pending decode pod
		}
		return nil
	}
	mustHostLoop(t, cs, 0, ControlLoopSpec{Pool: "pd", Roles: roles, Controls: roles}, l)
	mustRun(t, cs)
	first := map[string]int{}
	seen := map[string]bool{}
	order := 0
	for i, s := range l.snaps {
		ids := map[string]bool{}
		for _, g := range s.Roles {
			last := -1
			for _, p := range g.Pods {
				if ids[p.ID] {
					t.Fatalf("snapshot %d lists pod %s twice", i, p.ID)
				}
				ids[p.ID] = true
				if _, ok := first[p.ID]; !ok {
					first[p.ID] = order
					order++
				}
				if first[p.ID] < last {
					t.Errorf("snapshot %d: pod %s is listed after a newer pod", i, p.ID)
				}
				last = first[p.ID]
				if (p.State == PodReady || p.State == PodDraining) != (p.Metrics != nil) {
					t.Errorf("snapshot %d: pod %s is %v with metrics %v", i, p.ID, p.State, p.Metrics)
				}
				if p.State == PodPending {
					seen["pending:"+p.ID] = true
				} else if seen["pending:"+p.ID] {
					seen["placed:"+p.ID] = true
				}
				if strings.Contains(p.ID, "-decode-r") || strings.Contains(p.ID, "-prefill-r") {
					t.Errorf("pod ID %s carries its rank", p.ID)
				}
			}
		}
	}
	placedAfterPending := false
	for k := range seen {
		if strings.HasPrefix(k, "placed:") {
			placedAfterPending = true
		}
	}
	if !placedAfterPending {
		t.Error("no Pending pod was placed under the same ID: the case does not exercise the rank's ID")
	}
}

// BC-8: start-up refusals, each naming the loop: the built-in model autoscaler on the same pool,
// data-parallel replicas, encode pods, no node pools, node pools of two GPU types, roles the
// cluster's pods do not have, a role the pool does not have, a role controlled twice, and a pool
// declared otherwise than the loops before.
func TestControlLoop_StartUpRefusals(t *testing.T) {
	for name, c := range map[string]struct {
		edit func(*DeploymentConfig)
		spec ControlLoopSpec
		want string
	}{
		"model autoscaler": {func(d *DeploymentConfig) { d.ModelAutoscalerIntervalUs = 1_000_000 }, colocatedSpec, "built-in model-autoscaler"},
		"dp":               {func(d *DeploymentConfig) { d.DPLockstepRanks = 2 }, colocatedSpec, "data-parallel"},
		"encode":           {func(d *DeploymentConfig) { d.EncodeInstances = 1 }, colocatedSpec, "encode"},
		"no node pools":    {func(d *DeploymentConfig) { d.NodePools = nil }, colocatedSpec, "no node pools"},
		"two GPU types": {func(d *DeploymentConfig) {
			d.NodePools = append(d.NodePools, NodePoolConfig{Name: "q", GPUType: "H100", GPUsPerNode: 1, MaxNodes: 1, GPUMemoryGiB: 80})
		}, colocatedSpec, "GPU types"},
		"P/D roles":           {nil, ControlLoopSpec{Pool: "llama", Roles: []PoolRole{PoolRoleDecode}, Controls: []PoolRole{PoolRoleDecode}}, "cluster's pods have roles [prefill-decode]"},
		"uncontrolled role":   {nil, ControlLoopSpec{Pool: "llama", Roles: []PoolRole{0}, Controls: []PoolRole{PoolRoleDecode}}, `role "decode" of pool "llama", which has roles`},
		"no role":             {nil, ControlLoopSpec{Pool: "llama", Roles: []PoolRole{0}}, "controls no role"},
		"no pool name":        {nil, ControlLoopSpec{Roles: []PoolRole{0}, Controls: []PoolRole{0}}, "no name"},
		"push":                {func(d *DeploymentConfig) { d.PDPush = true }, colocatedSpec, "push-model"},
		"shared beside P/D":   {func(d *DeploymentConfig) { d.PrefillInstances, d.SharedInstances = 1, 1 }, colocatedSpec, "has prefill-decode pods"},
		"shared only":         {func(d *DeploymentConfig) { d.SharedInstances = 2 }, colocatedSpec, "has prefill-decode pods"},
		"started":             {nil, colocatedSpec, "already started"},
		"second loop, a role": {nil, colocatedSpec, "both control role"},
		"second loop, a pool": {nil, ControlLoopSpec{Pool: "other", Roles: []PoolRole{0}, Controls: []PoolRole{0}}, "one pool"},
	} {
		t.Run(name, func(t *testing.T) {
			cs := loopFixture(4, 0.5, nil)
			if c.edit != nil {
				c.edit(&cs.config)
				if cs.config.ModelAutoscalerIntervalUs == 0 && cs.config.NodePools == nil {
					cs.placement = nil
				}
			}
			switch name {
			case "started":
				cs.hasRun = true
			case "second loop, a role", "second loop, a pool":
				mustHostLoop(t, cs, 0, colocatedSpec, &scriptLoop{period: 1})
			}
			_, err := hostLoop(t, cs, 1, c.spec, &scriptLoop{period: 1})
			if err == nil || !strings.Contains(err.Error(), c.want) || !strings.Contains(err.Error(), "control_loops/stub#1") && name != "second loop, a role" {
				t.Errorf("err = %v, want a refusal naming the loop and saying %q", err, c.want)
			}
		})
	}
}

// BC-9: a count for a role the loop does not control, a negative count and two counts for one
// role in one wake each end the run with an error naming the loop; so does a failing wake.
func TestControlLoop_RunTimeRefusals(t *testing.T) {
	roles := []PoolRole{PoolRolePrefill, PoolRoleDecode}
	for name, c := range map[string]struct {
		counts []ReplicaCount
		err    error
		want   string
	}{
		"uncontrolled": {[]ReplicaCount{{Role: PoolRolePrefill, Replicas: 1}}, nil, `sets role "prefill" of pool "pd", which the loop does not control`},
		"negative":     {[]ReplicaCount{{Role: PoolRoleDecode, Replicas: -1}}, nil, "a count is not negative"},
		"twice":        {[]ReplicaCount{{Role: PoolRoleDecode, Replicas: 1}, {Role: PoolRoleDecode, Replicas: 2}}, nil, "actions 0 and 1 both set"},
		"failing":      {nil, fmt.Errorf("boom"), "boom"},
	} {
		t.Run(name, func(t *testing.T) {
			cs := pdScaleFixtureWith(4, 2, 8, spread(5, 100_000))
			l := &scriptLoop{first: 100_000, period: 100_000, err: c.err, script: func(int64, PoolSnapshot) []ReplicaCount { return c.counts }}
			mustHostLoop(t, cs, 0, ControlLoopSpec{Pool: "pd", Roles: roles, Controls: []PoolRole{PoolRoleDecode}}, l)
			err := cs.Run()
			if err == nil || !strings.Contains(err.Error(), c.want) || !strings.Contains(err.Error(), "plugin control_loops/stub#0: Wake") {
				t.Errorf("err = %v, want the run to end naming the loop and saying %q", err, c.want)
			}
		})
	}
}

// BC-10 (no-op): a hosted loop that returns no count changes no request's outcome and no pod;
// with no loop hosted the cluster has no pool for loops.
func TestControlLoop_AnIdleLoopChangesNothing(t *testing.T) {
	plain := loopFixture(4, 0.5, spread(30, 100_000))
	mustRun(t, plain)
	if plain.loops != nil || plain.plugins != nil {
		t.Error("a cluster with no loop hosts a pool for loops")
	}
	idle := loopFixture(4, 0.5, spread(30, 100_000))
	l := &scriptLoop{first: 0, period: 100_000}
	mustHostLoop(t, idle, 0, colocatedSpec, l)
	mustRun(t, idle)
	if len(l.wakes) == 0 {
		t.Fatal("the idle loop never woke")
	}
	a, b := idle.AggregatedMetrics(), plain.AggregatedMetrics()
	if !reflect.DeepEqual(a.RequestE2Es, b.RequestE2Es) || a.CompletedRequests != b.CompletedRequests || idle.Clock() != plain.Clock() {
		t.Error("an idle loop changed the run")
	}
	if podStates(idle) != podStates(plain) {
		t.Errorf("pods %s with an idle loop, %s without", podStates(idle), podStates(plain))
	}
}

// BC-11 (INV-6, INV-1): two runs of a loop scaling at random give the same wakes, pods and
// requests, and every request is accounted for.
func TestControlLoop_RandomCountsAreDeterministicAndConserve(t *testing.T) {
	run := func(seed int64) ([]string, *ClusterSimulator) {
		cs := loopFixture(4, 0.3, spread(60, 70_000))
		var log []string
		rng := rand.New(rand.NewSource(seed))
		l := &scriptLoop{first: 200_000, period: 300_000, script: func(now int64, s PoolSnapshot) []ReplicaCount {
			n := rng.Intn(7)
			log = append(log, fmt.Sprintf("%d set %d: %s", now, n, podStates(cs)))
			return []ReplicaCount{{Role: 0, Replicas: n}}
		}}
		mustHostLoop(t, cs, 0, colocatedSpec, l)
		mustRun(t, cs)
		return log, cs
	}
	for seed := int64(1); seed <= 6; seed++ {
		a, csA := run(seed)
		b, _ := run(seed)
		if !slices.Equal(a, b) {
			t.Errorf("seed %d: two runs differ", seed)
		}
		assertClusterINV1Conservation(t, csA, 60, csA.RejectedRequests(), fmt.Sprintf("seed %d", seed))
		if err := csA.placement.VerifyConservation(); err != nil {
			t.Errorf("seed %d: GPU conservation: %v", seed, err)
		}
	}
}

// The trace records each wake with its view's counts by state and the counts the loop returned.
func TestControlLoop_TraceRecordsEachWake(t *testing.T) {
	cs := loopFixture(4, 0.5, spread(10, 100_000))
	mustHostLoop(t, cs, 0, colocatedSpec, &scriptLoop{first: 500_000, period: 500_000, script: atTimes(map[int64]int{500_000: 3})})
	mustRun(t, cs)
	w := cs.trace.ControlLoopWakes
	if len(w) == 0 {
		t.Fatal("no wake recorded")
	}
	want := trace.ControlLoopWakeRecord{Clock: 500_000, Loop: "control_loops/stub#0",
		Pools:   []trace.ControlLoopPoolSummary{{Pool: "llama", Role: "prefill-decode", Ready: 2}},
		Actions: []trace.ControlLoopActionRecord{{Pool: "llama", Role: "prefill-decode", Replicas: 3}}}
	if !reflect.DeepEqual(w[0], want) {
		t.Errorf("first wake %+v, want %+v", w[0], want)
	}
	if len(w) > 1 && (w[1].Pools[0].Ready+w[1].Pools[0].Loading != 3 || w[1].Actions != nil) {
		t.Errorf("second wake %+v, want 3 pods and no action", w[1])
	}
}

// A per-role scale-down of a counted actuator drains that role only; the built-in actuator still
// refuses one (#2969).
func TestCountActuator_PerRoleScaleDownDrainsItsRole(t *testing.T) {
	for _, c := range []struct {
		role                    PoolRole
		wantPrefill, wantDecode int
	}{{PoolRolePrefill, 1, 1}, {PoolRoleDecode, 2, 0}} {
		cs := pdScaleFixture(4, 2, 8) // 2 prefill pods (instance_0, instance_1), 1 decode (instance_2)
		cs.gateway = newDefaultGateway()
		if err := newCountActuator(cs).Apply([]ScaleDecision{scaleUp(c.role, -1)}); err != nil {
			t.Fatal(err)
		}
		if p, d := len(placedOfActive(cs, PoolRolePrefill)), len(placedOfActive(cs, PoolRoleDecode)); p != c.wantPrefill || d != c.wantDecode {
			t.Errorf("a %s scale-down of 1: %d prefill and %d decode pods active, want %d and %d", pdRoleName(c.role), p, d, c.wantPrefill, c.wantDecode)
		}
	}
	co := loopFixture(4, 0, nil)
	if err := newCountActuator(co).Apply([]ScaleDecision{{ModelID: "test-model", Variant: NewVariantSpec("A100", 1), Delta: -1, Role: PoolRoleDecode}}); err == nil ||
		!strings.Contains(err.Error(), "the deployment has no prefill/decode pools") {
		t.Errorf("a counted decision naming a role of a colocated deployment: err = %v", err)
	}
}

// The snapshot maps each instance state to a loop's pod state, lists a Pending placement as
// Pending, leaves a terminated pod out, gives metrics to serving pods only, and counts Pending,
// Loading and Ready pods but not Draining ones.
func TestControlLoop_SnapshotStatesAndCount(t *testing.T) {
	d := newTestDeploymentConfig(5)
	d.Model = "test-model"
	d.InstanceLifecycle = InstanceLifecycleConfig{WarmStartInitialInstances: true}
	d.NodePools = []NodePoolConfig{{Name: "p", GPUType: "A100", GPUsPerNode: 5, InitialNodes: 1, MaxNodes: 1, GPUMemoryGiB: 80}}
	cs := newTestCluster(d, NewSliceRequestSource(nil), nil)
	mustHostLoop(t, cs, 0, colocatedSpec, &scriptLoop{period: 1})
	for i, st := range []sim.InstanceState{sim.InstanceStateLoading, sim.InstanceStateActive, sim.InstanceStateWarmingUp, sim.InstanceStateDraining, sim.InstanceStateTerminated} {
		cs.instances[i].State = st
	}
	cs.placement.AddPendingAt("autoscale-test-model-000001", "test-model", "A100", 1, 1, cs.config.InstanceConfig, 0)
	got := map[string]string{}
	var order []string
	for _, p := range cs.loops.snapshot(0).Roles[0].Pods {
		got[p.ID] = fmt.Sprintf("%d %t", p.State, p.Metrics != nil)
		order = append(order, p.ID)
	}
	want := map[string]string{
		"instance_0": fmt.Sprintf("%d false", PodLoading), "instance_1": fmt.Sprintf("%d true", PodReady),
		"instance_2": fmt.Sprintf("%d true", PodReady), "instance_3": fmt.Sprintf("%d true", PodDraining),
		"autoscale-test-model-000001": fmt.Sprintf("%d false", PodPending),
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("pods %v, want %v", got, want)
	}
	if w := []string{"instance_0", "instance_1", "instance_2", "instance_3", "autoscale-test-model-000001"}; !slices.Equal(order, w) {
		t.Errorf("order %v, want %v (creation order)", order, w)
	}
	if n := cs.loops.replicas(0); n != 4 {
		t.Errorf("count %d, want 4: Pending, Loading and two Ready, not the Draining pod", n)
	}
}

// Startup pods are listed by their number, not by the text of their IDs (instance_10 after
// instance_9).
func TestControlLoop_StartupPodsAreListedByNumber(t *testing.T) {
	d := newTestDeploymentConfig(11)
	d.Model = "test-model"
	d.InstanceLifecycle = InstanceLifecycleConfig{WarmStartInitialInstances: true}
	d.NodePools = []NodePoolConfig{{Name: "p", GPUType: "A100", GPUsPerNode: 16, InitialNodes: 1, MaxNodes: 1, GPUMemoryGiB: 80}}
	cs := newTestCluster(d, NewSliceRequestSource(nil), nil)
	mustHostLoop(t, cs, 0, colocatedSpec, &scriptLoop{period: 1})
	pods := cs.loops.snapshot(0).Roles[0].Pods
	for i, p := range pods {
		if p.ID != fmt.Sprintf("instance_%d", i) {
			t.Fatalf("pod %d is %s, want instance_%d", i, p.ID, i)
		}
	}
}

// A loop is woken while requests are in flight after the last arrival, and retired only once
// they end: a burst that arrives at once keeps the loop awake while it is served.
func TestControlLoop_WakesWhileRequestsAreInFlight(t *testing.T) {
	cs := loopFixture(4, 0.5, spread(80, 10))
	l := &scriptLoop{first: 5_000, period: 5_000}
	mustHostLoop(t, cs, 0, colocatedSpec, l)
	var lastLive int64
	cs.observePop = func(k eventKey) {
		if len(cs.liveRequests) > 0 {
			lastLive = k.time
		}
	}
	mustRun(t, cs)
	if len(l.wakes) == 0 || l.wakes[len(l.wakes)-1] < 800 {
		t.Fatalf("wakes %v: the loop must wake after the last arrival at 790 µs while requests are served", l.wakes)
	}
	if last := l.wakes[len(l.wakes)-1]; lastLive-last > l.period {
		t.Errorf("the loop last woke at %d µs, but requests were in flight until %d µs", last, lastLive)
	}
}

func placedOfActive(cs *ClusterSimulator, role PoolRole) []*InstanceSimulator {
	var out []*InstanceSimulator
	for _, inst := range placedOf(cs, role) {
		if inst.State == sim.InstanceStateActive {
			out = append(out, inst)
		}
	}
	return out
}

// Retire and CheckStatus, the plugin host's seam rules: a retired instance is never woken again
// and its Status is not read; a seam's Status rule breach ends the run naming the instance.
func TestPluginHost_RetireAndSeamStatusRule(t *testing.T) {
	cs := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(newTestRequests(5)), nil)
	var reads int
	st := &stubInst{next: func(s *stubInst, now int64) plugin.Status {
		reads++
		return plugin.Status{NextWake: now + 100, HasWake: true}
	}}
	hostStubWith(t, cs, stubSeam("s"), 0, st, func(h *HostedPlugin[stubPlugin, struct{}], now int64) (bool, error) {
		if now >= 300 {
			h.Retire()
			return false, nil
		}
		return stubWake(h, now)
	})
	mustRun(t, cs)
	if !slices.Equal(st.wakes, []int64{100, 200}) {
		t.Errorf("wakes %v, want 100 and 200, then the wake at 300 retires it", st.wakes)
	}
	if reads != 3 {
		t.Errorf("%d Status reads, want 3 (the start and two wakes); none after retiring", reads)
	}

	bad := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(newTestRequests(5)), nil)
	b := hostStub(t, bad, stubSeam("s"), 0, &stubInst{st: plugin.Status{NextWake: 100, HasWake: true, Held: "x"}})
	b.CheckStatus(func(call string, now int64, st plugin.Status) error {
		if st.Held != "" {
			return fmt.Errorf("seam rule: no held work")
		}
		return nil
	})
	if err := bad.Run(); err == nil || !strings.Contains(err.Error(), "seam rule: no held work") || !strings.Contains(err.Error(), "plugin s/stub#0: Status") {
		t.Errorf("err = %v, want the seam's rule breach naming the instance", err)
	}
}

// podsOf is "id:state" of each pod of role in s, in the order listed.
func podsOf(s PoolSnapshot, role PoolRole) string {
	var out []string
	for _, g := range s.Roles {
		if g.Role == role {
			for _, p := range g.Pods {
				out = append(out, fmt.Sprintf("%s:%d", p.ID, p.State))
			}
		}
	}
	return strings.Join(out, " ")
}

// snapAt is the snapshot l was handed at its wake at now.
func snapAt(t *testing.T, l *scriptLoop, now int64) PoolSnapshot {
	t.Helper()
	for i, w := range l.wakes {
		if w == now {
			return l.snaps[i]
		}
	}
	t.Fatalf("no wake at %d µs (wakes %v)", now, l.wakes)
	return PoolSnapshot{}
}

// BC-5a: a counted scale-down removes pods in a ReplicaSet's order: Pending, then pods not yet
// ready, then ready ones, each newest first in creation order. Pods that have not
// loaded are removed at once, so a count of 0 holds after one wake even while pods load, and a
// removed pod's load completing later changes nothing.
func TestControlLoop_ScaleDownOrder(t *testing.T) {
	cs := loopFixture(4, 5, spread(60, 100_000))
	ready := PodReady
	l := &scriptLoop{first: 500_000, period: 500_000, script: atTimes(map[int64]int{500_000: 4, 1_000_000: 2, 1_500_000: 4, 2_000_000: 0})}
	mustHostLoop(t, cs, 0, colocatedSpec, l)
	mustRun(t, cs)
	if got, want := podsOf(snapAt(t, l, 1_500_000), 0), fmt.Sprintf("instance_0:%d instance_1:%d", ready, ready); got != want {
		t.Errorf("after 4 -> 2 with two pods loading: %s, want the two ready pods kept (%s)", got, want)
	}
	for _, p := range snapAt(t, l, 2_500_000).Roles[0].Pods {
		if p.State != PodDraining {
			t.Errorf("one wake after a count of 0 with pods loading, pod %s is %d", p.ID, p.State)
		}
	}

	// All loading: every startup pod loads for 5 s; a count of 0 removes them all at once.
	cold := loopFixture(4, 5, spread(60, 100_000))
	cold.config.InstanceLifecycle.WarmStartInitialInstances = false
	cold = newTestCluster(cold.config, NewSliceRequestSource(spread(60, 100_000)), nil)
	lc := &scriptLoop{first: 500_000, period: 500_000, script: atTimes(map[int64]int{500_000: 0})}
	mustHostLoop(t, cold, 0, colocatedSpec, lc)
	mustRun(t, cold)
	if got := podsOf(snapAt(t, lc, 1_000_000), 0); got != "" {
		t.Errorf("one wake after a count of 0 with every pod loading: %s, want none", got)
	}
	if got := podsOf(lc.snaps[len(lc.snaps)-1], 0); got != "" {
		t.Errorf("after the removed pods' load time: %s, want none", got)
	}

	// Ready pods go newest first in creation order, not by the text of their IDs.
	act := loopFixture(4, 0, spread(60, 100_000))
	la := &scriptLoop{first: 500_000, period: 500_000, script: atTimes(map[int64]int{500_000: 3, 1_000_000: 2})}
	mustHostLoop(t, act, 0, colocatedSpec, la)
	mustRun(t, act)
	got := podsOf(snapAt(t, la, 1_500_000), 0)
	if want := fmt.Sprintf("instance_0:%d instance_1:%d", ready, ready); got != want {
		t.Errorf("after 3 -> 2 with every pod ready: %s, want the added pod, the newest, removed (%s)", got, want)
	}
}

// BC-5b: in a P/D pool, a startup pod that waits for a node (queued with no role) counts in its
// pool's role and is the first a scale-down of that role removes: a prefill count of 1 cancels the
// Pending prefill pod and keeps the serving one, and a decode count of 0 with only a Pending
// decode pod cancels it.
func TestControlLoop_PDScaleDownCancelsAPendingStartupPod(t *testing.T) {
	cs := pdScaleFixtureWith(4, 4, 1, spread(30, 100_000)) // room for one pod: instance_0 placed, instance_1 and instance_2 Pending
	roles := []PoolRole{PoolRolePrefill, PoolRoleDecode}
	l := &scriptLoop{first: 500_000, period: 500_000, script: func(now int64, _ PoolSnapshot) []ReplicaCount {
		if now == 500_000 {
			return []ReplicaCount{{Role: PoolRolePrefill, Replicas: 1}, {Role: PoolRoleDecode, Replicas: 0}}
		}
		return nil
	}}
	mustHostLoop(t, cs, 0, ControlLoopSpec{Pool: "pd", Roles: roles, Controls: roles}, l)
	if err := cs.Run(); err != nil {
		t.Fatal(err)
	}
	if got := podsOf(snapAt(t, l, 500_000), PoolRolePrefill); got != fmt.Sprintf("instance_0:%d instance_1:%d", PodReady, PodPending) {
		t.Fatalf("prefill before: %s, want instance_0 ready and instance_1 Pending", got)
	}
	after := snapAt(t, l, 1_000_000)
	if got := podsOf(after, PoolRolePrefill); got != fmt.Sprintf("instance_0:%d", PodReady) {
		t.Errorf("prefill after a count of 1: %s, want instance_0 kept ready and the Pending pod cancelled", got)
	}
	if got := podsOf(after, PoolRoleDecode); got != "" {
		t.Errorf("decode after a count of 0: %s, want the Pending pod cancelled", got)
	}
}

// BC-5c: a counted pod reserves its whole parallel layout (GPUFootprint), as a startup pod does,
// so a node holds as many added pods as startup ones.
func TestControlLoop_AnAddedPodReservesItsLayout(t *testing.T) {
	cs := loopFixture(8, 0, spread(40, 100_000))
	cs.config.GPUs = 2 // a layout of 2 GPUs at tp 1 (pp 2, say)
	cs = newTestCluster(cs.config, NewSliceRequestSource(spread(40, 100_000)), nil)
	l := &scriptLoop{first: 500_000, period: 500_000, script: atTimes(map[int64]int{500_000: 5})}
	mustHostLoop(t, cs, 0, colocatedSpec, l)
	mustRun(t, cs)
	s := snapAt(t, l, 1_000_000)
	if n := strings.Count(podsOf(s, 0), fmt.Sprintf(":%d", PodPending)); n != 1 {
		t.Errorf("pods %s: a node of 8 GPUs holds 4 pods of 2 GPUs, so 1 of 5 waits Pending", podsOf(s, 0))
	}
	if err := cs.placement.VerifyConservation(); err != nil {
		t.Errorf("GPU conservation: %v", err)
	}
}

// BC-10a: a count the actuator cannot reach (a pod no node pool's shape can hold) ends the run
// naming the loop, and the trace records no change that did not happen; a change that did is
// recorded with the count before and after.
func TestControlLoop_ACountThatCannotBeAppliedEndsTheRun(t *testing.T) {
	cs := loopFixture(2, 0, spread(20, 100_000))
	cs.config.GPUs = 3 // no node of 2 GPUs, nor two of them, holds 3
	cs = newTestCluster(cs.config, NewSliceRequestSource(spread(20, 100_000)), nil)
	mustHostLoop(t, cs, 0, colocatedSpec, &scriptLoop{first: 500_000, period: 500_000, script: atTimes(map[int64]int{500_000: 3})})
	err := cs.Run()
	if err == nil || !strings.Contains(err.Error(), `control loop control_loops/stub#0 set role "prefill-decode" of pool "llama" to 3 replicas, and the pool holds 2`) {
		t.Errorf("err = %v, want the run to end naming the loop and the count it holds", err)
	}
	if err != nil && strings.Contains(err.Error(), "<nil>") {
		t.Errorf("err = %v formats a nil cause", err)
	}
	if n := len(cs.trace.ModelScales); n != 0 {
		t.Errorf("%d scale records for a count that changed nothing: %+v", n, cs.trace.ModelScales)
	}
	ok := loopFixture(4, 0, spread(20, 100_000))
	mustHostLoop(t, ok, 0, colocatedSpec, &scriptLoop{first: 500_000, period: 500_000, script: atTimes(map[int64]int{500_000: 3})})
	mustRun(t, ok)
	if r := ok.trace.ModelScales; len(r) != 1 || r[0].Delta != 1 || r[0].OldReplicas != 2 || r[0].NewReplicas != 3 {
		t.Errorf("scale records %+v, want one of +1 from 2 to 3", r)
	}
}

// BC-5d: a WarmingUp pod already serves, so a counted scale-down ranks it with the Active ones and
// drains it only when it is the newest of them: 2 -> 1 with an older WarmingUp pod and a newer
// Active one drains the Active one. A Loading pod, not yet ready, goes before both.
func TestCountActuator_WarmingUpPodsRankAsReady(t *testing.T) {
	cs := loopFixture(4, 0, nil)
	cs.config.InstanceLifecycle.WarmUpRequestCount = 5
	cs.gateway = newDefaultGateway()
	cs.instances[0].State = sim.InstanceStateWarmingUp
	if err := newCountActuator(cs).Apply([]ScaleDecision{{ModelID: "test-model", Variant: NewVariantSpec("A100", 1), Delta: -1}}); err != nil {
		t.Fatal(err)
	}
	if s0, s1 := cs.instances[0].State, cs.instances[1].State; s0 != sim.InstanceStateWarmingUp || !left(cs.instances[1]) {
		t.Errorf("instance_0 (WarmingUp, older) %s and instance_1 (Active, newer) %s: want the newer drained", s0, s1)
	}
	// A pod still loading goes before a ready one, even a newer one.
	lo := loopFixture(4, 0, nil)
	lo.gateway = newDefaultGateway()
	lo.instances[0].State = sim.InstanceStateLoading
	if err := newCountActuator(lo).Apply([]ScaleDecision{{ModelID: "test-model", Variant: NewVariantSpec("A100", 1), Delta: -1}}); err != nil {
		t.Fatal(err)
	}
	if s0, s1 := lo.instances[0].State, lo.instances[1].State; s0 != sim.InstanceStateTerminated || s1 != sim.InstanceStateActive {
		t.Errorf("instance_0 (Loading, older) %s and instance_1 (Active, newer) %s: want the loading pod removed", s0, s1)
	}
}

// A pod's load completing after its removal is ignored only in a run with control loops, whose
// scale-down removes pods that are still loading; elsewhere it is still an INV-14 breach.
func TestControlLoop_ALoadAfterRemovalIsIgnoredOnlyUnderLoops(t *testing.T) {
	for _, loops := range []bool{false, true} {
		cs := loopFixture(4, 0, nil)
		if loops {
			mustHostLoop(t, cs, 0, colocatedSpec, &scriptLoop{period: 1})
		}
		cs.instances[0].State = sim.InstanceStateTerminated
		panicked := func() (p bool) {
			defer func() { p = recover() != nil }()
			(&InstanceLoadedEvent{instanceID: cs.instances[0].ID()}).Execute(cs)
			return false
		}()
		if panicked == loops {
			t.Errorf("with loops %t: the load of a terminated pod panicked %t", loops, panicked)
		}
	}
}
