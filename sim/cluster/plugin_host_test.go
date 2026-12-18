package cluster

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// The plugin host's tests (#2888 H4) use stub seams: a seam here is only a plugin.Seam and a
// PluginSeam, and a stub instance's wake and Status answers are functions of the test.

// stubPlugin is the stub seams' instance interface: H1's Finisher, H4's Hosted and a wake.
type stubPlugin interface {
	plugin.Finisher[struct{}]
	plugin.Hosted
	Wake(now int64) (acted bool, err error)
}

// stubInst is a stub instance. With no onWake its wake does nothing; with no next its Status is
// st.
type stubInst struct {
	onWake func(s *stubInst, now int64) (bool, error)
	next   func(s *stubInst, now int64) plugin.Status
	st     plugin.Status
	wakes  []int64
	log    *[]string // shared wake log of several stubs: "<id>@<time>"
	id     plugin.InstanceID
}

func (s *stubInst) Wake(now int64) (bool, error) {
	s.wakes = append(s.wakes, now)
	if s.log != nil {
		*s.log = append(*s.log, fmt.Sprintf("%s@%d", s.id, now))
	}
	if s.onWake != nil {
		return s.onWake(s, now)
	}
	return false, nil
}

func (s *stubInst) Status(now int64) plugin.Status {
	if s.next != nil {
		return s.next(s, now)
	}
	return s.st
}

func (s *stubInst) Finish() (struct{}, error) { return struct{}{}, nil }

// stubWake is the stub seams' WakeFunc: one Wake call into the plugin.
func stubWake(hp *HostedPlugin[stubPlugin, struct{}], now int64) (bool, error) {
	var acted bool
	err := hp.Call("Wake", func(p stubPlugin) error {
		var err error
		acted, err = p.Wake(now)
		return err
	})
	return acted, err
}

// stubSeam is a stub seam's statement: wakes in the scaling-tick class, senders after the
// autoscaler's, as #2826's are.
func stubSeam(name string) PluginSeam {
	return PluginSeam{Name: name, WakeClass: 8, WakeCall: "Wake", Senders: SendersAfterAutoscaler}
}

// hostStub builds st as the plugin "stub" at position pos of seam through H1's registry, with its
// streams, and hosts it on cs.
func hostStub(t *testing.T, cs *ClusterSimulator, seam PluginSeam, pos int, st *stubInst) *HostedPlugin[stubPlugin, struct{}] {
	t.Helper()
	return hostStubWith(t, cs, seam, pos, st, stubWake)
}

// hostStubWith is hostStub with the seam's wake function wake.
func hostStubWith(t *testing.T, cs *ClusterSimulator, seam PluginSeam, pos int, st *stubInst, wake WakeFunc[stubPlugin, struct{}]) *HostedPlugin[stubPlugin, struct{}] {
	t.Helper()
	reg := plugin.NewSeam[stubPlugin, struct{}, struct{}, struct{}](seam.Name, nil)
	reg.Register("stub", func(plugin.Build[struct{}]) (stubPlugin, error) { return st, nil }, struct{}{})
	id := plugin.InstanceID{Seam: seam.Name, Name: "stub", Position: pos}
	st.id = id
	in, err := reg.New("stub", pos, nil, PluginStreams(42, id), struct{}{})
	if err != nil {
		t.Fatal(err)
	}
	hp, err := HostPlugin[stubPlugin, struct{}](cs, seam, in, wake)
	if err != nil {
		t.Fatal(err)
	}
	return hp
}

// periodic answers a wake every period µs: the first multiple of period after now.
func periodic(period int64, held string, progress func(s *stubInst) uint64) func(s *stubInst, now int64) plugin.Status {
	return func(s *stubInst, now int64) plugin.Status {
		var p uint64
		if progress != nil {
			p = progress(s)
		}
		return plugin.Status{NextWake: (now/period + 1) * period, HasWake: true, Held: held, Progress: p}
	}
}

// pokeEvent is a test's cluster event: it runs fn at its time and class.
type pokeEvent struct {
	at    int64
	class int
	fn    func()
}

func (e *pokeEvent) Timestamp() int64            { return e.at }
func (e *pokeEvent) Priority() int               { return e.class }
func (e *pokeEvent) Execute(_ *ClusterSimulator) { e.fn() }

func isPluginSender(s senderID) bool {
	return s >= 0 && s < senderFirstInstance && s%senderSlot != 0
}

// BC-1: senders are assigned by placement, then seam name, then position, whatever order the
// instances were hosted in; two seams after the same built-in sender sit in seam-name order, and
// every plugin sender sits between its anchor and the next built-in sender.
func TestPluginHost_SenderOrder(t *testing.T) {
	cs := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(nil), nil)
	var log []string
	at1000 := func(s *stubInst, now int64) plugin.Status {
		if len(s.wakes) == 0 {
			return plugin.Status{NextWake: 1000, HasWake: true, Held: "first wake"}
		}
		return plugin.Status{Progress: 1}
	}
	router := PluginSeam{Name: "gamma", WakeClass: 8, WakeCall: "Wake", Senders: SendersAfterRouter}
	stubs := map[string]*stubInst{}
	host := func(seam PluginSeam, pos int) {
		st := &stubInst{next: at1000, log: &log}
		hp := hostStub(t, cs, seam, pos, st)
		stubs[hp.ID().String()] = st
	}
	// Hosted in an order that is neither the seam-name nor the position order.
	host(stubSeam("beta"), 1)
	host(stubSeam("beta"), 0)
	host(router, 0)
	host(stubSeam("alpha"), 0)
	mustRun(t, cs)

	want := []string{"gamma/stub#0@1000", "alpha/stub#0@1000", "beta/stub#0@1000", "beta/stub#1@1000"}
	if !reflect.DeepEqual(log, want) {
		t.Fatalf("wake order %v, want %v", log, want)
	}
	ids := map[string]senderID{}
	for _, s := range cs.plugins.slots {
		ids[s.id.String()] = s.sender.id
	}
	if g := ids["gamma/stub#0"]; g <= senderRouter || g >= senderKVConnector {
		t.Errorf("gamma's sender %d is not between the router's %d and the KV connector's %d", g, senderRouter, senderKVConnector)
	}
	for _, id := range []string{"alpha/stub#0", "beta/stub#0", "beta/stub#1"} {
		if s := ids[id]; s <= senderAutoscaler || s >= senderAutoscaler+senderSlot || s >= senderFirstInstance {
			t.Errorf("%s's sender %d is not after the autoscaler's %d and before the next built-in sender", id, s, senderAutoscaler)
		}
	}
	if ids["alpha/stub#0"] >= ids["beta/stub#0"] || ids["beta/stub#0"] >= ids["beta/stub#1"] {
		t.Errorf("senders %v are not in seam-name, then position order", ids)
	}
}

// runDigest runs stock scenarios, with setup hosting what it hosts, and digests the order of
// every event the loop took from a built-in sender, the final clock and the aggregated metrics.
// The scenarios: colocated; P/D; colocated behind a gateway with a daemon background tick (as the
// router's metrics loop); and a model autoscaler ticking every 2 ms that scales up once into a
// node the cluster autoscaler provisions, so its ticks (class 8) tie with plugin wakes.
func runDigest(t *testing.T, setup func(t *testing.T, cs *ClusterSimulator)) string {
	t.Helper()
	h := sha256.New()
	run := func(name string, cfg DeploymentConfig, reqs []*sim.Request, prep func(cs *ClusterSimulator)) {
		cs := newTestCluster(cfg, NewSliceRequestSource(reqs), nil)
		if prep != nil {
			prep(cs)
		}
		classes := map[int]int{}
		cs.observePop = func(k eventKey) {
			if !isPluginSender(k.sender) {
				classes[k.class]++
				_, _ = fmt.Fprintf(h, "%s pop %+v\n", name, k)
			}
		}
		if setup != nil {
			setup(t, cs)
		}
		mustRun(t, cs)
		m, err := json.Marshal(cs.AggregatedMetrics())
		if err != nil {
			t.Fatal(err)
		}
		_, _ = fmt.Fprintf(h, "%s clock %d metrics %s\n", name, cs.clock, m)
		// Non-vacuity: each scenario does what it is there for.
		switch name {
		case "ticking gateway":
			if classes[PriorityGatewayBackground] == 0 {
				t.Fatalf("%s: no daemon background tick ran", name)
			}
		case "autoscaler":
			if classes[8] == 0 || len(cs.instances) != 3 {
				t.Fatalf("%s: %d ticks, %d instances; want ticks and the scaled-up third replica", name, classes[8], len(cs.instances))
			}
		}
	}
	run("colocated", newTestDeploymentConfig(3), newTestRequests(24), nil)
	run("pd", newTestDisaggDeploymentConfig(4, 2, 2), newTestRequests(16), nil)
	run("ticking gateway", newTestDeploymentConfig(2), newTestRequests(12), func(cs *ClusterSimulator) {
		cs.SetGateway(&fakeGateway{bgTickUs: 300})
	})
	scaled := newTestDeploymentConfig(2)
	scaled.Model = "test-model"
	scaled.ModelAutoscalerIntervalUs = 2000
	scaled.NodePools = []NodePoolConfig{{Name: "p", GPUType: "A100", GPUsPerNode: 2, InitialNodes: 1, MaxNodes: 2,
		GPUMemoryGiB: 80, ProvisioningDelay: DelaySpec{Mean: 1}}}
	scaled.ClusterAutoscaler = ClusterAutoscalerConfig{Policy: ClusterAutoscalerPendingDriven,
		PendingDrivenConfig: PendingDrivenConfig{PendingThresholdUs: 5000}}
	run("autoscaler", scaled, newTestRequests(8), func(cs *ClusterSimulator) {
		cs.autoscaler = newTestPipeline(&countingCollector{}, &nopAnalyzer{}, &scaleUpOnce{}, NewDirectActuator(cs))
	})
	return fmt.Sprintf("%x", h.Sum(nil))
}

// BC-2 (differential): idle stub plugins, waking every 1000 µs and 700 µs with no held work and
// no action for the whole run, change no event's order, the final clock or the metrics of the
// stock scenarios of runDigest; a stub that names no wake at all changes nothing either.
func TestPluginHost_IdleStubChangesNothing(t *testing.T) {
	base := runDigest(t, nil)
	woken := 0
	idle := func(t *testing.T, cs *ClusterSimulator) {
		for i, name := range []string{"alpha", "beta"} {
			st := &stubInst{next: periodic(int64(1000-300*i), "", nil)}
			st.onWake = func(s *stubInst, now int64) (bool, error) { woken++; return false, nil }
			hostStub(t, cs, stubSeam(name), i, st)
		}
		hostStub(t, cs, PluginSeam{Name: "silent", WakeClass: 0, WakeCall: "Wake", Senders: SendersAfterLifecycle}, 0, &stubInst{})
	}
	if got := runDigest(t, idle); got != base {
		t.Fatalf("an idle stub changed the run: digest %s, stock %s", got, base)
	}
	if woken == 0 {
		t.Fatal("non-vacuity: the idle stubs were never woken")
	}
}

// BC-3: background (daemon) wakes do not extend a run: a stub that wakes every 500 µs forever
// with no held work ends with the requests, at the stock run's clock, in a request-bounded run
// and at an explicit horizon far past the requests.
func TestPluginHost_BackgroundWakesDoNotExtendTheRun(t *testing.T) {
	for _, horizon := range []int64{math.MaxInt64, 1 << 40} {
		t.Run(fmt.Sprint(horizon), func(t *testing.T) {
			cfg := newTestDeploymentConfig(2)
			cfg.Horizon = horizon
			stock := newTestCluster(cfg, NewSliceRequestSource(newTestRequests(10)), nil)
			mustRun(t, stock)

			cs := newTestCluster(cfg, NewSliceRequestSource(newTestRequests(10)), nil)
			st := &stubInst{next: periodic(500, "", nil)}
			hostStub(t, cs, stubSeam("alpha"), 0, st)
			mustRun(t, cs)
			if len(st.wakes) == 0 {
				t.Fatal("non-vacuity: the stub was never woken")
			}
			if cs.clock != stock.clock {
				t.Fatalf("the run ended at %d µs, the stock run at %d µs", cs.clock, stock.clock)
			}
			if last := st.wakes[len(st.wakes)-1]; last > stock.clock {
				t.Fatalf("a background wake ran at %d µs, after the run's last event at %d µs", last, stock.clock)
			}
			if got := cs.PluginsHeldAtEnd(); got != nil {
				t.Fatalf("held work reported for a stub that holds none: %v", got)
			}
		})
	}
}

// BC-4: work a stub holds at an explicit horizon is reported, not failed: its wake past the
// horizon is not scheduled, and the run ends without an error.
func TestPluginHost_WorkHeldAtTheHorizonIsReported(t *testing.T) {
	cfg := newTestDeploymentConfig(1)
	cfg.Horizon = 50_000
	cs := newTestCluster(cfg, NewSliceRequestSource(nil), nil)
	st := &stubInst{next: periodic(10_000, "job 3 of 5", func(s *stubInst) uint64 { return uint64(len(s.wakes)) })}
	hostStub(t, cs, stubSeam("alpha"), 0, st)
	mustRun(t, cs)
	if want := []int64{10_000, 20_000, 30_000, 40_000, 50_000}; !reflect.DeepEqual(st.wakes, want) {
		t.Fatalf("wakes %v, want %v: a wake past the horizon must not be scheduled", st.wakes, want)
	}
	if cs.clock != 50_000 {
		t.Fatalf("the run ended at %d µs, want its last wake at the horizon, 50000 µs", cs.clock)
	}
	want := []PluginHeldWork{{ID: st.id, Held: "job 3 of 5", NextWake: 60_000, HasWake: true}}
	if got := cs.PluginsHeldAtEnd(); !reflect.DeepEqual(got, want) {
		t.Fatalf("held at end %+v, want %+v", got, want)
	}
}

// BC-5: a stub that holds work and names no wake makes the run quiescent before its horizon:
// the run fails with sim.ErrNoProgress, naming the plugin and the work. With a wake it passes.
func TestPluginHost_HeldWorkWithNoWakeFailsTheRun(t *testing.T) {
	cs := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(newTestRequests(4)), nil)
	hostStub(t, cs, stubSeam("alpha"), 0, &stubInst{st: plugin.Status{Held: "fetch 7 outstanding"}})
	err := cs.Run()
	if !errors.Is(err, sim.ErrNoProgress) {
		t.Fatalf("Run = %v, want sim.ErrNoProgress", err)
	}
	for _, s := range []string{"alpha/stub#0", "fetch 7 outstanding", "names no wake"} {
		if !strings.Contains(err.Error(), s) {
			t.Errorf("error %q does not name %q", err, s)
		}
	}
	// Control: the same work with a wake that completes it.
	cs = newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(newTestRequests(4)), nil)
	st := &stubInst{next: func(s *stubInst, now int64) plugin.Status {
		if len(s.wakes) == 0 {
			return plugin.Status{NextWake: 5000, HasWake: true, Held: "fetch 7 outstanding"}
		}
		return plugin.Status{Progress: 1}
	}}
	hostStub(t, cs, stubSeam("alpha"), 0, st)
	mustRun(t, cs)
}

// BC-6: the wake guard stops a stub that holds work and wakes forever with no action and a
// frozen progress counter, naming it and its last wake; it never stops one whose every wake
// advances the counter, or one whose every wake returns an action.
func TestPluginHost_WakeGuard(t *testing.T) {
	const bound = 50
	run := func(onWake func(s *stubInst, now int64) (bool, error), progress func(s *stubInst) uint64, wakes int) (*stubInst, error) {
		cs := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(nil), nil)
		cs.SetPluginWakeGuard(bound)
		poll := periodic(1000, "a job", progress)
		st := &stubInst{onWake: onWake, next: func(s *stubInst, now int64) plugin.Status {
			if len(s.wakes) >= wakes {
				return plugin.Status{Progress: progress(s)}
			}
			return poll(s, now)
		}}
		hostStub(t, cs, stubSeam("alpha"), 0, st)
		return st, cs.Run()
	}
	frozen := func(*stubInst) uint64 { return 7 }
	st, err := run(nil, frozen, math.MaxInt)
	if !errors.Is(err, sim.ErrNoProgress) {
		t.Fatalf("frozen stub: Run = %v, want sim.ErrNoProgress", err)
	}
	if len(st.wakes) != bound+1 {
		t.Errorf("frozen stub woken %d times, want the bound %d plus one", len(st.wakes), bound)
	}
	for _, s := range []string{"alpha/stub#0", "wake guard", fmt.Sprintf("the last at %d µs", 1000*(bound+1)), "a job"} {
		if !strings.Contains(err.Error(), s) {
			t.Errorf("error %q does not name %q", err, s)
		}
	}
	// Ten times the bound of wakes, each advancing the counter.
	if _, err := run(nil, func(s *stubInst) uint64 { return uint64(len(s.wakes)) }, 10*bound); err != nil {
		t.Fatalf("progressing stub: Run = %v, want nil", err)
	}
	// Ten times the bound of wakes, each returning an action.
	if _, err := run(func(*stubInst, int64) (bool, error) { return true, nil }, frozen, 10*bound); err != nil {
		t.Fatalf("acting stub: Run = %v, want nil", err)
	}
	// A stub that holds no work is a daemon poller: no guard, and no run held open.
	cs := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(newTestRequests(2)), nil)
	cs.SetPluginWakeGuard(bound)
	hostStub(t, cs, stubSeam("alpha"), 0, &stubInst{next: periodic(1, "", nil)})
	mustRun(t, cs)
}

// BC-7: a stub that asks to be woken again at the instant of its own wake is refused, naming
// it, whether it answers so to the wake itself or to a later call at that instant.
func TestPluginHost_SecondWakeAtOneInstantIsRefused(t *testing.T) {
	check := func(t *testing.T, err error) {
		t.Helper()
		var ce *plugin.CallError
		if !errors.As(err, &ce) || ce.ID.String() != "alpha/stub#0" {
			t.Fatalf("Run = %v, want a *plugin.CallError naming alpha/stub#0", err)
		}
		if !strings.Contains(err.Error(), "instant of its own wake") {
			t.Fatalf("error %q does not say it asked for its own wake's instant", err)
		}
	}
	t.Run("answer to its wake", func(t *testing.T) {
		cs := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(nil), nil)
		hostStub(t, cs, stubSeam("alpha"), 0, &stubInst{st: plugin.Status{NextWake: 1000, HasWake: true, Held: "x"}})
		check(t, cs.Run())
	})
	t.Run("answer to a later call", func(t *testing.T) {
		cs := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(nil), nil)
		poked := false
		st := &stubInst{next: func(s *stubInst, now int64) plugin.Status {
			if len(s.wakes) == 0 || poked {
				return plugin.Status{NextWake: 1000, HasWake: true, Held: "x"}
			}
			return plugin.Status{NextWake: 2000, HasWake: true, Held: "x"}
		}}
		hp := hostStub(t, cs, stubSeam("alpha"), 0, st)
		// After the wake (class 8) at 1000, a call at 1000 in class 9.
		cs.scheduleTestEvent(&pokeEvent{at: 1000, class: 9, fn: func() {
			poked = true
			_ = hp.Call("Poke", func(stubPlugin) error { return nil })
		}})
		check(t, cs.Run())
	})
}

// BC-8: a two-part stub whose call at t lands before the wake it already holds for t (part A's)
// answers t, and is woken once at t, where both parts run.
func TestPluginHost_CallBeforeAHeldWakeAtTheSameInstant(t *testing.T) {
	cs := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(nil), nil)
	var partA, partB []int64
	bDue := int64(-1)
	st := &stubInst{}
	st.next = func(s *stubInst, now int64) plugin.Status {
		next := int64(math.MaxInt64)
		if len(partA) == 0 {
			next = 1000
		}
		if bDue >= 0 {
			next = min(next, bDue)
		}
		held := ""
		if len(partA) == 0 || bDue >= 0 {
			held = "parts A and B"
		}
		return plugin.Status{NextWake: next, HasWake: next != math.MaxInt64, Held: held, Progress: uint64(len(partA) + len(partB))}
	}
	st.onWake = func(s *stubInst, now int64) (bool, error) {
		if len(partA) == 0 && now >= 1000 {
			partA = append(partA, now)
		}
		if bDue >= 0 && now >= bDue {
			partB = append(partB, now)
			bDue = -1
		}
		return false, nil
	}
	hp := hostStub(t, cs, stubSeam("alpha"), 0, st)
	// A call at 1000 in class 6, before the wake's class 8, makes part B due at 1000.
	cs.scheduleTestEvent(&pokeEvent{at: 1000, class: 6, fn: func() {
		_ = hp.Call("Fetch", func(stubPlugin) error { bDue = 1000; return nil })
	}})
	mustRun(t, cs)
	if !reflect.DeepEqual(st.wakes, []int64{1000}) {
		t.Fatalf("wakes %v, want one wake at 1000", st.wakes)
	}
	if !reflect.DeepEqual(partA, []int64{1000}) || !reflect.DeepEqual(partB, []int64{1000}) {
		t.Fatalf("part A ran at %v and part B at %v, want each once at 1000", partA, partB)
	}
}

// BC-9: a progress counter that goes backwards is refused, naming the plugin.
func TestPluginHost_ProgressCounterGoingBackwardsIsRefused(t *testing.T) {
	cs := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(nil), nil)
	hostStub(t, cs, stubSeam("alpha"), 0, &stubInst{next: func(s *stubInst, now int64) plugin.Status {
		if len(s.wakes) == 0 {
			return plugin.Status{NextWake: 1000, HasWake: true, Held: "x", Progress: 5}
		}
		return plugin.Status{Progress: 3}
	}})
	err := cs.Run()
	var ce *plugin.CallError
	if !errors.As(err, &ce) || ce.ID.String() != "alpha/stub#0" || !strings.Contains(err.Error(), "went backwards, from 5 to 3") {
		t.Fatalf("Run = %v, want a *plugin.CallError naming alpha/stub#0 and the backwards counter", err)
	}
}

// A wake asked for before now is refused (INV-3).
func TestPluginHost_WakeBeforeNowIsRefused(t *testing.T) {
	cs := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(nil), nil)
	hostStub(t, cs, stubSeam("alpha"), 0, &stubInst{next: func(s *stubInst, now int64) plugin.Status {
		if len(s.wakes) == 0 {
			return plugin.Status{NextWake: 1000, HasWake: true, Held: "x"}
		}
		return plugin.Status{NextWake: 999, HasWake: true, Held: "x"}
	}})
	if err := cs.Run(); err == nil || !strings.Contains(err.Error(), "before now") {
		t.Fatalf("Run = %v, want a refusal of a wake before now", err)
	}
}

// BC-10: a stub that errors or panics, in its wake, in its Status or in a seam's call, ends only
// its run with an error naming the plugin and the call; the next run in the process is
// unaffected.
func TestPluginHost_ErroringAndPanickingStubsEndOnlyTheirRun(t *testing.T) {
	boom := errors.New("boom")
	cases := []struct {
		name     string
		st       *stubInst
		poke     bool
		call     string
		panicked bool
	}{
		{"wake error", &stubInst{st: plugin.Status{NextWake: 1000, HasWake: true, Held: "x"},
			onWake: func(*stubInst, int64) (bool, error) { return false, boom }}, false, "Wake", false},
		{"wake panic", &stubInst{st: plugin.Status{NextWake: 1000, HasWake: true, Held: "x"},
			onWake: func(*stubInst, int64) (bool, error) { panic("wake exploded") }}, false, "Wake", true},
		{"status panic", &stubInst{next: func(s *stubInst, now int64) plugin.Status {
			if now > 0 {
				panic("status exploded")
			}
			return plugin.Status{NextWake: 1000, HasWake: true, Held: "x"}
		}}, false, "Status", true},
		{"call error", &stubInst{}, true, "Fetch", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cs := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(newTestRequests(4)), nil)
			hp := hostStub(t, cs, stubSeam("alpha"), 0, tc.st)
			if tc.poke {
				cs.scheduleTestEvent(&pokeEvent{at: 1000, class: 6, fn: func() {
					_ = hp.Call("Fetch", func(stubPlugin) error { return boom })
				}})
			}
			err := cs.Run()
			var ce *plugin.CallError
			if !errors.As(err, &ce) {
				t.Fatalf("Run = %v, want a *plugin.CallError", err)
			}
			if ce.ID.String() != "alpha/stub#0" || ce.Call != tc.call || ce.Panicked != tc.panicked {
				t.Fatalf("error %+v, want plugin alpha/stub#0, call %q, panicked %v", ce, tc.call, tc.panicked)
			}
			if cs.clock != 1000 {
				t.Fatalf("the run went on to %d µs after the failure at 1000 µs", cs.clock)
			}
			// Once failed, a call returns the failure without reaching the plugin.
			reached := false
			if err := hp.Call("Late", func(stubPlugin) error { reached = true; return nil }); err == nil || reached {
				t.Fatalf("a call after the failure reached the plugin (%v)", err)
			}
			next := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(newTestRequests(4)), nil)
			mustRun(t, next)
		})
	}
}

// BC-11: a run with plugins is deterministic: two runs of the same scenario with fresh
// instances take the same events in the same order and wake the plugins at the same instants.
func TestPluginHost_Deterministic(t *testing.T) {
	digest := func() (string, []string) {
		var log []string
		d := runDigest(t, func(t *testing.T, cs *ClusterSimulator) {
			for i, name := range []string{"beta", "alpha"} {
				st := &stubInst{log: &log, next: periodic(int64(300+200*i), "", nil)}
				hostStub(t, cs, stubSeam(name), 0, st)
			}
			inner := cs.observePop
			cs.observePop = func(k eventKey) {
				inner(k)
				log = append(log, fmt.Sprintf("%+v", k))
			}
		})
		return d, log
	}
	d1, l1 := digest()
	d2, l2 := digest()
	if d1 != d2 || !reflect.DeepEqual(l1, l2) {
		t.Fatal("two runs of the same scenario with plugins differ")
	}
	if len(l1) == 0 {
		t.Fatal("non-vacuity: nothing was logged")
	}
}

// BC-12: a plugin's streams are sim.NewStream's streams named by "plugin/" + its ID and the
// purpose: the same for the same ID and purpose, different across IDs and purposes.
func TestPluginStreams_NamedBySeedInstanceAndPurpose(t *testing.T) {
	id := plugin.InstanceID{Seam: "alpha", Name: "stub", Position: 0}
	draw := func(s plugin.Streams, purpose string) [4]int64 {
		r := s.Stream(purpose)
		return [4]int64{r.Int63(), r.Int63(), r.Int63(), r.Int63()}
	}
	a := draw(PluginStreams(42, id), "jitter")
	if a != draw(PluginStreams(42, id), "jitter") {
		t.Fatal("the same seed, ID and purpose gave different streams")
	}
	ref := sim.NewStream(42, sim.StreamName{Component: "plugin/alpha/stub#0", Purpose: "jitter"})
	if a != [4]int64{ref.Int63(), ref.Int63(), ref.Int63(), ref.Int63()} {
		t.Fatal("the stream is not sim.NewStream's stream of that name")
	}
	other := plugin.InstanceID{Seam: "alpha", Name: "stub", Position: 1}
	for name, b := range map[string][4]int64{
		"another purpose":  draw(PluginStreams(42, id), "arrivals"),
		"another position": draw(PluginStreams(42, other), "jitter"),
		"another seed":     draw(PluginStreams(43, id), "jitter"),
	} {
		if a == b {
			t.Errorf("%s gave the same stream", name)
		}
	}
}

// BC-13: HostPlugin refuses what cannot be hosted.
func TestHostPlugin_Refusals(t *testing.T) {
	reg := plugin.NewSeam[stubPlugin, struct{}, struct{}, struct{}]("alpha", nil)
	reg.Register("stub", func(plugin.Build[struct{}]) (stubPlugin, error) { return &stubInst{}, nil }, struct{}{})
	reg.Register("other", func(plugin.Build[struct{}]) (stubPlugin, error) { return &stubInst{}, nil }, struct{}{})
	buildNamed := func(name string, pos int) *plugin.Instance[stubPlugin, struct{}] {
		in, err := reg.New(name, pos, nil, PluginStreams(1, plugin.InstanceID{}), struct{}{})
		if err != nil {
			t.Fatal(err)
		}
		return in
	}
	build := func(pos int) *plugin.Instance[stubPlugin, struct{}] {
		in, err := reg.New("stub", pos, nil, PluginStreams(1, plugin.InstanceID{}), struct{}{})
		if err != nil {
			t.Fatal(err)
		}
		return in
	}
	cs := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(nil), nil)
	if _, err := HostPlugin(cs, stubSeam("alpha"), build(0), stubWake); err != nil {
		t.Fatal(err)
	}
	cases := map[string]struct {
		seam PluginSeam
		in   *plugin.Instance[stubPlugin, struct{}]
		want string
	}{
		"other seam":   {stubSeam("beta"), build(1), "not of seam"},
		"twice":        {stubSeam("alpha"), build(0), "hosted twice"},
		"position":     {stubSeam("alpha"), buildNamed("other", 0), "both sit at position 0"},
		"redeclared":   {PluginSeam{Name: "alpha", WakeClass: 7, WakeCall: "Wake", Senders: SendersAfterAutoscaler}, build(1), "states one wake class"},
		"no wake call": {PluginSeam{Name: "alpha", WakeClass: 8, Senders: SendersAfterAutoscaler}, build(1), "no wake call"},
		"placement":    {PluginSeam{Name: "alpha", WakeClass: 8, WakeCall: "Wake", Senders: SenderPlacement(99)}, build(1), "unknown sender placement"},
		"nil instance": {stubSeam("alpha"), nil, "needs an instance"},
	}
	for name, tc := range cases {
		if _, err := HostPlugin(cs, tc.seam, tc.in, stubWake); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: HostPlugin = %v, want an error containing %q", name, err, tc.want)
		}
	}
	mustRun(t, cs)
	if _, err := HostPlugin(cs, stubSeam("alpha"), build(2), stubWake); err == nil {
		t.Error("HostPlugin after Run was accepted")
	}
}

// BC-15: a call that moves a held wake to another instant replaces it: the old wake never runs,
// whether it was later or earlier than the new one, and, cancelled, it does not hold the run
// open, so the run ends at the stock run's clock.
func TestPluginHost_CallMovesAHeldWake(t *testing.T) {
	stock := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(newTestRequests(6)), nil)
	mustRun(t, stock)

	for _, tc := range []struct {
		name       string
		old, moved int64
	}{
		{"earlier", int64(1) << 40, 2000},
		{"later", 2000, 5000},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cs := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(newTestRequests(6)), nil)
			moved := false
			st := &stubInst{next: func(s *stubInst, now int64) plugin.Status {
				switch {
				case len(s.wakes) > 0:
					return plugin.Status{Progress: 1}
				case moved:
					return plugin.Status{NextWake: tc.moved, HasWake: true, Held: "x"}
				}
				return plugin.Status{NextWake: tc.old, HasWake: true, Held: "x"}
			}}
			hp := hostStub(t, cs, stubSeam("alpha"), 0, st)
			cs.scheduleTestEvent(&pokeEvent{at: 1000, class: 6, fn: func() {
				moved = true
				_ = hp.Call("Move", func(stubPlugin) error { return nil })
			}})
			mustRun(t, cs)
			if !reflect.DeepEqual(st.wakes, []int64{tc.moved}) {
				t.Fatalf("wakes %v, want only the moved wake at %d", st.wakes, tc.moved)
			}
			if cs.clock != stock.clock {
				t.Fatalf("the run ended at %d µs, the stock run at %d µs: the replaced wake held it open", cs.clock, stock.clock)
			}
		})
	}
}

// BC-16: a call that makes a daemon wake a held one at the same instant keeps the run open until
// that wake, which runs once.
func TestPluginHost_CallTurnsADaemonWakeIntoAHeldOne(t *testing.T) {
	const far = int64(1) << 40
	cs := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(newTestRequests(4)), nil)
	held := ""
	st := &stubInst{next: func(s *stubInst, now int64) plugin.Status {
		if len(s.wakes) > 0 {
			return plugin.Status{Progress: 1}
		}
		return plugin.Status{NextWake: far, HasWake: true, Held: held}
	}}
	hp := hostStub(t, cs, stubSeam("alpha"), 0, st)
	cs.scheduleTestEvent(&pokeEvent{at: 1000, class: 6, fn: func() {
		held = "y"
		_ = hp.Call("Hold", func(stubPlugin) error { return nil })
	}})
	mustRun(t, cs)
	if !reflect.DeepEqual(st.wakes, []int64{far}) || cs.clock != far {
		t.Fatalf("wakes %v, run ended at %d µs; want the held wake at %d, the run open until it", st.wakes, cs.clock, far)
	}
}

// BC-17: an event a seam sends from a wake (an action in class 9) is queued with the instance
// as its sender and runs after the wake at its instant; one before the clock panics (INV-3), as
// does a send before the run starts.
func TestPluginHost_SendFromAWake(t *testing.T) {
	cs := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(nil), nil)
	var keys []eventKey
	cs.observePop = func(k eventKey) { keys = append(keys, k) }
	var order []string
	var early any
	st := &stubInst{next: func(s *stubInst, now int64) plugin.Status {
		if len(s.wakes) > 0 {
			return plugin.Status{Progress: 1}
		}
		return plugin.Status{NextWake: 1000, HasWake: true, Held: "x"}
	}}
	hp := hostStubWith(t, cs, stubSeam("alpha"), 0, st, func(hp *HostedPlugin[stubPlugin, struct{}], now int64) (bool, error) {
		acted, err := stubWake(hp, now)
		order = append(order, "wake")
		hp.Send(&pokeEvent{at: now, class: 9, fn: func() { order = append(order, "action") }})
		func() {
			defer func() { early = recover() }()
			hp.Send(&pokeEvent{at: now - 1, class: 9, fn: func() {}})
		}()
		return acted, err
	})
	func() {
		defer func() {
			if recover() == nil {
				t.Error("a send before the run started did not panic")
			}
		}()
		hp.Send(&pokeEvent{at: 0, class: 9, fn: func() {}})
	}()
	mustRun(t, cs)
	if !reflect.DeepEqual(order, []string{"wake", "action"}) {
		t.Fatalf("order %v, want the wake, then its action", order)
	}
	if early == nil || !strings.Contains(fmt.Sprint(early), "before the clock") {
		t.Fatalf("a send before the clock gave %v, want an INV-3 panic", early)
	}
	sender := cs.plugins.slots[0].sender.id
	want := []eventKey{{time: 1000, class: 8, sender: sender, count: 0}, {time: 1000, class: 9, sender: sender, count: 1}}
	if !reflect.DeepEqual(keys, want) {
		t.Fatalf("keys %+v, want the wake and its action, both from the instance's sender %d", keys, sender)
	}
}

// BC-18: a call into an instance before the run starts is refused, and Run returns that refusal.
func TestPluginHost_CallBeforeTheRunFailsTheRun(t *testing.T) {
	cs := newTestCluster(newTestDeploymentConfig(1), NewSliceRequestSource(nil), nil)
	hp := hostStub(t, cs, stubSeam("alpha"), 0, &stubInst{})
	reached := false
	err := hp.Call("Early", func(stubPlugin) error { reached = true; return nil })
	if err == nil || reached {
		t.Fatalf("a call before the run: %v, reached the plugin %v", err, reached)
	}
	if got := cs.Run(); !errors.Is(got, err) {
		t.Fatalf("Run = %v, want the refused call's error %v", got, err)
	}
}

// BC-4 (requests held): a run that drained before its horizon with requests held, no engine
// holding work and a plugin holding work whose wake is past the horizon waits past the horizon
// (the horizon ends it, giving the requests their horizon fates); without the plugin's held work
// nothing will move the requests, and it is a stall (SIM-7). No seam holds requests yet, so the
// state is built by hand.
func TestPluginHost_HeldRequestsWaitPastTheHorizonOnAPlugin(t *testing.T) {
	for _, tc := range []struct {
		held  string
		waits bool
	}{{"fetch of r1", true}, {"", false}} {
		cfg := newTestDisaggDeploymentConfig(2, 1, 1)
		cfg.Horizon = 50_000
		cs := newTestCluster(cfg, NewSliceRequestSource(nil), nil)
		hostStub(t, cs, stubSeam("alpha"), 0, &stubInst{})
		if err := cs.fates.Create("r1"); err != nil {
			t.Fatal(err)
		}
		if err := cs.fates.Arrive("r1"); err != nil {
			t.Fatal(err)
		}
		s := cs.plugins.slots[0]
		s.st = plugin.Status{NextWake: 60_000, HasWake: true, Held: tc.held}
		s.pastHorizon = true
		if got := cs.waitsPastHorizon(); got != tc.waits {
			t.Errorf("held %q: waitsPastHorizon = %v, want %v", tc.held, got, tc.waits)
		}
		if !tc.waits {
			if err := cs.stalled(); !errors.Is(err, sim.ErrNoProgress) {
				t.Errorf("without the plugin's work: stalled = %v, want sim.ErrNoProgress", err)
			}
		}
	}
}
