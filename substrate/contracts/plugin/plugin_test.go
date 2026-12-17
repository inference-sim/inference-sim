package plugin_test

import (
	"errors"
	"fmt"
	"math/rand"
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// Each test declares its own seam, so no registration outlives the test that made it: a seam
// is a value, and the package keeps no registry of its own beyond the list of declared seams
// (Declare), which these tests do not use.

// stub is a test plugin. It counts its calls in its own state, so two instances that shared
// state would see each other's counts.
type stub struct {
	id       plugin.InstanceID
	settings []byte
	draw     int64
	host     host
	calls    int
	finishes int
	fail     error
	panicVal any
}

type report struct {
	ID    string
	Calls int
}

func (s *stub) Step() error {
	s.calls++
	if s.panicVal != nil {
		panic(s.panicVal)
	}
	return s.fail
}

func (s *stub) Finish() (report, error) {
	s.finishes++
	if s.panicVal != nil {
		panic(s.panicVal)
	}
	return report{ID: s.id.String(), Calls: s.calls}, s.fail
}

// loop is the seam's instance interface, as a real seam would declare one.
type loop interface {
	plugin.Finisher[report]
	Step() error
}

// host is the seam's host context, as a store's host would hand its factories the sites its
// nodes run on.
type host struct{ Sites string }

type seam = plugin.Seam[loop, report, struct{}, host]

func newSeam() *seam { return plugin.NewSeam[loop, report, struct{}, host]("control_loops", nil) }

func stubFactory(b plugin.Build[host]) (loop, error) {
	return &stub{id: b.ID, settings: b.Settings, draw: b.Streams.Stream("jitter").Int63(), host: b.Host}, nil
}

// streams derives a stream from a key and the purpose, as the simulator will from the seed and
// the instance ID.
func streams(id string) plugin.Streams {
	return plugin.StreamsFunc(func(purpose string) *rand.Rand {
		var h int64
		for _, c := range id + "\x00" + purpose {
			h = h*31 + int64(c)
		}
		return rand.New(rand.NewSource(h)) //nolint:gosec // a test stream
	})
}

func mustPanic(t *testing.T, want string, f func()) {
	t.Helper()
	defer func() {
		t.Helper()
		v := recover()
		if v == nil {
			t.Fatalf("no panic; want one containing %q", want)
		}
		if !strings.Contains(fmt.Sprint(v), want) {
			t.Fatalf("panic %q does not contain %q", v, want)
		}
	}()
	f()
}

// BC-1: an empty, malformed or duplicate name, and a nil factory, panic at registration.
func TestRegisterRefusesEmptyMalformedAndDuplicateNames(t *testing.T) {
	for _, name := range []string{"", "a/b", "a#0", " a", "-a", "a b"} {
		mustPanic(t, "empty or malformed", func() { newSeam().Register(name, stubFactory, struct{}{}) })
		mustPanic(t, "empty or malformed", func() { plugin.NewSeam[loop, report, struct{}, host](name, nil) })
	}
	mustPanic(t, "nil factory", func() { newSeam().Register("hpa", nil, struct{}{}) })

	s := newSeam()
	s.Register("hpa", stubFactory, struct{}{})
	mustPanic(t, `seam "control_loops": duplicate plugin "hpa"`, func() { s.Register("hpa", stubFactory, struct{}{}) })
	// The first registration stands.
	if got := s.Names(); !slices.Equal(got, []string{"hpa"}) {
		t.Errorf("Names after a refused duplicate = %v", got)
	}
	// A name is per seam: the same name in another seam is not a duplicate.
	plugin.NewSeam[loop, report, struct{}, host]("kv_stores", nil).Register("hpa", stubFactory, struct{}{})
}

// BC-2: the names are listed sorted, whatever the registration order.
func TestNamesAreSorted(t *testing.T) {
	for _, order := range [][]string{{"b", "a", "c"}, {"c", "b", "a"}, {"a", "c", "b"}} {
		s := newSeam()
		for _, n := range order {
			s.Register(n, stubFactory, struct{}{})
		}
		if got := s.Names(); !slices.Equal(got, []string{"a", "b", "c"}) {
			t.Errorf("registered %v, Names = %v", order, got)
		}
	}
	if got := newSeam().Names(); len(got) != 0 {
		t.Errorf("an empty seam lists %v", got)
	}
}

// BC-3: a seam's own validator runs on each registration, sees the earlier ones sorted, and
// can refuse; a refusal panics and registers nothing.
func TestTheSeamsValidatorRunsAndCanRefuse(t *testing.T) {
	type binding struct{ Engine string }
	var seen [][]string
	s := plugin.NewSeam[loop, report, binding, host]("kv_stores", func(r plugin.Registration[binding], registered []plugin.Registration[binding]) error {
		var names []string
		for _, o := range registered {
			names = append(names, o.Name)
			if o.Data.Engine == r.Data.Engine {
				return fmt.Errorf("engine %q is already bound to %q", r.Data.Engine, o.Name)
			}
		}
		seen = append(seen, names)
		return nil
	})
	s.Register("b", stubFactory, binding{"vllm"})
	s.Register("a", stubFactory, binding{"sglang"})
	mustPanic(t, `plugin "c" refused: engine "vllm" is already bound to "b"`, func() { s.Register("c", stubFactory, binding{"vllm"}) })
	if got := s.Names(); !slices.Equal(got, []string{"a", "b"}) {
		t.Errorf("a refused registration was kept: %v", got)
	}
	if want := [][]string{nil, {"b"}}; fmt.Sprint(seen) != fmt.Sprint(want) {
		t.Errorf("the validator saw %v, want %v", seen, want)
	}
	if d, ok := s.Data("a"); !ok || d.Engine != "sglang" {
		t.Errorf("Data(a) = %v, %v", d, ok)
	}
	if _, ok := s.Data("c"); ok {
		t.Error("a refused plugin has data")
	}
}

// BC-3: the earlier registrations reach the validator sorted by name, whatever the order
// they were registered in.
func TestTheValidatorSeesEarlierRegistrationsSorted(t *testing.T) {
	var seen [][]string
	s := plugin.NewSeam[loop, report, int, host]("kv_stores", func(r plugin.Registration[int], registered []plugin.Registration[int]) error {
		names := []string{}
		for _, o := range registered {
			names = append(names, fmt.Sprint(o.Name, "=", o.Data))
		}
		seen = append(seen, names)
		return nil
	})
	s.Register("c", stubFactory, 3)
	s.Register("a", stubFactory, 1)
	s.Register("b", stubFactory, 2)
	if len(seen) != 3 || !slices.Equal(seen[2], []string{"a=1", "c=3"}) {
		t.Errorf("the validator saw %v; its third call should see [a=1 c=3]", seen)
	}
}

// BC-4: registration closes at the seam's first New, even one that built nothing.
func TestRegisteringAfterABuildPanics(t *testing.T) {
	s := newSeam()
	s.Register("hpa", stubFactory, struct{}{})
	if _, err := s.New("hpa", 0, nil, streams("x"), host{}); err != nil {
		t.Fatal(err)
	}
	mustPanic(t, "registered after the seam's first New", func() { s.Register("keda", stubFactory, struct{}{}) })
	failed := newSeam()
	failed.Register("hpa", stubFactory, struct{}{})
	if _, err := failed.New("vpa", 0, nil, streams("x"), host{}); err == nil {
		t.Fatal("an unknown name built an instance")
	}
	mustPanic(t, "registered after the seam's first New", func() { failed.Register("keda", stubFactory, struct{}{}) })
}

// BC-5: an unknown name is an error, not a panic, listing the registered names sorted.
func TestAnUnknownNameIsRefusedListingTheRegisteredOnes(t *testing.T) {
	s := newSeam()
	s.Register("keda", stubFactory, struct{}{})
	s.Register("hpa", stubFactory, struct{}{})
	in, err := s.New("vpa", 0, nil, streams("x"), host{})
	if err == nil || in != nil {
		t.Fatalf("an unknown name built %v, err %v", in, err)
	}
	if want := `seam "control_loops" has no plugin "vpa"; registered plugins are [hpa, keda]`; !strings.Contains(err.Error(), want) {
		t.Errorf("error %q does not contain %q", err, want)
	}
	for _, c := range []struct {
		pos     int
		streams plugin.Streams
		want    string
	}{{-1, streams("x"), "position -1 is negative"}, {0, nil, "no random streams"}} {
		if _, err := s.New("hpa", c.pos, nil, c.streams, host{}); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("New(pos %d) err = %v, want %q", c.pos, err, c.want)
		}
	}
}

// BC-6: each build is a fresh instance with its own state, its own copy of the settings and
// an ID that depends only on seam, name and position. New hands the factory the caller's
// streams and host context unchanged: the draws are those of the streams the caller passed
// (here keyed on the ID, as the simulator's will be), and the host is the one it passed.
func TestEachBuildIsAFreshInstanceWithAStableID(t *testing.T) {
	s := newSeam()
	s.Register("hpa", stubFactory, struct{}{})
	settings := []byte("target: 0.8\n")
	build := func(pos int) (*plugin.Instance[loop, report], *stub) {
		in, err := s.New("hpa", pos, settings, streams(fmt.Sprint("control_loops/hpa#", pos)), host{Sites: fmt.Sprint("n", pos)})
		if err != nil {
			t.Fatal(err)
		}
		var p *stub
		_ = in.Call("peek", func(l loop) error { p = l.(*stub); return nil })
		return in, p
	}
	// Two replications of one deployment with the plugin at position 1.
	a, pa := build(1)
	b, pb := build(1)
	if pa == pb {
		t.Fatal("two builds returned the same instance")
	}
	if a.ID() != b.ID() || a.ID().String() != "control_loops/hpa#1" {
		t.Errorf("IDs %v and %v, want both control_loops/hpa#1", a.ID(), b.ID())
	}
	if pa.id != a.ID() {
		t.Errorf("the factory saw ID %v, the instance has %v", pa.id, a.ID())
	}
	if want := streams("control_loops/hpa#1").Stream("jitter").Int63(); pa.draw != want || pb.draw != want {
		t.Errorf("the factories drew %d and %d; the caller's streams give %d", pa.draw, pb.draw, want)
	}
	if pa.host != (host{Sites: "n1"}) {
		t.Errorf("the factory saw host %+v, want the caller's {n1}", pa.host)
	}
	c, pc := build(2)
	if c.ID() == a.ID() {
		t.Error("another position gave the same ID")
	}
	if pc.draw == pa.draw || pc.host != (host{Sites: "n2"}) {
		t.Errorf("another position drew %d (a drew %d) with host %+v", pc.draw, pa.draw, pc.host)
	}
	for range 3 {
		if err := a.Call("Step", func(l loop) error { return l.Step() }); err != nil {
			t.Fatal(err)
		}
	}
	if pa.calls != 3 || pb.calls != 0 {
		t.Errorf("calls a=%d b=%d; instances share state", pa.calls, pb.calls)
	}
	pa.settings[0] = 'X'
	if string(pb.settings) != "target: 0.8\n" || string(settings) != "target: 0.8\n" {
		t.Errorf("settings are shared: caller %q, other instance %q", settings, pb.settings)
	}
}

// BC-7: Finish calls the plugin's Finish once and returns its report; a second Finish, and a
// Call after it, are refused.
func TestFinishOnceReturnsTheReport(t *testing.T) {
	s := newSeam()
	s.Register("hpa", stubFactory, struct{}{})
	in, err := s.New("hpa", 0, nil, streams("x"), host{})
	if err != nil {
		t.Fatal(err)
	}
	var p *stub
	_ = in.Call("Step", func(l loop) error { p = l.(*stub); return l.Step() })
	r, err := in.Finish()
	if err != nil || r != (report{ID: "control_loops/hpa#0", Calls: 1}) {
		t.Fatalf("Finish = %+v, %v", r, err)
	}
	if _, err := in.Finish(); err == nil || !strings.Contains(err.Error(), "already finished") {
		t.Errorf("a second Finish: %v", err)
	}
	if err := in.Call("Step", func(l loop) error { return l.Step() }); err == nil || !strings.Contains(err.Error(), "already finished") {
		t.Errorf("a Call after Finish: %v", err)
	}
	if p.finishes != 1 || p.calls != 1 {
		t.Errorf("the plugin was finished %d times and called %d times", p.finishes, p.calls)
	}
}

// BC-7: Finish runs once even when the plugin's Finish fails: a second Finish is refused and
// does not call the plugin again.
func TestAFailedFinishIsNotRetried(t *testing.T) {
	var p *stub
	s := newSeam()
	s.Register("hpa", func(b plugin.Build[host]) (loop, error) {
		p = &stub{id: b.ID, fail: errors.New("lost state")}
		return p, nil
	}, struct{}{})
	in, err := s.New("hpa", 0, nil, streams("x"), host{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := in.Finish(); err == nil || !strings.Contains(err.Error(), "Finish: lost state") {
		t.Fatalf("a failing Finish: %v", err)
	}
	if _, err := in.Finish(); err == nil || !strings.Contains(err.Error(), "already finished") {
		t.Errorf("a second Finish after a failed one: %v", err)
	}
	if p.finishes != 1 {
		t.Errorf("the plugin's Finish ran %d times", p.finishes)
	}
}

// BC-8: a factory that errors, panics or returns no instance is an error naming the plugin
// instance and the call "build".
func TestAFailingFactoryIsNamed(t *testing.T) {
	boom := errors.New("bad target")
	for _, c := range []struct {
		name    string
		f       plugin.Factory[loop, host]
		want    string
		panicky bool
	}{
		{"errs", func(plugin.Build[host]) (loop, error) { return nil, boom }, "plugin control_loops/errs#2: build: bad target", false},
		{"panics", func(plugin.Build[host]) (loop, error) { panic("nil map") }, "plugin control_loops/panics#2: build panicked: nil map", true},
		{"empty", func(plugin.Build[host]) (loop, error) { return nil, nil }, "plugin control_loops/empty#2: build: the factory returned no instance", false},
		{"typed-nil", func(plugin.Build[host]) (loop, error) { var p *stub; return p, nil }, "plugin control_loops/typed-nil#2: build: the factory returned no instance", false},
	} {
		s := newSeam()
		s.Register(c.name, c.f, struct{}{})
		in, err := s.New(c.name, 2, nil, streams("x"), host{})
		if in != nil || err == nil || err.Error() != c.want {
			t.Errorf("%s: New = %v, %v; want error %q", c.name, in, err, c.want)
			continue
		}
		var ce *plugin.CallError
		if !errors.As(err, &ce) || ce.Call != "build" || ce.Panicked != c.panicky || ce.ID.Name != c.name {
			t.Errorf("%s: %#v", c.name, ce)
		}
		if c.name == "errs" && !errors.Is(err, boom) {
			t.Errorf("%s: the factory's error is not wrapped", c.name)
		}
	}
}

// BC-9: an instance whose call errors or panics, and whose Finish does, gives an error naming
// the plugin instance and the call; the panic does not escape.
func TestAFailingInstanceIsNamedAndNeverPanics(t *testing.T) {
	boom := errors.New("no replicas")
	for _, c := range []struct {
		name string
		mk   func(b plugin.Build[host]) *stub
		step string
		fin  string
	}{
		{"errs", func(b plugin.Build[host]) *stub { return &stub{id: b.ID, fail: boom} },
			"plugin control_loops/errs#0: Step: no replicas", "plugin control_loops/errs#0: Finish: no replicas"},
		{"panics", func(b plugin.Build[host]) *stub { return &stub{id: b.ID, panicVal: "index out of range"} },
			"plugin control_loops/panics#0: Step panicked: index out of range", "plugin control_loops/panics#0: Finish panicked: index out of range"},
		{"panics-error", func(b plugin.Build[host]) *stub { return &stub{id: b.ID, panicVal: boom} },
			"plugin control_loops/panics-error#0: Step panicked: no replicas", "plugin control_loops/panics-error#0: Finish panicked: no replicas"},
	} {
		s := newSeam()
		s.Register(c.name, func(b plugin.Build[host]) (loop, error) { return c.mk(b), nil }, struct{}{})
		in, err := s.New(c.name, 0, nil, streams("x"), host{})
		if err != nil {
			t.Fatal(err)
		}
		err = in.Call("Step", func(l loop) error { return l.Step() })
		if err == nil || err.Error() != c.step {
			t.Errorf("%s: Call = %v, want %q", c.name, err, c.step)
		}
		if c.name != "panics" && !errors.Is(err, boom) {
			t.Errorf("%s: the cause is not wrapped: %v", c.name, err)
		}
		var ce *plugin.CallError
		if errors.As(err, &ce) && ce.Panicked && len(ce.Stack) == 0 {
			t.Errorf("%s: a panic recorded no stack", c.name)
		}
		if _, err := in.Finish(); err == nil || err.Error() != c.fin {
			t.Errorf("%s: Finish = %v, want %q", c.name, err, c.fin)
		}
	}
}

// BC-9, Guard on its own: a nil result passes through, and a runtime panic is caught.
func TestGuard(t *testing.T) {
	id := plugin.InstanceID{Seam: "kv_stores", Name: "store", Position: 3}
	if err := plugin.Guard(id, "Fetch", func() error { return nil }); err != nil {
		t.Errorf("a clean call: %v", err)
	}
	err := plugin.Guard(id, "Fetch", func() error {
		var replicas []int
		_ = replicas[id.Position] // index out of range
		return nil
	})
	if err == nil || !strings.HasPrefix(err.Error(), "plugin kv_stores/store#3: Fetch panicked: ") {
		t.Errorf("a runtime panic: %v", err)
	}
}

type factories struct{}

func (factories) build(b plugin.Build[host]) (loop, error) { return stubFactory(b) }

// The package an instance reports is the package that defines its registered factory, read
// from the binary, whether the factory is a function, a closure or a method value: here this
// test's own package, and never a value the plugin states.
func TestInstancePackageIsTheFactorysPackage(t *testing.T) {
	const here = "github.com/inference-sim/inference-sim/substrate/contracts/plugin_test"
	s := newSeam()
	s.Register("func", stubFactory, struct{}{})
	s.Register("closure", func(b plugin.Build[host]) (loop, error) { return stubFactory(b) }, struct{}{})
	s.Register("method", factories{}.build, struct{}{})
	for _, name := range s.Names() {
		in, err := s.New(name, 0, nil, streams(name), host{})
		if err != nil {
			t.Fatal(err)
		}
		if got := in.Package(); got != here {
			t.Errorf("plugin %s: Package() = %q, want %q", name, got, here)
		}
	}
}
