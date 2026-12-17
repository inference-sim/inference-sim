package plugintest_test

import (
	"errors"
	"fmt"
	"hash/maphash"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/plugintest"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// ticker is a stub seam's instance interface: a plugin observes values and, at its wake,
// processes the ones it holds.
type ticker interface {
	plugin.Finisher[int]
	plugin.Hosted
	Observe(now int64, v int) string
	Tick(now int64) string
}

// stub is the good plugin; each bad variant breaks exactly one base law.
type stub struct {
	bad      string
	pending  []int
	seenAt   int64
	seenNow  int
	sum      int
	ticks    int
	lastTick int64
	next     int64
	hasWake  bool
	progress uint64
}

var (
	sharedCalls int                  // "shared": state every instance in the process sees
	procSeed    = maphash.MakeSeed() // "process": differs in every process, fixed within one
)

func (s *stub) Observe(now int64, v int) string {
	s.pending = append(s.pending, v)
	if s.seenAt != now {
		s.seenAt, s.seenNow = now, 0
	}
	s.seenNow++
	s.next, s.hasWake = now+50, true
	switch s.bad {
	case "shared":
		sharedCalls++
		return fmt.Sprintf("ok %d (call %d)", v, sharedCalls)
	case "map-order":
		m := map[int]bool{}
		for i := range 64 {
			m[i] = true
		}
		var b strings.Builder
		for k := range m {
			fmt.Fprintf(&b, "%d,", k)
		}
		return b.String()
	case "process":
		return fmt.Sprintf("ok %d %d", v, maphash.String(procSeed, "x"))
	case "gomaxprocs":
		return fmt.Sprintf("ok %d on %d", v, runtime.GOMAXPROCS(0))
	case "order":
		return fmt.Sprintf("ok %d, call %d at this instant", v, s.seenNow)
	case "eager":
		s.next = now // asks for its wake at the instant of the call
	case "late-call":
		if s.ticks > 0 && s.lastTick == now {
			s.next = now // answers now to a call after its own wake at now
		}
	}
	return fmt.Sprintf("ok %d", v)
}

func (s *stub) Tick(now int64) string {
	n := len(s.pending)
	for _, v := range s.pending {
		s.sum += v
	}
	s.pending = nil
	s.ticks++
	s.lastTick = now
	s.progress += uint64(n)
	s.hasWake = false
	switch s.bad {
	case "rewake":
		s.next, s.hasWake = now, true
	case "past":
		s.next, s.hasWake = now-1, true
	case "backwards":
		if s.ticks > 1 {
			s.progress = 0
		}
	}
	return fmt.Sprintf("ticked %d, sum %d", n, s.sum)
}

func (s *stub) Status(int64) plugin.Status {
	st := plugin.Status{NextWake: s.next, HasWake: s.hasWake, Progress: s.progress}
	if len(s.pending) > 0 {
		st.Held = fmt.Sprintf("%d pending", len(s.pending))
	}
	return st
}

func (s *stub) Finish() (int, error) { return s.sum, nil }

var variants = []string{"good", "eager", "shared", "map-order", "process", "gomaxprocs", "order", "rewake", "late-call", "past", "backwards"}

var seam = func() *plugin.Seam[ticker, int, struct{}, struct{}] {
	s := plugin.NewSeam[ticker, int, struct{}, struct{}]("plugintest-stub", nil)
	for _, v := range variants {
		bad := v
		if v == "good" {
			bad = ""
		}
		s.Register(v, func(plugin.Build[struct{}]) (ticker, error) { return &stub{bad: bad}, nil }, struct{}{})
	}
	return s
}()

// script observes 1 at 0, a burst of three unordered values at 100, and 5 at 150 after the
// wake there.
func script(name string) *plugintest.Script[ticker, int] {
	obs := func(v int) func(p ticker, now int64) (string, error) {
		return func(p ticker, now int64) (string, error) { return p.Observe(now, v), nil }
	}
	return &plugintest.Script[ticker, int]{
		New: func() (*plugin.Instance[ticker, int], error) {
			streams := plugin.StreamsFunc(func(string) *rand.Rand { return rand.New(rand.NewSource(1)) })
			return seam.New(name, 0, nil, streams, struct{}{})
		},
		Calls: []plugintest.Call[ticker]{
			{At: 0, Name: "Observe", Do: obs(1)},
			{At: 100, Name: "Observe", Unordered: "burst", Do: obs(2)},
			{At: 100, Name: "Observe", Unordered: "burst", Do: obs(3)},
			{At: 100, Name: "Observe", Unordered: "burst", Do: obs(4)},
			{At: 150, Name: "Observe", AfterWake: true, Do: obs(5)},
		},
		Wake:     func(p ticker, now int64) (string, error) { return p.Tick(now), nil },
		WakeCall: "Tick",
		Report:   func(r int) string { return fmt.Sprint(r) },
	}
}

// goodDigest is the good stub's transcript digest, committed so that this test, run on every
// platform CI builds, checks LawPlatforms there.
const goodDigest = "c23f45c0771060381a21639a5a83c70e804aa80d744fe59dab15a02fc9f3e494"

// The good stub passes every law, LawPlatforms included against the committed digest, through
// TestLaws (which re-executes this test binary for LawProcesses).
func TestTheGoodStubPassesEveryLaw(t *testing.T) {
	s := script("good")
	if plugintest.InChild(t, s) {
		return
	}
	rep := plugintest.TestLaws(t, s, plugintest.Options{WantDigest: goodDigest})
	for _, l := range plugintest.Laws {
		if o := rep.Outcome(l); o.Verdict != plugintest.Pass {
			t.Errorf("law %s: %s (%s), want pass", l, o.Verdict, o.Detail)
		}
	}
}

// Each known-bad stub is caught by the law it breaks and by no other, but map-order: the others
// pass, or are not checked because the broken law makes them meaningless (an order's effect
// cannot be told from a plugin that differs between fresh instances anyway). Map order differs
// between fresh instances and between processes, so map-order breaks both same-calls laws,
// fresh-instances and processes, and no other.
func TestEachBadStubIsCaughtByTheLawItBreaks(t *testing.T) {
	cases := []struct {
		name string
		want plugintest.Law
	}{
		{"shared", plugintest.LawFreshInstances},
		{"map-order", plugintest.LawFreshInstances},
		{"process", plugintest.LawProcesses},
		{"gomaxprocs", plugintest.LawProcesses},
		{"order", plugintest.LawUnorderedCalls},
		{"rewake", plugintest.LawTimer},
		{"late-call", plugintest.LawTimer},
		{"past", plugintest.LawTimer},
		{"backwards", plugintest.LawTimer},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			sharedCalls = 0 // so a fresh process (Reexec) and this one start alike, under -count too
			s := script(c.name)
			if plugintest.InChild(t, s) {
				return
			}
			rep, err := plugintest.Check(s, plugintest.Options{Child: plugintest.Reexec(t), WantDigest: goodDigest})
			if err != nil {
				t.Fatal(err)
			}
			for _, l := range plugintest.Laws {
				o := rep.Outcome(l)
				switch {
				case l == c.want:
					if o.Verdict != plugintest.Fail {
						t.Errorf("law %s: %s (%s), want fail", l, o.Verdict, o.Detail)
					}
				case l == plugintest.LawPlatforms:
					// The transcript differs from the good stub's, by construction.
				case c.name == "map-order" && l == plugintest.LawProcesses:
					// Map order differs between processes too.
				case o.Verdict == plugintest.Fail:
					t.Errorf("law %s also fails: %s", l, o.Detail)
				}
			}
		})
	}
}

// LawPlatforms compares the digest with the committed one, and is not checked without one.
func TestPlatformsCompareTheCommittedDigest(t *testing.T) {
	s := script("good")
	rep, err := plugintest.Check(s, plugintest.Options{WantDigest: strings.Repeat("0", 64)})
	if err != nil {
		t.Fatal(err)
	}
	if o := rep.Outcome(plugintest.LawPlatforms); o.Verdict != plugintest.Fail {
		t.Errorf("a wrong committed digest: %s, want fail", o.Verdict)
	}
	rep, err = plugintest.Check(s, plugintest.Options{})
	if err != nil {
		t.Fatal(err)
	}
	for _, l := range []plugintest.Law{plugintest.LawPlatforms, plugintest.LawProcesses} {
		if o := rep.Outcome(l); o.Verdict != plugintest.NotChecked {
			t.Errorf("law %s with nothing to compare: %s, want not_checked", l, o.Verdict)
		}
	}
}

// The driver follows H4's same-instant order: calls at an instant, then the wake, then the
// calls made after it; and a wake named with no work held does not keep the run open.
func TestTheDriverFollowsTheSameInstantOrder(t *testing.T) {
	tr, err := script("good").Run(nil)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, e := range tr.Entries {
		got = append(got, fmt.Sprintf("%d %s %s", e.At, e.Call, e.Output))
	}
	want := []string{
		"0 start ", "0 Observe ok 1", "50 Tick ticked 1, sum 1",
		"100 Observe ok 2", "100 Observe ok 3", "100 Observe ok 4",
		"150 Tick ticked 3, sum 10", "150 Observe ok 5", "200 Tick ticked 1, sum 15",
		"-1 Finish ",
	}
	if strings.Join(got, "\n") != strings.Join(want, "\n") {
		t.Errorf("transcript:\n%s\nwant:\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
	if tr.Report != "15" {
		t.Errorf("report %q, want 15", tr.Report)
	}
}

// Every order of a group is tried: 3! orders of the burst.
func TestEveryOrderOfAGroupIsTried(t *testing.T) {
	s := script("good")
	seen := map[string]bool{}
	counting := countingSubject{s, seen}
	if _, err := plugintest.Check(counting, plugintest.Options{}); err != nil {
		t.Fatal(err)
	}
	var orders []string
	for o := range seen {
		orders = append(orders, o)
	}
	sort.Strings(orders)
	if len(orders) != 6 {
		t.Errorf("orders tried %v, want all six of three calls", orders)
	}
}

type countingSubject struct {
	plugintest.Subject
	seen map[string]bool
}

func (c countingSubject) Run(order [][]int) (plugintest.Transcript, error) {
	if order != nil {
		c.seen[fmt.Sprint(order)] = true
	}
	return c.Subject.Run(order)
}

// A wake that one call of an unordered group makes due at its instant runs after the whole
// group, so a plugin whose answers do not depend on the order passes law 2 even when its first
// call, whichever it is, asks to be woken at once.
func TestAWakeAnUnorderedCallMakesDueWaitsForTheGroup(t *testing.T) {
	s := script("eager")
	s.Calls = []plugintest.Call[ticker]{
		{At: 10, Name: "Observe", AfterWake: true, Unordered: "late", Do: func(p ticker, now int64) (string, error) { return p.Observe(now, 1), nil }},
		{At: 10, Name: "Observe", AfterWake: true, Unordered: "late", Do: func(p ticker, now int64) (string, error) { return p.Observe(now, 2), nil }},
	}
	rep, err := plugintest.Check(s, plugintest.Options{})
	if err != nil {
		t.Fatal(err)
	}
	if o := rep.Outcome(plugintest.LawUnorderedCalls); o.Verdict != plugintest.Pass {
		t.Errorf("law 2: %s (%s), want pass", o.Verdict, o.Detail)
	}
}

// A run that ends before its script does establishes no law: Check refuses it.
func TestARunCutShortChecksNoLaw(t *testing.T) {
	s := script("good")
	s.Calls = append(s.Calls, plugintest.Call[ticker]{At: 400, Name: "Fail", Do: func(ticker, int64) (string, error) { return "", fmt.Errorf("refused") }})
	if _, err := plugintest.Check(s, plugintest.Options{}); err == nil || !strings.Contains(err.Error(), "did not run to its end") {
		t.Errorf("Check of a run cut short: %v, want a refusal", err)
	}
}

// A malformed script is refused, not run.
func TestAMalformedScriptIsRefused(t *testing.T) {
	do := func(ticker, int64) (string, error) { return "", nil }
	for name, calls := range map[string][]plugintest.Call[ticker]{
		"out of order":          {{At: 10, Name: "a", Do: do}, {At: 5, Name: "b", Do: do}},
		"before after wake":     {{At: 10, Name: "a", AfterWake: true, Do: do}, {At: 10, Name: "b", Do: do}},
		"group of one":          {{At: 10, Name: "a", Unordered: "g", Do: do}},
		"group across instants": {{At: 10, Name: "a", Unordered: "g", Do: do}, {At: 11, Name: "b", Unordered: "g", Do: do}},
		"group not adjacent":    {{At: 10, Name: "a", Unordered: "g", Do: do}, {At: 10, Name: "a", Unordered: "g", Do: do}, {At: 10, Name: "c", Do: do}, {At: 10, Name: "b", Unordered: "g", Do: do}},
		"no Do":                 {{At: 10, Name: "a"}},
	} {
		s := script("good")
		s.Calls = calls
		if _, err := s.Run(nil); err == nil {
			t.Errorf("%s: ran, want refused", name)
		}
	}
}

// A child that never ran (its executable could not be started) leaves the process law not
// checked, with the reason; a child that ran and failed breaks it.
func TestAChildThatCannotRunLeavesTheProcessLawNotChecked(t *testing.T) {
	_, err := plugintest.ChildTranscript(exec.Command(filepath.Join(t.TempDir(), "absent")))
	if !errors.Is(err, plugintest.ErrNoChild) {
		t.Errorf("an absent executable: %v, want ErrNoChild", err)
	}
	_, err = plugintest.ChildTranscript(exec.Command(os.Args[0], "-test.run=^$")) // runs, prints no transcript
	if err == nil || errors.Is(err, plugintest.ErrNoChild) {
		t.Errorf("a child that ran and printed no transcript: %v, want an error that is not ErrNoChild", err)
	}
	for _, c := range []struct {
		err  error
		want plugintest.Verdict
	}{
		{fmt.Errorf("%w: os.Executable: unsupported", plugintest.ErrNoChild), plugintest.NotChecked},
		{errors.New("exit status 2"), plugintest.Fail},
	} {
		child := func(int) (plugintest.Transcript, error) { return plugintest.Transcript{}, c.err }
		rep, err := plugintest.Check(script("good"), plugintest.Options{Child: child})
		if err != nil {
			t.Fatal(err)
		}
		if o := rep.Outcome(plugintest.LawProcesses); o.Verdict != c.want || !strings.Contains(o.Detail, c.err.Error()) {
			t.Errorf("child error %q: %s (%s), want %s naming it", c.err, o.Verdict, o.Detail, c.want)
		}
	}
}

// The timer law is not passed by a script that never wakes the instance: with no wake call, or
// with one that never falls due, an answer after the instance's own wake was never checked.
func TestTheTimerLawIsNotCheckedWithoutAWake(t *testing.T) {
	noWake := script("good")
	noWake.Wake = nil
	neverDue := script("good")
	neverDue.Calls = neverDue.Calls[:1] // wake named at 50, but no call or work keeps the run open
	neverDue.Horizon = 10
	for name, s := range map[string]*plugintest.Script[ticker, int]{"no wake call": noWake, "no wake due": neverDue} {
		rep, err := plugintest.Check(s, plugintest.Options{})
		if err != nil {
			t.Fatal(err)
		}
		if o := rep.Outcome(plugintest.LawTimer); o.Verdict != plugintest.NotChecked {
			t.Errorf("%s: timer law %s (%s), want not_checked", name, o.Verdict, o.Detail)
		}
	}
}
