package controllooptest_test

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/controllooptest"
	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/plugintest"
	"github.com/inference-sim/inference-sim/substrate/contracts/controlloop"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginrecord"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result/pluginrec"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
)

// stub is the good loop: from its first wake at 0 it wakes every period and sets each role of
// each pool to one replica per four waiting requests, at least one. Each bad variant breaks one
// rule.
type stub struct {
	bad    string
	period int64
	last   controlloop.Decision
	kept   *controlloop.View // "keeps-input": the view of the last wake, kept
}

var sharedWakes int // "shared": state every instance in the process sees

func (s *stub) Wake(now int64, v controlloop.View) (controlloop.Decision, error) {
	if s.bad == "fails" && now > 0 {
		return controlloop.Decision{}, errors.New("the loop failed")
	}
	switch s.bad {
	case "keeps-input": // edits, at this wake, the view it kept from the last one
		if s.kept != nil {
			for _, p := range s.kept.Pools {
				for _, g := range p.Roles {
					for i, j := 0, len(g.Pods)-1; i < j; i, j = i+1, j-1 {
						g.Pods[i], g.Pods[j] = g.Pods[j], g.Pods[i]
					}
				}
			}
		}
		s.kept = &v
	case "renames-pool": // makes its view fit its decision
		v.Pools[0].Name = "absent"
	}
	var d controlloop.Decision
	for pi, p := range v.Pools {
		for gi, g := range p.Roles {
			switch s.bad {
			case "sorts-input": // newest first, in the view it was handed
				for i, j := 0, len(g.Pods)-1; i < j; i, j = i+1, j-1 {
					g.Pods[i], g.Pods[j] = g.Pods[j], g.Pods[i]
				}
			case "edits-input":
				if len(g.Pods) > 0 && len(g.Pods[0].Metrics) > 0 {
					v.Pools[pi].Roles[gi].Pods[0].Metrics[0].Value = 0
				}
			}
			waiting := 0.0
			for _, pod := range g.Pods {
				for _, m := range pod.Metrics {
					if m.Name == "requests_waiting" {
						waiting += m.Value
					}
				}
			}
			n := max(1, int(waiting+3)/4)
			d.Actions = append(d.Actions, controlloop.Action{Pool: p.Name, Role: g.Role, Replicas: n})
		}
	}
	switch s.bad {
	case "unknown-pool":
		d.Actions = append(d.Actions, controlloop.Action{Pool: "absent", Role: controlloop.RolePrefillDecode, Replicas: 1})
	case "negative":
		d.Actions[0].Replicas = -1
	case "twice":
		d.Actions = append(d.Actions, d.Actions[0])
	case "shared":
		sharedWakes++
		d.Actions[0].Replicas = sharedWakes
	}
	d.NextWake, d.HasWake = now+s.period, true
	if s.bad == "rewake" {
		d.NextWake = now
	}
	s.last = d
	return d, nil
}

func (s *stub) Status(int64) plugin.Status {
	st := controlloop.StatusOf(s.last)
	if s.last.Actions == nil && !s.last.HasWake && s.bad != "silent" { // before the first wake
		st = plugin.Status{NextWake: 0, HasWake: true}
	}
	switch s.bad {
	case "held":
		st.Held = "1 scale-up in flight"
	case "status-lies":
		if st.HasWake && st.NextWake > 0 {
			st.NextWake++
		}
	}
	return st
}

func (s *stub) Settings() (plugin.Settings, error) { return plugin.Settings{}, nil }

func (s *stub) Finish() (controlloop.Report, error) { return controlloop.Report{}, nil }

// Evidence states verified evidence; "no-evidence" states none, "conformant" only conformant
// evidence and "no-source" verified evidence that cites nothing.
func (s *stub) Evidence() (pluginrecord.Evidence, error) {
	ev := pluginrec.Evidence{Status: pluginrec.EvidenceVerified, Strength: pluginrec.Strength{Coverage: "this test", Cases: 1, Sampling: pluginrec.SamplingExhaustive, Bound: "exact"},
		Sources: []coefficient.Source{{Kind: vocab.SourceModel, Cite: "controllooptest_test.go", Role: vocab.RolePrimary}}}
	switch s.bad {
	case "no-evidence":
		return pluginrecord.Evidence{}, nil
	case "conformant":
		ev.Status = pluginrec.EvidenceConformant
	case "no-source":
		ev.Sources = nil
	}
	return pluginrecord.Evidence{Status: &ev}, nil
}

var variants = []string{"good", "unknown-pool", "negative", "twice", "rewake", "held", "status-lies", "sorts-input", "edits-input", "keeps-input", "renames-pool", "shared", "silent", "fails", "no-evidence", "conformant", "no-source"}

func init() {
	for _, v := range variants {
		bad := v
		if v == "good" {
			bad = ""
		}
		controlloop.Seam.Register(v, func(b plugin.Build[controlloop.Host]) (controlloop.Loop, error) {
			// The period's jitter comes from a named stream, so it is the same in every run.
			return &stub{bad: bad, period: 15_000_000 + b.Streams.Stream("jitter").Int63n(1000)}, nil
		}, controlloop.Registration{Upstream: controlloop.Upstream{Controller: "none: a test loop", Version: "v0"}})
	}
}

// churn is the standard churn case for the loop registered as name.
func churn(name string) controllooptest.Case {
	for _, c := range controllooptest.Standard(name) {
		if c.Name == "churn" {
			return c
		}
	}
	panic("no churn case")
}

// goodDigest is the good loop's transcript digest on the churn case, committed so this test,
// run on every platform CI builds, checks the platforms law there.
const goodDigest = "dc8588af604cdedb975c96a446abf87ded8ceec910d0071fc8fd9cc576b3bcef"

// The good loop passes every law but unordered-calls, which a loop's one call leaves nothing to
// check, the platforms law included against the committed digest, through TestLaws (which
// re-executes this test binary for the process law).
func TestTheGoodLoopPassesEveryLaw(t *testing.T) {
	rep := controllooptest.TestLaws(t, churn("good"), plugintest.Options{WantDigest: goodDigest})
	if len(rep.Outcomes) == 0 {
		return // the child half
	}
	if got, want := len(rep.Outcomes), len(plugintest.Laws)+len(controllooptest.Laws); got != want {
		t.Errorf("%d outcomes, want one for each of the %d laws listed", got, want)
	}
	for _, l := range append(append([]plugintest.Law(nil), plugintest.Laws...), controllooptest.Laws...) {
		want := plugintest.Pass
		if l == plugintest.LawUnorderedCalls {
			want = plugintest.NotChecked
		}
		if o := rep.Outcome(l); o.Verdict != want {
			t.Errorf("law %s: %s (%s), want %s", l, o.Verdict, o.Detail, want)
		}
	}
}

// Each known-bad loop is caught by the law it breaks and by no other: a wake at the instant of
// the wake that names it breaks the decision rule and the base timer law alike.
func TestEachBadLoopIsCaughtByTheLawItBreaks(t *testing.T) {
	cases := []struct {
		name string
		want []plugintest.Law
	}{
		{"unknown-pool", []plugintest.Law{controllooptest.LawDecision}},
		{"negative", []plugintest.Law{controllooptest.LawDecision}},
		{"twice", []plugintest.Law{controllooptest.LawDecision}},
		{"rewake", []plugintest.Law{controllooptest.LawDecision, plugintest.LawTimer}},
		{"held", []plugintest.Law{controllooptest.LawStatus}},
		{"status-lies", []plugintest.Law{controllooptest.LawStatus}},
		{"sorts-input", []plugintest.Law{controllooptest.LawInput}},
		{"edits-input", []plugintest.Law{controllooptest.LawInput}},
		// A pod order the loop reverses a wake later, in a view it kept, is caught at that wake.
		{"keeps-input", []plugintest.Law{controllooptest.LawInput}},
		// A decision is checked against the view as handed: renaming a pool in its view to fit an
		// action for that name does not make the action allowed.
		{"renames-pool", []plugintest.Law{controllooptest.LawDecision, controllooptest.LawInput}},
		{"shared", []plugintest.Law{plugintest.LawFreshInstances}},
		{"no-evidence", []plugintest.Law{controllooptest.LawRecord}},
		{"conformant", []plugintest.Law{controllooptest.LawRecord}},
		{"no-source", []plugintest.Law{controllooptest.LawRecord}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			sharedWakes = 0 // so a fresh process and this one start alike, under -count too
			cs := churn(c.name)
			if controllooptest.InChild(t, cs) {
				return
			}
			rep, err := controllooptest.Check(cs, plugintest.Options{Child: plugintest.Reexec(t), WantDigest: goodDigest})
			if err != nil {
				t.Fatal(err)
			}
			for _, o := range rep.Outcomes {
				want := false
				for _, l := range c.want {
					want = want || l == o.Law
				}
				switch {
				case want && o.Verdict != plugintest.Fail:
					t.Errorf("law %s: %s (%s), want fail", o.Law, o.Verdict, o.Detail)
				case !want && o.Verdict == plugintest.Fail && o.Law != plugintest.LawPlatforms:
					t.Errorf("law %s also fails: %s", o.Law, o.Detail)
				}
			}
		})
	}
}

// A loop that names no wake is never woken: the laws about its wakes are not checked, never
// passed, and its Status, read at the start, holds no work.
func TestALoopNeverWokenLeavesItsWakeLawsNotChecked(t *testing.T) {
	rep, err := controllooptest.Check(churn("silent"), plugintest.Options{})
	if err != nil {
		t.Fatal(err)
	}
	for l, want := range map[plugintest.Law]plugintest.Verdict{
		controllooptest.LawDecision: plugintest.NotChecked,
		controllooptest.LawInput:    plugintest.NotChecked,
		plugintest.LawTimer:         plugintest.NotChecked,
		controllooptest.LawStatus:   plugintest.Pass,
	} {
		if o := rep.Outcome(l); o.Verdict != want {
			t.Errorf("law %s: %s (%s), want %s", l, o.Verdict, o.Detail, want)
		}
	}
}

// A loop whose wake fails cannot be checked: Check refuses the case rather than pass a law.
func TestAFailingWakeChecksNoLaw(t *testing.T) {
	if _, err := controllooptest.Check(churn("fails"), plugintest.Options{}); err == nil || !strings.Contains(err.Error(), "did not run to its end") {
		t.Errorf("Check of a failing loop: %v, want a refusal", err)
	}
}

// The suite registered for the seam runs the standard cases through the base laws alone, as
// `blis plugins check` does: a good loop's cases run, and a broken control-loop law ends a case,
// naming the law and the breach.
func TestTheRegisteredSuiteFailsACaseOnABrokenControlLoopLaw(t *testing.T) {
	suite, ok := plugintest.SuiteOf(controlloop.SeamName)
	if !ok {
		t.Fatal("no suite is registered for the control-loop seam")
	}
	check := func(name string) []error {
		cases, err := suite(name)
		if err != nil {
			t.Fatal(err)
		}
		if len(cases) != 2 || cases[0].Name != "steady" || cases[1].Name != "churn" {
			t.Fatalf("cases %v, want steady and churn", cases)
		}
		var errs []error
		for _, c := range cases {
			rep, err := plugintest.Check(c.Subject, c.Options)
			if err == nil && rep.Failed() {
				err = fmt.Errorf("case %s: a base law failed: %+v", c.Name, rep.Outcomes)
			}
			errs = append(errs, err)
		}
		return errs
	}
	for _, err := range check("good") {
		if err != nil {
			t.Errorf("good: %v", err)
		}
	}
	for name, want := range map[string]string{
		"unknown-pool": "control-loop law control-loop/decision broken: the wake at 0: controlloop: action 3 names pool \"absent\"",
		"held":         "control-loop law control-loop/status broken",
		"sorts-input":  "control-loop law control-loop/input broken",
		"no-evidence":  "control-loop law control-loop/record broken: plugin control_loops/no-evidence#0: Evidence: the loop states no evidence",
	} {
		for _, err := range check(name) {
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Errorf("%s: %v, want an error containing %q", name, err, want)
			}
		}
	}
}

// A malformed case is refused before the loop is built.
func TestAMalformedCaseIsRefused(t *testing.T) {
	good := churn("good")
	cases := map[string]struct {
		mutate func(c *controllooptest.Case)
		want   string
	}{
		"no plugin":          {func(c *controllooptest.Case) { c.Plugin = "" }, "names no plugin"},
		"no steps":           {func(c *controllooptest.Case) { c.Steps = nil }, "the first step is at 0"},
		"a first step later": {func(c *controllooptest.Case) { c.Steps = c.Steps[1:] }, "the first step is at 0"},
		"steps out of order": {func(c *controllooptest.Case) { c.Steps[2].At = c.Steps[1].At }, "is not after step 1"},
		"an invalid view":    {func(c *controllooptest.Case) { c.Steps[3].View.Pools[0].Roles[0].Counts.Ready = 9 }, "step 3 at 45000000"},
		"a broken sequence":  {func(c *controllooptest.Case) { c.Steps[4].View.Pools[0].Gateway[0].Value = 0 }, "a counter never decreases"},
		"no horizon":         {func(c *controllooptest.Case) { c.Horizon = 0 }, "horizon 0"},
		// With one step, at 0, a horizon of 0 is not before the last step: only "after 0" refuses it.
		"one step, no horizon": {func(c *controllooptest.Case) { c.Steps = c.Steps[:1]; c.Horizon = 0 }, "horizon 0 is not after 0"},
		"a horizon too early":  {func(c *controllooptest.Case) { c.Horizon = c.Steps[len(c.Steps)-1].At - 1 }, "at or after the last step"},
	}
	for name, c := range cases {
		cs := good
		cs.Steps = append([]controllooptest.Step(nil), good.Steps...)
		for i := range cs.Steps {
			cs.Steps[i].View = cs.Steps[i].View.Clone()
		}
		c.mutate(&cs)
		if _, err := controllooptest.Check(cs, plugintest.Options{}); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want an error containing %q", name, err, c.want)
		}
		if _, err := controllooptest.Subject(cs); err == nil {
			t.Errorf("%s: Subject accepted it", name)
		}
	}
	unknown := good
	unknown.Plugin = "absent"
	if _, err := controllooptest.Check(unknown, plugintest.Options{}); err == nil || !strings.Contains(err.Error(), "has no plugin \"absent\"") {
		t.Errorf("an unknown plugin: %v, want a refusal naming it", err)
	}
}

// A loop is handed, at a wake at t, the view of the last step at or before t: each wake's
// actions are the good loop's for that step's view.
func TestAWakeIsHandedTheViewOfItsStep(t *testing.T) {
	c := churn("good")
	s, err := controllooptest.Subject(c)
	if err != nil {
		t.Fatal(err)
	}
	tr, err := s.Run(nil)
	if err != nil {
		t.Fatal(err)
	}
	wakes := 0
	for _, e := range tr.Entries {
		if e.Call != "Wake" {
			continue
		}
		wakes++
		step := c.Steps[0]
		for _, st := range c.Steps {
			if st.At <= e.At {
				step = st
			}
		}
		d, _ := (&stub{period: 1}).Wake(e.At, step.View.Clone())
		var want []string
		for _, a := range d.Actions {
			want = append(want, fmt.Sprintf("%s/%s=%d", a.Pool, a.Role, a.Replicas))
		}
		if prefix := "actions=[" + strings.Join(want, " ") + "] "; !strings.HasPrefix(e.Output, prefix) {
			t.Errorf("the wake at %d: %q, want the actions of the step at %d, %q", e.At, e.Output, step.At, prefix)
		}
		if e.At > 0 && e.At%15_000_000 == 0 {
			t.Errorf("the wake at %d falls on a step; the jitter should keep it off one, so the test tells the step before from the next", e.At)
		}
	}
	if wakes < 30 {
		t.Errorf("%d wakes in 600 s at a 15 s period", wakes)
	}
}
