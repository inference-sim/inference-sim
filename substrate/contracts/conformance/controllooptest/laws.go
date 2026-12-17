package controllooptest

import (
	"errors"
	"fmt"
	"reflect"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/plugintest"
	"github.com/inference-sim/inference-sim/substrate/contracts/controlloop"
)

// The control-loop laws, beside the base laws (plugintest.Laws).
const (
	// LawDecision: every decision is one the contract allows (controlloop.CheckDecision).
	LawDecision plugintest.Law = "control-loop/decision"
	// LawStatus: Status never names held work, and after a wake reports its decision.
	LawStatus plugintest.Law = "control-loop/status"
	// LawInput: the loop leaves every view it is handed, and the order of its lists, as handed,
	// at that wake and at every later one.
	LawInput plugintest.Law = "control-loop/input"
	// LawRecord: the loop states verified or validated evidence with a source through
	// pluginrecord.Evidenced, as a Result of a run with it requires (SIM-14, #2826 H4). Its
	// registration names the upstream controller it models and its version, or Register refused
	// it when the binary started.
	LawRecord plugintest.Law = "control-loop/record"
)

// Laws lists the control-loop laws in report order, after the base laws.
var Laws = []plugintest.Law{LawDecision, LawStatus, LawInput, LawRecord}

// evidencedPkg and evidencedType name pluginrecord.Evidence, the type Evidenced's method returns.
// The suite reads it by reflection: SUB-1 holds a conformance package to the standard library
// and other contracts, and pluginrecord brings the Result's types and a YAML library with it.
// The suite's own tests import pluginrecord, so a change to the type fails them.
const (
	evidencedPkg  = "github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginrecord"
	evidencedType = "Evidence"
)

// record is the outcome of LawRecord for the case's loop, on a fresh instance.
func (s *subject) record() plugintest.Outcome {
	if s.recorded != nil {
		return *s.recorded
	}
	o := plugintest.Outcome{Law: LawRecord, Verdict: plugintest.Fail}
	defer func() { s.recorded = &o }()
	// Register already refused a registration whose upstream is blank or padded, so the
	// binary carrying it never started; the law reports the upstream the record will name.
	reg, _ := controlloop.Seam.Data(s.c.Plugin)
	in, err := s.script.New()
	if err != nil {
		o.Detail = err.Error()
		return o
	}
	var kind string
	var sources int
	if err := in.Call("Evidence", func(p controlloop.Loop) error {
		var err error
		kind, sources, err = evidenceOf(p)
		return err
	}); err != nil {
		o.Detail = err.Error()
		return o
	}
	if (kind != "verified" && kind != "validated") || sources == 0 {
		o.Detail = fmt.Sprintf("the loop states %q evidence with %d sources; a control loop states verified or validated evidence with a source, or its Result could not state its validation status (SIM-14)", kind, sources)
		return o
	}
	o.Verdict, o.Detail = plugintest.Pass, fmt.Sprintf("the loop models %s %s and states %s evidence", reg.Upstream.Controller, reg.Upstream.Version, kind)
	return o
}

// evidenceOf calls p's pluginrecord.Evidenced method and returns its evidence's kind and number
// of sources; an error when p does not implement Evidenced, its call fails, or it states none.
func evidenceOf(p controlloop.Loop) (kind string, sources int, err error) {
	m := reflect.ValueOf(p).MethodByName("Evidence")
	errType := reflect.TypeOf((*error)(nil)).Elem()
	if !m.IsValid() || m.Type().NumIn() != 0 || m.Type().NumOut() != 2 || m.Type().Out(1) != errType ||
		m.Type().Out(0).PkgPath() != evidencedPkg || m.Type().Out(0).Name() != evidencedType {
		return "", 0, errors.New("the loop does not implement pluginrecord.Evidenced, so it states no evidence")
	}
	out := m.Call(nil)
	if e, _ := out[1].Interface().(error); e != nil {
		return "", 0, e
	}
	st := out[0].FieldByName("Status")
	if st.IsNil() {
		return "", 0, errors.New("the loop states no evidence (pluginrecord.Evidence.Status is nil)")
	}
	return st.Elem().FieldByName("Status").String(), st.Elem().FieldByName("Sources").Len(), nil
}

// laws returns the outcome of each control-loop law on tr, the transcript of the run whose wakes
// s recorded, in the order of Laws.
func (s *subject) laws(tr plugintest.Transcript) []plugintest.Outcome {
	var wakes []plugintest.Entry // the transcript's wakes that returned, in order
	answers := 0
	status := plugintest.Outcome{Law: LawStatus}
	for _, e := range tr.Entries {
		if !e.Hosted {
			continue
		}
		answers++
		if e.Call == s.script.WakeCall && e.Index == -1 {
			wakes = append(wakes, e)
		}
		if e.Status.Held != "" && status.Verdict == "" {
			status.Verdict, status.Detail = plugintest.Fail, fmt.Sprintf("after %s at %d the loop names held work %q; a loop holds no work the run waits on", e.Call, e.At, e.Status.Held)
		}
	}
	// Every wake that returned is in both lists, in order: a wake that failed is in neither (it
	// records no Status), and Check refuses its run.
	if status.Verdict == "" {
		for i, e := range wakes[:min(len(wakes), len(s.wakes))] {
			if want := controlloop.StatusOf(s.wakes[i].decision); e.Status.HasWake != want.HasWake || (want.HasWake && e.Status.NextWake != want.NextWake) {
				status.Verdict, status.Detail = plugintest.Fail, fmt.Sprintf("after the wake at %d Status names %s, the decision %s", e.At, wakeText(e.Status.HasWake, e.Status.NextWake), wakeText(want.HasWake, want.NextWake))
				break
			}
		}
	}
	if status.Verdict == "" { // a Loop is plugin.Hosted, so every answer was read, the start's included
		status.Verdict, status.Detail = plugintest.Pass, fmt.Sprintf("%d answers, %d of them wakes, named no held work, and every wake's Status reported its decision", answers, len(wakes))
	}

	decision := plugintest.Outcome{Law: LawDecision}
	input := plugintest.Outcome{Law: LawInput}
	for _, w := range s.wakes {
		if err := controlloop.CheckDecision(w.now, w.view, w.decision); err != nil && decision.Verdict == "" {
			decision.Verdict, decision.Detail = plugintest.Fail, fmt.Sprintf("the wake at %d: %v", w.now, err)
		}
		if w.changed != "" && input.Verdict == "" {
			input.Verdict, input.Detail = plugintest.Fail, fmt.Sprintf("when the wake at %d returned, the loop had changed %s", w.now, w.changed)
		}
	}
	for _, o := range []*plugintest.Outcome{&decision, &input} {
		switch {
		case o.Verdict != "":
		case len(s.wakes) == 0:
			o.Verdict, o.Detail = plugintest.NotChecked, "the loop was never woken"
		case o.Law == LawDecision:
			o.Verdict, o.Detail = plugintest.Pass, fmt.Sprintf("%d decisions were ones the contract allows", len(s.wakes))
		default:
			o.Verdict, o.Detail = plugintest.Pass, fmt.Sprintf("%d wakes left their views as handed", len(s.wakes))
		}
	}
	return []plugintest.Outcome{decision, status, input, s.record()}
}

func wakeText(has bool, at int64) string {
	if !has {
		return "no wake"
	}
	return fmt.Sprintf("a wake at %d", at)
}

// Check runs every law on c: the base laws (plugintest.Check, with opt) and the control-loop
// laws, on a run of its own in script order. The report lists the base laws, then Laws. An error
// is a case that cannot run (malformed, a loop that fails to build or to wake, or more wakes
// than plugintest.DefaultMaxWakes), over which no law is established.
func Check(c Case, opt plugintest.Options) (plugintest.Report, error) {
	s, err := newSubject(c, false)
	if err != nil {
		return plugintest.Report{}, err
	}
	return s.check(opt)
}

func (s *subject) check(opt plugintest.Options) (plugintest.Report, error) {
	rep, err := plugintest.Check(s, opt)
	if err != nil {
		return plugintest.Report{}, err
	}
	tr, err := s.Run(nil)
	if err != nil {
		return plugintest.Report{}, err
	}
	rep.Outcomes = append(rep.Outcomes, s.laws(tr)...)
	return rep, nil
}

// TestLaws checks every law on c and fails t on a broken one, as plugintest.TestLaws does for
// the base laws: it runs the process law by re-executing the test binary for t alone, so a test
// or subtest calls it at most once, and logs a law not checked with its reason. It returns the
// report.
func TestLaws(t plugintest.TB, c Case, opt plugintest.Options) plugintest.Report {
	t.Helper()
	s, err := newSubject(c, false)
	if err != nil {
		t.Fatal(err)
		return plugintest.Report{}
	}
	if plugintest.InChild(t, s) {
		return plugintest.Report{}
	}
	opt.Child = plugintest.Reexec(t)
	rep, err := s.check(opt)
	if err != nil {
		t.Fatal(err)
		return plugintest.Report{}
	}
	for _, o := range rep.Outcomes {
		switch o.Verdict {
		case plugintest.Fail:
			t.Errorf("law %s broken: %s", o.Law, o.Detail)
		case plugintest.NotChecked:
			t.Logf("law %s not checked: %s", o.Law, o.Detail)
		}
	}
	return rep
}

// InChild reports whether this process is the child plugintest.Reexec started for t, for a test
// that runs Check on c with Options.Child set to plugintest.Reexec(t). If it is, it runs c once
// in script order and prints its transcript (plugintest.InChild), and the test returns without
// checking anything else. A malformed case fails t.
func InChild(t plugintest.TB, c Case) bool {
	t.Helper()
	s, err := newSubject(c, false)
	if err != nil {
		t.Fatal(err)
		return false
	}
	return plugintest.InChild(t, s)
}
