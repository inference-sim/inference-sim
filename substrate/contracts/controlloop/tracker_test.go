package controlloop

import (
	"reflect"
	"strings"
	"testing"
)

// next is goodView one wake later, at 200: chat-2 has drained and gone, chat-3 is loading, a new
// pod chat-4 is pending, counters have grown and every value was published again.
func next() View {
	v := goodView()
	g := &v.Pools[0].Roles[0]
	g.Pods = []Pod{
		{ID: "chat-1", State: Ready, Metrics: []Metric{
			{Name: "requests_completed_total", Kind: Counter, Unit: "requests", Scope: ScopePod, Value: 55, Published: 190},
			{Name: "requests_waiting", Kind: Gauge, Unit: "requests", Scope: ScopePod, Value: 1, Published: 190},
		}},
		{ID: "chat-3", State: Loading},
		{ID: "chat-4", State: Pending},
	}
	g.Counts = Counts{Pending: 1, Loading: 1, Ready: 1}
	v.Pools[0].Gateway[0].Value, v.Pools[0].Gateway[0].Published = 90, 200
	v.Pools[0].Router[0].Value, v.Pools[0].Router[0].Published = 0, 200
	return v
}

func TestAWellFormedSequenceIsAccepted(t *testing.T) {
	var tr Tracker
	for i, s := range []struct {
		now int64
		v   View
	}{{100, goodView()}, {100, goodView()}, {200, next()}, {300, next()}} {
		if err := tr.Observe(s.now, s.v); err != nil {
			t.Fatalf("view %d at %d: %v", i, s.now, err)
		}
	}
}

// Each rule that spans views, broken alone in the second view, is refused naming it; the rules
// of one view are Validate's, which Observe applies first.
func TestEachBrokenSequenceRuleIsRefused(t *testing.T) {
	chat := func(v *View) *Group { return &v.Pools[0].Roles[0] }
	cases := []struct {
		name   string
		now    int64
		mutate func(v *View)
		want   string
	}{
		{"an invalid view", 200, func(v *View) { chat(v).Counts.Ready = 5 }, "but its pods are"},
		{"time going back", 99, func(*View) {}, "a view at 99 after one at 100"},
		{"a gone pod listed again", 300, func(v *View) {
			chat(v).Pods = append(chat(v).Pods, Pod{ID: "chat-2", State: Ready})
			chat(v).Counts.Ready++
		}, "pod \"chat-2\" was gone and is listed again"},
		{"a pod moved to another role", 200, func(v *View) {
			v.Pools[1].Roles[0].Pods[1].ID = "pd-p1"
			v.Pools[1].Roles[1].Pods = []Pod{{ID: "pd-p2", State: Ready}}
		}, "a pod stays in its pool and role"},
		{"old pods out of creation order", 200, func(v *View) { p := chat(v).Pods; p[0], p[1] = p[1], p[0] }, "pods are listed oldest first"},
		{"a new pod before an old one", 200, func(v *View) {
			p := chat(v).Pods
			chat(v).Pods = []Pod{p[0], p[2], p[1]}
		}, "pods are listed oldest first"},
		{"a pod counter that decreases", 200, func(v *View) { chat(v).Pods[0].Metrics[0].Value = 39 }, "counter \"requests_completed_total\" went from 40 to 39"},
		{"a gateway counter that decreases", 200, func(v *View) { v.Pools[0].Gateway[0].Value = 69 }, "counter \"requests_total\" went from 70 to 69"},
		{"a counter that becomes a gauge", 200, func(v *View) { chat(v).Pods[0].Metrics[0].Kind = Gauge }, "was a counter in \"requests\" and is a gauge"},
		{"a gauge that becomes a counter", 200, func(v *View) { chat(v).Pods[0].Metrics[1].Kind = Counter }, "was a gauge in \"requests\" and is a counter"},
		// The router accessor's kind and unit are the contract's, so a change is a view Validate
		// refuses, before the sequence is looked at.
		{"a router value that becomes a counter", 200, func(v *View) { v.Pools[0].Router[0].Kind = Counter }, "the contract makes it a gauge"},
		{"a unit that changes", 200, func(v *View) { chat(v).Pods[0].Metrics[1].Unit = "1" }, "and is a gauge in \"1\""},
		{"a gateway unit that changes", 200, func(v *View) { v.Pools[0].Gateway[0].Unit = "tokens" }, "a metric keeps its kind and unit"},
		// A metric's scope is fixed by the list it is in, so a scope change is a view Validate
		// refuses, before the sequence is looked at.
		{"a scope that changes", 200, func(v *View) { v.Pools[0].Gateway[0].Scope = ScopePool }, "has scope \"pool\" where the view holds \"gateway\" values"},
		{"a publication instant that goes back", 200, func(v *View) { v.Pools[0].Router[0].Published = 99 }, "published at 99, before the 100"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var tr Tracker
			if err := tr.Observe(100, goodView()); err != nil {
				t.Fatal(err)
			}
			if c.now == 300 { // chat-2 is gone at 200
				if err := tr.Observe(200, next()); err != nil {
					t.Fatal(err)
				}
			}
			v := next()
			c.mutate(&v)
			err := tr.Observe(c.now, v)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Errorf("Observe: %v, want an error containing %q", err, c.want)
			}
		})
	}
}

// A gauge may go down; a new pod starts its counters under its new ID.
func TestAGaugeMayFallAndANewPodStartsItsOwnCounters(t *testing.T) {
	var tr Tracker
	if err := tr.Observe(100, goodView()); err != nil {
		t.Fatal(err)
	}
	v := next()
	chat := &v.Pools[0].Roles[0]
	chat.Pods[2].Metrics = []Metric{{Name: "requests_completed_total", Kind: Counter, Unit: "requests", Scope: ScopePod, Value: 0, Published: 200}}
	if err := tr.Observe(200, v); err != nil {
		t.Error(err)
	}
}

// A view that breaks a rule is not recorded: the tracker accepts afterwards what it would have
// accepted before it.
func TestARefusedViewIsNotRecorded(t *testing.T) {
	var tr Tracker
	if err := tr.Observe(100, goodView()); err != nil {
		t.Fatal(err)
	}
	before := tr
	before.pods = map[string]*trackedPod{}
	for id, p := range tr.pods {
		cp := *p
		before.pods[id] = &cp
	}
	before.metrics = map[metricKey]Metric{}
	for k, m := range tr.metrics {
		before.metrics[k] = m
	}
	bad := next()
	bad.Pools[0].Gateway[0].Value = 1 // refused only after the pods were walked
	if err := tr.Observe(200, bad); err == nil {
		t.Fatal("a falling gateway counter was accepted")
	}
	if !reflect.DeepEqual(tr, before) {
		t.Error("a refused view changed the record")
	}
	if err := tr.Observe(200, next()); err != nil {
		t.Errorf("the view after a refused one: %v", err)
	}
}

// A counter that turns into a gauge and back cannot hide a fall: counter 10, gauge 1, counter 5
// is refused at the gauge.
func TestAKindChangeCannotHideAFallingCounter(t *testing.T) {
	at := func(kind Kind, value float64) View {
		v := goodView()
		m := &v.Pools[0].Roles[0].Pods[0].Metrics[0] // chat-1's requests_completed_total
		m.Kind, m.Value = kind, value
		return v
	}
	var tr Tracker
	if err := tr.Observe(100, at(Counter, 10)); err != nil {
		t.Fatal(err)
	}
	if err := tr.Observe(101, at(Gauge, 1)); err == nil || !strings.Contains(err.Error(), "keeps its kind") {
		t.Fatalf("the gauge: %v, want a refusal", err)
	}
	if err := tr.Observe(102, at(Counter, 5)); err == nil || !strings.Contains(err.Error(), "went from 10 to 5") {
		t.Errorf("the counter after the refused gauge: %v, want the fall from 10 refused", err)
	}
}
