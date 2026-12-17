package controlloop

import (
	"math"
	"reflect"
	"strings"
	"testing"
)

// goodView is a view that keeps every rule at now = 100: a prefill/decode pool and a pool that
// is not disaggregated, with pods in every state.
func goodView() View {
	return View{Pools: []Pool{{
		Name: "chat",
		Roles: []Group{{
			Role: RolePrefillDecode,
			Pods: []Pod{
				{ID: "chat-1", State: Ready, Metrics: []Metric{
					{Name: "requests_completed_total", Kind: Counter, Unit: "requests", Scope: ScopePod, Value: 40, Published: 90},
					{Name: "requests_waiting", Kind: Gauge, Unit: "requests", Scope: ScopePod, Value: 3, Published: 90},
				}},
				{ID: "chat-2", State: Draining},
				{ID: "chat-3", State: Pending},
			},
			Counts: Counts{Pending: 1, Ready: 1, Draining: 1},
		}},
		Gateway: []Metric{{Name: "requests_total", Kind: Counter, Unit: "requests", Scope: ScopeGateway, Value: 70, Published: 100}},
		Router:  []Metric{{Name: FlowControlQueueLength, Kind: Gauge, Unit: "requests", Scope: ScopePool, Value: 2, Published: 100}},
	}, {
		Name: "pd",
		Roles: []Group{
			{Role: RoleDecode, Pods: []Pod{{ID: "pd-d1", State: Ready}, {ID: "pd-d2", State: Loading}}, Counts: Counts{Loading: 1, Ready: 1}},
			{Role: RolePrefill, Pods: []Pod{{ID: "pd-p1", State: Ready}}, Counts: Counts{Ready: 1}},
		},
	}}}
}

func TestAViewThatKeepsEveryRuleIsValid(t *testing.T) {
	if err := goodView().Validate(100); err != nil {
		t.Fatal(err)
	}
	if err := (View{}).Validate(0); err != nil {
		t.Errorf("an empty view: %v", err)
	}
}

// Each rule of one view, broken alone, is refused naming what broke it.
func TestEachBrokenViewRuleIsRefused(t *testing.T) {
	chat := func(v *View) *Group { return &v.Pools[0].Roles[0] }
	pod := func(v *View) *Metric { return &v.Pools[0].Roles[0].Pods[0].Metrics[0] }
	cases := []struct {
		name   string
		now    int64
		mutate func(v *View)
		want   string
	}{
		{"pool without a name", 100, func(v *View) { v.Pools[0].Name = "" }, "has no name"},
		{"pools out of order", 100, func(v *View) { v.Pools[0], v.Pools[1] = v.Pools[1], v.Pools[0] }, "pools are listed by name"},
		{"a pool twice", 100, func(v *View) { v.Pools[1].Name = "chat" }, "pools are listed by name, each once"},
		{"pool without roles", 100, func(v *View) { v.Pools[1].Roles = nil }, "has no role"},
		{"unknown role", 100, func(v *View) { v.Pools[1].Roles[1].Role = "encode" }, "not one the contract names"},
		{"roles out of order", 100, func(v *View) { r := v.Pools[1].Roles; r[0], r[1] = r[1], r[0] }, "roles are listed by name"},
		{"a role twice", 100, func(v *View) {
			v.Pools[1].Roles[1] = v.Pools[1].Roles[0]
			v.Pools[1].Roles[1].Pods = nil
			v.Pools[1].Roles[1].Counts = Counts{}
		}, "each once"},
		{"unified role beside P/D roles", 100, func(v *View) {
			v.Pools[1].Roles = append(v.Pools[1].Roles, Group{Role: RolePrefillDecode})
		}, "either disaggregated or not"},
		{"pod without an ID", 100, func(v *View) { chat(v).Pods[1].ID = "" }, "has no ID"},
		{"a pod ID twice", 100, func(v *View) { v.Pools[1].Roles[1].Pods[0].ID = "pd-d1" }, "is in one pool and role"},
		{"a pod ID in two pools", 100, func(v *View) { v.Pools[1].Roles[0].Pods[0].ID = "chat-1" }, "is in one pool and role"},
		{"unknown state", 100, func(v *View) { chat(v).Pods[2].State = "scheduling" }, "state \"scheduling\""},
		{"counts that differ from the pods", 100, func(v *View) { chat(v).Counts.Ready = 2 }, "but its pods are"},
		{"draining counted as ready", 100, func(v *View) { chat(v).Counts = Counts{Pending: 1, Ready: 2} }, "but its pods are"},
		{"metric without a name", 100, func(v *View) { pod(v).Name = "" }, "has no name"},
		{"metrics out of order", 100, func(v *View) { m := chat(v).Pods[0].Metrics; m[0], m[1] = m[1], m[0] }, "metrics are listed by name"},
		{"a metric twice", 100, func(v *View) { chat(v).Pods[0].Metrics[1].Name = "requests_completed_total" }, "each once"},
		{"unknown kind", 100, func(v *View) { pod(v).Kind = "histogram" }, "kind \"histogram\""},
		{"no unit", 100, func(v *View) { pod(v).Unit = "" }, "has no unit"},
		{"pod metric with pool scope", 100, func(v *View) { pod(v).Scope = ScopePool }, "has scope \"pool\""},
		{"gateway metric with pod scope", 100, func(v *View) { v.Pools[0].Gateway[0].Scope = ScopePod }, "has scope \"pod\""},
		{"router value with gateway scope", 100, func(v *View) { v.Pools[0].Router[0].Scope = ScopeGateway }, "has scope \"gateway\""},
		{"NaN", 100, func(v *View) { pod(v).Value = math.NaN() }, "not finite"},
		{"infinity", 100, func(v *View) { chat(v).Pods[0].Metrics[1].Value = math.Inf(1) }, "not finite"},
		{"negative counter", 100, func(v *View) { pod(v).Value = -1 }, "is negative"},
		{"published after now", 89, func(*View) {}, "published at 90"},
		{"published before the run", 100, func(v *View) { pod(v).Published = -1 }, "published at -1"},
		{"gateway gauge", 100, func(v *View) { v.Pools[0].Gateway[0].Kind = Gauge }, "cumulative counters"},
		{"unknown router accessor", 100, func(v *View) { v.Pools[0].Router[0].Name = "router_score" }, "not a router accessor"},
		{"router accessor with the wrong kind", 100, func(v *View) { v.Pools[0].Router[0].Kind = Counter }, "is a counter in \"requests\"; the contract makes it a gauge in \"requests\""},
		{"router accessor with the wrong unit", 100, func(v *View) { v.Pools[0].Router[0].Unit = "seconds" }, "is a gauge in \"seconds\"; the contract makes it a gauge in \"requests\""},
		{"router accessor with the wrong kind and unit", 100, func(v *View) { v.Pools[0].Router[0].Kind, v.Pools[0].Router[0].Unit = Counter, "seconds" }, "is a counter in \"seconds\""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			v := goodView()
			c.mutate(&v)
			err := v.Validate(c.now)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Errorf("Validate: %v, want an error containing %q", err, c.want)
			}
		})
	}
}

// A negative gauge is a value like any other: only a counter is never negative.
func TestANegativeGaugeIsValid(t *testing.T) {
	v := goodView()
	v.Pools[0].Roles[0].Pods[0].Metrics[1].Value = -5
	if err := v.Validate(100); err != nil {
		t.Error(err)
	}
}

// Clone shares no slice with the view: changing every list of the copy leaves the view as it
// was.
func TestACloneSharesNothing(t *testing.T) {
	v := goodView()
	c := v.Clone()
	if !reflect.DeepEqual(v, c) {
		t.Fatal("the clone differs from the view")
	}
	c.Pools[0].Name = "x"
	c.Pools[0].Roles[0].Role = RoleDecode
	c.Pools[0].Roles[0].Pods[0].ID = "x"
	c.Pools[0].Roles[0].Pods[0].Metrics[0].Value = 1e9
	c.Pools[0].Gateway[0].Value = 1e9
	c.Pools[0].Router[0].Value = 1e9
	if !reflect.DeepEqual(v, goodView()) {
		t.Error("changing the clone changed the view")
	}
	if (View{}).Clone().Pools != nil {
		t.Error("the clone of an empty view has pools")
	}
}

func TestPoolAndGroupFindByName(t *testing.T) {
	v := goodView()
	p, ok := v.Pool("pd")
	if !ok || p.Name != "pd" {
		t.Fatalf("Pool(pd): %v %v", p.Name, ok)
	}
	if _, ok := v.Pool("absent"); ok {
		t.Error("Pool(absent) found one")
	}
	if g, ok := p.Group(RolePrefill); !ok || g.Role != RolePrefill {
		t.Errorf("Group(prefill): %v %v", g.Role, ok)
	}
	if _, ok := p.Group(RolePrefillDecode); ok {
		t.Error("a P/D pool has the unified role")
	}
}
