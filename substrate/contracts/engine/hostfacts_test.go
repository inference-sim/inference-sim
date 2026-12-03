package engine

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"
)

func validFacts() HostFacts {
	sel := func(s string) Selector { return Selector{Series: s, Labels: []Label{{"model", "m"}}} }
	st := Some(Stated{})
	return HostFacts{
		Plan: PlanStatement{Page: st, Batch: st, Context: st},
		Admission: Admission{MaxInput: Some(units.Tokens(4096)), MaxTotal: Some(units.Tokens(8192)),
			SpeculationReserve: None[units.Tokens](), OverBound: OverBoundRefuse, Layers: []Layer{LayerFrontend, LayerScheduler}},
		Stream: Some(Stream{Interval: 4, Layer: LayerFrontend, PerRequest: PerRequestLarger}),
		Series: SeriesSet{Queued: sel("q"), Running: sel("r"), KVUsage: sel("kv"),
			PageSize: Some(sel("page")), BlockCount: None[Selector](), KVEvents: None[SeriesFormat]()},
		Roles:    []Role{RoleColocated},
		Recorded: []Labelled{{"order", "fcfs"}, {"preemption", "recompute"}},
	}
}

func TestValidHostFactsAreAccepted(t *testing.T) {
	if err := validFacts().Validate(); err != nil {
		t.Fatal(err)
	}
}

// Every fact is a stated value or an explicit absence: leaving any one out is refused, and the
// refusal names it.
func TestAnUnsetFactIsRefusedByName(t *testing.T) {
	for _, tc := range []struct {
		field string
		mut   func(*HostFacts)
	}{
		{"Admission.MaxInput", func(h *HostFacts) { h.Admission.MaxInput = Optional[units.Tokens]{} }},
		{"Admission.MaxTotal", func(h *HostFacts) { h.Admission.MaxTotal = Optional[units.Tokens]{} }},
		{"Admission.SpeculationReserve", func(h *HostFacts) { h.Admission.SpeculationReserve = Optional[units.Tokens]{} }},
		{"Admission.OverBound", func(h *HostFacts) { h.Admission.OverBound = "" }},
		{"Admission.Layers", func(h *HostFacts) { h.Admission.Layers = nil }},
		{"Stream", func(h *HostFacts) { h.Stream = Optional[Stream]{} }},
		{"Series.Queued", func(h *HostFacts) { h.Series.Queued = Selector{} }},
		{"Series.Running", func(h *HostFacts) { h.Series.Running = Selector{} }},
		{"Series.KVUsage", func(h *HostFacts) { h.Series.KVUsage = Selector{} }},
		{"Series.PageSize", func(h *HostFacts) { h.Series.PageSize = Optional[Selector]{} }},
		{"Series.BlockCount", func(h *HostFacts) { h.Series.BlockCount = Optional[Selector]{} }},
		{"Series.KVEvents", func(h *HostFacts) { h.Series.KVEvents = Optional[SeriesFormat]{} }},
		{"Roles", func(h *HostFacts) { h.Roles = nil }},
		{"Plan.Page", func(h *HostFacts) { h.Plan.Page = Optional[Stated]{} }},
		{"Plan.Batch", func(h *HostFacts) { h.Plan.Batch = Optional[Stated]{} }},
		{"Plan.Context", func(h *HostFacts) { h.Plan.Context = Optional[Stated]{} }},
	} {
		h := validFacts()
		tc.mut(&h)
		err := h.Validate()
		if err == nil || !strings.Contains(err.Error(), tc.field) {
			t.Errorf("%s left unset: want a refusal naming it, got %v", tc.field, err)
		}
	}
}

func TestAnAbsenceIsNotAnUnsetField(t *testing.T) {
	h := validFacts()
	h.Stream = None[Stream]()
	h.Series.PageSize = None[Selector]()
	h.Admission.MaxInput = None[units.Tokens]()
	if err := h.Validate(); err != nil {
		t.Fatalf("an engine that streams every token, has no pages and bounds no input is valid: %v", err)
	}
	if _, ok := h.Stream.Get(); ok {
		t.Fatal("an absence yields no value")
	}
}

func TestInconsistentFactsAreRefused(t *testing.T) {
	for name, mut := range map[string]func(*HostFacts){
		"a zero bound":     func(h *HostFacts) { h.Admission.MaxTotal = Some(units.Tokens(0)) },
		"a repeated layer": func(h *HostFacts) { h.Admission.Layers = []Layer{LayerScheduler, LayerScheduler} },
		"an unknown layer": func(h *HostFacts) { h.Admission.Layers = []Layer{"proxy"} },
		"a stream interval of zero": func(h *HostFacts) {
			h.Stream = Some(Stream{Interval: 0, Layer: LayerFrontend, PerRequest: PerRequestIgnore})
		},
		"an open per-request rule": func(h *HostFacts) { h.Stream = Some(Stream{Interval: 2, Layer: LayerFrontend, PerRequest: "smallest"}) },
		"unsorted labels": func(h *HostFacts) {
			h.Series.Queued.Labels = []Label{{"z", "1"}, {"a", "2"}}
		},
		"a repeated role":     func(h *HostFacts) { h.Roles = []Role{RoleColocated, RoleColocated} },
		"unsorted recorded":   func(h *HostFacts) { h.Recorded = []Labelled{{"b", "1"}, {"a", "2"}} },
		"a repeated recorded": func(h *HostFacts) { h.Recorded = []Labelled{{"a", "1"}, {"a", "2"}} },
	} {
		h := validFacts()
		mut(&h)
		if h.Validate() == nil {
			t.Errorf("%s was accepted", name)
		}
	}
}

type noInterfaces struct{ Engine }
type withPlan struct {
	noInterfaces
	p plan.PoolPlan
}

func (e withPlan) Plan() plan.PoolPlan { return e.p }

type withFacts struct {
	withPlan
	h HostFacts
}

func (e withFacts) HostFacts() HostFacts { return e.h }

func TestAdoptRefusesAnEngineWithoutEachInterfaceNamingIt(t *testing.T) {
	if _, err := Adopt(noInterfaces{}); err == nil || !strings.Contains(err.Error(), "engine.Planned") {
		t.Errorf("an engine with no plan: want a refusal naming engine.Planned, got %v", err)
	}
	if _, err := Adopt(withPlan{}); err == nil || !strings.Contains(err.Error(), "engine.Hosted") {
		t.Errorf("an engine with no host facts: want a refusal naming engine.Hosted, got %v", err)
	}
	bad := validFacts()
	bad.Roles = nil
	if _, err := Adopt(withFacts{h: bad}); err == nil || !strings.Contains(err.Error(), "Roles") {
		t.Errorf("host facts that do not validate: want a refusal naming the field, got %v", err)
	}
}

// Adopt is a function of the engine's two statements alone: the same engine adopts to equal
// values however often it is asked.
func TestAdoptIsPure(t *testing.T) {
	e := withFacts{withPlan: withPlan{p: plan.PoolPlan{Hardware: "h200", PageTokens: 16, Batch: plan.BatchLimits{Requests: 8, Tokens: 4096}, MaxContext: 8192}}, h: validFacts()}
	a, err := Adopt(e)
	if err != nil {
		t.Fatal(err)
	}
	b, err := Adopt(e)
	if err != nil {
		t.Fatal(err)
	}
	if a.Plan.Hardware != "h200" || a.Plan.Hardware != b.Plan.Hardware || a.Facts.Roles[0] != b.Facts.Roles[0] {
		t.Fatalf("adoption differs between calls: %+v %+v", a, b)
	}
}

// A plan that is silent about a field the engine says it states is refused by name, and so is a plan
// that holds a field the engine says it has none of: an omission is never read as an absence.
func TestAdoptHoldsThePlanToWhatTheEngineSaysItStates(t *testing.T) {
	full := plan.PoolPlan{PageTokens: 16, Batch: plan.BatchLimits{Requests: 8, Tokens: 4096}, MaxContext: 8192}
	if _, err := Adopt(withFacts{withPlan: withPlan{p: full}, h: validFacts()}); err != nil {
		t.Fatalf("a plan that holds what is stated: %v", err)
	}
	for field, mut := range map[string]func(*plan.PoolPlan){
		"PageTokens": func(p *plan.PoolPlan) { p.PageTokens = 0 },
		"Batch":      func(p *plan.PoolPlan) { p.Batch = plan.BatchLimits{} },
		"MaxContext": func(p *plan.PoolPlan) { p.MaxContext = 0 },
	} {
		p := full
		mut(&p)
		if _, err := Adopt(withFacts{withPlan: withPlan{p: p}, h: validFacts()}); err == nil || !strings.Contains(err.Error(), field) {
			t.Errorf("a plan with no %s: want a refusal naming it, got %v", field, err)
		}
	}
	// An engine with no pages says so, and its plan holds none; a plan that holds a page is refused.
	h := validFacts()
	h.Plan.Page = None[Stated]()
	noPage := full
	noPage.PageTokens = 0
	if _, err := Adopt(withFacts{withPlan: withPlan{p: noPage}, h: h}); err != nil {
		t.Errorf("an engine with no pages: %v", err)
	}
	if _, err := Adopt(withFacts{withPlan: withPlan{p: full}, h: h}); err == nil || !strings.Contains(err.Error(), "PageTokens") {
		t.Errorf("an engine with no pages whose plan holds one: got %v", err)
	}
}

// The refusal lists its findings in one order, however often it is built.
func TestHostFactsRefusalIsDeterministic(t *testing.T) {
	h := validFacts()
	h.Series.Queued, h.Series.Running, h.Series.KVUsage = Selector{}, Selector{}, Selector{}
	first := h.Validate().Error()
	for i := 0; i < 50; i++ {
		if got := h.Validate().Error(); got != first {
			t.Fatalf("the refusal differs between calls:\n%s\n%s", first, got)
		}
	}
}
