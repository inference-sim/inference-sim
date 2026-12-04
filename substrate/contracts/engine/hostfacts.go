package engine

import (
	"errors"
	"fmt"
	"sort"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"
)

// Host facts (design §6.3). The simulator reads a built engine once, at initialisation, in the Adopt
// phase: its plan (Planned) and the facts the plan has no field for (Hosted). Both are pure and
// fixed for the engine's life. A fact that can change during a run is a message the engine sends,
// never a field of either. Every field of HostFacts is a stated value or an explicit absence; the
// zero value of a field is "unset", and an unset field is refused, so an engine cannot leave a fact
// out by omission.

// Hosted is implemented by an engine that states its host facts. Adopt requires it.
type Hosted interface {
	// HostFacts returns the engine's host facts. It is pure: the same on every call.
	HostFacts() HostFacts
}

// Optional is a stated value or an explicit absence. Its zero value is unset, which Validate
// refuses; an engine states Some(v), or None when the fact does not apply to it.
type Optional[T any] struct {
	state optState
	value T
}

type optState uint8

const (
	optUnset optState = iota
	optSome
	optNone
)

// Some is a stated value.
func Some[T any](v T) Optional[T] { return Optional[T]{state: optSome, value: v} }

// None is the explicit absence: the fact does not apply to this engine.
func None[T any]() Optional[T] { return Optional[T]{state: optNone} }

// IsSet reports whether the field was stated at all, as a value or as an absence.
func (o Optional[T]) IsSet() bool { return o.state != optUnset }

// Get returns the value, and false for an absence or an unset field.
func (o Optional[T]) Get() (T, bool) { return o.value, o.state == optSome }

// Role is a pool role an engine serves, in the words a deployment states them. A deployment's
// role is the same string; the engine contract holds its own so that it names no document type.
type Role string

const (
	RoleColocated Role = "colocated"
	RolePrefill   Role = "prefill"
	RoleDecode    Role = "decode"
)

// Layer is where in the serving path an engine applies a rule.
type Layer string

const (
	LayerFrontend         Layer = "frontend"
	LayerTokenizerManager Layer = "tokenizer_manager"
	LayerScheduler        Layer = "scheduler"
)

func (l Layer) valid() bool {
	return l == LayerFrontend || l == LayerTokenizerManager || l == LayerScheduler
}

// OverBound is what an engine does with a request over its bound.
type OverBound string

const (
	OverBoundTruncate OverBound = "truncate"
	OverBoundRefuse   OverBound = "refuse"
)

// PerRequestRule is how a per-request stream interval combines with the engine's: a closed list, so
// the simulator holds no engine rule.
type PerRequestRule string

const (
	PerRequestIgnore  PerRequestRule = "ignore"
	PerRequestLarger  PerRequestRule = "larger"
	PerRequestReplace PerRequestRule = "replace"
)

// Admission is the request bound the engine enforces. The API frontend of the host applies it.
type Admission struct {
	// MaxInput and MaxTotal are the input bound and the total (input plus output) bound, each a value
	// or an explicit absence.
	MaxInput, MaxTotal Optional[units.Tokens]
	// SpeculationReserve is the tokens set aside for speculation.
	SpeculationReserve Optional[units.Tokens]
	// OverBound is what the engine does with a request over the bound.
	OverBound OverBound
	// Layers is every layer that enforces the bound, in the order a request meets them.
	Layers []Layer
}

// Stream is how an engine holds tokens before it streams them.
type Stream struct {
	// Interval is the tokens held before streaming, at least 1.
	Interval int
	// Layer is where the engine applies it.
	Layer Layer
	// PerRequest is how a per-request value combines with Interval.
	PerRequest PerRequestRule
}

// Label is one name and value of a label selector.
type Label struct{ Name, Value string }

// Selector names one published series and the labels that pick the pool's own values from it.
type Selector struct {
	Series string
	// Labels are sorted by name and have no repeated name.
	Labels []Label
}

// SeriesFormat names how an engine publishes its KV events.
type SeriesFormat string

// SeriesSet is what the engine publishes to the router and the autoscaler. The router sees these
// series and nothing else of the engine (SIM-22).
type SeriesSet struct {
	Queued, Running, KVUsage Selector
	// PageSize and BlockCount say where the KV page size and block count are published; absent for an
	// engine with no pages.
	PageSize, BlockCount Optional[Selector]
	// KVEvents is the format of the engine's KV events, absent for an engine that publishes none.
	KVEvents Optional[SeriesFormat]
}

// Labelled is an engine-labelled value, recorded in the Result and never interpreted.
type Labelled struct{ Name, Value string }

// Stated says that an engine states a plan field or states that it has none: the value of
// Optional[Stated] is Some(Stated{}) for a field the plan holds and None for a field that does not
// apply to the engine (an engine with no KV pages states no page).
type Stated struct{}

// PlanStatement says, for the plan fields the simulator adopts, whether the plan holds each or the
// engine has none. A field left unset is refused by name, so a plan that is silent is never read as
// an engine with no such thing.
type PlanStatement struct {
	// Page is plan.PageTokens, Batch is plan.Batch (requests and tokens a step), Context is
	// plan.MaxContext.
	Page, Batch, Context Optional[Stated]
}

// HostFacts is what the simulator adopts of an engine beside its plan.
type HostFacts struct {
	// Plan says which of the plan's fields the engine states.
	Plan      PlanStatement
	Admission Admission
	// Stream is how the engine holds tokens before streaming; absent for an engine that streams every token.
	Stream Optional[Stream]
	Series SeriesSet
	// Roles are the pool roles the engine serves, in a fixed order.
	Roles []Role
	// Recorded are engine-labelled values, sorted by name; queue order, preemption, prefix caching,
	// the long-prefill mechanism, data-parallel balancing and the draft method are recorded this way.
	Recorded []Labelled
}

// Validate refuses host facts with an unset field or an inconsistent one, naming the field.
func (h HostFacts) Validate() error {
	var errs []error
	bad := func(format string, a ...any) { errs = append(errs, fmt.Errorf("engine: host facts: "+format, a...)) }
	a := h.Admission
	for _, f := range []struct {
		name string
		set  bool
	}{{"Plan.Page", h.Plan.Page.IsSet()}, {"Plan.Batch", h.Plan.Batch.IsSet()}, {"Plan.Context", h.Plan.Context.IsSet()}} {
		if !f.set {
			bad("%s is unset: state it, or state that the engine has none", f.name)
		}
	}
	for _, f := range []struct {
		name string
		set  bool
	}{{"Admission.MaxInput", a.MaxInput.IsSet()}, {"Admission.MaxTotal", a.MaxTotal.IsSet()},
		{"Admission.SpeculationReserve", a.SpeculationReserve.IsSet()}, {"Stream", h.Stream.IsSet()},
		{"Series.PageSize", h.Series.PageSize.IsSet()}, {"Series.BlockCount", h.Series.BlockCount.IsSet()},
		{"Series.KVEvents", h.Series.KVEvents.IsSet()}} {
		if !f.set {
			bad("%s is unset: state a value or an explicit absence", f.name)
		}
	}
	for _, f := range []struct {
		name string
		o    Optional[units.Tokens]
	}{{"Admission.MaxInput", a.MaxInput}, {"Admission.MaxTotal", a.MaxTotal}, {"Admission.SpeculationReserve", a.SpeculationReserve}} {
		if v, ok := f.o.Get(); ok && v <= 0 {
			bad("%s is %d: a stated bound is positive", f.name, v)
		}
	}
	if a.OverBound != OverBoundTruncate && a.OverBound != OverBoundRefuse {
		bad("Admission.OverBound is %q: truncate or refuse", a.OverBound)
	}
	if len(a.Layers) == 0 {
		bad("Admission.Layers is empty: name every layer that enforces the bound")
	}
	seen := map[Layer]bool{}
	for _, l := range a.Layers {
		if !l.valid() {
			bad("Admission.Layers holds %q", l)
		}
		if seen[l] {
			bad("Admission.Layers holds %q twice", l)
		}
		seen[l] = true
	}
	if s, ok := h.Stream.Get(); ok {
		if s.Interval < 1 {
			bad("Stream.Interval is %d: at least 1", s.Interval)
		}
		if s.Layer != LayerFrontend && s.Layer != LayerScheduler {
			bad("Stream.Layer is %q: frontend or scheduler", s.Layer)
		}
		if s.PerRequest != PerRequestIgnore && s.PerRequest != PerRequestLarger && s.PerRequest != PerRequestReplace {
			bad("Stream.PerRequest is %q: ignore, larger or replace", s.PerRequest)
		}
	}
	for _, f := range []struct {
		name string
		s    Selector
	}{{"Series.Queued", h.Series.Queued}, {"Series.Running", h.Series.Running}, {"Series.KVUsage", h.Series.KVUsage}} {
		if err := f.s.validate(); err != nil {
			bad("%s: %v", f.name, err)
		}
	}
	for _, f := range []struct {
		name string
		o    Optional[Selector]
	}{{"Series.PageSize", h.Series.PageSize}, {"Series.BlockCount", h.Series.BlockCount}} {
		if s, ok := f.o.Get(); ok {
			if err := s.validate(); err != nil {
				bad("%s: %v", f.name, err)
			}
		}
	}
	if f, ok := h.Series.KVEvents.Get(); ok && f == "" {
		bad("Series.KVEvents is stated with an empty format")
	}
	if len(h.Roles) == 0 {
		bad("Roles is empty: an engine serves at least one role")
	}
	roles := map[Role]bool{}
	for _, r := range h.Roles {
		if roles[r] {
			bad("Roles holds %q twice", r)
		}
		roles[r] = true
	}
	if !sort.SliceIsSorted(h.Recorded, func(i, j int) bool { return h.Recorded[i].Name < h.Recorded[j].Name }) {
		bad("Recorded is not sorted by name")
	}
	for i, r := range h.Recorded {
		if r.Name == "" {
			bad("Recorded[%d] has no name", i)
		}
		if i > 0 && h.Recorded[i-1].Name == r.Name {
			bad("Recorded holds %q twice", r.Name)
		}
	}
	return errors.Join(errs...)
}

func (s Selector) validate() error {
	if s.Series == "" {
		return errors.New("no series named")
	}
	for i, l := range s.Labels {
		if l.Name == "" {
			return fmt.Errorf("label %d has no name", i)
		}
		if i > 0 && s.Labels[i-1].Name >= l.Name {
			return fmt.Errorf("labels are not sorted by name without repeats (at %q)", l.Name)
		}
	}
	return nil
}

// Adopted is what the simulator holds of an engine after the Adopt phase: its plan and its host
// facts, both fixed for the engine's life.
type Adopted struct {
	Plan  plan.PoolPlan
	Facts HostFacts
}

// Adopt reads a built engine's plan and host facts once. It refuses an engine that lacks Planned or
// Hosted, naming the interface, and host facts that do not validate. It reads nothing else of the
// engine, so an engine's rules, defaults and settings never reach the simulator except as these two
// values (SIM-21).
func Adopt(e Engine) (Adopted, error) {
	p, ok := e.(Planned)
	if !ok {
		return Adopted{}, fmt.Errorf("engine: %T cannot be adopted: it does not implement engine.Planned", e)
	}
	h, ok := e.(Hosted)
	if !ok {
		return Adopted{}, fmt.Errorf("engine: %T cannot be adopted: it does not implement engine.Hosted", e)
	}
	facts := h.HostFacts()
	if err := facts.Validate(); err != nil {
		return Adopted{}, fmt.Errorf("engine: %T: %w", e, err)
	}
	pl := p.Plan()
	if err := facts.Plan.check(pl); err != nil {
		return Adopted{}, fmt.Errorf("engine: %T: %w", e, err)
	}
	return Adopted{Plan: pl, Facts: facts}, nil
}

// Drafting is an optional capability of an engine that speculates: how it drafts and verifies, in
// the words the acceptance registry's profiles use, so the host looks the acceptance up under the
// engine's own key (D8). The number of drafted tokens a step is the plan's (Drafts.Chain). An
// engine that does not speculate need not implement it.
type Drafting interface {
	Drafting() DraftSpec
}

// DraftSpec is what an acceptance lookup needs of an engine's drafting beyond its width.
type DraftSpec struct {
	// Engine is the engine's name as acceptance profiles record the engine that measured them.
	Engine string
	// Method is the speculator's method in the catalog's vocabulary (mtp, dspark, dflash, ...).
	Method string
	// Drafter is the catalog name of a separate drafter checkpoint, "" for the target's own
	// in-graph speculator.
	Drafter string
	// DraftSampler and Verifier are how the run drafts and verifies; the Default pair is what the
	// engine does when a block states neither, which a profile's "default" marker means.
	// The registry's words: a sampler is greedy or probabilistic, a verifier standard, block or fly.
	DraftSampler, DefaultDraftSampler string
	Verifier, DefaultVerifier         string
}

// Validate refuses a drafting statement the registry cannot be asked about.
func (d DraftSpec) Validate() error {
	var errs []error
	if d.Engine == "" || d.Method == "" {
		errs = append(errs, fmt.Errorf("engine: drafting: engine %q and method %q must both be stated", d.Engine, d.Method))
	}
	for _, f := range []struct{ name, v string }{{"DraftSampler", d.DraftSampler}, {"DefaultDraftSampler", d.DefaultDraftSampler},
		{"Verifier", d.Verifier}, {"DefaultVerifier", d.DefaultVerifier}} {
		if f.v == "" || f.v == "default" {
			errs = append(errs, fmt.Errorf("engine: drafting: %s is %q: state the resolved value, never the engine-default marker", f.name, f.v))
		}
	}
	return errors.Join(errs...)
}

// check compares what the engine says its plan holds with the plan: a field stated must be set in the
// plan, and a field declared absent must be empty there.
func (ps PlanStatement) check(p plan.PoolPlan) error {
	var errs []error
	for _, f := range []struct {
		name string
		st   Optional[Stated]
		held bool
	}{
		{"PageTokens", ps.Page, p.PageTokens > 0},
		{"Batch", ps.Batch, p.Batch.Requests > 0 && p.Batch.Tokens > 0},
		{"MaxContext", ps.Context, p.MaxContext > 0},
	} {
		_, stated := f.st.Get()
		switch {
		case stated && !f.held:
			errs = append(errs, fmt.Errorf("the host facts say the plan states %s and the plan holds none", f.name))
		case !stated && f.held:
			errs = append(errs, fmt.Errorf("the host facts say the engine has no %s and the plan holds one", f.name))
		}
	}
	return errors.Join(errs...)
}
