package controlloop

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

// State is a pod's state, as a loop sees it.
type State string

const (
	// Pending: the pod exists and is not yet placed; it waits for capacity.
	Pending State = "pending"
	// Loading: the pod is placed and not yet ready to serve: it is loading its model or warming
	// up.
	Loading State = "loading"
	// Ready: the pod serves requests.
	Ready State = "ready"
	// Draining: the pod is on its way out. It takes no new requests and finishes the ones it
	// holds, as the drain policy says.
	Draining State = "draining"
)

// Role is the part of a pool's work its pods do.
type Role string

const (
	// RolePrefillDecode: the pods serve whole requests, prefill and decode (a pool that is not
	// disaggregated).
	RolePrefillDecode Role = "prefill-decode"
	// RolePrefill: the prefill pods of a prefill/decode pool.
	RolePrefill Role = "prefill"
	// RoleDecode: the decode pods of a prefill/decode pool.
	RoleDecode Role = "decode"
)

func (r Role) valid() bool {
	switch r {
	case RolePrefillDecode, RolePrefill, RoleDecode:
		return true
	}
	return false
}

// Scope is what a metric value describes.
type Scope string

const (
	// ScopePod: one pod, as its engine publishes it.
	ScopePod Scope = "pod"
	// ScopePool: one pool, as the router publishes it.
	ScopePool Scope = "pool"
	// ScopeGateway: the gateway's view of one pool's requests.
	ScopeGateway Scope = "gateway"
)

// Kind says how a metric's value moves.
type Kind string

const (
	// Gauge: a value that may go up and down, such as a queue length.
	Gauge Kind = "gauge"
	// Counter: a cumulative count that never decreases under one pod ID (or, for the gateway,
	// in one run), such as requests completed.
	Counter Kind = "counter"
)

// FlowControlQueueLength is the one router accessor of this version of the contract: the number
// of the pool's requests the router's flow control holds queued, a gauge in unit "requests".
const FlowControlQueueLength = "flow_control_queue_length"

// routerAccessors are the names a pool's Router list may hold, with the kind and unit of each.
// Unexported and only read, so no other package can change it (R8).
var routerAccessors = map[string]struct {
	kind Kind
	unit string
}{FlowControlQueueLength: {Gauge, "requests"}}

// routerAccessorNames are the names of routerAccessors, sorted, for a message that is the same
// in every run.
func routerAccessorNames() []string {
	names := make([]string, 0, len(routerAccessors))
	for n := range routerAccessors {
		names = append(names, n)
	}
	slices.Sort(names)
	return names
}

// Metric is one published value.
type Metric struct {
	// Name is the metric's name as published; unique in its list.
	Name string
	// Kind says whether it is a gauge or a counter.
	Kind Kind
	// Unit is the value's unit, such as "requests", "seconds" or "1" for a ratio; never empty.
	Unit string
	// Scope is what the value describes: ScopePod in a pod's list, ScopeGateway in a pool's
	// Gateway list and ScopePool in its Router list.
	Scope Scope
	// Value is the published value: finite, and never negative for a counter.
	Value float64
	// Published is the instant the value was published: no later than the wake's current time.
	Published int64
}

// Pod is one pod of a pool's role.
type Pod struct {
	// ID is the pod's stable ID: assigned when the pod is created and never reused.
	ID string
	// State is the pod's state at the wake.
	State State
	// Metrics are the values its engine last published, by name.
	Metrics []Metric
}

// Counts are a role's pods by state.
type Counts struct {
	Pending, Loading, Ready, Draining int
}

// Group is one role of a pool: its pods, oldest first, and their counts by state.
type Group struct {
	Role   Role
	Pods   []Pod
	Counts Counts
}

// Pool is one pool of the view.
type Pool struct {
	// Name is the pool's name; unique in the view.
	Name string
	// Roles are the pool's roles, by name: RolePrefillDecode alone, or RolePrefill and
	// RoleDecode or one of them.
	Roles []Group
	// Gateway are the gateway's counters for the pool's requests, by name: cumulative for the
	// run.
	Gateway []Metric
	// Router are the router accessor values for the pool, by name (FlowControlQueueLength).
	Router []Metric
}

// View is what a loop receives at a wake: the pools, by name.
type View struct {
	Pools []Pool
}

// Pool returns the pool named name, and whether the view has it.
func (v View) Pool(name string) (Pool, bool) {
	for _, p := range v.Pools {
		if p.Name == name {
			return p, true
		}
	}
	return Pool{}, false
}

// Group returns the pool's group for role, and whether the pool has it.
func (p Pool) Group(role Role) (Group, bool) {
	for _, g := range p.Roles {
		if g.Role == role {
			return g, true
		}
	}
	return Group{}, false
}

// Clone returns a copy of v that shares no slice with it.
func (v View) Clone() View {
	out := View{Pools: cloneEach(v.Pools, func(p Pool) Pool {
		p.Roles = cloneEach(p.Roles, func(g Group) Group {
			g.Pods = cloneEach(g.Pods, func(pod Pod) Pod {
				pod.Metrics = slices.Clone(pod.Metrics)
				return pod
			})
			return g
		})
		p.Gateway = slices.Clone(p.Gateway)
		p.Router = slices.Clone(p.Router)
		return p
	})}
	return out
}

func cloneEach[T any](s []T, f func(T) T) []T {
	if s == nil {
		return nil
	}
	out := make([]T, len(s))
	for i, x := range s {
		out[i] = f(x)
	}
	return out
}

// Validate checks the rules one view can show, for a view handed to a loop at now: every list
// in its fixed order (pools, roles and metrics by name, each name once), every pod ID once in the
// view, each state, role, kind and scope one the contract names, each role's counts equal to
// its pods' states, each metric's unit set, its value finite (and a counter's not negative) and
// its instant no later than now, and only router accessors the contract names, each with the
// kind and unit the contract gives it. The order of pods, oldest first, spans views: Tracker
// checks it.
func (v View) Validate(now int64) error {
	ids := map[string]string{}
	for i, p := range v.Pools {
		if p.Name == "" {
			return fmt.Errorf("controlloop: pool %d has no name", i)
		}
		if i > 0 && v.Pools[i-1].Name >= p.Name {
			return fmt.Errorf("controlloop: pool %q is listed after %q; pools are listed by name, each once", p.Name, v.Pools[i-1].Name)
		}
		if err := p.validate(now, ids); err != nil {
			return fmt.Errorf("controlloop: pool %q: %w", p.Name, err)
		}
	}
	return nil
}

func (p Pool) validate(now int64, ids map[string]string) error {
	if len(p.Roles) == 0 {
		return errors.New("it has no role")
	}
	for i, g := range p.Roles {
		if !g.Role.valid() {
			return fmt.Errorf("role %q is not one the contract names", g.Role)
		}
		if i > 0 && p.Roles[i-1].Role >= g.Role {
			return fmt.Errorf("role %q is listed after %q; roles are listed by name, each once", g.Role, p.Roles[i-1].Role)
		}
		if g.Role == RolePrefillDecode && len(p.Roles) > 1 {
			return fmt.Errorf("role %q is listed beside other roles; a pool is either disaggregated or not", RolePrefillDecode)
		}
		var n Counts
		for _, pod := range g.Pods {
			if pod.ID == "" {
				return fmt.Errorf("role %q: a pod has no ID", g.Role)
			}
			if at, dup := ids[pod.ID]; dup {
				return fmt.Errorf("role %q: pod %q is also listed in %s; a pod is in one pool and role", g.Role, pod.ID, at)
			}
			ids[pod.ID] = fmt.Sprintf("pool %q role %q", p.Name, g.Role)
			switch pod.State {
			case Pending:
				n.Pending++
			case Loading:
				n.Loading++
			case Ready:
				n.Ready++
			case Draining:
				n.Draining++
			default:
				return fmt.Errorf("role %q: pod %q: state %q is not one the contract names", g.Role, pod.ID, pod.State)
			}
			if err := validateMetrics(pod.Metrics, ScopePod, now); err != nil {
				return fmt.Errorf("role %q: pod %q: %w", g.Role, pod.ID, err)
			}
		}
		if n != g.Counts {
			return fmt.Errorf("role %q: counts %+v, but its pods are %+v", g.Role, g.Counts, n)
		}
	}
	if err := validateMetrics(p.Gateway, ScopeGateway, now); err != nil {
		return fmt.Errorf("gateway: %w", err)
	}
	for _, m := range p.Gateway {
		if m.Kind != Counter {
			return fmt.Errorf("gateway: metric %q is a %s; the gateway's request counters are cumulative counters", m.Name, m.Kind)
		}
	}
	if err := validateMetrics(p.Router, ScopePool, now); err != nil {
		return fmt.Errorf("router: %w", err)
	}
	for _, m := range p.Router {
		want, ok := routerAccessors[m.Name]
		if !ok {
			return fmt.Errorf("router: %q is not a router accessor of the contract; it has %v", m.Name, routerAccessorNames())
		}
		if m.Kind != want.kind || m.Unit != want.unit {
			return fmt.Errorf("router: %q is a %s in %q; the contract makes it a %s in %q", m.Name, m.Kind, m.Unit, want.kind, want.unit)
		}
	}
	return nil
}

func validateMetrics(ms []Metric, scope Scope, now int64) error {
	for i, m := range ms {
		switch {
		case m.Name == "":
			return fmt.Errorf("metric %d has no name", i)
		case i > 0 && ms[i-1].Name >= m.Name:
			return fmt.Errorf("metric %q is listed after %q; metrics are listed by name, each once", m.Name, ms[i-1].Name)
		case m.Kind != Gauge && m.Kind != Counter:
			return fmt.Errorf("metric %q: kind %q is not one the contract names", m.Name, m.Kind)
		case m.Unit == "":
			return fmt.Errorf("metric %q has no unit", m.Name)
		case m.Scope != scope:
			return fmt.Errorf("metric %q has scope %q where the view holds %q values", m.Name, m.Scope, scope)
		case math.IsNaN(m.Value) || math.IsInf(m.Value, 0):
			return fmt.Errorf("metric %q: value %v is not finite", m.Name, m.Value)
		case m.Kind == Counter && m.Value < 0:
			return fmt.Errorf("metric %q: counter %v is negative", m.Name, m.Value)
		case m.Published < 0 || m.Published > now:
			return fmt.Errorf("metric %q was published at %d, outside the run before the wake at %d", m.Name, m.Published, now)
		}
	}
	return nil
}
