package controllooptest

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/plugintest"
	"github.com/inference-sim/inference-sim/substrate/contracts/controlloop"
)

func init() { plugintest.RegisterSuite(controlloop.SeamName, Suite) }

// Suite is the control-loop seam's suite as a plugin binary runs it (`blis plugins check`): the
// standard cases (Standard) for the loop registered as name, each as a Subject, so a broken
// control-loop law fails the case naming it. A loop is built with no settings there, so with its
// own defaults; one that needs settings to build, or wants a committed digest for the platforms
// law, runs Check or TestLaws on its own cases in its own repository.
func Suite(name string) ([]plugintest.Case, error) {
	var out []plugintest.Case
	for _, c := range Standard(name) {
		s, err := Subject(c)
		if err != nil {
			return nil, err
		}
		out = append(out, plugintest.Case{Name: c.Name, Subject: s})
	}
	return out, nil
}

const second = int64(1_000_000)

// stepEvery is the interval of the standard cases' steps, and standardHorizon their horizon.
const (
	stepEvery       = 15 * second
	standardHorizon = 600 * second
)

// Standard returns the standard cases for the loop registered as name, with no settings: a
// cluster of two pools, "chat" (not disaggregated, RolePrefillDecode) and "pd" (RolePrefill and
// RoleDecode), scripted every 15 s for 10 minutes. "steady" keeps every pod ready; "churn" adds
// pods that wait Pending, load and become ready, drains pods and removes them, and leaves one
// pod Pending to the end. A loop's own suite may reuse them with its settings.
func Standard(name string) []Case {
	never := int64(-1)
	s := func(n int64) int64 { return n * second }
	steady := []life{
		{"chat", controlloop.RolePrefillDecode, "chat-0", 0, 0, 0, never, never},
		{"chat", controlloop.RolePrefillDecode, "chat-1", 0, 0, 0, never, never},
		{"pd", controlloop.RoleDecode, "pd-decode-0", 0, 0, 0, never, never},
		{"pd", controlloop.RoleDecode, "pd-decode-1", 0, 0, 0, never, never},
		{"pd", controlloop.RolePrefill, "pd-prefill-0", 0, 0, 0, never, never},
	}
	churn := []life{
		{"chat", controlloop.RolePrefillDecode, "chat-0", 0, 0, 0, never, never},
		{"chat", controlloop.RolePrefillDecode, "chat-1", s(60), s(90), s(150), s(360), s(390)},
		{"chat", controlloop.RolePrefillDecode, "chat-2", s(240), never, never, never, never},
		{"pd", controlloop.RoleDecode, "pd-decode-0", 0, 0, 0, never, never},
		{"pd", controlloop.RoleDecode, "pd-decode-1", 0, 0, 0, s(300), s(345)},
		{"pd", controlloop.RoleDecode, "pd-decode-2", s(420), s(450), never, never, never},
		{"pd", controlloop.RolePrefill, "pd-prefill-0", 0, 0, 0, never, never},
		{"pd", controlloop.RolePrefill, "pd-prefill-1", s(120), s(135), s(180), never, never},
	}
	return []Case{
		{Name: "steady", Plugin: name, Steps: script(steady), Horizon: standardHorizon},
		{Name: "churn", Plugin: name, Steps: script(churn), Horizon: standardHorizon},
	}
}

// life is one scripted pod: its pool and role, and the instants it is created, starts loading,
// becomes ready, starts draining and is gone (-1: never). Pods are listed oldest first.
type life struct {
	pool                                    string
	role                                    controlloop.Role
	id                                      string
	created, loading, ready, draining, gone int64
}

func (l life) state(t int64) (controlloop.State, bool) {
	reached := func(at int64) bool { return at >= 0 && at <= t }
	switch {
	case !reached(l.created) || reached(l.gone):
		return "", false
	case reached(l.draining):
		return controlloop.Draining, true
	case reached(l.ready):
		return controlloop.Ready, true
	case reached(l.loading):
		return controlloop.Loading, true
	}
	return controlloop.Pending, true
}

// script builds a step every stepEvery up to the horizon from lives. The values are integers,
// so the same in every process and on every platform.
func script(lives []life) []Step {
	var steps []Step
	for t := int64(0); t <= standardHorizon; t += stepEvery {
		steps = append(steps, Step{At: t, View: viewAt(t, lives)})
	}
	return steps
}

func viewAt(t int64, lives []life) controlloop.View {
	tick := t / stepEvery
	var v controlloop.View
	pool := func(name string) *controlloop.Pool {
		for i := range v.Pools {
			if v.Pools[i].Name == name {
				return &v.Pools[i]
			}
		}
		v.Pools = append(v.Pools, controlloop.Pool{
			Name:    name,
			Gateway: []controlloop.Metric{{Name: "requests_total", Kind: controlloop.Counter, Unit: "requests", Scope: controlloop.ScopeGateway, Value: float64(t / second * 10), Published: t}},
			Router:  []controlloop.Metric{{Name: controlloop.FlowControlQueueLength, Kind: controlloop.Gauge, Unit: "requests", Scope: controlloop.ScopePool, Value: float64(tick * 3 % 9), Published: t}},
		})
		return &v.Pools[len(v.Pools)-1]
	}
	for i, l := range lives {
		st, ok := l.state(t)
		p := pool(l.pool)
		var g *controlloop.Group
		for j := range p.Roles {
			if p.Roles[j].Role == l.role {
				g = &p.Roles[j]
			}
		}
		if g == nil {
			p.Roles = append(p.Roles, controlloop.Group{Role: l.role})
			g = &p.Roles[len(p.Roles)-1]
		}
		if !ok {
			continue
		}
		pod := controlloop.Pod{ID: l.id, State: st}
		switch st {
		case controlloop.Pending:
			g.Counts.Pending++
		case controlloop.Loading:
			g.Counts.Loading++
		case controlloop.Ready:
			g.Counts.Ready++
		case controlloop.Draining:
			g.Counts.Draining++
		}
		if st == controlloop.Ready || st == controlloop.Draining {
			k := int64(i)
			pod.Metrics = []controlloop.Metric{
				{Name: "kv_cache_usage", Kind: controlloop.Gauge, Unit: "1", Scope: controlloop.ScopePod, Value: float64((tick*13+k*5)%100) / 100, Published: t},
				{Name: "requests_completed_total", Kind: controlloop.Counter, Unit: "requests", Scope: controlloop.ScopePod, Value: float64((t - l.ready) / second * 4), Published: t},
				{Name: "requests_running", Kind: controlloop.Gauge, Unit: "requests", Scope: controlloop.ScopePod, Value: float64(8 + (tick+k)%5), Published: t},
				{Name: "requests_waiting", Kind: controlloop.Gauge, Unit: "requests", Scope: controlloop.ScopePod, Value: float64((tick*7 + k*3) % 11), Published: t},
			}
		}
		g.Pods = append(g.Pods, pod)
	}
	return v
}
