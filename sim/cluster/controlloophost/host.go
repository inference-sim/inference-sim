// Package controlloophost hosts the control loops a deployment names (inference-sim/inference-sim#2826,
// hole H2): the contract's side of the control-loop host. It builds each loop the deployment's
// control_loops.plugins list names (#2826 H5) through the control-loop seam's registry, hosts it
// on the cluster's simulated clock (sim/cluster's HostControlLoop, on #2888 H4's plugin host),
// hands it at each wake a controlloop.View built from the cluster's published values, checks
// the Decision it returns (controlloop.CheckDecision) and hands its replica counts back to the
// cluster, which applies them through the pod lifecycle (#2826 H3).
//
// It registers itself, from its initializer, as the host of the seam control_loops
// (cluster.RegisterPluginSeamHost). It imports the control-loop contract, whose initializer
// declares the seam, so stock blis does not link it: a plugin binary blank-imports this package
// beside its loop (import _ "github.com/inference-sim/inference-sim/sim/cluster/controlloophost"),
// as it does the seam's conformance suite. A binary that carries a loop and not this package
// refuses a deployment that names the loop, saying the binary links no host of the seam. The
// controlloop package doc shows a loop's main (#2826 H6).
//
// The rules it adds to the cluster's (sim/cluster/control_loop_host.go):
//
//   - The view. One pool, named by the deployment's name, with its roles by name (prefill-decode
//     alone, or decode and prefill), each role's pods oldest first with their state, and for a
//     pod that serves (Ready or Draining) its engine's published values, by name:
//     kv_cache_usage (a gauge, unit 1), num_preemptions_total (a counter, unit preemptions),
//     num_requests_running and num_requests_waiting (gauges, unit requests), each at the instant
//     the engine published it. Engines that publish prompt and prefix-cache counters also give
//     the loop those counts in tokens at that instant, one name per source.
//     The gateway's counter requests_arrived_total and the router's
//     flow_control_queue_length are published at the wake.
//   - The decision. It is refused, ending the run with an error naming the loop, when
//     controlloop.CheckDecision refuses it (an unknown pool or role, a negative count, two
//     actions for one pool role, a next wake not after the wake), and when an action sets a role
//     the loop does not control.
//   - Status. The host takes Status as the loop's next wake (#2888 H4) and holds it to the
//     decision: after a wake it must be controlloop.StatusOf of the wake's decision, and it never
//     names held work. A breach ends the run naming the loop.
//   - The record. Each loop is recorded with the upstream controller and version it registered
//     (controlloop.Registration) and the status its evidence gives (#2826 H4); the run is
//     refused at start-up, naming the loop, when it states no evidence or only conformant
//     evidence (pluginrecord.Start).
//   - Actions apply in the order returned. A loop that returns any action is recorded as acted in
//     the run's plugin record (pluginrecord.Recorder), which makes it a dependency of every
//     simulated section of the Result (#2888 H2).
//   - Start-up refusals, naming the loop: a pool of the deployment with dp > 1, and every
//     refusal of the cluster's.
package controlloophost

import (
	"errors"
	"fmt"
	"slices"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
	"github.com/inference-sim/inference-sim/substrate/contracts/controlloop"
	"github.com/inference-sim/inference-sim/substrate/contracts/controlloop/controlloopconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginrecord"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result/pluginrec"
)

func init() { cluster.RegisterPluginSeamHost(controlloop.SeamName, Host) }

// The names of the published values a view holds.
const (
	MetricKVCacheUsage      = "kv_cache_usage"
	MetricPreemptions       = "num_preemptions_total"
	MetricRequestsRunning   = "num_requests_running"
	MetricRequestsWaiting   = "num_requests_waiting"
	MetricRequestsArrived   = "requests_arrived_total"
	unitRequests            = "requests"
	unitRatio               = "1"
	unitPreemptions         = "preemptions"
	unitTokens              = "tokens"
	statusAfterWakeCallName = "Wake"
)

// A control-loop metric has a unique name and no labels. Include the source
// in the name for each series of vLLM's two by_source families.
const (
	MetricPrefixCacheHits                       = "prefix_cache_hits_total"
	MetricPrefixCacheQueries                    = "prefix_cache_queries_total"
	MetricPromptTokensCachedDevice              = "prompt_tokens_cached_device_total"
	MetricPromptTokensCachedDisk                = "prompt_tokens_cached_disk_total"
	MetricPromptTokensCachedExternalUnspecified = "prompt_tokens_cached_external_unspecified_total"
	MetricPromptTokensCachedHost                = "prompt_tokens_cached_host_total"
	MetricPromptTokensCachedP2P                 = "prompt_tokens_cached_p2p_total"
	MetricPromptTokensCached                    = "prompt_tokens_cached_total"
	MetricPromptTokensExternalKVTransfer        = "prompt_tokens_external_kv_transfer_total"
	MetricPromptTokensLocalCacheHit             = "prompt_tokens_local_cache_hit_total"
	MetricPromptTokensLocalCompute              = "prompt_tokens_local_compute_total"
)

// Host hosts run's control loops on cs (a cluster.PluginSeamHost): it reads the loops the
// deployment names and the pool roles each controls (controlloopconfig.Parse), builds each
// through the seam's registry (pluginconfig.Build), and hosts it (cluster.HostControlLoop). A
// deployment that names no loop hosts none.
func Host(cs *cluster.ClusterSimulator, run cluster.PluginRun) (cluster.HostedSeam, error) {
	loops, err := controlloopconfig.Parse(run.List, run.Deployment, controlloop.Seam.Names())
	if err != nil || len(loops) == 0 {
		return cluster.HostedSeam{}, err
	}
	for _, l := range loops {
		for i, p := range run.Deployment.Pools {
			if p.Parallel.DP > 1 {
				return cluster.HostedSeam{}, fmt.Errorf("control loop %s: pool %d of the deployment runs at dp %d; a replica count does not scale data-parallel replicas (dp > 1 is out of scope, as for the built-in autoscaler)",
					l.Entry.ID(), i, p.Parallel.DP)
			}
		}
	}
	pools := controlloopconfig.Pools(run.Deployment)
	if len(pools) != 1 {
		return cluster.HostedSeam{}, fmt.Errorf("control loops: the deployment has %d pools; a control loop scales a deployment of one", len(pools))
	}
	var roles []cluster.PoolRole
	for _, name := range pools[0].Roles {
		r, ok := cluster.LoopRole(name)
		if !ok {
			return cluster.HostedSeam{}, fmt.Errorf("control loops: pool %q has role %q, which the cluster does not scale", pools[0].Name, name)
		}
		roles = append(roles, r)
	}
	entries := make([]pluginconfig.Entry, len(loops))
	for i, l := range loops {
		entries[i] = l.Entry
	}
	built, err := pluginconfig.Build(controlloop.Seam, entries,
		func(id plugin.InstanceID) plugin.Streams { return cluster.PluginStreams(run.Seed, id) }, controlloop.Host{})
	if err != nil {
		return cluster.HostedSeam{}, err
	}
	h := &hosted{}
	var out cluster.HostedSeam
	for i, in := range built {
		var controls []cluster.PoolRole
		for _, c := range loops[i].Controls {
			r, _ := cluster.LoopRole(c.Role) // Parse holds each to the pool's roles
			controls = append(controls, r)
		}
		l := &loop{h: h, in: in.Instance, pool: pools[0].Name}
		hp, err := cluster.HostControlLoop(cs, in.Instance, cluster.ControlLoopSpec{Pool: pools[0].Name, Roles: roles, Controls: controls}, l.wake)
		if err != nil {
			return cluster.HostedSeam{}, err
		}
		hp.CheckStatus(l.checkStatus)
		rec, err := hostedOf(in)
		if err != nil {
			return cluster.HostedSeam{}, err
		}
		out.Hosted = append(out.Hosted, rec)
		h.loops = append(h.loops, l)
	}
	out.Record = func(r pluginrecord.Recorder) { h.rec = r }
	out.Finish = h.finish
	return out, nil
}

// hostedOf reads a loop for the run's plugin record (pluginrecord.HostedOf) with the upstream
// controller it registered, which the record states beside the status its evidence gives.
func hostedOf(in pluginconfig.Instance[controlloop.Loop, controlloop.Report]) (pluginrecord.Hosted, error) {
	h, err := pluginrecord.HostedOf(in)
	if err != nil {
		return pluginrecord.Hosted{}, err
	}
	reg, _ := controlloop.Seam.Data(in.ID().Name) // Build built it from this registration
	h.Upstream = &pluginrec.Upstream{Controller: reg.Upstream.Controller, Version: reg.Upstream.Version}
	return h, nil
}

// hosted is the loops of one run.
type hosted struct {
	loops []*loop
	rec   pluginrecord.Recorder
}

// finish finishes every loop once, in the order hosted, and returns the first failure.
func (h *hosted) finish() error {
	var errs []error
	for _, l := range h.loops {
		if _, err := l.in.Finish(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

// loop is one hosted loop.
type loop struct {
	h    *hosted
	in   *plugin.Instance[controlloop.Loop, controlloop.Report]
	pool string
	// last is the decision of the loop's last wake, which its Status must report.
	last controlloop.Decision
}

// wake runs one wake: the view of the pool, the loop's Wake, the decision checked, the loop
// recorded as acted when it returned an action, and its counts.
func (l *loop) wake(hp *cluster.HostedPlugin[controlloop.Loop, controlloop.Report], now int64, s cluster.PoolSnapshot) ([]cluster.ReplicaCount, error) {
	v := ViewOf(s)
	var d controlloop.Decision
	if err := hp.Call("Wake", func(p controlloop.Loop) error {
		var err error
		d, err = p.Wake(now, v)
		return err
	}); err != nil {
		return nil, err
	}
	// The loop may keep v, so the check reads the copy the loop was handed only through
	// CheckDecision, which changes nothing.
	if err := controlloop.CheckDecision(now, v, d); err != nil {
		return nil, err
	}
	l.last = d
	counts, err := Counts(d)
	if err != nil {
		return nil, err
	}
	if len(counts) > 0 && l.h.rec != nil {
		if err := l.h.rec.Acted(l.in.ID()); err != nil {
			return nil, err
		}
	}
	return counts, nil
}

// checkStatus holds the loop's Status to the contract: it never names held work, and after a
// wake it is the wake's decision (controlloop.StatusOf).
func (l *loop) checkStatus(call string, _ int64, st plugin.Status) error {
	if st.Held != "" {
		return fmt.Errorf("the Status names held work (%q); a control loop holds no work the run waits on", st.Held)
	}
	if call == statusAfterWakeCallName {
		if want := controlloop.StatusOf(l.last); st != want {
			return fmt.Errorf("the Status %+v disagrees with the decision the wake returned, whose Status is %+v (controlloop.StatusOf); the host takes Status as the next wake", st, want)
		}
	}
	return nil
}

// Counts are d's actions as the cluster's replica counts, in the order returned. d has passed
// controlloop.CheckDecision against its view, so each names the view's pool and one of its
// roles.
func Counts(d controlloop.Decision) ([]cluster.ReplicaCount, error) {
	var out []cluster.ReplicaCount
	for i, a := range d.Actions {
		r, ok := cluster.LoopRole(string(a.Role))
		if !ok {
			return nil, fmt.Errorf("action %d names role %q, which the cluster does not scale", i, a.Role)
		}
		out = append(out, cluster.ReplicaCount{Role: r, Replicas: a.Replicas})
	}
	return out, nil
}

// ViewOf is the contract's view of the pool s: its one pool, roles by name, each role's pods
// oldest first with their counts by state, every list of metrics by name.
func ViewOf(s cluster.PoolSnapshot) controlloop.View {
	p := controlloop.Pool{Name: s.Name}
	for _, g := range s.Roles {
		grp := controlloop.Group{Role: controlloop.Role(cluster.LoopRoleName(g.Role))}
		for _, pod := range g.Pods {
			vp := controlloop.Pod{ID: pod.ID}
			switch pod.State {
			case cluster.PodPending:
				vp.State = controlloop.Pending
				grp.Counts.Pending++
			case cluster.PodLoading:
				vp.State = controlloop.Loading
				grp.Counts.Loading++
			case cluster.PodReady:
				vp.State = controlloop.Ready
				grp.Counts.Ready++
			case cluster.PodDraining:
				vp.State = controlloop.Draining
				grp.Counts.Draining++
			}
			if pod.Metrics != nil {
				vp.Metrics = podMetrics(pod.Metrics)
			}
			grp.Pods = append(grp.Pods, vp)
		}
		p.Roles = append(p.Roles, grp)
	}
	slices.SortFunc(p.Roles, func(a, b controlloop.Group) int {
		switch {
		case a.Role < b.Role:
			return -1
		case a.Role > b.Role:
			return 1
		}
		return 0
	})
	p.Gateway = []controlloop.Metric{{Name: MetricRequestsArrived, Kind: controlloop.Counter, Unit: unitRequests,
		Scope: controlloop.ScopeGateway, Value: float64(s.Arrivals), Published: s.At}}
	p.Router = []controlloop.Metric{{Name: controlloop.FlowControlQueueLength, Kind: controlloop.Gauge, Unit: unitRequests,
		Scope: controlloop.ScopePool, Value: float64(s.FlowControlQueued), Published: s.At}}
	return controlloop.View{Pools: []controlloop.Pool{p}}
}

// podMetrics keeps each engine publication in the contract's name order.
func podMetrics(m *sim.EngineMetrics) []controlloop.Metric {
	at := m.PublishedAt
	out := []controlloop.Metric{
		{Name: MetricKVCacheUsage, Kind: controlloop.Gauge, Unit: unitRatio, Scope: controlloop.ScopePod, Value: m.KVUsage, Published: at},
		{Name: MetricPreemptions, Kind: controlloop.Counter, Unit: unitPreemptions, Scope: controlloop.ScopePod, Value: float64(m.Preemptions), Published: at},
		{Name: MetricRequestsRunning, Kind: controlloop.Gauge, Unit: unitRequests, Scope: controlloop.ScopePod, Value: float64(m.Running), Published: at},
		{Name: MetricRequestsWaiting, Kind: controlloop.Gauge, Unit: unitRequests, Scope: controlloop.ScopePod, Value: float64(m.Waiting), Published: at},
	}
	p := m.Prompt
	if !p.Available {
		return out
	}
	tokens := func(name string, n int64) controlloop.Metric {
		return controlloop.Metric{Name: name, Kind: controlloop.Counter, Unit: unitTokens, Scope: controlloop.ScopePod, Value: float64(n), Published: at}
	}
	return append(out,
		tokens(MetricPrefixCacheHits, p.PrefixCacheHits),
		tokens(MetricPrefixCacheQueries, p.PrefixCacheQueries),
		tokens(MetricPromptTokensCachedDevice, p.CachedBySource.Device),
		tokens(MetricPromptTokensCachedDisk, p.CachedBySource.Disk),
		tokens(MetricPromptTokensCachedExternalUnspecified, p.CachedBySource.ExternalUnspecified),
		tokens(MetricPromptTokensCachedHost, p.CachedBySource.Host),
		tokens(MetricPromptTokensCachedP2P, p.CachedBySource.P2P),
		tokens(MetricPromptTokensCached, p.Cached),
		tokens(MetricPromptTokensExternalKVTransfer, p.ExternalKVTransfer),
		tokens(MetricPromptTokensLocalCacheHit, p.LocalCacheHit),
		tokens(MetricPromptTokensLocalCompute, p.LocalCompute),
	)
}
