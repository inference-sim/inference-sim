// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/kv_offload/tiering/manager.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also derived from vllm/v1/kv_offload/tiering/spec.py at the same commit.

package tiering

import "github.com/inference-sim/inference-sim/engines/vllm/core/connector/offloading"

// CPU is the connector's CPU tier as the tiering manager's primary tier
// (CPUPrimaryTierOffloadingManager, manager.py:114-173): each method is the CPUPrimary method it
// names. A request's CPU access state is the ReqContext's Primary, the connector's own Access
// when the connector made the context.
func CPU(p *offloading.CPUPrimary) Primary { return cpuPrimary{p} }

type cpuPrimary struct{ p *offloading.CPUPrimary }

func okeys(ks []Key) []offloading.Key {
	out := make([]offloading.Key, len(ks))
	for i, k := range ks {
		out[i] = offloading.Key(k)
	}
	return out
}

func tkeys(ks []offloading.Key) []Key {
	out := make([]Key, len(ks))
	for i, k := range ks {
		out[i] = Key(k)
	}
	return out
}

func access(c *ReqContext) *offloading.Access {
	if c.Primary == nil {
		c.Primary = offloading.NewAccess(c.ReqID)
	}
	return c.Primary.(*offloading.Access)
}

func (c cpuPrimary) NumChunks() int { return c.p.NumChunks() }
func (c cpuPrimary) Lookup(k Key, _ *ReqContext) Lookup {
	found, ready := c.p.Lookup(offloading.Key(k))
	switch {
	case !found:
		return Miss
	case !ready:
		return HitPending
	}
	return Hit
}

// LoadSource is the CPU tier's commit_hits source for a present key: the host's
// (cpu/manager.py:268-278@3b3ffc97).
func (c cpuPrimary) LoadSource(Key, *ReqContext) string { return "HOST" }
func (c cpuPrimary) PrepareLoad(ks []Key, r *ReqContext) []int {
	return c.p.PrepareLoad(okeys(ks), access(r))
}
func (c cpuPrimary) PrepareRead(ks []Key, _ *ReqContext) []int { return c.p.PrepareRead(okeys(ks)) }
func (c cpuPrimary) CompleteLoad(ks []Key, _ *ReqContext)      { c.p.CompleteLoad(okeys(ks)) }
func (c cpuPrimary) PrepareStore(ks []Key, r *ReqContext) ([]Key, []int, []Key, bool) {
	// The tiering manager's prepare_store and prepare_write store the whole offer or nothing.
	o, ok := c.p.PrepareStore(okeys(ks), access(r), false)
	return tkeys(o.Stored), o.ChunkIDs, tkeys(o.Evicted), ok
}
func (c cpuPrimary) CompleteStore(ks []Key, _ *ReqContext, ok bool) {
	c.p.CompleteStore(okeys(ks), ok)
}
func (c cpuPrimary) OnRequestFinished(r *ReqContext) { c.p.OnRequestFinished(access(r)) }
func (c cpuPrimary) ResetCache()                     { c.p.ResetCache() }
func (c cpuPrimary) TakeEvents() []Event             { return nil }

// Connector is the tiering manager as the OffloadingConnector's scheduler side calls it
// (offloading.Manager): TieringOffloadingSpec's manager (spec.py) over the connector's CPU tier.
// Each request's ReqContext is made at on_new_request and kept in the request's Access.
type Connector struct{ M *Manager }

// ctx is the request's ReqContext (_create_req_context, offloading/scheduler.py:540-552): its
// kv_transfer_params, its load-tier filter from their kv_load_tiers (every tier allowed without one),
// and the CPU tier's state the connector's Access.
func ctx(a *offloading.Access) *ReqContext {
	if c, ok := a.State().(*ReqContext); ok {
		return c
	}
	params := a.Params()
	filter := AllTiers
	if len(params) > 0 {
		if raw, stated := params[KVLoadTiersKey]; stated && raw != nil {
			filter = ParseTierFilter(raw)
		}
	}
	c := &ReqContext{ReqID: a.ReqID(), Filter: filter, Params: params, Primary: a}
	a.SetState(c)
	return c
}

func (c Connector) OnNewRequest(a *offloading.Access) offloading.Policy {
	if c.M.OnNewRequest(ctx(a)) == RequestLevel {
		return offloading.RequestLevel
	}
	return offloading.ChunkLevel
}

func (c Connector) Lookup(k offloading.Key, a *offloading.Access) offloading.LookupResult {
	switch c.M.Lookup(Key(k), ctx(a)) {
	case Hit:
		return offloading.Hit
	case HitPending:
		return offloading.HitPending
	case Retry:
		return offloading.Retry
	}
	return offloading.Miss
}

// CommitHits is commit_hits as this port's tiering manager answers it: every key must be present in
// the primary tier, each with the tier it came from (get_load_source's answer). The pin's
// TieringOffloadingManager.commit_hits also reconciles and pins the request's plan
// (tiering/manager.py:994-1080@3b3ffc97), which this port does not model.
func (c Connector) CommitHits(keys []offloading.Key, a *offloading.Access) (map[offloading.Key]string, bool) {
	if len(keys) == 0 {
		return nil, false
	}
	r := ctx(a)
	out := make(map[offloading.Key]string, len(keys))
	for _, k := range keys {
		if c.M.primary.Lookup(Key(k), r) == Miss {
			return nil, false
		}
		out[k] = c.M.LoadSource(Key(k), r)
	}
	return out, true
}

func (c Connector) PrepareLoad(keys []offloading.Key, a *offloading.Access) []int {
	return c.M.PrepareLoad(tkeys(keys), ctx(a))
}

// OnStepEnd is on_step_end over this port's tiering manager: each completed transfer is
// complete_load or complete_store in order, and the answer is the manager's pending work.
func (c Connector) OnStepEnd(ts []offloading.Transfer) bool {
	for _, t := range ts {
		if t.Store {
			c.M.CompleteStore(tkeys(t.Keys), ctx(t.Access), t.Success)
		} else {
			c.M.CompleteLoad(tkeys(t.Keys), ctx(t.Access))
		}
	}
	return c.M.HasPendingWork()
}

func (c Connector) PrepareStore(keys []offloading.Key, a *offloading.Access) (offloading.StoreOutput, bool) {
	s, ids, ev, ok := c.M.PrepareStore(tkeys(keys), ctx(a))
	return offloading.StoreOutput{Stored: okeys(s), ChunkIDs: ids, Evicted: okeys(ev)}, ok
}

func (c Connector) OnRequestFinished(a *offloading.Access) { c.M.OnRequestFinished(ctx(a)) }

func (c Connector) OnScheduleEnd(e offloading.ScheduleEnd) bool {
	c.M.OnScheduleEnd(ScheduleEnd{NewReqIDs: e.NewReqIDs, PreemptedReqIDs: e.PreemptedReqIDs})
	return c.M.HasPendingWork()
}

// Stats is the CPU tier's get_stats (cpu/manager.py:512-545@0fda86a3): its usage, the allocation sizes
// since the last call, and the write and read shares of the usage.
func (c cpuPrimary) Stats() *Stats {
	st := c.p.Stats()
	s := NewStats()
	s.SetGauge(MetricCPUUsage, st.Usage)
	for _, a := range st.Allocations {
		s.ObserveHistogram(MetricCPUAllocation, float64(a))
	}
	s.SetGauge(MetricCPUWriteUsage, st.Write)
	s.SetGauge(MetricCPUReadUsage, st.Read)
	return s
}

// ConfigInfo is the CPU tier's config_info series.
func (c cpuPrimary) ConfigInfo() map[string]any { return c.p.ConfigInfo() }
