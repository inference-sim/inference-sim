// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/kv_offload/tiering/manager.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also derived from vllm/v1/kv_offload/tiering/spec.py at the same commit.

package tiering

import "github.com/inference-sim/inference-sim/engines/vllm/core/connector/offloading"

// CPU is the connector's CPU tier as the tiering manager's primary tier
// (CPUPrimaryTierOffloadingManager, tiering/manager.py:251-376@3b3ffc97): each method is the CPUPrimary method it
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

func (c cpuPrimary) NumChunks() int             { return c.p.NumChunks() }
func (c cpuPrimary) NumAvailable() int          { return c.p.NumAvailable() }
func (c cpuPrimary) IsEvictable(k Key) bool     { return c.p.IsEvictable(offloading.Key(k)) }
func (c cpuPrimary) OnNewRequest(r *ReqContext) { c.p.OnNewRequest(access(r)) }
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
func (c cpuPrimary) PrepareLoad(ks []Key, r *ReqContext) []int {
	return c.p.PrepareLoad(okeys(ks), access(r))
}
func (c cpuPrimary) PrepareRead(ks []Key, _ *ReqContext) []int { return c.p.PrepareRead(okeys(ks)) }
func (c cpuPrimary) CompleteLoad(ks []Key, _ *ReqContext)      { c.p.CompleteLoad(okeys(ks)) }

func cpuStoreResult(o offloading.StoreOutput) StoreResult {
	return StoreResult{Stored: tkeys(o.Stored), ChunkIDs: o.ChunkIDs, Evicted: tkeys(o.Evicted), Retry: tkeys(o.Retry)}
}

// PrepareStore is prepare_store, which stores the chunks that fit (e72fc9ae50 #66719).
func (c cpuPrimary) PrepareStore(ks []Key, r *ReqContext) (StoreResult, bool) {
	o, ok := c.p.PrepareStore(okeys(ks), access(r), true)
	return cpuStoreResult(o), ok
}

// PrepareWrite is prepare_write (_prepare_store): the whole offer or nothing.
func (c cpuPrimary) PrepareWrite(ks []Key, r *ReqContext) (StoreResult, bool) {
	o, ok := c.p.PrepareStore(okeys(ks), access(r), false)
	return cpuStoreResult(o), ok
}
func (c cpuPrimary) CompleteStore(ks []Key, _ *ReqContext, ok bool) {
	c.p.CompleteStore(okeys(ks), ok)
}
func (c cpuPrimary) DeferWriteRelease(ks []Key) []int { return c.p.DeferWriteRelease(okeys(ks)) }
func (c cpuPrimary) ReleaseDeferredWrite(ids []int)   { c.p.ReleaseDeferredWrite(ids) }
func (c cpuPrimary) OnDemand(ks []Key)                { c.p.OnDemand(okeys(ks)) }
func (c cpuPrimary) OnRequestFinished(r *ReqContext)  { c.p.OnRequestFinished(access(r)) }

// OnScheduleEnd is on_schedule_end: the lease sweep, which has no lease to expire (cpuManager).
func (c cpuPrimary) OnScheduleEnd() {}
func (c cpuPrimary) ResetCache()    { c.p.ResetCache() }

// TakeEvents is the CPU tier's take_events. It publishes none here: the CPU tier's stored and
// removed events are published by the offloading scheduler directly (offloading.Scheduler.TakeEvents
// drains the shared cpuManager), so routing them through the tiering manager too would double-count.
func (c cpuPrimary) TakeEvents() []Event { return nil }

// Connector is the tiering manager as the OffloadingConnector's scheduler side calls it
// (offloading.Manager): TieringOffloadingSpec's manager (spec.py) over the connector's CPU tier.
// Each request's ReqContext is made at on_new_request and kept in the request's Access.
//
// Sink, when set, accumulates every step's get_stats payload (the one OnStepEnd discards for the
// bool the offloading scheduler asks of it): the cumulative series the engine publishes, counters
// summed, gauges kept latest and histograms extended, exactly as vLLM's PrometheusStatLogger folds
// each step's OffloadingConnectorStats into its registry (offloading/metrics.py@3b3ffc97).
type Connector struct {
	M    *Manager
	Sink *Stats
}

// ctx is the request's ReqContext (_create_req_context, offloading/scheduler.py:218-238@3b3ffc97): its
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

// CommitHits is commit_hits (tiering/manager.py:989-1050@3b3ffc97).
func (c Connector) CommitHits(keys []offloading.Key, a *offloading.Access) (map[offloading.Key]string, bool) {
	src, ok := c.M.CommitHits(tkeys(keys), ctx(a))
	if !ok {
		return nil, false
	}
	out := make(map[offloading.Key]string, len(src))
	for k, v := range src {
		out[offloading.Key(k)] = v
	}
	return out, true
}

func (c Connector) PrepareLoad(keys []offloading.Key, a *offloading.Access) []int {
	return c.M.PrepareLoad(tkeys(keys), ctx(a))
}

// OnStepEnd is on_step_end (tiering/manager.py:1664-1679@3b3ffc97): it answers the pending work, and
// folds the step's stats into Sink so the engine can publish the series the scheduler's bool drops.
func (c Connector) OnStepEnd(ts []offloading.Transfer) bool {
	in := make([]Transfer, len(ts))
	for i, t := range ts {
		in[i] = Transfer{Keys: tkeys(t.Keys), Req: ctx(t.Access), Store: t.Store, Success: t.Success}
	}
	res := c.M.OnStepEnd(in)
	if c.Sink != nil && !res.Stats.IsEmpty() {
		c.Sink.Aggregate(res.Stats)
	}
	return res.Pending
}

func (c Connector) PrepareStore(keys []offloading.Key, a *offloading.Access) (offloading.StoreOutput, bool) {
	r, ok := c.M.PrepareStore(tkeys(keys), ctx(a))
	return offloading.StoreOutput{Stored: okeys(r.Stored), ChunkIDs: r.ChunkIDs, Evicted: okeys(r.Evicted), Retry: okeys(r.Retry)}, ok
}

func (c Connector) OnRequestFinished(a *offloading.Access) { c.M.OnRequestFinished(ctx(a)) }

func (c Connector) OnScheduleEnd(e offloading.ScheduleEnd) bool {
	return c.M.OnScheduleEnd(ScheduleEnd{NewReqIDs: e.NewReqIDs, PreemptedReqIDs: e.PreemptedReqIDs,
		LivePlanReqIDs: e.LivePlanReqIDs})
}

// TierEvents makes the tiering manager an offloading.tierEventSource: the offloading scheduler
// drains the secondary tiers' events through it, beside the CPU tier's. Each tier decides whether
// to record (its enable_kv_events, set by the engine when the global flag is on); the manager
// accumulates whatever they emit.

// TierEvents is the secondary tiers' KV events since the last call, as offloading events: fs and
// obj stores carry medium STORAGE, which the router keys as the "storage" tier.
func (c Connector) TierEvents() []offloading.Event {
	ev := c.M.tierEvents()
	out := make([]offloading.Event, 0, len(ev))
	for _, e := range ev {
		out = append(out, offloading.Event{Keys: okeys(e.Keys), Medium: offloading.Medium(e.Medium), Removed: e.Removed})
	}
	return out
}

// Stats is the CPU tier's get_stats (cpu/manager.py:664-712@3b3ffc97): its chunk eviction and
// demand metrics, its usage, the allocation sizes since the last call, the write and read shares of
// the usage, and the retained and resident shares.
func (c cpuPrimary) Stats() *Stats {
	st := c.p.Stats()
	s := NewStats()
	for i := 0; i < st.Lifetime; i++ {
		s.ObserveHistogram(MetricCPULifetime, 0)
	}
	for i := 0; i < st.IdleBeforeEvict; i++ {
		s.ObserveHistogram(MetricCPUIdle, 0)
	}
	for i := 0; i < st.FirstDemand; i++ {
		s.ObserveHistogram(MetricCPUFirst, 0)
	}
	if st.EvictionsUsed > 0 {
		s.IncreaseCounter(MetricCPUEvictions, float64(st.EvictionsUsed), "true")
	}
	if st.EvictionsUnused > 0 {
		s.IncreaseCounter(MetricCPUEvictions, float64(st.EvictionsUnused), "false")
	}
	s.SetGauge(MetricCPUUsage, st.Usage)
	for _, a := range st.Allocations {
		s.ObserveHistogram(MetricCPUAllocation, float64(a))
	}
	s.SetGauge(MetricCPUWriteUsage, st.Write)
	s.SetGauge(MetricCPUReadUsage, st.Read)
	s.SetGauge(MetricCPURetained, st.Retained)
	s.SetGauge(MetricCPUResident, st.Resident)
	return s
}

// ConfigInfo is the CPU tier's config_info series.
func (c cpuPrimary) ConfigInfo() map[string]any { return c.p.ConfigInfo() }
