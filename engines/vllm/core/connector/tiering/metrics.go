// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/kv_offload/tiering/metrics.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also derived from tiering/manager.py (get_stats, config_info) and from
// vllm/distributed/kv_transfer/kv_connector/v1/offloading/metrics.py at the same commit.

package tiering

import (
	"fmt"
	"sort"
	"strings"
)

// The metric families the tiering manager reports (TieringOffloadingMetrics, tiering/base.py:53-82@3b3ffc97),
// and the CPU tier's (CPUOffloadingMetrics, vllm/v1/kv_offload/cpu/common.py@3b3ffc97).
const (
	MetricLookupSyncDelay           = "vllm:kv_offload_tiering_lookup_sync_delay_seconds"
	MetricLookupSyncTime            = "vllm:kv_offload_tiering_lookup_sync_time_seconds"
	MetricLookupKeysQueried         = "vllm:kv_offload_tiering_lookup_keys_queried"
	MetricLookupAsyncDelay          = "vllm:kv_offload_tiering_lookup_async_delay_seconds"
	MetricReadBytes                 = "vllm:kv_offload_tiering_read_bytes"
	MetricReadTime                  = "vllm:kv_offload_tiering_read_time"
	MetricWriteBytes                = "vllm:kv_offload_tiering_write_bytes"
	MetricWriteTime                 = "vllm:kv_offload_tiering_write_time"
	MetricPromotionJobFailures      = "vllm:kv_offload_tiering_promotion_job_failures"
	MetricCascadeJobFailures        = "vllm:kv_offload_tiering_cascade_job_failures"
	MetricChunkQueries              = "vllm:kv_offload_tiering_chunk_queries"
	MetricChunkHits                 = "vllm:kv_offload_tiering_chunk_hits"
	MetricPrimaryWriteUsage         = "vllm:kv_offload_tiering_primary_write_usage_perc"
	MetricPrimaryReadUsage          = "vllm:kv_offload_tiering_primary_read_usage_perc"
	MetricPromotionAllocFailures    = "vllm:kv_offload_tiering_promotion_allocation_failures"
	MetricActivePromotionJobs       = "vllm:kv_offload_tiering_active_promotion_jobs"
	MetricActiveCascadeJobs         = "vllm:kv_offload_tiering_active_cascade_jobs"
	MetricBackpressureLatencyEMA    = "vllm:kv_offload_tiering_backpressure_store_latency_ema"
	MetricBackpressureStoresDropped = "vllm:kv_offload_tiering_backpressure_stores_dropped"
	MetricBackpressureBlocksDropped = "vllm:kv_offload_tiering_backpressure_blocks_dropped"
	MetricPromotionLatency          = "vllm:kv_offload_tiering_promotion_latency_seconds"
	MetricDeferredReleaseChunks     = "vllm:kv_offload_tiering_deferred_release_chunks"
	MetricDeferredReleaseHold       = "vllm:kv_offload_tiering_deferred_release_hold_seconds"

	MetricCPUUsage      = "vllm:kv_offload_cpu_cache_usage_perc"
	MetricCPUAllocation = "vllm:kv_offload_cpu_allocation_size"
	MetricCPUWriteUsage = "vllm:kv_offload_cpu_cache_write_usage_perc"
	MetricCPUReadUsage  = "vllm:kv_offload_cpu_cache_read_usage_perc"
	MetricCPURetained   = "vllm:kv_offload_cpu_cache_retained_perc"
	MetricCPUResident   = "vllm:kv_offload_cpu_cache_resident_perc"
	MetricCPUEvictions  = "vllm:kv_offload_cpu_chunk_evictions"
	MetricCPULifetime   = "vllm:kv_offload_cpu_chunk_lifetime_seconds"
	MetricCPUIdle       = "vllm:kv_offload_cpu_chunk_idle_before_evict_seconds"
	MetricCPUFirst      = "vllm:kv_offload_cpu_chunk_time_to_first_demand_seconds"
)

// TierLabelKey is TIER_LABEL, the label name of a tier in config_info (tiering/base.py:42@3b3ffc97).
const TierLabelKey = "tier"

// PrimaryLabel is the primary tier's label (PRIMARY_TIER_LABEL, tiering/metrics.py:25@3b3ffc97).
const PrimaryLabel = "0:primary"

type metricKind int

const (
	kindCounter metricKind = iota
	kindGauge
	kindHistogram
)

// series is one label tuple's value: a number, or a histogram's observations. labels keeps the
// tuple's values in the order they were given, so a published sample can name them without parsing
// the Python repr the vals map keys with.
type series struct {
	num    float64
	obs    []float64
	labels []string
}

// Stats is OffloadingConnectorStats (offloading/metrics.py:191-373@3b3ffc97): metric families, each a value per
// label tuple. A counter sums, a gauge keeps the latest, a histogram is the list of its observations.
type Stats struct {
	kinds map[string]metricKind
	vals  map[string]map[string]*series
}

// NewStats is an empty payload.
func NewStats() *Stats {
	return &Stats{kinds: map[string]metricKind{}, vals: map[string]map[string]*series{}}
}

// labelRepr is the Python repr of a label tuple, the key vLLM's payload and its recorded traces use.
func labelRepr(labels []string) string {
	switch len(labels) {
	case 0:
		return "()"
	case 1:
		return "('" + labels[0] + "',)"
	}
	return "('" + strings.Join(labels, "', '") + "')"
}

func (s *Stats) at(name string, kind metricKind, labels []string) *series {
	if _, ok := s.kinds[name]; !ok {
		s.kinds[name] = kind
	}
	m := s.vals[name]
	if m == nil {
		m = map[string]*series{}
		s.vals[name] = m
	}
	k := labelRepr(labels)
	if m[k] == nil {
		m[k] = &series{labels: append([]string(nil), labels...)}
	}
	return m[k]
}

// IncreaseCounter is increase_counter.
func (s *Stats) IncreaseCounter(name string, v float64, labels ...string) {
	s.at(name, kindCounter, labels).num += v
}

// SetGauge is set_gauge.
func (s *Stats) SetGauge(name string, v float64, labels ...string) {
	s.at(name, kindGauge, labels).num = v
}

// ObserveHistogram is observe_histogram.
func (s *Stats) ObserveHistogram(name string, v float64, labels ...string) {
	x := s.at(name, kindHistogram, labels)
	x.obs = append(x.obs, v)
}

// IsEmpty is is_empty (without the info, which a manager's stats never carry).
func (s *Stats) IsEmpty() bool { return s == nil || len(s.vals) == 0 }

// Aggregate is aggregate: counters add, gauges take the other's value, histograms extend.
func (s *Stats) Aggregate(o *Stats) {
	if o.IsEmpty() {
		return
	}
	for name, byLabel := range o.vals {
		kind := o.kinds[name]
		if _, ok := s.kinds[name]; !ok {
			s.kinds[name] = kind
		}
		m := s.vals[name]
		if m == nil {
			m = map[string]*series{}
			s.vals[name] = m
		}
		for k, v := range byLabel {
			cur := m[k]
			if cur == nil {
				cur = &series{labels: append([]string(nil), v.labels...)}
				m[k] = cur
			}
			switch kind {
			case kindHistogram:
				cur.obs = append(cur.obs, v.obs...)
			case kindCounter:
				cur.num += v.num
			default:
				cur.num = v.num
			}
		}
	}
}

// Values are the payload as the FID-5 traces record it (oracle/kv_interfaces.py stat): family, then
// the label tuple's repr, then the value: a number, or for a histogram its observations. The families
// that vLLM feeds from the clock (names ending _seconds or _time) have no value the port can match
// (the port's clock is the virtual one); a histogram of them is its number of observations
// ({"observations": n}) and a counter or gauge "clock".
func (s *Stats) Values() map[string]map[string]any {
	out := map[string]map[string]any{}
	if s == nil {
		return out
	}
	for name, byLabel := range s.vals {
		clock := strings.HasSuffix(name, "_seconds") || strings.HasSuffix(name, "_time")
		m := map[string]any{}
		for k, v := range byLabel {
			switch {
			case s.kinds[name] == kindHistogram && clock:
				m[k] = map[string]any{"observations": len(v.obs)}
			case s.kinds[name] == kindHistogram:
				obs := make([]any, len(v.obs))
				for i, o := range v.obs {
					obs[i] = o
				}
				m[k] = obs
			case clock:
				m[k] = "clock"
			default:
				m[k] = v.num
			}
		}
		out[name] = m
	}
	return out
}

// publishedFamilies are the TieringOffloadingMetrics families #2621 surfaces to the engine's
// published series: the manager's own lookups, promotions, cascades, transfer bytes and the clock
// histograms (as observation counts). It deliberately omits the primary tier's CPU families, which
// Manager.Stats folds in from the CPU tier (those are #2290's, not this workstream's), the keys-
// queried and sync-time counters (#2290, added after the pin), the backpressure families (#2484)
// and the external kvcr families (#2898). read_time and write_time are listed but publish nothing:
// the clock rule in PublishedSamples drops a counter whose value is a wall-clock duration.
var publishedFamilies = map[string]bool{
	MetricActiveCascadeJobs: true, MetricActivePromotionJobs: true, MetricCascadeJobFailures: true,
	MetricChunkHits: true, MetricChunkQueries: true, MetricDeferredReleaseChunks: true,
	MetricDeferredReleaseHold: true, MetricLookupAsyncDelay: true, MetricLookupSyncDelay: true,
	MetricPrimaryReadUsage: true, MetricPrimaryWriteUsage: true, MetricPromotionAllocFailures: true,
	MetricPromotionJobFailures: true, MetricPromotionLatency: true, MetricReadBytes: true,
	MetricReadTime: true, MetricWriteBytes: true, MetricWriteTime: true,
}

// publishedLabelNames is each family's Prometheus label names, in the order on_lookup, take and the
// job handlers pass their label values (the tier label, which TIER_LABEL names "tier", and for the
// promotion-latency histogram the "result" of the promotion). A family absent here is labelled by
// the tier alone; promotion_allocation_failures carries no label (metrics.py:85-195@3b3ffc97).
var publishedLabelNames = map[string][]string{
	MetricPromotionLatency:       {TierLabelKey, "result"},
	MetricPromotionAllocFailures: {},
}

// PublishedSample is one series the tiering manager exposes on the engine's /metrics, as vLLM's
// OffloadingConnector logger publishes it: the family, its Prometheus kind, its label values by
// name, and the value. Counters and gauges carry their number; a histogram whose value is a virtual
// clock reading (its name ends _seconds or _time) carries only its observation count, the honest
// part on a simulator with no wall clock (Values records it the same way). A counter or gauge clock
// family (read_time, write_time) carries no honest value and is dropped.
type PublishedSample struct {
	// Family is the metric family name (no _total/_count suffix); Suffix is "" for a gauge, "_total"
	// for a counter, "_count" for a histogram's observation count.
	Family string
	Suffix string
	Kind   string // "gauge", "counter", or "histogram" (the _count of a clock histogram)
	Labels map[string]string
	Value  float64
}

// PublishedSamples is the accumulated payload as the engine's published series, each family's label
// tuples flattened to a sample with named labels, sorted by family then by the sample's rendered
// labels. It applies the same honesty rule as Values: a clock histogram publishes its observation
// count, and a clock counter or gauge (read_time, write_time) publishes nothing, because the port
// runs on virtual time and derives no wall-clock duration (the tier's real transfer time is priced
// by the engine's kernel, not fed into the tracker's JobResult; fs.go:435, obj.go:266 leave it zero).
func (s *Stats) PublishedSamples() []PublishedSample {
	if s == nil {
		return nil
	}
	var out []PublishedSample
	for name, byLabel := range s.vals {
		if !publishedFamilies[name] {
			continue
		}
		kind := s.kinds[name]
		clock := strings.HasSuffix(name, "_seconds") || strings.HasSuffix(name, "_time")
		names, named := publishedLabelNames[name]
		if !named {
			names = []string{TierLabelKey}
		}
		for _, v := range byLabel {
			ps := PublishedSample{Family: name, Labels: labelMap(names, v.labels)}
			switch {
			case kind == kindHistogram && clock:
				ps.Suffix, ps.Kind, ps.Value = "_count", "histogram", float64(len(v.obs))
			case kind == kindHistogram:
				// No non-clock histogram family is published here; count it rather than drop it.
				ps.Suffix, ps.Kind, ps.Value = "_count", "histogram", float64(len(v.obs))
			case clock:
				// A counter or gauge whose value is a wall-clock reading: no honest value.
				continue
			case kind == kindCounter:
				ps.Suffix, ps.Kind, ps.Value = "_total", "counter", v.num
			default:
				ps.Kind, ps.Value = "gauge", v.num
			}
			out = append(out, ps)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Family != out[j].Family {
			return out[i].Family < out[j].Family
		}
		return labelKey(out[i].Labels) < labelKey(out[j].Labels)
	})
	return out
}

// labelMap zips a family's label names with a tuple's values; extra values beyond the names (none
// at the pin) fall off, as do names a shorter tuple does not fill.
func labelMap(names, values []string) map[string]string {
	if len(names) == 0 {
		return nil
	}
	out := make(map[string]string, len(names))
	for i, n := range names {
		if i >= len(values) {
			break
		}
		out[n] = values[i]
	}
	return out
}

// labelKey renders a label map as sorted key=value pairs, the stable order a sample is sorted by.
func labelKey(m map[string]string) string {
	if len(m) == 0 {
		return ""
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var b strings.Builder
	for _, k := range keys {
		b.WriteString(k)
		b.WriteByte('=')
		b.WriteString(m[k])
		b.WriteByte(',')
	}
	return b.String()
}

// Optional parts of a primary tier and of a secondary tier that report metrics. A tier that has none
// reports none (SecondaryTierManager.get_stats and config_info default to None and {}).
type (
	// PrimaryMetrics is a primary tier's get_stats (nil: none) and its one config_info series.
	PrimaryMetrics interface {
		Stats() *Stats
		ConfigInfo() map[string]any
	}
	// TierMetrics is a secondary tier's get_stats (nil: none).
	TierMetrics interface{ Stats() *Stats }
	// TierInfo is a secondary tier's config_info series.
	TierInfo interface{ ConfigInfo() map[string]any }
	// DetectorMetrics is a backpressure detector's part of get_stats (record_backpressure, tiering/metrics.py:197-225@3b3ffc97).
	DetectorMetrics interface {
		StoreLatencyEMA() float64
		PopStoresDropped() (stores, blocks int)
	}
)

// tierState is _TierState (tiering/metrics.py:43-49@3b3ffc97).
type tierState struct{ promotions, cascades, writeChunks, readChunks, deferredChunks int }

// reqLookups is _RequestMetricsState: the lookups observed until the request is allocated, per tier
// label and key, the clock reading when a lookup first returned RETRY (nil once resolved).
type reqLookups struct {
	observed map[string]map[Key]*float64 // nil: the request is allocated
}

// tracker is TieringMetricsTracker (tiering/metrics.py:52-374@3b3ffc97).
type tracker struct {
	tierTypes  []string
	numPrimary int
	chunkBytes int64
	clock      func() float64
	requests   map[string]*reqLookups
	tiers      []tierState
	stats      *Stats
}

func newTracker(types []string, numPrimary int, chunkBytes int64, clock func() float64) *tracker {
	return &tracker{tierTypes: types, numPrimary: numPrimary, chunkBytes: chunkBytes, clock: clock,
		requests: map[string]*reqLookups{}, tiers: make([]tierState, len(types)), stats: NewStats()}
}

func (t *tracker) label(i int) string { return fmt.Sprintf("%d:%s", i+1, t.tierTypes[i]) }

func (t *tracker) onNewRequest(c *ReqContext) {
	t.requests[c.ReqID] = &reqLookups{observed: map[string]map[Key]*float64{}}
}

func (t *tracker) onRequestAllocated(c *ReqContext) {
	if st := t.requests[c.ReqID]; st != nil {
		st.observed = nil
	}
}

func (t *tracker) onRequestFinished(c *ReqContext) { delete(t.requests, c.ReqID) }

// onLookup is on_lookup (metrics.py:86-126@3b3ffc97). The lookup call itself takes no virtual time.
// Every call counts its key and its time (c45b659681 #67535).
func (t *tracker) onLookup(c *ReqContext, k Key, label string, r Lookup) {
	t.stats.IncreaseCounter(MetricLookupSyncTime, 0, label)
	t.stats.IncreaseCounter(MetricLookupKeysQueried, 1, label)
	st := t.requests[c.ReqID]
	if st == nil {
		st = &reqLookups{observed: map[string]map[Key]*float64{}}
		t.requests[c.ReqID] = st
	}
	switch {
	case st.observed != nil && (r == Hit || r == Miss):
		obs := st.observed[label]
		if obs == nil {
			obs = map[Key]*float64{}
			st.observed[label] = obs
		}
		start, seen := obs[k]
		if !seen || start != nil {
			obs[k] = nil
			t.resolved(label, r, start)
		}
	case r == Retry && st.observed != nil:
		obs := st.observed[label]
		if obs == nil {
			obs = map[Key]*float64{}
			st.observed[label] = obs
		}
		if _, seen := obs[k]; !seen {
			now := t.clock()
			obs[k] = &now
		}
	}
}

// resolved is _observe_resolved_lookup (tiering/metrics.py:348-374@3b3ffc97).
func (t *tracker) resolved(label string, r Lookup, asyncStart *float64) {
	t.stats.IncreaseCounter(MetricChunkQueries, 1, label)
	if r == Hit {
		t.stats.IncreaseCounter(MetricChunkHits, 1, label)
	}
	t.stats.ObserveHistogram(MetricLookupSyncDelay, 0, label)
	if asyncStart != nil {
		t.stats.ObserveHistogram(MetricLookupAsyncDelay, t.clock()-*asyncStart, label)
	}
}

// onJobRegistered is on_job_registered (metrics.py:128-135@3b3ffc97): a promotion's chunks are counted
// when it materializes (onPromotionAllocated).
func (t *tracker) onJobRegistered(jm jobMeta) {
	s := &t.tiers[jm.tier]
	if jm.job.IsPromotion {
		s.promotions++
	} else {
		s.cascades++
		s.readChunks += len(jm.job.ChunkIDs)
	}
}

// onJobFinished is on_job_finished (metrics.py:137-171@3b3ffc97): an unmaterialized job counts only
// as one less active.
func (t *tracker) onJobFinished(jm jobMeta, r JobResult) {
	j := jm.job
	s := &t.tiers[jm.tier]
	if j.IsPromotion {
		s.promotions--
	} else {
		s.cascades--
	}
	if !j.IsMaterialized() {
		return
	}
	if j.IsPromotion {
		s.writeChunks -= len(j.ChunkIDs)
	} else {
		s.readChunks -= len(j.ChunkIDs)
	}
	label := t.label(jm.tier)
	n := len(j.Keys)
	counted := true
	if !r.Success {
		name := MetricCascadeJobFailures
		if j.IsPromotion {
			name = MetricPromotionJobFailures
		}
		t.stats.IncreaseCounter(name, 1, label)
		if j.IsPromotion && len(r.SuccessfulKeys) > 0 {
			n = len(r.SuccessfulKeys)
		} else {
			counted = false
		}
	}
	if counted {
		bytes, tm := MetricWriteBytes, MetricWriteTime
		if j.IsPromotion {
			bytes, tm = MetricReadBytes, MetricReadTime
		}
		size := int64(n) * t.chunkBytes
		if r.Success && r.HasTransferBytes {
			size = r.TransferBytes
		}
		t.stats.IncreaseCounter(bytes, float64(size), label)
		if r.HasTransferTime {
			t.stats.IncreaseCounter(tm, r.TransferTime, label)
		}
	}
	if j.IsPromotion {
		res := "failure"
		if r.Success {
			res = "success"
		}
		t.stats.ObserveHistogram(MetricPromotionLatency, t.clock()-j.SubmitTime, label, res)
	}
}

// onReleaseDeferred is on_release_deferred (metrics.py:173-174@3b3ffc97).
func (t *tracker) onReleaseDeferred(tier, n int) { t.tiers[tier].deferredChunks += n }

// onDeferredReleaseDone is on_deferred_release_done (metrics.py:176-186@3b3ffc97).
func (t *tracker) onDeferredReleaseDone(tier, n int, hold float64) {
	t.tiers[tier].deferredChunks -= n
	t.stats.ObserveHistogram(MetricDeferredReleaseHold, hold, t.label(tier))
}

func (t *tracker) onPromotionAllocationFailure() {
	t.stats.IncreaseCounter(MetricPromotionAllocFailures, 1)
}

// onPromotionAllocated is on_promotion_allocated (metrics.py:193-195@3b3ffc97).
func (t *tracker) onPromotionAllocated(tier, n int) { t.tiers[tier].writeChunks += n }

// recordBackpressure is record_backpressure (tiering/metrics.py:197-225@3b3ffc97).
func (t *tracker) recordBackpressure(tiers []Tier) {
	for i, tier := range tiers {
		d, ok := tier.Backpressure().(DetectorMetrics)
		if !ok || tier.Backpressure() == nil {
			continue
		}
		label := t.label(i)
		t.stats.SetGauge(MetricBackpressureLatencyEMA, d.StoreLatencyEMA(), label)
		stores, blocks := d.PopStoresDropped()
		if stores > 0 {
			t.stats.IncreaseCounter(MetricBackpressureStoresDropped, float64(stores), label)
		}
		if blocks > 0 {
			t.stats.IncreaseCounter(MetricBackpressureBlocksDropped, float64(blocks), label)
		}
	}
}

// take is take_stats (tiering/metrics.py:227-240@3b3ffc97): the active-transfer gauges of the moment, and what was counted since.
func (t *tracker) take() *Stats {
	active := NewStats()
	for i, s := range t.tiers {
		label := t.label(i)
		var w, r float64
		if t.numPrimary > 0 {
			w, r = float64(s.writeChunks)/float64(t.numPrimary), float64(s.readChunks)/float64(t.numPrimary)
		}
		active.SetGauge(MetricPrimaryWriteUsage, w, label)
		active.SetGauge(MetricPrimaryReadUsage, r, label)
		active.SetGauge(MetricActivePromotionJobs, float64(s.promotions), label)
		active.SetGauge(MetricActiveCascadeJobs, float64(s.cascades), label)
		active.SetGauge(MetricDeferredReleaseChunks, float64(s.deferredChunks), label)
	}
	var out *Stats
	if !active.IsEmpty() {
		out = active
	}
	if !t.stats.IsEmpty() {
		if out == nil {
			out = t.stats
		} else {
			out.Aggregate(t.stats)
		}
		t.stats = NewStats()
	}
	return out
}

// idle is assert_idle (tiering/metrics.py:242-250@3b3ffc97).
func (t *tracker) idle() bool {
	for _, s := range t.tiers {
		if s != (tierState{}) {
			return false
		}
	}
	return true
}

// Stats is get_stats (kv_offload/tiering/manager.py:1848-1871@3b3ffc97): the primary tier's, then the manager's own, then each
// secondary tier's; nil when there are none.
func (m *Manager) Stats() *Stats {
	var out *Stats
	if p, ok := m.primary.(PrimaryMetrics); ok {
		if s := p.Stats(); !s.IsEmpty() {
			out = s
		}
	}
	m.metrics.recordBackpressure(m.tiers)
	if s := m.metrics.take(); s != nil {
		if out == nil {
			out = s
		} else {
			out.Aggregate(s)
		}
	}
	for _, t := range m.tiers {
		tm, ok := t.(TierMetrics)
		if !ok {
			continue
		}
		s := tm.Stats()
		if s.IsEmpty() {
			continue
		}
		if out == nil {
			out = s
		} else {
			out.Aggregate(s)
		}
	}
	return out
}

// ConfigInfo is config_info (kv_offload/tiering/manager.py:1873-1891@3b3ffc97): one series for the primary tier, then one for each
// secondary tier, each with its tier label.
func (m *Manager) ConfigInfo() []map[string]any {
	var primary map[string]any
	if p, ok := m.primary.(PrimaryMetrics); ok {
		primary = p.ConfigInfo()
	}
	out := []map[string]any{withTier(primary, PrimaryLabel)}
	for i, t := range m.tiers {
		var info map[string]any
		if ti, ok := t.(TierInfo); ok {
			info = ti.ConfigInfo()
		}
		out = append(out, withTier(info, m.metrics.label(i)))
	}
	return out
}

func withTier(info map[string]any, label string) map[string]any {
	out := map[string]any{}
	for k, v := range info {
		out[k] = v
	}
	out[TierLabelKey] = label
	return out
}
