// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/sched/scheduler.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/v1/metrics/loggers.py (PrometheusStatLogger.record) and vllm/v1/metrics/stats.py.

package vllm

import (
	"sort"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	report "github.com/inference-sim/inference-sim/substrate/contracts/metrics"

	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/multi"
	core "github.com/inference-sim/inference-sim/engines/vllm/core/engine"
	"github.com/inference-sim/inference-sim/engines/vllm/core/metrics"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// The engine records its metrics in two halves, as vLLM does: a batch's admissions are its
// schedule's PrefillStats (scheduler.py:1336-1342, 1637-1640@3b3ffc97), and its outputs,
// finishes and the scheduler gauges are what update_from_output reports for it
// (:3003-3031@3b3ffc97). core/metrics takes both in one Step; the admissions wait here until
// their batch completes.

// scheduled is what a schedule decided that its batch's metrics step reports.
type scheduled struct {
	admitted  []metrics.Admission
	preempted []string
	tokens    map[string]int
}

// lookupInfo is a request's admission lookup: what the local prefix cache and the KV connector
// supplied of its prompt (PrefillStats, scheduler.py:1336-1342@3b3ffc97).
type lookupInfo struct {
	set, reported bool
	// local and external are num_new_local_computed_tokens and num_external_computed_tokens.
	local, external int
	// connector is whether a KV connector is configured.
	connector bool
	// sources split external by the CacheHitSource of the tier that supplied it (lower case, as
	// the label's value), as get_external_cache_hit_sources reports them.
	sources map[string]int
	// cached is the local hit plus the tokens served by an offload tier.
	// A NIXL pull and a peer tier both report p2p, but only the tier adds to cached.
	cached int
}

// noteLookups notes the lookup of every request whose admission took one in a schedule: one
// admitted to run and one parked on an asynchronous KV load, which runs in a later schedule with
// no lookup in it (PrefillStats is set at the admission, scheduler.py:1336-1342@3b3ffc97, before
// the load parks the request).
func (e *Engine) noteLookups(b core.Batch) {
	for _, id := range sortedKeys(b.Out.PrefixHit) {
		st := e.reqs[id]
		if st == nil {
			continue
		}
		li := lookupInfo{set: true, local: b.Out.PrefixHit[id]}
		li.external, li.connector = b.Out.PrefixExternal[id]
		li.cached = li.local
		if li.external > 0 {
			var offloaded int
			li.sources, offloaded = e.externalSources(e.s.Request(id), li.external)
			li.cached += offloaded
		}
		st.lookup = li
	}
}

// externalSources returns the connector's source counts and the part supplied by an
// offload tier. MultiConnector asks the child that matched this request
// (vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py:548-558@3b3ffc97).
func (e *Engine) externalSources(r *sched.Request, external int) (sources map[string]int, offloaded int) {
	chosen := func(m *multi.Connector, child int) bool {
		if m == nil {
			return true
		}
		i, ok := m.Chosen(r.ID)
		return ok && i == child
	}
	if o := e.off; o != nil && chosen(o.multi, o.child) {
		sources = map[string]int{}
		for src, n := range o.conn.ExternalHitSources(r, external) {
			sources[strings.ToLower(src)] += n
		}
		return sources, external - sources["external_unspecified"]
	}
	// NIXL declares P2P as its cache hit source (vllm/distributed/kv_transfer/kv_connector/v1/
	// nixl/connector.py:82@3b3ffc97). The base implementation uses that label for the entire
	// transfer, defaulting to EXTERNAL_UNSPECIFIED (base.py:185-187,642-658@3b3ffc97).
	if p := e.pd; p != nil && p.nixl != nil && chosen(p.multi, p.child) {
		return map[string]int{"p2p": external}, 0
	}
	return map[string]int{"external_unspecified": external}, 0
}

// CachedTokensBySource reports the first lookup, including connector transfers
// such as NIXL pulls that do not contribute to Scheduled.CachedTokens.
func (e *Engine) CachedTokensBySource(id string) report.CacheHits {
	if st := e.reqs[id]; st != nil {
		l := st.lookup
		return report.CacheHits{Device: int64(l.local), Host: int64(l.sources["host"]),
			Disk: int64(l.sources["disk"]), P2P: int64(l.sources["p2p"]),
			ExternalUnspecified: int64(l.sources["external_unspecified"])}
	}
	return report.CacheHits{}
}

// recordSchedule notes a schedule's admissions, preemptions and tokens for its batch's step.
func (e *Engine) recordSchedule(b core.Batch) {
	sc := scheduled{preempted: append([]string(nil), b.Out.Preempted...), tokens: b.Out.Scheduled}
	for _, id := range sortedKeys(b.Out.PrefixHit) {
		r := e.s.Request(id)
		li := e.reqs[id].lookup
		sc.admitted = append(sc.admitted, metrics.Admission{ID: id, PromptTokens: r.NumTokens(),
			LocalHit: li.local, Preempted: r.NumPreemptions > 0, CacheLookup: e.prefixCaching(),
			External: li.external, Connector: li.connector, ExternalBySource: li.sources})
	}
	if e.sched == nil {
		e.sched = map[int]scheduled{}
	}
	e.sched[b.ID] = sc
}

// finishStep records one update_from_output, which ends at at: the batch's schedule, its outputs
// and finishes, and the scheduler gauges after it.
func (e *Engine) finishStep(b core.Batch, emitted map[string]int, drafts []metrics.Draft, fins []sched.Finished, at engine.Time) {
	sc := e.sched[b.ID]
	delete(e.sched, b.ID)
	st := metrics.Step{Scheduled: sc.tokens, Preempted: sc.preempted, Admitted: sc.admitted,
		Emitted: emitted, Drafts: drafts}
	for id, n := range emitted {
		if r := e.reqs[id]; r != nil && r.emitted == n {
			// This batch emitted the request's first output token.
			st.FirstTokens = append(st.FirstTokens, id)
		}
	}
	sort.Strings(st.FirstTokens)
	for _, f := range fins {
		r := e.reqs[f.ID]
		reason := "stop"
		switch f.Status {
		case sched.FinishedLength:
			reason = "length"
		case sched.FinishedError:
			reason = "error"
		}
		st.Finished = append(st.Finished, metrics.Finish{ID: f.ID, Reason: reason,
			PromptTokens: len(r.req.Prompt), GenerationTokens: r.emitted, Preemptions: r.preemptions,
			MaxTokens: r.maxTokens})
	}
	if e.maxLoRAs > 0 {
		st.At = at
		// OutputProcessor sees outputs in scheduler order, including finishes,
		// before the logger reads the adapter keys (vllm/v1/core/sched/scheduler.py:2618,2839-2856,
		// vllm/v1/engine/output_processor.py:1042-1079@3b3ffc97).
		for _, r := range b.Out.Reqs {
			// Only the first and final output can change the tracked names.
			n := emitted[r.ID]
			if r.LoRAName != "" && n > 0 && (!r.Live() || e.reqs[r.ID].emitted == n) {
				st.LoRAOutputs = append(st.LoRAOutputs, metrics.LoRAOutput{ID: r.ID, Name: r.LoRAName, Finished: !r.Live()})
			}
		}
	}
	nr, nw := e.s.Counts()
	st.Running, st.Waiting, st.Deferred = nr, nw, e.s.Deferred()
	st.KVUsage = e.s.KV.Usage()
	if e.off != nil {
		// The connector sends its config_info with the stats of the engine's first step.
		e.off.stats.stepped = true
	}
	before := e.series.counts(e.metrics)
	transfers := e.metrics.Step(st)
	if e.frontendLoRA != nil {
		e.frontendLoRA.Record(st)
	}
	e.series.record(int64(at), before, e.metrics, transfers)
}

// prefixCaching reports whether the scheduler's prefix-cache lookups run.
func (e *Engine) prefixCaching() bool { return e.s.PrefixCaching() }

// PrefixCaching implements engine.PrefixCaching: enable_prefix_caching as resolved (on unless the configuration turns it off).
func (e *Engine) PrefixCaching() bool { return e.prefixCaching() }

var _ engine.PrefixCaching = (*Engine)(nil)

// PublishedCounter reads a counter directly from the model behind Metrics, without
// expanding every histogram on each scrape. Use the family name without _total
// and its sole source label, or an empty source for an unlabelled counter.
func (e *Engine) PublishedCounter(family, source string) float64 {
	if source == "" {
		return e.metrics.Value(family + "_total")
	}
	return e.metrics.Value(family + "_total{source=" + source + "}")
}

// PublishedLoRA gives the latest adapter names and update time without
// expanding the historical series on every router scrape.
func (e *Engine) PublishedLoRA() (string, int64, bool) {
	return e.metrics.PublishedLoRA()
}

// Metrics implements engine.Engine: every series core/metrics keeps, as Prometheus exposes
// it, grouped into families by name.
func (e *Engine) Metrics(now engine.Time) engine.Metrics {
	series := e.metrics.Series()
	names := make([]string, 0, len(series))
	for k := range series {
		names = append(names, k)
	}
	sort.Strings(names)
	byFamily := map[string]*engine.Family{}
	var order []string
	for _, full := range names {
		sample, family, kind := splitSeries(full)
		f, ok := byFamily[family]
		if !ok {
			f = &engine.Family{Name: family, Kind: kind}
			byFamily[family] = f
			order = append(order, family)
		}
		f.Samples = append(f.Samples, engine.Sample{Name: sample.name, Labels: sample.labels, Value: series[full]})
	}
	out := engine.Metrics{At: now}
	for _, name := range order {
		out.Families = append(out.Families, *byFamily[name])
	}
	return out
}

type sampleName struct {
	name   string
	labels map[string]string
}

// splitSeries splits a series key of core/metrics ("name{k=v,...}") into its sample name and
// labels, and names its family and kind: a counter's family drops its _total suffix, a
// histogram's its _bucket, _sum or _count, as Prometheus names them.
func splitSeries(key string) (sampleName, string, engine.MetricKind) {
	name, labels := key, map[string]string(nil)
	if i := strings.IndexByte(key, '{'); i >= 0 && strings.HasSuffix(key, "}") {
		name = key[:i]
		labels = map[string]string{}
		// Each LoRA label can itself hold a comma-separated list.
		if name == "vllm:lora_requests_info" {
			limit, rest, _ := strings.Cut(strings.TrimPrefix(key[i+1:len(key)-1], "max_lora="), ",running_lora_adapters=")
			running, waiting, _ := strings.Cut(rest, ",waiting_lora_adapters=")
			labels["max_lora"], labels["running_lora_adapters"], labels["waiting_lora_adapters"] = limit, running, waiting
			return sampleName{name, labels}, name, engine.Gauge
		}
		for _, kv := range strings.Split(key[i+1:len(key)-1], ",") {
			if k, v, ok := strings.Cut(kv, "="); ok {
				labels[k] = v
			}
		}
	}
	for _, suf := range []string{"_bucket", "_sum", "_count"} {
		if base, ok := strings.CutSuffix(name, suf); ok && isHistogram(base) {
			return sampleName{name, labels}, base, engine.Histogram
		}
	}
	if base, ok := strings.CutSuffix(name, "_total"); ok && !isHistogram(name) {
		return sampleName{name, labels}, base, engine.Counter
	}
	return sampleName{name, labels}, name, engine.Gauge
}

// isHistogram reports whether a family is one of the histograms core/metrics keeps.
func isHistogram(family string) bool {
	switch family {
	case "vllm:iteration_tokens_total", "vllm:request_prompt_tokens", "vllm:request_generation_tokens",
		"vllm:request_max_num_generation_tokens", "vllm:request_params_max_tokens",
		"vllm:request_prefill_kv_computed_tokens", "vllm:request_params_n", "vllm:request_num_preemptions":
		return true
	}
	return false
}

func sortedKeys(m map[string]int) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
