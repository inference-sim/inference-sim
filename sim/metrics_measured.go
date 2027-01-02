package sim

import (
	"math"
	"slices"
	"sort"
)

// PercentileMethodNumpyLinear names the percentile method of every *_p<NN> aggregate:
// sort, then interpolate linearly at rank q/100*(n-1), numpy's default "linear" method and
// aiperf's (aiperf metrics/metric_dicts.py:78-82). CalculatePercentile implements it.
const PercentileMethodNumpyLinear = "numpy_linear"

// MeasuredWindow fixes the measured window's bounds in ticks: aiperf's profiling phase
// start and completion. aiperf divides output tokens by the export context's window
// (metrics/metric_dicts.py:217-238 observation_duration), which records_manager.py:1437-1442
// sets to the profiling phase's start_ns and requests_end_ns, the phase's complete_at
// (timing/phase/progress_tracker.py:225). A replay that runs a warm-up or a grace period
// sets it on the aggregate Metrics before EmitOutput, and the file says so
// (measured_window_source "explicit"); a completion after EndUs is outside the window. Unset,
// the window is derived from the measured requests (first arrival to last completion) and
// labelled "derived". Zero EndUs derives only the end.
//
// CompletedFromStart makes the start a membership bound too: a request that completed before
// StartUs is outside the window, a warm-up, and is neither measured nor counted as cancelled.
// A request that began before StartUs and completed at or after it is inside, as GuideLLM counts
// the requests that overlap its window (benchmark/schemas/accumulator.py get_within_range).
// Unset, StartUs only bounds the throughput's denominator and the phase marks decide membership.
type MeasuredWindow struct {
	StartUs            int64
	EndUs              int64
	CompletedFromStart bool
}

// beforeStart reports whether a completion at completionUs is in the warm-up the window excludes.
// A nil window, or one that does not make its start a membership bound, excludes nothing.
func (w *MeasuredWindow) beforeStart(completionUs int64) bool {
	return w != nil && w.CompletedFromStart && completionUs < w.StartUs
}

// InFlightSample is one step of the cluster's engine-side in-flight request count: Count
// holds from AtUs until the next sample.
type InFlightSample struct {
	AtUs  int64
	Count int
}

// StepOwner attributes the next Steps entries of Metrics.AllITLs, the next ClientGaps entries
// of Metrics.ClientGaps and the next ClientChunkGaps entries of Metrics.ClientChunkGaps to one
// completed request: its phase and completion time, which decide whether its entries are in
// step_interval_*, itl_* and icl_*.
type StepOwner struct {
	CompletionUs int64
	Steps        int
	// ClientGaps is how many entries of Metrics.ClientGaps the request holds.
	ClientGaps int
	// ClientChunkGaps is how many entries of Metrics.ClientChunkGaps the request holds.
	ClientChunkGaps int
	Phase           Phase
}

// The values of measured_window_source.
const (
	WindowSourceExplicit = "explicit"
	WindowSourceDerived  = "derived"
)

// MeasuredMetrics are the aiperf-defined aggregates of the --metrics-path file (#1938,
// #1904), over the requests in the measured window: those whose Phase is measured that
// completed (in the window, when MeasuredWindow sets its end). One value per request;
// percentiles are numpy-linear. The latency families that already had keys in
// MetricsOutput (ttft_*, e2e_*) are written into those keys in the file (see EmitOutput);
// these are the keys that are new.
//
// File-only, like CacheHitRate: stdout keeps the whole-run figures it always printed
// (INV-6). With no phase set and no window, the measured set is every completed request.
type MeasuredMetrics struct {
	PercentileMethod string `json:"percentile_method"`

	TTFTP50Ms float64 `json:"ttft_p50_ms"`
	E2EP50Ms  float64 `json:"e2e_p50_ms"`

	// Per request (latency - TTFT) / (OSL - 1) over requests with OSL >= 2 (aiperf
	// metrics/types/inter_token_latency_metric.py:48-55): aiperf's ITL, per TOKEN, so under
	// speculative decoding it is about the step interval over the accepted length.
	RequestITLMeanMs float64 `json:"request_itl_mean_ms"`
	RequestITLP50Ms  float64 `json:"request_itl_p50_ms"`
	RequestITLP90Ms  float64 `json:"request_itl_p90_ms"`
	RequestITLP99Ms  float64 `json:"request_itl_p99_ms"`
	// 1000 / request_itl_p50_ms and 1000 / request_itl_p90_ms, tokens/s/user.
	InteractivityP50 float64 `json:"interactivity_p50"`
	InteractivityP90 float64 `json:"interactivity_p90"`
	// Mean over requests of 1 / ITL_s (aiperf output_token_throughput_metrics.py:64-78).
	OutputTokPerUserMean float64 `json:"output_tok_per_user_mean"`

	// The per-decode-step series the legacy itl_* keys summarize, over measured requests.
	// Under speculative decoding one entry covers every token a verify step accepted.
	StepIntervalMeanMs float64 `json:"step_interval_mean_ms"`
	StepIntervalP90Ms  float64 `json:"step_interval_p90_ms"`
	StepIntervalP99Ms  float64 `json:"step_interval_p99_ms"`

	// Σ OSL / measured window (aiperf output_token_throughput_metrics.py:40-42), and where
	// the window came from (WindowSourceExplicit or WindowSourceDerived; see MeasuredWindow).
	OutputThroughputTokS float64 `json:"output_throughput_tok_s"`
	// InputThroughputTokS is Σ prompt tokens of the same requests / the same window, the input
	// half of InferenceX's total-token throughput.
	InputThroughputTokS  float64 `json:"input_throughput_tok_s"`
	MeasuredWindowS      float64 `json:"measured_window_s"`
	MeasuredWindowSource string  `json:"measured_window_source"`

	// Counts in the window. The measured completions have their own key: completed_requests
	// stays the run-wide count INV-1 conserves in the file as on stdout. Cancelled: in flight
	// when the window closed, or completed after its explicit end. Failed: timed out (aiperf
	// records a timeout as an error), dropped, rejected or shed.
	MeasuredCompletedRequests int `json:"measured_completed_requests"`
	CancelledRequests         int `json:"cancelled_requests"`
	ContextOverflowRequests   int `json:"context_overflow_requests"`
	FailedRequests            int `json:"failed_requests"`

	// Shares of measured prompt tokens queried, with the same denominator as cache_hit_rate.
	// The CPU rate counts only hits served by the host.
	CPUTierHitRate                 float64 `json:"cpu_tier_hit_rate"`
	DiskTierHitRate                float64 `json:"disk_tier_hit_rate"`
	P2PTierHitRate                 float64 `json:"p2p_tier_hit_rate"`
	ExternalUnspecifiedTierHitRate float64 `json:"external_unspecified_tier_hit_rate"`

	GatewayQueueDelayMeanMs float64 `json:"gateway_queue_delay_mean_ms"`
	GatewayQueueDelayP90Ms  float64 `json:"gateway_queue_delay_p90_ms"`

	InFlightRequestsMean float64 `json:"in_flight_requests_mean"`
	InFlightRequestsMax  int     `json:"in_flight_requests_max"`

	KVCapacityTokensPerReplica int64 `json:"kv_capacity_tokens_per_replica"`
}

// measuredLatencies are the latency families whose keys MetricsOutput already has; the file
// carries their measured-window values (see applyMeasured).
type measuredLatencies struct {
	ttftMean, ttftP90, ttftP95, ttftP99 float64
	e2eMean, e2eP90, e2eP95, e2eP99     float64
	cacheHitRate                        float64
	// stepP50 and stepP95 complete the step-interval series' percentiles for the Result
	// document (the file keeps the mean, p90 and p99 it always wrote).
	stepP50, stepP95 float64
	// requestITLP95 completes the per-request ITL percentiles MeasuredMetrics keeps (mean, p50,
	// p90, p99) for the per-instance measured_window block.
	requestITLP95 float64
	// itlCount and perUserCount are the samples behind request_itl_* and
	// output_tok_per_user_mean, so a reader can tell a zero from no sample.
	itlCount, perUserCount int
	// stepCount is the number of step intervals behind the step-interval series.
	stepCount int
	// The client-observed inter-token latency series (Request.ClientTokenGaps): its mean, its
	// percentiles and the number of gaps behind them.
	clientITLMean, clientITLP50, clientITLP90, clientITLP95, clientITLP99 float64
	clientITLCount                                                        int
	// The gaps between the chunks streamed to the client (Metrics.ClientChunkGaps): their mean,
	// percentiles and count.
	clientICLMean, clientICLP50, clientICLP90, clientICLP95, clientICLP99 float64
	clientICLCount                                                        int
	// startUs and endUs bound the window the aggregates were computed over (0, 0 when it
	// is empty).
	startUs, endUs int64
	fromStart      bool
}

// Measured returns the measured-window aggregates, keyed as the file once was.
func (m *Metrics) Measured() MeasuredMetrics {
	out, _ := m.buildMeasured()
	return out
}

// MeasuredSummary is the measured-window aggregates of MeasuredMetrics together with the
// latency families MetricsOutput already had keys for (ttft_*, e2e_*), over the same
// window, and the window's bounds in ticks. It is what the Result document's metrics are
// read from (#1871).
type MeasuredSummary struct {
	MeasuredMetrics
	TTFTMeanMs, TTFTP90Ms, TTFTP95Ms, TTFTP99Ms float64
	E2EMeanMs, E2EP90Ms, E2EP95Ms, E2EP99Ms     float64
	// CacheHitRate is the measured requests' prompt-lookup hit rate.
	CacheHitRate float64
	// StepIntervalP50Ms and StepIntervalP95Ms complete MeasuredMetrics' step-interval
	// percentiles.
	StepIntervalP50Ms, StepIntervalP95Ms float64
	// RequestITLP95Ms completes MeasuredMetrics' per-request ITL (time per output token)
	// percentiles.
	RequestITLP95Ms float64
	// RequestITLCount is the number of requests behind request_itl_* (output of two or more
	// tokens), and PerUserCount those behind output_tok_per_user_mean (a positive ITL).
	RequestITLCount, PerUserCount int
	// StepIntervalCount is the number of step intervals behind the step-interval figures.
	StepIntervalCount int
	// The client-observed inter-token latency (the registry's itl): one gap between each two
	// consecutive output tokens of a measured request completing in the window, tokens of one
	// chunk sharing its arrival, and the number of gaps.
	ClientITLMeanMs, ClientITLP50Ms, ClientITLP90Ms, ClientITLP95Ms, ClientITLP99Ms float64
	ClientITLCount                                                                  int
	// The client-observed inter-chunk latency (the registry's icl, vllm bench serve's ITL): one
	// gap before each chunk after the first streamed to a measured request completing in the
	// window, however many tokens the chunk carries, and the number of gaps.
	ClientICLMeanMs, ClientICLP50Ms, ClientICLP90Ms, ClientICLP95Ms, ClientICLP99Ms float64
	ClientICLCount                                                                  int
	// WindowStartUs and WindowEndUs bound the window; both 0 when it is empty.
	WindowStartUs, WindowEndUs int64
	// WindowCompletedFromStart: the window's start excludes the requests that completed before it
	// (MeasuredWindow.CompletedFromStart).
	WindowCompletedFromStart bool
}

// Summary returns the measured-window aggregates and latencies of m.
func (m *Metrics) Summary() MeasuredSummary {
	out, lat := m.buildMeasured()
	return summaryOf(out, lat)
}

// SummaryOver returns the measured-window aggregates of the requests include selects,
// over the fixed window [startUs, endUs]: a split of a run (by model, tenant or adapter)
// computed with the definitions of the whole, over the whole's window. Only the
// per-request families are meaningful in a split; the step, cache and in-flight figures
// are the whole's and are left zero.
func (m *Metrics) SummaryOver(include func(RequestMetrics) bool, startUs, endUs int64) MeasuredSummary {
	return m.SummaryOverWindow(include, MeasuredWindow{StartUs: startUs, EndUs: endUs})
}

// SummaryOverWindow is SummaryOver over a window that also says whether its start excludes a
// warm-up (MeasuredWindow.CompletedFromStart).
func (m *Metrics) SummaryOverWindow(include func(RequestMetrics) bool, w MeasuredWindow) MeasuredSummary {
	sub := &Metrics{
		Requests:               make(map[string]RequestMetrics),
		RequestTTFTs:           m.RequestTTFTs,
		RequestE2Es:            m.RequestE2Es,
		RequestCompletionTimes: m.RequestCompletionTimes,
		MeasuredWindow:         &w,
	}
	for id, rm := range m.Requests {
		if include(rm) {
			sub.Requests[id] = rm
		}
	}
	out, lat := sub.buildMeasured()
	return summaryOf(out, lat)
}

// ClientITL is the client-observed inter-token latency over a set of requests: its mean,
// percentiles and the number of gaps behind them, in ms.
type ClientITL struct {
	MeanMs, P50Ms, P90Ms, P95Ms, P99Ms float64
	Count                              int
}

// ClientITLOver returns the client-observed inter-token latency (the registry's itl) of the
// measured requests of m that completed by endUs (every one when endUs is not positive), as buildMeasured states it for the
// whole: the gaps m's own engine streamed, so for an engine instance of a disaggregated pool the
// gaps of the requests it decoded. A request of one token has no gap and contributes none.
func (m *Metrics) ClientITLOver(endUs int64) ClientITL {
	return m.ClientITLOverWindow(MeasuredWindow{EndUs: endUs})
}

// ClientITLOverWindow is ClientITLOver over a window that may also exclude a warm-up
// (MeasuredWindow.CompletedFromStart).
func (m *Metrics) ClientITLOverWindow(w MeasuredWindow) ClientITL {
	inWindow := func(completionUs int64) bool {
		return (w.EndUs <= 0 || completionUs <= w.EndUs) && !w.beforeStart(completionUs)
	}
	gaps := measuredOwned(m.ClientGaps, m.StepOwners, func(o StepOwner) int { return o.ClientGaps }, inWindow)
	return ClientITL{
		MeanMs: CalculateMean(gaps), P50Ms: CalculatePercentile(gaps, 50), P90Ms: CalculatePercentile(gaps, 90),
		P95Ms: CalculatePercentile(gaps, 95), P99Ms: CalculatePercentile(gaps, 99), Count: len(gaps),
	}
}

func summaryOf(out MeasuredMetrics, lat measuredLatencies) MeasuredSummary {
	return MeasuredSummary{
		MeasuredMetrics: out,
		TTFTMeanMs:      lat.ttftMean, TTFTP90Ms: lat.ttftP90, TTFTP95Ms: lat.ttftP95, TTFTP99Ms: lat.ttftP99,
		E2EMeanMs: lat.e2eMean, E2EP90Ms: lat.e2eP90, E2EP95Ms: lat.e2eP95, E2EP99Ms: lat.e2eP99,
		CacheHitRate:      lat.cacheHitRate,
		StepIntervalP50Ms: lat.stepP50, StepIntervalP95Ms: lat.stepP95,
		RequestITLP95Ms: lat.requestITLP95,
		RequestITLCount: lat.itlCount, PerUserCount: lat.perUserCount, StepIntervalCount: lat.stepCount,
		ClientITLMeanMs: lat.clientITLMean, ClientITLP50Ms: lat.clientITLP50, ClientITLP90Ms: lat.clientITLP90,
		ClientITLP95Ms: lat.clientITLP95, ClientITLP99Ms: lat.clientITLP99, ClientITLCount: lat.clientITLCount,
		ClientICLMeanMs: lat.clientICLMean, ClientICLP50Ms: lat.clientICLP50, ClientICLP90Ms: lat.clientICLP90,
		ClientICLP95Ms: lat.clientICLP95, ClientICLP99Ms: lat.clientICLP99, ClientICLCount: lat.clientICLCount,
		WindowStartUs: lat.startUs, WindowEndUs: lat.endUs, WindowCompletedFromStart: lat.fromStart,
	}
}

// ClientLatencyTicks is a request's latency as the benchmark client measures it: the engine's E2E
// without the completion overhead, which follows the last content chunk (aiperf
// metrics/types/request_latency_metric.py:38-49). The measured-window aggregate and the Result's
// per-request rows both state E2E through this, so a mean of the rows is the aggregate.
func (rm RequestMetrics) ClientLatencyTicks(e2eTicks float64) float64 {
	return e2eTicks - float64(rm.completionOverheadTicks)
}

// TimePerOutputTokenTicks is a request's time per output token, (latency - TTFT) / (OSL - 1)
// with latency as ClientLatencyTicks states it (aiperf inter_token_latency_metric.py:48-55),
// and ok false for a request with fewer than two output tokens, which has none. The aggregate
// and the Result's rows state it through this one function, for a disaggregated request as for a
// colocated one: it is a property of the request's whole latency, not of its decode leg.
func (rm RequestMetrics) TimePerOutputTokenTicks(ttftTicks, e2eTicks float64) (float64, bool) {
	if rm.OutputTokens < 2 {
		return 0, false
	}
	return (rm.ClientLatencyTicks(e2eTicks) - ttftTicks) / float64(rm.OutputTokens-1), true
}

// buildMeasured computes the measured-window aggregates from m.
func (m *Metrics) buildMeasured() (MeasuredMetrics, measuredLatencies) {
	out := MeasuredMetrics{PercentileMethod: PercentileMethodNumpyLinear}
	var lat measuredLatencies

	var startUs, endUs int64 = math.MaxInt64, 0
	if w := m.MeasuredWindow; w != nil {
		startUs = w.StartUs
		endUs = w.EndUs
	}
	out.MeasuredWindowSource = WindowSourceDerived
	if m.MeasuredWindow != nil {
		out.MeasuredWindowSource = WindowSourceExplicit
	}
	inWindow := func(completionUs int64) bool {
		return m.MeasuredWindow == nil || (m.MeasuredWindow.EndUs <= 0 || completionUs <= m.MeasuredWindow.EndUs) &&
			!m.MeasuredWindow.beforeStart(completionUs)
	}

	// perUser is summed in sorted order below, as every other mean is, so the aggregate is a
	// function of the request set and not of the IDs it is iterated in (INV-13).
	var ttfts, e2es, itls, gateway, perUser []float64
	var outputTokens, inputTokens int64
	for _, id := range sortedRequestIDs(m.Requests) {
		rm := m.Requests[id]
		if !rm.Phase.Measured() {
			continue
		}
		e2e := m.RequestE2Es[id]
		// The instant the client has the response: its last content chunk, before the completion
		// overhead (ClientLatencyTicks). The window runs over client instants, as the rows state them.
		completionUs := int64(m.RequestCompletionTimes[id]) - rm.completionOverheadTicks
		if rm.failed && e2e <= 0 {
			continue // already counted as a timeout or a drop
		}
		if e2e > 0 && m.MeasuredWindow.beforeStart(completionUs) {
			continue // completed in the warm-up: outside the window, and not cancelled
		}
		if e2e <= 0 || !inWindow(completionUs) {
			out.CancelledRequests++ // in flight when the window closed, or completed after it
			continue
		}
		out.MeasuredCompletedRequests++
		ttft := m.RequestTTFTs[id]
		// aiperf's request latency ends at the last content chunk
		// (metrics/types/request_latency_metric.py:38-49). vLLM queues the final
		// token's RequestOutput (vllm/v1/engine/output_processor.py:901@3b3ffc97) before it frees
		// the request and records its finished stats (:915, :923), and the chat stream yields that
		// token's chunk with finish_reason (vllm/entrypoints/openai/chat_completion/serving.py:818,
		// 869@3b3ffc97) before the usage chunk and [DONE] (:932, :509). The completion overhead E2E carries
		// (the kernel's host_completion: finish bookkeeping, serialization, teardown) follows
		// the last chunk, so it is left out.
		latency := rm.ClientLatencyTicks(e2e)
		ttfts = append(ttfts, ttft)
		e2es = append(e2es, latency)
		gateway = append(gateway, rm.GatewayQueueDelay*1e3) // ms -> ticks, as the helpers expect
		outputTokens += int64(rm.OutputTokens)
		inputTokens += int64(rm.NumPrefillTokens)
		if m.MeasuredWindow == nil {
			startUs = min(startUs, completionUs-int64(rm.ClientLatencyTicks(e2e)))
		}
		if m.MeasuredWindow == nil || m.MeasuredWindow.EndUs <= 0 {
			endUs = max(endUs, completionUs)
		}
		// aiperf inter_token_latency_metric.py:48-55: (latency - TTFT) / (OSL - 1), OSL >= 2.
		if itl, ok := rm.TimePerOutputTokenTicks(ttft, e2e); ok {
			itls = append(itls, itl)
			// aiperf output_token_throughput_metrics.py:74-77 raises NoMetricValue for ITL == 0,
			// so such a record has no per-user value: it leaves the sum and the count.
			if itl > 0 {
				perUser = append(perUser, 1e6/itl)
			}
		}
	}
	out.CancelledRequests += m.MeasuredPipelineCancellations
	out.ContextOverflowRequests = m.MeasuredContextOverflows
	out.FailedRequests = m.MeasuredFailures

	sort.Float64s(ttfts)
	sort.Float64s(e2es)
	sort.Float64s(itls)
	sort.Float64s(gateway)
	lat.ttftMean = CalculateMean(ttfts)
	out.TTFTP50Ms = CalculatePercentile(ttfts, 50)
	lat.ttftP90 = CalculatePercentile(ttfts, 90)
	lat.ttftP95 = CalculatePercentile(ttfts, 95)
	lat.ttftP99 = CalculatePercentile(ttfts, 99)
	lat.e2eMean = CalculateMean(e2es)
	out.E2EP50Ms = CalculatePercentile(e2es, 50)
	lat.e2eP90 = CalculatePercentile(e2es, 90)
	lat.e2eP95 = CalculatePercentile(e2es, 95)
	lat.e2eP99 = CalculatePercentile(e2es, 99)

	out.RequestITLMeanMs = CalculateMean(itls)
	out.RequestITLP50Ms = CalculatePercentile(itls, 50)
	out.RequestITLP90Ms = CalculatePercentile(itls, 90)
	lat.requestITLP95 = CalculatePercentile(itls, 95)
	out.RequestITLP99Ms = CalculatePercentile(itls, 99)
	out.InteractivityP50 = reciprocalPerSecond(out.RequestITLP50Ms)
	out.InteractivityP90 = reciprocalPerSecond(out.RequestITLP90Ms)
	if len(perUser) > 0 {
		sort.Float64s(perUser)
		var sum float64
		for _, v := range perUser {
			sum += v
		}
		out.OutputTokPerUserMean = sum / float64(len(perUser))
	}
	lat.itlCount, lat.perUserCount = len(itls), len(perUser)

	steps := measuredStepIntervals(m.AllITLs, m.StepOwners, inWindow)
	out.StepIntervalMeanMs = CalculateMean(steps)
	out.StepIntervalP90Ms = CalculatePercentile(steps, 90)
	out.StepIntervalP99Ms = CalculatePercentile(steps, 99)
	lat.stepCount = len(steps)
	client := measuredOwned(m.ClientGaps, m.StepOwners, func(o StepOwner) int { return o.ClientGaps }, inWindow)
	lat.clientITLMean = CalculateMean(client)
	lat.clientITLP50 = CalculatePercentile(client, 50)
	lat.clientITLP90 = CalculatePercentile(client, 90)
	lat.clientITLP95 = CalculatePercentile(client, 95)
	lat.clientITLP99 = CalculatePercentile(client, 99)
	lat.clientITLCount = len(client)
	chunks := measuredOwned(m.ClientChunkGaps, m.StepOwners, func(o StepOwner) int { return o.ClientChunkGaps }, inWindow)
	lat.clientICLMean = CalculateMean(chunks)
	lat.clientICLP50 = CalculatePercentile(chunks, 50)
	lat.clientICLP90 = CalculatePercentile(chunks, 90)
	lat.clientICLP95 = CalculatePercentile(chunks, 95)
	lat.clientICLP99 = CalculatePercentile(chunks, 99)
	lat.clientICLCount = len(chunks)
	lat.stepP50 = CalculatePercentile(steps, 50)
	lat.stepP95 = CalculatePercentile(steps, 95)

	out.GatewayQueueDelayMeanMs = CalculateMean(gateway)
	out.GatewayQueueDelayP90Ms = CalculatePercentile(gateway, 90)

	if endUs > startUs {
		lat.startUs, lat.endUs = startUs, endUs
		lat.fromStart = m.MeasuredWindow != nil && m.MeasuredWindow.CompletedFromStart
		out.MeasuredWindowS = float64(endUs-startUs) / 1e6
		out.OutputThroughputTokS = float64(outputTokens) / out.MeasuredWindowS
		out.InputThroughputTokS = float64(inputTokens) / out.MeasuredWindowS
		out.InFlightRequestsMean, out.InFlightRequestsMax = inFlightOver(m.InFlightSamples, startUs, endUs)
	}

	if q := m.MeasuredPrefixCacheQueryTokens; q > 0 {
		hits := m.MeasuredCacheHits
		lat.cacheHitRate = float64(hits.Device) / float64(q)
		out.CPUTierHitRate = float64(hits.Host) / float64(q)
		out.DiskTierHitRate = float64(hits.Disk) / float64(q)
		out.P2PTierHitRate = float64(hits.P2P) / float64(q)
		out.ExternalUnspecifiedTierHitRate = float64(hits.ExternalUnspecified) / float64(q)
	}
	out.KVCapacityTokensPerReplica = m.KVCapacityTokensPerReplica
	return out, lat
}

// reciprocalPerSecond is 1000 / ms, the rate of one event every ms milliseconds, or 0 for a
// non-positive interval.
func reciprocalPerSecond(ms float64) float64 {
	if ms <= 0 {
		return 0
	}
	return 1000 / ms
}

// measuredStepIntervals returns, sorted, the AllITLs entries of the measured requests whose
// completion is in the window, walking all in step with its owners.
func measuredStepIntervals(all IntSeries, owners []StepOwner, inWindow func(int64) bool) []int64 {
	return measuredOwned(all, owners, func(o StepOwner) int { return o.Steps }, inWindow)
}

// measuredOwned is measuredStepIntervals for a series that StepOwners attributes by count:
// Metrics.ClientGaps (count ClientGaps) or Metrics.ClientChunkGaps (count ClientChunkGaps). It
// returns, sorted, the entries of the measured requests whose completion is in the window.
func measuredOwned(all IntSeries, owners []StepOwner, count func(StepOwner) int, inWindow func(int64) bool) []int64 {
	var out []int64
	total := 0
	for _, o := range owners {
		if o.Phase.Measured() && inWindow(o.CompletionUs) {
			total += count(o)
		}
	}
	if total > 0 {
		out = make([]int64, 0, total)
	}
	cur := seriesCursor{s: all}
	for _, o := range owners {
		n := count(o)
		if o.Phase.Measured() && inWindow(o.CompletionUs) {
			cur.take(n, func(piece []int64) { out = append(out, piece...) })
		} else {
			cur.take(n, nil)
		}
	}
	sortInt64s(out)
	return out
}

// sortInt64s sorts v ascending. The latency series it sorts are whole microseconds, usually over a narrow
// range, so a counting sort does it in two passes; a wide range of non-negative values takes a radix
// sort, and anything else the comparison sort.
// Either way the result is the same sorted slice.
func sortInt64s(v []int64) {
	if len(v) < 4096 {
		slices.Sort(v)
		return
	}
	lo, hi := v[0], v[0]
	for _, x := range v {
		lo, hi = min(lo, x), max(hi, x)
	}
	if lo < 0 {
		// A negative value (no latency series has one) may make hi-lo overflow; compare.
		slices.Sort(v)
		return
	}
	if hi-lo >= 1<<20 {
		radixSortNonNegative(v, hi)
		return
	}
	counts := make([]int32, hi-lo+1)
	for _, x := range v {
		counts[x-lo]++
	}
	i := 0
	for k, c := range counts {
		for ; c > 0; c-- {
			v[i] = lo + int64(k)
			i++
		}
	}
}

// inFlightOver returns the time-weighted mean and the maximum of the in-flight step
// function over [startUs, endUs).
func inFlightOver(samples []InFlightSample, startUs, endUs int64) (float64, int) {
	var area float64
	peak := 0
	current := 0
	at := startUs
	for _, s := range samples {
		if s.AtUs <= startUs {
			current = s.Count
			continue
		}
		if s.AtUs >= endUs {
			break
		}
		area += float64(float64(current) * float64(s.AtUs-at))
		peak = max(peak, current)
		current, at = s.Count, s.AtUs
	}
	area += float64(float64(current) * float64(endUs-at))
	peak = max(peak, current)
	return area / float64(endUs-startUs), peak
}

// radixSortNonNegative sorts v, whose entries are in [0, hi], by 11-bit digits, least significant first.
func radixSortNonNegative(v []int64, hi int64) {
	const bits = 11
	tmp := make([]int64, len(v))
	src, dst := v, tmp
	for shift := uint(0); hi>>shift > 0; shift += bits {
		var count [1 << bits]int
		for _, x := range src {
			count[(x>>shift)&(1<<bits-1)]++
		}
		sum := 0
		for i, c := range count {
			count[i], sum = sum, sum+c
		}
		for _, x := range src {
			d := (x >> shift) & (1<<bits - 1)
			dst[count[d]] = x
			count[d]++
		}
		src, dst = dst, src
	}
	if &src[0] != &v[0] {
		copy(v, src)
	}
}
