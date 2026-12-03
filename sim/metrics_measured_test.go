package sim

import (
	"fmt"
	"math"
	"sort"
	"testing"
)

// measuredFixture is a hand-computed request set (ticks are microseconds). Measured:
//
//	r1: arrival 0.0 s, TTFT 100 ms, E2E 1100 ms, OSL 11 -> ITL (1100-100)/10 = 100 ms
//	r2: arrival 0.5 s, TTFT 200 ms, E2E 1200 ms, OSL 21 -> ITL (1200-200)/20 =  50 ms
//	r3: arrival 1.0 s, TTFT 300 ms, E2E  300 ms, OSL  1 -> no ITL (OSL < 2)
//	r4: arrival 2.0 s, TTFT 400 ms, E2E 2400 ms, OSL  5 -> ITL (2400-400)/4  = 500 ms
//	c1: in flight at the end (no E2E)                   -> cancelled
//
// and one warm-up request, w1, that would move every figure if it counted.
func measuredFixture() *Metrics {
	m := NewMetrics()
	add := func(id string, phase Phase, arrival, ttft, e2e int64, osl int, gatewayMs float64) {
		m.Requests[id] = RequestMetrics{ID: id, ArrivedAt: float64(arrival) / 1e6, Phase: phase,
			OutputTokens: osl, GatewayQueueDelay: gatewayMs}
		m.RequestTTFTs[id] = float64(ttft)
		if e2e > 0 {
			m.RequestE2Es[id] = float64(e2e)
			m.RequestCompletionTimes[id] = float64(arrival + e2e)
			m.CompletedRequests++
			m.TotalOutputTokens += osl
		}
	}
	add("r1", PhaseProfile, 0, 100_000, 1_100_000, 11, 2)
	add("r2", PhaseProfile, 500_000, 200_000, 1_200_000, 21, 4)
	add("r3", PhaseGrace, 1_000_000, 300_000, 300_000, 1, 0)
	add("r4", PhaseUnset, 2_000_000, 400_000, 2_400_000, 5, 0)
	add("c1", PhaseProfile, 3_000_000, 50_000, 0, 0, 0)
	add("w1", PhaseWarmup, 0, 10, 5_000_000, 100, 9)
	m.AllITLs = SeriesOf(10_000, 20_000, 30_000, 20_000, 40_000)
	m.StepOwners = []StepOwner{
		{CompletionUs: 1_100_000, Steps: 1, Phase: PhaseProfile}, // r1
		{CompletionUs: 1_700_000, Steps: 1, Phase: PhaseProfile}, // r2
		{CompletionUs: 4_400_000, Steps: 1, Phase: PhaseUnset},   // r4
		{CompletionUs: 5_000_000, Steps: 2, Phase: PhaseWarmup},  // w1
	}
	m.MeasuredContextOverflows, m.MeasuredFailures = 2, 1
	m.MeasuredPrefixCacheQueryTokens, m.MeasuredPrefixCacheHitTokens, m.MeasuredCPUTierHitTokens = 1000, 600, 250
	m.PrefixCacheQueryTokens, m.PrefixCacheHitTokens, m.CPUTierHitTokens = 2000, 1500, 250 // warm-up hits too
	m.CacheHitRate = m.PromptCacheHitRate()
	m.KVCapacityTokensPerReplica = 12345
	m.InFlightSamples = []InFlightSample{{0, 1}, {1_000_000, 3}, {2_000_000, 2}, {5_000_000, 0}}
	return m
}

func near(t *testing.T, name string, got, want float64) {
	t.Helper()
	if math.Abs(got-want) > 1e-9*math.Max(1, math.Abs(want)) {
		t.Errorf("%s = %.12g, want %.12g", name, got, want)
	}
}

// Every aiperf definition, pinned against the hand-computed fixture: TTFT, request latency,
// per-request ITL over OSL >= 2 (inter_token_latency_metric.py:48-55), interactivity as the
// reciprocal of the ITL percentile, per-user throughput as the mean of reciprocals
// (output_token_throughput_metrics.py:64-78), and output throughput over the window from the
// first measured send to the last measured completion (benchmark_duration_metric.py:38-46).
// The warm-up request is excluded from all of them.
func TestBuildMeasured_PinsTheAiperfDefinitions(t *testing.T) {
	out, lat := measuredFixture().buildMeasured()

	near(t, "ttft mean", lat.ttftMean, 250)
	near(t, "ttft_p50", out.TTFTP50Ms, 250)
	near(t, "ttft p90", lat.ttftP90, 370) // rank 2.7 over [100 200 300 400]
	near(t, "e2e mean", lat.e2eMean, 1250)
	near(t, "e2e_p50", out.E2EP50Ms, 1150) // [300 1100 1200 2400]
	near(t, "e2e p90", lat.e2eP90, 2040)

	near(t, "request_itl_mean", out.RequestITLMeanMs, (100+50+500)/3.0)
	near(t, "request_itl_p50", out.RequestITLP50Ms, 100) // [50 100 500]
	near(t, "request_itl_p90", out.RequestITLP90Ms, 420) // rank 1.8
	near(t, "request_itl_p99", out.RequestITLP99Ms, 492) // rank 1.98
	near(t, "interactivity_p50", out.InteractivityP50, 10)
	near(t, "interactivity_p90", out.InteractivityP90, 1000/420.0)
	near(t, "output_tok_per_user_mean", out.OutputTokPerUserMean, (10+20+2)/3.0)

	near(t, "measured_window_s", out.MeasuredWindowS, 4.4)
	near(t, "output_throughput_tok_s", out.OutputThroughputTokS, (11+21+1+5)/4.4)

	if out.MeasuredCompletedRequests != 4 || out.CancelledRequests != 1 ||
		out.ContextOverflowRequests != 2 || out.FailedRequests != 1 {
		t.Errorf("counts: completed %d cancelled %d context_overflow %d failed %d, want 4 1 2 1",
			out.MeasuredCompletedRequests, out.CancelledRequests, out.ContextOverflowRequests, out.FailedRequests)
	}

	near(t, "step_interval_mean", out.StepIntervalMeanMs, 20) // [10 20 30] ms once w1's steps go
	near(t, "step_interval_p90", out.StepIntervalP90Ms, 28)
	near(t, "gateway_queue_delay_mean", out.GatewayQueueDelayMeanMs, 1.5) // [0 0 2 4]
	near(t, "gateway_queue_delay_p90", out.GatewayQueueDelayP90Ms, 3.4)
	near(t, "in_flight_requests_mean", out.InFlightRequestsMean, (1*1.0+3*1.0+2*2.4)/4.4)
	if out.InFlightRequestsMax != 3 {
		t.Errorf("in_flight_requests_max = %d, want 3", out.InFlightRequestsMax)
	}
	near(t, "cpu_tier_hit_rate", out.CPUTierHitRate, 0.25)
	near(t, "measured cache_hit_rate", lat.cacheHitRate, 0.6) // the warm-up's lookups excluded
	if out.MeasuredWindowSource != "derived" {
		t.Errorf("measured_window_source = %q, want derived", out.MeasuredWindowSource)
	}
	if out.KVCapacityTokensPerReplica != 12345 || out.PercentileMethod != "numpy_linear" {
		t.Errorf("kv capacity %d, percentile method %q", out.KVCapacityTokensPerReplica, out.PercentileMethod)
	}
}

// A window that makes its start a membership bound (a closed-loop run's warm-up) leaves out the
// requests that completed before it. They are not measured, and they are not cancelled either:
// they finished. A request that started before the start and completed after it stays.
func TestBuildMeasured_ACompletedFromStartWindowLeavesOutTheWarmUp(t *testing.T) {
	m := measuredFixture() // completions: r1 1.1 s, r3 1.3 s, r2 1.7 s, r4 4.4 s; c1 never completes
	m.MeasuredWindow = &MeasuredWindow{StartUs: 1_500_000, EndUs: 5_000_000, CompletedFromStart: true}
	out, lat := m.buildMeasured()

	if out.MeasuredCompletedRequests != 2 || out.CancelledRequests != 1 {
		t.Errorf("completed %d cancelled %d, want r2 r4 completed and only c1 cancelled",
			out.MeasuredCompletedRequests, out.CancelledRequests)
	}
	near(t, "measured_window_s", out.MeasuredWindowS, 3.5)
	near(t, "output_throughput_tok_s", out.OutputThroughputTokS, (21+5)/3.5)
	near(t, "e2e mean", lat.e2eMean, (1200+2400)/2.0)
	near(t, "ttft mean", lat.ttftMean, (200+400)/2.0)
	near(t, "request_itl_p50", out.RequestITLP50Ms, 275)      // [50 500]
	near(t, "step_interval_mean", out.StepIntervalMeanMs, 25) // r1's step completed in the warm-up
	// The same window without the flag bounds the throughput's denominator only: the warm-up
	// requests are measured, as a replay's window has always treated its start.
	m.MeasuredWindow = &MeasuredWindow{StartUs: 1_500_000, EndUs: 5_000_000}
	if got, _ := m.buildMeasured(); got.MeasuredCompletedRequests != 4 {
		t.Errorf("without CompletedFromStart: completed %d, want 4", got.MeasuredCompletedRequests)
	}
}

// An explicit window (a replay's profiling phase) fixes the throughput denominator, and a
// completion after its end was cancelled in the measured run: it leaves every latency
// aggregate and joins cancelled_requests.
func TestBuildMeasured_AnExplicitWindowBoundsTheMeasuredSet(t *testing.T) {
	m := measuredFixture()
	m.MeasuredWindow = &MeasuredWindow{StartUs: 500_000, EndUs: 2_000_000}
	out, lat := m.buildMeasured()

	if out.MeasuredCompletedRequests != 3 || out.CancelledRequests != 2 {
		t.Errorf("completed %d cancelled %d, want r1 r2 r3 completed and c1 r4 cancelled",
			out.MeasuredCompletedRequests, out.CancelledRequests)
	}
	near(t, "measured_window_s", out.MeasuredWindowS, 1.5)
	near(t, "output_throughput_tok_s", out.OutputThroughputTokS, (11+21+1)/1.5)
	near(t, "e2e mean", lat.e2eMean, (1100+1200+300)/3.0)
	near(t, "request_itl_p50", out.RequestITLP50Ms, 75)       // [50 100]
	near(t, "step_interval_mean", out.StepIntervalMeanMs, 15) // r4's step completed after the end
	if out.MeasuredWindowSource != "explicit" {
		t.Errorf("measured_window_source = %q, want explicit", out.MeasuredWindowSource)
	}
	near(t, "in_flight_requests_mean", out.InFlightRequestsMean, (1*0.5+3*1.0)/1.5)
	if out.InFlightRequestsMax != 3 {
		t.Errorf("in_flight_requests_max = %d, want 3", out.InFlightRequestsMax)
	}
}

// With no phase on any request and no window, the measured set is every completed request,
// so step_interval_* is the legacy itl_* series and e2e_* matches stdout's.
func TestBuildMeasured_WithNoPhaseEveryCompletedRequestIsMeasured(t *testing.T) {
	m := measuredFixture()
	delete(m.Requests, "w1")
	delete(m.RequestE2Es, "w1")
	delete(m.RequestTTFTs, "w1")
	m.CompletedRequests--
	m.AllITLs = SeriesOf(m.AllITLs.Flatten()[:3]...)
	m.StepOwners = m.StepOwners[:3]
	legacy := m.BuildOutput("cluster")
	out, lat := m.buildMeasured()
	near(t, "step_interval_mean vs itl_mean", out.StepIntervalMeanMs, legacy.ITLMeanMs)
	near(t, "step_interval_p90 vs itl_p90", out.StepIntervalP90Ms, legacy.ITLP90Ms)
	near(t, "e2e mean vs legacy", lat.e2eMean, legacy.E2EMeanMs)
	near(t, "e2e p99 vs legacy", lat.e2eP99, legacy.E2EP99Ms)
	// TTFT equals the legacy figure only once the legacy population is the same: legacy TTFT
	// also counts a request that emitted a first token and did not complete (c1).
	near(t, "ttft p90 vs legacy without c1", ttftP90Without(m, "c1"), lat.ttftP90)
	if legacy.TTFTP90Ms == lat.ttftP90 {
		t.Error("c1's first token must move the legacy TTFT, or the population note is untested")
	}
}

// CalculatePercentile is numpy's "linear" method, the one aiperf uses
// (metrics/metric_dicts.py:78-82). The vector and the expected values were generated with
//
//	uv run --no-project --with numpy python -c 'import numpy as np;
//	  v = np.round(np.random.default_rng(1938).lognormal(3, 0.8, 23), 3);
//	  print([np.percentile(v, q, method="linear") for q in (1, 5, 25, 50, 90, 95, 99)])'
func TestCalculatePercentile_MatchesNumpyLinear(t *testing.T) {
	ms := []float64{31.257, 44.11, 21.93, 28.351, 12.507, 52.705, 12.429, 16.204, 13.701, 7.19,
		13.307, 24.972, 23.711, 42.995, 10.085, 10.526, 11.312, 2.788, 19.822, 20.178, 42.741,
		9.007, 11.114}
	ticks := make([]float64, len(ms))
	for i, v := range ms {
		ticks[i] = v * 1000
	}
	sort.Float64s(ticks)
	for _, c := range []struct{ q, want float64 }{
		{1, 3.75644}, {5, 7.371700000000001}, {25, 11.213000000000001}, {50, 16.204},
		{90, 42.944199999999995}, {95, 43.9985}, {99, 50.81410000000001},
	} {
		near(t, fmt.Sprintf("p%g", c.q), CalculatePercentile(ticks, c.q), c.want)
	}
	near(t, "mean", CalculateMean(ticks), 20.997478260869563)
}

// The measured aggregates are the measured window's: the warm-up request moves the whole-run
// TTFT mean but not the measured one, and completed_requests stays the run-wide count INV-1
// conserves.
func TestMeasured_AggregatesAreTheMeasuredWindows(t *testing.T) {
	m := measuredFixture()
	output := m.BuildOutput("cluster")
	measured := m.Measured()
	sum := m.Summary()
	near(t, "measured ttft_mean_ms", sum.TTFTMeanMs, 250)
	if output.TTFTMeanMs == 250 {
		t.Fatal("the fixture's warm-up request must move the whole-run TTFT mean, or this test is vacuous")
	}
	near(t, "request_itl_p90_ms", measured.RequestITLP90Ms, 420)
	if output.CompletedRequests != m.CompletedRequests {
		t.Errorf("completed_requests = %d, want the run-wide %d", output.CompletedRequests, m.CompletedRequests)
	}
	if measured.MeasuredCompletedRequests != 4 {
		t.Errorf("measured_completed_requests = %d, want 4", measured.MeasuredCompletedRequests)
	}
}

// ttftP90Without is the legacy TTFT p90 with one request's entry removed.
func ttftP90Without(m *Metrics, id string) float64 {
	c := *m
	c.RequestTTFTs = map[string]float64{}
	for k, v := range m.RequestTTFTs {
		if k != id {
			c.RequestTTFTs[k] = v
		}
	}
	c.CompletedRequests = len(m.RequestE2Es)
	return c.BuildOutput("cluster").TTFTP90Ms
}

// Window bounds are inclusive: a completion exactly at EndUs is in the window, one tick later
// is not.
func TestBuildMeasured_TheWindowEndIsInclusive(t *testing.T) {
	for _, c := range []struct {
		end       int64
		completed int
	}{{4_400_000, 4}, {4_399_999, 3}} {
		m := measuredFixture()
		m.MeasuredWindow = &MeasuredWindow{StartUs: 0, EndUs: c.end}
		if got := m.Measured().MeasuredCompletedRequests; got != c.completed {
			t.Errorf("EndUs %d: %d completed, want %d (r4 completes at 4400000)", c.end, got, c.completed)
		}
	}
}

// aiperf's per-user throughput has no value for a record whose ITL is zero
// (output_token_throughput_metrics.py:74-77), so such a request leaves both the sum and the
// count: the mean over the others is unchanged.
func TestBuildMeasured_PerUserMeanSkipsZeroITLRecords(t *testing.T) {
	m := measuredFixture()
	m.Requests["z"] = RequestMetrics{ID: "z", Phase: PhaseProfile, OutputTokens: 4}
	m.RequestTTFTs["z"], m.RequestE2Es["z"], m.RequestCompletionTimes["z"] = 200_000, 200_000, 3_000_000
	near(t, "output_tok_per_user_mean", m.Measured().OutputTokPerUserMean, (10+20+2)/3.0)
}

// A timed-out measured request is a failed record (aiperf counts a timeout as an error), not a
// cancelled one, and is counted once.
func TestBuildMeasured_ATimeoutIsAFailureNotACancellation(t *testing.T) {
	m := measuredFixture()
	m.RecordTimeout(&Request{ID: "c1", Phase: PhaseProfile})
	out := m.Measured()
	if out.CancelledRequests != 0 || out.FailedRequests != 2 {
		t.Errorf("cancelled %d failed %d, want 0 and 2 (c1 timed out)", out.CancelledRequests, out.FailedRequests)
	}
}

// Interactivity is 1 / P90 of the per-request time per output token (design v6.0.0 §15.1, DEV-8): the population is the measured window's
// completed requests with at least two output tokens, the quantile is linear interpolation between order statistics, and it is taken in
// seconds per output token before the reciprocal, so the value never depends on the unit a source stores time in. This test computes the
// figure independently from each request's time per output token expressed in seconds, in milliseconds and in microseconds, with the
// reciprocal after the quantile each time, and holds the figure BLIS reports to all three on random request sets. A figure that took the
// quantile in one unit and converted with a bare constant in another would differ from one of them.
func TestInteractivityP90IsTheReciprocalOfTheP90TimePerOutputTokenWhateverTheUnit(t *testing.T) {
	linear := func(sorted []float64, q float64) float64 { // numpy's default, as the registry's percentile method states it
		rank := q * float64(len(sorted)-1)
		lo := int(math.Floor(rank))
		hi := min(lo+1, len(sorted)-1)
		return sorted[lo] + (sorted[hi]-sorted[lo])*(rank-float64(lo))
	}
	for seed := 0; seed < 25; seed++ {
		state := uint64(seed)*2862933555777941757 + 3037000493
		next := func() float64 { // a small deterministic generator in [0, 1)
			state = state*6364136223846793005 + 1442695040888963407
			return float64(state>>11) / float64(1<<53)
		}
		m := NewMetrics()
		var tpotUs []float64 // per-request time per output token in microseconds, of the requests that count
		for i := 0; i < 40+seed; i++ {
			osl := 1 + int(next()*30) // one token is a request with no time per output token: it is excluded
			ttft := int64(10_000 + next()*400_000)
			decode := int64(next() * 3_000_000)
			e2e := ttft + decode
			id := fmt.Sprintf("r%03d", i)
			m.Requests[id] = RequestMetrics{ID: id, ArrivedAt: float64(i) * 0.01, Phase: PhaseProfile, OutputTokens: osl}
			m.RequestTTFTs[id] = float64(ttft)
			m.RequestE2Es[id] = float64(e2e)
			m.RequestCompletionTimes[id] = float64(int64(i)*10_000 + e2e)
			m.CompletedRequests++
			if osl >= 2 {
				tpotUs = append(tpotUs, float64(decode)/float64(osl-1))
			}
		}
		sum := m.Summary()
		if sum.RequestITLCount != len(tpotUs) {
			t.Fatalf("seed %d: %d requests behind the figure, want the %d with two or more output tokens", seed, sum.RequestITLCount, len(tpotUs))
		}
		sort.Float64s(tpotUs)
		for _, unit := range []struct {
			name      string
			perSecond float64 // units per second
		}{{"seconds", 1}, {"milliseconds", 1e3}, {"microseconds", 1e6}} {
			scaled := make([]float64, len(tpotUs))
			for i, v := range tpotUs {
				scaled[i] = v / 1e6 * unit.perSecond // the request's time per output token in this unit
			}
			p90 := linear(scaled, 0.90)
			got := unit.perSecond / p90 // tokens per second: the reciprocal after the quantile
			if math.Abs(got-sum.InteractivityP90) > 1e-9*got {
				t.Errorf("seed %d: interactivity %.12g, but 1 / P90 of the time per output token in %s is %.12g", seed, sum.InteractivityP90, unit.name, got)
			}
		}
	}
}
