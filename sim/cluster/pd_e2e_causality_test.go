package cluster

import (
	"fmt"
	cengine "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"
	"math"
	"reflect"
	"testing"

	"pgregory.net/rapid"

	sim "github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/internal/testutil"
)

// Issue #1513: the PD-disaggregated parent (client-visible) E2E under-counted
// the decode sub-request's own step advance. projectPDMetrics reported
// parent.CompletionTime − ArrivalTime, where parent.CompletionTime is stamped on
// the cluster clock at the completion-DETECTION tick and omits the decode step's
// own advance. For short outputs the reported parent E2E fell below a single
// decode step (ITL[0]) — and below the parent TTFT — violating INV-5.
//
// The correct client-visible E2E is the arrival→last-token span. The decode
// sub-request's own per-instance E2E (FirstTokenTime + Σ ITL + PostDecodeOverhead)
// already captures the execution span correctly but is measured from the decode
// SCHEDULE instant (decode sub-requests never set FirstTokenTime because they
// start at ProgressIndex == InputLen). Adding the decode scheduling delay
// (arrival→decode-schedule) reconstitutes the full arrival→completion span:
//
//	parentE2E = decodeSchedulingDelay + decodeOwnE2E
//
// This is the E2E-analog of the #1510/#1512 TTFT fix
// (TTFT = decodeSchedulingDelay + firstDecodeStep), and it guarantees INV-5 by
// construction: decodeOwnE2E ≥ ITL[0] = firstDecodeStep, so E2E ≥ TTFT.

// pdDecodeOwnE2E returns the decode sub-request's own per-instance E2E and
// scheduling delay for the given parent, read from the per-instance metric maps
// (`PerInstanceMetricsByID()`) rather than the projected parent-level aggregate.
// This checks the PROJECTION logic (that projectPDMetrics recombines the
// sub-request values into the parent E2E correctly) without re-deriving the
// production formula from the aggregate itself — that would be the refactor-
// survival trap of the pre-fix `E2E == CompletionTime − ArrivalTime` assertion.
//
// Caveat: the per-instance maps are the same accumulation path that feeds
// `c.aggregatedMetrics`, so this reconstruction cannot catch a bug in how a
// decode sub-request's own E2E is accumulated at the instance level. The
// genuinely independent laws — which validate the E2E value against a separate
// physical quantity — are `TestPDParentE2E_INV5_ShortOutputs` (E2E ≥ TTFT) and
// `TestPDParentE2E_GeqNonPDBaseline_OneToken` (PD surplus ≥ KV-transfer cost,
// with the transfer cost read from parent phase timestamps).
func pdDecodeOwnE2E(cs *ClusterSimulator, decodeSubReqID string) (e2e float64, schedDelay int64, ok bool) {
	for _, inst := range cs.PerInstanceMetricsByID() {
		if v, present := inst.RequestE2Es[decodeSubReqID]; present {
			return v, inst.RequestSchedulingDelays[decodeSubReqID], true
		}
	}
	return 0, 0, false
}

// pdWantE2E is the arrival-to-last-token span of a completed parent from its decode sub-request's
// own measurements: the decode instance measures from the decode schedule instant, so the wait
// before it is added, unless the engine stamped a first token on the sub-request, which makes the
// span arrival-relative already.
func pdWantE2E(parent *ParentRequest, decodeOwnE2E float64, decodeDelay int64) float64 {
	if parent.DecodeSubReq != nil && parent.DecodeSubReq.FirstTokenTime != 0 {
		return decodeOwnE2E
	}
	return float64(decodeDelay) + decodeOwnE2E
}

// runShortOutputPD runs a PD cluster with the given per-request output length and
// returns the aggregated metrics plus the cluster (for parent inspection).
func runShortOutputPD(t *testing.T, outTokens, numReqs int) (*sim.Metrics, *ClusterSimulator) {
	t.Helper()
	config := newTestDisaggDeploymentConfig(4, 2, 2)
	requests := make([]*sim.Request, numReqs)
	for i := 0; i < numReqs; i++ {
		requests[i] = &sim.Request{
			ID:           fmt.Sprintf("request_%d", i),
			InputTokens:  make([]sim.TokenID, 20),
			OutputTokens: make([]sim.TokenID, outTokens),
			State:        sim.StateQueued,
			ArrivalTime:  int64(i * 100),
		}
	}
	cs := newTestCluster(config, NewSliceRequestSource(requests), nil)
	mustRun(t, cs)
	return cs.AggregatedMetrics(), cs
}

// TestPDParentE2E_INV5_ShortOutputs is the regression test for issue #1513: the
// reported parent E2E must never fall below the parent TTFT (INV-5 causality),
// including for 1–3 output-token requests that previously fell inside the
// violation band.
func TestPDParentE2E_INV5_ShortOutputs(t *testing.T) {
	for _, outTokens := range []int{1, 2, 3, 5, 10} {
		outTokens := outTokens
		t.Run(fmt.Sprintf("out=%d", outTokens), func(t *testing.T) {
			m, cs := runShortOutputPD(t, outTokens, 5)
			checked := 0
			for _, parent := range cs.ParentRequests() {
				if parent.CompletionTime == 0 || parent.DecodeInstanceID == "" {
					continue
				}
				pid := parent.ID
				ttft, hasTTFT := m.RequestTTFTs[pid]
				e2e, hasE2E := m.RequestE2Es[pid]
				if !hasTTFT || !hasE2E {
					t.Fatalf("parent %s: missing TTFT (%v) or E2E (%v) for completed parent", pid, hasTTFT, hasE2E)
				}
				// INV-5: arrival→first-token ≤ arrival→last-token.
				if ttft > e2e {
					t.Errorf("parent %s: TTFT (%.1f) > E2E (%.1f) — INV-5 violated (E2E under-counts decode step)",
						pid, ttft, e2e)
				}
				checked++
			}
			if checked == 0 {
				t.Fatal("no completed parents checked — config or reproduction drifted")
			}
		})
	}
}

// TestPDParentE2E_GeqSingleDecodeStep asserts the parent E2E is at least one
// decode step (ITL[0]). The pre-fix bug reported an E2E (152) smaller than a
// single decode step (ITL[0]=300) — a physically impossible client-visible
// latency for a request that emitted at least one token.
func TestPDParentE2E_GeqSingleDecodeStep(t *testing.T) {
	skipRetiredEngine(t, "no parent completes in the fixture")
	m, cs := runShortOutputPD(t, 1, 5)
	checked := 0
	for _, parent := range cs.ParentRequests() {
		if parent.CompletionTime == 0 || parent.DecodeInstanceID == "" || parent.DecodeSubReq == nil {
			continue
		}
		if len(parent.DecodeSubReq.ITL) == 0 {
			continue
		}
		pid := parent.ID
		e2e := m.RequestE2Es[pid]
		firstStep := float64(parent.DecodeSubReq.ITL[0])
		if e2e < firstStep {
			t.Errorf("parent %s: E2E (%.1f) < one decode step ITL[0] (%.1f) — client-visible latency cannot be below a single step",
				pid, e2e, firstStep)
		}
		checked++
	}
	if checked == 0 {
		t.Fatal("no completed parents checked — config or reproduction drifted")
	}
}

// TestPDParentE2E_GeqDecodeOwnE2E asserts the parent E2E is at least the decode
// sub-request's own recorded per-instance E2E. The pre-fix bug DISCARDED the
// decode sub-request's correct own E2E (301) in favor of a
// parent.CompletionTime-based value (152) that omits the step advance. The
// parent (client-visible) span spans arrival→completion and therefore contains
// the decode sub-request's own execution span as a sub-interval.
func TestPDParentE2E_GeqDecodeOwnE2E(t *testing.T) {
	for _, outTokens := range []int{1, 2, 3, 10} {
		outTokens := outTokens
		t.Run(fmt.Sprintf("out=%d", outTokens), func(t *testing.T) {
			m, cs := runShortOutputPD(t, outTokens, 3)
			checked := 0
			for _, parent := range cs.ParentRequests() {
				if parent.CompletionTime == 0 || parent.DecodeInstanceID == "" {
					continue
				}
				decodeOwnE2E, _, ok := pdDecodeOwnE2E(cs, parent.DecodeSubReqID)
				if !ok {
					continue
				}
				pid := parent.ID
				e2e := m.RequestE2Es[pid]
				if e2e < decodeOwnE2E {
					t.Errorf("parent %s: parent E2E (%.1f) < decode sub-request own E2E (%.1f) — parent must not under-count the decode execution span",
						pid, e2e, decodeOwnE2E)
				}
				checked++
			}
			if checked == 0 {
				t.Fatal("no completed parents checked — config or reproduction drifted")
			}
		})
	}
}

// TestPDParentE2E_ReconstructsArrivalToCompletionSpan verifies the E2E value
// against the arrival→decode-schedule delay plus the decode sub-request's own
// execution E2E, both read from the per-instance metric maps (a different map
// reference than the projected parent aggregate). This checks the projection
// recombination, not the instance-level accumulation (see pdDecodeOwnE2E for the
// caveat, and the INV-5 / non-PD-baseline tests for the physically-independent
// laws). It is the E2E-analog of the #1512 TTFT reconstruction guard.
func TestPDParentE2E_ReconstructsArrivalToCompletionSpan(t *testing.T) {
	skipRetiredEngine(t, "no parent completes in the fixture")
	for _, outTokens := range []int{1, 3, 10} {
		outTokens := outTokens
		t.Run(fmt.Sprintf("out=%d", outTokens), func(t *testing.T) {
			m, cs := runShortOutputPD(t, outTokens, 3)
			checked := 0
			for _, parent := range cs.ParentRequests() {
				if parent.CompletionTime == 0 || parent.DecodeInstanceID == "" {
					continue
				}
				decodeOwnE2E, decodeDelay, ok := pdDecodeOwnE2E(cs, parent.DecodeSubReqID)
				if !ok {
					continue
				}
				pid := parent.ID
				e2e := m.RequestE2Es[pid]
				want := float64(decodeDelay) + decodeOwnE2E
				if math.Abs(e2e-want) > 1e-9 {
					t.Errorf("parent %s: E2E = %.1f, want %.1f (decodeSchedulingDelay %d + decodeOwnE2E %.1f)",
						pid, e2e, want, decodeDelay, decodeOwnE2E)
				}
				checked++
			}
			if checked == 0 {
				t.Fatal("no completed parents checked — config or reproduction drifted")
			}
		})
	}
}

// TestPDParentE2E_CompletionTimeMetricConsistency verifies that the projected
// aggregated RequestCompletionTimes metric satisfies the non-PD identity
// completion_metric == ArrivalTime + E2E. The pre-fix code left
// RequestCompletionTimes[pid] = parent.CompletionTime (cluster-clock,
// under-counted), so completion_metric − ArrivalTime disagreed with the E2E
// metric. This consistency keeps the session-duration metric
// (metrics.go: computeSessionMetrics reads RequestCompletionTimes) from
// inheriting the same under-count.
//
// NOTE: this asserts consistency of the METRIC, not the lifecycle field
// parent.CompletionTime, which is intentionally left untouched (it drives
// session follow-up scheduling; INV-10).
func TestPDParentE2E_CompletionTimeMetricConsistency(t *testing.T) {
	m, cs := runShortOutputPD(t, 1, 5)
	checked := 0
	for _, parent := range cs.ParentRequests() {
		if parent.CompletionTime == 0 || parent.DecodeInstanceID == "" {
			continue
		}
		pid := parent.ID
		e2e, hasE2E := m.RequestE2Es[pid]
		ct, hasCT := m.RequestCompletionTimes[pid]
		if !hasE2E || !hasCT {
			t.Fatalf("parent %s: missing E2E (%v) or completion-time metric (%v)", pid, hasE2E, hasCT)
		}
		want := float64(parent.ArrivalTime) + e2e
		if math.Abs(ct-want) > 1e-9 {
			t.Errorf("parent %s: completion-time metric = %.1f, want %.1f (ArrivalTime %d + E2E %.1f)",
				pid, ct, want, parent.ArrivalTime, e2e)
		}
		checked++
	}
	if checked == 0 {
		t.Fatal("no completed parents checked — config or reproduction drifted")
	}
}

// newTestColocatedConfig builds a single-instance (non-PD)
// deployment whose latency parameters MATCH newTestDisaggDeploymentConfig
// (same fake latency model, model and hardware). It is the parity baseline: a PD request
// must not report a SMALLER client-visible E2E than the identical request served
// co-located, because PD adds a real KV-transfer cost on top of the same
// prefill+decode work.
func newTestColocatedConfig() DeploymentConfig {
	return func() DeploymentConfig {
		d := compatDeployment(cengine.SimConfig{
			Horizon:             math.MaxInt64,
			Seed:                42,
			KVCacheConfig:       cengine.NewKVCacheConfig(10000, 16, 0, 0, 0, 0),
			BatchConfig:         cengine.NewBatchConfig(256, 2048, 0),
			LatencyModel:        testFakeLatency(),
			ModelHardwareConfig: cengine.NewModelHardwareConfig(testModelConfig(), "test-model", "H100", 1, 1, false, 0),
		}, 0)
		d.NumInstances = 1
		return d
	}()
}

// TestPDParentE2E_GeqNonPDBaseline_OneToken asserts PD/non-PD E2E parity for the
// 1-output-token request the issue cites directly. Before the fix the PD path
// reported a SMALLER E2E than non-PD (152 vs 401), so the aggregated PD E2E
// distribution was under-reported independently of TTFT; the fix must make PD ≥
// non-PD, with the surplus being exactly the KV-transfer cost PD adds on top of
// the same prefill+decode work.
//
// Scoped to 1 token deliberately: for multi-token outputs the PD decode
// sub-request emits N−1 decode steps (the first token is produced during prefill
// and carried across the KV transfer), while the co-located path folds all N
// tokens' work into one instance-local timeline. That step-count difference is a
// separate modeling choice (issue #1510/#1511 territory) orthogonal to the E2E
// under-count fixed here, so an absolute multi-token PD-vs-non-PD comparison
// would confound the two. The out=1 case has no such confound (0 extra decode
// steps either way), giving a clean, exact decomposition.
func TestPDParentE2E_GeqNonPDBaseline_OneToken(t *testing.T) {
	// The laws must hold whatever a step costs and however that cost depends on the
	// step's prefill/decode mix: a constant-cost model hid #1903, where the handoff began
	// at the START of the prefill step, so PD won whenever prefill cost more than decode.
	rapid.Check(t, func(rt *rapid.T) {
		stepModel := fakeLatencyWithCoeffs(testutil.FakeLatency{
			BaseTicks:                  rapid.Int64Range(1, 5000).Draw(rt, "base"),
			PerScheduledTokenTicks:     rapid.Int64Range(0, 200).Draw(rt, "perToken"),
			PerDecodeRequestTicks:      rapid.Int64Range(0, 200).Draw(rt, "perDecode"),
			PerContextTokenMilliTicks:  rapid.Int64Range(0, 1000).Draw(rt, "perContext"),
			QueueingTicks:              rapid.Int64Range(0, 500).Draw(rt, "queueing"),
			OutputTokenProcessingTicks: rapid.Int64Range(0, 200).Draw(rt, "otpt"),
			PostDecodeOverheadTicks:    rapid.Int64Range(0, 500).Draw(rt, "postDecode"),
		})
		pdE2EGeqColocated(rt, stepModel, rapid.IntRange(1, 512).Draw(rt, "inputLen"))
	})
}

// pdE2EGeqColocated runs one 1-output request through a P/D cluster and a colocated one,
// both priced by stepModel, and checks PD never under-reports and pays at least its handoff.
func pdE2EGeqColocated(rt *rapid.T, stepModel cengine.LatencyModel, inputLen int) {
	// Guard the parity premise: the PD and co-located configs must use identical
	// latency parameters, otherwise a PD-vs-non-PD E2E comparison is meaningless.
	// This enforces the "same latency model/model/hardware" claim in
	// newTestColocatedConfig's doc comment rather than trusting it,
	// so the two helpers cannot silently drift apart.
	pdCfg := newTestDisaggDeploymentConfig(4, 2, 2)
	editEngine(&pdCfg, func(c *simConfig) { c.LatencyModel = stepModel })
	coloCfg := newTestColocatedConfig()
	editEngine(&coloCfg, func(c *simConfig) { c.LatencyModel = stepModel })
	if !reflect.DeepEqual(engineConfigOf(pdCfg).LatencyModel, engineConfigOf(coloCfg).LatencyModel) {
		rt.Fatalf("PD and co-located configs have diverging latency models (%+v vs %+v) — parity comparison invalid",
			engineConfigOf(pdCfg).LatencyModel, engineConfigOf(coloCfg).LatencyModel)
	}
	if !reflect.DeepEqual(engineConfigOf(pdCfg).ModelHardwareConfig, engineConfigOf(coloCfg).ModelHardwareConfig) {
		rt.Fatalf("PD and co-located configs have diverging model/hardware config — parity comparison invalid")
	}

	// PD run (single request so there is no queueing skew vs the baseline).
	pdReq := &sim.Request{
		ID: "request_0", InputTokens: make([]sim.TokenID, inputLen),
		OutputTokens: make([]sim.TokenID, 1), State: sim.StateQueued, ArrivalTime: 0,
	}
	csPD := newTestCluster(pdCfg, NewSliceRequestSource([]*sim.Request{pdReq}), nil)
	mustRun(rt, csPD)
	mPD := csPD.AggregatedMetrics()
	var pdE2E, transferCost float64
	var found bool
	for _, parent := range csPD.ParentRequests() {
		if parent.CompletionTime == 0 || parent.DecodeInstanceID == "" {
			continue
		}
		pdE2E = mPD.RequestE2Es[parent.ID]
		transferCost = float64(parent.TransferCompleteTime - parent.TransferStartTime)
		found = true
	}
	if !found {
		rt.Fatal("PD run produced no completed parent")
	}

	// Non-PD baseline: identical single request, co-located instance.
	nreq := &sim.Request{
		ID: "request_0", InputTokens: make([]sim.TokenID, inputLen),
		OutputTokens: make([]sim.TokenID, 1), State: sim.StateQueued, ArrivalTime: 0,
	}
	ncs := newTestCluster(coloCfg, NewSliceRequestSource([]*sim.Request{nreq}), nil)
	mustRun(rt, ncs)
	nonPDE2E, ok := ncs.AggregatedMetrics().RequestE2Es["request_0"]
	if !ok {
		rt.Fatal("non-PD baseline produced no E2E")
	}

	// Law 1: PD must not under-report vs co-located.
	if pdE2E < nonPDE2E {
		rt.Errorf("PD E2E (%.1f) < non-PD baseline E2E (%.1f) — PD must not under-report vs co-located (it adds KV-transfer cost)",
			pdE2E, nonPDE2E)
	}
	// Law 2: the PD surplus over co-located is at least the KV-transfer cost — the
	// extra work PD does for a 1-token request. Independent oracle: transferCost is
	// read from parent phase timestamps, not from either E2E value. Uses `>=` rather
	// than exact equality so a future model that adds any extra per-path step does
	// not break a physically-correct E2E (the surplus can only grow, never shrink
	// below the transfer cost).
	if transferCost <= 0 {
		rt.Fatalf("expected a positive KV-transfer cost, got %.1f", transferCost)
	}
	if diff := pdE2E - nonPDE2E; diff < transferCost-1e-9 {
		rt.Errorf("PD − non-PD E2E surplus = %.1f, want >= %.1f (KV-transfer cost); PD=%.1f nonPD=%.1f",
			diff, transferCost, pdE2E, nonPDE2E)
	}
}

// TestPDParentE2E_ProjectionBranches directly drives projectPDMetrics on stub
// parents to cover every E2E branch at unit granularity (analogous to
// TestDisaggregation_TTFT_ProjectionBranches for TTFT). It pins the preemption
// discriminator (issue #1513 review finding #1) and the fallback branches, which
// the integration tests cannot easily reach:
//
//   - PRIMARY (normal): FirstTokenTime == 0 ⇒ E2E = decodeDelay + decodeOwnE2E.
//   - PRIMARY (preempted): FirstTokenTime != 0 ⇒ decodeOwnE2E is already
//     arrival-relative, so E2E = decodeOwnE2E (decodeDelay NOT added — the guard
//     that prevents the double-count regression vs main).
//   - FALLBACK: a parent that served a token but has no recorded decode own E2E /
//     scheduling delay (e.g. timeout AFTER the first token) ⇒ E2E =
//     parent.CompletionTime − ArrivalTime.
//   - NO-TOKEN (issue #1511): a terminal parent that emitted no token (nil
//     DecodeSubReq, or non-nil with empty ITL) contributes NO E2E entry — it is a
//     drop/timeout, counted only in DroppedUnservable / TimedOutRequests (INV-PD-6).
//   - NEGATIVE GUARD: a negative reconstructed E2E is skipped (no entry emitted).
func TestPDParentE2E_ProjectionBranches(t *testing.T) {
	origReq := &sim.Request{ID: "orig", ArrivalTime: 0}

	tests := []struct {
		name           string
		parent         *ParentRequest
		setDecodeE2E   bool    // set RequestE2Es[dec] (decode sub-request's own E2E)
		decodeOwnE2E   float64 // value for RequestE2Es[dec]
		setDelay       bool    // set RequestSchedulingDelays[dec]
		decodeDelay    int64   // value for the decode scheduling delay
		wantEntry      bool    // whether a parent-keyed E2E entry is expected
		wantE2E        float64 // expected projected E2E (when wantEntry)
		wantCompletion float64 // expected RequestCompletionTimes[pid] (== ArrivalTime + E2E)
	}{
		{
			// PRIMARY normal: FirstTokenTime == 0 ⇒ add decodeDelay.
			name: "primary normal: decodeDelay + decodeOwnE2E",
			parent: &ParentRequest{
				ID: "p0", PrefillSubReqID: "p0_prefill", DecodeSubReqID: "p0_decode",
				OriginalRequest: origReq, ArrivalTime: 0, CompletionTime: 5000,
				DecodeInstanceID: "inst-0",
				DecodeSubReq:     &sim.Request{FirstTokenTime: 0, ITL: []int64{300}},
			},
			setDecodeE2E: true, decodeOwnE2E: 301,
			setDelay: true, decodeDelay: 151,
			wantEntry: true, wantE2E: 151 + 301, wantCompletion: 452,
		},
		{
			// PRIMARY preempted: FirstTokenTime != 0 ⇒ decodeOwnE2E already spans
			// arrival→completion; decodeDelay must NOT be added (double-count guard).
			// Without the guard this would report 151 + 900 = 1051 (regression).
			name: "primary preempted: decodeOwnE2E only (no double-count)",
			parent: &ParentRequest{
				ID: "p1", PrefillSubReqID: "p1_prefill", DecodeSubReqID: "p1_decode",
				OriginalRequest: origReq, ArrivalTime: 0, CompletionTime: 5000,
				DecodeInstanceID: "inst-0",
				DecodeSubReq:     &sim.Request{FirstTokenTime: 600, ITL: []int64{300}},
			},
			setDecodeE2E: true, decodeOwnE2E: 900, // = FirstTokenTime(600) + ITL(300) arrival-relative
			setDelay: true, decodeDelay: 151,
			wantEntry: true, wantE2E: 900, wantCompletion: 900,
		},
		{
			// NO-TOKEN DROP: nil DecodeSubReq (drop-at-transfer-start / late-drop, #1511).
			// The parent reached a terminal CompletionTime but emitted no token, so it
			// contributes NO E2E entry (INV-PD-6) — it is a drop, counted only in
			// DroppedUnservable. (Before #1511 this took the CompletionTime-based fallback
			// and polluted the E2E distribution with a phantom 4900.)
			name: "no-token drop: nil DecodeSubReq ⇒ no entry",
			parent: &ParentRequest{
				ID: "p2", PrefillSubReqID: "p2_prefill", DecodeSubReqID: "p2_decode",
				OriginalRequest: origReq, ArrivalTime: 100, CompletionTime: 5000,
				DecodeInstanceID: "inst-0", DecodeSubReq: nil,
			},
			setDecodeE2E: false, setDelay: false,
			wantEntry: false,
		},
		{
			// NO-TOKEN TIMEOUT-WHILE-QUEUED: non-nil DecodeSubReq but empty ITL (never
			// ran a decode step). Also emitted no token ⇒ no E2E entry (#1511).
			name: "no-token timeout while queued: empty ITL ⇒ no entry",
			parent: &ParentRequest{
				ID: "p5", PrefillSubReqID: "p5_prefill", DecodeSubReqID: "p5_decode",
				OriginalRequest: origReq, ArrivalTime: 0, CompletionTime: 5000,
				DecodeInstanceID: "inst-0",
				DecodeSubReq:     &sim.Request{FirstTokenTime: 0, ITL: []int64{}},
			},
			setDecodeE2E: false, setDelay: false,
			wantEntry: false,
		},
		{
			// DEFENSIVE: decode own E2E present but scheduling delay absent (unreachable: a
			// completed decode sub-request was scheduled) ⇒ the span cannot be
			// reconstructed, so no entry rather than a CompletionTime-based guess.
			name: "missing decode scheduling delay ⇒ no entry",
			parent: &ParentRequest{
				ID: "p3", PrefillSubReqID: "p3_prefill", DecodeSubReqID: "p3_decode",
				OriginalRequest: origReq, ArrivalTime: 0, CompletionTime: 5000,
				DecodeInstanceID: "inst-0",
				DecodeSubReq:     &sim.Request{FirstTokenTime: 0, ITL: []int64{300}},
			},
			setDecodeE2E: true, decodeOwnE2E: 301,
			setDelay:  false,
			wantEntry: false,
		},
		{
			// TIMEOUT AFTER FIRST TOKEN: the decode sub-request served a token, then timed
			// out mid-generation, so it never recorded its own E2E. It did not complete, so
			// it gets no E2E -- its deadline is not an end-to-end latency -- exactly as a
			// non-P/D request timed out mid-generation (simulator.go records E2E only on
			// completion). Before, it took parent.CompletionTime - ArrivalTime (5000 here).
			name: "timeout after first token ⇒ no entry",
			parent: &ParentRequest{
				ID: "p6", PrefillSubReqID: "p6_prefill", DecodeSubReqID: "p6_decode",
				OriginalRequest: origReq, ArrivalTime: 0, CompletionTime: 5000,
				DecodeInstanceID: "inst-0",
				DecodeSubReq:     &sim.Request{State: sim.StateTimedOut, FirstTokenTime: 0, ITL: []int64{300}},
			},
			setDecodeE2E: false,
			setDelay:     true, decodeDelay: 151,
			wantEntry: false,
		},
		{
			// NEGATIVE GUARD: a negative reconstructed E2E (only reachable via a
			// hypothetical shared-clock regression) is skipped — no entry emitted.
			name: "negative guard: negative reconstructed E2E ⇒ no entry",
			parent: &ParentRequest{
				ID: "p4", PrefillSubReqID: "p4_prefill", DecodeSubReqID: "p4_decode",
				OriginalRequest: origReq, ArrivalTime: 0, CompletionTime: 5000,
				DecodeInstanceID: "inst-0",
				DecodeSubReq:     &sim.Request{FirstTokenTime: 0, ITL: []int64{300}},
			},
			setDecodeE2E: true, decodeOwnE2E: -1000,
			setDelay: true, decodeDelay: 500, // 500 + (−1000) = −500 < 0
			wantEntry: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			m := sim.NewMetrics()
			// Seed sub-request keys that projectPDMetrics must consume/delete.
			m.RequestTTFTs[tc.parent.PrefillSubReqID] = 2500.0
			if tc.setDecodeE2E {
				m.RequestE2Es[tc.parent.DecodeSubReqID] = tc.decodeOwnE2E
			}
			if tc.setDelay {
				m.RequestSchedulingDelays[tc.parent.DecodeSubReqID] = tc.decodeDelay
			}

			cs := &ClusterSimulator{
				aggregatedMetrics: m,
				parentRequests:    map[string]*ParentRequest{tc.parent.ID: tc.parent},
			}
			cs.projectPDMetrics()

			got, ok := m.RequestE2Es[tc.parent.ID]
			if tc.wantEntry {
				if !ok {
					t.Fatalf("parent %s: E2E entry missing after projection", tc.parent.ID)
				}
				if math.Abs(got-tc.wantE2E) > 1e-9 {
					t.Errorf("parent %s: E2E = %.1f, want %.1f", tc.parent.ID, got, tc.wantE2E)
				}
				// Completion-time metric consistency (== ArrivalTime + E2E).
				ct, ctOK := m.RequestCompletionTimes[tc.parent.ID]
				if !ctOK {
					t.Fatalf("parent %s: completion-time entry missing after projection", tc.parent.ID)
				}
				if math.Abs(ct-tc.wantCompletion) > 1e-9 {
					t.Errorf("parent %s: completion-time metric = %.1f, want %.1f", tc.parent.ID, ct, tc.wantCompletion)
				}
			} else {
				if ok {
					t.Errorf("parent %s: unexpected E2E entry %.1f (negative-guard branch should skip)", tc.parent.ID, got)
				}
				if _, ctOK := m.RequestCompletionTimes[tc.parent.ID]; ctOK {
					t.Errorf("parent %s: unexpected completion-time entry (should skip when E2E skipped)", tc.parent.ID)
				}
			}

			// INV-PD-6: sub-request keys must be deleted regardless of branch.
			if _, exists := m.RequestE2Es[tc.parent.DecodeSubReqID]; exists {
				t.Errorf("INV-PD-6: decode sub-request E2E key %s still present", tc.parent.DecodeSubReqID)
			}
		})
	}
}

func TestPDParentMetrics_TimeoutFirstTokenBoundary(t *testing.T) {
	const arrival, deadline int64 = 100, 500
	for _, tc := range []struct {
		name       string
		first      int64
		wantOutput bool
	}{
		{name: "before deadline", first: deadline - 1, wantOutput: true},
		{name: "at deadline", first: deadline, wantOutput: true},
		{name: "after deadline", first: deadline + 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := sim.NewMetrics()
			parent := &ParentRequest{
				ID: "parent", PrefillSubReqID: "prefill", DecodeSubReqID: "decode",
				OriginalRequest: &sim.Request{ID: "parent", ArrivalTime: arrival},
				ArrivalTime:     arrival, CompletionTime: deadline, DecodeInstanceID: "decoder",
				DecodeSubReq: &sim.Request{
					ID: "decode", State: sim.StateTimedOut, ArrivalTime: arrival,
					TTFTSet: true, FirstTokenTime: tc.first - arrival,
				},
			}
			m.RequestTTFTs[parent.PrefillSubReqID] = 150
			m.RequestTTFTs[parent.DecodeSubReqID] = float64(tc.first - arrival)
			m.Requests[parent.DecodeSubReqID] = sim.NewRequestMetrics(parent.DecodeSubReq, float64(arrival)/1e6)
			cs := &ClusterSimulator{
				aggregatedMetrics: m,
				parentRequests:    map[string]*ParentRequest{parent.ID: parent},
			}
			cs.projectPDMetrics()

			got, hasTTFT := m.RequestTTFTs[parent.ID]
			_, hasRow := m.Requests[parent.ID]
			if hasTTFT != tc.wantOutput || hasRow != tc.wantOutput {
				t.Errorf("TTFT present = %v, metric row present = %v, want both %v", hasTTFT, hasRow, tc.wantOutput)
			}
			if hasTTFT && got != float64(tc.first-arrival) {
				t.Errorf("TTFT = %v, want %d", got, tc.first-arrival)
			}
			if _, ok := m.RequestE2Es[parent.ID]; ok {
				t.Error("a timed-out request has no completed latency")
			}
		})
	}
}

// TestPDParentMetrics_NoTokenExcludedFromLatency is the companion invariant test
// for issue #1511. A PD-disaggregated parent that reaches a terminal CompletionTime
// but emitted NO token — the three no-token outcomes of the drop/timeout taxonomy —
// must contribute NO per-request metric entry (INV-PD-6): it is represented only by
// the drop/timeout counters. A parent whose decode sub-request emitted ≥1 token keeps
// its first-token entries (TTFT, scheduling delay, request row); only one that also
// completed has an E2E and a completion time -- a timeout AFTER the first token is still
// a timeout, as on the non-P/D path.
//
// These fixtures use inter-token gaps to identify served output.
// TestPDParentMetrics_TimeoutFirstTokenBoundary covers explicit first-token stamps.
//
//	| outcome                       | DecodeSubReq | ITL | served token | parent entries       |
//	| successful decode             | non-nil      | ≥1  | yes          | present              |
//	| timeout AFTER first token     | non-nil      | ≥1  | yes          | present but no E2E/  |
//	|                               |              |     |              | completion time      |
//	| drop at transfer start        | nil          | —   | no           | ABSENT         |
//	| drop at transfer complete     | nil          | —   | no           | ABSENT         |
//	| timeout WHILE queued          | non-nil      | 0   | no           | ABSENT         |
//
// Each case also asserts the aggregate law TTFTSum == Σ RequestTTFTs (BC-3): the
// deleted prefill sub-request TTFT is rolled out of TTFTSum for the no-token cases,
// so the reported mean TTFT never counts a request that produced no token.
func TestPDParentMetrics_NoTokenExcludedFromLatency(t *testing.T) {
	origReq := &sim.Request{ID: "orig", ArrivalTime: 0}
	const prefillTTFT = 2500.0

	tests := []struct {
		name          string
		parent        *ParentRequest
		setDecodeMaps bool // seed decode-side own E2E / scheduling delay / ITL (served path)
		wantEntries   bool // whether parent-keyed latency entries are expected
		timedOut      bool // served a token but did not complete: no E2E or completion time
	}{
		{
			name: "successful decode: served a token",
			parent: &ParentRequest{
				ID: "s0", PrefillSubReqID: "s0_prefill", DecodeSubReqID: "s0_decode",
				OriginalRequest: origReq, ArrivalTime: 0, CompletionTime: 5000,
				TransferCompleteTime: 151, DecodeInstanceID: "inst-0",
				DecodeSubReq: &sim.Request{FirstTokenTime: 0, ITL: []int64{300}},
			},
			setDecodeMaps: true, wantEntries: true,
		},
		{
			name: "timeout after first token: served a token",
			parent: &ParentRequest{
				ID: "s1", PrefillSubReqID: "s1_prefill", DecodeSubReqID: "s1_decode",
				OriginalRequest: origReq, ArrivalTime: 0, CompletionTime: 5000,
				DecodeInstanceID: "inst-0",
				DecodeSubReq:     &sim.Request{FirstTokenTime: 0, ITL: []int64{300}},
			},
			// No decode own-E2E (timed out, never recorded completion): TTFT takes the
			// primary path and the row is kept, but there is no E2E or completion time.
			setDecodeMaps: false, wantEntries: true, timedOut: true,
		},
		{
			name: "drop at transfer start: nil DecodeSubReq",
			parent: &ParentRequest{
				ID: "d0", PrefillSubReqID: "d0_prefill", DecodeSubReqID: "d0_decode",
				OriginalRequest: origReq, ArrivalTime: 0,
				TransferStartTime: 100, CompletionTime: 100, TransferCompleteTime: 0,
				DecodeInstanceID: "inst-0", DecodeSubReq: nil,
			},
			setDecodeMaps: false, wantEntries: false,
		},
		{
			name: "drop at transfer complete (late-drop): nil DecodeSubReq",
			parent: &ParentRequest{
				ID: "d1", PrefillSubReqID: "d1_prefill", DecodeSubReqID: "d1_decode",
				OriginalRequest: origReq, ArrivalTime: 0,
				TransferCompleteTime: 200, CompletionTime: 200,
				DecodeInstanceID: "inst-0", DecodeSubReq: nil,
			},
			setDecodeMaps: false, wantEntries: false,
		},
		{
			name: "timeout while queued: non-nil DecodeSubReq, empty ITL",
			parent: &ParentRequest{
				ID: "d2", PrefillSubReqID: "d2_prefill", DecodeSubReqID: "d2_decode",
				OriginalRequest: origReq, ArrivalTime: 0, CompletionTime: 5000,
				DecodeInstanceID: "inst-0",
				DecodeSubReq:     &sim.Request{FirstTokenTime: 0, ITL: []int64{}},
			},
			setDecodeMaps: false, wantEntries: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			m := sim.NewMetrics()
			pfx := tc.parent.PrefillSubReqID
			dec := tc.parent.DecodeSubReqID
			pid := tc.parent.ID

			// Pre-projection state: the prefill sub-request completed and recorded its
			// TTFT + scheduling delay; TTFTSum holds exactly that prefill TTFT for this
			// parent (the decode sub-request contributes 0, simulator.go).
			m.RequestTTFTs[pfx] = prefillTTFT
			m.RequestSchedulingDelays[pfx] = 100
			if tc.setDecodeMaps {
				m.RequestSchedulingDelays[dec] = 151
				m.RequestE2Es[dec] = 301
				m.RequestITLs[dec] = 300
			}

			cs := &ClusterSimulator{
				aggregatedMetrics: m,
				parentRequests:    map[string]*ParentRequest{pid: tc.parent},
			}
			cs.projectPDMetrics()

			// The six per-request maps INV-PD-6 governs.
			_, hasTTFT := m.RequestTTFTs[pid]
			_, hasE2E := m.RequestE2Es[pid]
			_, hasCompletion := m.RequestCompletionTimes[pid]
			_, hasDelay := m.RequestSchedulingDelays[pid]
			_, hasReq := m.Requests[pid]
			_, hasITL := m.RequestITLs[pid]

			if tc.timedOut {
				if !hasTTFT || !hasReq || !hasDelay || hasE2E || hasCompletion {
					t.Errorf("timed-out served parent %s: want TTFT, row and delay but no E2E or completion, "+
						"got TTFT=%v req=%v delay=%v E2E=%v completion=%v", pid, hasTTFT, hasReq, hasDelay, hasE2E, hasCompletion)
				}
			} else if tc.wantEntries {
				if !hasTTFT || !hasE2E || !hasCompletion || !hasReq || !hasDelay {
					t.Errorf("served parent %s: expected latency entries, got TTFT=%v E2E=%v completion=%v req=%v delay=%v",
						pid, hasTTFT, hasE2E, hasCompletion, hasReq, hasDelay)
				}
			} else {
				if hasTTFT || hasE2E || hasCompletion || hasDelay || hasReq || hasITL {
					t.Errorf("no-token parent %s: expected NO parent entries (INV-PD-6), got TTFT=%v E2E=%v completion=%v delay=%v req=%v itl=%v",
						pid, hasTTFT, hasE2E, hasCompletion, hasDelay, hasReq, hasITL)
				}
			}

			// INV-PD-6 first clause: no sub-request suffix keys survive.
			for _, subKey := range []string{pfx, dec} {
				if _, ok := m.RequestTTFTs[subKey]; ok {
					t.Errorf("sub-request TTFT key %s still present", subKey)
				}
				if _, ok := m.RequestE2Es[subKey]; ok {
					t.Errorf("sub-request E2E key %s still present", subKey)
				}
			}
		})
	}
}

// TestPDParentMetrics_TTFTSamplesAcrossDrop: a run mixing a served parent with a no-token
// drop reports one TTFT sample, the served parent's (issue #1511). Every TTFT statistic is
// derived from these samples (DEV-9), so there is no aggregate to drift from them.
func TestPDParentMetrics_TTFTSamplesAcrossDrop(t *testing.T) {
	origReq := &sim.Request{ID: "orig", ArrivalTime: 0}
	served := &ParentRequest{
		ID: "served", PrefillSubReqID: "served_prefill", DecodeSubReqID: "served_decode",
		OriginalRequest: origReq, ArrivalTime: 0, CompletionTime: 5000,
		TransferCompleteTime: 151, DecodeInstanceID: "inst-0",
		DecodeSubReq: &sim.Request{FirstTokenTime: 0, ITL: []int64{300}},
	}
	dropped := &ParentRequest{
		ID: "dropped", PrefillSubReqID: "dropped_prefill", DecodeSubReqID: "dropped_decode",
		OriginalRequest: origReq, ArrivalTime: 0,
		TransferStartTime: 100, CompletionTime: 100, TransferCompleteTime: 0,
		DecodeInstanceID: "inst-0", DecodeSubReq: nil,
	}
	m := sim.NewMetrics()
	m.RequestTTFTs[served.PrefillSubReqID] = 2500
	m.RequestTTFTs[dropped.PrefillSubReqID] = 1800
	// The served parent's decode sub-request was preempted and prefilled again, which stamped
	// a decode TTFT of its own; the projection must leave no sample under that key.
	m.RequestTTFTs[served.DecodeSubReqID] = 777
	m.RequestSchedulingDelays[served.DecodeSubReqID] = 151
	m.RequestE2Es[served.DecodeSubReqID] = 301

	cs := &ClusterSimulator{
		aggregatedMetrics: m,
		parentRequests:    map[string]*ParentRequest{served.ID: served, dropped.ID: dropped},
	}
	cs.projectPDMetrics()

	if len(m.RequestTTFTs) != 1 || math.Abs(m.RequestTTFTs["served"]-451.0) > 1e-9 {
		t.Errorf("TTFT samples = %v, want only served = 451 (decodeDelay 151 + firstDecodeStep 300)", m.RequestTTFTs)
	}
}
