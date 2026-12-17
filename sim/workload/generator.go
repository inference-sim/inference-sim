package workload

import (
	"fmt"
	"math"
	"strings"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/sirupsen/logrus"
)

// GeneratedWorkload is what GenerateWorkloadLazy hands the session layer beside its streaming
// source: the session blueprints and the follow-up budget.
type GeneratedWorkload struct {
	Sessions []SessionBlueprint // nil for non-session workloads
	// FollowUpBudget is the cap on follow-up requests for concurrency sessions.
	// -1 = no cap (maxRequests was 0/unlimited, or only closed-loop multi-turn clients present).
	//  0 = no follow-ups allowed (seeds consumed the entire budget, or no sessions at all).
	// >0 = exactly that many follow-ups allowed.
	FollowUpBudget int64
}

// generateConcurrencySeedsAndBlueprints produces the seed requests and session
// blueprints for every concurrency client (Concurrency > 0) in allClients.
// It is the single construction site (R4, #1459) for the per-user session
// streams (SessionStreams), the stagger, and the seed cap that references
// alreadyKept.
//
// alreadyKept is the number of non-concurrency (open-loop / closed-loop round-0)
// requests already retained under the maxRequests cap; GenerateWorkloadLazy
// passes the count of open-loop requests its streaming source will emit. The
// per-user cap breaks when alreadyKept + len(seeds) >= maxRequests, so seeds
// and open-loop requests together never exceed maxRequests.
//
// The returned seeds are in generation order (client-major, user-minor); the
// caller owns final merge/sort/ID assignment. Blueprints are 1:1 with seeds in
// the same order. totalUsers sums Concurrency across all concurrency clients
// (used for the follow-up budget).
//
// The cap-check MUST remain the first statement of the per-user loop and the
// double-loop structure MUST be preserved: a huge Concurrency vs a small
// maxRequests then terminates in O(cap), not O(Concurrency).
func generateConcurrencySeedsAndBlueprints(
	allClients []ClientSpec,
	prefixes map[string][]sim.TokenID,
	specSeed int64,
	horizon int64,
	maxRequests int64,
	alreadyKept int64,
) (seeds []*sim.Request, blueprints []SessionBlueprint, totalUsers int, err error) {
	// Each virtual user's session draws from its own streams (SessionStreams): round 0 here,
	// every follow-up in the session manager.
	for i := range allClients {
		client := &allClients[i]
		if client.Concurrency <= 0 {
			continue
		}

		inputSampler, sErr := NewLengthSampler(client.InputDist)
		if sErr != nil {
			return nil, nil, 0, fmt.Errorf("client %q input distribution: %w", client.ID, sErr)
		}
		outputSampler, sErr := NewLengthSampler(client.OutputDist)
		if sErr != nil {
			return nil, nil, 0, fmt.Errorf("client %q output distribution: %w", client.ID, sErr)
		}

		var prefix []sim.TokenID
		if client.PrefixGroup != "" {
			prefix = prefixes[client.PrefixGroup]
		}

		for u := 0; u < client.Concurrency; u++ {
			// Never generate more seeds than the global request budget allows.
			// (cap-check MUST be the first statement — see godoc.)
			if maxRequests > 0 && alreadyKept+int64(len(seeds)) >= maxRequests {
				break
			}
			sessionID := fmt.Sprintf("concurrency_%s_user_%d", client.ID, u)
			session := SessionStreams(specSeed, sessionID)
			r0 := roundStreams(session, 0)

			// A ramp-up starts user u at u * ramp_up / concurrency, as GuideLLM's concurrent profile
			// does (scheduler/strategies.py ConcurrentStrategy.next_request_time, 0.8.1). Without one,
			// BC-3: stagger seed arrivals within [0, think_time).
			var arrivalTime int64
			if client.RampUpUs > 0 {
				arrivalTime = int64(u) * client.RampUpUs / int64(client.Concurrency)
			} else if client.ThinkTimeUs > 0 && client.Concurrency > 1 {
				arrivalTime = int64(u) * client.ThinkTimeUs / int64(client.Concurrency)
			}

			// Sample token lengths
			inputLen := inputSampler.Sample(r0.Stream(purposeInputLength))
			outputLen := outputSampler.Sample(r0.Stream(purposeOutputLength))
			inputTokens := tokens(r0, purposeInputTokens, inputLen)
			outputTokens := tokens(r0, purposeOutputTokens, outputLen)

			var prefixLength int
			if len(prefix) > 0 {
				inputTokens = append(append([]sim.TokenID{}, prefix...), inputTokens...)
				prefixLength = len(prefix)
			}

			seed := &sim.Request{
				ID:           "", // assigned after merge+sort
				ArrivalTime:  arrivalTime,
				InputTokens:  inputTokens,
				OutputTokens: outputTokens,
				MaxOutputLen: len(outputTokens),
				State:        sim.StateQueued,
				Deadline:     computeDeadline(arrivalTime, client.Timeout, true),
				SLOTargetUs:  derefInt64(client.SLOTargetUs),
				TenantID:     client.TenantID,
				SLOClass:     client.SLOClass,
				Model:        client.Model,
				Adapter:      client.Adapter,
				ClientID:     client.ID,
				PrefixGroup:  client.PrefixGroup,
				PrefixLength: prefixLength,
				Streaming:    client.Streaming,
				SessionID:    sessionID,
				RoundIndex:   0,
			}
			seeds = append(seeds, seed)

			// Create blueprint for this virtual user's session
			blueprints = append(blueprints, SessionBlueprint{
				SessionID:       sessionID,
				ClientID:        client.ID,
				UnlimitedRounds: true,
				ContextGrowth:   "", // no accumulation for concurrency clients
				ThinkTimeUs:     client.ThinkTimeUs,
				Timeout:         client.Timeout,
				Horizon:         horizon,
				InputSampler:    inputSampler,
				OutputSampler:   outputSampler,
				Streams:         session,
				Prefix:          prefix,
				TenantID:        client.TenantID,
				SLOClass:        client.SLOClass,
				Model:           client.Model,
				Adapter:         client.Adapter,
				Streaming:       client.Streaming,
				SLOTargetUs:     derefInt64(client.SLOTargetUs),
			})
		}
		totalUsers += client.Concurrency
	}
	return seeds, blueprints, totalUsers, nil
}

// concurrencyFollowUpBudget computes the follow-up budget for concurrency
// sessions, kept in one place so the formula cannot drift.
// -1 = no cap (unbounded maxRequests, or no sessions). >=0 = exact cap.
// totalRequests is the emitted request count (open-loop kept + concurrency seeds).
// numSessions counts every session blueprint, open-loop multi-turn ones included: their
// follow-up rounds count against num_requests like a concurrency user's (#1905).
func concurrencyFollowUpBudget(maxRequests, totalRequests int64, numSessions int) int64 {
	if maxRequests > 0 && numSessions > 0 {
		budget := maxRequests - totalRequests
		if budget < 0 {
			budget = 0
		}
		return budget
	}
	return -1
}

// isInActiveWindow checks if a timestamp falls within any active window.
func isInActiveWindow(timeUs int64, lifecycle *LifecycleSpec) bool {
	for _, w := range lifecycle.Windows {
		if timeUs >= w.StartUs && timeUs < w.EndUs {
			return true
		}
	}
	return false
}

// lastWindowEndUs returns the maximum EndUs across all lifecycle windows.
// Returns 0 if Windows is empty; callers must ensure the lifecycle is validated.
func lastWindowEndUs(lifecycle *LifecycleSpec) int64 {
	var maxEnd int64
	for _, w := range lifecycle.Windows {
		if w.EndUs > maxEnd {
			maxEnd = w.EndUs
		}
	}
	return maxEnd
}

// validateAndExpandSpec performs the spec-mutating prelude of
// GenerateWorkloadLazy: mutual-exclusion check across
// primary workload sources, inference-perf expansion, ServeGen data load,
// v1→v2 upgrade, and final Validate.
//
// Mutates spec in place: spec.Clients may be populated by InferencePerf /
// ServeGen expansion; spec.AggregateRate may be overridden by the
// inference-perf expanded value.
func validateAndExpandSpec(spec *WorkloadSpec) error {
	// Mutual exclusion: at most one primary workload source allowed (R1).
	// Clients+Cohorts compose (cohorts expand into clients), but
	// InferencePerf and ServeGenData are exclusive alternatives.
	var sourceNames []string
	if len(spec.Clients) > 0 {
		sourceNames = append(sourceNames, "clients")
	}
	if spec.ServeGenData != nil {
		sourceNames = append(sourceNames, "servegen_data")
	}
	if spec.InferencePerf != nil {
		sourceNames = append(sourceNames, "inference_perf")
	}
	if len(sourceNames) > 1 {
		return fmt.Errorf("workload sources {%s} are mutually exclusive; specify exactly one of: clients, servegen_data, inference_perf", strings.Join(sourceNames, ", "))
	}
	if err := expandClientsAndCohorts(spec); err != nil {
		return err
	}
	UpgradeV1ToV2(spec)
	if err := spec.Validate(); err != nil {
		return fmt.Errorf("invalid workload spec: %w", err)
	}
	return nil
}

// ExpandClientsAndCohorts performs only the spec-populating expansion
// step of GenerateWorkloadLazy: inference-perf
// expansion into spec.Clients and ServeGen data load into spec.Cohorts.
//
// Mutates spec in place. Idempotent: callers may invoke it before the
// generators run (e.g., cmd/root.go pre-populates spec.Clients so that
// applyTimeoutToSpec covers every client even when the original spec
// only set InferencePerf — fixes the streaming + inference-perf
// timeout divergence found in review).
//
// After expansion, the consumed marker (spec.InferencePerf or
// spec.ServeGenData) is cleared so the generators' subsequent
// validateAndExpandSpec call does not flag the (Clients > 0 + marker)
// state as a mutual-exclusion violation. This is the canonical form:
// after expansion, the workload is fully expressed through spec.Clients
// and spec.Cohorts. Note: this clearing means downstream
// spec.Validate() loses the inference-perf "slo_class skip" marker;
// callers that need that semantic should not pre-expand.
//
// Does NOT run mutual-exclusion checks or spec.Validate(). The
// generators run those themselves.
func ExpandClientsAndCohorts(spec *WorkloadSpec) error {
	if err := expandClientsAndCohorts(spec); err != nil {
		return err
	}
	// Clear consumed markers — see godoc for rationale.
	spec.InferencePerf = nil
	spec.ServeGenData = nil
	return nil
}

func expandClientsAndCohorts(spec *WorkloadSpec) error {
	// Expand inference-perf spec if specified (populates spec.Clients).
	// Idempotent: the len(spec.Clients) == 0 guard prevents re-expansion
	// if a prior call already ran.
	if spec.InferencePerf != nil && len(spec.Clients) == 0 {
		expanded, err := ExpandInferencePerfSpec(spec.InferencePerf, spec.Seed)
		if err != nil {
			return fmt.Errorf("expanding inference-perf spec: %w", err)
		}
		spec.Clients = expanded.Clients
		if spec.Category == "" {
			spec.Category = expanded.Category
		}
		// Always use the expanded aggregate rate — per-stage rates define the
		// ground truth. A user-specified aggregate_rate would silently scale
		// all per-stage rates by the wrong factor.
		if spec.AggregateRate > 0 && spec.AggregateRate != expanded.AggregateRate {
			logrus.Warnf("overriding aggregate_rate %.2f with sum of stage rates %.2f",
				spec.AggregateRate, expanded.AggregateRate)
		}
		spec.AggregateRate = expanded.AggregateRate
	}
	// Load ServeGen data if specified (populates spec.Cohorts).
	// Idempotent for the same reason as above.
	if spec.ServeGenData != nil && len(spec.Clients) == 0 && len(spec.Cohorts) == 0 {
		if err := loadServeGenData(spec); err != nil {
			return fmt.Errorf("loading ServeGen data: %w", err)
		}
	}
	return nil
}

// DefaultTimeoutUs is the default per-request timeout (300s = 5 minutes).
const DefaultTimeoutUs = 300_000_000

// computeDeadline derives the absolute deadline tick for a request.
// nil timeout + session client → default (300s). nil timeout + non-session → no deadline (0).
// Explicit 0 → no deadline (0). Positive → arrival + timeout.
// The isSessionClient flag determines whether the 300s default applies.
// Non-session clients do NOT get a default timeout to preserve backward compatibility.
func computeDeadline(arrivalTime int64, clientTimeout *int64, isSessionClient bool) int64 {
	if clientTimeout == nil {
		if isSessionClient {
			return arrivalTime + DefaultTimeoutUs
		}
		return 0 // no timeout for non-session clients (backward compatible)
	}
	if *clientTimeout == 0 {
		return 0 // explicit no timeout
	}
	return arrivalTime + *clientTimeout
}

func derefInt64(p *int64) int64 {
	if p == nil {
		return 0
	}
	return *p
}

// isClosedLoop returns whether a client should use closed-loop session generation.
// Default: true for reasoning/multi-turn clients. Overridden by explicit ClosedLoop field.
func isClosedLoop(client *ClientSpec) bool {
	if client.ClosedLoop != nil {
		return *client.ClosedLoop
	}
	// Default: true for reasoning/multi-turn clients
	return client.Reasoning != nil && client.Reasoning.MultiTurn != nil
}

// hasPerWindowParameters checks if any client has per-window parameter overrides
// (TraceRate, Arrival, InputDist, or OutputDist set on any ActiveWindow).
// Returns true when time-varying generation should be used instead of static generation.
func hasPerWindowParameters(clients []ClientSpec) bool {
	for _, client := range clients {
		if client.Lifecycle == nil {
			continue
		}
		for _, window := range client.Lifecycle.Windows {
			if window.TraceRate != nil || window.Arrival != nil ||
				window.InputDist != nil || window.OutputDist != nil {
				return true
			}
		}
	}
	return false
}

// generateRequestsForWindow generates requests for a single lifecycle window
// with proportional rate allocation and IAT rescaling to match the window duration.
//
// Steps:
//  1. Resolve parameters with fallback to client-level defaults.
//  2. Compute allocated rate via proportional allocation across co-active windows.
//  3. Sample one MORE IAT than requests wanted, from the resolved arrival process.
//  4. Rescale all of them to the target window duration (exact rate matching).
//  5. Generate requests with window-specific token distributions, from the
//     first N of the N+1 rescaled gaps; the extra gap is trailing slack that
//     keeps every arrival strictly inside the window (see step 5's comment
//     in the implementation for why this is needed).
//
// Requests are returned in arrival-time order. IDs are left empty (assigned by caller
// after merging requests from all windows).
func generateRequestsForWindow(
	client ClientSpec,
	window ActiveWindow,
	allClients []ClientSpec,
	aggregateRate float64,
	ws sim.Streams,
	sessionPrefix string,
	prefix []sim.TokenID,
) ([]*sim.Request, error) {
	// Step 1: Resolve parameters with fallback to client-level defaults.
	arrival, inputDist, outputDist, _ := resolveWindowParameters(client, window)

	// Step 2: Compute allocated rate for this window via proportional allocation.
	windowTargetRate := computeProportionalRate(client, window, allClients, aggregateRate)
	if windowTargetRate <= 0 {
		return nil, nil
	}

	windowDurationUs := window.EndUs - window.StartUs
	windowDurationSec := float64(windowDurationUs) / 1e6

	// Step 3: Determine number of requests from allocated rate and window duration.
	expectedRequests := windowTargetRate * windowDurationSec
	numRequests := int(math.Ceil(expectedRequests))
	if numRequests == 0 {
		return nil, nil
	}

	// Step 4: Create samplers from resolved parameters.
	// The rate passed to NewArrivalSampler is in requests/microsecond; it
	// affects the mean IAT of the underlying distribution. Post-hoc rescaling
	// (step 6) ensures the sum of IATs matches the window duration exactly.
	arrivalSampler := NewArrivalSampler(arrival, windowTargetRate/1e6)
	inputSampler, err := NewLengthSampler(inputDist)
	if err != nil {
		return nil, fmt.Errorf("client %q input dist: %w", client.ID, err)
	}
	outputSampler, err := NewLengthSampler(outputDist)
	if err != nil {
		return nil, fmt.Errorf("client %q output dist: %w", client.ID, err)
	}

	// Step 5: Sample IATs using the resolved arrival process (shape/scale for CV).
	//
	// We sample numRequests+1 gaps, not numRequests. Step 7 below only emits
	// numRequests arrivals (the cumulative sums of the FIRST numRequests gaps),
	// leaving the (numRequests+1)-th gap unused as trailing slack. This is the
	// fix for a defect where the window's last request was unconditionally
	// dropped: with exactly numRequests gaps rescaled (step 6) to sum to
	// windowDurationUs, the cumulative time after the final gap lands exactly
	// on window.EndUs, which is the next window's start instant, so the
	// boundary guard in step 7 discarded it every time. Sampling one extra gap
	// and rescaling across all numRequests+1 of them means the numRequests
	// emitted arrivals fall inside [window.StartUs, window.EndUs) — with
	// jitter at both ends from the extra gap's share of the rescaling — while
	// the count stays exactly numRequests. The bound is asymmetric: no arrival
	// can reach window.EndUs (the residual lands on the trailing gap, so it is
	// floored up), but the LEADING gap has no such floor and can truncate to
	// zero, putting the first arrival exactly on window.StartUs — legal, since
	// a window is half-open. See rescaleIATsToMatchDuration and the interiority
	// tests in generator_perwindow_test.go. The cost is that the
	// effective mean gap inside the window becomes windowDurationUs/(numRequests+1)
	// rather than windowDurationUs/numRequests; that is the correct reading of
	// "numRequests arrivals inside a window of length windowDurationUs" (there
	// are numRequests+1 gaps around numRequests interior points), and it is
	// what removes the boundary bias.
	arrivalRNG := ws.Stream(purposeArrivals)
	iats := make([]int64, numRequests+1)
	for i := 0; i < numRequests+1; i++ {
		iats[i] = arrivalSampler.SampleIAT(arrivalRNG)
	}

	// Step 6: Rescale IATs to match target window duration.
	// This preserves relative ratios (CV) while ensuring total span equals windowDurationUs.
	// Note len(iats) == numRequests+1 here (see step 5); rescaling still sums
	// ALL of them to windowDurationUs, so the trailing (numRequests+1)-th gap
	// absorbs the residual arithmetic exactly, not one of the numRequests gaps
	// that get emitted.
	iats = rescaleIATsToMatchDuration(iats, windowDurationUs)

	// Step 7: Generate requests with window-specific distributions.
	// BC-1: Detect reasoning clients and route to GenerateReasoningRequests.
	// BC-6: Non-reasoning clients use single-shot path (unchanged).
	if client.Reasoning != nil && client.Reasoning.MultiTurn != nil {
		mt := client.Reasoning.MultiTurn
		var allRequests []*sim.Request

		if mt.SingleSession {
			// Single session: use first IAT, generate one session, filter rounds.
			// Matches non-time-varying path (generator.go:154-209).
			startTime := window.StartUs
			if len(iats) > 0 {
				startTime += iats[0]
			}
			if startTime >= window.EndUs {
				// Unreachable in normal operation: step 5 samples
				// numRequests+1 gaps and step 6 rescales ALL of them to sum
				// to windowDurationUs, so iats[0] alone is strictly less
				// than the window duration. That relies on the TRAILING gap
				// being strictly positive, which needs two facts, not one:
				// rescaleIATsToMatchDuration puts its residual on the last
				// element, AND every sampler reachable via NewArrivalSampler
				// floors its raw IAT to >= 1us. The exact-sum property alone
				// is not enough -- a zero raw IAT would rescale to a zero
				// gap. Reaching this means one of those two was broken by a
				// later change, which would silently drop this window's only
				// session -- warn rather than truncate quietly (R1).
				logrus.Warnf("generateRequestsForWindow: client %q window [%d-%d]: single session start %d is at/beyond window end (numRequests+1 gap invariant violated); dropping the window's only session",
					client.ID, window.StartUs, window.EndUs, startTime)
				return nil, nil // Session starts beyond window boundary
			}

			// BC-1: Call GenerateReasoningRequests to create session metadata
			reasoningReqs, err := GenerateReasoningRequests(
				ws.Seed, sessionPrefix+"0", client.Reasoning,
				inputSampler, outputSampler,
				startTime,
				client.ID, client.TenantID, client.SLOClass, client.Model, client.Adapter,
				client.PrefixGroup, prefix,
			)
			if err != nil {
				// BC-9: Propagate error with client ID context
				return nil, fmt.Errorf("client %q reasoning: %w", client.ID, err)
			}

			// BC-2: prefix is seeded into the shared buffer inside reasoning.go (#1445).
			// BC-3: Set Deadline, Streaming and SLOTargetUs on all reasoning requests, as buildSession does
			for _, req := range reasoningReqs {
				req.Deadline = computeDeadline(req.ArrivalTime, client.Timeout, true)
				req.Streaming = client.Streaming
				req.SLOTargetUs = derefInt64(client.SLOTargetUs)
			}

			// BC-5: Filter rounds outside window boundary
			// Invariant: GenerateReasoningRequests returns rounds in chronological order
			for _, req := range reasoningReqs {
				if req.ArrivalTime >= window.EndUs {
					break // Safe to break: remaining rounds arrive even later
				}
				allRequests = append(allRequests, req)
			}

			return allRequests, nil
		}

		// Multi-session: loop over IAT samples to generate multiple sessions.
		// Matches non-time-varying path (generator.go:212-272).
		//
		// Bounded by numRequests, not len(iats): iats now holds numRequests+1
		// gaps (step 5), and only the first numRequests are meant to produce a
		// session start; the trailing gap is unused slack that keeps every
		// emitted start strictly inside the window. The boundary guard below
		// is defense in depth only — with numRequests gaps rescaled (step 6)
		// to sum to strictly less than windowDurationUs, it should be
		// unreachable in normal operation.
		currentTime := window.StartUs
		for i := 0; i < numRequests; i++ {
			currentTime += iats[i]
			if currentTime >= window.EndUs {
				// Unreachable in normal operation (see the loop-bound
				// comment above): the numRequests emitted gaps sum to
				// strictly less than windowDurationUs, because the trailing
				// gap is strictly positive -- which needs both the residual
				// placement in rescaleIATsToMatchDuration and the >= 1us raw
				// IAT floor every NewArrivalSampler sampler applies. Reaching
				// this means a later change broke one of those, which would
				// silently truncate the window's sessions -- warn rather than
				// truncate quietly (R1).
				logrus.Warnf("generateRequestsForWindow: client %q window [%d-%d]: session %d of %d starts at %d, at/beyond window end (numRequests+1 gap invariant violated); truncating window",
					client.ID, window.StartUs, window.EndUs, i+1, numRequests, currentTime)
				break // Session start is beyond window boundary
			}

			// BC-1: Call GenerateReasoningRequests to create session metadata
			reasoningReqs, err := GenerateReasoningRequests(
				ws.Seed, fmt.Sprintf("%s%d", sessionPrefix, i), client.Reasoning,
				inputSampler, outputSampler,
				currentTime,
				client.ID, client.TenantID, client.SLOClass, client.Model, client.Adapter,
				client.PrefixGroup, prefix,
			)
			if err != nil {
				// BC-9: Propagate error with client ID context
				return nil, fmt.Errorf("client %q reasoning: %w", client.ID, err)
			}

			// BC-2: prefix is seeded into the shared buffer inside reasoning.go (#1445).
			// BC-3: Set Deadline, Streaming and SLOTargetUs on all reasoning requests, as buildSession does
			for _, req := range reasoningReqs {
				req.Deadline = computeDeadline(req.ArrivalTime, client.Timeout, true)
				req.Streaming = client.Streaming
				req.SLOTargetUs = derefInt64(client.SLOTargetUs)
			}

			// BC-5: Filter rounds outside window boundary
			// Invariant: GenerateReasoningRequests returns rounds in chronological order
			for _, req := range reasoningReqs {
				if req.ArrivalTime >= window.EndUs {
					break // Safe to break: remaining rounds arrive even later
				}
				allRequests = append(allRequests, req)
			}
		}

		return allRequests, nil
	}

	// BC-6: Single-shot path.
	requests := make([]*sim.Request, 0, numRequests)
	currentTime := window.StartUs

	// Bounded by numRequests, leaving iats[numRequests] (the extra gap from
	// step 5) unused: see step 5's comment for why. The boundary guard below
	// is defense in depth only — with numRequests gaps rescaled (step 6) to
	// sum to strictly less than windowDurationUs, it should be unreachable in
	// normal operation.
	for i := 0; i < numRequests; i++ {
		currentTime += iats[i]

		// Stop if we exceed window boundary.
		if currentTime >= window.EndUs {
			// Unreachable in normal operation (see the loop-bound comment
			// above): the numRequests emitted gaps sum to strictly less than
			// windowDurationUs, because the trailing gap is strictly positive
			// -- which needs both the residual placement in
			// rescaleIATsToMatchDuration and the >= 1us raw IAT floor every
			// NewArrivalSampler sampler applies. Reaching this means a later
			// change broke one of those, which would silently shorten the
			// window -- warn rather than truncate quietly (R1).
			logrus.Warnf("generateRequestsForWindow: client %q window [%d-%d]: request %d of %d arrives at %d, at/beyond window end (numRequests+1 gap invariant violated); truncating window",
				client.ID, window.StartUs, window.EndUs, i+1, numRequests, currentTime)
			break
		}

		// Sample token lengths from resolved distributions, from the request's own streams.
		rs := requestStreams(ws, int64(i))
		inputLen := inputSampler.Sample(rs.Stream(purposeInputLength))
		outputLen := outputSampler.Sample(rs.Stream(purposeOutputLength))
		inputTokens := tokens(rs, purposeInputTokens, inputLen)
		outputTokens := tokens(rs, purposeOutputTokens, outputLen)

		req := &sim.Request{
			ID:           "", // Assigned later after merge+sort across all windows.
			ArrivalTime:  currentTime,
			InputTokens:  inputTokens,
			OutputTokens: outputTokens,
			MaxOutputLen: outputLen,
			State:        sim.StateQueued,
			TenantID:     client.TenantID,
			SLOClass:     client.SLOClass,
			Model:        client.Model,
			Adapter:      client.Adapter,
			ClientID:     client.ID,
			Streaming:    client.Streaming,
			Deadline:     computeDeadline(currentTime, client.Timeout, isClosedLoop(&client)), // #2291: same rule as the always-on single-shot path (stream.go)
			SLOTargetUs:  derefInt64(client.SLOTargetUs),
		}
		requests = append(requests, req)
	}

	return requests, nil
}

// computeProportionalRate computes the allocated rate for a window using
// proportional allocation across co-active clients. When aggregate_rate > 0,
// returns: target_aggregate_rate * (window_trace_rate / sum_of_co_active_trace_rates).
// When aggregate_rate is 0 (absolute rate mode), returns window.TraceRate directly.
//
// For each co-active client (any client whose window overlaps the queried window),
// the first overlapping window's trace rate is summed into totalTraceRate. Always-on
// clients (no lifecycle) contribute their RateFraction. If totalTraceRate is zero,
// returns zero to avoid division by zero (R11).
func computeProportionalRate(
	client ClientSpec,
	window ActiveWindow,
	allClients []ClientSpec,
	aggregateRate float64,
) float64 {
	// Get this window's trace rate (resolveWindowParameters falls back to client.RateFraction)
	_, _, _, traceRate := resolveWindowParameters(client, window)

	// Absolute rate mode: when aggregate_rate is 0, use trace_rate directly.
	// This signals "use per-window rates verbatim, don't scale". Useful for
	// workloads with time-varying aggregate load that cannot be represented
	// by a single scalar aggregate_rate.
	if aggregateRate == 0 && window.TraceRate != nil {
		return traceRate
	}
	// Sum trace rates of all co-active windows
	totalTraceRate := 0.0

	for _, otherClient := range allClients {
		// Always-on clients (no lifecycle) contribute their RateFraction
		if otherClient.Lifecycle == nil || len(otherClient.Lifecycle.Windows) == 0 {
			totalTraceRate += otherClient.RateFraction
			continue
		}

		// Check if any of otherClient's windows overlap with the current window.
		// Only count each client once (first overlapping window) to avoid
		// double-counting a client that has multiple overlapping windows.
		for _, otherWindow := range otherClient.Lifecycle.Windows {
			// Time-based overlap: windows overlap iff start_a < end_b AND start_b < end_a
			if otherWindow.StartUs < window.EndUs && window.StartUs < otherWindow.EndUs {
				_, _, _, otherRate := resolveWindowParameters(otherClient, otherWindow)
				totalTraceRate += otherRate
				break // Only count each client once per query window
			}
		}
	}

	if totalTraceRate == 0 {
		logrus.Warnf("computeProportionalRate: totalTraceRate is zero for client %q window [%d-%d] (no co-active windows with non-zero rates)",
			client.ID, window.StartUs, window.EndUs)
		return 0
	}

	// Proportional allocation
	return aggregateRate * (traceRate / totalTraceRate)
}

// rescaleIATsToMatchDuration rescales inter-arrival times to sum exactly to
// targetDuration, preserving relative ratios (CV). This ensures that N requests
// generated with a given rate will fill exactly the specified window duration.
//
// Each IAT is multiplied by (targetDuration / sumIATs). A rounding residual
// from int64 truncation is applied to the last element so the sum is exact.
// Returns nil for empty input; returns the original slice unchanged if all
// IATs are zero (no scaling possible).
func rescaleIATsToMatchDuration(iats []int64, targetDuration int64) []int64 {
	if len(iats) == 0 {
		return nil
	}

	// Compute sum of original IATs.
	sumIATs := int64(0)
	for _, iat := range iats {
		sumIATs += iat
	}

	// Guard against zero sum: scaling undefined, return original values.
	if sumIATs == 0 {
		return iats
	}

	// Scale factor preserves relative ratios (CV).
	scaleFactor := float64(targetDuration) / float64(sumIATs)

	// Rescale all IATs, tracking the accumulated sum for residual correction.
	rescaled := make([]int64, len(iats))
	rescaledSum := int64(0)
	for i, iat := range iats {
		rescaled[i] = int64(float64(iat) * scaleFactor)
		rescaledSum += rescaled[i]
	}

	// Distribute rounding residual to the last element so sum is exact.
	rescaled[len(rescaled)-1] += targetDuration - rescaledSum

	return rescaled
}

// resolveWindowParameters resolves per-window parameters with fallback to client-level defaults.
// Returns the effective arrival spec, input distribution, output distribution, and trace rate.
// When a window field is nil, the corresponding client-level value is used.
func resolveWindowParameters(client ClientSpec, window ActiveWindow) (ArrivalSpec, DistSpec, DistSpec, float64) {
	// Resolve arrival spec
	arrival := client.Arrival
	if window.Arrival != nil {
		arrival = *window.Arrival
	}

	// Resolve input distribution
	inputDist := client.InputDist
	if window.InputDist != nil {
		inputDist = *window.InputDist
	}

	// Resolve output distribution
	outputDist := client.OutputDist
	if window.OutputDist != nil {
		outputDist = *window.OutputDist
	}

	// Resolve trace rate (falls back to client RateFraction)
	traceRate := client.RateFraction
	if window.TraceRate != nil {
		traceRate = *window.TraceRate
	}

	return arrival, inputDist, outputDist, traceRate
}
