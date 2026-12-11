// Package workload provides session management for closed-loop multi-turn workloads.
// The SessionManager tracks active sessions and generates follow-up rounds
// on request completion, enabling realistic multi-turn arrival patterns.

package workload

import (
	"fmt"
	"sort"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/sim"
)

// sessionState tracks a session's lifecycle.
type sessionState string

const (
	sessionActive             sessionState = "active"
	sessionCompleted          sessionState = "completed"
	sessionCancelled          sessionState = "cancelled"
	sessionHorizonInterrupted sessionState = "horizon_interrupted"
	sessionBudgetExhausted    sessionState = "budget_exhausted"
)

// SessionBlueprint describes a session's full shape. Created during workload generation,
// immutable after creation. Each session has its own deterministic RNG (INV-6).
type SessionBlueprint struct {
	SessionID       string
	ClientID        string
	MaxRounds       int
	UnlimitedRounds bool   // when true, session continues past MaxRounds until budget/horizon/timeout/drop
	ContextGrowth   string // "accumulate" or ""
	ThinkTimeUs     int64
	Timeout         *int64 // per-request timeout from ClientSpec (nil = default 300s)
	Horizon         int64  // simulation horizon for BC-19 guard
	InputSampler    LengthSampler
	OutputSampler   LengthSampler
	// InputResetSampler yields a per-follow-up-round context-compaction reset target
	// (#1609), in lockstep with InputSampler: a value >= 0 means "re-seed the accumulate
	// buffer to this absolute input length at this round" (a compaction boundary from the
	// trace's input_tokens_reset column); a value < 0 (the -1 sentinel) means "no reset,
	// use the delta". nil (the common case: monotone sessions, spec-built `blis run`
	// blueprints) means no round resets, so the accumulate path is byte-identical to
	// pre-#1609 (INV-6). Only consulted in ContextGrowth == "accumulate" mode.
	InputResetSampler LengthSampler
	// DeadlineOffsetSampler yields a per-follow-up-round client-deadline OFFSET in µs
	// (#2064), in lockstep with InputSampler: a value >= 0 means "this follow-up's
	// deadline is arrival + offset", and a value < 0 (the -1 sentinel) means "no
	// deadline this round". It carries the trace's recorded per-round deadline_us
	// (relative to that round's arrival_time_us, so it re-anchors to the follow-up's
	// simulated arrival) on the closed-loop REPLAY path. nil (the common case: spec-
	// built `blis run` blueprints) means "fall back to computeDeadline", so the run
	// path is byte-identical to pre-#2064 (INV-6). An explicit Timeout takes precedence
	// over this sampler (set by `blis replay --timeout`); see followUpDeadline.
	DeadlineOffsetSampler LengthSampler
	// Streams is the session's family of named random streams (SessionStreams): follow-up
	// round r draws its think time, lengths and tokens from its own child, roundStreams(Streams,
	// r), so a round's random inputs do not depend on when earlier rounds completed (DEV-6).
	Streams          sim.Streams
	ThinkTimeSampler LengthSampler // optional: per-round think time in µs; nil = use constant ThinkTimeUs
	Prefix           []sim.TokenID // shared system prompt tokens
	TenantID         string
	SLOClass         string
	Model            string
	Adapter          string // LoRA adapter id (registry key; #1464). "" = base-model-only.
	// Streaming is the session's ClientSpec.Streaming, carried onto every follow-up round as
	// round 0 carries it: a streamed response's first chunk reaches the router at the first token.
	Streaming   bool
	SLOTargetUs int64 // per-request SLO TTFT target in µs; 0 = no target
}

// activeSession tracks mutable per-session lifecycle state.
type activeSession struct {
	blueprint    *SessionBlueprint
	currentRound int
	// buf holds the session's growable shared token buffer for accumulate mode.
	// Layout: [prefix | r0_conversation | r0_output | r1_conversation | r1_output | ... | rN_newInput].
	// Each follow-up round's Request.InputTokens is a flat slice into this
	// buffer's underlying array — replaces the legacy O(R²) eager copy (#1445).
	// nil when ContextGrowth != "accumulate".
	buf    *sessionTokenBuffer
	seeded bool // false until first OnComplete seeds prefix + round-0 conversation
	state  sessionState
}

// SessionManager tracks active sessions and generates follow-up rounds on completion.
// Single-threaded: assumes invocation only from the DES event loop.
type SessionManager struct {
	sessions       map[string]*activeSession
	idCounter      int64 // monotonic counter for follow-up request IDs
	followUpBudget int64 // max follow-ups to generate (only meaningful when budgetEnabled)
	followUpCount  int64 // follow-ups generated so far
	budgetEnabled  bool  // true once SetFollowUpBudget has been called
}

// SessionStates is the number of sessions in each state (INV-11).
type SessionStates struct {
	Total              int
	Active             int // sessions that have not reached a terminal state
	Completed          int
	Cancelled          int
	HorizonInterrupted int
	BudgetExhausted    int
}

// Terminal is the number of sessions in a terminal state.
func (s SessionStates) Terminal() int {
	return s.Completed + s.Cancelled + s.HorizonInterrupted + s.BudgetExhausted
}

// States tallies the sessions by state. INV-11: when a run has ended and every session's rounds
// have been settled, Active is zero and Total equals Terminal().
func (sm *SessionManager) States() SessionStates {
	var s SessionStates
	for _, sess := range sm.sessions {
		s.Total++
		switch sess.state {
		case sessionActive:
			s.Active++
		case sessionCompleted:
			s.Completed++
		case sessionCancelled:
			s.Cancelled++
		case sessionHorizonInterrupted:
			s.HorizonInterrupted++
		case sessionBudgetExhausted:
			s.BudgetExhausted++
		}
	}
	return s
}

// NewSessionManager creates a SessionManager from pre-generated session blueprints.
// Panics if any blueprint has MaxRounds < 1.
func NewSessionManager(blueprints []SessionBlueprint) *SessionManager {
	sm := &SessionManager{sessions: make(map[string]*activeSession, len(blueprints))}
	for i := range blueprints {
		bp := &blueprints[i]
		if bp.MaxRounds < 1 && !bp.UnlimitedRounds {
			panic(fmt.Sprintf("NewSessionManager: session %s has MaxRounds=%d, must be >= 1", bp.SessionID, bp.MaxRounds))
		}
		var buf *sessionTokenBuffer
		if bp.ContextGrowth == "accumulate" {
			buf = newSessionTokenBuffer()
		}
		sm.sessions[bp.SessionID] = &activeSession{
			blueprint: bp,
			buf:       buf,
			state:     sessionActive,
		}
	}
	return sm
}

// SetFollowUpBudget sets a global cap on the number of follow-up requests
// the SessionManager will generate. Zero means no follow-ups allowed.
// The budget is only active once this method is called; the default
// (budgetEnabled=false) means unlimited follow-ups.
func (sm *SessionManager) SetFollowUpBudget(budget int64) {
	sm.followUpBudget = budget
	sm.budgetEnabled = true
}

// OnComplete is called when a request reaches a terminal state. It determines
// whether to generate a follow-up round or terminate the session.
//
// Returns follow-up requests to inject, or nil.
// Session termination paths: timeout (cancelled), dropped (cancelled),
// length-capped (continues), final round (completed), past horizon (horizon-interrupted).
func (sm *SessionManager) OnComplete(req *sim.Request, tick int64) []*sim.Request {
	if req.SessionID == "" {
		return nil // non-session request
	}
	sess, ok := sm.sessions[req.SessionID]
	if !ok {
		// Error severity: this signals a blueprint/trace mismatch (a
		// "should never happen" condition), not a normal occurrence;
		// Warn was easy to suppress in automated pipelines.
		logrus.Errorf("SessionManager.OnComplete: request %s has SessionID %q not found in sessions — possible blueprint mismatch",
			req.ID, req.SessionID)
		return nil
	}
	if sess.state != sessionActive {
		return nil // session already terminal (duplicate completion guard)
	}

	// Session cancellation on timeout (BC-7)
	if req.State == sim.StateTimedOut {
		sess.state = sessionCancelled
		return nil
	}

	// Dropped-unservable follow-up cancels session (BC-17).
	// Dropped requests still have State == StateQueued (never transitioned by the
	// enqueue guards). This detection is safe because OnRequestDone is only invoked at:
	//   1. processCompletions (req.State == StateCompleted) — handled above
	//   2. TimeoutEvent.Execute (req.State == StateTimedOut) — handled above
	//   3. EnqueueRequest guard drops (req.State == StateQueued) — handled here
	//   4. detectDecodeCompletions (cluster.go) — req.State set to StateCompleted
	//      before invocation; not a drop path (issue #884)
	//   5. EngineDriver drops (engine_driver.go): an engine refusal at Add, and a request
	//      the engine finished as FinishError with no output (finish), which resets
	//      req.State to StateQueued first, so an admitted request is not read as completed
	//      (TestSession_EngineFailedRoundCancelsTheSession)
	// A legitimately queued request never triggers this callback.
	// If a future code path invokes OnRequestDone for a queued request that is
	// NOT dropped, this detection would incorrectly cancel the session. Review
	// all OnRequestDone call sites when adding new invocation points.
	if req.State == sim.StateQueued {
		sess.state = sessionCancelled
		return nil
	}

	// Length-capped: continues session (BC-16) — State is StateCompleted

	// Final round check
	if !sess.blueprint.UnlimitedRounds && sess.currentRound >= sess.blueprint.MaxRounds-1 {
		sess.state = sessionCompleted
		return nil
	}

	// Budget check: stop generating follow-ups once global budget is exhausted
	if sm.budgetEnabled && sm.followUpCount >= sm.followUpBudget {
		sess.state = sessionBudgetExhausted
		return nil
	}

	bp := sess.blueprint
	// The streams of the round this call generates.
	rs := roundStreams(bp.Streams, sess.currentRound+1)

	// Horizon guard (BC-19): don't generate follow-ups past horizon
	thinkTime := bp.plannedThinkUs(sess.currentRound + 1)
	arrivalTime := tick + thinkTime
	if arrivalTime > bp.Horizon {
		sess.state = sessionHorizonInterrupted
		return nil
	}

	// Generate round N+1
	inputLen := bp.InputSampler.Sample(rs.Stream(purposeInputLength))
	outputLen := bp.OutputSampler.Sample(rs.Stream(purposeOutputLength))
	// Per-round client-deadline offset (#2064): drawn UNCONDITIONALLY, in lockstep
	// with the input/output samplers, so its SequenceSampler index stays aligned with
	// rounds 1..N even on rounds that carry no deadline (offset -1). SequenceSampler.Sample
	// ignores the RNG, so this consumes no randomness. nil sampler => -1 (no per-round offset; followUpDeadline falls
	// back to computeDeadline). See SessionBlueprint.DeadlineOffsetSampler.
	deadlineOffset := -1
	if bp.DeadlineOffsetSampler != nil {
		deadlineOffset = bp.DeadlineOffsetSampler.Sample(rs.Stream(purposeDeadlineOffset))
	}
	// Context-compaction reset target for this round (#1609): accumulate mode only,
	// -1 = no reset. SequenceSampler.Sample ignores the RNG, so sampling it consumes
	// no randomness and cannot perturb byte-identity of the non-compaction path (INV-6).
	resetTarget := -1
	if bp.ContextGrowth == "accumulate" && bp.InputResetSampler != nil {
		resetTarget = bp.InputResetSampler.Sample(rs.Stream(purposeInputReset))
	}
	newInputTokens := tokens(rs, purposeInputTokens, inputLen)
	outputTokens := tokens(rs, purposeOutputTokens, outputLen)

	// Context accumulation (BC-8): the context grows by the tokens the round emitted, which is the
	// engine's token record (SIM-12), not a count recomputed from ProgressIndex. ProgressIndex
	// stops one short of the prompt plus the output, because the first output token is charged to
	// prefill completion, so InputLen subtracted from it was one token short for every round.
	// A length-capped request emitted fewer tokens than the oracle slice holds.
	actualOutputLen := max(req.GeneratedTokens, 0)

	var inputTokens []sim.TokenID
	if bp.ContextGrowth == "accumulate" {
		// Shared-buffer accumulation (#1445). The buffer's layout is
		// [prefix | r0_conversation | r0_output | r1_conversation | r1_output | ... | rN_newInput],
		// observationally identical to the legacy [prefix | accumulated context | newInput]
		// concatenation but stored as one growable slice instead of fresh copies per round.
		//
		// Seed on the first call: append prefix (if any), then the conversation
		// portion of round 0's input. Mirrors the legacy guard at the strip site:
		// if round 0's input is shorter than the prefix (defensive — e.g. malformed
		// trace replay), treat the entire input as conversation to avoid a slice
		// bounds panic.
		if !sess.seeded {
			if len(bp.Prefix) > 0 {
				sess.buf.Append(bp.Prefix)
			}
			rawConversation := req.FullInputTokens()
			if int64(len(bp.Prefix)) <= req.InputLen() {
				rawConversation = req.InputTokenSlice(int64(len(bp.Prefix)), req.InputLen())
			} else {
				// Defensive fallback: round 0's input is shorter than the prefix
				// (malformed trace replay or pathological sampler). Match the
				// legacy behavior — treat the entire input as conversation. This
				// preserves byte-for-byte equivalence with the pre-PR session.go
				// path. Error severity (not warn): the condition indicates
				// upstream data corruption that operators must investigate.
				logrus.Errorf("SessionManager.OnComplete: session %s round 0 input length %d < prefix length %d (malformed trace?); treating full input as conversation",
					req.SessionID, req.InputLen(), len(bp.Prefix))
			}
			sess.buf.Append(rawConversation)
			sess.seeded = true
		} else if req.InputLen() != sess.buf.Len() {
			// Subsequent call: the previous OnComplete returned this round's
			// InputTokens as a flat slice spanning buf[0:buf.Len()], so the
			// contract is req.InputLen() == buf.Len() exactly. Any divergence
			// (longer OR shorter) means a caller has reassigned
			// req.InputTokens to a different slice — appending from buf.Len()
			// in that case either loses tokens (too long) or seeds extra
			// tokens that the request never carried (too short). Both
			// directions are programming errors.
			panic(fmt.Sprintf("SessionManager.OnComplete: session %s req.InputLen=%d != buf.Len=%d — buffer continuity broken; expected req.InputTokens to alias buf[0:buf.Len()]",
				req.SessionID, req.InputLen(), sess.buf.Len()))
		}
		if resetTarget >= 0 {
			// Context compaction (#1609): the recorded absolute input for this round
			// dropped below the accumulated length (the model summarized/trimmed), so
			// the trace carries an input_tokens_reset marker. Re-seed the buffer to a
			// fresh segment of exactly resetTarget tokens: this restores exact
			// reconstruction (buf.Len() == recorded in_N, no over-count) and
			// intentionally breaks strict prefix identity across the boundary — real
			// compaction replaces the history with a summary, which is not a literal
			// prefix of the pre-compaction buffer. The just-completed round's output is
			// deliberately NOT carried forward: it was folded into the compaction the
			// trace already recorded as in_N.
			//
			// newInputTokens (generated above) is intentionally unused here: a compaction
			// round's encoded delta is 0, so it is an empty slice — the reset segment below
			// replaces the whole buffer instead of appending it.
			//
			// The append branch's over-cap corruption defense (actualOutputLen >
			// len(OutputTokens) => cancel session) is deliberately bypassed here: the reset
			// discards the completed round's output entirely (it was folded into the recorded
			// in_N), so ProgressIndex/actualOutputLen drift cannot propagate into the buffer.
			resetToks := tokens(rs, purposeResetTokens, resetTarget)
			_, inputEnd := sess.buf.Reset(resetToks)
			inputTokens = sess.buf.Slice(0, inputEnd)
		} else {
			// Append the round's actual output and the new round's input.
			if actualOutputLen > 0 && len(req.OutputTokens) > 0 {
				outTokens := req.OutputTokens
				switch {
				case actualOutputLen > len(outTokens):
					// Over-cap defense: The token record should never produce
					// an actualOutputLen exceeding the oracle output length. If it
					// does, cancel the session — the upstream computation has
					// drifted and continuing would propagate the corruption to every
					// subsequent round. Better to terminate one session loudly than
					// silently corrupt many.
					logrus.Errorf("SessionManager.OnComplete: session %s round %d actualOutputLen=%d > len(OutputTokens)=%d — cancelling session to contain corruption (token record drift)",
						req.SessionID, req.RoundIndex, actualOutputLen, len(outTokens))
					sess.state = sessionCancelled
					return nil
				case actualOutputLen < len(outTokens):
					outTokens = outTokens[:actualOutputLen]
					logrus.Debugf("SessionManager.OnComplete: session %s round %d accumulating %d of %d oracle output tokens",
						req.SessionID, req.RoundIndex, actualOutputLen, len(req.OutputTokens))
				}
				sess.buf.Append(outTokens)
			}
			_, inputEnd := sess.buf.Append(newInputTokens)
			inputTokens = sess.buf.Slice(0, inputEnd)
		}
	} else {
		inputTokens = newInputTokens
		// Non-accumulate: prepend prefix freshly (no shared buffer in this mode).
		if len(bp.Prefix) > 0 {
			inputTokens = append(append([]sim.TokenID{}, bp.Prefix...), inputTokens...)
		}
	}

	sess.currentRound++
	sm.idCounter++
	nextReq := &sim.Request{
		ID:           fmt.Sprintf("session_%s_round_%d_%d", bp.SessionID, sess.currentRound, sm.idCounter),
		ArrivalTime:  arrivalTime,
		InputTokens:  inputTokens,
		OutputTokens: outputTokens,
		MaxOutputLen: len(outputTokens),
		State:        sim.StateQueued,
		Deadline:     followUpDeadline(bp, arrivalTime, deadlineOffset), // #2064: explicit Timeout > trace per-round offset > default
		SLOTargetUs:  bp.SLOTargetUs,
		TenantID:     bp.TenantID,
		SLOClass:     bp.SLOClass,
		Model:        bp.Model,
		Adapter:      bp.Adapter,
		Streaming:    bp.Streaming,
		ClientID:     bp.ClientID,
		SessionID:    bp.SessionID,
		RoundIndex:   sess.currentRound,
	}
	if sm.budgetEnabled {
		sm.followUpCount++
	}
	return []*sim.Request{nextReq}
}

// OnUnserved handles a request the cluster ended WITHOUT serving — a gateway
// client-deadline expiry, an admission/routing rejection, a flow-control shed, or an
// in-flight eviction (#2064 review). Every such drop must cancel the session, but the
// cluster leaves the request in states OnComplete would misread: an evicted in-flight
// request carries a StateCompleted tombstone (engine_driver.Evict), which OnComplete
// would treat as a successful round and continue the session. So OnUnserved drives the
// session with a shallow COPY forced to StateQueued — OnComplete's drop-cancel path —
// leaving the real request's state untouched for the cluster's own metrics. Wire it as
// ClusterSimulator.SetUnservedHook; it returns whatever follow-ups OnComplete does (nil
// for a plain cancel; a pool refill is produced by SessionPoolDriver.OnUnserved).
func (sm *SessionManager) OnUnserved(req *sim.Request, tick int64) []*sim.Request {
	if req == nil || req.SessionID == "" {
		return nil
	}
	drop := *req // shallow copy: do not disturb the real request's terminal state/metrics
	drop.State = sim.StateQueued
	return sm.OnComplete(&drop, tick)
}

// followUpDeadline derives a follow-up round's absolute client deadline (#2064).
// Precedence, highest first:
//  1. explicit bp.Timeout (set by `blis replay --timeout`, or a run client's timeout):
//     delegate to computeDeadline so a nil, zero (disabled) or positive value is honored
//     exactly as everywhere else.
//  2. per-round trace offset (replay): offset >= 0 => arrival + offset; offset < 0
//     (the -1 sentinel) => no deadline (0). This is the trace's recorded deadline_us
//     expressed relative to that round's arrival, re-anchored to the simulated arrival.
//  3. neither (the run path, nil Timeout AND nil sampler => offset -1 is NOT reached here
//     because the caller passes -1 only when the sampler is nil): fall back to
//     computeDeadline's session-client default (300s), preserving pre-#2064 behavior.
//
// Note offset is only >= 0 when a DeadlineOffsetSampler is present, so a nil-sampler run
// blueprint (offset -1, nil Timeout) correctly lands on the computeDeadline default rather
// than "no deadline".
func followUpDeadline(bp *SessionBlueprint, arrivalTime int64, offset int) int64 {
	if bp.Timeout != nil {
		return computeDeadline(arrivalTime, bp.Timeout, true)
	}
	if bp.DeadlineOffsetSampler != nil {
		if offset >= 0 {
			return arrivalTime + int64(offset)
		}
		return 0 // trace recorded no deadline for this round
	}
	return computeDeadline(arrivalTime, nil, true) // run default (300s), unchanged
}

// CancelledSessions returns the number of sessions that reached the cancelled
// terminal state (a round timed out, or a follow-up was dropped unservable). Used by
// the CLI to report cancelled-session counts alongside the timed-out-request count
// (#2064, BC-5). Deterministic: a simple tally, no map-order dependence (INV-6).
func (sm *SessionManager) CancelledSessions() int {
	n := 0
	for _, sess := range sm.sessions {
		if sess.state == sessionCancelled {
			n++
		}
	}
	return n
}

// PlannedUnissued returns the rounds the sessions planned and never issued: for each session
// with a fixed round count, the rounds after the last one generated. Every one of them ends not
// started (SIM-8). A session with unlimited rounds planned none beyond those it generated. The
// order is by session, then round, so a run's rows do not depend on map order (INV-6).
func (sm *SessionManager) PlannedUnissued() []sim.PlannedRound {
	ids := make([]string, 0, len(sm.sessions))
	for id := range sm.sessions {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	var out []sim.PlannedRound
	for _, id := range ids {
		sess := sm.sessions[id]
		bp := sess.blueprint
		if bp.UnlimitedRounds {
			continue
		}
		var think int64
		for r := sess.currentRound + 1; r < bp.MaxRounds; r++ {
			think += bp.plannedThinkUs(r)
			out = append(out, sim.PlannedRound{ThinkUs: think, ID: fmt.Sprintf("session_%s_round_%d_unissued", bp.SessionID, r),
				SessionID: bp.SessionID, RoundIndex: r, Model: bp.Model, Adapter: bp.Adapter,
				SLOClass: bp.SLOClass, TenantID: bp.TenantID})
		}
	}
	return out
}

// plannedThinkUs is the think time the plan gives the client before round r: the draw the round
// would have made from its own stream, or the constant.
func (bp *SessionBlueprint) plannedThinkUs(r int) int64 {
	if bp.ThinkTimeSampler != nil {
		return int64(bp.ThinkTimeSampler.Sample(roundStreams(bp.Streams, r).Stream(purposeThinkTime)))
	}
	return bp.ThinkTimeUs
}
