package workload

import (
	"fmt"
	"math/rand"

	"github.com/inference-sim/inference-sim/sim"
)

// SessionPoolDriver keeps a fixed number of closed-loop sessions active. It
// wraps a SessionManager: intra-session follow-ups are produced by the manager
// unchanged; when a session reaches a terminal state and queued sessions remain,
// the driver admits the next queued session's round-0 request. This models a
// fixed pool of N concurrent "users" drawing from a corpus of captured sessions.
//
// Determinism (INV-6): session order is the expansion order of BuildSessionPool
// (corpus order, then round-robin clones); admission is strictly in that order.
type SessionPoolDriver struct {
	mgr        *SessionManager
	queued     []*sim.Request   // all total round-0 requests (originals + clones), in admission order
	reissue    []sessionReissue // per queued session: its client's reissue delay and the streams it draws from
	nextQueued int              // index into queued of the next session to admit
	totalCount int              // total sessions in the pool (== len of all round-0 requests)
}

// sessionReissue is what the pool driver needs to delay a session's round 0: the client's
// reissue delay and the session's streams.
type sessionReissue struct {
	spec    *ReissueDelaySpec
	streams sim.Streams
}

// cloneSampler returns a sampler independent of s for stateful sampler types.
// SequenceSampler carries a mutable per-call cursor (index) and replays a fixed
// recorded sequence, so each cloned session needs its own cursor over the same
// values — otherwise a source session and its duplicate corrupt each other's
// per-round sequence via the shared cursor. Stateless samplers (which derive all
// randomness from the *rand.Rand passed to Sample) are safe to share and are
// returned unchanged.
func cloneSampler(s LengthSampler) LengthSampler {
	if seq, ok := s.(*SequenceSampler); ok {
		// Fresh cursor (index=0); the values slice is immutable after construction, so sharing it is safe.
		return &SequenceSampler{values: seq.values}
	}
	return s
}

// cloneBlueprintForDup produces a duplicated blueprint + round-0 request with a
// new unique SessionID and a cache-busting prefix token so the clone does not
// share KV cache with its source. dupIdx is the global clone index (>=1).
// The clone's follow-up rounds and its cache-busting token draw from the clone's own session
// streams (SessionStreams(seed, newID)).
func cloneBlueprintForDup(src SessionBlueprint, srcR0 *sim.Request, dupIdx int, seed int64) (SessionBlueprint, *sim.Request) {
	newID := fmt.Sprintf("%s_dup%d", src.SessionID, dupIdx)
	bp := src // shallow copy; stateful samplers are independently re-cloned below via cloneSampler
	bp.SessionID = newID
	// The clone's own streams, so its token IDs differ deterministically from the source's.
	bp.Streams = SessionStreams(seed, newID)
	// Give the clone independent sampler state. Interface fields copied by the
	// shallow `bp := src` above still point at the SAME underlying sampler
	// object as src for stateful types (e.g. *SequenceSampler's mutable index
	// cursor) — without this, the source and its clone would corrupt each
	// other's per-round sequence by advancing a shared cursor.
	bp.InputSampler = cloneSampler(src.InputSampler)
	bp.OutputSampler = cloneSampler(src.OutputSampler)
	bp.ThinkTimeSampler = cloneSampler(src.ThinkTimeSampler)
	// #1609: the context-compaction reset sampler is a stateful *SequenceSampler in
	// lockstep with InputSampler, so each clone needs its own cursor (cloneSampler
	// passes nil through unchanged for monotone sessions).
	bp.InputResetSampler = cloneSampler(src.InputResetSampler)
	// #2064: the per-round deadline-offset sampler is likewise a stateful
	// *SequenceSampler in lockstep with InputSampler (always set on the replay path),
	// so each clone needs its own cursor — without this, a source session and its
	// duplicate would consume each other's per-round deadline offsets.
	bp.DeadlineOffsetSampler = cloneSampler(src.DeadlineOffsetSampler)

	// Cache-busting token prepended to the clone's round-0 input so the block
	// hash chain diverges immediately from the source session (design §6).
	buster := tokens(roundStreams(bp.Streams, 0), purposeCacheBuster, 1)
	newInput := make([]sim.TokenID, 0, len(srcR0.InputTokens)+1)
	newInput = append(newInput, buster...)
	newInput = append(newInput, srcR0.InputTokens...)

	r0 := *srcR0 // shallow copy
	r0.ID = "r_" + newID
	r0.SessionID = newID
	r0.InputTokens = newInput
	return bp, &r0
}

// ShuffleSessions permutes the corpus's session order in place with rng, keeping
// the (blueprints, r0Requests) pair in lockstep (index i of each still names the
// same session). `blis replay --shuffle-corpus` (#1480) uses it to randomize the
// pool's step/admission order reproducibly from the master seed — every session
// still runs, only the order changes. The two slices are expected 1:1 (as
// BuildSessionPool asserts); the shuffle spans the matched prefix, so any trailing
// non-session requests would be left untouched.
func ShuffleSessions(blueprints []SessionBlueprint, r0Requests []*sim.Request, rng *rand.Rand) {
	n := len(blueprints)
	if len(r0Requests) < n {
		n = len(r0Requests)
	}
	// Fisher-Yates, applied identically to both slices so pairs stay aligned.
	for i := n - 1; i > 0; i-- {
		j := rng.Intn(i + 1)
		blueprints[i], blueprints[j] = blueprints[j], blueprints[i]
		r0Requests[i], r0Requests[j] = r0Requests[j], r0Requests[i]
	}
}

// BuildSessionPool expands the corpus (blueprints + their round-0 requests) to
// total via round-robin duplication, registers all sessions with a
// SessionManager, and returns the driver plus the first concurrent round-0
// requests to inject at simulation start.
//
// concurrent: max concurrently-active sessions (>= 1).
// total: total sessions to replay (>= concurrent). If <= len(corpus), the
// corpus is truncated to total; if greater, clones fill the remainder.
// seed: master seed for clone RNGs (INV-6).
func BuildSessionPool(blueprints []SessionBlueprint, r0Requests []*sim.Request, concurrent, total int, seed int64) (*SessionPoolDriver, []*sim.Request, error) {
	if concurrent < 1 {
		return nil, nil, fmt.Errorf("concurrent must be >= 1, got %d", concurrent)
	}
	if len(blueprints) == 0 {
		return nil, nil, fmt.Errorf("no session blueprints to pool")
	}
	if len(blueprints) != len(r0Requests) {
		return nil, nil, fmt.Errorf("blueprints (%d) and round-0 requests (%d) count mismatch", len(blueprints), len(r0Requests))
	}
	if total < 1 {
		total = len(blueprints)
	}
	if total < concurrent {
		return nil, nil, fmt.Errorf("total (%d) must be >= concurrent (%d)", total, concurrent)
	}

	allBPs := make([]SessionBlueprint, 0, total)
	allR0 := make([]*sim.Request, 0, total)
	dupIdx := 0
	for i := 0; i < total; i++ {
		srcIdx := i % len(blueprints)
		if i < len(blueprints) {
			allBPs = append(allBPs, blueprints[srcIdx])
			allR0 = append(allR0, r0Requests[srcIdx])
		} else {
			dupIdx++
			bp, r0 := cloneBlueprintForDup(blueprints[srcIdx], r0Requests[srcIdx], dupIdx, seed)
			allBPs = append(allBPs, bp)
			allR0 = append(allR0, r0)
		}
	}

	mgr := NewSessionManager(allBPs)
	d := &SessionPoolDriver{
		mgr:        mgr,
		queued:     allR0,
		totalCount: total,
	}
	for i := range allBPs {
		if allBPs[i].Reissue.Active() {
			if d.reissue == nil {
				d.reissue = make([]sessionReissue, total)
			}
			d.reissue[i] = sessionReissue{spec: allBPs[i].Reissue, streams: allBPs[i].Streams}
		}
	}
	// Inject the first concurrent sessions immediately.
	initial := make([]*sim.Request, 0, concurrent)
	// The client starts its first sessions together, at the first one's recorded start, in corpus
	// order (#2130). Keeping each one's recorded start would start them apart, and a refill
	// would then find fewer sessions in flight than the client holds.
	start := d.queued[0].ArrivalTime
	for i := 0; i < concurrent; i++ {
		first := d.queued[d.nextQueued]
		arrival := start + d.reissueDelay(d.nextQueued)
		if first.Deadline > 0 {
			first.Deadline += arrival - first.ArrivalTime
		}
		first.ArrivalTime = arrival
		initial = append(initial, first)
		d.nextQueued++
	}
	return d, initial, nil
}

// isSessionRequest reports whether a completion drove its session to a terminal
// state. The wrapped SessionManager returns nil follow-ups on every terminal
// path (timeout, dropped, final round, budget, horizon). A round that continues
// returns exactly one follow-up. So: nil follow-ups AND this was a session
// request => the session just terminated.
func isSessionRequest(req *sim.Request) bool { return req.SessionID != "" }

// OnComplete wraps SessionManager.OnComplete. When the inner manager terminates
// a session (returns no follow-up for a session request) and queued sessions
// remain, the driver admits the next session's round-0 request to refill the pool.
func (d *SessionPoolDriver) OnComplete(req *sim.Request, tick int64) []*sim.Request {
	followUps := d.mgr.OnComplete(req, tick)
	if !isSessionRequest(req) {
		return followUps
	}
	if len(followUps) > 0 {
		// Session continues (intra-session follow-up). Pool membership unchanged.
		return followUps
	}
	// Session terminated. Admit the next queued session, if any, to refill the pool.
	// The pool bound is maintained structurally: each termination admits at most one
	// replacement, so the concurrently-active count never exceeds the initial pool.
	if d.nextQueued < len(d.queued) {
		next := d.queued[d.nextQueued]
		// Admit at the completion tick (a fresh user starts as this one ends).
		// Deadline is an ABSOLUTE timestamp on the same clock origin as ArrivalTime,
		// so rebasing arrival to `tick` without shifting the deadline would leave a
		// stale past deadline on every wave-2+ session — instantly dropped on enqueue
		// (simulator.go deadline guard), mass-cancelling the pool. Preserve the
		// recorded deadline-relative-to-arrival gap by shifting the deadline by the
		// same offset. (OTel corpora set no deadline; run corpora do.)
		arrival := tick + d.reissueDelay(d.nextQueued)
		if next.Deadline > 0 {
			next.Deadline += arrival - next.ArrivalTime
		}
		next.ArrivalTime = arrival
		d.nextQueued++
		return []*sim.Request{next}
	}
	return nil
}

// reissueDelay is the client's delay before it sends queued session i's round 0: zero when the
// client states none.
func (d *SessionPoolDriver) reissueDelay(i int) int64 {
	if d.reissue == nil {
		return 0
	}
	return reissueDelayFor(d.reissue[i].streams, d.reissue[i].spec, 0)
}

// OnUnserved handles a pooled request the cluster ended without serving (#2064 review):
// a gateway client-deadline expiry, admission/routing rejection, shed, or in-flight
// eviction. It drives the same terminate-then-refill path as OnComplete, but with a
// shallow COPY forced to StateQueued so the inner SessionManager takes its drop-cancel
// branch regardless of the terminal state the cluster left on the real request (an
// evicted in-flight request carries a StateCompleted tombstone that OnComplete would
// otherwise read as a successful round). The real request is untouched (cluster metrics).
// Returns the pool refill, if any, exactly as OnComplete would.
func (d *SessionPoolDriver) OnUnserved(req *sim.Request, tick int64) []*sim.Request {
	if req == nil || !isSessionRequest(req) {
		return nil
	}
	drop := *req // shallow copy; preserve the real request's terminal state for metrics
	drop.State = sim.StateQueued
	return d.OnComplete(&drop, tick)
}

// TotalSessions returns the total number of sessions in the pool (after duplication).
func (d *SessionPoolDriver) TotalSessions() int { return d.totalCount }

// CancelledSessions returns the number of pooled sessions cancelled by a timeout or
// unservable drop, delegating to the wrapped SessionManager (#2064, BC-5).
func (d *SessionPoolDriver) CancelledSessions() int { return d.mgr.CancelledSessions() }

// Unstarted is the number of pooled sessions the driver has not pushed. A session pushed and
// then discarded by the horizon is pushed; ArrivedSessions counts what actually arrived.
func (d *SessionPoolDriver) Unstarted() int { return d.totalCount - d.nextQueued }

// ArrivedSessions is the number of pooled sessions whose round 0 arrived at the cluster: those
// the driver pushed whose fate is not not_started. A refill pushed by a late termination and
// discarded by the horizon was pushed but never arrived, so it is not counted (#1483).
// TotalSessions minus this is the sessions that never started.
func (d *SessionPoolDriver) ArrivedSessions(fates *sim.FateLedger) int {
	n := 0
	for _, r := range d.queued[:d.nextQueued] {
		if f, ok := fates.Fate(r.ID); ok && f.Fate == sim.FateNotStarted {
			continue
		}
		n++
	}
	return n
}

// hasUniqueSessionIDs is a test helper: true iff all pooled round-0 requests
// carry distinct SessionIDs.
func (d *SessionPoolDriver) hasUniqueSessionIDs() bool {
	seen := make(map[string]struct{}, len(d.queued))
	for _, r := range d.queued {
		if _, dup := seen[r.SessionID]; dup {
			return false
		}
		seen[r.SessionID] = struct{}{}
	}
	return true
}
