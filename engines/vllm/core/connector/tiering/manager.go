// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/kv_offload/tiering/manager.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).

package tiering

import (
	"fmt"
	"sort"
)

// StoreResult is PrepareStoreOutput (vllm/v1/kv_offload/base.py@3b3ffc97): the keys stored, their
// chunk ids, the keys evicted for room, and the offered keys to offer again later (keys_to_retry).
type StoreResult struct {
	Stored   []Key
	ChunkIDs []int
	Evicted  []Key
	Retry    []Key
}

// Primary is the CPU primary tier as the tiering manager calls it: CPUPrimaryTierOffloadingManager
// (tiering/manager.py:251-376@3b3ffc97), a CPUOffloadingManager with read/write aliases for the
// secondary tiers' side. The connector package supplies it (offloading.CPUPrimary).
type Primary interface {
	NumChunks() int
	// NumAvailable is get_num_available_chunks: free plus idle cached chunks.
	NumAvailable() int
	// IsEvictable is is_evictable for a cached key: no reader pins it.
	IsEvictable(k Key) bool
	OnNewRequest(c *ReqContext)
	Lookup(k Key, c *ReqContext) Lookup
	// PrepareLoad pins ready chunks for a GPU load and records the request's access.
	PrepareLoad(keys []Key, c *ReqContext) []int
	// PrepareRead pins ready chunks for a cascade or a commit pin, without recording an access
	// (prepare_read: _prepare_load(record_access=False)).
	PrepareRead(keys []Key, c *ReqContext) []int
	// CompleteLoad is complete_load, which is also complete_read.
	CompleteLoad(keys []Key, c *ReqContext)
	// PrepareStore is prepare_store, which may store part of the offer (keys_to_retry); ok false is
	// None.
	PrepareStore(keys []Key, c *ReqContext) (StoreResult, bool)
	// PrepareWrite is prepare_write (_prepare_store): the whole offer or nothing.
	PrepareWrite(keys []Key, c *ReqContext) (StoreResult, bool)
	// CompleteStore is complete_store, which is also complete_write.
	CompleteStore(keys []Key, c *ReqContext, success bool)
	// DeferWriteRelease is defer_write_release: the pending writes of keys fail, and their chunks stay
	// out of the free pool; it returns the chunk ids.
	DeferWriteRelease(keys []Key) []int
	// ReleaseDeferredWrite is release_deferred_write: the chunks go back to the free pool.
	ReleaseDeferredWrite(ids []int)
	OnDemand(keys []Key)
	OnRequestFinished(c *ReqContext)
	OnScheduleEnd()
	ResetCache()
	TakeEvents() []Event
}

// pendingPromotion is PendingPromotion (kv_offload/tiering/manager.py:94-99@3b3ffc97).
type pendingPromotion struct {
	req  *ReqContext
	keys []Key
}

// reqState is RequestState (tiering/manager.py:102-139@3b3ffc97).
type reqState struct {
	req                  *ReqContext
	pendingPrimaryStores int
	finished             bool
	requestLevelTiers    map[int]bool // nil: none
	skipCascadeTiers     map[int]bool // nil: none
	pendingCascadeKeys   []Key
	// planSources is plan_sources, in insertion order (planOrder).
	planSources map[Key]string
	planOrder   []Key
	// commitPins is commit_pins.
	commitPins map[Key]bool
	// promotionJobs is promotion_job_ids.
	promotionJobs map[int]bool

	budget           int
	budgetSet        bool
	evictablePrimary map[Key]bool
}

func newReqState(c *ReqContext) *reqState {
	return &reqState{req: c, planSources: map[Key]string{}, commitPins: map[Key]bool{}, promotionJobs: map[int]bool{},
		evictablePrimary: map[Key]bool{}}
}

func (st *reqState) setPlan(k Key, src string) {
	if _, ok := st.planSources[k]; !ok {
		st.planOrder = append(st.planOrder, k)
	}
	st.planSources[k] = src
}

func (st *reqState) delPlan(k Key) {
	if _, ok := st.planSources[k]; !ok {
		return
	}
	delete(st.planSources, k)
	for i, x := range st.planOrder {
		if x == k {
			st.planOrder = append(st.planOrder[:i], st.planOrder[i+1:]...)
			break
		}
	}
}

func (st *reqState) clearPlan() {
	clear(st.planSources)
	st.planOrder = nil
}

// onInitiatePromotion is on_initiate_promotion (kv_offload/tiering/manager.py:127-135@3b3ffc97): whether the request's
// promotion demand this step stays within the primary tier's availability.
func (st *reqState) onInitiatePromotion(p Primary) bool {
	if !st.budgetSet {
		st.budget, st.budgetSet = p.NumAvailable(), true
	}
	st.budget--
	return st.budget-len(st.evictablePrimary) >= 0
}

// resetPromotionBudget is reset_promotion_budget (kv_offload/tiering/manager.py:137-139@3b3ffc97).
func (st *reqState) resetPromotionBudget() {
	st.budgetSet = false
	clear(st.evictablePrimary)
}

type jobMeta struct {
	job  *TransferJob
	tier int
}

// deferredRelease is _DeferredRelease (tiering/manager.py:244-248@3b3ffc97).
type deferredRelease struct {
	ev         *Release
	tier       int
	chunkIDs   []int
	deferredAt float64
}

// Manager is TieringOffloadingManager (manager.py:419-1948@3b3ffc97) without its tier-poll thread: a
// tier that sets tolerates_off_thread_polling is also served by PollTiers, which the host calls
// between steps at the times the thread would run (tier_poll_interval_s 0 starts none).
type Manager struct {
	primary Primary
	tiers   []Tier
	clock   func() float64
	metrics *tracker

	jobCounter int
	jobs       map[int]jobMeta
	// deferred is _deferred_releases, in insertion order (deferredOrder).
	deferred      map[int]*deferredRelease
	deferredOrder []int
	// promotionsHeld is _promotions_held: set by ResetCache until OnResetFlushed.
	promotionsHeld bool
	// pendingLoads is _pending_load_submissions: tier → request id → promotion, flushed in
	// OnScheduleEnd. The orders keep each dict's insertion order.
	pendingLoads     map[int]map[string]*pendingPromotion
	pendingTierOrder []int
	pendingReqOrder  map[int][]string
	processedThis    bool // _processed_jobs_this_step
	reqs             map[string]*reqState
	reqOrder         []string // _req_state's insertion order
	parents          []*tierParent
	polled           []int
	// inflight is _inflight_promotion_keys; promotionFailed is _promotion_failed_requests.
	inflight        map[Key]bool
	promotionFailed map[string]bool
	// pending accumulates the secondary tiers' KV events drained each OnStepEnd, until the connector
	// hands them to the engine (tierEvents). The primary (CPU) tier's events are published by the
	// offloading scheduler directly (offloading.Scheduler.TakeEvents), not here, so this holds the
	// secondary tiers' stores alone.
	pending []Event
}

// New is TieringOffloadingManager.__init__ (kv_offload/tiering/manager.py:434-520@3b3ffc97). clock is time.monotonic on the
// virtual clock; it stamps each job's submit time and each deferred release.
func New(primary Primary, tiers []Tier, clock func() float64) *Manager {
	if clock == nil {
		clock = func() float64 { return 0 }
	}
	m := &Manager{primary: primary, tiers: tiers, clock: clock, jobs: map[int]jobMeta{},
		deferred: map[int]*deferredRelease{}, pendingLoads: map[int]map[string]*pendingPromotion{},
		pendingReqOrder: map[int][]string{}, reqs: map[string]*reqState{}, inflight: map[Key]bool{},
		promotionFailed: map[string]bool{}}
	for i, t := range tiers {
		m.parents = append(m.parents, &tierParent{m: m, origin: i})
		if t.OffThreadPolling() {
			m.polled = append(m.polled, i)
		}
	}
	types := make([]string, len(tiers))
	for i, t := range tiers {
		types[i] = t.Type()
	}
	chunkBytes := int64(0)
	if len(tiers) > 0 {
		chunkBytes = tiers[0].BlockBytes()
	}
	m.metrics = newTracker(types, primary.NumChunks(), chunkBytes, clock)
	return m
}

// Tiers are the secondary tiers, in configuration order.
func (m *Manager) Tiers() []Tier { return m.tiers }

// PollTiers is poll_tiers (tiering/manager.py:641-672@3b3ffc97): one round of the tier-poll thread, for the tiers
// that set tolerates_off_thread_polling.
func (m *Manager) PollTiers() {
	gate := m.processedThis
	m.processedThis = true
	m.processFinished(m.polled)
	for _, i := range m.polled {
		m.tiers[i].ServeExternal(m.parents[i])
	}
	m.processedThis = gate
}

func (m *Manager) nextJobID() int {
	id := m.jobCounter
	m.jobCounter++
	return id
}

// registerJob is _register_job (tiering/manager.py:684-690@3b3ffc97).
func (m *Manager) registerJob(j *TransferJob, tier int) {
	jm := jobMeta{job: j, tier: tier}
	m.jobs[j.ID] = jm
	if j.IsPromotion {
		m.reqs[j.Req.ReqID].promotionJobs[j.ID] = true
	}
	m.metrics.onJobRegistered(jm)
}

// popJob is _pop_job (tiering/manager.py:692-698@3b3ffc97).
func (m *Manager) popJob(id int) (jobMeta, bool) {
	jm, ok := m.jobs[id]
	if !ok {
		return jm, false
	}
	delete(m.jobs, id)
	if jm.job.IsPromotion {
		if st := m.reqs[jm.job.Req.ReqID]; st != nil {
			delete(st.promotionJobs, id)
		}
	}
	return jm, true
}

// maybeProcessFinished is _maybe_process_finished_jobs (tiering/manager.py:700-710@3b3ffc97).
func (m *Manager) maybeProcessFinished() {
	if m.processedThis {
		return
	}
	m.processedThis = true
	m.processFinished(nil)
}

// maybeUpdatePlanSources is _maybe_update_plan_sources (tiering/manager.py:712-722@3b3ffc97).
func (m *Manager) maybeUpdatePlanSources(jm jobMeta, failed []Key) {
	st := m.reqs[jm.job.Req.ReqID]
	if st == nil {
		return
	}
	src := m.tiers[jm.tier].HitSource()
	for _, k := range failed {
		if s, ok := st.planSources[k]; ok && s == src {
			st.delPlan(k)
		}
	}
}

// completePromotion is _complete_promotion (kv_offload/tiering/manager.py:724-784@3b3ffc97).
func (m *Manager) completePromotion(jm jobMeta, r JobResult) {
	j := jm.job
	if j.Cancelled() {
		if j.IsMaterialized() {
			panic("tiering: a cancelled promotion was materialized")
		}
		return
	}
	for _, k := range j.RequestedKeys {
		delete(m.inflight, k)
	}
	if !j.IsMaterialized() {
		// The promotion failed to claim its chunks: the request is not retried into a loop.
		if _, ok := m.reqs[j.Req.ReqID]; ok {
			m.promotionFailed[j.Req.ReqID] = true
		}
		m.maybeUpdatePlanSources(jm, j.RequestedKeys)
		return
	}
	var ok []Key
	if r.Success {
		ok = j.Keys
	} else {
		ok = r.SuccessfulKeys
		all := map[Key]bool{}
		for _, k := range j.Keys {
			all[k] = true
		}
		for _, k := range ok {
			if !all[k] {
				panic(fmt.Sprintf("tiering: finished promotion job %d reported unknown successful keys", r.ID))
			}
		}
	}
	in := map[Key]bool{}
	for _, k := range ok {
		in[k] = true
	}
	// failed_keys is set(keys) - set(successful_keys), a set of bytes that complete_write walks in hash
	// order. A failed key's chunk goes back on the free list in that order, so with two or more failed
	// keys vLLM's later chunk ids follow PYTHONHASHSEED. The port walks them in the job's order; which
	// keys are stored, hit and evicted does not depend on it.
	var failed []Key
	for _, k := range j.Keys {
		if !in[k] {
			failed = append(failed, k)
		}
	}
	// Keys the promotion skipped because the primary already held them are reported as host hits.
	got := map[Key]bool{}
	for _, k := range j.Keys {
		got[k] = true
	}
	update := append([]Key(nil), failed...)
	for _, k := range j.RequestedKeys {
		if !got[k] {
			update = append(update, k)
		}
	}
	m.maybeUpdatePlanSources(jm, update)
	if len(ok) > 0 {
		m.primary.CompleteStore(ok, j.Req, true)
		m.pinForPlans(ok)
	}
	switch {
	case len(failed) == 0:
		if r.DeferredRelease != nil {
			panic("tiering: a deferred release for a promotion with no failed key")
		}
	case r.DeferredRelease != nil:
		ids := m.primary.DeferWriteRelease(failed)
		m.deferred[r.ID] = &deferredRelease{ev: r.DeferredRelease, tier: jm.tier, chunkIDs: ids, deferredAt: m.clock()}
		m.deferredOrder = append(m.deferredOrder, r.ID)
		m.metrics.onReleaseDeferred(jm.tier, len(ids))
	default:
		m.primary.CompleteStore(failed, j.Req, false)
	}
}

// processFinished is _process_finished_jobs (kv_offload/tiering/manager.py:786-841@3b3ffc97); tiers nil is every tier.
func (m *Manager) processFinished(tiers []int) {
	if tiers == nil {
		tiers = make([]int, len(m.tiers))
		for i := range tiers {
			tiers[i] = i
		}
	}
	for _, i := range tiers {
		t := m.tiers[i]
		finished := t.FinishedJobs()
		t.ReportDemand(m.parents[i])
		for _, r := range finished {
			jm, ok := m.popJob(r.ID)
			if !ok {
				panic(fmt.Sprintf("tiering: finished job %d from tier #%d (%s) not in jobs", r.ID, i, t.Type()))
			}
			if jm.tier != i {
				panic(fmt.Sprintf("tiering: finished job %d reported by tier #%d but belongs to tier #%d", r.ID, i, jm.tier))
			}
			if !jm.job.IsPromotion && r.DeferredRelease != nil {
				panic("tiering: a deferred release for a cascade")
			}
			m.metrics.onJobFinished(jm, r)
			if jm.job.IsPromotion {
				m.completePromotion(jm, r)
			} else {
				m.primary.CompleteLoad(jm.job.Keys, jm.job.Req)
				m.updateBackpressure(t, jm, r)
			}
		}
		if len(m.deferred) > 0 {
			m.completeDeferredReleases(i)
		}
	}
}

// completeDeferredReleases is _complete_deferred_releases (tiering/manager.py:843-855@3b3ffc97).
func (m *Manager) completeDeferredReleases(tier int) {
	now := m.clock()
	kept := m.deferredOrder[:0:0]
	for _, id := range m.deferredOrder {
		d := m.deferred[id]
		if d.tier != tier || !d.ev.IsSet() {
			kept = append(kept, id)
			continue
		}
		delete(m.deferred, id)
		m.primary.ReleaseDeferredWrite(d.chunkIDs)
		m.metrics.onDeferredReleaseDone(tier, len(d.chunkIDs), now-d.deferredAt)
	}
	m.deferredOrder = kept
}

// shouldStore is _should_store_to_tier (tiering/manager.py:857-868@3b3ffc97). Every port tier is readwrite.
func shouldStore(t Tier, n int) bool {
	d := t.Backpressure()
	return d == nil || d.ShouldStore(n)
}

// updateBackpressure is _update_backpressure (kv_offload/tiering/manager.py:870-898@3b3ffc97), without its log line. The
// line's is_under_pressure calls stay: each applies the idle decay and may clear the pressure.
func (m *Manager) updateBackpressure(t Tier, jm jobMeta, r JobResult) {
	d := t.Backpressure()
	if d == nil {
		return
	}
	was := d.IsUnderPressure()
	if r.Success {
		n := int64(len(jm.job.Keys)) * t.BlockBytes()
		if r.HasTransferBytes {
			n = r.TransferBytes
		}
		d.Update(jm.job.SubmitTime, n)
	} else {
		d.OnStoreFailed()
	}
	if d.IsUnderPressure() != was {
		d.IsUnderPressure()
	}
}

// Lookup is lookup (tiering/manager.py:900-991@3b3ffc97).
func (m *Manager) Lookup(k Key, c *ReqContext) Lookup { return m.lookup(k, c, -1) }

func (m *Manager) lookup(k Key, c *ReqContext, exclude int) Lookup {
	m.maybeProcessFinished()
	primary := m.primary.Lookup(k, c)
	m.metrics.onLookup(c, k, PrimaryLabel, primary)
	switch primary {
	case Hit:
		if m.primary.IsEvictable(k) {
			m.reqs[c.ReqID].evictablePrimary[k] = true
		}
		return Hit
	case HitPending:
		return HitPending
	}
	if m.promotionsHeld {
		return Miss
	}
	retry := false
	for i, t := range m.tiers {
		if i == exclude || !c.Filter.allows(t.Medium(), t.Locality()) {
			continue
		}
		r := t.Lookup(k, c)
		if r == Hit {
			m.metrics.onLookup(c, k, m.metrics.label(i), r)
			if !m.initiatePromotion(i, k, c) {
				return Miss
			}
			return HitPending
		}
		if r == Retry {
			retry = true
		}
		m.metrics.onLookup(c, k, m.metrics.label(i), r)
	}
	if retry {
		return Retry
	}
	return Miss
}

// dedup is list(dict.fromkeys(keys)).
func dedup(keys []Key) []Key {
	seen := make(map[Key]bool, len(keys))
	out := make([]Key, 0, len(keys))
	for _, k := range keys {
		if !seen[k] {
			seen[k] = true
			out = append(out, k)
		}
	}
	return out
}

// CommitHits is commit_hits (kv_offload/tiering/manager.py:993-1057@3b3ffc97, cc5f57ab40 #70759, 025fef082a #71363): the keys
// the load will read are committed, each with the CacheHitSource member's name of the tier it came
// from, and the readable ones are pinned until the load; ok false (None) when one is gone or keys is
// empty, which releases the request's plan.
func (m *Manager) CommitHits(keys []Key, c *ReqContext) (map[Key]string, bool) {
	m.maybeProcessFinished()
	keys = dedup(keys)
	st := m.reqs[c.ReqID]
	wanted := make(map[Key]bool, len(keys))
	for _, k := range keys {
		wanted[k] = true
	}
	for _, k := range append([]Key(nil), st.planOrder...) {
		if !wanted[k] {
			st.delPlan(k)
		}
	}
	var drop []Key
	for k := range st.commitPins {
		if !wanted[k] {
			drop = append(drop, k)
		}
	}
	m.unpin(st, drop)
	for _, k := range keys {
		r := m.primary.Lookup(k, c)
		pending := m.inflight[k]
		if r == Miss && !pending {
			m.releasePlan(c.ReqID)
			return nil, false
		}
		if _, planned := st.planSources[k]; r == Hit && pending && planned {
			// The CPU copy became ready before the promotion finished.
			st.setPlan(k, "HOST")
		}
	}
	if len(keys) == 0 {
		m.releasePlan(c.ReqID)
		return nil, false
	}
	for _, k := range keys {
		if _, ok := st.planSources[k]; !ok {
			st.setPlan(k, "HOST")
		}
	}
	m.pinReadable(st, keys)
	out := make(map[Key]string, len(keys))
	for _, k := range keys {
		out[k] = st.planSources[k]
	}
	return out, true
}

// pinReadable is _pin_readable (kv_offload/tiering/manager.py:1059-1072@3b3ffc97).
func (m *Manager) pinReadable(st *reqState, keys []Key) {
	var pin []Key
	for _, k := range dedup(keys) {
		if !st.commitPins[k] && m.primary.Lookup(k, st.req) == Hit {
			pin = append(pin, k)
		}
	}
	if len(pin) == 0 {
		return
	}
	m.primary.PrepareRead(pin, st.req)
	for _, k := range pin {
		st.commitPins[k] = true
	}
}

// unpin is _unpin (kv_offload/tiering/manager.py:1074-1082@3b3ffc97).
func (m *Manager) unpin(st *reqState, keys []Key) {
	var rel []Key
	for _, k := range dedup(keys) {
		if st.commitPins[k] {
			rel = append(rel, k)
		}
	}
	if len(rel) == 0 {
		return
	}
	for _, k := range rel {
		delete(st.commitPins, k)
	}
	m.primary.CompleteLoad(rel, st.req)
}

func pinned(st *reqState) []Key {
	out := make([]Key, 0, len(st.commitPins))
	for k := range st.commitPins {
		out = append(out, k)
	}
	// commit_pins is a set of bytes; releasing its pins marks each chunk evictable, which ranks by
	// (rank, key) alone, so the order does not decide anything.
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

// releasePlan is _release_plan (kv_offload/tiering/manager.py:1084-1089@3b3ffc97).
func (m *Manager) releasePlan(id string) {
	if st := m.reqs[id]; st != nil {
		m.unpin(st, pinned(st))
		st.clearPlan()
	}
}

// promotionAllocation is _promotion_allocation (kv_offload/tiering/manager.py:1091-1111@3b3ffc97): a promotion's primary chunks,
// claimed when it materializes.
func (m *Manager) promotionAllocation(tier int, keys []Key, c *ReqContext) ([]Key, []int, bool) {
	r, ok := m.primary.PrepareWrite(keys, c)
	if !ok {
		m.metrics.onPromotionAllocationFailure()
		return nil, nil, false
	}
	m.metrics.onPromotionAllocated(tier, len(r.ChunkIDs))
	return r.Stored, r.ChunkIDs, true
}

// initiatePromotion is _initiate_promotion (kv_offload/tiering/manager.py:1113-1164@3b3ffc97): the chunk is queued for a
// promotion; no primary chunk is claimed until the job materializes.
func (m *Manager) initiatePromotion(tier int, k Key, c *ReqContext) bool {
	if m.inflight[k] {
		return true
	}
	if m.promotionFailed[c.ReqID] {
		return false
	}
	st := m.reqs[c.ReqID]
	if !st.onInitiatePromotion(m.primary) {
		return false
	}
	st.setPlan(k, m.tiers[tier].HitSource())
	byReq := m.pendingLoads[tier]
	if byReq == nil {
		byReq = map[string]*pendingPromotion{}
		m.pendingLoads[tier] = byReq
		m.pendingTierOrder = append(m.pendingTierOrder, tier)
	}
	e := byReq[c.ReqID]
	if e == nil {
		e = &pendingPromotion{req: c}
		byReq[c.ReqID] = e
		m.pendingReqOrder[tier] = append(m.pendingReqOrder[tier], c.ReqID)
	}
	e.keys = append(e.keys, k)
	m.inflight[k] = true
	return true
}

// plansContaining is _plans_containing (kv_offload/tiering/manager.py:1166-1177@3b3ffc97).
func (m *Manager) plansContaining(keys []Key) []struct {
	st   *reqState
	keys []Key
} {
	var out []struct {
		st   *reqState
		keys []Key
	}
	for _, id := range m.reqOrder {
		st := m.reqs[id]
		if len(st.planSources) == 0 {
			continue
		}
		var common []Key
		for _, k := range keys {
			if _, ok := st.planSources[k]; ok {
				common = append(common, k)
			}
		}
		if len(common) > 0 {
			out = append(out, struct {
				st   *reqState
				keys []Key
			}{st, common})
		}
	}
	return out
}

// planHasPendingKey is _plan_has_pending_key (kv_offload/tiering/manager.py:1179-1187@3b3ffc97).
func planHasPendingKey(st *reqState) bool { return len(st.planSources) > len(st.commitPins) }

// pinForPlans is _pin_for_plans (tiering/manager.py:1189-1192@3b3ffc97).
func (m *Manager) pinForPlans(keys []Key) {
	for _, p := range m.plansContaining(keys) {
		m.pinReadable(p.st, p.keys)
	}
}

// findSecondaryCopy is _find_secondary_copy (kv_offload/tiering/manager.py:1194-1217@3b3ffc97): the first allowed tier holding
// the key (found), or retry when none has converged.
func (m *Manager) findSecondaryCopy(k Key, c *ReqContext, exclude int) (tier int, retry, found bool) {
	anyRetry := false
	for i, t := range m.tiers {
		if i == exclude || !c.Filter.allows(t.Medium(), t.Locality()) {
			continue
		}
		switch t.Lookup(k, c) {
		case Hit:
			return i, false, true
		case Retry:
			anyRetry = true
		}
	}
	return -1, anyRetry, false
}

// locate is _locate (kv_offload/tiering/manager.py:1219-1240@3b3ffc97): where the key is now, and the tier to promote it from
// (-1: none) when it is not resident.
func (m *Manager) locate(k Key, c *ReqContext, exclude int, promote bool) (Lookup, int) {
	r := m.primary.Lookup(k, c)
	if r == Miss && m.inflight[k] {
		return HitPending, -1
	}
	if r != Miss || !promote || m.promotionsHeld {
		return r, -1
	}
	tier, retry, found := m.findSecondaryCopy(k, c, exclude)
	switch {
	case found:
		return HitPending, tier
	case retry:
		return Retry, -1
	}
	return Miss, -1
}

// flushPendingPromotions is _flush_pending_promotions (kv_offload/tiering/manager.py:1242-1266@3b3ffc97): one promotion job per
// (tier, request), its chunks claimed when the tier materializes it.
func (m *Manager) flushPendingPromotions() {
	if len(m.pendingTierOrder) == 0 {
		return
	}
	for _, tier := range m.pendingTierOrder {
		tier := tier
		alloc := func(keys []Key, c *ReqContext) ([]Key, []int, bool) { return m.promotionAllocation(tier, keys, c) }
		for _, id := range m.pendingReqOrder[tier] {
			e := m.pendingLoads[tier][id]
			j := &TransferJob{ID: m.nextJobID(), IsPromotion: true, Req: e.req, RequestedKeys: e.keys, SubmitTime: m.clock(),
				alloc: alloc}
			m.registerJob(j, tier)
			m.tiers[tier].SubmitLoad(j)
		}
	}
	m.clearPending()
}

func (m *Manager) clearPending() {
	m.pendingLoads = map[int]map[string]*pendingPromotion{}
	m.pendingTierOrder = nil
	m.pendingReqOrder = map[int][]string{}
}

// PrepareLoad is prepare_load (kv_offload/tiering/manager.py:1268-1293@3b3ffc97): the load pins its own chunks, so the plan's
// pins go.
func (m *Manager) PrepareLoad(keys []Key, c *ReqContext) []int {
	if st := m.reqs[c.ReqID]; st != nil {
		m.unpin(st, pinned(st))
		st.clearPlan()
	}
	return m.primary.PrepareLoad(keys, c)
}

// CompleteLoad is complete_load (kv_offload/tiering/manager.py:1295-1306@3b3ffc97).
func (m *Manager) CompleteLoad(keys []Key, c *ReqContext) { m.primary.CompleteLoad(keys, c) }

// PrepareStore is prepare_store (kv_offload/tiering/manager.py:1308-1380@3b3ffc97).
func (m *Manager) PrepareStore(keys []Key, c *ReqContext) (StoreResult, bool) {
	m.processedThis = true
	m.processFinished(nil)
	r, ok := m.primary.PrepareStore(keys, c)
	if !ok {
		return StoreResult{}, false
	}
	st := m.reqs[c.ReqID]
	if len(r.Stored) > 0 {
		st.pendingPrimaryStores++
	}
	if len(st.requestLevelTiers) > 0 {
		deferred := map[Key]bool{}
		for _, k := range r.Stored {
			deferred[k] = true
		}
		for _, k := range r.Retry {
			deferred[k] = true
		}
		var present []Key
		for _, k := range keys {
			if !deferred[k] {
				present = append(present, k)
			}
		}
		if len(present) > 0 {
			m.cascadeExisting(present, c, st.requestLevelTiers)
		}
	}
	return r, true
}

// sortedTiers is a set's iteration order. Python iterates a set of small ints in ascending order
// (their hashes are themselves), which is the order request_level_tiers is walked.
func sortedTiers(set map[int]bool) []int {
	out := make([]int, 0, len(set))
	for i := range set {
		out = append(out, i)
	}
	sort.Ints(out)
	return out
}

// cascadeExisting is _cascade_existing_chunks_to_request_level_tiers (kv_offload/tiering/manager.py:1382-1423@3b3ffc97).
func (m *Manager) cascadeExisting(keys []Key, c *ReqContext, tiers map[int]bool) {
	st := m.reqs[c.ReqID]
	var ready []Key
	for _, k := range keys {
		switch r := m.primary.Lookup(k, c); r {
		case Hit:
			ready = append(ready, k)
		case HitPending:
			st.pendingCascadeKeys = append(st.pendingCascadeKeys, k)
		case Miss:
		default:
			panic(fmt.Sprintf("tiering: primary tier returned %v for a cascade key", r))
		}
	}
	if len(ready) == 0 {
		return
	}
	for _, i := range sortedTiers(tiers) {
		t := m.tiers[i]
		if !shouldStore(t, len(ready)) {
			continue
		}
		cl := m.claim(ready, c, i, false)
		if len(cl.Pending) > 0 || len(cl.Missing) > 0 {
			panic("tiering: a cascade claim left keys pending or missing")
		}
		if cl.Job != nil {
			t.SubmitStore(cl.Job)
		}
	}
}

// flushPendingCascades is _flush_pending_cascades (kv_offload/tiering/manager.py:1425-1439@3b3ffc97).
func (m *Manager) flushPendingCascades() {
	for _, id := range append([]string(nil), m.reqOrder...) {
		st := m.reqs[id]
		if st == nil || len(st.pendingCascadeKeys) == 0 {
			continue
		}
		if len(st.requestLevelTiers) == 0 {
			panic("tiering: parked cascade keys without a request-level tier")
		}
		keys := st.pendingCascadeKeys
		st.pendingCascadeKeys = nil
		m.cascadeExisting(keys, st.req, st.requestLevelTiers)
		m.maybeFinalize(id, -1)
	}
}

// CompleteStore is complete_store (kv_offload/tiering/manager.py:1441-1494@3b3ffc97): the GPU → primary store ended, and on
// success every secondary tier that receives the request's stores gets its own cascade.
func (m *Manager) CompleteStore(keys []Key, c *ReqContext, success bool) {
	m.primary.CompleteStore(keys, c, success)
	if success {
		m.pinForPlans(keys)
	}
	st := m.reqs[c.ReqID]
	if success {
		for i, t := range m.tiers {
			if st.skipCascadeTiers[i] {
				continue
			}
			if !shouldStore(t, len(keys)) {
				continue
			}
			cl := m.claim(keys, c, i, false)
			if len(cl.Pending) > 0 || len(cl.Missing) > 0 {
				panic("tiering: a cascade claim left keys pending or missing")
			}
			if cl.Job != nil {
				t.SubmitStore(cl.Job)
			}
		}
	}
	if st.pendingPrimaryStores <= 0 {
		panic("tiering: complete_store without a pending primary store")
	}
	st.pendingPrimaryStores--
	m.maybeFinalize(c.ReqID, -1)
}

// claim is _claim (kv_offload/tiering/manager.py:1496-1550@3b3ffc97): the resident keys are pinned in one cascade job for the
// tier; with promote, a key only another tier holds is queued for promotion and reported pending,
// or rejected over the request's budget.
func (m *Manager) claim(keys []Key, c *ReqContext, tier int, promote bool) ClaimResult {
	keys = dedup(keys)
	var resident []Key
	var out ClaimResult
	type promo struct {
		tier int
		key  Key
	}
	var toPromote []promo
	for _, k := range keys {
		r, src := m.locate(k, c, tier, promote)
		switch {
		case r == Hit:
			resident = append(resident, k)
		case r == HitPending && src < 0:
			out.Pending = append(out.Pending, k)
		case r == HitPending:
			toPromote = append(toPromote, promo{src, k})
		case r == Retry:
			out.Pending = append(out.Pending, k)
		default:
			out.Missing = append(out.Missing, k)
		}
	}
	if len(resident) > 0 {
		ids := m.primary.PrepareRead(resident, c)
		j := &TransferJob{ID: m.nextJobID(), Req: c, RequestedKeys: resident, Keys: resident, ChunkIDs: ids,
			SubmitTime: m.clock(), materialized: true}
		m.registerJob(j, tier)
		out.Job = j
	}
	for _, p := range toPromote {
		if m.initiatePromotion(p.tier, p.key, c) {
			out.Pending = append(out.Pending, p.key)
		} else {
			out.Rejected = append(out.Rejected, p.key)
		}
	}
	return out
}

// OnNewRequest is on_new_request (kv_offload/tiering/manager.py:1552-1586@3b3ffc97).
func (m *Manager) OnNewRequest(c *ReqContext) Policy { return m.onNewRequest(c, -1) }

func (m *Manager) onNewRequest(c *ReqContext, exclude int) Policy {
	st := newReqState(c)
	m.metrics.onNewRequest(c)
	for i, t := range m.tiers {
		if i == exclude {
			continue
		}
		tr := t.OnNewRequest(c)
		if !tr.ReceivesStores {
			if st.skipCascadeTiers == nil {
				st.skipCascadeTiers = map[int]bool{}
			}
			st.skipCascadeTiers[i] = true
		}
		if tr.Policy == RequestLevel {
			if st.requestLevelTiers == nil {
				st.requestLevelTiers = map[int]bool{}
			}
			st.requestLevelTiers[i] = true
		}
	}
	m.primary.OnNewRequest(c)
	if _, ok := m.reqs[c.ReqID]; !ok {
		m.reqOrder = append(m.reqOrder, c.ReqID)
	}
	m.reqs[c.ReqID] = st
	if len(st.requestLevelTiers) > 0 {
		return RequestLevel
	}
	return ChunkLevel
}

// OnRequestFinished is on_request_finished (kv_offload/tiering/manager.py:1588-1601@3b3ffc97).
func (m *Manager) OnRequestFinished(c *ReqContext) { m.onRequestFinished(c, -1) }

func (m *Manager) onRequestFinished(c *ReqContext, exclude int) {
	m.primary.OnRequestFinished(c)
	st := m.reqs[c.ReqID]
	if st == nil {
		panic(fmt.Sprintf("tiering: on_request_finished for request %q never seen", c.ReqID))
	}
	st.finished = true
	m.releasePlan(c.ReqID)
	m.cancelRequestPromotions(c.ReqID)
	m.maybeFinalize(c.ReqID, exclude)
}

// maybeCancelPromotion is _maybe_cancel_promotion (kv_offload/tiering/manager.py:1603-1612@3b3ffc97).
func (m *Manager) maybeCancelPromotion(id int) {
	jm := m.jobs[id]
	j := jm.job
	if j.maybeCancel() {
		for _, k := range j.RequestedKeys {
			delete(m.inflight, k)
		}
		m.maybeUpdatePlanSources(jm, j.RequestedKeys)
	}
}

// cancelRequestPromotions is _cancel_request_promotions (kv_offload/tiering/manager.py:1614-1634@3b3ffc97): a finished request's
// queued promotions are dropped and its unmaterialized ones cancelled.
func (m *Manager) cancelRequestPromotions(id string) {
	for _, tier := range append([]int(nil), m.pendingTierOrder...) {
		byReq := m.pendingLoads[tier]
		if e := byReq[id]; e != nil {
			for _, k := range e.keys {
				delete(m.inflight, k)
			}
			delete(byReq, id)
			order := m.pendingReqOrder[tier]
			for i, r := range order {
				if r == id {
					m.pendingReqOrder[tier] = append(order[:i:i], order[i+1:]...)
					break
				}
			}
		}
		if len(byReq) == 0 {
			delete(m.pendingLoads, tier)
			delete(m.pendingReqOrder, tier)
			for i, x := range m.pendingTierOrder {
				if x == tier {
					m.pendingTierOrder = append(m.pendingTierOrder[:i:i], m.pendingTierOrder[i+1:]...)
					break
				}
			}
		}
	}
	st := m.reqs[id]
	ids := make([]int, 0, len(st.promotionJobs))
	for j := range st.promotionJobs {
		ids = append(ids, j)
	}
	sort.Ints(ids)
	for _, j := range ids {
		m.maybeCancelPromotion(j)
	}
}

// maybeFinalize is _maybe_finalize_request (kv_offload/tiering/manager.py:1636-1660@3b3ffc97).
func (m *Manager) maybeFinalize(id string, exclude int) {
	st := m.reqs[id]
	if !st.finished || st.pendingPrimaryStores != 0 || len(st.pendingCascadeKeys) > 0 {
		return
	}
	for i, t := range m.tiers {
		if i != exclude {
			t.OnRequestFinished(st.req)
		}
	}
	m.metrics.onRequestFinished(st.req)
	m.dropReq(id)
	delete(m.promotionFailed, id)
}

func (m *Manager) dropReq(id string) {
	delete(m.reqs, id)
	for i, r := range m.reqOrder {
		if r == id {
			m.reqOrder = append(m.reqOrder[:i], m.reqOrder[i+1:]...)
			break
		}
	}
}

// Transfer is one CompletedTransfer of a StepEndContext (vllm/v1/kv_offload/base.py@3b3ffc97): a
// load (Store false) or a store of the request's keys, and whether it succeeded.
type Transfer struct {
	Keys    []Key
	Req     *ReqContext
	Store   bool
	Success bool
}

// StepResult is StepResult (vllm/v1/kv_offload/base.py@3b3ffc97).
type StepResult struct {
	Pending bool
	Events  []Event
	// Stats is nil for None.
	Stats *Stats
}

// OnStepEnd is on_step_end (kv_offload/tiering/manager.py:1662-1678@3b3ffc97, 2bb7eba339 #70192): each completed transfer is
// complete_load or complete_store in order, then the pending work, events and stats.
func (m *Manager) OnStepEnd(ts []Transfer) StepResult {
	for _, t := range ts {
		if t.Store {
			m.CompleteStore(t.Keys, t.Req, t.Success)
		} else {
			m.CompleteLoad(t.Keys, t.Req)
		}
	}
	// Keep vLLM's call order (has_pending_work, then take_events, then get_stats): the replay oracle
	// checks the tier methods run in that sequence.
	pending := m.HasPendingWork()
	ev := m.TakeEvents()
	m.pending = append(m.pending, ev...)
	return StepResult{Pending: pending, Events: ev, Stats: m.Stats()}
}

// tierEvents drains the secondary tiers' events accumulated since the last call.
func (m *Manager) tierEvents() []Event {
	out := m.pending
	m.pending = nil
	return out
}

// OnScheduleEnd is on_schedule_end (kv_offload/tiering/manager.py:1680-1736@3b3ffc97), the last manager call of a step; it
// answers has_pending_work.
func (m *Manager) OnScheduleEnd(e ScheduleEnd) bool {
	m.maybeProcessFinished()
	for i, t := range m.tiers {
		t.ServeExternal(m.parents[i])
	}
	m.processedThis = false
	live := map[string]bool{}
	for _, id := range e.LivePlanReqIDs {
		live[id] = true
	}
	for _, id := range m.reqOrder {
		st := m.reqs[id]
		if live[id] || len(st.commitPins) == 0 || planHasPendingKey(st) {
			continue
		}
		m.unpin(st, pinned(st))
	}
	m.flushPendingPromotions()
	for _, id := range e.PreemptedReqIDs {
		delete(m.promotionFailed, id)
	}
	for _, id := range m.reqOrder {
		m.reqs[id].resetPromotionBudget()
	}
	m.flushPendingCascades()
	m.primary.OnScheduleEnd()
	for _, t := range m.tiers {
		t.OnScheduleEnd(e)
	}
	for _, id := range e.NewReqIDs {
		if st := m.reqs[id]; st != nil {
			m.metrics.onRequestAllocated(st.req)
		}
	}
	return m.HasPendingWork()
}

// HasPendingWork is has_pending_work (kv_offload/tiering/manager.py:1738-1756@3b3ffc97). With a tier that tolerates off-thread
// polling there is no tier-poll thread here (tier_poll_interval_s 0), so only a step makes progress.
func (m *Manager) HasPendingWork() bool {
	if len(m.polled) > 0 {
		return true
	}
	if len(m.jobs) > 0 || len(m.deferred) > 0 {
		return true
	}
	for _, st := range m.reqs {
		if len(st.pendingCascadeKeys) > 0 {
			return true
		}
	}
	for _, t := range m.tiers {
		if t.HasPendingWork() {
			return true
		}
	}
	return false
}

// TakeEvents is take_events (kv_offload/tiering/manager.py:1758-1767@3b3ffc97).
func (m *Manager) TakeEvents() []Event {
	ev := m.primary.TakeEvents()
	for _, t := range m.tiers {
		ev = append(ev, t.TakeEvents()...)
	}
	return ev
}

// ResetCache is reset_cache (kv_offload/tiering/manager.py:1769-1842@3b3ffc97). Each tier's DrainJobs ends its in-flight jobs
// first, as the host's transport decides.
func (m *Manager) ResetCache() {
	for _, t := range m.tiers {
		t.DrainJobs()
	}
	m.processFinished(nil)
	if len(m.jobs) > 0 {
		panic(fmt.Sprintf("tiering: %d job(s) still in flight after the tiers drained", len(m.jobs)))
	}
	if len(m.deferred) > 0 {
		panic("tiering: drain_jobs() returned with deferred releases still pending")
	}
	for _, tier := range m.pendingTierOrder {
		for _, e := range m.pendingLoads[tier] {
			for _, k := range e.keys {
				delete(m.inflight, k)
			}
		}
	}
	if len(m.inflight) > 0 {
		panic("tiering: inflight promotion keys survived drain + pending-submission removal")
	}
	m.clearPending()
	for _, id := range m.reqOrder {
		st := m.reqs[id]
		st.clearPlan()
		clear(st.commitPins)
	}
	clear(m.promotionFailed)
	if !m.metrics.idle() {
		panic("tiering: transfers are still counted active after the tiers drained")
	}
	var done []string
	for _, id := range m.reqOrder {
		st := m.reqs[id]
		st.pendingPrimaryStores = 0
		st.pendingCascadeKeys = nil
		if !st.finished {
			continue
		}
		for _, t := range m.tiers {
			t.OnRequestFinished(st.req)
		}
		m.metrics.onRequestFinished(st.req)
		done = append(done, id)
	}
	m.primary.ResetCache()
	for _, id := range done {
		m.dropReq(id)
	}
	m.processedThis = false
	for _, t := range m.tiers {
		if d := t.Backpressure(); d != nil {
			d.Reset()
		}
	}
	m.promotionsHeld = len(m.tiers) > 0
}

// OnResetFlushed is on_reset_flushed (tiering/manager.py:1844-1846@3b3ffc97).
func (m *Manager) OnResetFlushed() { m.promotionsHeld = false }

// InFlight is the number of jobs between the primary and the secondary tiers.
func (m *Manager) InFlight() int { return len(m.jobs) }

// ParentFor is the ParentManager handle the manager passes tier i when it serves external requests
// (_SecondaryTierFacingParent, kv_offload/tiering/manager.py:379-416@3b3ffc97): calls on it exclude
// tier i from the fan-out. The engine only ever reaches it inside a tier's serve_external_requests;
// the FID-5 direct interface replay (fid5_test.go) uses it to drive the ParentManager interface in
// orderings the engine never makes, as vLLM's drive_tiering_interface.py drives its own.
func (m *Manager) ParentFor(i int) Parent { return m.parents[i] }

// tierParent is _SecondaryTierFacingParent (kv_offload/tiering/manager.py:379-416@3b3ffc97).
type tierParent struct {
	m      *Manager
	origin int
}

func (p *tierParent) OnNewRequest(c *ReqContext) Policy  { return p.m.onNewRequest(c, p.origin) }
func (p *tierParent) Lookup(k Key, c *ReqContext) Lookup { return p.m.lookup(k, c, p.origin) }

// ClaimHits is claim_hits (kv_offload/tiering/manager.py:399-408@3b3ffc97): finished jobs are settled first, as lookup does.
func (p *tierParent) ClaimHits(keys []Key, c *ReqContext, promote bool) ClaimResult {
	p.m.maybeProcessFinished()
	return p.m.claim(keys, c, p.origin, promote)
}
func (p *tierParent) OnRequestFinished(c *ReqContext) { p.m.onRequestFinished(c, p.origin) }
func (p *tierParent) OnDemand(keys []Key)             { p.m.primary.OnDemand(keys) }
