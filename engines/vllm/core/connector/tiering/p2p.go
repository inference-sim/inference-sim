// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/kv_offload/tiering/p2p/manager.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).

package tiering

import (
	"encoding/json"
	"fmt"
	"strconv"
)

// The tier's own deadlines (p2p/manager.py:58, 64, 86, 93-94@3b3ffc97), in seconds.
const (
	p2pUnboundStoreTimeoutS = 60.0
	p2pReapedIDRetentionS   = 60.0
	p2pIdleReapHeadroom     = 8
	p2pReconnectMinBackoffS = 1.0
	p2pReconnectMaxBackoffS = 60.0
	// p2pRetainedHoldCapS is _RETAINED_HOLD_CAP_S (p2p/manager.py:74-81@3b3ffc97): the longest a
	// reaped session's still-running transfer keeps its source pins.
	p2pRetainedHoldCapS = 30.0
	// p2pDrainRounds bounds DrainJobs. vLLM's drain_jobs polls until no session has work, which
	// waits forever on work only a peer can end (its messages are delivered between calls).
	p2pDrainRounds = 10000
)

// P2PConfig is a secondary tier of type "p2p": its keys in secondary_tiers
// (P2PSecondaryTierManager.__init__, p2p/manager.py:249-441@3b3ffc97), what the spec hands it, and the
// VLLM_P2P_* environment it reads.
type P2PConfig struct {
	// Now is time.monotonic: the virtual time, which every p2p deadline runs on.
	Now func() float64
	// LocalID is "host:port", the control identity peers dial back (:348).
	LocalID string
	// BlockBytes is the primary tier's bytes per chunk (primary_kv_view.strides[0]).
	BlockBytes int64
	// UnboundStoreTimeoutS is unbound_store_timeout_s (default 60, :241); it must be positive.
	UnboundStoreTimeoutS float64
	// HashSeed is the prefix-cache hash seed the handshake compares (get_none_hash_seed).
	HashSeed string
	// The environment (vllm/envs.py:236-238): VLLM_P2P_MAX_PEERS (128),
	// VLLM_P2P_HANDSHAKE_TIMEOUT_S (30) and VLLM_P2P_IDLE_TIMEOUT_S (300). Zero takes vLLM's default.
	MaxPeers, HandshakeTimeoutS, IdleTimeoutS int
	// IdleReapOff is VLLM_P2P_IDLE_TIMEOUT_S <= 0, which turns the idle reap off.
	IdleReapOff bool
	// TransferStallTimeoutS is VLLM_P2P_TRANSFER_STALL_TIMEOUT_S (vllm/envs.py@3b3ffc97, default
	// 20, 491067f445): the seconds a WRITE may stay in flight before its peer is faulted. Zero
	// takes the default; StallCheckOff is a value <= 0, which turns the check off.
	TransferStallTimeoutS float64
	StallCheckOff         bool
}

// srcInfo is P2PSourceInfo (p2p/manager.py:150-156@3b3ffc97): this request fetches from a peer.
type srcInfo struct {
	kvID, peer string
	probe      bool // remote_kv_source (symmetric); false for remote_prefiller (P/D)
}

// dstInfo is P2PDestInfo (p2p/manager.py:159-168@3b3ffc97): a peer fetches this request's blocks. kvID "" is a
// remote_decoder block without an id, which still marks the request remote-decode.
type dstInfo struct{ kvID string }

func roleParams(params map[string]any, name string) (map[string]any, bool) {
	if len(params) == 0 {
		return nil, false
	}
	v, ok := params[name]
	if !ok || v == nil {
		return nil, false
	}
	m, _ := v.(map[string]any)
	return m, true
}

func truthyStr(v any) string {
	switch x := v.(type) {
	case string:
		return x
	case float64:
		if x == 0 {
			return ""
		}
		return strconv.FormatFloat(x, 'f', -1, 64)
	case int:
		if x == 0 {
			return ""
		}
		return strconv.Itoa(x)
	case json.Number:
		// The engine decodes a request's kv_transfer_params with UseNumber (requestParams), so a
		// port or an id that is a number reaches here as its source text. Python's truthiness
		// reads 0 as false, 0.0 included.
		if f, err := x.Float64(); err != nil || f == 0 {
			return ""
		}
		return x.String()
	}
	return ""
}

// parseSource is _parse_source (p2p/manager.py:171-189@3b3ffc97). vLLM parses kv_transfer_params once in on_new_request
// and caches the result on the request context (_annotate_req_context); the parse depends only on
// the params, so the port parses them where it reads them.
func parseSource(params map[string]any) *srcInfo {
	role, ok := roleParams(params, "remote_prefiller")
	probe := false
	if !ok {
		role, ok = roleParams(params, "remote_kv_source")
		probe = true
	}
	if !ok || len(role) == 0 {
		return nil
	}
	host, port := truthyStr(role["remote_host"]), truthyStr(role["remote_port"])
	id := truthyStr(role["kv_request_id"])
	if host == "" || port == "" || id == "" {
		return nil
	}
	return &srcInfo{kvID: id, peer: host + ":" + port, probe: probe}
}

// parseDest is _parse_dest (p2p/manager.py:192-198@3b3ffc97).
func parseDest(params map[string]any) *dstInfo {
	role, ok := roleParams(params, "remote_decoder")
	if !ok {
		return nil
	}
	return &dstInfo{kvID: truthyStr(role["kv_request_id"])}
}

// unboundBatch is _UnboundStoreBatch (p2p/manager.py:210-223@3b3ffc97): a store parked until a fetch binds its id.
type unboundBatch struct {
	job         int
	keys        []Key
	blockIDs    []int
	submittedAt float64
}

type backoff struct{ wait, retryAt float64 }

// fetchingReq is _FetchingRequest (p2p/manager.py:201-207@3b3ffc97): an unfinished consumer
// request, kept for its lookups. pdFetchSubmitted survives the decoder's preemptions.
type fetchingReq struct {
	source           srcInfo
	pdFetchSubmitted bool
}

// P2PTier is P2PSecondaryTierManager (p2p/manager.py:226-1381@3b3ffc97): KV shared between instances. Each
// remote peer has one session carrying both directions. A P/D decoder's lookups HIT at once and
// its promotion fetches from the prefiller, whose stores are parked until that fetch binds them; a
// symmetric consumer probes the peer, which answers from its own tiers through the parent.
//
// The tier decides and moves no bytes: its control messages go over a P2PControl and its WRITEs
// over a P2PData, both the host's, and every deadline reads cfg.Now.
//
// vLLM iterates several sets in PYTHONHASHSEED order (the client's active loads and flush list,
// the server's serve list, a lookup's pending keys); the port iterates them in insertion order,
// and its sets of small ids in ascending order (see intSet). No sequence depends on these orders.
// Shutdown (shutdown, :1074-1127) is not ported.
type P2PTier struct {
	cfg     P2PConfig
	now     func() float64
	data    P2PData
	control P2PControl

	sessions         omap[string, *p2pSession]
	reconnectBackoff omap[string, backoff]
	dataPlaneFaults  map[string]int
	kvToSession      omap[string, *p2pSession]
	unboundStores    omap[string, []unboundBatch]
	reapedStores     omap[string, float64]
	finished         []JobResult
	failedReqIDs     map[string]bool
	// fetching is _fetching (:426-429@3b3ffc97): req_id → the consumer request, from
	// on_new_request until on_request_finished.
	fetching        map[string]*fetchingReq
	failedServeCtxs []*ReqContext
	reaped          []*p2pSession
	// retained is _retained (p2p/manager.py:438-441@3b3ffc97): transfer id → the transfers of
	// reaped sessions that may still be writing; see pollRetained.
	retained             omap[int, retainedXfer]
	retainedForceRelease int
}

// retainedXfer is a value of _retained: the reaped peer, the store jobs the transfer reads, and
// when it was retained.
type retainedXfer struct {
	peer string
	jobs intSet
	at   float64
}

// NewP2PTier builds a p2p tier over the host's control and data transports.
func NewP2PTier(cfg P2PConfig, control P2PControl, data P2PData) *P2PTier {
	if !(cfg.UnboundStoreTimeoutS > 0) {
		if cfg.UnboundStoreTimeoutS != 0 {
			panic(fmt.Sprintf("tiering: unbound_store_timeout_s must be a positive number, got %v", cfg.UnboundStoreTimeoutS))
		}
		cfg.UnboundStoreTimeoutS = p2pUnboundStoreTimeoutS
	}
	if cfg.MaxPeers == 0 {
		cfg.MaxPeers = 128
	}
	if cfg.HandshakeTimeoutS == 0 {
		cfg.HandshakeTimeoutS = 30
	}
	if cfg.TransferStallTimeoutS == 0 && !cfg.StallCheckOff {
		cfg.TransferStallTimeoutS = 20
	}
	if cfg.IdleTimeoutS == 0 && !cfg.IdleReapOff {
		cfg.IdleTimeoutS = 300
	}
	if cfg.Now == nil {
		panic("tiering: a p2p tier needs the virtual clock (P2PConfig.Now)")
	}
	return &P2PTier{cfg: cfg, now: cfg.Now, data: data, control: control, dataPlaneFaults: map[string]int{},
		failedReqIDs: map[string]bool{}, fetching: map[string]*fetchingReq{}}
}

func (t *P2PTier) Type() string           { return "p2p" }
func (t *P2PTier) Medium() Medium         { return MediumNone }
func (t *P2PTier) Locality() Locality     { return LocalityNone }
func (t *P2PTier) HitSource() string      { return "P2P" } // CacheHitSource.P2P (:229)
func (t *P2PTier) BlockBytes() int64      { return t.cfg.BlockBytes }
func (t *P2PTier) Backpressure() Detector { return nil }  // refused for p2p (:291-304)
func (t *P2PTier) OffThreadPolling() bool { return true } // :230
func (t *P2PTier) TakeEvents() []Event    { return nil }

// HasPendingWork is has_pending_work (p2p/manager.py:743-752@3b3ffc97): peer-originated work,
// not idle polling. The manager never asks it while the tier is polled off-thread
// (manager.py:1744-1750@3b3ffc97).
func (t *P2PTier) HasPendingWork() bool {
	if len(t.finished) > 0 || len(t.failedServeCtxs) > 0 || t.unboundStores.len() > 0 {
		return true
	}
	for _, s := range t.sessions.values() {
		if s.hasPendingWork() {
			return true
		}
	}
	return false
}

// Lookup is lookup (p2p/manager.py:447-480@3b3ffc97): MISS for a request that is no open
// consumer or has failed; a symmetric consumer's probe RETRYs until the peer answers; a P/D
// decoder HITs until its fetch is submitted. vLLM's _request_is_ready gate (:449) always passes:
// every port tier is ready once built (async_init off).
func (t *P2PTier) Lookup(k Key, c *ReqContext) Lookup {
	req, ok := t.fetching[c.ReqID]
	if !ok {
		return Miss
	}
	src := req.source
	if t.failedReqIDs[src.kvID] {
		return Miss
	}
	if src.probe {
		// Until the peer acks the handshake, prefill locally (8b286ac2b4, vLLM PR 64501).
		s, ok := t.sessions.get(src.peer)
		if !ok || !s.sendReady {
			return Miss
		}
		switch s.registerLookup(src.kvID, k) {
		case probeHit:
			return Hit
		case probeMiss:
			return Miss
		}
		return Retry
	}
	// P/D stores bind to round 0: a later fetch, after a preemption or a partial promotion,
	// could not be supplied (:476-479).
	if req.pdFetchSubmitted {
		return Miss
	}
	return Hit
}

// OnNewRequest is on_new_request (p2p/manager.py:482-516@3b3ffc97): a consumer is kept for its
// lookups and opens its session to the producer, and a producer for a remote decoder with an id
// asks for REQUEST_LEVEL. The not-ready branch (:501-506, _skipped_prefill_ids) is unreachable:
// every port tier is ready once built.
func (t *P2PTier) OnNewRequest(c *ReqContext) TierRequest {
	if src := parseSource(c.Params); src != nil {
		t.fetching[c.ReqID] = &fetchingReq{source: *src}
		if t.getOrCreateSession(src.peer) == nil {
			t.failedReqIDs[src.kvID] = true
		}
	}
	dst := parseDest(c.Params)
	if dst != nil && dst.kvID != "" {
		return TierRequest{Policy: RequestLevel, ReceivesStores: true}
	}
	// A request without a remote decoder has no destination for its stored chunks.
	return TierRequest{Policy: ChunkLevel, ReceivesStores: dst != nil}
}

var _ Tier = (*P2PTier)(nil)

// OnRequestFinished is on_request_finished (p2p/manager.py:518-579@3b3ffc97). Each role finishes
// on its own session: the consumer role on the producer's session, where a P/D consumer that
// submitted no fetch also sends the terminal fetch that releases the prefiller's parked stores;
// the producer role on the session its id is bound to, unless that is the same session and id.
func (t *P2PTier) OnRequestFinished(c *ReqContext) {
	req := t.fetching[c.ReqID]
	delete(t.fetching, c.ReqID)
	src, dst := parseSource(c.Params), parseDest(c.Params)
	srcID, dstID := "", ""
	if src != nil {
		srcID = src.kvID
	}
	if dst != nil {
		dstID = dst.kvID
	}
	if srcID == "" && dstID == "" {
		return
	}
	if srcID != "" {
		delete(t.failedReqIDs, srcID)
	}
	if dstID != "" && dstID != srcID {
		delete(t.failedReqIDs, dstID)
	}
	var srcSession *p2pSession
	if src != nil {
		if s, ok := t.sessions.get(src.peer); ok {
			srcSession = s
			// A submitted P/D fetch closes its own round; symmetric consumers send their terminal
			// in the client's finish.
			s.finishRequest(srcID, !src.probe && (req == nil || !req.pdFetchSubmitted))
		}
	}
	if dstID != "" {
		if s, ok := t.kvToSession.pop(dstID); ok && (s != srcSession || dstID != srcID) {
			s.finishRequest(dstID, false)
		}
	}
}

// SubmitStore is submit_store (p2p/manager.py:581-659@3b3ffc97): a store for no remote decoder succeeds at once; one for
// a reaped id fails; one whose id a fetch has bound goes to that session; the rest are parked.
func (t *P2PTier) SubmitStore(j *TransferJob) {
	if len(j.Keys) != len(j.ChunkIDs) {
		panic("tiering: a p2p store job's keys and chunk ids differ in length")
	}
	dst := parseDest(j.Req.Params)
	switch {
	case dst == nil:
		t.finished = append(t.finished, JobResult{ID: j.ID, Success: true})
		return
	case dst.kvID == "":
		t.finished = append(t.finished, JobResult{ID: j.ID})
		return
	case t.reapedStores.has(dst.kvID):
		t.finished = append(t.finished, JobResult{ID: j.ID})
		return
	}
	keys, ids := append([]Key(nil), j.Keys...), append([]int(nil), j.ChunkIDs...)
	if s, ok := t.kvToSession.get(dst.kvID); ok {
		s.addStoredBlocks(dst.kvID, keys, ids, j.ID)
		return
	}
	b, _ := t.unboundStores.get(dst.kvID)
	t.unboundStores.set(dst.kvID, append(b, unboundBatch{job: j.ID, keys: keys, blockIDs: ids, submittedAt: t.now()}))
}

// SubmitLoad is submit_load (p2p/manager.py:661-730@3b3ffc97).
func (t *P2PTier) SubmitLoad(j *TransferJob) {
	if !j.Materialize() {
		// The promotion could not claim its chunks (p2p/manager.py:664-672@3b3ffc97).
		t.finished = append(t.finished, JobResult{ID: j.ID, Success: true})
		return
	}
	src := parseSource(j.Req.Params)
	if src == nil {
		t.finished = append(t.finished, JobResult{ID: j.ID})
		return
	}
	if len(j.Keys) == 0 {
		t.finished = append(t.finished, JobResult{ID: j.ID, Success: true})
		return
	}
	s, ok := t.sessions.get(src.peer)
	if !ok {
		t.finished = append(t.finished, JobResult{ID: j.ID})
		t.failedReqIDs[src.kvID] = true
		return
	}
	s.requestBlocks(j.ID, src.kvID, j.Keys, j.ChunkIDs)
	if req, ok := t.fetching[j.Req.ReqID]; ok && !src.probe {
		req.pdFetchSubmitted = true // :728-730
	}
}

// FinishedJobs is get_finished_jobs (p2p/manager.py:732-741@3b3ffc97): one polling sweep, then what has accumulated.
func (t *P2PTier) FinishedJobs() []JobResult {
	t.pollOnce(false)
	out := t.finished
	t.finished = nil
	return out
}

// DrainJobs is drain_jobs (p2p/manager.py:754-797@3b3ffc97). Every parked store fails at once
// (_reap_unbound_stores(force=True), :777), no id stays bound to a session (:778), and each
// session withdraws its queued stores (:780) and aborts its inbound loads (:781). Then it polls,
// draining, until nothing is retained and no session has a load or WRITE outstanding (:783-797).
// vLLM returns first if the tier is not ready (:774-775); every port tier is ready once built.
// Inside the drain the host ends each WRITE whose state is checked (P2PData.SetDraining).
func (t *P2PTier) DrainJobs() {
	t.data.SetDraining(true)
	defer t.data.SetDraining(false)
	t.reapUnboundStores(true)
	t.kvToSession.clear()
	for _, s := range t.sessions.values() {
		t.drainSessionStores(s, nil)
		s.abortLoads()
	}
	for i := 0; ; i++ {
		t.pollOnce(true)
		pending := t.retained.len() > 0
		for _, s := range t.sessions.values() {
			pending = pending || s.hasPendingWork()
		}
		if !pending {
			return
		}
		if i >= p2pDrainRounds {
			panic("tiering: p2p drain_jobs waits on work only a peer can end; vLLM would block here")
		}
	}
}

// drainSessionStores is _drain_session_stores (p2p/manager.py:799-809@3b3ffc97): the session's
// queued stores of the ids (nil is all) fail, and each P/D id that cannot resume is reaped and
// unbound.
func (t *P2PTier) drainSessionStores(s *p2pSession, ids []string) {
	stores, reaped := s.drainStores(ids)
	for _, x := range stores {
		t.finished = append(t.finished, JobResult{ID: x.jobID, Success: x.ok})
	}
	now := t.now()
	for _, id := range reaped {
		t.reapedStores.set(id, now)
		t.kvToSession.pop(id)
	}
}

// ServeExternal is serve_external_requests (p2p/manager.py:811-827@3b3ffc97): the synthetic requests a reaped session
// ReportDemand is report_demand (p2p/manager.py:829-833@3b3ffc97): each reaped and live session's
// server reports the keys its peers demanded.
func (t *P2PTier) ReportDemand(p Parent) {
	for _, s := range append(t.reaped, t.sessions.values()...) {
		s.server.reportDemand(p)
	}
	t.reaped = nil
}

// left are released first, then every session answers its peer's lookups.
func (t *P2PTier) ServeExternal(p Parent) {
	if len(t.failedServeCtxs) > 0 {
		for _, c := range t.failedServeCtxs {
			p.OnRequestFinished(c)
		}
		t.failedServeCtxs = nil
	}
	for _, s := range t.sessions.values() {
		s.serveExternal(p)
	}
}

// OnScheduleEnd is on_schedule_end (p2p/manager.py:835-841@3b3ffc97): each session sends the step's probes.
func (t *P2PTier) OnScheduleEnd(ScheduleEnd) {
	for _, s := range t.sessions.values() {
		s.flushPendingLookups()
	}
}

func (t *P2PTier) newSession(peer string, conn P2PConn) *p2pSession {
	stallS := t.cfg.TransferStallTimeoutS
	if t.cfg.StallCheckOff {
		stallS = 0
	}
	return newP2PSession(peer, t.cfg.LocalID, t.data, t.cfg.HashSeed, float64(t.cfg.HandshakeTimeoutS), stallS, t.now, conn)
}

// getOrCreateSession is _get_or_create_session (p2p/manager.py:853-906@3b3ffc97): nil is no session (a reconnect backoff,
// the peer limit, or a failed connect).
func (t *P2PTier) getOrCreateSession(peer string) *p2pSession {
	if s, ok := t.sessions.get(peer); ok {
		return s
	}
	if t.reconnectWait(peer) > 0 || t.retainedPeer(peer) {
		return nil
	}
	if t.sessions.len() >= t.cfg.MaxPeers {
		return nil
	}
	conn, err := t.control.Connect(peer)
	if err != nil {
		return nil
	}
	s := t.newSession(peer, conn)
	t.sessions.set(peer, s)
	return s
}

// acceptNewPeers is _accept_new_peers (p2p/manager.py:908-972@3b3ffc97).
func (t *P2PTier) acceptNewPeers(conns []P2PConn) {
	for _, conn := range conns {
		if t.sessions.len() >= t.cfg.MaxPeers {
			conn.Close()
			continue
		}
		if t.reconnectWait(conn.PeerID()) > 0 {
			// Inside a reconnect backoff the peer is told at once (:800-805).
			_ = conn.Send(P2PMsg{Type: p2pDisconnect})
			conn.Close()
			continue
		}
		if t.retainedPeer(conn.PeerID()) {
			// Its reaped session's transfers are still running (:942-952@3b3ffc97).
			_ = conn.Send(P2PMsg{Type: p2pDisconnect})
			conn.Close()
			continue
		}
		if t.sessions.has(conn.PeerID()) {
			conn.Close() // a duplicate connection (:807-809)
			continue
		}
		t.sessions.set(conn.PeerID(), t.newSession(conn.PeerID(), conn))
	}
}

// teardown is the reap common to _reap_dead_sessions and _reap_idle_sessions (p2p/manager.py:974-1027, 1168-1215@3b3ffc97).
func (t *P2PTier) teardown(peer string) *p2pSession {
	s, _ := t.sessions.pop(peer)
	// Its queued demands are reported yet (_reaped_sessions, p2p/manager.py:989@3b3ffc97).
	t.reaped = append(t.reaped, s)
	for _, id := range t.kvToSession.keys() {
		if b, _ := t.kvToSession.get(id); b == s {
			t.kvToSession.pop(id)
		}
	}
	jobs, ids, stores, serves, retained := s.close()
	for _, j := range jobs {
		t.finished = append(t.finished, JobResult{ID: j})
	}
	for _, j := range stores {
		t.finished = append(t.finished, JobResult{ID: j})
	}
	t.retain(peer, retained)
	for _, id := range ids {
		t.failedReqIDs[id] = true
	}
	t.failedServeCtxs = append(t.failedServeCtxs, serves...)
	t.data.RemoveRemotePeer(peer)
	return s
}

// reapDeadSessions is _reap_dead_sessions (p2p/manager.py:974-1027@3b3ffc97): a data-plane fault also schedules a
// reconnect backoff.
func (t *P2PTier) reapDeadSessions() {
	var dead []string
	for _, p := range t.sessions.keys() {
		if s, _ := t.sessions.get(p); s.connected && !s.alive() {
			dead = append(dead, p)
		}
	}
	for _, p := range dead {
		fault := ""
		if s, _ := t.sessions.get(p); s != nil {
			fault = s.dataPlaneFault()
		}
		t.teardown(p)
		if fault != "" {
			t.dataPlaneFaults[p]++
			t.scheduleReconnectBackoff(p)
		}
	}
}

// retain is _retain (p2p/manager.py:1029-1043@3b3ffc97): hold a reaped session's still-running
// transfers and their pins.
func (t *P2PTier) retain(peer string, retained omap[int, intSet]) {
	if retained.len() == 0 {
		return
	}
	now := t.now()
	for _, tid := range retained.keys() {
		jobs, _ := retained.get(tid)
		t.retained.set(tid, retainedXfer{peer: peer, jobs: jobs, at: now})
	}
}

// pollRetained is _poll_retained (p2p/manager.py:1045-1077@3b3ffc97): unpin retained transfers
// once they stop, or at the hold cap. A store job is failed only once no retained transfer reads it.
func (t *P2PTier) pollRetained() {
	if t.retained.len() == 0 {
		return
	}
	released := t.data.PollRetired()
	isReleased := intSet{}
	for _, tid := range released {
		isReleased[tid] = true
	}
	deadline := t.now() - p2pRetainedHoldCapS
	var expired []int
	for _, tid := range t.retained.keys() {
		if r, _ := t.retained.get(tid); r.at <= deadline && !isReleased[tid] {
			expired = append(expired, tid)
		}
	}
	if len(expired) > 0 {
		t.data.ForceReleaseRetired(expired)
		t.retainedForceRelease += len(expired)
	}
	jobs := intSet{}
	for _, tid := range append(released, expired...) {
		if r, ok := t.retained.pop(tid); ok {
			for j := range r.jobs {
				jobs[j] = true
			}
		}
	}
	still := t.retainedJobIDs()
	for _, j := range jobs.sorted() {
		if !still[j] {
			t.finished = append(t.finished, JobResult{ID: j})
		}
	}
}

// retainedJobIDs is _retained_job_ids (p2p/manager.py:1079-1080@3b3ffc97).
func (t *P2PTier) retainedJobIDs() intSet {
	out := intSet{}
	for _, r := range t.retained.values() {
		for j := range r.jobs {
			out[j] = true
		}
	}
	return out
}

// retainedPeer is _retained_peer (p2p/manager.py:1082-1091@3b3ffc97): whether a reaped session of
// peer still has running transfers. The peer stays out until they stop, at most the hold cap.
func (t *P2PTier) retainedPeer(peer string) bool {
	for _, r := range t.retained.values() {
		if r.peer == peer {
			return true
		}
	}
	return false
}

// scheduleReconnectBackoff is _schedule_reconnect_backoff (p2p/manager.py:1093-1111@3b3ffc97): 0 for a first fault, then
// doubling from 1 s to 60 s while each fault follows the previous wait's end by at most 60 s.
func (t *P2PTier) scheduleReconnectBackoff(peer string) float64 {
	now := t.now()
	for _, p := range t.reconnectBackoff.keys() {
		if b, _ := t.reconnectBackoff.get(p); now-b.retryAt > p2pReconnectMaxBackoffS {
			t.reconnectBackoff.pop(p)
		}
	}
	wait := 0.0
	if prev, ok := t.reconnectBackoff.get(peer); ok {
		wait = min(max(2*prev.wait, p2pReconnectMinBackoffS), p2pReconnectMaxBackoffS)
	}
	t.reconnectBackoff.set(peer, backoff{wait: wait, retryAt: now + wait})
	return wait
}

// reconnectWait is _reconnect_wait (p2p/manager.py:1113-1115@3b3ffc97).
func (t *P2PTier) reconnectWait(peer string) float64 {
	b, ok := t.reconnectBackoff.get(peer)
	if !ok {
		return 0
	}
	return b.retryAt - t.now()
}

// reapUnboundStores is _reap_unbound_stores (p2p/manager.py:1117-1166@3b3ffc97): parked stores no
// fetch bound within the timeout fail, and their id is remembered as reaped for the retention;
// force fails every parked store whatever its age (drain_jobs, :1145).
func (t *P2PTier) reapUnboundStores(force bool) {
	now := t.now()
	if t.reapedStores.len() > 0 {
		keep := now - p2pReapedIDRetentionS
		for _, id := range t.reapedStores.keys() {
			if at, _ := t.reapedStores.get(id); at <= keep {
				t.reapedStores.pop(id)
			}
		}
	}
	if t.unboundStores.len() == 0 {
		return
	}
	deadline := now - t.cfg.UnboundStoreTimeoutS
	var expired []string
	for _, id := range t.unboundStores.keys() {
		if b, _ := t.unboundStores.get(id); len(b) > 0 && (force || b[0].submittedAt <= deadline) {
			expired = append(expired, id)
		}
	}
	for _, id := range expired {
		b, _ := t.unboundStores.pop(id)
		t.reapedStores.set(id, now)
		for _, x := range b {
			t.finished = append(t.finished, JobResult{ID: x.job})
		}
	}
}

// reapIdleSessions is _reap_idle_sessions (p2p/manager.py:1168-1215@3b3ffc97): idle sessions are evicted only once the
// free peer slots are down to the headroom.
func (t *P2PTier) reapIdleSessions() {
	if t.cfg.IdleReapOff || t.cfg.IdleTimeoutS <= 0 {
		return
	}
	headroom := min(p2pIdleReapHeadroom, max(0, t.cfg.MaxPeers-1))
	if t.sessions.len() < t.cfg.MaxPeers-headroom {
		return
	}
	deadline := t.now() - float64(t.cfg.IdleTimeoutS)
	var idle []string
	for _, p := range t.sessions.keys() {
		if s, _ := t.sessions.get(p); !s.hasPendingWork() && s.lastActivityAt <= deadline {
			idle = append(idle, p)
		}
	}
	for _, p := range idle {
		t.teardown(p)
	}
}

// pollOnce is _poll_once (p2p/manager.py:1221-1310@3b3ffc97): accept new peers, poll every session, bind each fetched id
// to its session (replaying its parked stores), then the reaps. Draining (drain_jobs), a fetched id
// is not bound: the session's queued stores for it are withdrawn instead
// (p2p/manager.py:1265-1268@3b3ffc97).
func (t *P2PTier) pollOnce(draining bool) {
	t.acceptNewPeers(t.control.Poll())
	for _, s := range t.sessions.values() {
		r := s.poll()
		for _, l := range r.loads {
			t.finished = append(t.finished, JobResult{ID: l.jobID, Success: l.ok, DeferredRelease: l.release})
			if !l.ok && !l.requestFinished {
				t.failedReqIDs[l.kvID] = true
			}
		}
		for _, x := range r.stores {
			t.finished = append(t.finished, JobResult{ID: x.jobID, Success: x.ok})
		}
		if draining {
			if len(r.fetchIDs) > 0 {
				t.drainSessionStores(s, r.fetchIDs)
			}
			continue
		}
		for _, id := range r.fetchIDs {
			if r.terminalFetchIDs[id] {
				// A terminal fetch (no block indexes): the consumer needs none of this id's blocks,
				// so its later stores fail rather than park (p2p/manager.py:1275-1282@3b3ffc97).
				t.reapedStores.set(id, t.now())
				t.kvToSession.pop(id)
				b, _ := t.unboundStores.pop(id)
				for _, x := range b {
					t.finished = append(t.finished, JobResult{ID: x.job})
				}
				continue
			}
			if t.reapedStores.has(id) {
				// A fetch for a reaped id is answered at once with a failure, and the id stays
				// unbound (:1042-1059).
				s.finishRequest(id, false)
				b, _ := t.unboundStores.pop(id)
				for _, x := range b {
					t.finished = append(t.finished, JobResult{ID: x.job})
				}
				continue
			}
			t.kvToSession.set(id, s)
			b, _ := t.unboundStores.pop(id)
			for _, x := range b {
				s.addStoredBlocks(id, x.keys, x.blockIDs, x.job)
			}
		}
	}
	t.reapDeadSessions()
	t.reapUnboundStores(false)
	t.reapIdleSessions()
	t.pollRetained()
}
