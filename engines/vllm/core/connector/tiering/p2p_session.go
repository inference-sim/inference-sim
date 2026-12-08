// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/kv_offload/tiering/p2p/session/session.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).

package tiering

import "fmt"

// p2pPeerFaultDrainS is _PEER_FAULT_DRAIN_S (session.py:69@3b3ffc97): how long a data-plane fault
// waits for in-flight WRITEs before it disconnects.
const p2pPeerFaultDrainS = 10.0

// sessionPoll is SessionPollResult (session/session.py:72-86@3b3ffc97).
type sessionPoll struct {
	loads    []loadResult
	stores   []storeResult
	fetchIDs []string
	// terminalFetchIDs are the ids whose last fetch this poll carried no block indexes
	// (terminal_fetch_ids, session.py:86@3b3ffc97).
	terminalFetchIDs map[string]bool
}

// p2pSession is P2PSession (session/session.py:109-819@3b3ffc97): one peer's connection, with the client role (this
// instance loads from the peer) and the server role (it serves the peer) on it.
type p2pSession struct {
	peer, local string
	data        P2PData
	blockLen    int64
	hashSeed    string
	handshakeS  float64
	now         func() float64

	conn      P2PConn
	sendReady bool
	queued    []P2PMsg
	// deathReason is the first cause _mark_dead recorded; "" is none.
	deathReason   string
	peerFaultAt   float64
	peerFaultSeen bool
	// abortAckFault is _abort_ack_fault (16777da347 #64256); "" is None.
	abortAckFault  string
	connectedAt    float64
	connected      bool
	lastActivityAt float64
	newFetchIDs    []string
	// terminalFetchIDs is _terminal_fetch_ids (session.py:166@3b3ffc97).
	terminalFetchIDs map[string]bool
	pendingReg       P2PRegistration

	client *p2pClient
	server *p2pServer
}

// newP2PSession is P2PSession.__init__ (session/session.py:127-183@3b3ffc97) with a connection: attach_connection
// sends this side's ConnectMsg at once.
func newP2PSession(peer, local string, data P2PData, hashSeed string, handshakeS, stallS float64, now func() float64,
	conn P2PConn) *p2pSession {
	s := &p2pSession{peer: peer, local: local, data: data, blockLen: data.BlockLen(), hashSeed: hashSeed,
		handshakeS: handshakeS, now: now, lastActivityAt: now()}
	s.client = &p2pClient{peer: peer, send: s.send, now: now}
	s.server = &p2pServer{peer: peer, data: data, send: s.send, now: now, stallTimeoutS: stallS}
	if conn != nil {
		s.attach(conn)
	}
	return s
}

// alive is alive (session/session.py:189-193@3b3ffc97): a session without a connection counts as alive.
func (s *p2pSession) alive() bool { return s.conn == nil || s.conn.Alive() }

// hasPendingWork is has_pending_work (session/session.py:204-211@3b3ffc97).
func (s *p2pSession) hasPendingWork() bool {
	return s.pendingReg != nil || s.client.hasActiveLoads() || s.server.hasInflight()
}

// attach is attach_connection (session/session.py:243-255@3b3ffc97).
func (s *p2pSession) attach(conn P2PConn) {
	if s.conn != nil {
		panic(fmt.Sprintf("tiering: p2p session %s already connected", s.peer))
	}
	s.conn = conn
	now := s.now()
	s.connectedAt, s.connected, s.lastActivityAt = now, true, now
	// _send_connect (session/session.py:754-768@3b3ffc97). A fresh connection is alive, so the send does not fail.
	_ = s.conn.Send(P2PMsg{Type: p2pConnect, PeerID: s.local, AgentMetadata: s.data.AgentMetadata(),
		BaseAddr: s.data.BaseAddr(), NumBlocks: s.data.NumBlocks(), BlockLen: s.data.BlockLen(),
		Fingerprint: s.data.Fingerprint(), HashSeed: s.hashSeed})
}

func (s *p2pSession) requestBlocks(job int, id string, keys []Key, blockIDs []int) {
	s.client.requestBlocks(job, id, keys, blockIDs)
}

func (s *p2pSession) addStoredBlocks(id string, keys []Key, blockIDs []int, job int) {
	s.server.addStoredBlocks(id, keys, blockIDs, job, 0, false)
}

// finishRequest is finish_request (session/session.py:289-299@3b3ffc97).
func (s *p2pSession) finishRequest(id string, notifyPeer bool) {
	s.client.finish(id, notifyPeer)
	s.server.finish(id)
}

// drainStores is drain_stores (session/session.py:283-287@3b3ffc97).
func (s *p2pSession) drainStores(ids []string) ([]storeResult, []string) {
	return s.server.drainStores(ids)
}

// abortLoads is abort_loads (session/session.py:301-303@3b3ffc97).
func (s *p2pSession) abortLoads() { s.client.abortLoads() }

// dataPlaneFault is data_plane_fault (session.py@3b3ffc97): the transport's peer fault, or an AbortAck
// that never arrived; "" is None.
func (s *p2pSession) dataPlaneFault() string {
	if s.server.peerFault != "" {
		return s.server.peerFault
	}
	return s.abortAckFault
}

// escalateAbortAckTimeout is _escalate_abort_ack_timeout (session.py@3b3ffc97): the peer is faulted once
// one of its AbortAcks times out.
func (s *p2pSession) escalateAbortAckTimeout() {
	if !s.client.hasExpiredAbortAck || s.abortAckFault != "" {
		return
	}
	s.abortAckFault = "abort ack timed out"
	s.disconnect(s.abortAckFault)
}

func (s *p2pSession) registerLookup(id string, k Key) probe { return s.client.registerLookup(id, k) }
func (s *p2pSession) flushPendingLookups()                  { s.client.flushPendingLookups(s.sendReady) }
func (s *p2pSession) serveExternal(p Parent)                { s.server.serveExternal(p) }

// poll is poll (session/session.py:333-409@3b3ffc97): dispatch what arrived, release the ConnectAck once the peer's
// registration lands, then run the handshake, load, store, peer-fault and lookup deadlines.
func (s *p2pSession) poll() sessionPoll {
	if s.conn == nil {
		return sessionPoll{stores: s.server.timeoutPendingStoreJobs()}
	}
	msgs := s.conn.Recv()
	if len(msgs) > 0 {
		s.lastActivityAt = s.now()
	}
	for _, m := range msgs {
		s.onMessage(m)
	}
	s.pollRegistration()
	if !s.sendReady && s.conn.Alive() && s.connected && s.now()-s.connectedAt > s.handshakeS {
		s.markDead("handshake timed out")
	}
	loads := s.client.collectResults()
	stores := s.server.collectResults()
	s.server.drainPendingAborts()
	s.escalatePeerFault()
	s.escalateAbortAckTimeout()
	if _, ok := s.client.expiredLookup(); ok {
		s.disconnect("lookup response timed out")
	}
	ids, terminal := s.newFetchIDs, s.terminalFetchIDs
	s.newFetchIDs, s.terminalFetchIDs = nil, nil
	return sessionPoll{loads: loads, stores: stores, fetchIDs: ids, terminalFetchIDs: terminal}
}

// close is close (session/session.py:411-450@3b3ffc97); retained is the server's (a1cfd2c1b5).
func (s *p2pSession) close() (failedJobs []int, failedIDs []string, failedStores []int, failedServes []*ReqContext,
	retained omap[int, intSet]) {
	if s.pendingReg != nil {
		s.pendingReg.Cancel()
		s.pendingReg = nil
	}
	failedJobs, failedIDs = s.client.close()
	failedStores, failedServes, retained = s.server.close()
	if s.conn != nil {
		// A dead connection refuses the DisconnectMsg, as vLLM's suppressed send does.
		_ = s.conn.Send(P2PMsg{Type: p2pDisconnect})
		s.conn.Close()
		s.conn = nil
	}
	return failedJobs, failedIDs, failedStores, failedServes, retained
}

// onMessage is _on_message (session/session.py:456-486@3b3ffc97): a protocol violation disconnects the peer. vLLM
// also counts consecutive unexpected exceptions (internal bugs) and disconnects at five; the port
// panics on such a bug instead.
func (s *p2pSession) onMessage(m P2PMsg) {
	if err := s.dispatch(m); err != nil {
		s.disconnect(fmt.Sprintf("protocol error: malformed %q: %v", m.Type, err))
	}
}

// escalatePeerFault is _escalate_peer_fault (session/session.py:502-528@3b3ffc97). A stalled transfer
// would never drain, and teardown retains whatever is still running, so it does not wait (491067f445).
func (s *p2pSession) escalatePeerFault() {
	fault := s.server.peerFault
	if fault == "" || s.conn == nil || !s.conn.Alive() {
		return
	}
	now := s.now()
	if !s.peerFaultSeen {
		s.peerFaultSeen, s.peerFaultAt = true, now
	}
	if s.server.hasInflight() && !s.server.transferStalled && now-s.peerFaultAt < p2pPeerFaultDrainS {
		return
	}
	s.disconnect("data plane: " + fault)
}

// disconnect is _disconnect (session/session.py:551-556@3b3ffc97): a best-effort DisconnectMsg, then dead.
func (s *p2pSession) disconnect(reason string) {
	if s.conn != nil {
		_ = s.conn.Send(P2PMsg{Type: p2pDisconnect})
	}
	s.markDead(reason)
}

// markDead is _mark_dead (session/session.py:558-566@3b3ffc97).
func (s *p2pSession) markDead(reason string) {
	if s.conn == nil {
		return
	}
	if s.deathReason == "" {
		s.deathReason = reason
	}
	s.conn.MarkDead()
}

// dispatch is _dispatch_message (session/session.py:568-647@3b3ffc97). A message buffered behind the connection's
// death is dropped.
func (s *p2pSession) dispatch(m P2PMsg) error {
	if s.conn != nil && !s.conn.Alive() {
		return nil
	}
	switch m.Type {
	case p2pConnect:
		s.onConnect(m)
	case p2pConnectAck:
		s.onConnectAck()
	case p2pFetch:
		if err := s.server.onFetch(m.KVRequestID, m.Keys, m.BlockIndexes, m.RoundSeq); err != nil {
			return err
		}
		s.newFetchIDs = append(s.newFetchIDs, m.KVRequestID)
		// session.py:601-605@3b3ffc97.
		if len(m.BlockIndexes) > 0 {
			delete(s.terminalFetchIDs, m.KVRequestID)
		} else {
			if s.terminalFetchIDs == nil {
				s.terminalFetchIDs = map[string]bool{}
			}
			s.terminalFetchIDs[m.KVRequestID] = true
		}
	case p2pAbortFetch:
		s.server.onAbortFetch(m.KVRequestID, m.RoundSeq)
	case p2pTransferDone:
		s.client.onTransferDone(m.KVRequestID, m.Success, m.RoundSeq)
	case p2pAbortAck:
		if err := s.client.onAbortAck(m.KVRequestID, m.RoundSeq); err != nil {
			return err
		}
	case p2pLookup:
		s.server.onLookup(m.KVRequestID, m.Keys, m.RoundSeq)
	case p2pLookupResp:
		s.client.onLookupResp(m.KVRequestID, m.Keys, m.Hits)
	case p2pDisconnect:
		s.markDead("peer disconnected")
	}
	return nil
}

// onConnect is _on_connect (session/session.py:653-701@3b3ffc97): a compatible peer's registration starts, and its
// ConnectAck waits for it.
func (s *p2pSession) onConnect(m P2PMsg) {
	if s.sendReady || s.pendingReg != nil {
		s.disconnect("protocol error: duplicate connect after handshake")
		return
	}
	switch {
	case m.BlockLen != s.blockLen:
		s.markDead(fmt.Sprintf("rejected peer connect: block_len mismatch from %s", s.peer))
		return
	case s.data.Fingerprint() != "" && m.Fingerprint != "" && m.Fingerprint != s.data.Fingerprint():
		s.markDead(fmt.Sprintf("rejected peer connect: config fingerprint mismatch from %s", s.peer))
		return
	case m.HashSeed != s.hashSeed:
		s.markDead(fmt.Sprintf("rejected peer connect: hash seed mismatch from %s", s.peer))
		return
	}
	s.pendingReg = s.data.AddRemotePeerAsync(s.peer, m.AgentMetadata, m.BaseAddr, m.NumBlocks, m.BlockLen)
}

// pollRegistration is _poll_registration (session/session.py:703-736@3b3ffc97).
func (s *p2pSession) pollRegistration() {
	reg := s.pendingReg
	if reg == nil || !reg.Done() {
		return
	}
	s.pendingReg = nil
	if err := reg.Err(); err != nil {
		s.markDead("peer registration failed: " + err.Error())
		return
	}
	if s.conn != nil && s.conn.Alive() {
		s.doSend(P2PMsg{Type: p2pConnectAck, PeerID: s.local})
	}
}

// onConnectAck is _on_connect_ack (session/session.py:738-748@3b3ffc97): the queued messages go out.
func (s *p2pSession) onConnectAck() {
	s.sendReady = true
	for _, m := range s.queued {
		s.doSend(m)
	}
	s.queued = nil
}

// send is _send (session/session.py:770-781@3b3ffc97): messages wait for the peer's ConnectAck.
func (s *p2pSession) send(m P2PMsg) {
	if s.conn == nil || !s.sendReady {
		s.queued = append(s.queued, m)
		return
	}
	s.doSend(m)
}

// doSend is _do_send (session/session.py:783-819@3b3ffc97): a fetch the client retired or let expire is not
// sent, nor a terminal fetch that would close a newer live round; a failed send kills the connection.
func (s *p2pSession) doSend(m P2PMsg) {
	if s.conn == nil {
		return
	}
	if m.Type == p2pFetch && len(m.BlockIndexes) > 0 && (!s.conn.Alive() || !s.client.markFetchSent(m)) {
		return
	}
	if m.Type == p2pFetch && len(m.BlockIndexes) == 0 && !s.client.canSendTerminalFetch(m.KVRequestID) {
		return
	}
	if err := s.conn.Send(m); err != nil {
		s.markDead("send of " + m.Type + " failed")
		return
	}
	s.lastActivityAt = s.now()
}
