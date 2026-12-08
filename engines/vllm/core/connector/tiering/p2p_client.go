// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/kv_offload/tiering/p2p/session/client.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).

package tiering

import "fmt"

// The client role's deadlines (client.py:34-42@3b3ffc97), in seconds: a symmetric fetch (its probe
// confirmed every block) fails fast, a P/D fetch allows for a full prefill (9633997299 #63781).
const (
	p2pLoadTimeoutS     = 10.0
	pdLoadTimeoutS      = 30.0
	p2pAbortAckTimeoutS = 5.0
	p2pLookupTimeoutS   = 8.0
)

// probe is a symmetric lookup's outcome for one key: pending (None), hit (True) or miss (False).
type probe int

const (
	probePending probe = iota
	probeHit
	probeMiss
)

// inboundLoad is _InboundLoadState (session/client.py:45-65@3b3ffc97).
type inboundLoad struct {
	jobID       int
	submittedAt float64
	timeoutS    float64
	aborted     bool
	abortedAt   float64
	// release is set with abortedAt when the load is reported failed (16777da347 #64256): the peer
	// may still write its blocks, so their release waits on it.
	release *Release
	// ackExpired: its AbortAck timed out; only close() can release it now.
	ackExpired      bool
	requestFinished bool
	// pendingFetch is the FetchMsg not yet handed to the transport (5dcc7fb261 #64298), by its
	// sequence number; 0 is none.
	pendingFetch int
}

// clientReq is _ClientRequestState (session/client.py:68-107@3b3ffc97).
type clientReq struct {
	probes omap[Key, probe]
	unsent []Key
	// knownMisses are keys the peer answered MISS in a round a fetch has closed (f73f58869b #68660).
	knownMisses    map[Key]bool
	roundSeq       int
	probed         bool
	peerLookupOpen bool
	loads          omap[int, *inboundLoad]
}

// loadResult is LoadResult (session/client.py:110-119@3b3ffc97).
type loadResult struct {
	jobID           int
	kvID            string
	ok              bool
	release         *Release
	requestFinished bool
}

// p2pClient is ClientRole (session/client.py:138-710@3b3ffc97): the loads this instance fetches from one peer,
// and its symmetric probes.
type p2pClient struct {
	peer string
	send func(P2PMsg)
	now  func() float64

	requests omap[string, *clientReq]
	// flushPending and activeLoads are sets of ids (session/client.py:158-163@3b3ffc97), iterated in insertion order.
	flushPending    strSet
	activeLoads     strSet
	completedLoads  []loadResult
	lookupDeadlines omap[string, float64]
	// pendingAbortAcks are the aborts that still owe an ack after a TransferDone arrived first
	// (19d5513c31 #56471), with their abort time.
	pendingAbortAcks omap[abortKey, float64]
	// expiredAbortAck is the first abort whose ack timed out; sticky until close.
	expiredAbortAck    abortKey
	hasExpiredAbortAck bool
	fetchSeq           int
}

func (c *p2pClient) getOrCreate(id string) *clientReq {
	st, ok := c.requests.get(id)
	if !ok {
		st = &clientReq{knownMisses: map[Key]bool{}}
		c.requests.set(id, st)
	}
	return st
}

// maybePrune is _maybe_prune (session/client.py:186-203@3b3ffc97).
func (c *p2pClient) maybePrune(id string) {
	if st, ok := c.requests.get(id); ok && st.loads.len() == 0 && st.probes.len() == 0 && len(st.unsent) == 0 &&
		len(st.knownMisses) == 0 {
		c.requests.pop(id)
	}
}

// onLoadTerminal is _on_load_terminal (session/client.py:205-210@3b3ffc97).
func (c *p2pClient) onLoadTerminal(id string, st *clientReq) {
	if st.loads.len() > 0 {
		return
	}
	c.activeLoads.pop(id)
	c.maybePrune(id)
}

// abortLoad is _abort_load (session/client.py:212-234@3b3ffc97): AbortFetch, and the load reported failed now with
// its blocks' release deferred.
func (c *p2pClient) abortLoad(id string, round int, ld *inboundLoad) {
	c.send(P2PMsg{Type: p2pAbortFetch, KVRequestID: id, RoundSeq: round})
	ld.aborted, ld.abortedAt = true, c.now()
	ld.release = &Release{}
	c.completedLoads = append(c.completedLoads, loadResult{jobID: ld.jobID, kvID: id, release: ld.release,
		requestFinished: ld.requestFinished})
}

// abortLoads is abort_loads (session/client.py:236-247@3b3ffc97), for a cache reset.
func (c *p2pClient) abortLoads() {
	for _, id := range c.activeLoads.keys() {
		st, _ := c.requests.get(id)
		for _, round := range st.loads.keys() {
			if ld, _ := st.loads.get(round); !ld.aborted {
				c.abortLoad(id, round, ld)
			}
		}
	}
}

// hasActiveLoads is has_active_loads (session/client.py:249-252@3b3ffc97).
func (c *p2pClient) hasActiveLoads() bool {
	return c.activeLoads.len() > 0 || c.pendingAbortAcks.len() > 0
}

// expiredLookup is get_expired_lookup (session/client.py:254-260@3b3ffc97).
func (c *p2pClient) expiredLookup() (string, bool) {
	now := c.now()
	for _, id := range c.lookupDeadlines.keys() {
		if d, _ := c.lookupDeadlines.get(id); now >= d {
			return id, true
		}
	}
	return "", false
}

// requestBlocks is request_blocks (session/client.py:271-324@3b3ffc97): the FetchMsg that closes the current
// round. The fetch waits in the session's queue until the handshake, and is marked sent there.
func (c *p2pClient) requestBlocks(jobID int, id string, keys []Key, blockIDs []int) {
	st := c.getOrCreate(id)
	round := st.roundSeq
	st.roundSeq++
	c.fetchSeq++
	fetch := P2PMsg{Type: p2pFetch, KVRequestID: id, Keys: append([]Key(nil), keys...),
		BlockIndexes: append([]int(nil), blockIDs...), RoundSeq: round, fetchSeq: c.fetchSeq}
	timeout := pdLoadTimeoutS
	if st.probed {
		timeout = p2pLoadTimeoutS
	}
	st.loads.set(round, &inboundLoad{jobID: jobID, submittedAt: c.now(), timeoutS: timeout, pendingFetch: c.fetchSeq})
	c.activeLoads.set(id, struct{}{})
	st.peerLookupOpen = false
	c.send(fetch)
	// The assertions of :312-315: a symmetric fetch carries only confirmed probes.
	if st.probed && len(keys) > 0 {
		if st.probes.len() == 0 {
			panic(fmt.Sprintf("tiering: symmetric fetch for %s has keys but no probes", id))
		}
		for _, k := range keys {
			if p, _ := st.probes.get(k); p != probeHit {
				panic(fmt.Sprintf("tiering: symmetric fetch for %s carries a key no probe confirmed", id))
			}
		}
	}
	// A MISS is kept for the rest of the request; keys not yet sent go out under the next round.
	for _, k := range st.probes.keys() {
		if p, _ := st.probes.get(k); p == probeMiss {
			st.knownMisses[k] = true
		}
	}
	st.probes.clear()
	for _, k := range st.unsent {
		st.probes.set(k, probePending)
	}
	c.lookupDeadlines.pop(id)
}

// markFetchSent is mark_fetch_sent (session/client.py:326-338@3b3ffc97): a retired, cancelled or expired fetch is not
// handed to the transport.
func (c *p2pClient) markFetchSent(m P2PMsg) bool {
	st, ok := c.requests.get(m.KVRequestID)
	if !ok {
		return false
	}
	ld, ok := st.loads.get(m.RoundSeq)
	if !ok || ld.pendingFetch != m.fetchSeq || ld.aborted || c.now()-ld.submittedAt >= ld.timeoutS {
		return false
	}
	ld.pendingFetch = 0
	return true
}

// canSendTerminalFetch is can_send_terminal_fetch (session/client.py:340-349@3b3ffc97): a terminal fetch must not close
// a newer live round on the peer.
func (c *p2pClient) canSendTerminalFetch(id string) bool {
	st, ok := c.requests.get(id)
	if !ok {
		return true
	}
	if st.probes.len() > 0 || len(st.unsent) > 0 {
		return false
	}
	now := c.now()
	for _, ld := range st.loads.values() {
		if !ld.aborted && now-ld.submittedAt < ld.timeoutS {
			return false
		}
	}
	return true
}

// finish is finish (session/client.py:351-405@3b3ffc97). notifyPeer also sends the terminal fetch for a P/D
// consumer that never fetched.
func (c *p2pClient) finish(id string, notifyPeer bool) {
	for i := range c.completedLoads {
		if c.completedLoads[i].kvID == id {
			c.completedLoads[i].requestFinished = true
		}
	}
	st, ok := c.requests.get(id)
	if !ok {
		if !notifyPeer {
			return
		}
		st = c.getOrCreate(id)
	}
	for _, round := range st.loads.keys() {
		ld, _ := st.loads.get(round)
		ld.requestFinished = true
		if ld.aborted {
			continue
		}
		if ld.pendingFetch != 0 {
			ld.aborted, ld.abortedAt = true, c.now()
		} else {
			c.abortLoad(id, round, ld)
		}
	}
	st.probes.clear()
	st.unsent = nil
	clear(st.knownMisses)
	if st.peerLookupOpen || notifyPeer {
		st.peerLookupOpen = false
		c.send(P2PMsg{Type: p2pFetch, KVRequestID: id, Keys: []Key{}, BlockIndexes: []int{}, RoundSeq: st.roundSeq})
	}
	c.lookupDeadlines.pop(id)
	c.flushPending.pop(id)
	c.maybePrune(id)
}

// onTransferDone is on_transfer_done (session/client.py:407-442@3b3ffc97). A message for no load in flight is
// dropped (vLLM logs it).
func (c *p2pClient) onTransferDone(id string, ok bool, round int) {
	st, found := c.requests.get(id)
	if !found {
		return
	}
	ld, found := st.loads.pop(round)
	if !found {
		return
	}
	if ld.release != nil {
		// Already reported failed; the peer's WRITEs are over, but its abort still owes an ack.
		c.pendingAbortAcks.set(abortKey{id, round}, ld.abortedAt)
		ld.release.Set()
	} else {
		c.completedLoads = append(c.completedLoads, loadResult{jobID: ld.jobID, kvID: id, ok: ok,
			requestFinished: ld.requestFinished})
	}
	c.onLoadTerminal(id, st)
}

// onAbortAck is on_abort_ack (session/client.py:444-470@3b3ffc97): the ack only releases an aborted load's
// blocks. An ack for no aborting load is a protocol violation.
func (c *p2pClient) onAbortAck(id string, round int) error {
	if _, ok := c.pendingAbortAcks.pop(abortKey{id, round}); ok {
		return nil
	}
	st, found := c.requests.get(id)
	if !found {
		return nil
	}
	ld, found := st.loads.get(round)
	if !found {
		return nil
	}
	if ld.release == nil {
		return fmt.Errorf("AbortAck does not match an aborting load")
	}
	st.loads.pop(round)
	ld.release.Set()
	c.onLoadTerminal(id, st)
	return nil
}

// registerLookup is register_lookup (session/client.py:476-511@3b3ffc97).
func (c *p2pClient) registerLookup(id string, k Key) probe {
	st := c.getOrCreate(id)
	st.probed = true
	if st.knownMisses[k] {
		return probeMiss
	}
	if p, ok := st.probes.get(k); ok {
		return p
	}
	st.probes.set(k, probePending)
	st.unsent = append(st.unsent, k)
	c.flushPending.set(id, struct{}{})
	return probePending
}

// flushPendingLookups is flush_pending_lookups (session/client.py:513-556@3b3ffc97).
func (c *p2pClient) flushPendingLookups(ready bool) {
	if !ready {
		return
	}
	for _, id := range c.flushPending.keys() {
		st, ok := c.requests.get(id)
		if !ok || len(st.unsent) == 0 {
			continue
		}
		st.peerLookupOpen = true
		c.lookupDeadlines.setDefault(id, c.now()+p2pLookupTimeoutS)
		c.send(P2PMsg{Type: p2pLookup, KVRequestID: id, Keys: st.unsent, RoundSeq: st.roundSeq})
		st.unsent = nil
	}
	c.flushPending.clear()
}

// onLookupResp is on_lookup_resp (session/client.py:558-592@3b3ffc97).
func (c *p2pClient) onLookupResp(id string, keys []Key, hits []bool) {
	st, ok := c.requests.get(id)
	if !ok {
		return
	}
	progressed := false
	for i := 0; i < len(keys) && i < len(hits); i++ {
		if p, ok := st.probes.get(keys[i]); ok {
			progressed = progressed || p == probePending
			if hits[i] {
				st.probes.set(keys[i], probeHit)
			} else {
				st.probes.set(keys[i], probeMiss)
			}
		}
	}
	all := true
	for _, p := range st.probes.values() {
		if p == probePending {
			all = false
		}
	}
	switch {
	case all:
		c.lookupDeadlines.pop(id)
	case progressed:
		c.lookupDeadlines.set(id, c.now()+p2pLookupTimeoutS)
	}
}

// collectResults is collect_results (session/client.py:594-679@3b3ffc97): a load past its timeout sends
// AbortFetch and fails at once; a fetch never handed to the transport fails locally, with one
// terminal fetch for its id; an abort unanswered past the abort-ack timeout is recorded for the
// session to fault the peer.
func (c *p2pClient) collectResults() []loadResult {
	now := c.now()
	type rm struct {
		id    string
		round int
	}
	var remove []rm
	for _, id := range c.activeLoads.keys() {
		st, _ := c.requests.get(id)
		if st.loads.len() == 0 {
			panic("tiering: an active p2p load id holds no load")
		}
		for _, round := range st.loads.keys() {
			ld, _ := st.loads.get(round)
			if ld.pendingFetch != 0 && (ld.aborted || now-ld.submittedAt >= ld.timeoutS) {
				c.completedLoads = append(c.completedLoads, loadResult{jobID: ld.jobID, kvID: id,
					requestFinished: ld.requestFinished})
				remove = append(remove, rm{id, round})
				continue
			}
			if !ld.aborted {
				if now-ld.submittedAt >= ld.timeoutS {
					c.abortLoad(id, round, ld)
				}
			} else if !ld.ackExpired && now-ld.abortedAt >= p2pAbortAckTimeoutS {
				ld.ackExpired = true
				if !c.hasExpiredAbortAck {
					c.expiredAbortAck, c.hasExpiredAbortAck = abortKey{id, round}, true
				}
			}
		}
	}
	// One terminal fetch per id with a fetch that failed locally ({req_id for ...}, a set: no
	// sequence fails two ids at once).
	seen := map[string]bool{}
	for _, r := range remove {
		if seen[r.id] {
			continue
		}
		seen[r.id] = true
		st, _ := c.requests.get(r.id)
		c.send(P2PMsg{Type: p2pFetch, KVRequestID: r.id, Keys: []Key{}, BlockIndexes: []int{}, RoundSeq: st.roundSeq})
	}
	for _, r := range remove {
		st, _ := c.requests.get(r.id)
		st.loads.pop(r.round)
		c.onLoadTerminal(r.id, st)
	}
	if !c.hasExpiredAbortAck {
		for _, k := range c.pendingAbortAcks.keys() {
			if at, _ := c.pendingAbortAcks.get(k); now-at >= p2pAbortAckTimeoutS {
				c.expiredAbortAck, c.hasExpiredAbortAck = k, true
				break
			}
		}
	}
	out := c.completedLoads
	c.completedLoads = nil
	return out
}

// close is close (session/client.py:681-710@3b3ffc97): the loads in flight not yet reported, the results never
// collected, and the requests a dead peer leaves waiting; every deferred release is set.
func (c *p2pClient) close() (failedJobs []int, failedIDs []string) {
	for _, r := range c.completedLoads {
		failedJobs = append(failedJobs, r.jobID)
	}
	for _, st := range c.requests.values() {
		for _, ld := range st.loads.values() {
			if ld.release != nil {
				ld.release.Set()
			} else {
				failedJobs = append(failedJobs, ld.jobID)
			}
		}
	}
	for _, id := range c.requests.keys() {
		st, _ := c.requests.get(id)
		open := false
		for _, ld := range st.loads.values() {
			open = open || !ld.requestFinished
		}
		for _, p := range st.probes.values() {
			open = open || p == probePending
		}
		if open {
			failedIDs = append(failedIDs, id)
		}
	}
	c.requests.clear()
	c.flushPending.clear()
	c.activeLoads.clear()
	c.completedLoads = nil
	c.lookupDeadlines.clear()
	c.pendingAbortAcks.clear()
	return failedJobs, failedIDs
}
