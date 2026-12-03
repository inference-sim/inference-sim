package cluster

import (
	"fmt"
	"hash/fnv"
	"math"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/trace"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// The push-model P/D pair (DeploymentConfig.PDPush): SGLang's disaggregation as llm-d runs it.
//
// llm-d's sidecar does not wait for the prefill: it sends the prefill request to the prefill
// server without waiting for its answer and the decode request to the decode server at once, both
// carrying the prefill server's bootstrap host and port and a per-request room (llm-d
// docs/operations/disaggregation/sglang.md and the router's pkg/coordinator/connectors/kv/
// sglang.go, at 4427f55). The decode engine's receiver registers with the prefill engine, which
// writes the KV chunk by chunk as it computes and sends DONE when the last chunk landed; the
// decode engine then runs the request. The cluster's part is the dispatch, the carriage of the
// engines' messages and WRITEs (peer_network.go, the link arbiter), and the bookkeeping of a
// request that is on two engines at once:
//
//   - both sub-requests are sent at the instant the gateway dispatches the request, and the
//     decode sub-request is pending on its decode instance from then;
//   - the prefill leg ends when its engine finishes it, after its last WRITE landed; the
//     decode leg is the client's response, so its first token is the client's first token;
//   - the parent has one fate. The leg that ends it first (a drop, a timeout, a completion)
//     aborts the other leg, so nothing stays on an engine (abortPushLegs);
//   - a parent is on two engines at the horizon and counts once (countPushLegsOnce).
//
// The legs report to the cluster as they end (the instance's OnRequestDone), not by a scan after
// every instance event, so an idle leg costs nothing per step.

// pushRoom is the bootstrap room of parent's pair: a positive number derived from the request's
// id, so that a run's rooms do not depend on dispatch order or on a random source. Two requests
// whose ids hash alike get the next free room.
func (cs *ClusterSimulator) pushRoom(parent *ParentRequest) int64 {
	h := fnv.New64a()
	_, _ = h.Write([]byte(parent.ID))
	room := int64(h.Sum64() & math.MaxInt64)
	if cs.pushRooms == nil {
		cs.pushRooms = map[int64]string{}
	}
	for {
		if _, taken := cs.pushRooms[room]; !taken {
			break
		}
		room = (room + 1) & math.MaxInt64
	}
	cs.pushRooms[room] = parent.ID
	return room
}

// pushPairable is nil when the two instances can be one push pair, else the named refusal: both
// engines must take peer messages, be told where their peers sit and state a plan, and the
// pair must be two instances (a pod that is both pools has no peer to talk to). A vLLM pair is
// never one: its pools' engines are not such engines, and a deployment that mixes the two kinds
// is refused.
func (cs *ClusterSimulator) pushPairable(pre, dec *InstanceSimulator) error {
	if pre == dec {
		return fmt.Errorf("P/D pair on one instance %s: a push-model pair needs a prefill engine and a decode engine of their own", pre.id)
	}
	for _, in := range []*InstanceSimulator{pre, dec} {
		if in.drv == nil {
			return fmt.Errorf("P/D pair: instance %s has no engine driver; mixed-kind P/D is refused", in.id)
		}
		if err := in.drv.PushCapable(); err != nil {
			return fmt.Errorf("P/D pair (prefill %s, decode %s): instance %s: %w; mixed-kind P/D is refused, both pools' engines must be SGLang's",
				pre.id, dec.id, in.id, err)
		}
	}
	return nil
}

// newDecodeSubRequest is the decode sub-request of parent: the original request's prompt and
// output, arriving when the original did. InputTokens and OutputTokens are slice-header aliases of
// the original's (#1445).
func newDecodeSubRequest(parent *ParentRequest) *sim.Request {
	orig := parent.OriginalRequest
	return &sim.Request{
		ID:                 parent.DecodeSubReqID,
		InputTokens:        orig.InputTokens,
		OutputTokens:       orig.OutputTokens,
		MaxOutputLen:       orig.MaxOutputLen,
		Deadline:           orig.Deadline,
		PrefixGroup:        orig.PrefixGroup,
		State:              sim.StateWaitingForRemoteKVs,
		ArrivalTime:        orig.ArrivalTime,
		TenantID:           orig.TenantID,
		SLOClass:           orig.SLOClass,
		Model:              orig.Model,
		Phase:              orig.Phase,
		Adapter:            orig.Adapter,
		IsDecodeSubRequest: true,
	}
}

// executePush sends both sub-requests of a push pair to their engines at the routing instant.
func (e *PrefillRoutingEvent) executePush(cs *ClusterSimulator) {
	parent := e.parentReq
	if parent.gatewayDone {
		return // the request ended before it reached an engine (evicted)
	}
	pre, dec := cs.instanceByID(parent.PrefillInstanceID), cs.instanceByID(parent.DecodeInstanceID)
	if pre == nil || dec == nil {
		panic(fmt.Sprintf("PrefillRoutingEvent: gateway chose unknown instances (prefill %q, decode %q) for %s",
			parent.PrefillInstanceID, parent.DecodeInstanceID, parent.ID))
	}
	if err := cs.pushPairable(pre, dec); err != nil {
		cs.Abort(err)
		return
	}
	if !dec.IsRoutable() {
		// The decode engine cannot be sent its request: the request ends here, with no leg on any engine.
		cs.clearPendingPrefill(e.request.ID)
		cs.pushDroppedUnrouted++
		cs.endRequest(parent.OriginalRequest, sim.FateDropped, sim.DropDecodeKV, e.time)
		cs.recordUnserved(parent.OriginalRequest)
		cs.parentDone(parent, e.time, DoneDropped)
		return
	}
	e.request.AssignedInstance = string(parent.PrefillInstanceID)
	parent.PrefillEnqueueTime = e.time
	if cs.trace != nil {
		cs.trace.RecordPrefillRouting(trace.PrefillRoutingRecord{
			ParentRequestID: parent.ID,
			Clock:           cs.clock,
			ChosenInstance:  string(parent.PrefillInstanceID),
		})
	}
	decode := newDecodeSubRequest(parent)
	decode.State = sim.StateQueued
	decode.AssignedInstance = string(parent.DecodeInstanceID)
	parent.DecodeSubReq = decode
	parent.DecodeEnqueueTime = e.time
	parent.Room = cs.pushRoom(parent)
	cs.setPendingDecode(decode.ID, parent.ID)
	cs.inFlightRequests[string(parent.PrefillInstanceID)]++
	cs.inFlightRequests[string(parent.DecodeInstanceID)]++

	own := plan.Endpoint{}
	if cs.config.InstanceEndpoint != nil {
		own = cs.config.InstanceEndpoint(parent.PrefillInstanceID)
	}
	pre.drv.InjectPrefillLeg(e.request, parent.Room, e.time)
	dec.drv.InjectDecodeLeg(decode, pre.drv.PeerAddr(), own, parent.Room, e.time)
}

// pushLegDone is the instance's report that a leg of a push pair ended at tick: completed, or
// failed as the instance's counters say (dropped as unservable, timed out).
func (cs *ClusterSimulator) pushLegDone(inst *InstanceSimulator, parent *ParentRequest, req *sim.Request, tick int64) {
	if !cs.inInstanceEvent {
		// The leg ended in a WRITE landing or a peer message, outside the counters' comparison around an
		// instance event (afterInstanceEvent): release its in-flight slot here.
		id := string(inst.ID())
		cs.inFlightRequests[id] = max(cs.inFlightRequests[id]-1, 0)
	}
	switch {
	case !req.IsDecodeSubRequest && req.State == sim.StateCompleted:
		cs.pushPrefillDone(parent)
	case !req.IsDecodeSubRequest:
		// Its prefill engine timed it out or could not serve it.
		cs.endByOutcome(parent.OriginalRequest, doneOutcome(req), sim.DropUnservable, tick)
		cs.parentDone(parent, tick, doneOutcome(req))
	case req.State == sim.StateCompleted:
		cs.decodeCompleted(inst, req.ID)
	case req.State == sim.StateTimedOut:
		cs.decodeTimedOut(req.ID, tick)
	default:
		// Its decode engine failed or refused it before it emitted anything.
		cs.endByOutcome(parent.OriginalRequest, DoneDropped, sim.DropUnservable, tick)
		cs.parentDone(parent, tick, DoneDropped)
	}
}

// pushPrefillDone records the end of a push pair's prefill leg: its engine finished it, which it
// does once the last WRITE landed, so the transfer is over.
func (cs *ClusterSimulator) pushPrefillDone(parent *ParentRequest) {
	parent.PrefillCompleteTime = parent.PrefillSubReq.DepartureTime
	cs.clearPendingPrefill(parent.PrefillSubReqID)
	cs.pdPrefillCompletedCount++
	cs.pushPrefillCompleted++
	cs.pdPrefillOutputTokens += parent.PrefillSubReq.GeneratedTokens
	if parent.pushWritesStarted == 0 {
		// Nothing needed writing (the decode side held the whole prompt): a transfer of no time.
		parent.TransferStartTime = parent.PrefillCompleteTime
		parent.pushLastLand = parent.PrefillCompleteTime
		cs.transfersInitiated++
		parent.pushTransferOpen = true
	}
	parent.TransferCompleteTime = parent.pushLastLand
	cs.transfersCompleted++
	parent.pushTransferOpen = false
	if cs.trace != nil {
		cs.trace.RecordKVTransfer(trace.KVTransferRecord{
			ParentRequestID:   parent.ID,
			TransferStartTime: parent.TransferStartTime,
			TransferDuration:  parent.TransferCompleteTime - parent.TransferStartTime,
			NumKVBlocks:       parent.NumKVBlocks,
			PulledKVBlocks:    parent.PulledKVBlocks,
			PrefillInstanceID: string(parent.PrefillInstanceID),
			DecodeInstanceID:  string(parent.DecodeInstanceID),
		})
	}
	cs.pushAdvance(parent, sim.LifecycleDecodeQueued)
}

// pushParentOfWrite is the push pair a WRITE of the engine request request belongs to, nil when
// it belongs to none (a vLLM p2p WRITE names its parent; a push WRITE names its prefill leg) or
// the pair has ended.
func (cs *ClusterSimulator) pushParentOfWrite(request string) *ParentRequest {
	id, ok := cs.pendingPrefillCompletions[request]
	if !ok {
		return nil
	}
	if p := cs.parentRequests[id]; p != nil && p.Push && !p.gatewayDone {
		return p
	}
	return nil
}

// pushWriteStarted notes that one of parent's WRITEs started at at: the first one starts the
// transfer.
func (cs *ClusterSimulator) pushWriteStarted(parent *ParentRequest, at int64) {
	if parent.pushWritesStarted == 0 {
		parent.TransferStartTime = at
		cs.transfersInitiated++
		parent.pushTransferOpen = true
		cs.pushAdvance(parent, sim.LifecycleTransferring)
	}
	parent.pushWritesStarted++
}

// pushWriteLanded notes that a WRITE of parent that started at start landed at land, taking
// alone on the fabric with every link to itself.
func (cs *ClusterSimulator) pushWriteLanded(parent *ParentRequest, start, land, alone int64) {
	if parent.gatewayDone {
		return
	}
	parent.pushLastLand = max(parent.pushLastLand, land)
	parent.PushWrites++
	parent.PushWriteQueueDelayTicks += max(0, land-start-alone)
}

// pushChain is the states a push pair's request passes through, in order. The two legs report
// their own progress in any order the engines and the network produce (the decode leg can start
// running before the prefill leg is reported finished), so the request is moved along the chain
// to the state a report names, through the states in between.
var pushChain = []sim.LifecycleState{sim.LifecyclePrefillQueued, sim.LifecyclePrefilling,
	sim.LifecycleWaitingDecodeKV, sim.LifecycleTransferring, sim.LifecycleDecodeQueued, sim.LifecycleDecoding}

func pushIndex(s sim.LifecycleState) int {
	for i, c := range pushChain {
		if c == s {
			return i
		}
	}
	return -1
}

// pushAdvance moves parent's request forward along pushChain to to; a request already there or
// past it, or one that has ended, stays.
func (cs *ClusterSimulator) pushAdvance(parent *ParentRequest, to sim.LifecycleState) {
	if parent.gatewayDone {
		return
	}
	id := parent.OriginalRequest.ID
	st, ok := cs.fates.State(id)
	if !ok {
		return
	}
	i, j := pushIndex(st), pushIndex(to)
	if i < 0 {
		// Preempted: it resumes into the state its engine runs it in.
		if sim.CanMove(st, to) {
			cs.advanceRequest(parent.OriginalRequest, to)
		}
		return
	}
	for k := i + 1; k <= j; k++ {
		cs.advanceRequest(parent.OriginalRequest, pushChain[k])
	}
}

// pushRunState moves a push pair's request when an engine starts running one of its legs or
// preempts it.
func (cs *ClusterSimulator) pushRunState(parent *ParentRequest, decodeLeg, running bool) {
	switch {
	case !running:
		if st, ok := cs.fates.State(parent.OriginalRequest.ID); ok && sim.CanMove(st, sim.LifecyclePreempted) {
			cs.advanceRequest(parent.OriginalRequest, sim.LifecyclePreempted)
		}
	case decodeLeg:
		cs.pushAdvance(parent, sim.LifecycleDecoding)
	default:
		cs.pushAdvance(parent, sim.LifecyclePrefilling)
	}
}

// abortPushLegs ends what is left of a push pair whose request has ended: each leg that has not
// ended is taken off its engine (a leg still in the engine's front end is never handed to it) and
// leaves the instance's books without a count of its own, and a transfer still open is closed,
// so every transfer started is also completed (INV-PD-3). It reports how many legs it removed.
func (cs *ClusterSimulator) abortPushLegs(parent *ParentRequest, now int64) int {
	n := 0
	if _, ok := cs.pendingPrefillCompletions[parent.PrefillSubReqID]; ok {
		cs.clearPendingPrefill(parent.PrefillSubReqID)
		if inst := cs.instanceByID(parent.PrefillInstanceID); inst != nil && inst.drv.AbortLeg(parent.PrefillSubReq, now) {
			cs.releaseInFlight(string(parent.PrefillInstanceID))
			n++
		}
	}
	if _, ok := cs.pendingDecodeCompletions[parent.DecodeSubReqID]; ok {
		cs.clearPendingDecode(parent.DecodeSubReqID)
		if inst := cs.instanceByID(parent.DecodeInstanceID); inst != nil && inst.drv.AbortLeg(parent.DecodeSubReq, now) {
			cs.releaseInFlight(string(parent.DecodeInstanceID))
			n++
		}
	}
	if parent.pushTransferOpen {
		cs.transfersCompleted++
		parent.pushTransferOpen = false
	}
	return n
}

// evictPush stops a push pair at the gateway's request: both legs come off their engines. It
// reports false while the request is still on its way to them (the gateway retries).
func (cs *ClusterSimulator) evictPush(parent *ParentRequest) bool {
	if parent.DecodeSubReq == nil {
		return false
	}
	if cs.abortPushLegs(parent, cs.clock) == 0 {
		return false
	}
	parent.CompletionTime = cs.clock
	return true
}

// countPushLegsOnce corrects the end-of-run counts for the push pairs the horizon caught on two
// engines: the instances count each leg they hold as still queued or still running, and the
// request is one. The request is counted where it has progressed furthest: running if either
// leg runs.
func (cs *ClusterSimulator) countPushLegsOnce() {
	m := cs.aggregatedMetrics
	for _, p := range cs.parentRequests {
		if !p.Push || p.gatewayDone {
			continue
		}
		_, pre := cs.pendingPrefillCompletions[p.PrefillSubReqID]
		_, dec := cs.pendingDecodeCompletions[p.DecodeSubReqID]
		if !pre || !dec || p.DecodeSubReq == nil {
			continue
		}
		running := 0
		for _, leg := range []*sim.Request{p.PrefillSubReq, p.DecodeSubReq} {
			if leg.State == sim.StateRunning {
				m.StillRunning--
				running = 1
			} else {
				m.StillQueued--
			}
		}
		m.StillRunning += running
		m.StillQueued += 1 - running
	}
}
