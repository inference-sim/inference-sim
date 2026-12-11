package cluster

import (
	"fmt"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/trace"
)

// PrefillRoutingEvent injects a prefill sub-request on the prefill instance the gateway chose.
// Priority 4: before KV transfer events.
type PrefillRoutingEvent struct {
	time      int64
	request   *sim.Request // Prefill sub-request
	parentReq *ParentRequest
}

func (e *PrefillRoutingEvent) Timestamp() int64 { return e.time }
func (e *PrefillRoutingEvent) Priority() int    { return 4 }

// Execute injects the prefill sub-request on the prefill instance the gateway chose.
func (e *PrefillRoutingEvent) Execute(cs *ClusterSimulator) {
	if e.parentReq.Push {
		e.executePush(cs)
		return
	}
	target := string(e.parentReq.PrefillInstanceID)
	logrus.Debugf("[cluster] prefill req %s → instance %s", e.request.ID, target)

	e.request.AssignedInstance = target
	e.parentReq.PrefillEnqueueTime = e.time

	if cs.trace != nil {
		cs.trace.RecordPrefillRouting(trace.PrefillRoutingRecord{
			ParentRequestID: e.parentReq.ID,
			Clock:           cs.clock,
			ChosenInstance:  target,
		})
	}

	// Register as pending prefill completion for detection in event loop
	cs.setPendingPrefill(e.request.ID, e.parentReq.ID)

	inst := cs.instanceByID(InstanceID(target))
	if inst == nil {
		panic(fmt.Sprintf("PrefillRoutingEvent: gateway chose unknown prefill instance %q", target))
	}
	cs.inFlightRequests[target]++
	if params, ok := cs.p2pPrefillParams(e.parentReq); ok {
		e.parentReq.P2P = true
		e.request.KVTransferParams = params
	}
	inst.InjectRequestOnline(e.request, e.time)
}

// KVTransferStartedEvent fires when a prefill sub-request completes.
// Records transfer initiation, computes duration, reserves KV blocks on the
// decode instance (issue #1343 vLLM WAITING_FOR_REMOTE_KVS parity), and
// schedules completion. Priority 5: after prefill routing.
type KVTransferStartedEvent struct {
	time      int64
	parentReq *ParentRequest
}

func (e *KVTransferStartedEvent) Timestamp() int64 { return e.time }
func (e *KVTransferStartedEvent) Priority() int    { return 5 }

// Execute reserves KV blocks on the decode instance in a
// WaitingForRemoteKVs sub-request, then schedules
// KVTransferCompletedEvent via scheduleTransferCompletion. If the decode
// pod has terminated (a draining one takes the handoff, pd_drain.go), the
// prefill pod that holds the KV has terminated, or the decode pod can never
// hold the prompt, the request is dropped immediately and a degenerate completion event is
// scheduled at the same tick so INV-PD-3 (initiated == completed) still
// holds and in-flight accounting stays correct. This mirrors vLLM v1
// scheduler behavior where decode-side block allocation happens as the
// transfer begins (permalink 1, permalink 3 in issue #1343), so reserved
// blocks reduce available decode-pod KV capacity for the transfer window
// rather than only at transfer completion.
func (e *KVTransferStartedEvent) Execute(cs *ClusterSimulator) {
	// OriginalRequest is always set by NewParentRequest in production.
	// Narrow unit tests that exercise the duration formula in isolation
	// bypass this Execute() method and call scheduleTransferCompletion
	// directly to avoid constructing the full decode-side fixtures — so a
	// nil here indicates a programming error in the event pipeline (parent
	// created without an OriginalRequest), not a recoverable runtime
	// condition.
	if e.parentReq.OriginalRequest == nil {
		panic(fmt.Sprintf("KVTransferStartedEvent: nil OriginalRequest for parent %s — NewParentRequest should have attached it",
			e.parentReq.ID))
	}

	// The sub-request's InputTokens and OutputTokens alias the original's (#1445).
	decodeSubReq := newDecodeSubRequest(e.parentReq)

	decodeInstID := string(e.parentReq.DecodeInstanceID)
	decodeInst := cs.instanceByID(InstanceID(decodeInstID))

	// Split diagnostics for the two failure modes: a nil instance is a
	// programming error (the gateway chose an ID not in cs.instances);
	// a terminated instance (an IMMEDIATE drain, or one that vanished) is a
	// legitimate event during the transfer window.
	if decodeInst == nil {
		logrus.Errorf("[cluster] decode instance %q for %s not found in cs.instances — routing invariant violated; dropping request",
			decodeInstID, e.parentReq.ID)
		e.dropAtStart(cs, NIXLDecodeNeverReceived)
		return
	}
	if cs.prefillGone(e.parentReq) {
		// The prefill pod that holds the KV terminated (an IMMEDIATE drain): there is nothing to
		// pull, and nothing of its KV left to hold.
		logrus.Warnf("[cluster] prefill instance %s holding %s's KV terminated before transfer start — request dropped",
			e.parentReq.PrefillInstanceID, e.parentReq.ID)
		cs.releasePrefillHold(e.parentReq)
		e.dropAtStart(cs, NIXLDecodeNeverReceived)
		return
	}
	if !cs.takesHandoff(decodeInst) {
		logrus.Warnf("[cluster] decode instance %s for %s has terminated by transfer start — request dropped",
			decodeInstID, e.parentReq.ID)
		// The decode engine never received the request (NIXLReleaseOnDrop decides what that
		// means for the prefill side's held blocks).
		e.dropAtStart(cs, NIXLDecodeNeverReceived)
		return
	}
	if params, ok := cs.p2pDecodeParams(e.parentReq); ok {
		// A p2p handoff (inference-sim/inference-sim#2439): the decode engine admits the request by its own scheduler (the
		// P/D connector's rule below does not apply) and loads the prompt through its own p2p tier,
		// from the prefill instance's CPU tier, whose stores wait for its fetch; the WRITEs are the
		// prefill engine's transfers. The cluster's handoff moves nothing and ends at once.
		decodeSubReq.KVTransferParams = params
		e.parentReq.DecodeSubReq = decodeSubReq
		cs.advanceRequest(e.parentReq.OriginalRequest, sim.LifecycleTransferring)
		cs.transfersInitiated++
		e.parentReq.TransferStartTime = e.time
		cs.schedule(&KVTransferCompletedEvent{time: e.time, parentReq: e.parentReq}, &cs.kvConnectorSender)
		return
	}
	// Whether the decode engine can ever take the prompt is the connector's rule
	// (NIXLDecodeAccepts); one it cannot is rejected.
	if !NIXLDecodeAccepts(e.parentReq.NumKVBlocks, decodeInst.TotalKVBlocks()) {
		logrus.Warnf("[cluster] decode instance %s: %s needs %d KV blocks, more than its %d — request dropped",
			decodeInstID, decodeSubReq.ID, e.parentReq.NumKVBlocks, decodeInst.TotalKVBlocks())
		e.dropAtStart(cs, NIXLDecodeRejected)
		return
	}
	// The decode engine holds the handoff among its waiting handoffs and starts its pull by its
	// own admission rule (INV-PD-9): startPull runs it when it starts, already priced by the
	// decode driver's Environment from the move the engine states. The engine learns where it
	// pulls from only through the request, so the prefill instance's node and rack go with it.
	if cs.remotePulls == nil {
		cs.remotePulls = make(map[string]*ParentRequest)
	}
	cs.remotePulls[decodeSubReq.ID] = e.parentReq
	e.parentReq.DecodeWaiting = decodeSubReq
	decodeInst.AddRemote(decodeSubReq, cs.pullSource(e.parentReq), cs.pullTokens(e.parentReq), e.time)
}

// handoffAter is an instance that can say where the KV it holds for a request sits.
type handoffAter interface {
	HandoffAt(req *sim.Request) *plan.Endpoint
}

// handoffPeer is where the decode engine pulls the request's KV from, in the prefill pool's
// numbering: the node and rack its prefill engine says the KV sits at (engine.Handoff.At, the rank
// that computed it when a data-parallel group spans nodes), else own, the prefill instance's own
// endpoint, the first node of its group.
func handoffPeer(pre handoffAter, sub *sim.Request, own plan.Endpoint) plan.Endpoint {
	if pre != nil && sub != nil {
		if at := pre.HandoffAt(sub); at != nil {
			return *at
		}
	}
	return own
}

// pullSource is handoffPeer for a parent request's prefill instance.
func (cs *ClusterSimulator) pullSource(parent *ParentRequest) plan.Endpoint {
	own := cs.config.InstanceEndpoint(parent.PrefillInstanceID)
	pre := cs.instanceByID(InstanceID(parent.PrefillInstanceID))
	if pre == nil {
		return own
	}
	return handoffPeer(pre, parent.PrefillSubReq, own)
}

// pullTokens are the prompt tokens the parent's prefill engine says it computed
// (engine.Handoff.Tokens), which the decode engine's pull loads when its own cut differs, as a P/D
// proxy hands the decoder the prefiller's kv_transfer_params; 0 when it states none.
func (cs *ClusterSimulator) pullTokens(parent *ParentRequest) int {
	if pre := cs.instanceByID(InstanceID(parent.PrefillInstanceID)); pre != nil && parent.PrefillSubReq != nil {
		return pre.HandoffTokens(parent.PrefillSubReq)
	}
	return 0
}

// startPull starts the transfer of a handoff whose pull an engine driven through engine.Engine
// admitted at now, moving blocks KV blocks (the engine's count of what the pull moves) and
// demanding demand of the fabric (the
// Environment's answer to the move the engine stated).
func (cs *ClusterSimulator) startPull(req *sim.Request, _, blocks int64, demand kernel.TransferDemand, now int64) {
	parent := cs.remotePulls[req.ID]
	if parent == nil {
		panic(fmt.Sprintf("startPull: %s is not a handoff waiting for its pull", req.ID))
	}
	delete(cs.remotePulls, req.ID)
	parent.DecodeWaiting = nil
	if inst := cs.instanceByID(parent.DecodeInstanceID); inst != nil && cs.prefillGone(parent) {
		// The prefill pod that holds the KV terminated while the handoff waited: the pull has
		// nothing to read. The pull the engine just admitted is failed, freeing what it reserved.
		inst.ReleaseReservedKV(req, now)
		cs.releasePrefillHold(parent)
		(&KVTransferStartedEvent{time: now, parentReq: parent}).dropAtStart(cs, NIXLDecodeNeverReceived)
		return
	}
	if inst := cs.instanceByID(parent.DecodeInstanceID); inst != nil && !cs.takesHandoff(inst) {
		// A decode instance that went away (terminated) while the handoff waited drops its
		// waiters rather than starting their pulls: its engine had the request, so the prefill
		// side frees when the lease, renewed until now, runs out (NIXLDecodeVanished), as the
		// compatibility host loop's serveDecodeKVWaiters dropped them. The pull the engine just
		// admitted is failed, freeing what it reserved. A draining one starts the pull (pd_drain.go).
		inst.ReleaseReservedKV(req, now)
		(&KVTransferStartedEvent{time: now, parentReq: parent}).dropAtStart(cs, NIXLDecodeVanished)
		return
	}
	parent.DecodeSubReq = req
	cs.advanceRequest(parent.OriginalRequest, sim.LifecycleTransferring)
	// The blocks are the engine's own count of what the pull moves (engine.Transfer.Blocks): the
	// simulator does no KV block arithmetic.
	parent.PulledKVBlocks = blocks
	scheduleTransferCompletion(cs, parent, now, FlowOf(demand))
}

// dropAtStart records a drop-at-transfer-start outcome: decode pod
// terminated, prefill pod that holds the KV terminated, or reservation failed. The parent's TransferStartTime and
// CompletionTime are stamped at this tick (no TransferCompleteTime is
// set, so post-sim detection can distinguish a start-drop from a
// late-drop). Increments cs.droppedAtDecodeKV for INV-1 accounting
// (flowed into DroppedUnservable at finalization).
//
// Also increments cs.transfersInitiated so the counter's original
// "attempts" semantics — every request reaching KVTransferStartedEvent
// — is preserved across the reservation-at-start change introduced in
// issue #1343. INV-PD-3 (initiated == completed) is maintained by
// scheduling a degenerate KVTransferCompletedEvent at the same tick;
// that event detects the drop via DecodeSubReq == nil and returns after
// incrementing transfersCompleted, without attempting to release KV
// (nothing was reserved) or promote state.
//
// How the handoff ended (outcome) decides when the prefill side frees its held KV: the
// connector's rule (NIXLReleaseOnDrop, INV-PD-7); the cluster releases the hold or
// schedules its lease expiry accordingly (releasePrefillOnDrop).
func (e *KVTransferStartedEvent) dropAtStart(cs *ClusterSimulator, outcome NIXLOutcome) {
	cs.releasePrefillOnDrop(e.parentReq, outcome, e.time)
	cs.droppedAtDecodeKV++
	cs.endRequest(e.parentReq.OriginalRequest, sim.FateDropped, sim.DropDecodeKV, e.time)
	cs.recordUnserved(e.parentReq.OriginalRequest)
	cs.parentDone(e.parentReq, e.time, DoneDropped)
	cs.transfersInitiated++
	e.parentReq.TransferStartTime = e.time
	e.parentReq.CompletionTime = e.time
	cs.schedule(&KVTransferCompletedEvent{time: e.time, parentReq: e.parentReq}, &cs.kvConnectorSender)
}

// scheduleTransferCompletion performs the duration calculation and
// KVTransferCompletedEvent scheduling half of the
// transfer-start pipeline. Factored out of Execute so that narrow unit
// tests can exercise the duration formula without constructing full
// decode-side reservation fixtures. Production callers always reach
// this via KVTransferStartedEvent.Execute after a successful decode-side
// KV reservation.
//
// flow is the handoff's demand on the fabric, priced by the decode driver's Environment: the
// cost model states the payload, the floor and the links, and the cluster owns only when the
// handoff ends. Without contention every handoff takes its demand alone (AloneTicks, the
// kernel's AloneTime in whole ticks), as if alone on the fabric; with it, the demand joins the
// link arbiter, which decides when it completes.
func scheduleTransferCompletion(cs *ClusterSimulator, parentReq *ParentRequest, startTime int64, flow Flow) {
	cs.transfersInitiated++
	parentReq.TransferStartTime = startTime

	numBlocks := parentReq.PulledKVBlocks
	duration := AloneTicks(flow)
	parentReq.TransferAloneTicks = duration
	if cs.pdContention {
		cs.pdLinkFlows[cs.pdLinks.Start(startTime, flow)] = parentReq
		logrus.Debugf("[cluster] KV transfer started for %s at %d: %d blocks, %d μs alone, sharing links with %d others",
			parentReq.ID, startTime, numBlocks, duration, cs.pdLinks.InFlight()-1)
		cs.scheduleLinkWake()
		return
	}
	logrus.Debugf("[cluster] KV transfer started for %s: %d blocks, duration=%d μs (priced by the Environment)",
		parentReq.ID, numBlocks, duration)
	cs.schedule(&KVTransferCompletedEvent{time: startTime + duration, parentReq: parentReq}, &cs.kvConnectorSender)
}

// tierCopy is an offload-tier copy in the link arbiter: the transfer and the instance that started it.
type tierCopy struct {
	// land reports the copy landed at the given tick.
	land func(at int64)
}

// startTierCopy admits an offload-tier copy the instance's engine started at now to the link arbiter,
// where it shares the links it crosses (the tier's device link and node, "tier/<device>/<direction>/
// <node>") with the handoffs and the other copies in flight; it lands when the arbiter completes it.
// A copy alone on its links takes its demand alone, as it does without the arbiter, to a whole tick
// rounded up as a handoff's is (AloneTicks) rather than truncated (sim.TierTicks).
func (cs *ClusterSimulator) startTierCopy(inst *InstanceSimulator, id engine.TransferID, demand kernel.TransferDemand, now int64) {
	cs.admitTierFlow(demand, now, func(at int64) { inst.tierLanded(id, at) })
}

// admitTierFlow puts a tier copy's demand in the link arbiter at now; land is called when it completes.
func (cs *ClusterSimulator) admitTierFlow(demand kernel.TransferDemand, now int64, land func(at int64)) {
	cs.tierCopies++
	if cs.tierLinkFlows == nil {
		cs.tierLinkFlows = make(map[FlowID]tierCopy)
	}
	cs.tierLinkFlows[cs.pdLinks.Start(now, FlowOf(demand))] = tierCopy{land: land}
	cs.scheduleLinkWake()
}

// scheduleLinkWake schedules the link arbiter's next drain or completion, superseding any wake
// scheduled before: a handoff starting can move every other handoff's completion.
func (cs *ClusterSimulator) scheduleLinkWake() {
	at, ok := cs.pdLinks.NextWake()
	if !ok {
		return
	}
	cs.pdLinkWakeGen++
	cs.schedule(&PDLinkWakeEvent{time: at, gen: cs.pdLinkWakeGen}, &cs.kvConnectorSender)
}

// PDLinkWakeEvent advances the link arbiter to its next drain or completion and completes the
// handoffs that finished, in the order they started. Only the latest scheduled wake acts.
// Priority 6, the completion it stands for.
type PDLinkWakeEvent struct {
	time int64
	gen  int64
}

func (e *PDLinkWakeEvent) Timestamp() int64 { return e.time }
func (e *PDLinkWakeEvent) Priority() int    { return 6 }

// Execute completes the finished handoffs through KVTransferCompletedEvent at this tick, so a
// contended handoff completes by exactly the path an uncontended one does.
func (e *PDLinkWakeEvent) Execute(cs *ClusterSimulator) {
	if e.gen != cs.pdLinkWakeGen {
		return
	}
	for _, id := range cs.pdLinks.Advance(e.time) {
		if tc, ok := cs.tierLinkFlows[id]; ok {
			delete(cs.tierLinkFlows, id)
			tc.land(e.time)
			continue
		}
		parent := cs.pdLinkFlows[id]
		delete(cs.pdLinkFlows, id)
		cs.schedule(&KVTransferCompletedEvent{time: e.time, parentReq: parent}, &cs.kvConnectorSender)
	}
	cs.scheduleLinkWake()
}

// PDLinkPeakConcurrent is, per link, the most handoffs ever in flight on it together; nil when
// contention is off.
func (cs *ClusterSimulator) PDLinkPeakConcurrent() map[string]int {
	if !cs.pdContention {
		return nil
	}
	return cs.pdLinks.PeakConcurrent()
}

// TierLinkPeakConcurrent is, per link, the most transfers (tier copies and, with contention, handoffs)
// ever in flight on it together; nil when no engine started a tier copy.
func (cs *ClusterSimulator) TierLinkPeakConcurrent() map[string]int {
	if cs.tierCopies == 0 {
		return nil
	}
	return cs.pdLinks.PeakConcurrent()
}

// KVTransferCompletedEvent fires after transfer duration elapses.
// Promotes the pre-reserved decode sub-request (created and KV-reserved
// by KVTransferStartedEvent, per issue #1343 vLLM WAITING_FOR_REMOTE_KVS
// parity) from StateWaitingForRemoteKVs to StateQueued and enqueues it on
// the decode instance. No KV (re-)allocation happens here — blocks are
// already held by the request.
//
// Priority 6: after transfer start.
type KVTransferCompletedEvent struct {
	time      int64
	parentReq *ParentRequest
}

func (e *KVTransferCompletedEvent) Timestamp() int64 { return e.time }
func (e *KVTransferCompletedEvent) Priority() int    { return 6 }

// Execute promotes the pre-reserved decode sub-request to StateQueued and
// injects it into the decode instance. If the decode instance terminated
// during the transfer window (a draining one takes the handoff, pd_drain.go),
// or the prefill instance it was reading from did, the reserved KV blocks
// are released and the request is dropped (counted as droppedAtDecodeKV). KV was reserved at KVTransferStartedEvent.
//
// Degenerate path (issue #1343): when the parent's DecodeSubReq is nil,
// this event was scheduled by KVTransferStartedEvent.dropAtStart as a
// zero-duration "completion" so INV-PD-3 (initiated == completed) holds
// across the reservation-failed drop. In that case bookkeeping was
// already done at transfer-start time (droppedAtDecodeKV++,
// CompletionTime stamped), so this branch only
// bumps transfersCompleted and returns without touching KV or state.
func (e *KVTransferCompletedEvent) Execute(cs *ClusterSimulator) {
	cs.transfersCompleted++

	// Degenerate completion for drop-at-transfer-start (issue #1343).
	// dropAtStart did not call scheduleTransferCompletion, so there is no
	// transfer to complete. TransferCompleteTime intentionally stays 0 — downstream code
	// uses "TransferCompleteTime == 0 && TransferStartTime > 0" to
	// distinguish a start-drop from a completed (or late-dropped) transfer.
	if e.parentReq.DecodeSubReq == nil {
		return
	}
	decodeSubReq := e.parentReq.DecodeSubReq
	e.parentReq.TransferCompleteTime = e.time

	decodeInstID := string(e.parentReq.DecodeInstanceID)
	logrus.Debugf("[cluster] KV transfer completed for %s, promoting decode sub-req on decode pod %s",
		e.parentReq.ID, decodeInstID)

	decodeInst := cs.instanceByID(InstanceID(decodeInstID))

	// Split diagnostics: nil instance = programming error (routing returned
	// an ID not in cs.instances); terminated = legitimate IMMEDIATE drain or
	// vanished pod during the transfer window. Both paths release KV (when the instance
	// exists) and drop.
	if decodeInst == nil {
		logrus.Errorf("[cluster] decode instance %q for %s not found in cs.instances at transfer complete — routing invariant violated; KV cannot be released",
			decodeInstID, e.parentReq.ID)
		cs.droppedAtDecodeKV++
		cs.endRequest(e.parentReq.OriginalRequest, sim.FateDropped, sim.DropDecodeKV, e.time)
		cs.recordUnserved(e.parentReq.OriginalRequest)
		cs.parentDone(e.parentReq, e.time, DoneDropped)
		e.parentReq.CompletionTime = e.time
		e.parentReq.DecodeSubReq = nil
		cs.releasePrefillOnDrop(e.parentReq, NIXLDecodeVanished, e.time)
		return
	}
	if gone := cs.prefillGone(e.parentReq); gone || !cs.takesHandoff(decodeInst) {
		// The decode pod went away mid-transfer (terminated; a draining one takes the handoff,
		// pd_drain.go), or the prefill pod it was reading from did. Release reserved blocks and drop.
		logrus.Warnf("[cluster] decode instance %s for %s cannot complete its transfer (prefill gone: %v) — releasing reserved KV and dropping",
			decodeInstID, e.parentReq.ID, gone)
		if gone {
			cs.releasePrefillHold(e.parentReq)
		}
		decodeInst.ReleaseReservedKV(decodeSubReq, e.time)
		cs.droppedAtDecodeKV++
		cs.endRequest(e.parentReq.OriginalRequest, sim.FateDropped, sim.DropDecodeKV, e.time)
		cs.recordUnserved(e.parentReq.OriginalRequest)
		cs.parentDone(e.parentReq, e.time, DoneDropped)
		e.parentReq.CompletionTime = e.time
		e.parentReq.DecodeSubReq = nil
		// A decode side that went away mid-pull (NIXLReleaseOnDrop decides the release).
		cs.releasePrefillOnDrop(e.parentReq, NIXLDecodeVanished, e.time)
		return
	}
	// The pull is complete: what that does on each side is the connector's rule
	// (NIXLOnPullComplete). The cluster frees the hold it keeps; the decode engine caches what
	// it received when the pull lands (InjectDecodeOnline, its TransferDone).
	if NIXLOnPullComplete().FreePrefillHold {
		cs.releasePrefillHold(e.parentReq)
	}

	// Promote StateWaitingForRemoteKVs → StateQueued. KV blocks remain
	// allocated; EnqueueDecodeSubRequest (via InjectDecodeOnline) does not
	// re-allocate.
	decodeSubReq.State = sim.StateQueued
	decodeSubReq.AssignedInstance = decodeInstID
	e.parentReq.DecodeEnqueueTime = e.time

	// INV-PD-1 structural guarantee: DecodeEnqueueTime >= TransferCompleteTime.
	// Both TransferCompleteTime and DecodeEnqueueTime are set in this event at the same tick.

	// Record KV transfer after successful promotion (BC-PD-17).
	// Placement here ensures no KVTransferRecord is written for a request
	// whose decode pod (or prefill pod) terminated during the transfer window.
	if cs.trace != nil {
		// INV-PD-4: transfer_start ≤ transfer_complete by timestamp sequencing.
		// Defensive clamp: warn and record 0 if violated.
		transferDuration := e.parentReq.TransferCompleteTime - e.parentReq.TransferStartTime
		if transferDuration < 0 {
			logrus.Warnf("[cluster] INV-PD-4 violated: TransferCompleteTime (%d) < TransferStartTime (%d) for req %s; recording 0",
				e.parentReq.TransferCompleteTime, e.parentReq.TransferStartTime, e.parentReq.ID)
			transferDuration = 0
		}
		cs.trace.RecordKVTransfer(trace.KVTransferRecord{
			ParentRequestID:   e.parentReq.ID,
			TransferStartTime: e.parentReq.TransferStartTime,
			TransferDuration:  transferDuration,
			NumKVBlocks:       e.parentReq.NumKVBlocks,
			PulledKVBlocks:    e.parentReq.PulledKVBlocks,
			PrefillInstanceID: string(e.parentReq.PrefillInstanceID),
			DecodeInstanceID:  decodeInstID,
		})
	}

	cs.inFlightRequests[decodeInstID]++
	// Register decode sub-request so detectDecodeCompletions can stamp
	// ParentRequest.CompletionTime and read DecodeSubReq.State/ProgressIndex
	// for timeout detection and context accumulation.
	cs.setPendingDecode(decodeSubReq.ID, e.parentReq.ID)
	cs.advanceRequest(e.parentReq.OriginalRequest, sim.LifecycleDecodeQueued)
	if decodeSubReq.KVTransferParams != "" {
		// A p2p handoff's decode is an ordinary request to its engine (p2pDecodeParams).
		decodeInst.InjectRequestOnline(decodeSubReq, e.time)
		return
	}
	decodeInst.InjectDecodeOnline(decodeSubReq, e.time)
}
