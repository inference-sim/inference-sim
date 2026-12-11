// pd_drain.go defines a scale-down drain of a pod in a prefill/decode (P/D) deployment against
// the KV handoffs open to and from it (#2826 H3a).
//
// A handoff opens when the router pairs a request's prefill and decode pods and closes when the
// request's KV is on its decode pod (handoffOpen), or when the request ends. Under WAIT and
// REDIRECT a draining P/D pod stays until no request is in flight on it and no handoff to or from
// it is open: a draining decode pod still takes the handoffs routed to it before or during its
// drain, and a draining prefill pod keeps the KV it holds until its decode pod has it. Under IMMEDIATE
// the pod terminates at once; a handoff to it is dropped at its next stage, as before, and so is
// one from it (prefillGone), each counted once; a p2p handoff from it whose decode engine already
// holds the request is dropped at once (dropP2PHandoffsFrom).
//
// A deployment that never drains a P/D pod never reaches this code: no drain is watched, and
// every check below is a length test of an empty slice.
package cluster

import (
	"fmt"
	"sort"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/sim"
)

// handoffOpen reports whether a disaggregated request's KV handoff is open: the request has not
// ended, and its KV is not yet on its decode pod. A pull's KV is there when the pull completes
// (TransferCompleteTime). A p2p handoff (inference-sim#2439) completes the cluster's transfer at
// its start, while the decode engine still loads the prompt from the prefill pod's CPU tier by
// peer messages and WRITEs; its KV is there once the decode sub-request has its first token,
// which it samples only after computing (or loading) the whole prompt.
func handoffOpen(p *ParentRequest) bool {
	if p.gatewayDone {
		return false
	}
	if p.P2P {
		return p.DecodeSubReq == nil || !p.DecodeSubReq.TTFTSet
	}
	return p.TransferCompleteTime == 0
}

// drainWatch is a draining P/D pod and the handoffs to or from it that were open when its drain
// began, or opened after it, in parent ID order; the closed ones are pruned as the pod is checked.
type drainWatch struct {
	inst     *InstanceSimulator
	handoffs []*ParentRequest
}

// isPDPod reports whether inst serves a prefill or decode role.
func (cs *ClusterSimulator) isPDPod(inst *InstanceSimulator) bool {
	if !cs.poolsConfigured() {
		return false
	}
	role := cs.poolMembership[string(inst.ID())]
	return role.Has(PoolRolePrefill) || role.Has(PoolRoleDecode)
}

// watchDrain starts watching a P/D pod that a WAIT or REDIRECT drain has set Draining: it records
// the handoffs to or from it that are open now. A pod of no P/D role is not watched.
func (cs *ClusterSimulator) watchDrain(inst *InstanceSimulator) {
	if !cs.isPDPod(inst) || cs.watchOf(inst) != nil {
		return
	}
	id := inst.ID()
	var open []*ParentRequest
	for _, p := range cs.parentRequests {
		if (p.PrefillInstanceID == id || p.DecodeInstanceID == id) && handoffOpen(p) {
			open = append(open, p)
		}
	}
	sort.Slice(open, func(i, j int) bool { return open[i].ID < open[j].ID }) // R2
	cs.drainWatches = append(cs.drainWatches, &drainWatch{inst: inst, handoffs: open})
}

// watchNewHandoff adds a handoff the router opened to or from a pod already draining. The router
// takes a draining pod out of its endpoints when it hears of the drain, so none is expected; one
// that a gateway opens anyway is still waited for rather than lost.
func (cs *ClusterSimulator) watchNewHandoff(p *ParentRequest) {
	for _, w := range cs.drainWatches {
		if id := w.inst.ID(); id == p.PrefillInstanceID || id == p.DecodeInstanceID {
			logrus.Warnf("[cluster] %s: the router paired draining pod %s (prefill %s, decode %s); its drain waits for the handoff",
				p.ID, id, p.PrefillInstanceID, p.DecodeInstanceID)
			w.handoffs = append(w.handoffs, p)
		}
	}
}

// watchOf returns inst's drain watch, or nil.
func (cs *ClusterSimulator) watchOf(inst *InstanceSimulator) *drainWatch {
	for _, w := range cs.drainWatches {
		if w.inst == inst {
			return w
		}
	}
	return nil
}

// pdBusy reports whether a watched draining P/D pod must stay: a handoff to or from it is open, or
// a request is in flight on it that its engine does not hold yet (one handed to it whose arrival
// is still in its admission pipeline). It prunes the handoffs that have closed. A pod that is not
// watched is never busy here.
func (cs *ClusterSimulator) pdBusy(inst *InstanceSimulator) bool {
	w := cs.watchOf(inst)
	if w == nil {
		return false
	}
	open := w.handoffs[:0]
	for _, p := range w.handoffs {
		if handoffOpen(p) {
			open = append(open, p)
		}
	}
	clear(w.handoffs[len(open):])
	w.handoffs = open
	return len(open) > 0 || cs.inFlightRequests[string(inst.ID())] > 0
}

// drainDone reports whether a draining pod has nothing left to finish: nothing queued or running
// on it and, for a watched P/D pod, nothing in flight and no handoff open (pdBusy).
func (cs *ClusterSimulator) drainDone(inst *InstanceSimulator) bool {
	return inst.State == sim.InstanceStateDraining && inst.QueueDepth() == 0 && inst.BatchSize() == 0 && !cs.pdBusy(inst)
}

// finishDrain terminates a draining pod that has nothing left to finish and releases its GPUs.
func (cs *ClusterSimulator) finishDrain(inst *InstanceSimulator) {
	inst.TransitionTo(sim.InstanceStateTerminated)
	cs.releaseInstanceGPUs(inst)
	cs.unwatchDrain(inst)
	// I1: a non-zero inFlightRequests at termination time indicates a bookkeeping bug —
	// a missing completion event or an early-termination race.
	if n := cs.inFlightRequests[string(inst.ID())]; n != 0 {
		logrus.Warnf("[cluster] instance %s terminated with inFlightRequests=%d — bookkeeping bug", inst.ID(), n)
	}
}

// unwatchDrain stops watching inst.
func (cs *ClusterSimulator) unwatchDrain(inst *InstanceSimulator) {
	for i, w := range cs.drainWatches {
		if w.inst == inst {
			cs.drainWatches = append(cs.drainWatches[:i], cs.drainWatches[i+1:]...)
			return
		}
	}
}

// checkDrains terminates every watched pod that has nothing left to finish, in the order their
// drains began. A cluster event (a handoff's pull completing, or its request ending) can leave a
// draining pod with nothing to finish without an event of its own, so the loop runs this after
// every event.
func (cs *ClusterSimulator) checkDrains() {
	for i := 0; i < len(cs.drainWatches); { // R21: finishDrain shrinks the slice
		inst := cs.drainWatches[i].inst
		switch {
		case inst.State != sim.InstanceStateDraining:
			// Terminated by another path; nothing to watch.
			cs.drainWatches = append(cs.drainWatches[:i], cs.drainWatches[i+1:]...)
		case cs.drainDone(inst):
			cs.finishDrain(inst)
		default:
			i++
		}
	}
}

// takesHandoff reports whether a decode pod takes a handoff routed to it: a routable pod does, and
// so does a draining one (WAIT or REDIRECT), which finishes the work routed to it before or during
// its drain. A terminated pod does not.
func (cs *ClusterSimulator) takesHandoff(inst *InstanceSimulator) bool {
	return inst.IsRoutable() || inst.State == sim.InstanceStateDraining
}

// prefillGone reports whether the prefill pod that computed and holds a handoff's KV has
// terminated (an IMMEDIATE drain): there is no KV left to pull.
func (cs *ClusterSimulator) prefillGone(p *ParentRequest) bool {
	inst := cs.instanceByID(p.PrefillInstanceID)
	return inst != nil && inst.State == sim.InstanceStateTerminated
}

// dropP2PHandoffsFrom drops, when an IMMEDIATE drain terminates prefill pod inst, every p2p handoff
// from it whose decode sub-request its decode engine already holds without its first token: that
// engine would otherwise wait for a fetch from a pod that is gone (vLLM's p2p tier waits out its
// timeout, then recomputes the prompt), so the request is ended at once, dropped and counted once
// as the other handoffs from a terminated prefill pod are. In parent ID order (R2).
func (cs *ClusterSimulator) dropP2PHandoffsFrom(inst *InstanceSimulator) {
	if !cs.poolsConfigured() || !cs.poolMembership[string(inst.ID())].Has(PoolRolePrefill) {
		return
	}
	var orphans []*ParentRequest
	for _, p := range cs.parentRequests {
		if p.PrefillInstanceID == inst.ID() && p.P2P && p.DecodeSubReq != nil && handoffOpen(p) {
			orphans = append(orphans, p)
		}
	}
	sort.Slice(orphans, func(i, j int) bool { return orphans[i].ID < orphans[j].ID })
	for _, p := range orphans {
		cs.dropP2POrphan(p)
	}
}

// dropP2POrphan ends a p2p handoff whose prefill pod terminated: its decode sub-request is taken
// off its decode engine and the request is dropped. A decode sub-request still in its engine's
// admission pipeline is not on the engine yet; the drop is tried again at the next tick
// (P2POrphanDropEvent), which the pipeline's finite delay bounds (R19).
func (cs *ClusterSimulator) dropP2POrphan(p *ParentRequest) {
	if !handoffOpen(p) {
		return // it ended, or its decode has its first token, meanwhile
	}
	dec := cs.instanceByID(p.DecodeInstanceID)
	if dec == nil {
		panic(fmt.Sprintf("dropP2POrphan: %s's decode instance %q is not in the cluster", p.ID, p.DecodeInstanceID))
	}
	if !dec.EvictRequest(p.DecodeSubReq, cs.clock) {
		cs.schedule(&P2POrphanDropEvent{time: cs.clock + 1, parentReq: p}, &cs.kvConnectorSender)
		return
	}
	logrus.Warnf("[cluster] %s: its p2p prefill pod %s terminated before decode %s had the prompt — request dropped",
		p.ID, p.PrefillInstanceID, p.DecodeInstanceID)
	cs.clearPendingDecode(p.DecodeSubReqID)
	cs.releaseInFlight(string(p.DecodeInstanceID))
	cs.droppedAtDecodeKV++
	cs.endRequest(p.OriginalRequest, sim.FateDropped, sim.DropDecodeKV, cs.clock)
	cs.recordUnserved(p.OriginalRequest)
	cs.parentDone(p, cs.clock, DoneDropped)
	p.CompletionTime = cs.clock
}

// P2POrphanDropEvent retries dropP2POrphan. Class 6, the KV connector's.
type P2POrphanDropEvent struct {
	time      int64
	parentReq *ParentRequest
}

func (e *P2POrphanDropEvent) Timestamp() int64 { return e.time }
func (e *P2POrphanDropEvent) Priority() int    { return 6 }

// Execute tries the drop again.
func (e *P2POrphanDropEvent) Execute(cs *ClusterSimulator) { cs.dropP2POrphan(e.parentReq) }
