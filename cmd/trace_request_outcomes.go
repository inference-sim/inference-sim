package cmd

import (
	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
)

// traceRequestsWithOutcomes keeps the workload inputs on the parent request
// and reads prefill/decode outcomes from the same ledger as the Result.
// Only chunks the decoder delivers contribute client-visible chunk times.
// A preempted decode can have an estimated first-token time in the Result.
// The trace uses the decoder's first-token stamp when it exists (#2093).
func traceRequestsWithOutcomes(cs *cluster.ClusterSimulator, requests []*sim.Request) []*sim.Request {
	parents := cs.ParentRequests()
	if len(parents) == 0 {
		return requests
	}
	byID := make(map[string]*cluster.ParentRequest, len(parents))
	for _, parent := range parents {
		byID[parent.ID] = parent
	}
	exported := make([]*sim.Request, len(requests))
	for i, req := range requests {
		parent, disaggregated := byID[req.ID]
		if !disaggregated {
			exported[i] = req
			continue
		}
		view := *req
		view.State = sim.StateQueued
		outcome, ended := cs.Fates().Fate(req.ID)
		switch outcome.Fate {
		case sim.FateCompleted:
			view.State = sim.StateCompleted
		case sim.FateTimedOut:
			view.State = sim.StateTimedOut
		}
		dec := parent.DecodeSubReq
		view.TTFTSet = dec != nil && dec.TTFTSet
		if view.TTFTSet {
			first := dec.ArrivalTime + dec.FirstTokenTime
			view.FirstTokenTime = first - req.ArrivalTime
			// The trace writers sum ITL. Use the client's gaps so streaming
			// intervals do not count buffered tokens as delivered.
			view.ITL = dec.ClientITL
			// Output processing can place a token after the request's end even
			// when the engine emitted it before the client deadline or horizon.
			if ended && outcome.Fate != sim.FateCompleted {
				view.TTFTSet = first <= outcome.At
				at := first
				for chunkIndex, gap := range view.ITL {
					at += gap
					if at > outcome.At {
						view.ITL = view.ITL[:chunkIndex]
						break
					}
				}
			}
		}
		exported[i] = &view
	}
	return exported
}
