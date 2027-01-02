package sim

import (
	"cmp"
	"container/heap"
	"fmt"
	"slices"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// Abandon ends every live request on an instance at an IMMEDIATE drain.
// Only requests that reached the engine need Finish. Expired admissions
// time out. All others count as unservable drops. Callbacks run at the
// drain tick in request ID order (R2). Abandon returns only the drop count.
func (d *EngineDriver) Abandon(now int64) int {
	defer d.drainPeer(now)
	requests := make([]*Request, 0, len(d.reqs))
	for _, r := range d.reqs {
		if r != nil && r.req.State != StateCompleted && r.req.State != StateTimedOut {
			requests = append(requests, r.req)
		}
	}
	// Detach admissions before notifying the cluster. A push pair's callback
	// aborts the other leg and must not find this leg still pending.
	before := len(d.eventQueue)
	d.eventQueue = slices.DeleteFunc(d.eventQueue, func(e eventEntry) bool {
		req := d.liveAdmission(e)
		if req == nil {
			return false
		}
		d.takeLeg(req.ID)
		requests = append(requests, req)
		return true
	})
	if len(d.eventQueue) != before {
		heap.Init(&d.eventQueue)
	}

	slices.SortFunc(requests, func(a, b *Request) int { return cmp.Compare(a.ID, b.ID) })
	dropped := 0
	for _, req := range requests {
		if d.reqs[req.ID] != nil {
			if err := d.eng.Finish(req.ID, engine.FinishAbort, now); err != nil {
				panic(fmt.Sprintf("engine driver: Finish(%s, abort): %v", req.ID, err))
			}
			d.noteFreed(req.ID)
			d.abandonWrites(req.ID, now)
			d.dropReq(req.ID)
			d.unserved = markUnserved(d.unserved, req.ID)
		} else if d.expireAdmission(req, now) {
			continue
		}
		dropped++
		d.Metrics.DroppedUnservable++
		d.Metrics.RecordUnserved(req, false)
		if req.TTFTSet && req.ArrivalTime+req.FirstTokenTime <= now {
			// Keep the observed output without counting the drop again at the horizon.
			d.Metrics.markFailed(req.ID)
		} else {
			delete(d.Metrics.Requests, req.ID)
			delete(d.Metrics.RequestTTFTs, req.ID)
			delete(d.Metrics.RequestITLs, req.ID)
		}
		// As finish: a drop reaches the done callback as StateQueued.
		req.State = StateQueued
		d.done(req, now)
	}
	return dropped
}
