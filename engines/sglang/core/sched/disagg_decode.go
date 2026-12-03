// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/disaggregation/decode.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package sched

import (
	"math"
	"slices"

	"github.com/inference-sim/inference-sim/engines/sglang/core/cache"
	"github.com/inference-sim/inference-sim/engines/sglang/core/disagg"
)

// DecodeRetractionRefusal is the issue that ports decode retraction with its KV backup backend
// (disaggregation_decode_retraction_backup, arg_groups/fields/disagg.py:92-108@c4af57ff): a decode node that
// would retract is refused by name until then.
const DecodeRetractionRefusal = DecodeRefusal

// decodeReq is DecodeRequest (decode.py:422-449@c4af57ff): a request and the receiver of its KV.
type decodeReq struct {
	req      *Req
	receiver disagg.Receiver
	// waitingForInput is set when the receiver polled WaitingForInput: the handshake is done.
	waitingForInput     bool
	metadataBufferIndex int
	seq                 int
	// poll is the last raw poll, for a request held by the metadata gate.
	poll disagg.KVPoll
	// preFill is pre_alloc_fill_len when the request joined the preallocation queue, extendEnd its
	// extend_end when it joined the transfer queue (the counters of num_tokens_pending_prealloc and
	// num_tokens_pre_allocated).
	preFill, extendEnd int
	where              pdWhere
	// pendingMeta is the destination the overlap loop holds until the forward in flight is done
	// (decode.py:2398-2442): set by publishDestination, sent by publishPendingMetadata.
	pendingMeta *pendingMetadata
}

type pendingMetadata struct {
	pages []int64
	aux   int
}

// pdDecode is DecodePreallocQueue (decode.py:471-3300@c4af57ff) and DecodeTransferQueue (decode.py:3303-4060)
// on the default path: early allocation, no radix cache, no host receive, no hisparse, no LoRA, no
// sliding window. Like the prefill node's lists, each has a Watch so that a request is polled
// only when its receiver can have changed.
type pdDecode struct {
	prealloc *fifo[*decodeReq]
	transfer *fifo[*decodeReq]

	preWatch, trWatch *disagg.Watch
	preBySeq, trBySeq map[int]*decodeReq
	// held are the requests of the transfer queue whose metadata the overlap loop has not sent yet.
	held []*decodeReq
	// ready are the sequence numbers of the queue's requests that are waiting for input, ascending:
	// the only ones the preallocation loop looks at.
	ready []int
	// gated are the transfer requests whose receiver polled Success before their metadata landed.
	gated map[int]struct{}

	// prebuilt are the requests whose KV landed and whose first token the node sent since the
	// engine last took them (disagg_engine.go).
	prebuilt []string

	pollingCount                       int
	preallocTokens, preAllocatedTokens int
	maxTotalTokens                     int
}

func (s *Scheduler) initDecode() {
	s.pd.dc = &pdDecode{prealloc: newFifo[*decodeReq](), transfer: newFifo[*decodeReq](),
		preWatch: disagg.NewWatch(), trWatch: disagg.NewWatch(),
		preBySeq: map[int]*decodeReq{}, trBySeq: map[int]*decodeReq{}, gated: map[int]struct{}{},
		maxTotalTokens: s.cfg.MaxTotalNumTokens}
}

// pdDecodeAdd is DecodePreallocQueue.add (decode.py:1114-1167@c4af57ff) for a fresh request: one rejected at intake,
// or that can never fit, finishes at the door; any other gets a receiver, which handshakes
// with the prefill node (decode.py:1211-1231, 1426-1437).
func (s *Scheduler) pdDecodeAdd(r *Req) {
	d := s.pd.dc
	if isUnadmittedReject(r) {
		s.retireUnadmitted(r)
		return
	}
	// _check_if_req_exceed_kv_capacity (:1253-1298): no allocator ceiling of its own, so the token capacity.
	if preAllocFillLen(r) > d.maxTotalTokens {
		prepareAbort(r)
		s.retireUnadmitted(r)
		return
	}
	dr := &decodeReq{req: r, metadataBufferIndex: -1, seq: s.pd.nextSeq(), where: wherePrealloc}
	dr.receiver = s.pd.be.NewReceiver(*r.BootstrapRoom)
	dr.receiver.Wake(func() { s.decodeWake(dr) })
	r.pd.dec = dr
	s.trackPD(r)
	d.prealloc.Push(dr)
	d.preBySeq[dr.seq] = dr
	dr.preFill = preAllocFillLen(r)
	d.preallocTokens += dr.preFill
	d.preWatch.Dirty(dr.seq)
	// The prefill node's parallel info is known (one rank): init resolves it at once.
	dr.receiver.Init(0)
}

// wherePrealloc is the decode node's own place for a request.
const (
	wherePrealloc pdWhere = iota + 100
	whereDecodeTransfer
)

func (s *Scheduler) decodeWake(dr *decodeReq) {
	d := s.pd.dc
	switch dr.where {
	case wherePrealloc:
		d.preWatch.Dirty(dr.seq)
	case whereDecodeTransfer:
		d.trWatch.Dirty(dr.seq)
	}
}

func (d *pdDecode) removeReady(seq int) {
	if i, ok := slices.BinarySearch(d.ready, seq); ok {
		d.ready = slices.Delete(d.ready, i, i+1)
	}
}

// updateHandshakeWaiters is _update_handshake_waiters (decode.py:1447-1503@c4af57ff): the receivers whose state
// can have changed are polled; one whose handshake is done is ready for preallocation, one that
// failed aborts its request. It returns the aborted requests, in queue order.
func (s *Scheduler) updateHandshakeWaiters() []*decodeReq {
	d := s.pd.dc
	var failed []*decodeReq
	for _, seq := range d.preWatch.Take(s.pd.now) {
		dr := d.preBySeq[seq]
		if dr == nil {
			continue
		}
		poll := dr.receiver.Poll()
		s.pd.recordPoll("prealloc", dr.req.RID(), poll)
		switch poll {
		case disagg.Bootstrapping:
		case disagg.WaitingForInput:
			if !dr.waitingForInput {
				dr.waitingForInput = true
				i, _ := slices.BinarySearch(d.ready, seq)
				d.ready = slices.Insert(d.ready, i, seq)
			}
		case disagg.Failed:
			prepareAbort(dr.req)
			d.removeReady(seq)
			failed = append(failed, dr)
			continue
		default:
			panic("Unexpected poll case: " + poll.String())
		}
		d.preWatch.Rearm(seq, s.pd.now, dr.receiver.NextChange())
	}
	return failed
}

// needSpaceForSingleReq is _need_space_for_single_req (decode.py:2702-2718@c4af57ff): what the longest running
// request can still grow by, past the tokens the running requests hold.
func (s *Scheduler) needSpaceForSingleReq(retractable *int) int {
	if retractable == nil || len(s.running.Reqs) == 0 {
		return 0
	}
	maxReq := math.MinInt
	for _, x := range s.running.Reqs {
		maxReq = max(maxReq, min(x.MaxNewTokens, s.cfg.ClipMaxNewTokens)+len(x.C.OriginInputIDs))
	}
	return maxReq - *retractable
}

// activeReqCount is _active_req_count (decode.py:2720-2735@c4af57ff): the requests that hold or will hold decode room.
func (s *Scheduler) activeReqCount(extraReserved int) int {
	return len(s.running.Reqs) + s.pd.dc.transfer.Len() + len(s.waiting) + extraReserved
}

// activeReservedTokens is _active_reserved_tokens (decode.py:2754-2759@c4af57ff).
func (s *Scheduler) activeReservedTokens(extraReserved int) int {
	return s.cfg.PD.NumReservedDecodeTokens * s.activeReqCount(extraReserved)
}

// allocatableTokenBudgets is _allocatable_token_budgets (decode.py:2785-2843@c4af57ff) on the default path (a
// plain allocator, no decode radix cache): the free tokens, less the room reserved for the active
// requests' decode steps or the room the longest running request still needs, whichever is more,
// less the reservation of a prebuilt batch the last step ran, less the retracted requests' (none).
func (s *Scheduler) allocatableTokenBudgets(retractable *int, extraReserved int) int {
	need := s.needSpaceForSingleReq(retractable)
	reserved := s.activeReservedTokens(extraReserved)
	allocatable := s.alloc.AvailableSize() - max(reserved, need)
	// If the last prebuilt extend just finishes, and we enter move_preallocated immediately in the next
	// iteration, the extend batch is not in any queue, so its slots are added here.
	if s.last != nil && s.last.Mode == Prebuilt {
		allocatable -= s.cfg.PD.NumReservedDecodeTokens * len(s.last.Reqs)
	}
	return allocatable
}

// requiredAllocTokens is _required_alloc_tokens (decode.py:2928-2938@c4af57ff): the tokens a preallocation
// takes, whole pages.
func (s *Scheduler) requiredAllocTokens(fillLen, prefixLen int) int {
	ps := s.cfg.PageSize
	if ps == 1 {
		return fillLen - prefixLen
	}
	return (kvToPageNum(fillLen, ps) - kvToPageNum(prefixLen, ps)) * ps
}

// requiredAdmissionTokens is _required_admission_tokens (decode.py:632-642@c4af57ff): what admitting a request
// must find free: its allocation and the reservation, or its whole sequence, its decode up to the
// estimate cap, less what the running requests would give back if retracted, whichever is more.
func (s *Scheduler) requiredAdmissionTokens(r *Req, allocated, prefixLen, retractable int) int {
	return max(allocated+s.cfg.PD.NumReservedDecodeTokens,
		preAllocFillLen(r)-prefixLen+min(r.MaxNewTokens, s.cfg.ClipMaxNewTokens)-retractable)
}

// preAlloc is _pre_alloc (decode.py:2954-3118@c4af57ff) without a prefix: a row of the request table, then KV
// for the whole prompt, written into the row. It returns the slots the prefill node will write.
func (s *Scheduler) preAlloc(r *Req) []int64 {
	if _, ok := s.pool.Alloc([]*cache.Req{&r.C}); !ok {
		panic("req_pool_indices is full! There is a bug in memory estimation.")
	}
	fill := preAllocFillLen(r)
	r.C.KV.KVCommittedLen = fill
	// alloc_for_decode_prealloc (decode.py:3166-3230)
	r.C.KV.KVAllocatedLen = fill
	var kv []int64
	var ok bool
	if s.cfg.PageSize == 1 {
		kv, ok = s.alloc.Alloc(fill)
	} else {
		kv, ok = s.alloc.AllocExtend([]int{0}, []int{fill}, []int64{-1}, fill)
	}
	if !ok {
		panic("KV cache is full! Bug in memory estimation.")
	}
	s.pool.Write(*r.C.KV.ReqPoolIdx, 0, kv)
	// Decode-disagg allocates before batch assembly, so it binds the prefix here.
	r.RefreshFillIDs()
	r.C.PrefixLen = 0
	r.ExtendEnd = r.C.KV.KVCommittedLen
	return kv
}

// publishDestination is _publish_destination and _send_kv_metadata (decode.py:2095-2327, 2363-2464@c4af57ff): the
// receiver sends the prefill node the pages it will write and the metadata row that will carry the
// first token.
func (s *Scheduler) publishDestination(dr *decodeReq, fill int) {
	r := dr.req
	i, ok := s.pd.meta.Alloc()
	if !ok {
		panic("no metadata row after the availability check")
	}
	dr.metadataBufferIndex = i
	row := s.pool.Row(*r.C.KV.ReqPoolIdx)
	pages := kvToPageIndices(row[0:fill], s.cfg.PageSize)
	if s.cfg.EnableOverlap {
		// held: a forward still in flight may write pages this request was just given, and the peer's
		// transfer follows no stream, so the destination is sent once the forward is done (decode.py:2398-2442).
		// The event is recorded on the forward stream; the CPU oracle's completes by the next poll.
		dr.pendingMeta = &pendingMetadata{pages: pages, aux: i}
		s.pd.dc.held = append(s.pd.dc.held, dr)
		return
	}
	s.sendMetadata(dr, pages, i)
}

// sendMetadata is receiver.send_metadata and the record of the call.
func (s *Scheduler) sendMetadata(dr *decodeReq, pages []int64, aux int) {
	dr.receiver.SendMetadata(pages, aux, 0)
	if s.pd.record {
		s.pd.metadata = append(s.pd.metadata, MetadataRecord{Side: "decode", RID: dr.req.RID(), Room: *dr.req.BootstrapRoom,
			DstPages: len(pages), PrefixLen: 0, AuxIndex: aux})
	}
}

// publishPendingMetadata is DecodeTransferQueue.publish_pending_metadata (decode.py:3614-3646@c4af57ff): the
// destinations the overlap loop held go out once their forward is done, in queue order. A request that
// left the queue (failed) sends nothing.
func (s *Scheduler) publishPendingMetadata() {
	d := s.pd.dc
	if len(d.held) == 0 {
		return
	}
	held := d.held
	d.held = nil
	slices.SortFunc(held, func(a, b *decodeReq) int { return a.seq - b.seq })
	for _, dr := range held {
		if dr.pendingMeta == nil || dr.receiver == nil {
			continue
		}
		m := dr.pendingMeta
		dr.pendingMeta = nil
		s.sendMetadata(dr, m.pages, m.aux)
	}
}

// movePreallocated is DecodePreallocQueue.move_preallocated (decode.py:1653-2038@c4af57ff): in queue order,
// each request whose handshake is done is admitted while the free tokens cover its reservation
// and a row and a metadata row are free; the first that does not fit stops the pass (FIFO). An
// admitted request gets its KV and sends its destination, and joins the transfer queue.
func (s *Scheduler) movePreallocated() {
	d := s.pd.dc
	failed := s.updateHandshakeWaiters()
	if d.prealloc.Len() == 0 {
		// Nothing to preallocate: skip the capacity budgets below.
		return
	}
	// First, remove all failed requests from the queue.
	for _, dr := range failed {
		dr.receiver.Clear()
		dr.receiver = nil
		s.noteFinished(dr.req)
	}
	for _, dr := range failed {
		d.leavePrealloc(dr)
	}
	var retractable *int
	var allocatable int
	budgets := false
	var admitted []*decodeReq
	for i := 0; i < len(d.ready); i++ {
		dr := d.preBySeq[d.ready[i]]
		if s.pd.meta.AvailableSize() <= 0 {
			break
		}
		if s.pool.AvailableSize() <= 0 {
			break
		}
		if !budgets {
			// The sum of inflight tokens and allocatable tokens must exceed the maximum input+output length of
			// each inflight request, or a running request may decode out of memory while every other request
			// sits in the transfer queue, where it cannot be retracted (:1675-1682).
			n := 0
			for _, x := range s.running.Reqs {
				n += len(x.C.OriginInputIDs) + len(x.C.OutputIDs)
			}
			retractable = &n
			allocatable = s.allocatableTokenBudgets(retractable, 0)
			budgets = true
		}
		r := dr.req
		fill := preAllocFillLen(r)
		required := s.requiredAllocTokens(fill, 0)
		admission := s.requiredAdmissionTokens(r, required, 0, *retractable)
		if admission > allocatable {
			break
		}
		s.preAlloc(r)
		// Recompute from the actual pool state for the next queue entry.
		allocatable = s.allocatableTokenBudgets(retractable, len(admitted)+1)
		r.C.KV.CacheProtectedLen = 0
		s.publishDestination(dr, fill)
		admitted = append(admitted, dr)
	}
	d.ready = d.ready[len(admitted):]
	for _, dr := range admitted {
		dr.waitingForInput = false
	}
	for _, dr := range admitted {
		d.leavePrealloc(dr)
		dr.where, dr.seq = whereDecodeTransfer, s.pd.nextSeq()
		dr.extendEnd = dr.req.ExtendEnd
		d.preAllocatedTokens += dr.extendEnd
		d.transfer.Push(dr)
		d.trBySeq[dr.seq] = dr
		d.trWatch.Dirty(dr.seq)
	}
}

func (d *pdDecode) leavePrealloc(dr *decodeReq) {
	d.prealloc.Remove(dr)
	delete(d.preBySeq, dr.seq)
	d.removeReady(dr.seq)
	d.preallocTokens -= dr.preFill
	dr.where = 0
}

// commitTransferToReq is DecodeTransferQueue._commit_transfer_to_req (decode.py:3403-3564@c4af57ff): the prefill
// node's first token, read from the metadata row, becomes the request's first output; false when the
// row was not written for this request's room (the request aborts).
func (s *Scheduler) commitTransferToReq(dr *decodeReq) bool {
	r := dr.req
	row := s.pd.bufs.Get(dr.metadataBufferIndex)
	if row.Room != *r.BootstrapRoom {
		prepareAbort(r)
		dr.receiver.Clear()
		dr.receiver = nil
		return false
	}
	r.C.OutputIDs = append(r.C.OutputIDs, row.OutputID)
	r.CachedTokens = row.CachedTokens
	// Seed already_computed with the prefill's report, so that prepare_for_prebuilt adds only decode-side reuse.
	r.AlreadyComputed = r.CachedTokens
	dr.receiver.Clear()
	dr.receiver = nil
	return true
}

// moveTransferred is DecodeTransferQueue.move_transferred_with_outcomes (decode.py:3648-3873@c4af57ff): the
// receivers that can have changed are polled (a Success whose metadata row is not yet written
// polls as Transferring); a request whose KV has landed takes its first token and joins the waiting
// queue, one that failed aborts. The finished requests free their metadata rows.
func (s *Scheduler) moveTransferred() {
	d := s.pd.dc
	if d.transfer.Len() == 0 {
		return
	}
	seqs := d.trWatch.Take(s.pd.now)
	fresh := seqs
	if len(d.gated) != 0 {
		seqs = slices.Clone(fresh)
		for q := range d.gated {
			if _, ok := slices.BinarySearch(fresh, q); !ok {
				seqs = append(seqs, q)
			}
		}
		slices.Sort(seqs)
	}
	var transferred, removed []*decodeReq
	for _, seq := range seqs {
		dr := d.trBySeq[seq]
		if dr == nil {
			continue
		}
		if _, ok := slices.BinarySearch(fresh, seq); ok {
			dr.poll = dr.receiver.Poll()
			s.pd.recordPoll("transfer", dr.req.RID(), dr.poll)
		}
		poll := disagg.MetadataGate(dr.poll, s.pd.bufs.Get(dr.metadataBufferIndex))
		delete(d.gated, seq)
		switch poll {
		case disagg.Failed:
			prepareAbort(dr.req)
			s.noteFinished(dr.req)
			removed = append(removed, dr)
			continue
		case disagg.Success:
			if s.commitTransferToReq(dr) {
				transferred = append(transferred, dr)
			} else {
				s.noteFinished(dr.req)
			}
			removed = append(removed, dr)
			continue
		case disagg.Bootstrapping, disagg.WaitingForInput, disagg.Transferring:
			if dr.poll == disagg.Success {
				d.gated[seq] = struct{}{}
				continue
			}
		default:
			panic("Unexpected poll case: " + poll.String())
		}
		d.trWatch.Rearm(seq, s.pd.now, dr.receiver.NextChange())
	}
	for _, dr := range removed {
		if dr.receiver != nil {
			dr.receiver.Clear()
			dr.receiver = nil
		}
		if dr.req.Finished() {
			s.releaseKVCache(dr.req, false)
		}
	}
	for _, dr := range removed {
		// Reset so the next owner sees "not yet written".
		s.pd.bufs.ClearSlot(dr.metadataBufferIndex)
		s.pd.meta.Free(dr.metadataBufferIndex)
		d.transfer.Remove(dr)
		delete(d.trBySeq, dr.seq)
		d.preAllocatedTokens -= dr.extendEnd
		dr.where = 0
	}
	for _, dr := range transferred {
		s.waiting = append(s.waiting, dr.req)
	}
	// self.publish_pending_metadata(polls) (decode.py:3863).
	s.publishPendingMetadata()
}

// processDecodeQueue is process_decode_queue (decode.py:4541-4597@c4af57ff) for the default path: the queues are polled
// every disaggregation_decode_polling_interval iterations, the preallocation first, then the transfer.
func (s *Scheduler) processDecodeQueue() {
	d := s.pd.dc
	// try to resume retracted requests: none is ever retracted (a retraction is refused).
	// Held destinations go out before the queues move (decode.py:4558-4559).
	s.publishPendingMetadata()
	d.pollingCount = (d.pollingCount + 1) % s.cfg.PD.DecodePollingInterval
	if d.pollingCount%s.cfg.PD.DecodePollingInterval == 0 {
		s.movePreallocated()
		s.moveTransferred()
	}
}

// getNewPrebuiltBatch is _get_new_prebuilt_batch and get_new_prebuilt_batch (decode.py:4239-4268, 4380-4463@c4af57ff):
// as many waiting requests as the running batch has room for join as a batch of completed prefills.
func (s *Scheduler) getNewPrebuiltBatch(running *Batch) *Batch {
	if len(s.waiting) == 0 {
		return nil
	}
	batchSize := min(s.pool.Size(), s.cfg.MaxRunningRequests)
	n := max(0, min(batchSize-running.Size(), len(s.waiting)))
	if n == 0 {
		return nil
	}
	canRun := slices.Clone(s.waiting[:n])
	s.waiting = slices.Clone(s.waiting[n:])
	for _, r := range canRun {
		s.pd.dc.prebuilt = append(s.pd.dc.prebuilt, r.RID())
		s.initNextRoundInput(r, true)
		// Truncate fill_len to kv_committed_len so checkpoint only sees committed KV.
		r.ExtendEnd = r.C.KV.KVCommittedLen
	}
	nb := &Batch{Reqs: canRun}
	nb.prepareForPrebuilt()
	for _, r := range canRun {
		// process_prebuilt (decode_schedule_batch_mixin.py:104-150@c4af57ff): publish the KV the prefill computed.
		s.checkpointKVCache(r)
	}
	return nb
}

// prepareForPrebuilt is ScheduleBatch.prepare_for_prebuilt (decode_schedule_batch_mixin.py:21-102@c4af57ff).
func (b *Batch) prepareForPrebuilt() {
	b.Mode = Prebuilt
	b.ReqPoolIndices, b.SeqLens, b.PrefixLens, b.ExtendLens, b.ExtendNumTokens = nil, nil, nil, nil, 0
	for _, r := range b.Reqs {
		pre := r.C.PrefixLen
		seq := preAllocFillLen(r)
		b.ReqPoolIndices = append(b.ReqPoolIndices, *r.C.KV.ReqPoolIdx)
		b.SeqLens = append(b.SeqLens, seq)
		b.PrefixLens = append(b.PrefixLens, pre)
		b.ExtendLens = append(b.ExtendLens, r.ExtendLen())
		b.ExtendNumTokens += r.ExtendLen()
		if !r.RetractedStain {
			// Clamp to avoid double-counting: already_computed was seeded from the prefill's report.
			r.CachedTokens += max(0, pre-r.AlreadyComputed)
			r.AlreadyComputed = seq
		}
		r.IsRetracted = false
	}
}

// processBatchResultPrebuilt is process_batch_result_prebuilt (batch_result_processor.py:190-210@c4af57ff): a
// request whose one token from the prefill node already ends it (max_new_tokens 1, or an end-of-sequence
// token) finishes here and frees its KV.
func (s *Scheduler) processBatchResultPrebuilt(b *Batch) {
	for _, r := range b.Reqs {
		r.UpdateFinishState(s.cfg.EOSTokenIDs)
		if r.Finished() {
			s.releaseKVCache(r, true)
		}
	}
	for _, r := range b.Reqs {
		if r.Finished() {
			s.noteFinished(r)
		}
	}
}

// getNextDisaggDecodeBatchToRun is get_next_disagg_decode_batch_to_run (decode.py:4207-4237@c4af57ff).
func (s *Scheduler) getNextDisaggDecodeBatchToRun() *Batch {
	running := s.running
	if nb := s.getNewPrebuiltBatch(running); nb != nil {
		s.processBatchResultPrebuilt(nb)
		nb.FilterBatch(nil)
		if !nb.IsEmpty() {
			if running.IsEmpty() {
				running = nb
			} else {
				running.MergeBatch(nb)
			}
		}
	}
	var ret *Batch
	if !running.IsEmpty() {
		running = s.updateRunningBatch(running)
		if !running.IsEmpty() {
			ret = running
		}
	}
	s.running = running
	return ret
}

// iterateDecode is one iteration of event_loop_normal_disagg_decode (decode.py:4063-4106@c4af57ff).
func (s *Scheduler) iterateDecode(arrivals []Arrival) {
	for _, a := range arrivals {
		s.handleGenerateRequest(a)
	}
	s.recvRequests()
	s.processDecodeQueue()
	batch := s.getNextDisaggDecodeBatchToRun()
	if batch != nil {
		s.pd.forwards = append(s.pd.forwards, s.runBatch(batch))
		s.processBatchResult(batch)
	} else if s.pdFullyIdle() {
		s.onIdle()
	}
	s.last = batch
	s.pdSpin(batch)
}

// iterateDecodeOverlap is one iteration of event_loop_overlap_disagg_decode (decode.py:4108-4183@c4af57ff)
// with its deferred preallocation off (SGLANG_ENABLE_NV_MEGA_PDDEC_RUNTIME_OPTIMIZATION defaults off): the
// next decode batch is launched before the result of the last is processed.
func (s *Scheduler) iterateDecodeOverlap(arrivals []Arrival) {
	for _, a := range arrivals {
		s.handleGenerateRequest(a)
	}
	s.recvRequests()
	s.processDecodeQueue()
	early := s.shouldProcessLastBatchEarly(s.last)
	if early {
		s.popAndProcess()
	}
	batch := s.getNextDisaggDecodeBatchToRun()
	if batch != nil {
		s.pd.forwards = append(s.pd.forwards, s.runBatch(batch))
		s.resultQueue = append(s.resultQueue, batch.snapshot())
	}
	if s.last != nil {
		if !early {
			s.popAndProcess()
		}
	} else if batch == nil && s.pdFullyIdle() {
		s.onIdle()
	}
	s.last = batch
	s.pdSpin(batch)
}
