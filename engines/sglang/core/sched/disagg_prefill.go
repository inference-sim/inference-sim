// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/disaggregation/prefill.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package sched

import (
	"slices"

	"github.com/inference-sim/inference-sim/engines/sglang/core/disagg"
)

// pdPrefill is the prefill node's PrefillBootstrapQueue (prefill.py:272-676@c4af57ff) and its sending
// queue (disagg_prefill_transfer_queue). The default path of the pin is modelled: optimistic prefill
// off, so a request leaves the bootstrap queue only once the decode node's destination is known and
// it holds a metadata row.
//
// Each list has a Watch: SGLang polls every request of a list at every iteration, and this port
// polls only those whose sender can have changed (an event, or a delay that has run out), reading
// them in list order. The decisions are the same, because a request nothing happened to polls as
// it did.
type pdPrefill struct {
	bootstrap *fifo[*Req]
	transfer  *fifo[*Req]

	bsWatch, waitWatch, trWatch *disagg.Watch
	bsBySeq, waitBySeq, trBySeq map[int]*Req
	// blocked are the bootstrapped requests that found no metadata row; they retry when one is free.
	blocked     map[int]struct{}
	maxInputLen int
}

// maxBootstrapInputLen is max_bootstrap_input_len (prefill.py:213-220@c4af57ff): the longest prompt
// admission can ever fit on an empty pool.
func maxBootstrapInputLen(capacity, pageSize, shardSize int) int {
	return floorDiv(capacity-shardSize*pageSize-3, pageSize) * pageSize
}

func floorDiv(a, b int) int {
	q := a / b
	if a%b != 0 && (a < 0) != (b < 0) {
		q--
	}
	return q
}

func (s *Scheduler) initPrefill() {
	p := &pdPrefill{bootstrap: newFifo[*Req](), transfer: newFifo[*Req](),
		bsWatch: disagg.NewWatch(), waitWatch: disagg.NewWatch(), trWatch: disagg.NewWatch(),
		bsBySeq: map[int]*Req{}, waitBySeq: map[int]*Req{}, trBySeq: map[int]*Req{},
		blocked: map[int]struct{}{}, maxInputLen: s.cfg.PD.MaxBootstrapInputLen}
	if p.maxInputLen == 0 {
		p.maxInputLen = maxBootstrapInputLen(s.cfg.MaxTotalNumTokens, s.cfg.PageSize, 1)
	}
	s.pd.pf = p
}

// enter puts a request in one of the node's lists, with the next sequence number.
func (p *pdPrefill) enter(s *Scheduler, r *Req, w pdWhere) {
	p.leave(r)
	r.pd.where, r.pd.seq = w, s.pd.nextSeq()
	switch w {
	case whereBootstrap:
		p.bootstrap.Push(r)
		p.bsBySeq[r.pd.seq] = r
		p.bsWatch.Dirty(r.pd.seq)
	case whereWaiting:
		p.waitBySeq[r.pd.seq] = r
		p.waitWatch.Dirty(r.pd.seq)
	case whereTransfer:
		p.transfer.Push(r)
		p.trBySeq[r.pd.seq] = r
		p.trWatch.Dirty(r.pd.seq)
	}
}

// leave takes a request out of the list it is in (the list of the waiting queue is s.waiting, which
// the caller edits).
func (p *pdPrefill) leave(r *Req) {
	switch r.pd.where {
	case whereBootstrap:
		p.bootstrap.Remove(r)
		delete(p.bsBySeq, r.pd.seq)
		delete(p.blocked, r.pd.seq)
	case whereWaiting:
		delete(p.waitBySeq, r.pd.seq)
	case whereTransfer:
		p.transfer.Remove(r)
		delete(p.trBySeq, r.pd.seq)
	}
	r.pd.where = whereNone
}

// pdPrefillAdd is PrefillBootstrapQueue.add (prefill.py:562-585@c4af57ff): a request rejected at intake, or too
// long for the pool, finishes at the door; any other gets a sender and waits to bootstrap.
func (s *Scheduler) pdPrefillAdd(r *Req) {
	p := s.pd.pf
	if isUnadmittedReject(r) {
		s.retireUnadmitted(r)
		return
	}
	if len(r.C.OriginInputIDs) > p.maxInputLen {
		// _check_if_req_exceed_kv_capacity (:586-594)
		prepareAbort(r)
		s.retireUnadmitted(r)
		return
	}
	// create_sender (:512-527)
	r.pd.sender = s.pd.be.NewSender(*r.BootstrapRoom)
	r.pd.sender.Wake(func() { s.pdWake(r) })
	s.trackPD(r)
	r.PendingBootstrap = true
	p.enter(s, r, whereBootstrap)
}

// ensureMetadataBuffer is ensure_metadata_buffer (prefill.py:529-537@c4af57ff).
func (s *Scheduler) ensureMetadataBuffer(r *Req) bool {
	if r.MetadataBufferIndex >= 0 {
		return true
	}
	i, ok := s.pd.meta.Alloc()
	if !ok {
		return false
	}
	r.MetadataBufferIndex = i
	return true
}

// maybeReleaseMetadataBuffer is maybe_release_metadata_buffer (prefill.py:222-234@c4af57ff).
func (s *Scheduler) maybeReleaseMetadataBuffer(r *Req) {
	if r.MetadataBufferIndex >= 0 {
		s.pd.meta.Free(r.MetadataBufferIndex)
		r.MetadataBufferIndex = -1
	}
}

// finalizeBootstrap is finalize_bootstrap (prefill.py:539-554@c4af57ff): the sender learns how many pages it
// will send and where the first token goes. False when no metadata row is free.
func (s *Scheduler) finalizeBootstrap(r *Req) bool {
	if !r.PendingBootstrap {
		panic("finalize_bootstrap is not idempotent")
	}
	if !s.ensureMetadataBuffer(r) {
		return false
	}
	prefix := r.pd.sender.PopDecodePrefixLen()
	r.StartSendIdx = prefix
	r.DisaggDecodePrefixLen = prefix
	r.pd.sender.Init(kvToPageNum(len(r.C.OriginInputIDs)-prefix, s.cfg.PageSize), r.MetadataBufferIndex)
	r.PendingBootstrap = false
	return true
}

// moveBootstrapped is PrefillBootstrapQueue.move_bootstrapped (prefill.py:606-668@c4af57ff) with optimistic
// prefill off: a request whose sender polls WaitingForInput and finds a metadata row joins the
// waiting queue; one that polls Failed is aborted; one still Bootstrapping stays.
func (s *Scheduler) pdMoveBootstrapped() {
	p := s.pd.pf
	if p.bootstrap.Len() == 0 {
		return
	}
	fresh := p.bsWatch.Take(s.pd.now)
	seqs := fresh
	if len(p.blocked) > 0 && s.pd.meta.AvailableSize() > 0 {
		// A request blocked on a metadata row polled WaitingForInput, and still does.
		seqs = slices.Clone(fresh)
		for q := range p.blocked {
			if _, ok := slices.BinarySearch(fresh, q); !ok {
				seqs = append(seqs, q)
			}
		}
		slices.Sort(seqs)
	}
	var moved []*Req
	for _, seq := range seqs {
		r := p.bsBySeq[seq]
		if r == nil {
			continue
		}
		poll := r.pd.poll
		if _, ok := slices.BinarySearch(fresh, seq); ok {
			poll = r.pd.sender.Poll()
			r.pd.poll = poll
			s.pd.recordPoll("bootstrap", r.RID(), poll)
		}
		switch poll {
		case disagg.Failed:
			s.handleBootstrapFailure(r)
			continue
		case disagg.Bootstrapping:
			// can_prefill_before_bootstrap is false: no optimistic attempts, and the policy is "early".
		case disagg.WaitingForInput:
			if !s.finalizeBootstrap(r) {
				p.blocked[seq] = struct{}{}
				continue
			}
			delete(p.blocked, seq)
			moved = append(moved, r)
			continue
		default:
			panic("Unexpected poll state " + poll.String() + " for req " + r.RID() + " in move_bootstrapped")
		}
		p.bsWatch.Rearm(seq, s.pd.now, r.pd.sender.NextChange())
	}
	for _, r := range moved {
		p.leave(r)
		s.waiting = append(s.waiting, r)
		r.WaitQueueEntryStep = s.step
		r.ArrivalProcessedTokens = s.processedTokens
		p.enter(s, r, whereWaiting)
	}
}

// retireAbortedPrefill releases the sender and KV after the final result
// (python/sglang/srt/disaggregation/prefill.py:1590-1603@c4af57ff).
func (s *Scheduler) retireAbortedPrefill(r *Req) {
	s.releasePrefillSender(r)
	s.releaseKVCache(r, false)
}

// handleBootstrapFailure is handle_bootstrap_failure (prefill.py:1605-1625@c4af57ff): the request aborts, its
// sender and metadata row are released, and whatever KV it holds is freed.
func (s *Scheduler) handleBootstrapFailure(r *Req) {
	p := s.pd.pf
	prepareAbort(r)
	s.releasePrefillSender(r)
	if r.pd.where == whereWaiting {
		s.waiting = slices.DeleteFunc(s.waiting, func(x *Req) bool { return x == r })
	}
	// Only a request in the bootstrap or waiting queue is polled, and with optimistic prefill off it
	// holds no KV yet, so there is none to release.
	p.leave(r)
	s.noteFinished(r)
}

// A concluded sender still owns its room and decode metadata
// (python/sglang/srt/disaggregation/prefill.py:716-735@c4af57ff).
func (s *Scheduler) releasePrefillSender(r *Req) {
	r.pd.sender.Clear()
	s.maybeReleaseMetadataBuffer(r)
	r.PendingBootstrap = false
}

// resolveWaitingQueueBootstrap is resolve_waiting_queue_bootstrap (prefill.py:737-764@c4af57ff): the waiting
// requests are polled before admission, to abort one whose decode peer failed. With optimistic
// prefill off no waiting request is pending, so a WaitingForInput poll changes nothing.
func (s *Scheduler) resolveWaitingQueueBootstrap() {
	p := s.pd.pf
	for _, seq := range p.waitWatch.Take(s.pd.now) {
		r := p.waitBySeq[seq]
		if r == nil {
			continue
		}
		poll := r.pd.sender.Poll()
		r.pd.poll = poll
		s.pd.recordPoll("waiting", r.RID(), poll)
		if poll == disagg.Failed {
			s.handleBootstrapFailure(r)
			continue
		}
		p.waitWatch.Rearm(seq, s.pd.now, r.pd.sender.NextChange())
	}
}

// getNextDisaggPrefillBatchToRun is get_next_disagg_prefill_batch_to_run (prefill.py:830-866@c4af57ff).
func (s *Scheduler) getNextDisaggPrefillBatchToRun() *Batch {
	running := s.running
	// HACK (byronhsu): reset the flag because update_running_batch is never entered (:848-851).
	running.BatchIsFull = false
	s.resolveWaitingQueueBootstrap()
	s.processPrefillChunk(s.last)
	nb, running := s.getNewBatchPrefill(running)
	s.running = running
	if nb != nil {
		p := s.pd.pf
		for _, r := range nb.Reqs {
			r.pd.prefillPasses++
			if r.pd.where == whereWaiting {
				p.leave(r)
			}
		}
	}
	return nb
}

// checkpointDisaggPrefill is checkpoint_disagg_prefill (prefill.py:707-714@c4af57ff) without a
// write-through cache.
func (s *Scheduler) checkpointDisaggPrefill(r *Req) { s.checkpointKVCache(r) }

// processPrefillChunk is process_prefill_chunk (prefill.py:1662-1711@c4af57ff) for the normal loop: the chunk
// the last batch computed is published and its KV sent before the next chunk is admitted.
func (s *Scheduler) processPrefillChunk(last *Batch) {
	exclude := map[*Req]bool{}
	if r := s.chunkedReq; r != nil {
		exclude[r] = true
		// A parked chunk computed no new KV to checkpoint or send.
		computed := r.ExtendEnd > r.C.PrefixLen
		if computed {
			s.checkpointDisaggPrefill(r)
		}
		// check_bootstrap: a request past bootstrap is not pending, and is not polled.
		if computed && s.cfg.EnableOverlap {
			// Delay KV transfer to process_batch_result_disagg_prefill when overlap is enabled, to ensure the
			// results are resolved (:1693-1697).
			r.TmpEndIdx = min(r.ExtendEnd, len(r.C.OriginInputIDs))
		} else if computed {
			s.sendKVChunk(r, false, nil)
		}
	}
	if last != nil && (last.Mode == Extend || last.Mode == Mixed) {
		if last.ChunkedReq != nil {
			exclude[last.ChunkedReq] = true
		}
		// The running batch is empty on a prefill node, so the batch_is_full flags SGLang clears here are already clear.
		last.FilterBatch(exclude)
	}
}

// clampKVSendEnd is clamp_kv_send_end (prefill.py:150-163@c4af57ff): a send that is not the last stays within the
// prefix the tree protects from deduplication.
func (s *Scheduler) clampKVSendEnd(r *Req, end int) int {
	if !s.tree.SupportsPrefixSharing() {
		return end
	}
	return min(end, r.C.KV.CacheProtectedLen)
}

// maybeSendCachedPrefixChunk is maybe_send_cached_prefix_chunk (prefill.py:1714-1752@c4af57ff), which
// run_batch calls for each request of a prefill batch before the forward pass
// (scheduler.py:5456-5462@c4af57ff): the part of the prompt the prefix cache already holds is sent
// at once, overlapping the forward pass of the rest. SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX is on by default.
func (s *Scheduler) maybeSendCachedPrefixChunk(r *Req) {
	if r.PendingBootstrap {
		return
	}
	cachedEnd := r.C.PrefixLen
	if cachedEnd <= r.StartSendIdx {
		return
	}
	// DCP radix hits can end on a boundary that is not a whole page; the final send covers them.
	if cachedEnd%s.cfg.PageSize != 0 {
		return
	}
	s.sendKVChunk(r, false, &cachedEnd)
}

// sendKVChunk is send_kv_chunk and _send_kv_chunk (prefill.py:1754-2086@c4af57ff) on the default path:
// no checksum, no staging, no transfer limit. A send that is not the last ends on a page boundary, so
// that the partial last page goes with the next send. endIdx nil is "up to what is computed".
func (s *Scheduler) sendKVChunk(r *Req, last bool, endIdx *int) {
	ps := s.cfg.PageSize
	start := r.StartSendIdx
	end := min(r.ExtendEnd, len(r.C.OriginInputIDs))
	if endIdx != nil {
		end = *endIdx
	}
	if !last {
		end = s.clampKVSendEnd(r, end)
		// If not the last chunk and the last page is partial, delay the last partial page to the next send.
		end -= end % ps
	}
	if end < start {
		return
	}
	if last {
		// self.disagg_metadata_buffers.set_buf(req) (:1858-1866)
		s.pd.bufs.Set(r.MetadataBufferIndex, disagg.MetadataRow{OutputID: r.C.OutputIDs[0], CachedTokens: r.CachedTokens,
			Room: *r.BootstrapRoom})
	}
	sender := r.pd.sender
	// get_max_transfer_tokens is None: one segment.
	row := s.pool.Row(*r.C.KV.ReqPoolIdx)
	pages := kvToPageIndices(row[start:end], ps)
	segmentIsLast := last
	if sender.ShouldSendKVChunk(len(pages), segmentIsLast) {
		if s.pd.record {
			s.pd.sends = append(s.pd.sends, SendRecord{Side: "prefill", RID: r.RID(), Room: *r.BootstrapRoom, StartIdx: start,
				EndIdx: end, LastChunk: segmentIsLast, NumPages: len(pages), Tokens: end - start})
		}
		sender.Send(pages, end-start, disagg.Segment{Start: start, End: end, Last: segmentIsLast})
	}
	r.StartSendIdx = end
}

// processBatchResultDisaggPrefill is process_batch_result_disagg_prefill (prefill.py:1161-1412@c4af57ff) for
// the normal loop: each request whose prefill is complete takes its first token, is published,
// joins the sending queue and sends its last KV segment; a chunk in the middle of a prompt only ends.
func (s *Scheduler) processBatchResultDisaggPrefill(b *Batch) {
	for _, r := range b.Reqs {
		r.pd.prefillPasses--
		// Only the last result can release an aborted request's KV
		// (python/sglang/srt/disaggregation/prefill.py:1240-1248,1345-1358@c4af57ff).
		if isAborted(r) {
			if r.pd.prefillPasses == 0 {
				s.retireAbortedPrefill(r)
				s.noteFinished(r)
			}
			continue
		}
		if r == b.ChunkedReq {
			// being chunked reqs' prefill is not finished; in non-overlap mode KV is sent in process_prefill_chunk.
			// With overlap it is sent here, up to the end process_prefill_chunk set (:1357-1363). A chunked
			// request still chunks: the batch that follows this result holds it (inflight_steps > 1, :1349).
			if s.cfg.EnableOverlap && !r.PendingBootstrap {
				end := r.TmpEndIdx
				s.sendKVChunk(r, false, &end)
			}
			continue
		}
		r.C.OutputIDs = append(r.C.OutputIDs, s.tokenFor(r))
		s.checkpointDisaggPrefill(r)
		s.pd.pf.enter(s, r, whereTransfer)
		if !r.PendingBootstrap {
			s.sendKVChunk(r, true, nil)
		}
	}
	if s.cfg.EnableMetrics || s.cfg.EnableKVEvents {
		s.reportPrefill(b)
	}
}

// processDisaggPrefillTransferQueue is process_disagg_prefill_transfer_queue (prefill.py:1423-1562@c4af57ff):
// the sending requests are polled; one whose transfer is done finishes (its KV is published
// and freed), one whose transfer failed aborts; then the finished ones free their metadata rows.
func (s *Scheduler) processDisaggPrefillTransferQueue() {
	p := s.pd.pf
	if p.transfer.Len() == 0 {
		return
	}
	var done []*Req
	for _, seq := range p.trWatch.Take(s.pd.now) {
		r := p.trBySeq[seq]
		if r == nil {
			continue
		}
		poll := r.pd.sender.Poll()
		r.pd.poll = poll
		s.pd.recordPoll("transfer", r.RID(), poll)
		switch poll {
		case disagg.WaitingForInput, disagg.Transferring:
			// todo: set Transferring correctly in backend
		case disagg.Success:
			if !isAborted(r) {
				r.FinishedReason, r.C.Finished = "length", true
			}
			p.leave(r)
			s.releaseKVCache(r, true)
			done = append(done, r)
			continue
		case disagg.Failed:
			s.handleInflightTransferFailure(r)
			done = append(done, r)
			continue
		default:
			panic("Unexpected poll state " + poll.String() + " for req " + r.RID() + " in transfer queue")
		}
		p.trWatch.Rearm(seq, s.pd.now, r.pd.sender.NextChange())
	}
	// Stream requests which have finished transfer.
	for _, r := range done {
		s.noteFinished(r)
	}
	for _, r := range done {
		s.releasePrefillSender(r)
	}
}

// handleInflightTransferFailure is handle_inflight_transfer_failure (prefill.py:1564-1590@c4af57ff).
func (s *Scheduler) handleInflightTransferFailure(r *Req) {
	if !isAborted(r) {
		prepareAbort(r)
	}
	s.pd.pf.leave(r)
	s.releaseKVCache(r, false)
}

// iteratePrefill is one iteration of event_loop_normal_disagg_prefill (prefill.py:868-908@c4af57ff).
func (s *Scheduler) iteratePrefill(arrivals []Arrival) {
	for _, a := range arrivals {
		s.handleGenerateRequest(a)
	}
	s.recvRequests()
	s.pdMoveBootstrapped()
	batch := s.getNextDisaggPrefillBatchToRun()
	if batch != nil {
		for _, r := range batch.Reqs {
			s.maybeSendCachedPrefixChunk(r)
		}
		s.pd.forwards = append(s.pd.forwards, s.runBatch(batch))
		s.processBatchResultDisaggPrefill(batch)
	} else if s.pdFullyIdle() {
		s.onIdle()
	}
	s.processDisaggPrefillTransferQueue()
	s.last = batch
	s.pdSpin(batch)
}

// iteratePrefillOverlap is one iteration of event_loop_overlap_disagg_prefill (prefill.py:977-1133@c4af57ff)
// with its polling options off (their environment variables default off): the next batch is formed and
// launched before the result of the last is processed, and at most two forwards are in flight.
func (s *Scheduler) iteratePrefillOverlap(arrivals []Arrival) {
	for _, a := range arrivals {
		s.handleGenerateRequest(a)
	}
	s.recvRequests()
	s.pdMoveBootstrapped()
	var batch *Batch
	if len(s.resultQueue) < 2 {
		batch = s.getNextDisaggPrefillBatchToRun()
		if batch != nil {
			for _, r := range batch.Reqs {
				s.maybeSendCachedPrefixChunk(r)
			}
			s.pd.forwards = append(s.pd.forwards, s.runBatch(batch))
			s.resultQueue = append(s.resultQueue, batch.snapshot())
		}
	}
	if s.last != nil {
		b := s.resultQueue[0]
		s.resultQueue = s.resultQueue[1:]
		s.processBatchResultDisaggPrefill(b)
	} else if batch == nil && s.pdFullyIdle() {
		s.onIdle()
	}
	s.processDisaggPrefillTransferQueue()
	s.last = batch
	s.pdSpin(batch)
}
