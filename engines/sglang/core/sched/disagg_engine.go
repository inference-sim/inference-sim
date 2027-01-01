// Original to blis-sglang.

package sched

import (
	"errors"
	"fmt"
	"slices"
)

// The engine's view of a P/D node's loop. StepPrefill and StepDecode run one iteration of SGLang's
// loop whole, for the replay. An engine driven by a simulator splits an iteration where the
// simulator does, as Launch and Complete split the colocated loop: LaunchPD is the part up to the
// forward pass, CompletePD the part that processes its result. The queues are polled in the same
// places (prefill.py:868-908, decode.py:4063-4106@c4af57ff); what is new is only that the part
// after the forward pass runs when the pass has ended.

// PDStep is what LaunchPD did: the pass it launched (nil when the node ran none) and the requests
// that finished, or whose first token went out, while it formed the batch.
type PDStep struct {
	// Launched is the forward pass, nil when no batch formed.
	Launched *Launched
	// Finished are the requests that finished in the launch: a request rejected at the door, one
	// whose peer failed, a decode request whose single token from the prefill node ended it, and on
	// a prefill node with no pass, the requests whose transfer completed.
	Finished []FinishedReq
	// Prebuilt are the decode requests whose KV landed in this launch: the node sends their first
	// token, which the prefill node computed, as it admits them to the running batch
	// (process_batch_result_prebuilt, batch_result_processor.py:190-210@c4af57ff).
	Prebuilt []string
}

// pdMaxIdleIterations bounds the loop iterations one LaunchPD runs while it makes progress and no
// batch forms; reaching it is a bug, not a load.
const pdMaxIdleIterations = 1 << 20

// trackPD records a live request of a P/D node by id.
func (s *Scheduler) trackPD(r *Req) {
	if s.pdByRID == nil {
		s.pdByRID = map[string]*Req{}
	}
	s.pdByRID[r.RID()] = r
}

// pdSignature is what one loop iteration can change without running a pass: the lengths of the
// lists a request moves between and what its moves allocate. An iteration that leaves it as it was
// found nothing more to do, and the next one would find the same.
func (s *Scheduler) pdSignature() [7]int {
	sig := [7]int{len(s.waiting) + len(s.recvPending)<<20, s.pd.meta.AvailableSize(), s.alloc.AvailableSize(), s.running.Size(), len(s.pdFinished)}
	if p := s.pd.pf; p != nil {
		sig[5], sig[6] = p.bootstrap.Len(), p.transfer.Len()
		return sig
	}
	d := s.pd.dc
	sig[5], sig[6] = d.prealloc.Len(), d.transfer.Len()
	return sig
}

// LaunchPD runs the part of one iteration of a P/D node's loop up to the forward pass. A node that
// forms no batch has nothing to wait for, so it runs the iterations the loop would spin through
// while its queues change (a metadata row freed lets a blocked request go on) until they stop
// changing; a node that forms one launches it and returns. A feature the port refuses is returned
// as an error wrapping ErrRefused.
func (s *Scheduler) LaunchPD() (out PDStep, err error) {
	if s.pd == nil {
		return out, errors.New("sched: LaunchPD on a node that is not a P/D node")
	}
	defer s.recoverRefusal(&err)
	s.pd.record = false
	s.finishedThisStep = nil
	s.pdFinished = nil
	for i := 0; ; i++ {
		before := s.pdSignature()
		s.pd.now = s.step
		s.pd.be.SetNow(s.step)
		out.Launched = s.launchPDOnce()
		s.step++
		if out.Launched != nil {
			break
		}
		if s.pdSignature() == before {
			break
		}
		if i >= pdMaxIdleIterations {
			return out, fmt.Errorf("sched: a %s node's queues changed in %d idle iterations in a row", s.pd.mode, i)
		}
	}
	out.Finished, s.pdFinished = s.pdFinished, nil
	if d := s.pd.dc; d != nil {
		out.Prebuilt, d.prebuilt = d.prebuilt, nil
	}
	return out, nil
}

// launchPDOnce is one iteration up to the forward pass.
func (s *Scheduler) launchPDOnce() (l *Launched) {
	var batch *Batch
	s.recvRequests()
	if p := s.pd.pf; p != nil {
		s.pdMoveBootstrapped()
		batch = s.getNextDisaggPrefillBatchToRun()
		if batch != nil {
			for _, r := range batch.Reqs {
				s.maybeSendCachedPrefixChunk(r)
			}
		} else {
			if s.pdFullyIdle() {
				s.onIdle()
			}
			s.processDisaggPrefillTransferQueue()
		}
	} else {
		d := s.pd.dc
		if n := s.cfg.PD.DecodePollingInterval; n > 1 && len(s.running.Reqs) == 0 && len(s.waiting) == 0 {
			// A node with no batch spins through its loop much faster than events arrive, so the
			// iteration that polls comes at once (a named limitation: the idle iteration's own
			// time is not modelled).
			d.pollingCount = n - 1
		}
		s.processDecodeQueue()
		batch = s.getNextDisaggDecodeBatchToRun()
		if batch == nil && s.pdFullyIdle() {
			s.onIdle()
		}
	}
	if batch != nil {
		l = &Launched{Forward: s.runBatch(batch), batch: batch, reqs: slices.Clone(batch.Reqs)}
		if s.cfg.EnableOverlap {
			s.resultQueue = append(s.resultQueue, batch.snapshot())
		}
	}
	s.last = batch
	s.pdSpin(batch)
	return l
}

// CompletePD is the rest of the iteration LaunchPD launched a pass in, once the pass has ended: a
// prefill node takes each finished prefill's first token, sends its last KV segment and polls its
// sending queue; a decode node processes the pass's tokens. The completion's Finished lists every
// request that finished in it. For a decode node Emitted counts the first token of each request
// the launch admitted (step.Prebuilt) with the pass's tokens, and FirstTokens names them.
func (s *Scheduler) CompletePD(step PDStep, accepted map[string]int) (c Completion, err error) {
	if s.pd == nil || step.Launched == nil {
		return c, errors.New("sched: CompletePD needs the pass LaunchPD launched")
	}
	defer s.recoverRefusal(&err)
	// A decode node's verify pass commits the drafts the target accepted, as Complete's does.
	s.accepted = accepted
	defer func() { s.accepted = nil }()
	s.pd.record = false
	s.pd.now = s.step
	s.pd.be.SetNow(s.step)
	s.finishedThisStep = nil
	s.pdFinished = nil
	b := step.Launched.batch
	if s.cfg.EnableOverlap {
		// The overlap loop processes the oldest launched result (pop_and_process).
		if len(s.resultQueue) == 0 {
			return c, errors.New("sched: no launched pass to complete")
		}
		b = s.resultQueue[0]
		s.resultQueue = s.resultQueue[1:]
	}
	c.Emitted = map[string]int{}
	if s.pd.pf != nil {
		s.processBatchResultDisaggPrefill(b)
		s.processDisaggPrefillTransferQueue()
	} else {
		before := map[*Req]int{}
		for _, r := range b.Reqs {
			before[r] = len(r.C.OutputIDs)
		}
		s.processBatchResult(b)
		for _, r := range b.Reqs {
			if d := len(r.C.OutputIDs) - before[r]; d > 0 {
				c.Emitted[r.RID()] += d
			}
		}
		// The first token of a request the launch admitted is the prefill node's, sent when the
		// node merged it into the running batch; the pass after it sampled the next.
		for _, rid := range step.Prebuilt {
			if inBatch(b, rid) {
				c.Emitted[rid]++
				c.FirstTokens = append(c.FirstTokens, rid)
			}
		}
	}
	c.Finished, s.pdFinished = s.pdFinished, nil
	return c, nil
}

// inBatch reports whether the batch holds the request: a request whose one token from the prefill
// node ended it left the batch before the pass.
func inBatch(b *Batch, rid string) bool {
	return slices.ContainsFunc(b.Reqs, func(r *Req) bool { return r.RID() == rid })
}

// FinishPD ends a request of a P/D node that the engine did not decide (a client abort, or a
// deadline). A request still in a queue has its sender or receiver aborted: the node's next poll
// reads Failed and takes the failure path SGLang takes for a peer that went away
// (handle_bootstrap_failure, handle_inflight_transfer_failure, prefill.py:1564-1625@c4af57ff;
// the failure branches of decode.py:1447-1503, 3648-3873), and the request is reported finished
// then; FinishPD returns false. A prefill in progress stops launching chunks and releases its
// KV once the last outstanding pass returns. A decode request past its transfer leaves the
// waiting queue or the running batch at once and frees what it holds. FinishPD returns true
// when the caller can forget the request immediately, including an unknown or finished ID.
func (s *Scheduler) FinishPD(id string) bool {
	for i, r := range s.recvPending {
		if r.RID() == id {
			s.recvPending = slices.Delete(s.recvPending, i, i+1)
			return true
		}
	}
	r := s.pdByRID[id]
	if r == nil {
		return true
	}
	if s.pd.pf != nil {
		r.pd.sender.Abort()
		if r.pd.where == whereNone {
			// A request in a batch is no longer polled by any prefill queue.
			prepareAbort(r)
			if s.chunkedReq == r {
				s.chunkedReq = nil
			}
			if r.pd.prefillPasses == 0 {
				s.retireAbortedPrefill(r)
				delete(s.pdByRID, id)
				return true
			}
		}
		return false
	}
	if dr := r.pd.dec; dr != nil && dr.receiver != nil {
		dr.receiver.Abort()
		return false
	}
	delete(s.pdByRID, id)
	for i, w := range s.waiting {
		if w == r {
			s.waiting = slices.Delete(s.waiting, i, i+1)
			r.FinishedReason = "abort"
			r.C.Finished = true
			s.releaseKVCache(r, false)
			return true
		}
	}
	s.Finish(id)
	return true
}

// PDQueued is the requests a P/D node holds in its own queues, ahead of the waiting queue: those
// bootstrapping or sending on a prefill node, those preallocating or receiving on a decode node.
func (s *Scheduler) PDQueued() int {
	if s.pd == nil {
		return 0
	}
	if p := s.pd.pf; p != nil {
		return p.bootstrap.Len() + p.transfer.Len()
	}
	return s.pd.dc.prealloc.Len() + s.pd.dc.transfer.Len()
}
