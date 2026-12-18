// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/managers/scheduler_pp_mixin.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package sched

import (
	"fmt"
	"slices"
)

// PPRefusal is the open issue the pipeline-parallel forms the port does not model cite (X28).
const PPRefusal = "inference-sim/inference-sim#2358"

// Pipeline parallelism: the scheduler of the first pipeline stage (the one that forms batches; the
// later stages replay its decisions, so one scheduler decides for all) runs event_loop_pp
// (scheduler_pp_mixin.py:152-241@c4af57ff). The loops of a prefill or decode node
// (event_loop_pp_disagg_prefill, _decode) are refused.
//
// The loop visits pp_loop_size = pp_size + pp_async_batch_depth micro-batches in turn
// (init_pp_loop_state, :640-646). Each has a running batch (running_mbs) and a last batch
// (last_mbs) of its own; the waiting queue, the radix tree, the allocator, the request pool and the
// chunked request (chunked_req) are one. An iteration for micro-batch mb_id
//
//	forms the next batch of mb_id from its own running and last batch (get_next_batch_to_run),
//	launches it (the stages' forwards queue behind each other on their own devices),
//	and then, if the micro-batch after it has a batch whose result is not yet processed, waits for
//	that result and processes it (_pp_commit_send_output_work_and_preprocess_output_tensors, a
//	blocking receive of the last stage's output, :1659-1764; process_batch_result and
//	last_mbs[next_mb_id] = mbs[next_mb_id], :228-240).
//
// With pp_async_batch_depth 0 (the only depth the port models) that wait is the whole coupling
// between micro-batches: the batch of micro-batch m is processed before the iteration of m is
// entered again, and the result of micro-batch m+1 is awaited right after m has launched. So at most
// pp_size batches are in flight, each of a different micro-batch, and results are processed in
// launch order. A decode request stays in the running batch of the micro-batch that merged it, so
// a micro-batch runs at most pp_max_micro_batch_size requests (get_num_allocatable_reqs,
// scheduler.py:4500-4520).
//
// The simulator drives the loop through Launch and Complete: Launch runs iterations until one
// launches a batch, the loop waits on a result, or every micro-batch has been visited without work;
// Complete is the processing of the oldest batch's result. An iteration that finds the next
// micro-batch's batch in flight stops there, and the next Launch is refused until that batch has
// completed: the loop is blocked in its receive, as SGLang's is.

// ppState is the loop's micro-batch state (init_pp_loop_state).
type ppState struct {
	// ptr is the micro-batch the next iteration visits.
	ptr int
	// running and last are running_mbs and last_mbs.
	running, last []*Batch
	// flight is mbs: the batch launched for each micro-batch whose result is not yet processed.
	flight []*Batch
	// cur is the micro-batch an iteration is in the middle of, whose running and last batch are then
	// the scheduler's own fields (s.running, s.last); -1 between iterations.
	cur int
}

// size is pp_loop_size.
func (p *ppState) size() int { return len(p.running) }

// blocked reports that the loop waits for a result: the iteration that last ran has launched and the
// next micro-batch's batch is still in flight.
func (p *ppState) blocked() bool { return p.flight[p.ptr] != nil }

func newPPState(cfg Config) *ppState {
	n := cfg.PPSize + cfg.PPAsyncBatchDepth
	p := &ppState{running: make([]*Batch, n), last: make([]*Batch, n), flight: make([]*Batch, n), cur: -1}
	for i := range p.running {
		p.running[i] = &Batch{}
	}
	return p
}

// validatePP refuses the pipeline-parallel forms the port does not model, and the ones SGLang
// itself refuses (check_pipeline_parallel_compat, validation_hook.py:221-285@c4af57ff), by name.
func validatePP(cfg Config) error {
	if cfg.PPSize <= 1 {
		if cfg.PPAsyncBatchDepth != 0 {
			return fmt.Errorf("sched: pp_async_batch_depth %d needs pp_size above 1", cfg.PPAsyncBatchDepth)
		}
		return nil
	}
	switch {
	case cfg.EnableOverlap:
		// check_pipeline_parallel_compat (:223-225).
		return fmt.Errorf("sched: Pipeline parallelism is not compatible with overlap schedule")
	case cfg.SchedulerRecvInterval > 1:
		// check_pipeline_parallel_compat (:276-279).
		return fmt.Errorf("sched: --scheduler-recv-interval > 1 is not supported with pipeline parallelism; use --scheduler-recv-interval 1")
	case cfg.PPAsyncBatchDepth != 0:
		return refusedAt("pp_async_batch_depth above 0 (the loop buffers the last stage's outputs, which Complete's in-order processing does not express)", PPRefusal)
	case cfg.DisaggregationMode == "decode" || cfg.DisaggregationMode == "prefill":
		return refusedAt("pipeline parallelism on a "+cfg.DisaggregationMode+" node (event_loop_pp_disagg_"+cfg.DisaggregationMode+")", PPRefusal)
	case cfg.Mamba != nil:
		return refusedAt("pipeline parallelism on a hybrid model's recurrent-state pools (the stages' state pools are sized apart and agreed on the smallest, kv_cache_configurator.py:3646-3721@c4af57ff)", PPRefusal)
	case cfg.PPMaxMicroBatchSize < 1:
		return fmt.Errorf("sched: pp_max_micro_batch_size must be a positive integer, got %d", cfg.PPMaxMicroBatchSize)
	}
	return nil
}

// PPBlocked reports that a pipeline-parallel loop waits on a result: it launches nothing until the
// oldest batch in flight has completed. False without pipeline parallelism.
func (s *Scheduler) PPBlocked() bool { return s.pp != nil && s.pp.blocked() }

// ppIdle is is_fully_idle with pipeline parallelism (:5115, 6289): every micro-batch's running batch
// and last batch is empty and no result is outstanding.
func (s *Scheduler) ppIdle() bool {
	for i := range s.pp.running {
		running, last := s.pp.running[i], s.pp.last[i]
		if i == s.pp.cur {
			running, last = s.running, s.last
		}
		if !running.IsEmpty() || s.pp.flight[i] != nil || (last != nil && !last.IsEmpty()) {
			return false
		}
	}
	return s.chunkedReq == nil && len(s.waiting) == 0
}

// ppRunning is the requests every micro-batch's running batch holds.
func (s *Scheduler) ppRunning() []*Req {
	var out []*Req
	for i, b := range s.pp.running {
		if i == s.pp.cur {
			b = s.running
		}
		out = append(out, b.Reqs...)
	}
	return out
}

// ppIterate runs iterations of the loop until one launches a batch (returned), or the loop waits on
// a result, or every micro-batch has been visited with nothing to run. iteration is one micro-batch's
// scheduling step: it reads s.running and s.last as that micro-batch's and returns the batch to run.
func (s *Scheduler) ppIterate(iteration func() *Batch) (batch *Batch, mb int) {
	p := s.pp
	for visited := 0; visited < p.size(); visited++ {
		if p.blocked() {
			return nil, 0
		}
		mb = p.ptr
		s.running, s.last = p.running[mb], p.last[mb]
		p.cur = mb
		batch = iteration()
		p.cur = -1
		p.running[mb] = s.running
		// Whatever the iteration did, the next one visits the next micro-batch.
		p.ptr = (mb + 1) % p.size()
		s.step++
		if batch != nil {
			p.flight[mb] = batch
			return batch, mb
		}
	}
	return nil, 0
}

// ppComplete is the processing of the result of the batch launched for micro-batch mb: it is that
// micro-batch's last batch from now on, and the loop is free to visit it again.
func (s *Scheduler) ppComplete(b *Batch, mb int) {
	s.processBatchResult(b)
	s.pp.last[mb] = b
	s.pp.flight[mb] = nil
}

// ppFinish ends the request wherever the loop holds it.
func (s *Scheduler) ppFinish(end func(*Req)) {
	for i := range s.pp.running {
		for _, r := range s.pp.running[i].Reqs {
			end(r)
		}
		if l := s.pp.last[i]; l != nil {
			for _, r := range l.Reqs {
				end(r)
			}
		}
		if f := s.pp.flight[i]; f != nil {
			for _, r := range slices.Clone(f.Reqs) {
				end(r)
			}
		}
	}
}
