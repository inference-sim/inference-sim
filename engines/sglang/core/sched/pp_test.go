// Original to blis-sglang.

package sched

import (
	"slices"
	"testing"
)

func ppScheduler(t *testing.T, microBatch int) *Scheduler {
	t.Helper()
	cfg := baseConfig(t)
	cfg.ChunkedPrefillSize = nil
	cfg.PPSize, cfg.PPMaxMicroBatchSize = 2, microBatch
	s, err := build(cfg, 13)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func launch(t *testing.T, s *Scheduler) *Launched {
	t.Helper()
	l, err := s.Launch()
	if err != nil {
		t.Fatal(err)
	}
	return l
}

// event_loop_pp (scheduler_pp_mixin.py:152-241@c4af57ff): each micro-batch keeps its own running batch,
// a second batch is launched while the first is in flight, and the loop then waits on the next
// micro-batch's result before it forms another. A request decodes in the micro-batch that admitted it.
func TestThePipelineLoopRotatesMicroBatchesAndWaitsOnTheNextResult(t *testing.T) {
	s := ppScheduler(t, 8)
	s.handleGenerateRequest(Arrival{RID: "a", Prompt: []int64{1, 2, 3, 4}, MaxNewTokens: 5})
	l1 := launch(t, s)
	if l1 == nil || !slices.Equal(l1.Forward.RIDs, []string{"a"}) {
		t.Fatalf("micro-batch 0 does not prefill a: %+v", l1)
	}
	s.handleGenerateRequest(Arrival{RID: "b", Prompt: []int64{5, 6, 7, 8}, MaxNewTokens: 5})
	l2 := launch(t, s)
	if l2 == nil || !slices.Equal(l2.Forward.RIDs, []string{"b"}) {
		t.Fatalf("micro-batch 1 does not prefill b while a's prefill is in flight: %+v", l2)
	}
	if !s.PPBlocked() || launch(t, s) != nil {
		t.Fatal("a third batch launched with both micro-batches in flight")
	}
	if _, err := s.Complete(l1, nil); err != nil {
		t.Fatal(err)
	}
	l3 := launch(t, s)
	if l3 == nil || !slices.Equal(l3.Forward.RIDs, []string{"a"}) {
		t.Fatalf("micro-batch 0 does not decode a alone: %+v", l3)
	}
	if !s.PPBlocked() {
		t.Fatal("the loop does not wait on micro-batch 1's result")
	}
	if _, err := s.Complete(l2, nil); err != nil {
		t.Fatal(err)
	}
	l4 := launch(t, s)
	if l4 == nil || !slices.Equal(l4.Forward.RIDs, []string{"b"}) {
		t.Fatalf("micro-batch 1 does not decode b alone: %+v", l4)
	}
}

// A micro-batch admits at most pp_max_micro_batch_size requests (get_num_allocatable_reqs,
// scheduler.py:4504-4525@c4af57ff): two waiting requests with a bound of one go to two micro-batches.
func TestAMicroBatchAdmitsAtMostItsBound(t *testing.T) {
	s := ppScheduler(t, 1)
	s.handleGenerateRequest(Arrival{RID: "a", Prompt: []int64{1, 2, 3, 4}, MaxNewTokens: 5})
	s.handleGenerateRequest(Arrival{RID: "b", Prompt: []int64{5, 6, 7, 8}, MaxNewTokens: 5})
	l1, l2 := launch(t, s), launch(t, s)
	if l1 == nil || l2 == nil || len(l1.Forward.RIDs) != 1 || len(l2.Forward.RIDs) != 1 {
		t.Fatalf("passes %+v, %+v: want one request each", l1, l2)
	}
}
