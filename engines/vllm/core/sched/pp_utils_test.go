package sched

import "testing"

func ppScheduler(t *testing.T, pp, minTokens int, caching bool) *Scheduler {
	t.Helper()
	s, err := New(Config{MaxNumSeqs: 4, MaxNumBatchedTokens: 64, BlockSize: 4, NumBlocks: 80,
		MaxModelLen: 256, EnableChunkedPrefill: true, Policy: FCFS, ReserveFullSequence: true,
		EnablePrefixCaching: caching, MaxConcurrentBatches: pp, PipelineParallelSize: pp,
		PPMicrobatchMinTokens: minTokens, SkipIdleSteps: pp > 1})
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func promptOf(n int, base int64) []int64 {
	p := make([]int64, n)
	for i := range p {
		p[i] = base + int64(i)
	}
	return p
}

// With PP, PPMicrobatchCap (vllm/v1/core/sched/pp_utils.py:38-68@3b3ffc97) caps a step's budget at
// the uncached prefill backlog / pp_size, at least pp_microbatch_min_tokens, plus the running
// decodes, so a light prefill load is chunked to fill every stage. Without PP, or with the floor
// 0, the whole budget is the step's.
func TestPPMicrobatchesAreSizedFromThePrefillBacklog(t *testing.T) {
	for _, c := range []struct {
		name          string
		pp, min, want int
	}{
		{"pp2: ceil(40/2) above the floor", 2, 8, 20},
		{"pp2: the floor", 2, 32, 32},
		{"pp4: ceil(40/4)", 4, 1, 10},
		{"pp2: the cap off", 2, 0, 40},
		{"no pp", 1, 8, 40},
	} {
		t.Run(c.name, func(t *testing.T) {
			s := ppScheduler(t, c.pp, c.min, false)
			if err := s.Add(&Request{ID: "a", Prompt: promptOf(40, 100), MaxTokens: 4, EOS: eosToken}); err != nil {
				t.Fatal(err)
			}
			if got := s.Schedule().Scheduled["a"]; got != c.want {
				t.Fatalf("scheduled %d tokens, want %d", got, c.want)
			}
		})
	}
}

// The backlog counts a waiting request's tokens that are not prefix-cached
// (WaitingPrefillEstimator.num_prefill_tokens, prefill_utils.py:23-31@3b3ffc97): a second request
// whose first 32 tokens are cached adds only its 8 uncached ones.
func TestThePrefillBacklogSkipsCachedTokens(t *testing.T) {
	s := ppScheduler(t, 2, 1, true)
	shared := promptOf(40, 100)
	if err := s.Add(&Request{ID: "a", Prompt: shared, MaxTokens: 1, EOS: eosToken}); err != nil {
		t.Fatal(err)
	}
	for i := 0; s.Request("a") != nil; i++ {
		if i > 10 {
			t.Fatal("a did not finish")
		}
		out := s.Schedule()
		toks := map[string][]int64{}
		if r := s.Request("a"); r != nil && !r.IsPrefillChunk {
			toks["a"] = []int64{7}
		}
		s.UpdateWith(out, toks, TransferOutcome{})
	}
	// a's 40 prompt tokens are cached (10 blocks); b shares them and adds 4.
	b := append(append([]int64{}, shared...), 900, 901, 902, 903)
	if err := s.Add(&Request{ID: "b", Prompt: b, MaxTokens: 4, EOS: eosToken}); err != nil {
		t.Fatal(err)
	}
	if got, want := s.numPrefillTokens(s.Request("b")), 44-40; got != want {
		t.Fatalf("b's estimated prefill: %d tokens, want %d", got, want)
	}
}

// With PP and no DP an empty step no request needs is the idle step: should_schedule is false
// until a request is added or a step's output is applied (scheduler.py:1934-1940, 2541-2545,
// 3367, 3657-3658@3b3ffc97; 249e652909).
func TestAnIdleEmptyStepHoldsTheNextSchedule(t *testing.T) {
	s := ppScheduler(t, 2, 0, false)
	if err := s.Add(&Request{ID: "a", Prompt: promptOf(8, 100), MaxTokens: 4, EOS: eosToken}); err != nil {
		t.Fatal(err)
	}
	first := s.Schedule()
	if !s.ShouldSchedule() {
		t.Fatal("a step with tokens set the idle step")
	}
	empty := s.Schedule() // a's prefill is in flight: nothing to schedule
	if len(empty.Scheduled) != 0 {
		t.Fatalf("second step scheduled %v", empty.Scheduled)
	}
	if s.ShouldSchedule() {
		t.Fatal("an idle empty step does not hold the next schedule")
	}
	s.UpdateWith(first, map[string][]int64{"a": {7}}, TransferOutcome{})
	if !s.ShouldSchedule() {
		t.Fatal("a step with tokens returning does not release the idle step")
	}
	s.Schedule()
	if !s.ShouldSchedule() {
		t.Fatal("a decode set the idle step")
	}
	if e := s.Schedule(); len(e.Scheduled) != 0 || s.ShouldSchedule() {
		t.Fatalf("second empty step: %v, should schedule %v", e.Scheduled, s.ShouldSchedule())
	}
	if err := s.Add(&Request{ID: "b", Prompt: promptOf(8, 300), MaxTokens: 4, EOS: eosToken}); err != nil {
		t.Fatal(err)
	}
	if !s.ShouldSchedule() {
		t.Fatal("add_request does not release the idle step")
	}
	// Without PP no step is idle.
	q := ppScheduler(t, 1, 0, false)
	if err := q.Add(&Request{ID: "a", Prompt: promptOf(8, 100), MaxTokens: 4, EOS: eosToken}); err != nil {
		t.Fatal(err)
	}
	q.Schedule()
	q.Schedule()
	if !q.ShouldSchedule() {
		t.Fatal("without PP an empty step held the next schedule")
	}
}
