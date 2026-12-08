package estimate

import (
	"math"
	"testing"

	"pgregory.net/rapid"
)

func lockLoad(c float64) Load {
	return Load{Clients: c, Requests: 10 * c, PromptMean: 1024, OutputMean: 256, TokenBudget: 8192, MaxSeqs: 256,
		AcceptLen: 1, KVTokens: math.Inf(1), PreEngine: 0.01, TokenHost: 4e-5, CompletionHost: 5e-4}
}

// A lone client is in step with itself: lockstep and the steady form agree on what it sees.
func TestLockstepOfOneClientIsTheSteadyAnswer(t *testing.T) {
	a, _ := Solve(lockLoad(1), invPricer, Summary{})
	l := lockLoad(1)
	l.Lockstep = true
	b, _ := Solve(l, invPricer, Summary{})
	for name, p := range map[string][2]float64{"ttft": {a.TTFTMean, b.TTFTMean}, "tpot": {a.TPOTMean, b.TPOTMean}, "duration": {a.Duration, b.Duration}} {
		if math.Abs(p[0]-p[1]) > 0.02*p[0] {
			t.Errorf("%s: steady %g, lockstep %g", name, p[0], p[1])
		}
	}
}

// Clients that finish together wait behind one another's prompts every generation: with several
// clients the time to first token is no shorter than the steady stream's, the decode step is the
// full batch's (no prefill chunk mixed into it), and more clients never lower the throughput or
// shorten a latency (E4 of lane INV, for the lockstep form).
func TestLockstepWavesWaitLongerAndStayMonotone(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		c := float64(rapid.IntRange(2, 15).Draw(t, "clients")) // 16 x 1024 tokens is two budgets: the largest wave the form answers
		steady, _ := Solve(lockLoad(c), invPricer, Summary{})
		l := lockLoad(c)
		l.Lockstep = true
		lock, _ := Solve(l, invPricer, Summary{})
		if lock.TTFTMean < steady.TTFTMean*(1-1e-9) {
			t.Fatalf("C=%g: lockstep TTFT %g below the steady stream's %g", c, lock.TTFTMean, steady.TTFTMean)
		}
		if lock.TPOTMean > steady.TPOTMean*(1+1e-9) {
			t.Fatalf("C=%g: lockstep TPOT %g above the steady mix's %g", c, lock.TPOTMean, steady.TPOTMean)
		}
		l2 := lockLoad(c + 1)
		l2.Lockstep = true
		more, _ := Solve(l2, invPricer, Summary{})
		if more.TTFTMean < lock.TTFTMean*(1-1e-9) || more.TPOTMean < lock.TPOTMean*(1-1e-9) {
			t.Fatalf("C=%g -> %g shortened a latency: ttft %g -> %g tpot %g -> %g", c, c+1, lock.TTFTMean, more.TTFTMean, lock.TPOTMean, more.TPOTMean)
		}
		// Little's law on the cycle: the clients are busy at most all the time.
		if occ := l.Requests / lock.Duration * (lock.TTFTMean + lock.State.Decodes*lock.State.Step); occ > c*(1+1e-6) {
			t.Fatalf("C=%g: occupancy %g exceeds the clients", c, occ)
		}
	})
}

// A wave larger than two budgets of prompt tokens is not answered by the single-wave lockstep form: its
// cohorts return in bursts. The cohort form runs such a loop step by step, and its bursts make a request wait
// longer for its first token than the Poisson steady form says.
func TestLockstepIsLimitedToAWaveOfTwoBudgets(t *testing.T) {
	l := lockLoad(64) // 64 x 1024 tokens is eight budgets
	l.Ablate.NoCohort = true
	steady, _ := Solve(l, invPricer, Summary{})
	l.Lockstep = true
	got, _ := Solve(l, invPricer, Summary{})
	if got.TTFTMean != steady.TTFTMean || got.Duration != steady.Duration {
		t.Errorf("a wave of eight budgets was answered as a single wave: ttft %g vs steady %g", got.TTFTMean, steady.TTFTMean)
	}
	l.Ablate.NoCohort = false
	cohort, _ := Solve(l, invPricer, Summary{})
	if cohort.TTFTMean <= steady.TTFTMean {
		t.Errorf("the cohort form's time to first token %g is not above the steady form's %g: its bursts wait", cohort.TTFTMean, steady.TTFTMean)
	}
}

// The completion rate never falls as the KV pool grows through the point where a second request
// fits (E5): the alignment a request pays for joining a running batch grows with the second
// request's share, it does not switch on at two (found by the generated E5 property).
func TestRateIsContinuousInTheRunningBoundAtTwoRequests(t *testing.T) {
	l := Load{Clients: 2, Requests: 2, PromptMean: 16, PromptSD: 4.8, OutputMean: 20, OutputSD: 6, TokenBudget: 512, MaxSeqs: 2, AcceptLen: 1}
	prev := 0.0
	for i := 0; i <= 200; i++ {
		l.KVTokens = (1 + float64(i)/200) * (l.PromptMean + l.OutputMean)
		r, err := Solve(l, invPricer, Summary{})
		if err != nil {
			t.Fatal(err)
		}
		if rate := r.State.Lambda; rate < prev*(1-1e-9) {
			t.Fatalf("KV pool %.2f requests: the rate fell %g -> %g", l.KVTokens/(l.PromptMean+l.OutputMean), prev, rate)
		} else {
			prev = rate
		}
	}
}

// An engine that does not carry decoding requests in a step with prompt tokens (SGLang without mixed
// chunking) costs a request's decode steps the prefill steps in between, which a step that carries
// both does not: the time per token is no shorter, and the budget the engine states is what the form
// chunks prompts by.
func TestEngineStatedBudgetAndNonMixingSteps(t *testing.T) {
	l := Load{Clients: 32, Requests: 320, PromptMean: 4096, PromptSD: 500, OutputMean: 256, OutputSD: 40, TokenBudget: 8192, MaxSeqs: 256,
		AcceptLen: 1, KVTokens: math.Inf(1), PreEngine: 0.01}
	mixed, _ := Solve(l, invPricer, Summary{})
	l.NoMix = true
	apart, _ := Solve(l, invPricer, Summary{})
	if apart.TPOTMean < mixed.TPOTMean*(1-1e-9) {
		t.Errorf("a prefill step of its own shortened the time per token: %g against %g", apart.TPOTMean, mixed.TPOTMean)
	}
	l.NoMix = false
	big, _ := Solve(l, invPricer, Summary{})
	l.Budget = func(m float64) float64 { return 512 } // the engine states a small chunk
	small, _ := Solve(l, invPricer, Summary{})
	if small.State.Passes <= big.State.Passes {
		t.Errorf("a 512-token chunk takes %g passes per prompt, the 8192 budget %g", small.State.Passes, big.State.Passes)
	}
	l.Budget = func(m float64) float64 { return l.TokenBudget - m }
	same, _ := Solve(l, invPricer, Summary{})
	if math.Abs(same.TPOTMean/big.TPOTMean-1) > 0.02 {
		t.Errorf("a stated budget of B - m is the formula's: tpot %g against %g", same.TPOTMean, big.TPOTMean)
	}
}

// A static batch is one wave however large: its clients never re-enter, so the lockstep answer holds
// beyond two budgets of prompt tokens, where a closed loop of the same size does not.
func TestLockstepHoldsForAStaticBatchOfAnySize(t *testing.T) {
	l := lockLoad(64) // eight budgets of prompt tokens
	l.Lockstep = true
	l.Requests = 64
	if !l.lockstepHolds() {
		t.Fatal("a single wave of 64 clients is answered by the lockstep form")
	}
	l.Requests = 640
	if l.lockstepHolds() {
		t.Fatal("ten generations of 64 clients are not (cohorts of a step return in bursts)")
	}
}

// An engine that does not carry decoding requests in a prefill step stops the decode of the requests
// already prefilled while the later prompts prefill. Request j loses the later prompts' prefill steps,
// so the time per output token of a static batch is higher than a mixing engine's, by the lost time
// over the output tokens: it falls as the output grows, it is nil for one client (no later prompt),
// and the first request pays more than the last.
func TestNonMixingEngineLosesTheLaterPrefillStepsInEachDecode(t *testing.T) {
	batch := func(c, out float64, noMix bool) Result {
		l := Load{Clients: c, Requests: c, PromptMean: 4096, OutputMean: out, TokenBudget: 8192, MaxSeqs: 256, AcceptLen: 1,
			KVTokens: math.Inf(1), PreEngine: 0.01, Lockstep: true, NoMix: noMix}
		r, err := Solve(l, invPricer, Summary{})
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	mixed, apart := batch(16, 512, false), batch(16, 512, true)
	if !(apart.TPOTMean > mixed.TPOTMean*1.01) {
		t.Fatalf("a non-mixing engine's TPOT %g is not above the mixing engine's %g", apart.TPOTMean, mixed.TPOTMean)
	}
	longer := batch(16, 1024, true)
	extra, extraLong := apart.TPOTMean-mixed.TPOTMean, longer.TPOTMean-batch(16, 1024, false).TPOTMean
	if math.Abs(extraLong/extra-0.5*511.0/1023.0*2) > 0.02 { // the lost time over (O - 1) tokens
		t.Errorf("the extra time per token should fall as 1/(O-1): %g at 512, %g at 1024", extra, extraLong)
	}
	if one := batch(1, 512, true); math.Abs(one.TPOTMean-batch(1, 512, false).TPOTMean) > 1e-12 {
		t.Errorf("a single client has no later prompt to lose time to")
	}
	if apart.TPOTP90 <= apart.TPOTMean {
		t.Errorf("the first requests pay the most: p90 %g should exceed the mean %g", apart.TPOTP90, apart.TPOTMean)
	}
}

// A static batch (every client sends once) is one wave, and with fewer than 100 clients the 99th
// percentile of its time to first token is the last client's: the batch's maximum, the figure a
// batch benchmark reports as its time to first token.
func TestAStaticBatchStatesItsMaximumTimeToFirstToken(t *testing.T) {
	l := baseLoad()
	l.Clients, l.Requests, l.PromptMean, l.OutputMean, l.Lockstep = 16, 16, 2048, 128, true
	r, err := Solve(l, linearPricer{0.004, 2e-5, 1e-6}, Summary{Running: 16, Given: true})
	if err != nil {
		t.Fatal(err)
	}
	// Of 16 requests the 95th and the 99th percentile both fall on the last one: the maximum.
	if r.TTFTP99 != r.TTFTP95 || r.TTFTP99 <= r.TTFTP90 || r.TTFTP90 < r.TTFTMean {
		t.Errorf("the batch's p99 %.6g, p95 %.6g, p90 %.6g, mean %.6g: want p99 = p95 (the last client's time) above the p90", r.TTFTP99, r.TTFTP95, r.TTFTP90, r.TTFTMean)
	}
}
