package estimate

import (
	"errors"
	"math"
	"testing"
)

// constPricer prices every step at s seconds.
type constPricer float64

func (c constPricer) Seconds(StepShape) float64 { return float64(c) }

// linearPricer prices a step as a fixed part plus a part per decoding request and per token.
type linearPricer struct{ fixed, perReq, perTok float64 }

func (p linearPricer) Seconds(s StepShape) float64 {
	return p.fixed + p.perReq*s.NDec + p.perTok*(s.DecTokens+s.PreTokens)
}

func baseLoad() Load {
	return Load{Clients: 1, Requests: 10, PromptMean: 1024, OutputMean: 1024, TokenBudget: 8192, MaxSeqs: 256,
		AcceptLen: 1, KVTokens: math.Inf(1)}
}

// One client and a constant step: the engine serves one request per (prefill steps + decode
// steps) steps, so the completion rate is 1 / ((passes + D) s) exactly.
func TestOneClientCompletesOneRequestPerItsSteps(t *testing.T) {
	l := baseLoad()
	s := 0.01
	r, err := Solve(l, constPricer(s), Summary{})
	if err != nil {
		t.Fatal(err)
	}
	D := l.OutputMean - 1
	want := 1 / ((1 + D) * s) // the prompt fits one chunk
	if got := r.State.Lambda; math.Abs(got-want)/want > 1e-6 {
		t.Fatalf("completion rate %g, want %g", got, want)
	}
	if math.Abs(r.TPOTMean-s) > 1e-12 {
		t.Fatalf("TPOT %g, want the step %g", r.TPOTMean, s)
	}
}

// Conservation: every client is somewhere, before the engine, waiting, prefilling or decoding.
func TestTheClientsAreConserved(t *testing.T) {
	for _, c := range []float64{1, 8, 64, 512} {
		l := baseLoad()
		l.Clients, l.Requests, l.PreEngine, l.MaxSeqs = c, 10*c, 0.05, 128
		r, err := Solve(l, linearPricer{0.004, 2e-5, 1e-6}, Summary{})
		if err != nil {
			t.Fatal(err)
		}
		st := r.State
		if sum := st.M + st.U + st.W + st.Q; math.Abs(sum-c)/c > 1e-6 {
			t.Errorf("C=%g: m+u+w+q = %g", c, sum)
		}
	}
}

// Above the request bound the extra clients wait: the running set stays within the cap.
func TestTheRunningSetStaysWithinTheCap(t *testing.T) {
	l := baseLoad()
	l.Clients, l.Requests, l.MaxSeqs = 512, 5120, 64
	r, err := Solve(l, linearPricer{0.004, 2e-5, 1e-6}, Summary{})
	if err != nil {
		t.Fatal(err)
	}
	if st := r.State; st.M+st.U > 64*(1+1e-6) || st.Q < 512-64-1 {
		t.Fatalf("running %g (cap 64), waiting %g", st.M+st.U, st.Q)
	}
}

// More clients never lower the throughput or the time to first token, and latency grows once
// the request bound binds.
func TestMoreClientsRaiseThroughputAndLatency(t *testing.T) {
	prevTput, prevTTFT := 0.0, 0.0
	for _, c := range []float64{1, 2, 4, 8, 16, 32, 64, 128, 256, 512} {
		l := baseLoad()
		l.Clients, l.Requests, l.MaxSeqs = c, 10*c, 128
		r, err := Solve(l, linearPricer{0.004, 2e-5, 1e-6}, Summary{})
		if err != nil {
			t.Fatal(err)
		}
		if r.Throughput < prevTput*(1-1e-9) || r.TTFTMean < prevTTFT*(1-1e-9) {
			t.Errorf("C=%g: throughput %g (was %g), TTFT %g (was %g)", c, r.Throughput, prevTput, r.TTFTMean, prevTTFT)
		}
		prevTput, prevTTFT = r.Throughput, r.TTFTMean
	}
}

// The engine's summary replaces the form's own cap: a summary that admits fewer requests leaves
// more of them waiting.
func TestTheEngineSummarySetsTheCap(t *testing.T) {
	l := baseLoad()
	l.Clients, l.Requests = 64, 640
	free, _ := Solve(l, linearPricer{0.004, 2e-5, 1e-6}, Summary{})
	held, _ := Solve(l, linearPricer{0.004, 2e-5, 1e-6}, Summary{Running: 16, Given: true})
	if !(held.State.Q > free.State.Q+40) || held.State.M+held.State.U > 16*(1+1e-6) {
		t.Fatalf("summary cap 16: running %g waiting %g; without: waiting %g", held.State.M+held.State.U, held.State.Q, free.State.Q)
	}
}

func TestALoadOutsideTheFormIsRefusedByField(t *testing.T) {
	l := baseLoad()
	l.Requests = 0
	if _, err := Solve(l, constPricer(0.01), Summary{}); err == nil {
		t.Fatal("a load with fewer requests than clients was answered")
	}
}

// The network's solution is the closed network's: one client goes round once per the sum of its
// times; a single queue at a high population serves at its rate; the populations sum to the
// clients.
func TestTheNetworkIsTheClosedNetwork(t *testing.T) {
	one := network{clients: 1, z: 0.5, servers: 1, service: 0.1, prefill: func(int) float64 { return 20 }}.solve()
	if want := 1 / (0.5 + 0.1 + 0.05); math.Abs(one.lambda-want)/want > 1e-12 {
		t.Fatalf("one client: rate %g, want %g", one.lambda, want)
	}
	busy := network{clients: 400, z: 0.01, prefill: func(int) float64 { return 20 }}.solve()
	if math.Abs(busy.lambda-20)/20 > 1e-6 {
		t.Fatalf("saturated queue: rate %g, want 20", busy.lambda)
	}
	nw := network{clients: 37, z: 0.3, servers: 2, service: 0.02, prefill: func(k int) float64 { return 10 * math.Min(float64(k), 4) }}
	r := nw.solve()
	if sum := r.lDelay + r.lAdmit + r.lPrefill; math.Abs(sum-37) > 1e-9 {
		t.Fatalf("populations sum to %g, want 37", sum)
	}
	if math.Abs(r.lDelay-r.lambda*0.3) > 1e-9 {
		t.Fatalf("delay station: %g clients, Little gives %g", r.lDelay, r.lambda*0.3)
	}
}

// A slow admission queue holds the throughput at its own capacity, servers over service time, and
// lengthens the time to first token, while the step it prices stays the engine's.
func TestASlowAdmissionQueueBindsTheThroughput(t *testing.T) {
	l := baseLoad()
	l.Clients, l.Requests, l.OutputMean = 64, 640, 64
	fast, _ := Solve(l, linearPricer{0.004, 2e-5, 1e-6}, Summary{})
	l.AdmissionServers, l.AdmissionService = 1, 0.05
	slow, err := Solve(l, linearPricer{0.004, 2e-5, 1e-6}, Summary{})
	if err != nil {
		t.Fatal(err)
	}
	if lam := slow.State.Lambda; lam > 1/0.05*(1+1e-3) || lam < 0.9/0.05 {
		t.Fatalf("completion rate %g with admission capacity %g", lam, 1/0.05)
	}
	if !(slow.TTFTMean > fast.TTFTMean+0.5) {
		t.Fatalf("TTFT %g with a slow admission queue, %g without", slow.TTFTMean, fast.TTFTMean)
	}
}

// The engine fills the budget the decoding requests leave with the waiting prompts: eight 1k
// prompts in a 16k budget are prefilled faster per prompt than one, so the start-up wave is
// shorter; a budget below one prompt keeps the one-prompt-a-step rate exactly.
func TestTheBudgetPacksWaitingPrompts(t *testing.T) {
	p := linearPricer{0.004, 2e-5, 1e-6}
	l := baseLoad()
	l.PromptMean, l.Clients, l.Requests = 1024, 8, 8
	l.TokenBudget = 16384
	if r1, r8 := l.promptRate(p, 0, 1), l.promptRate(p, 0, 8); !(r8 > r1) {
		t.Fatalf("rate with 8 waiting %g, with 1 %g", r8, r1)
	}
	wide, _ := Solve(l, p, Summary{})
	l.TokenBudget = 1024
	narrow, _ := Solve(l, p, Summary{})
	if !(wide.TTFTMean < narrow.TTFTMean) {
		t.Fatalf("TTFT %g with a 16k budget, %g with 1k", wide.TTFTMean, narrow.TTFTMean)
	}
	l.TokenBudget = 512
	for _, k := range []float64{2, 8, 32} {
		if a, b := l.promptRate(p, 0, k), l.promptRate(p, 0, 1); a != b {
			t.Fatalf("budget below a prompt: rate %g with %g waiting, %g with one", a, k, b)
		}
	}
}

// The tail convolution equals the full one when the queue's rate is constant past a population.
func TestTheTailConvolutionIsTheConvolution(t *testing.T) {
	n := 300
	a := logDelay(n, 0.7)
	q := logQueue(n, func(k int) float64 { return 3 * math.Min(float64(k), 5) })
	full, fast := logConv(a, q), logConvTail(a, q, 5)
	for k := range full {
		if math.Abs(full[k]-fast[k]) > 1e-9*math.Max(1, math.Abs(full[k])) {
			t.Fatalf("k=%d: %g vs %g", k, full[k], fast[k])
		}
	}
}

// Two clients with no time away are always both at the engine, so each joins a running batch: it waits
// half a step for the one under way and its first token is seen a step after the step that computed
// it, so they complete 2 / ((1 + D + 3/2) s) requests a second; without the host's lag, half a step.
func TestAClientJoiningARunningBatchWaitsForTheStepAndSeesItsTokenAStepLater(t *testing.T) {
	for _, c := range []struct {
		name string
		ab   Ablation
		wait float64
	}{{"design", Ablation{}, 1.5}, {"no host lag", Ablation{NoHostLag: true}, 0.5}} {
		l := baseLoad()
		l.Clients, l.Requests, l.Ablate = 2, 20, c.ab
		s := 0.01
		r, err := Solve(l, constPricer(s), Summary{})
		if err != nil {
			t.Fatal(err)
		}
		D := l.OutputMean - 1
		if want := 2 / ((1 + D + c.wait) * s); math.Abs(r.State.Lambda-want)/want > 1e-9 {
			t.Fatalf("%s: rate %g, want %g", c.name, r.State.Lambda, want)
		}
	}
}

// With free running slots the steady requests still share the prefill path, so their times to
// first token spread: the p90 lies above the mean, and the mean is unchanged by the shape.
func TestSteadyTTFTSpreadsWithTheSharedPrefillPath(t *testing.T) {
	l := baseLoad()
	l.Clients, l.Requests, l.PromptMean, l.OutputMean = 64, 6400, 4096, 256
	r, err := Solve(l, linearPricer{0.004, 2e-5, 1e-6}, Summary{})
	if err != nil {
		t.Fatal(err)
	}
	steady := r.State.PrefillTime + l.PreEngine
	if !(r.TTFTP90 > steady*1.01) {
		t.Fatalf("p90 TTFT %g, steady mean %g: no spread", r.TTFTP90, steady)
	}
}

// A running bound below the clients holds: with identical requests and a constant step the engine runs the
// bound's requests and the others wait, so the cohort form's mean decode batch is the bound's (each new
// admission counted once against it), not half of it.
func TestTheCohortFormFillsARunningBoundBelowTheClients(t *testing.T) {
	l := baseLoad()
	l.Clients, l.Requests, l.PromptMean, l.OutputMean, l.Identical = 24, 240, 100, 30, true
	r, err := Solve(l, constPricer(0.01), Summary{Running: 6, Given: true})
	if err != nil {
		t.Fatal(err)
	}
	if !r.Cohort {
		t.Fatalf("identical requests were not answered by the cohort form")
	}
	if r.State.M < 5.4 || r.State.M > 6+1e-9 {
		t.Errorf("mean decode batch %.3f under a running bound of 6 and 24 clients, want 6", r.State.M)
	}
}

// A second client never lowers the completion rate, however long a prompt takes against the rest of a request: the wait
// behind the other clients' prompts is at most those prompts' own service (one other client holds at most one), so it
// never exceeds a cycle of the first. (The generated E4 found a draw where the M/D/1 wait, capped at a utilization
// of 0.95, was several services and the rate fell from 186.5 to 175.7 requests a second.)
func TestAPromptQueueNeverLowersTheRateOfASecondClient(t *testing.T) {
	l := baseLoad()
	l.PromptMean, l.OutputMean, l.TokenBudget, l.Requests = 4096, 2, 512, 32
	rate := func(c float64) float64 {
		l.Clients = c
		r, err := Solve(l, linearPricer{0.0005, 2e-5, 1e-6}, Summary{})
		if err != nil {
			t.Fatal(err)
		}
		return r.Throughput
	}
	if r1, r2 := rate(1), rate(2); r2 < r1*(1-1e-12) {
		t.Errorf("one client completes %.4g tokens/s, two %.4g: the second lowered the rate", r1, r2)
	}
}

// A client's deadline ends a request at it: a loop whose deadline is beyond every request's time is the loop without one, and a deadline
// inside the time of the longest ends those requests (they state no time and do not count as served), while the others keep theirs.
func TestTheCohortFormEndsARequestAtItsClientsDeadline(t *testing.T) {
	l := baseLoad()
	l.Clients, l.Requests, l.PromptMean, l.OutputMean, l.Identical = 8, 64, 1000, 200, true
	p := linearPricer{0.004, 2e-5, 1e-6}
	none, ok := l.cohort(p, State{Cap: 8})
	if !ok {
		t.Fatal("the loop without a deadline is not answered by the cohort form")
	}
	l.Timeout = 3600
	far, _ := l.cohort(p, State{Cap: 8})
	if far.TTFTMean != none.TTFTMean || far.Duration != none.Duration || far.Served != 0 {
		t.Errorf("a deadline of an hour changed the loop: %+v against %+v", far, none)
	}
	l.Timeout = none.Duration / 40 // inside the time of a request that waits for its turn
	tight, ok := l.cohort(p, State{Cap: 8})
	if !ok {
		t.Skip("every request ended at the deadline")
	}
	if tight.Served <= 0 || tight.Served >= int(l.Requests) {
		t.Errorf("a deadline inside a request's time left %d of %g requests served, want some but not all", tight.Served, l.Requests)
	}
}

// An engine that cuts each prompt to a chunk of its own below the step's budget (a data-parallel group's rank
// under chunked prefill) takes more passes for a prompt than the budget alone says: one client's request takes
// the passes of the chunk, as many as the prompt holds chunks.
func TestAPromptCutToAChunkTakesThePassesOfTheChunk(t *testing.T) {
	l := baseLoad()
	l.PromptMean, l.OutputMean, l.TokenBudget = 4096, 2, 16384
	capped := l
	capped.MaxChunk = 1024
	a, err := Solve(l, constPricer(0.01), Summary{})
	if err != nil {
		t.Fatal(err)
	}
	b, err := Solve(capped, constPricer(0.01), Summary{})
	if err != nil {
		t.Fatal(err)
	}
	if got, want := b.TTFTMean/a.TTFTMean, 4.0; math.Abs(got-want)/want > 0.05 {
		t.Fatalf("TTFT with the prompt cut to a quarter chunk is %.2f times the whole prompt's, want about %.0f (%g vs %g)", got, want, b.TTFTMean, a.TTFTMean)
	}
}

// ctxPricer charges a step for the context its prompt tokens attend to.
type ctxPricer struct{ fixed, perCtx float64 }

func (p ctxPricer) Seconds(s StepShape) float64 { return p.fixed + p.perCtx*s.PreCtxSum }

// A prompt that is mostly held in the prefix cache prefills only what is not held, yet its chunk attends to the whole prompt:
// its time to first token is far below the cold prompt's, and above that of a prompt of the same fresh length with no cache.
func TestAPrefixHitShortensThePrefillButNotItsContext(t *testing.T) {
	cold := baseLoad()
	cold.PromptMean, cold.OutputMean, cold.TokenBudget = 4096, 2, 8192
	hit := cold
	hit.PromptMean, hit.Cached = 16, 4080
	bare := cold
	bare.PromptMean = 16
	p := ctxPricer{0.01, 1e-6}
	rc, err := Solve(cold, p, Summary{})
	if err != nil {
		t.Fatal(err)
	}
	rh, err := Solve(hit, p, Summary{})
	if err != nil {
		t.Fatal(err)
	}
	rb, err := Solve(bare, p, Summary{})
	if err != nil {
		t.Fatal(err)
	}
	if !(rh.TTFTMean < 0.7*rc.TTFTMean) {
		t.Errorf("a hit of 4080 of 4096 tokens: TTFT %g, the cold prompt's %g", rh.TTFTMean, rc.TTFTMean)
	}
	if !(rh.TTFTMean > rb.TTFTMean) {
		t.Errorf("the hit chunk attends to the cached context: TTFT %g, a bare 16-token prompt's %g", rh.TTFTMean, rb.TTFTMean)
	}
}

// Clients the host admits one after another leave its stage spaced by its service time and re-enter spaced: after the first wave a
// request meets no queue there, so a run of many generations has a mean time to first token well below the first wave's.
func TestSpacedAdmissionLeavesLaterGenerationsNoQueue(t *testing.T) {
	l := baseLoad()
	l.Clients, l.Requests, l.PromptMean, l.OutputMean, l.TokenBudget = 64, 64*10, 16, 200, 8192
	l.Identical, l.Lockstep, l.Cached = true, true, 8176
	l.AdmissionServers, l.AdmissionService = 1, 0.003
	r, err := Solve(l, constPricer(0.005), Summary{Running: 64, Given: true})
	if err != nil {
		t.Fatal(err)
	}
	firstWaveMean := 0.003 * 64 / 2 // the j-th client leaves the stage after j services
	if !(r.TTFTMean < 0.5*firstWaveMean) {
		t.Errorf("mean TTFT %g over ten generations, the first wave's alone is about %g", r.TTFTMean, firstWaveMean)
	}
}

// A step covers the work it carries: when the decoding batch turns over faster than one chunk a step can prefill the prompts it
// brings, the steps pack several chunks, and the mean step is a decode step plus what the chunks it carries add.
func TestAStepCoversTheChunksItCarries(t *testing.T) {
	l := baseLoad()
	l.Clients, l.Requests, l.PromptMean, l.OutputMean, l.TokenBudget, l.MaxSeqs = 256, 2560, 1024, 128, 8192, 512
	p := linearPricer{0.01, 1e-5, 1e-5}
	r, err := Solve(l, p, Summary{})
	if err != nil {
		t.Fatal(err)
	}
	st := r.State
	chunks := st.Lambda * st.Step * st.Passes // the chunks a step carries on average
	if chunks <= 1.2 {
		t.Fatalf("the loop is meant to need more than one chunk a step, got %g", chunks)
	}
	if need := st.StepDec + chunks*(st.StepMix-st.StepDec); st.Step < need*(1-1e-6) {
		t.Errorf("the mean step %g carries %g chunks but a decode step plus their cost is %g", st.Step, chunks, need)
	}
}

// A prefill path that saturates packs the prompts waiting into its steps, so the wait of a closed loop of many clients that fill
// the engine is a small part of its cycle: the time to first token is far below the time the clients spend decoding.
func TestASaturatedPrefillPathPacksItsWaitingPrompts(t *testing.T) {
	l := baseLoad()
	l.Clients, l.Requests, l.PromptMean, l.OutputMean, l.TokenBudget, l.MaxSeqs = 256, 2560, 1024, 128, 8192, 512
	r, err := Solve(l, linearPricer{0.01, 1e-5, 1e-5}, Summary{})
	if err != nil {
		t.Fatal(err)
	}
	decode := (l.OutputMean - 1) * r.State.Step
	if !(r.TTFTMean < 0.25*decode) {
		t.Errorf("time to first token %g against %g of decoding: the saturated path's wait is charged at one prompt a step", r.TTFTMean, decode)
	}
}

// A step larger than the KV pool is the step of the batch the pool holds: the engine's price is asked for that batch, not
// refused, so a KV-bound loop is answered by the reduced form.
func TestAStepLargerThanThePoolIsPricedAtTheBatchThePoolHolds(t *testing.T) {
	const pool = 100000.0
	ask := func(decoding, ctx, prompts, ptoks, prior int) (float64, error) {
		if float64(decoding*ctx+prompts*(prior+ptoks)) > pool {
			return 0, errors.New("the twin cannot hold the step")
		}
		return 0.01 + 1e-5*float64(decoding), nil
	}
	p := NewEnginePricer(ask)
	p.Pool = pool
	got := p.Seconds(StepShape{NDec: 400, DecTokens: 400, CtxDecSum: 400 * 1000})
	if p.Err() != nil {
		t.Fatalf("a batch of 400 requests of 1000 tokens against a pool of 100000 tokens was refused: %v", p.Err())
	}
	if !(got > 0.01 && got < 0.02) {
		t.Errorf("price %g, want that of the batch the pool holds (about 90 requests)", got)
	}
}

// The pricer asks the engine at decode batches above the mean; a batch above what the engine runs at once is priced as the batch
// it runs, not refused.
func TestADecodeBatchAboveWhatTheEngineRunsIsPricedAtWhatItRuns(t *testing.T) {
	ask := func(decoding, ctx, prompts, ptoks, prior int) (float64, error) {
		if decoding > 128 {
			return 0, errors.New("the engine does not bring that many requests into decode")
		}
		return 0.01 + 1e-5*float64(decoding), nil
	}
	p := NewEnginePricer(ask)
	p.MaxDec = 127.9
	got := p.Seconds(StepShape{NDec: 125.8, DecTokens: 125.8, CtxDecSum: 125.8 * 1000, NPre: 1, PreTokens: 512, PreCtxSum: 512 * 256})
	if p.Err() != nil {
		t.Fatalf("a mean batch of 125.8 requests priced through nodes above the 128 the engine runs was refused: %v", p.Err())
	}
	if !(got > 0.01 && got < 0.0129) {
		t.Errorf("price %g", got)
	}
}

// recordingPricer prices as linearPricer and keeps the most prompts any priced step carries.
type recordingPricer struct {
	linearPricer
	maxPre *float64
}

func (p recordingPricer) Seconds(s StepShape) float64 {
	*p.maxPre = math.Max(*p.maxPre, s.NPre)
	return p.linearPricer.Seconds(s)
}

// The form prices only steps the loop can form: a loop of C clients never has more than C prompts
// waiting, so no step it prices packs more (a step it never runs must not reach the kernel, whose
// reading of an entry outside its fit range is reported in the Result).
func TestTheFormPricesNoStepOfMorePromptsThanItsClients(t *testing.T) {
	for _, c := range []float64{1, 3, 7} {
		l := baseLoad()
		l.Clients, l.Requests, l.PromptMean, l.OutputMean, l.TokenBudget = c, 4*c, 512, 2, 16384
		var most float64
		if _, err := Solve(l, recordingPricer{linearPricer{0.005, 1e-4, 1e-6}, &most}, Summary{}); err != nil {
			t.Fatal(err)
		}
		if most > c {
			t.Fatalf("%g clients: a priced step packs %g prompts", c, most)
		}
	}
}

// emptyRefusingPricer prices as linearPricer and refuses (a huge price) a step with nothing in it, as an engine's
// scheduler forms no such step.
type emptyRefusingPricer struct{ linearPricer }

func (p emptyRefusingPricer) Seconds(s StepShape) float64 {
	if s.NDec < 0.5 && s.NPre < 0.5 { // an engine runs whole requests: a fraction of one rounds to none
		return 1e9
	}
	return p.linearPricer.Seconds(s)
}

// A loop whose requests sample only their first token (a prefill node of a disaggregated pair) never decodes: every
// step it runs is a chunk step, no decode-only step is priced, and a lone client's request takes its prefill.
func TestALoopThatNeverDecodesIsPricedByItsChunkSteps(t *testing.T) {
	pr := emptyRefusingPricer{linearPricer{0.01, 1e-4, 1e-5}}
	for _, c := range []float64{1, 4} {
		l := baseLoad()
		l.Clients, l.Requests, l.OutputMean = c, 20*c, 1
		r, err := Solve(l, pr, Summary{})
		if err != nil {
			t.Fatal(err)
		}
		prefill := pr.Seconds(StepShape{NPre: 1, PreTokens: l.PromptMean, PreCtxSum: l.PromptMean * l.PromptMean / 2})
		if r.TTFTMean < prefill*(1-1e-9) || r.TTFTMean > c*prefill*1.5 || math.IsNaN(r.Duration) || r.Duration > l.Requests*prefill*2 {
			t.Fatalf("%g clients: TTFT %g s, window %g s, for a prefill of %g s", c, r.TTFTMean, r.Duration, prefill)
		}
	}
}

// The decode-only step the queue form states is the pricer's price of a decode step at the decode batch it states, at any number of
// clients. A pricer that depends on the batch (one decode request costs more than none) makes a wrong price show: a 1 percent
// error in the stated step is a 1 percent error against the pricer, the one cost owner.
func TestTheStatedDecodeStepIsThePricersPriceAtTheStatedBatch(t *testing.T) {
	p := linearPricer{0.004, 2e-4, 1e-6}
	for _, c := range []float64{1, 16, 64, 256} {
		l := baseLoad()
		l.Clients, l.Requests, l.PreEngine, l.PromptSD, l.OutputSD = c, 10*c, 0.05, 200, 300 // spread lengths: the queue form answers
		r, err := Solve(l, p, Summary{})
		if err != nil {
			t.Fatal(err)
		}
		m := r.State.M
		want := p.Seconds(StepShape{NDec: m, DecTokens: m * (1 + l.DraftTokens), CtxDecSum: m * (l.PromptMean + l.Cached + l.OutputMean/2)})
		if got := r.DecodeStep; math.Abs(got/want-1) > 1e-6 {
			t.Errorf("%g clients: the decode step is %g s, the pricer's price at the stated batch %.3f is %g s", c, got, m, want)
		}
	}
}

// cliffPricer prices a step by the prompt tokens it carries: a prefill chunk costs low up to a tile and high past it (a kernel's
// tile boundary), and the decoding requests add a fixed 2 ms.
type cliffPricer struct{ low, high, tile float64 }

func (p cliffPricer) Seconds(s StepShape) float64 {
	v := 0.0
	if s.NDec > 0 {
		v = 0.002
	}
	switch {
	case s.NPre == 0:
	case s.PreTokens > p.tile:
		v += p.high
	default:
		v += p.low
	}
	return v
}

// A prompt law straddling a price cliff costs the mean of its prices, not the price of its mean: lengths 300 and 700 average
// 500, below a tile of 512, so the price at the mean is the cheap one, and half the prompts pay the dear one.
func TestSolvePricesThePromptLawNotItsMean(t *testing.T) {
	l := Load{Clients: 1, Requests: 50, PromptMean: 500, PromptSD: 200, OutputMean: 2, TokenBudget: 8192, MaxSeqs: 256,
		AcceptLen: 1, KVTokens: math.Inf(1)}
	p := cliffPricer{low: 0.010, high: 0.100, tile: 512}
	atMean, err := Solve(l, p, Summary{})
	if err != nil {
		t.Fatal(err)
	}
	l.PromptLaw = []float64{300, 700}
	overLaw, err := Solve(l, p, Summary{})
	if err != nil {
		t.Fatal(err)
	}
	if want := 0.055; math.Abs(overLaw.TTFTMean-want) > 0.15*want {
		t.Errorf("time to first token over the law is %.1f ms, want about the mean of the prices, %.0f ms", 1e3*overLaw.TTFTMean, 1e3*want)
	}
	if atMean.TTFTMean > 0.5*overLaw.TTFTMean {
		t.Errorf("at the mean prompt the time to first token is %.1f ms, not far below the law's %.1f ms: the test's price has no cliff at the mean", 1e3*atMean.TTFTMean, 1e3*overLaw.TTFTMean)
	}
	// Lengths that do not vary are the mean: the law changes nothing.
	l.PromptLaw = []float64{500, 500}
	same, err := Solve(l, p, Summary{})
	if err != nil {
		t.Fatal(err)
	}
	if same.TTFTMean != atMean.TTFTMean {
		t.Errorf("a law of one length answers %v, the mean alone %v", same.TTFTMean, atMean.TTFTMean)
	}
}
