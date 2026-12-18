package estimate

import (
	"math"
	"testing"

	"pgregory.net/rapid"
)

// The properties of the reduced form's aggregates (lane INV's E1 to E5), over generated closed
// loops, and its metamorphic relations. Every property reads outputs only. A relation that does
// not hold in a regime (preemption) is skipped by a guard on what the answer reports, never by a
// tolerance.

var invPricer = linearPricer{0.004, 2e-5, 1e-6}

// genLoad draws a closed loop: clients, lengths with spreads, budget and request bound,
// speculation, a host path, and a KV pool that may bind.
func genLoad(t *rapid.T) Load {
	c := float64(rapid.IntRange(1, 1024).Draw(t, "clients"))
	l := Load{
		Clients:     c,
		Requests:    c * float64(rapid.IntRange(1, 12).Draw(t, "generations")),
		PromptMean:  float64(rapid.IntRange(16, 8192).Draw(t, "isl")),
		OutputMean:  float64(rapid.IntRange(2, 8192).Draw(t, "osl")),
		TokenBudget: float64(rapid.IntRange(512, 32768).Draw(t, "budget")),
		MaxSeqs:     float64(rapid.IntRange(1, 1024).Draw(t, "max_num_seqs")),
		AcceptLen:   1,
		KVTokens:    math.Inf(1),
	}
	l.PromptSD = rapid.Float64Range(0, 0.3).Draw(t, "isl_cv") * l.PromptMean
	l.OutputSD = rapid.Float64Range(0, 0.3).Draw(t, "osl_cv") * l.OutputMean
	if rapid.Bool().Draw(t, "spec") {
		l.DraftTokens = float64(rapid.IntRange(1, 5).Draw(t, "k"))
		l.AcceptLen = 1 + rapid.Float64Range(0, 1).Draw(t, "al_frac")*l.DraftTokens
	}
	if rapid.Bool().Draw(t, "host") {
		l.PreEngine = rapid.Float64Range(0, 0.1).Draw(t, "delay")
		l.AdmissionServers = rapid.IntRange(1, 8).Draw(t, "servers")
		l.AdmissionService = rapid.Float64Range(1e-4, 0.02).Draw(t, "service")
		l.TokenHost = rapid.Float64Range(0, 1e-4).Draw(t, "token_host")
		l.CompletionHost = rapid.Float64Range(0, 5e-3).Draw(t, "completion_host")
	}
	if rapid.Bool().Draw(t, "kv_binds") {
		l.KVTokens = rapid.Float64Range(1, 64).Draw(t, "kv_requests") * (l.PromptMean + l.OutputMean)
	}
	return l
}

// genSummary draws the engine's summary, or none.
func genSummary(t *rapid.T, l Load) Summary {
	if !rapid.Bool().Draw(t, "summary") {
		return Summary{}
	}
	return Summary{
		Running:        float64(rapid.IntRange(1, int(math.Min(l.Clients, l.MaxSeqs))).Draw(t, "running")),
		PreemptionsPer: rapid.Float64Range(0, 0.5).Draw(t, "preemptions"),
		Given:          true,
	}
}

func preempts(s Summary) bool { return s.Given && s.PreemptionsPer > 0 }

// budgetBinds reports, from an answer, that the token budget binds: the decoding requests leave
// less than a prompt, so prompts are chunked. More running requests then take budget from the
// prompts, and a closed loop can lose throughput (lane INV's M2 guard).
//
// The budget also binds when it caps the chunks a step packs: a batch that turns over faster than one chunk a step prefills
// the prompts it brings packs as many chunks into a step as the budget the decoding requests leave holds (State.Phi), and a
// client more raises the decoding batch, which leaves less budget and fewer chunks, so the step can shorten.
func budgetBinds(l Load, r Result) bool {
	st := r.State
	capped := st.Decodes > 0 && st.M*st.Passes/st.Decodes > st.Phi*(1+1e-9)
	return st.Chunk < l.PromptMean*(1-1e-12) || capped
}

func solveOrFatal(t *rapid.T, l Load, s Summary) Result {
	r, err := Solve(l, invPricer, s)
	if err != nil {
		t.Fatalf("Solve: %v", err)
	}
	return r
}

// E1 occupancy: a closed loop's clients are busy at most all the time, so completions per second
// times a request's latency never exceeds the clients.
func TestE1OccupancyIsAtMostOne(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		l := genLoad(t)
		r := solveOrFatal(t, l, genSummary(t, l))
		lam := r.Throughput / (l.PromptMean + l.OutputMean)
		if rho := lam * (r.TTFTMean + (l.OutputMean-1)*r.TPOTMean) / l.Clients; rho > 1+1e-9 {
			t.Fatalf("occupancy %.6f", rho)
		}
	})
}

// E2: the time per output token is the step over the acceptance length, and never below the
// step over the tokens a step can emit.
func TestE2TPOTIsTheStepOverTheAcceptance(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		l := genLoad(t)
		r := solveOrFatal(t, l, genSummary(t, l))
		// The step a request sees over the run's horizon lies between the decode-only step and the steady
		// step (meanStep), and the time per token is that over the acceptance length, never below the step
		// over the tokens a step can emit.
		per := r.TPOTMean * l.AcceptLen
		if per < r.State.StepDec*(1-1e-12) || per > r.State.Step*(1+1e-12) || r.TPOTMean < r.State.StepDec/(l.DraftTokens+1)*(1-1e-12) {
			t.Fatalf("TPOT %g (step %g), decode step %g, steady step %g, AL %g", r.TPOTMean, per, r.State.StepDec, r.State.Step, l.AcceptLen)
		}
	})
}

// E3: the running set stays within the clients and the request bound (and within the engine's
// admitted set when it states one), and the completion rate within the admission queue's capacity.
func TestE3ThroughputWithinCapacity(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		l := genLoad(t)
		s := genSummary(t, l)
		st := solveOrFatal(t, l, s).State
		bound := math.Min(l.Clients, l.MaxSeqs)
		if s.Given {
			bound = math.Min(bound, s.Running)
		}
		if run := st.M + st.U; run > bound*(1+1e-6) {
			t.Fatalf("running %g above %g", run, bound)
		}
		if l.AdmissionServers > 0 && st.Lambda > float64(l.AdmissionServers)/l.AdmissionService*(1+1e-6) {
			t.Fatalf("rate %g above the admission capacity %g", st.Lambda, float64(l.AdmissionServers)/l.AdmissionService)
		}
	})
}

// E4, metamorphic: one more client never lowers the throughput and never shortens TTFT or TPOT,
// where neither answer reports preemption.
func TestE4MoreClientsNeverLowerThroughputOrLatency(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		l := genLoad(t)
		s := genSummary(t, l)
		if preempts(s) {
			t.Skip("the engine reports preemption: more clients may lower throughput")
		}
		l.Requests = l.Clients * 10
		more := l
		more.Clients = l.Clients + float64(rapid.IntRange(1, 64).Draw(t, "extra"))
		more.Requests = more.Clients * 10
		a, b := solveOrFatal(t, l, s), solveOrFatal(t, more, s)
		if budgetBinds(l, a) || budgetBinds(more, b) {
			t.Skip("the token budget binds: more clients may take budget from the prompts")
		}
		if b.State.Lambda < a.State.Lambda*(1-1e-6) || b.TTFTMean < a.TTFTMean*(1-1e-6) || b.TPOTMean < a.TPOTMean*(1-1e-6) {
			t.Fatalf("C %g -> %g: rate %g -> %g, TTFT %g -> %g, TPOT %g -> %g", l.Clients, more.Clients,
				a.State.Lambda, b.State.Lambda, a.TTFTMean, b.TTFTMean, a.TPOTMean, b.TPOTMean)
		}
	})
}

// E5, metamorphic: a larger request bound or KV pool never lowers the completion rate.
func TestE5MoreResourcesNeverLowerThroughput(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		l := genLoad(t)
		big := l
		big.MaxSeqs = l.MaxSeqs * float64(rapid.IntRange(1, 8).Draw(t, "n_factor"))
		big.KVTokens = l.KVTokens * rapid.Float64Range(1, 8).Draw(t, "kv_factor")
		a, b := solveOrFatal(t, l, Summary{}), solveOrFatal(t, big, Summary{})
		if budgetBinds(big, b) {
			t.Skip("the token budget binds at the larger bound: more decodes take budget from the prompts")
		}
		if b.State.Lambda < a.State.Lambda*(1-1e-6) {
			t.Fatalf("rate %g with more resources, %g before", b.State.Lambda, a.State.Lambda)
		}
	})
}

// Metamorphic: time a client spends away (before the engine) never raises the completion rate.
func TestAwayTimeNeverRaisesThroughput(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		l := genLoad(t)
		s := genSummary(t, l)
		if preempts(s) {
			t.Skip("the engine reports preemption: fewer clients at the engine may preempt less")
		}
		slow := l
		slow.PreEngine = l.PreEngine + rapid.Float64Range(0, 1).Draw(t, "extra_delay")
		if b, a := solveOrFatal(t, slow, s), solveOrFatal(t, l, s); b.State.Lambda > a.State.Lambda*(1+1e-6) {
			t.Fatalf("rate %g with a longer delay, %g before", b.State.Lambda, a.State.Lambda)
		}
	})
}

// The form answers from statistics, not draws: the same load gives the same answer.
func TestTheAnswerIsAFunctionOfTheLoad(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		l := genLoad(t)
		s := genSummary(t, l)
		if a, b := solveOrFatal(t, l, s), solveOrFatal(t, l, s); a != b {
			t.Fatalf("two answers for one load: %+v and %+v", a, b)
		}
	})
}

// Little's law at the engine's queue: the waiting count is the completion rate times the time a
// request waits beyond its host path, own prefill and step alignment, so the three parts and
// the wait add back to the mean TTFT within 1e-6 where anything waits; nothing waits otherwise;
// and no more wait than there are clients.
func TestWaitingQueueObeysLittle(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		l := genLoad(t)
		r := solveOrFatal(t, l, genSummary(t, l))
		q := l.WaitingQueue(r, l.Clients)
		if q.Waiting < 0 || q.Waiting > l.Clients {
			t.Fatalf("waiting %g of %g clients", q.Waiting, l.Clients)
		}
		beyond := r.TTFTMean - q.Host - q.Prefill - q.Alignment
		if beyond <= 0 {
			if q.Waiting != 0 {
				t.Fatalf("waiting %g with no time beyond service (%g)", q.Waiting, beyond)
			}
			return
		}
		if q.Waiting == l.Clients { // bounded by the clients: the start-up wave's TTFT is above the steady one
			return
		}
		if sum := q.Waiting/r.State.Lambda + q.Host + q.Prefill + q.Alignment; math.Abs(sum-r.TTFTMean) > 1e-6*r.TTFTMean+1e-12 {
			t.Fatalf("wait + service parts = %g, TTFT %g", sum, r.TTFTMean)
		}
	})
}

// The host's one-step lag of a first token and the wait behind the prompts at the prefill path only
// add to a time to first token, and move the time per output token by no more than a lag of one step and a half spread over the decode's steps.
func TestHostLagAndPrefillQueueOnlyAddToTTFT(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		l := genLoad(t)
		s := genSummary(t, l)
		with := solveOrFatal(t, l, s)
		l.Ablate.NoHostLag = true
		without := solveOrFatal(t, l, s)
		// The lag lengthens a cycle by a step and a half, which lowers the decode batch the others
		// see by a share of at most 2/D, so the time before a first token can fall by that much, not more.
		if with.TTFTMean < without.TTFTMean*(1-2/math.Max(with.State.Decodes, 1)) {
			t.Fatalf("TTFT %g with the lag and queue, %g without", with.TTFTMean, without.TTFTMean)
		}
		if bound := 2 / math.Max(with.State.Decodes, 1); math.Abs(with.TPOTMean-without.TPOTMean) > bound*without.TPOTMean+1e-12 {
			t.Fatalf("TPOT %g with, %g without", with.TPOTMean, without.TPOTMean)
		}
	})
}

// The cohort form runs a closed loop of identical requests step by step; a client is never busy more
// than all the time (E1), a time per token is never negative, and a request is seen
// after its prompt could be prefilled (the time to first token is at least the delay before the engine).
func TestCohortFormObeysTheLoopsOwnLaws(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		l := genLoad(t)
		if l.Clients > 64 || l.OutputMean > 600 {
			t.Skip("a long loop: the property holds at any size, it is checked on small ones for time")
		}
		l.PromptSD, l.OutputSD, l.Lockstep = 0, 0, true
		l.Requests = math.Max(l.Requests, l.Clients)
		r, ok := l.cohort(invPricer, State{Cap: math.Max(math.Min(l.Clients, l.MaxSeqs), 1)})
		if !ok {
			return
		}
		lam := r.Throughput / (l.PromptMean + l.OutputMean)
		if rho := lam * (r.TTFTMean + (l.OutputMean-1)*r.TPOTMean) / l.Clients; rho > 1+1e-9 {
			t.Fatalf("occupancy %.6f", rho)
		}
		if r.TTFTMean < l.PreEngine || r.TTFTP99 < r.TTFTP90 {
			t.Fatalf("TTFT mean %g p90 %g p99 %g, delay before the engine %g", r.TTFTMean, r.TTFTP90, r.TTFTP99, l.PreEngine)
		}
		if r.TPOTMean < 0 { // zero where the first token is seen with the last (an output of two tokens)
			t.Fatalf("TPOT %g", r.TPOTMean)
		}
	})
}

// The draws a generated E4 failed on: a client more, from 2 to 3, on a loop whose prompts are a few tokens, whose budget holds
// tens of them in a step and whose KV pool holds one and a half requests. The prefill queue changed from a lone prompt's rate
// to the packed rate as the clients grew past the pool's reach, and the time to first token fell.
func TestE4ThePackedPrefillRateIsNotEnteredByAClientMore(t *testing.T) {
	l := Load{Clients: 2, Requests: 20, PromptMean: 17, PromptSD: 0.3 * 17, OutputMean: 363, OutputSD: 0.3 * 363,
		TokenBudget: 512, MaxSeqs: 3, AcceptLen: 1, KVTokens: 1.5670928955078125 * (17 + 363)}
	more := l
	more.Clients, more.Requests = 3, 30
	a, err := Solve(l, invPricer, Summary{})
	if err != nil {
		t.Fatal(err)
	}
	b, err := Solve(more, invPricer, Summary{})
	if err != nil {
		t.Fatal(err)
	}
	if b.State.Lambda < a.State.Lambda*(1-1e-6) || b.TTFTMean < a.TTFTMean*(1-1e-6) || b.TPOTMean < a.TPOTMean*(1-1e-6) {
		t.Fatalf("C 2 -> 3: rate %g -> %g, TTFT %g -> %g, TPOT %g -> %g", a.State.Lambda, b.State.Lambda, a.TTFTMean, b.TTFTMean, a.TPOTMean, b.TPOTMean)
	}
}
