package estimate

import (
	"math"
	"sort"
)

// The cohort form answers a closed loop of identical requests (the same prompt and output length,
// no spread: Load.Lockstep) that the single-wave form does not hold (the prompts of the clients
// exceed two token budgets, so they are prefilled over many steps and the cohorts overlap). With
// identical requests the loop is deterministic, so the form runs it at the grain of a step: the
// engine's token budget is spent on the decoding requests first, then on the prompts in arrival
// order (a prompt that does not fit takes the budget that is left and continues the next step), the
// step is priced by the shared pricer at its shape, the decoding requests advance by the tokens a
// step emits, and a request that has decoded its output is sent again by its client after the
// host's completion work and the path to the engine. It is the engine's own schedule with no
// request object, no KV state and no event queue (the load has no preemption and no KV bound:
// Lockstep says so), and the Poisson steady state's arrival process is replaced by the cohorts'
// own bursts. Time to first token, time per token and the run's duration are read off the
// trajectory, request by request.

type cohortRequest struct {
	send   float64 // when its client sent it
	arrive float64 // at the engine
	prior  float64 // prompt tokens already prefilled
	first  float64 // when its first token is seen (set after the step after its prefill)
	done   float64 // when its last token is out
	g      float64 // decode steps taken
	out    bool    // the client's deadline passed first: the request ended at it, and states no time
}

// cohort returns the trajectory's result, or false when the load or the run is one it does not hold.
func (l Load) cohort(p Pricer, st State) (Result, bool) {
	n := int(math.Round(l.Requests))
	c := int(math.Round(l.Clients))
	if n < 1 || c < 1 || l.PromptMean < 1 || l.OutputMean < 1 {
		return Result{}, false
	}
	steps := math.Ceil(math.Max((l.OutputMean-1)/l.AcceptLen, 0) - 1e-9) // decode steps a request takes after its prefill
	R := math.Max(st.Cap, 1)                                             // the requests the engine runs at once
	budgetAt := func(m float64) float64 { return l.budget(m) }
	lag := l.hostLag() > 0 && !l.NoMix

	reqs := make([]*cohortRequest, 0, n)
	var waiting []*cohortRequest // arrived or to arrive, in arrival order
	var running []*cohortRequest // admitted: prefilling then decoding
	newReq := func(send, at float64) {
		r := &cohortRequest{send: send, arrive: at}
		reqs = append(reqs, r)
		waiting = append(waiting, r)
	}
	// The host's admission queue: AdmissionServers servers, each request holding one for AdmissionService, first
	// come first served; a request sent at s is ready for it after the path to the engine and reaches the engine
	// when its service is done. Clients that send together queue behind one another.
	var free []float64
	admit := func(send float64) float64 {
		ready := send + l.PreEngine
		if l.AdmissionServers == 0 || l.AdmissionService == 0 {
			return ready
		}
		if free == nil {
			free = make([]float64, l.AdmissionServers)
		}
		k := 0
		for i := range free {
			if free[i] < free[k] {
				k = i
			}
		}
		free[k] = math.Max(free[k], ready) + l.AdmissionService
		return free[k]
	}
	sent := 0
	for j := 1; j <= c && sent < n; j++ {
		newReq(0, admit(0))
		sent++
	}
	sort.SliceStable(waiting, func(i, j int) bool { return waiting[i].arrive < waiting[j].arrive })

	lastStart, lastEnd := -1.0, -1.0
	var pending []*cohortRequest // prefilled in the last step, first token not yet seen
	t, finished := 0.0, 0
	doneAt := 0.0
	var sumDec, sumStep, decOnly, decOnlySteps float64
	var stepsRun int
	var peakRun, sumRun float64
	for finished < n {
		if stepsRun > CohortStepCap {
			return Result{}, false
		}
		// Idle: jump to the next arrival.
		if len(running) == 0 && (len(waiting) == 0 || waiting[0].arrive > t) {
			if len(waiting) == 0 {
				return Result{}, false
			}
			t = waiting[0].arrive
		}
		// A request whose client deadline has passed ends at it: it leaves the queue or the running set, states no time, and its
		// client sends again (the engine driver's timeout event). A load with no deadline never reaches this.
		if l.Timeout > 0 {
			var resend []float64
			expire := func(rs []*cohortRequest) []*cohortRequest {
				var kept []*cohortRequest
				for _, r := range rs {
					if r.send+l.Timeout <= t {
						r.out = true
						finished++
						if sent < n {
							resend = append(resend, r.send+l.Timeout)
							sent++
						}
						continue
					}
					kept = append(kept, r)
				}
				return kept
			}
			waiting, running = expire(waiting), expire(running)
			for _, s := range resend {
				newReq(s, admit(s))
			}
			sort.SliceStable(waiting, func(i, j int) bool { return waiting[i].arrive < waiting[j].arrive })
			if finished >= n {
				break
			}
		}
		// An engine that forms the step after the one under way while it runs (two batches in flight, the engine's
		// own answer) takes a request that arrives during a step into the step after next.
		admitBy := t
		if l.InFlight >= 2 && lastEnd == t {
			admitBy = lastStart
		}
		var decoding, prefilling []*cohortRequest
		for _, r := range running {
			if r.prior >= l.PromptMean {
				decoding = append(decoding, r)
			} else {
				prefilling = append(prefilling, r)
			}
		}
		m := float64(len(decoding))
		var shape StepShape
		left := budgetAt(m)
		var chunks []struct {
			r   *cohortRequest
			tok float64
		}
		take := func(r *cohortRequest) {
			tok := math.Min(l.PromptMean-r.prior, left)
			if l.MaxChunk >= 1 {
				tok = math.Min(tok, l.MaxChunk)
			}
			if tok < 1e-9 {
				return
			}
			chunks = append(chunks, struct {
				r   *cohortRequest
				tok float64
			}{r, tok})
			shape.NPre++
			shape.PreTokens += tok
			shape.PreCtxSum += float64(tok * (l.Cached + r.prior + tok/2))
			left -= tok
		}
		for _, r := range prefilling {
			take(r)
		}
		for len(waiting) > 0 && waiting[0].arrive <= admitBy && float64(len(running)) < R && left >= 1 {
			r := waiting[0]
			if !l.ChunksPrompts && l.PromptMean > left {
				break // the engine leaves a prompt that does not fit whole for a step that holds it
			}
			waiting = waiting[1:]
			running = append(running, r)
			take(r)
		}
		// An engine that does not carry decoding requests in a step with prompt tokens runs the prompts alone
		// when it has any to run, and the decoding requests otherwise.
		if !l.NoMix || shape.NPre == 0 {
			shape.NDec, shape.DecTokens = m, m*(1+l.DraftTokens)
			for _, r := range decoding {
				shape.CtxDecSum += l.PromptMean + l.Cached + 1 + float64(r.g*l.AcceptLen)
			}
		}
		if shape.NDec == 0 && shape.NPre == 0 {
			return Result{}, false
		}
		dt := p.Seconds(shape)
		if !(dt > 0) {
			return Result{}, false
		}
		end := t + dt
		lastStart, lastEnd = t, end
		stepsRun++
		peakRun = math.Max(peakRun, float64(len(running)))
		sumRun += float64(len(running))
		if shape.NDec > 0 {
			sumDec += m
		}
		if shape.NPre == 0 && shape.NDec > 0 {
			decOnly += dt
			decOnlySteps++
		}
		sumStep += dt
		// The first tokens of the requests prefilled in the step before are seen when this step ends,
		// when anything else runs in it (one step of host lag); alone they are seen at the end of their own.
		for _, r := range pending {
			r.first = end + l.TokenHost
		}
		pending = pending[:0]
		for _, ch := range chunks {
			ch.r.prior += ch.tok
			if ch.r.prior >= l.PromptMean-1e-9 {
				ch.r.prior = l.PromptMean
				if lag && (len(running) > 1 || len(waiting) > 0) {
					pending = append(pending, ch.r)
				} else {
					ch.r.first = end + l.TokenHost
				}
			}
		}
		// Decoding requests advance; those with their output out finish and their clients send again.
		if shape.NDec > 0 { // a prefill-only step of an engine that does not mix leaves the decoding requests where they were
			for _, r := range decoding {
				r.g++
			}
		}
		var still []*cohortRequest
		for _, r := range running {
			if r.prior >= l.PromptMean && r.g >= steps {
				r.done = end + l.TokenHost // its last token is seen after the host's work on it, as its first is
				if r.done > doneAt {
					doneAt = r.done
				}
				finished++
				if sent < n {
					newReq(r.done+l.CompletionHost, admit(r.done+l.CompletionHost))
					sent++
				}
				continue
			}
			still = append(still, r)
		}
		running = still
		sort.SliceStable(waiting, func(i, j int) bool { return waiting[i].arrive < waiting[j].arrive })
		t = end
	}
	for _, r := range pending {
		if !r.out {
			r.first = doneAt + l.TokenHost
		}
	}
	// Read the trajectory.
	ttft := make([]sample, 0, n)
	tpot := make([]sample, 0, n)
	var ttftSum, tpotSum float64
	served := 0
	for _, r := range reqs {
		if !r.out {
			served++
		}
	}
	if served == 0 {
		return Result{}, false
	}
	w := 1 / float64(served)
	for _, r := range reqs {
		if r.out {
			continue
		}
		tt := r.first - r.send
		ttft = append(ttft, sample{tt, w})
		ttftSum += float64(tt * w)
		per := 0.0
		if l.OutputMean > 1 {
			per = (r.done - r.first) / (l.OutputMean - 1)
		}
		tpot = append(tpot, sample{per, w})
		tpotSum += float64(per * w)
	}
	res := Result{State: st, Cohort: true, Steps: stepsRun, RunningPeak: peakRun, RequestSteps: sumRun}
	if served < n {
		res.Served = served
	}
	if decOnlySteps > 0 {
		res.DecodeStep = decOnly / decOnlySteps
	}
	res.TTFTMean, res.TTFTP90, res.TTFTP95, res.TTFTP99, res.TTFTMax = ttftSum, quantile(ttft, 0.9), quantile(ttft, 0.95), quantile(ttft, 0.99), quantile(ttft, 1)
	res.TPOTMean = tpotSum
	res.TPOTP90 = quantile(tpot, 0.9)
	res.Duration = doneAt + l.CompletionHost
	res.Throughput = float64(served) * (l.PromptMean + l.OutputMean) / res.Duration
	if stepsRun > 0 {
		res.State.Step = sumStep / float64(stepsRun)
		res.State.M = sumDec / float64(stepsRun)
	}
	res.State.Lambda = l.Requests / res.Duration
	return res, true
}
