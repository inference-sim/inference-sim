// Original to this repository: the trajectory form of blis estimate (design §8.12).

package estimate

import (
	"github.com/inference-sim/inference-sim/sim/fpmath"
	"math"
	"sort"
)

// The trajectory form answers an open loop too short to reach its steady state: N requests that
// arrive over a span comparable to their time in the system, so the run fills, peaks and drains
// and never holds the steady form's batch. It runs the loop at the grain of a step, as the cohort
// form runs a closed loop of identical requests, with each request's own arrival and lengths: the
// arrivals are evenly spaced over the span the arrival side states (the steady form's spread does
// not enter a run this short in the mean), and the lengths are the laws' equally likely lengths,
// assigned so that every pair of prompt and output lengths is met equally often. A step spends the
// engine's token budget on the decoding requests first, then on the prompts in arrival order, and is
// priced by the shared pricer at its shape. The running set is bounded by the engine's request
// bound and its KV pool, a prompt admitted while the pool holds it beside the running requests' tokens. Time to first token, time per output token
// and the window are read off the trajectory.

type trajRequest struct {
	send, arrive    float64
	prompt, cached  float64
	out, steps      float64 // output tokens; decode steps after the prefill
	length          int     // index of its prompt length in the arrival side's law
	prior, first, g float64
	done            float64
}

// TrajectoryLengths are an open loop's equally likely output lengths beside the arrival side's prompt lengths.
type TrajectoryLengths struct{ Outputs []float64 }

// SolveOpenTrajectory answers an open loop of n requests step by step (the trajectory form), with the cap of st, the
// steady solution of the same load. It returns, beside the Result, each prompt length's mean time to first token, in
// the order the arrival side states them, and false when the load is one it does not hold.
func SolveOpenTrajectory(l Load, o Open, tl TrajectoryLengths, p Pricer, st State, n int) (Result, []float64, bool) {
	if n < 1 || !(o.Rate > 0) || l.OutputMean < 1 {
		return Result{}, nil, false
	}
	prompts := o.Prompts
	if len(prompts) == 0 {
		prompts = []float64{l.PromptMean}
	}
	outs := tl.Outputs
	if len(outs) == 0 {
		outs = []float64{l.OutputMean}
	}
	// The running set is bounded as the engine bounds it: its request bound, and a prompt is admitted while the KV pool
	// holds the tokens of every running request (prompt, cached prefix and the tokens decoded so far) and its own.
	R := math.Max(l.MaxSeqs, 1)
	if o.MaxRunning > 0 {
		R = math.Min(R, o.MaxRunning)
	}
	gap := 0.0
	if n > 1 {
		gap = o.Span / float64(n-1)
	}
	if !(gap > 0) {
		gap = 1 / o.Rate
	}
	// The host's admission queue, as the cohort form runs it, with each length's own path and service.
	var free []float64
	admit := func(send float64, k int) float64 {
		ready := send + l.PreEngine
		service := l.AdmissionService
		if k < len(o.Host) {
			ready += o.Host[k].Delay
			service = o.Host[k].Service
		}
		servers := l.AdmissionServers
		if servers == 0 || service == 0 {
			return ready
		}
		if free == nil {
			free = make([]float64, servers)
		}
		j := 0
		for i := range free {
			if free[i] < free[j] {
				j = i
			}
		}
		free[j] = math.Max(free[j], ready) + service
		return free[j]
	}
	// The gaps between arrivals: the exponential law's quantiles in a low-discrepancy order (van der Corput) for a
	// Poisson source (spread one), scaled to the span; evenly spaced for a source without spread.
	sends := make([]float64, n)
	if o.ArrivalSCV > 0 && n > 2 {
		gaps := make([]float64, n-1)
		sum := 0.0
		for i := range gaps {
			u := radicalInverse(i+1, 2)
			gaps[i] = -fpmath.Log(1 - u)
			sum += gaps[i]
		}
		span := gap * float64(n-1)
		for i := 1; i < n; i++ {
			sends[i] = sends[i-1] + gaps[i-1]*span/sum
		}
	} else {
		for i := range sends {
			sends[i] = float64(i) * gap
		}
	}
	reqs := make([]*trajRequest, n)
	np, no := len(prompts), len(outs)
	for i := 0; i < n; i++ {
		k := min(int(radicalInverse(i+1, 2)*float64(np)), np-1)
		out := math.Max(outs[min(int(radicalInverse(i+1, 3)*float64(no)), no-1)], 1)
		r := &trajRequest{send: sends[i], prompt: math.Max(prompts[k], 1), out: out, length: k,
			steps: math.Ceil(math.Max((out-1)/l.AcceptLen, 0) - 1e-9)}
		if k < len(o.Cached) {
			r.cached = o.Cached[k]
		} else {
			r.cached = l.Cached
		}
		r.arrive = admit(r.send, k)
		reqs[i] = r
	}
	waiting := append([]*trajRequest(nil), reqs...)
	sort.SliceStable(waiting, func(i, j int) bool { return waiting[i].arrive < waiting[j].arrive })
	arrived := make([]float64, len(waiting)) // the arrivals in order, to count the requests the engine holds at a step
	for i, r := range waiting {
		arrived[i] = r.arrive
	}
	// A first token is seen at the end of the step that samples it, after the host's work on it: unlike the cohort form's
	// closed loop, the step after a prompt's last chunk here is often another prompt's long chunk, and run's requests do not
	// wait for it (vLLM gpt-oss-120b H100, multidoc at 4 requests/s: a late request's 0.44 s holds its two chunks, about
	// 0.25 s, and its scheduling delay, not a third chunk step of 0.19 s). A request that arrives during a step joins the
	// next one.
	var running []*trajRequest
	t, finished, doneAt := 0.0, 0, 0.0
	var sumDec, sumRun, sumStep, decOnly, decOnlySteps float64
	steps := 0
	peakRun, peakHeld, seen := 0.0, 0.0, 0
	for finished < n {
		if steps > CohortStepCap {
			return Result{}, nil, false
		}
		if len(running) == 0 && (len(waiting) == 0 || waiting[0].arrive > t) {
			if len(waiting) == 0 {
				return Result{}, nil, false
			}
			t = waiting[0].arrive
		}
		admitBy := t
		for seen < len(arrived) && arrived[seen] <= admitBy {
			seen++
		}
		peakHeld = math.Max(peakHeld, float64(seen-finished))
		var decoding, prefilling []*trajRequest
		for _, r := range running {
			if r.prior >= r.prompt {
				decoding = append(decoding, r)
			} else {
				prefilling = append(prefilling, r)
			}
		}
		m := float64(len(decoding))
		var shape StepShape
		left := l.budget(m)
		type chunk struct {
			r   *trajRequest
			tok float64
		}
		var chunks []chunk
		take := func(r *trajRequest) {
			tok := math.Min(r.prompt-r.prior, left)
			if l.MaxChunk >= 1 {
				tok = math.Min(tok, l.MaxChunk)
			}
			if tok < 1e-9 {
				return
			}
			chunks = append(chunks, chunk{r, tok})
			shape.NPre++
			shape.PreTokens += tok
			shape.PreCtxSum += float64(tok * (r.cached + r.prior + tok/2))
			left -= tok
		}
		for _, r := range prefilling {
			take(r)
		}
		held := 0.0
		if l.KVTokens > 0 {
			for _, r := range running {
				held += r.prompt + r.cached + float64(r.g*l.AcceptLen)
			}
		}
		for len(waiting) > 0 && waiting[0].arrive <= admitBy && float64(len(running)) < R && left >= 1 {
			r := waiting[0]
			if !l.ChunksPrompts && r.prompt > left {
				break
			}
			if l.KVTokens > 0 && held+r.prompt+r.cached > l.KVTokens && len(running) > 0 {
				break
			}
			held += r.prompt + r.cached
			waiting = waiting[1:]
			running = append(running, r)
			take(r)
		}
		if !l.NoMix || shape.NPre == 0 {
			shape.NDec, shape.DecTokens = m, m*(1+l.DraftTokens)
			for _, r := range decoding {
				shape.CtxDecSum += r.prompt + r.cached + 1 + float64(r.g*l.AcceptLen)
			}
		}
		if shape.NDec == 0 && shape.NPre == 0 {
			// Nothing admitted this instant (a prompt waits for a budget that holds it whole): move to the next arrival.
			if len(waiting) > 0 && waiting[0].arrive > t {
				t = waiting[0].arrive
				continue
			}
			return Result{}, nil, false
		}
		dt := p.Seconds(shape)
		if !(dt > 0) {
			return Result{}, nil, false
		}
		end := t + dt
		steps++
		sumRun += float64(len(running))
		peakRun = math.Max(peakRun, float64(len(running)))
		if shape.NDec > 0 {
			sumDec += m
		}
		if shape.NPre == 0 && shape.NDec > 0 {
			decOnly += dt
			decOnlySteps++
		}
		sumStep += dt
		for _, ch := range chunks {
			ch.r.prior += ch.tok
			if ch.r.prior >= ch.r.prompt-1e-9 {
				ch.r.prior = ch.r.prompt
				ch.r.first = end + l.TokenHost
			}
		}
		if shape.NDec > 0 {
			for _, r := range decoding {
				r.g++
			}
		}
		still := running[:0:0]
		for _, r := range running {
			if r.prior >= r.prompt && r.g >= r.steps {
				r.done = end + l.TokenHost
				doneAt = math.Max(doneAt, r.done)
				finished++
				continue
			}
			still = append(still, r)
		}
		running = still
		t = end
	}
	w := 1 / float64(n)
	ttft := make([]sample, 0, n)
	tpot := make([]sample, 0, n)
	byLen, cnt := make([]float64, np), make([]float64, np)
	var ttftSum, tpotSum, tokens float64
	for _, r := range reqs {
		tt := r.first - r.send
		ttft = append(ttft, sample{tt, w})
		ttftSum += float64(tt * w)
		byLen[r.length] += tt
		cnt[r.length]++
		per := 0.0
		if r.out > 1 {
			per = (r.done - r.first) / (r.out - 1)
		}
		tpot = append(tpot, sample{per, w})
		tpotSum += float64(per * w)
		tokens += r.prompt + r.cached + r.out
	}
	for k := range byLen {
		if cnt[k] > 0 {
			byLen[k] /= cnt[k]
		}
	}
	res := Result{State: st, Steps: steps, Trajectory: true, RunningPeak: peakRun, HeldPeak: peakHeld, RequestSteps: sumRun}
	if decOnlySteps > 0 {
		res.DecodeStep = decOnly / decOnlySteps
	}
	res.TTFTMean, res.TTFTP90, res.TTFTP95, res.TTFTP99, res.TTFTMax = ttftSum, quantile(ttft, 0.9), quantile(ttft, 0.95), quantile(ttft, 0.99), quantile(ttft, 1)
	res.TPOTMean, res.TPOTP90 = tpotSum, quantile(tpot, 0.9)
	res.Duration = doneAt + l.CompletionHost
	res.Throughput = tokens / res.Duration
	if steps > 0 {
		res.State.Step = sumStep / float64(steps)
		res.State.M = sumDec / float64(steps)
		// The running set is the trajectory's own (the requests in service in a step, on average), not the steady solution's:
		// the part that is not decoding is in prefill service.
		res.State.U = math.Max(sumRun/float64(steps)-res.State.M, 0)
	}
	res.State.Lambda = float64(n) / res.Duration
	return res, byLen, true
}

// radicalInverse is the i-th point of the base-b van der Corput sequence in (0, 1): bases 2 and 3 give two orders of
// the equally likely lengths that are spread over the run and independent of each other.
func radicalInverse(i, b int) float64 {
	v, f := 0.0, 1/float64(b)
	for ; i > 0; i /= b {
		v += float64(float64(i%b) * f)
		f /= float64(b)
	}
	return v
}
