// Package estimate holds the estimate evaluator of `blis estimate` (design §8.12): a reduced,
// queueing form of one pool under a closed loop of clients, whose service is the steps the
// cost model prices. It answers the aggregates of a run without simulating each request.
//
// The form is a fluid balance at the mean decode batch m. The engine supplies the exact parts
// (its scheduler's admitted running set and its preemptions, SIM-30) and the shared kernel
// supplies the prices of the steps at the mean state (VAL-17 way (a)); the form adds only
// queueing identities: Little's law, conservation of the clients and a smoothed cap.
package estimate

import (
	"errors"
	"math"
	"sort"
)

// StepShape is a step at the mean state: nDec decoding requests carrying decTokens tokens with a
// total context ctxDecSum, and nPre prefilling requests carrying preTokens tokens with a total
// prior context preCtxSum. The counts are means, so they may be fractional.
type StepShape struct {
	NDec, DecTokens, CtxDecSum float64
	NPre, PreTokens, PreCtxSum float64
}

// Pricer prices a step at the mean state, in seconds. The evaluator's pricer is the pool's
// kernel; it is smooth in the counts (see KernelPricer).
type Pricer interface {
	Seconds(s StepShape) float64
}

// Load is one pool under a closed loop, as the reduced form sees it. Lengths are in tokens and
// times in seconds.
type Load struct {
	Clients              float64 // C, the closed loop's concurrency
	Requests             float64 // requests the frame counts, at least Clients
	PromptMean, PromptSD float64
	OutputMean, OutputSD float64
	TokenBudget          float64 // B, the scheduler's token budget per step
	MaxSeqs              float64 // N, the scheduler's bound on running requests
	DraftTokens          float64 // K, speculative tokens per decode step (0 without speculation)
	AcceptLen            float64 // AL, tokens emitted per decode step (1 without speculation)
	KVTokens             float64 // the KV pool in tokens; +Inf when it never binds
	PreEngine            float64 // h, a request's uncontended time from send to the engine (gateway, host delay)
	// The host's admission queue (plan.Host.Admission): AdmissionServers servers, each request
	// holding one for AdmissionService (tokenizing and rendering it), first come first served.
	// Zero servers means no queue.
	AdmissionServers int
	AdmissionService float64
	TokenHost        float64 // the host's work per emitted token, after the step that emits it
	CompletionHost   float64 // the host's work at a request's completion, before the client sees it
	// Lockstep says the clients stay in step: every request has the same lengths (no spread), every
	// client is at the engine (the running set holds them all) and nothing is preempted, so the
	// clients finish in the same step and send the next request together. The caller states it
	// from the workload's own law and the engine's summary, which are exact. Each generation is
	// then the start-up wave, and the decode batch is the whole of the clients for the decode steps.
	Lockstep bool
}

// Summary is the engine's summary of how it schedules this load (SIM-30): the admitted running
// set and the recompute preemptions per completed request, from its own scheduler on a short
// closed loop. A zero Summary means none was given, and the form caps the running set by the
// token budget, the request bound and the KV pool.
type Summary struct {
	Running        float64 // admitted running requests, decoding and prefilling
	PreemptionsPer float64 // preemptions per completed request
	Given          bool
}

// State is the solution: the network's populations and the step it was priced at.
type State struct {
	M      float64 // mean decode batch
	U      float64 // mean prompts in prefill service
	W      float64 // mean clients before the engine: the delay part and the admission queue
	A      float64 // mean wait in the admission queue
	Q      float64 // mean prompts waiting for the prefill path, the running set's bound included
	Lambda float64 // completions per second
	// PrefillTime is a prompt's mean time at the prefill path, waiting and prefilling.
	PrefillTime float64
	StepDec     float64 // decode-only step time
	StepMix     float64 // chunk-carrying step time
	Step        float64 // mean step time a decoding request sees
	Chunk       float64 // mean prefill chunk
	Passes      float64 // prefill steps per prompt
	Decodes     float64 // decode steps per request
	Cap         float64 // the running set's bound: request bound, budget, KV pool, the engine's set
	Kappa       float64 // recompute factor applied to the step
}

// Result is the reduced form's answer.
type Result struct {
	State      State
	TTFTMean   float64
	TTFTP90    float64
	TPOTMean   float64
	Throughput float64 // tokens (prompt and output) per second over the run
	Duration   float64
}

// Validate refuses a load the form cannot answer, naming the field.
func (l Load) Validate() error {
	switch {
	case !(l.Clients >= 1):
		return errors.New("estimate: clients must be at least 1")
	case !(l.Requests >= l.Clients):
		return errors.New("estimate: requests must be at least the clients")
	case !(l.PromptMean >= 1) || !(l.OutputMean >= 1):
		return errors.New("estimate: prompt and output lengths must be at least one token")
	case !(l.TokenBudget >= 1) || !(l.MaxSeqs >= 1):
		return errors.New("estimate: the token budget and the request bound must be at least 1")
	case !(l.AcceptLen >= 1) || l.DraftTokens < 0:
		return errors.New("estimate: acceptance length must be at least 1 and draft tokens non-negative")
	case !(l.KVTokens > 0) || l.PreEngine < 0 || l.PromptSD < 0 || l.OutputSD < 0 ||
		l.AdmissionServers < 0 || l.AdmissionService < 0 || l.TokenHost < 0 || l.CompletionHost < 0:
		return errors.New("estimate: the KV pool must be positive, and delays and spreads non-negative")
	}
	return nil
}

// chunk is the mean prefill chunk at decode batch m: the budget the decoding requests leave,
// at most the prompt, and the prefill steps a prompt takes.
func (l Load) chunk(m float64) (size, passes float64) {
	left := math.Max(l.TokenBudget-m*(1+l.DraftTokens), 1)
	// A prompt longer than the budget left takes that many steps, counted in the mean as a
	// fraction: the balance stays continuous in m as the budget left shrinks.
	c := math.Min(left, l.PromptMean)
	return c, l.PromptMean / c
}

// times prices the decode-only and the chunk-carrying step at decode batch m.
func (l Load) times(p Pricer, m float64) (dec, mix, c, passes float64) {
	ctx := l.PromptMean + l.OutputMean/2
	c, passes = l.chunk(m)
	d := StepShape{NDec: m, DecTokens: m * (1 + l.DraftTokens), CtxDecSum: m * ctx}
	dec = p.Seconds(d)
	d.NPre, d.PreTokens, d.PreCtxSum = 1, c, c*(l.PromptMean/2)
	mix = p.Seconds(d)
	return dec, mix, c, passes
}

// runningBound is the most requests the engine runs at once, decoding and prefilling: its
// request bound, its token budget and its KV pool, or the admitted set its summary states.
func (l Load) runningBound(s Summary) float64 {
	if s.Given && s.Running > 0 {
		return math.Min(s.Running, l.Clients)
	}
	return math.Min(math.Min(l.MaxSeqs, l.TokenBudget), l.KVTokens/(l.PromptMean+l.OutputMean/2))
}

func (l Load) admissionService() float64 {
	if l.AdmissionServers == 0 {
		return 0
	}
	return l.AdmissionService
}

// at solves the network at decode batch m (which sets the step and the prefill rates) and returns
// the state and the decode batch the network implies, m' = lambda x D x step.
func (l Load) at(p Pricer, s Summary, m, kappa float64) (State, float64) {
	dec, mix, c, passes := l.times(p, m)
	D := math.Max((l.OutputMean-1)/l.AcceptLen, 1e-9)
	phi := math.Min(1, m*passes/D) // share of steps that carry a chunk
	ts := ((1-phi)*dec + phi*mix) * (1 + kappa)
	bound := math.Max(l.runningBound(s), 1)
	var rates [packCap + 1]float64
	for k := 1; k <= packCap; k++ {
		rates[k] = l.promptRate(p, m, float64(k))
	}
	// The engine station holds the requests the engine has, waiting, prefilling and decoding. With
	// k there it runs min(k, bound) of them; each takes its prefill (packed with the others
	// waiting, promptRate) and its D decode steps, so it completes min(k, bound) requests per such
	// time. One request alone takes exactly its prefill and its decode steps.
	//
	// A request that joins a running batch waits for the step under way to end, half a step on
	// average; a request that runs alone, or enters when the one before it leaves, does not.
	prefillOf := func(run float64) float64 {
		// The station counts the requests the engine runs, not the prompts among them waiting to be
		// prefilled; in steady state a closed loop's prompts arrive one at a time, so a prompt is
		// prefilled at the one-prompt rate (packing waiting prompts is the start-up wave's, wave).
		p := 1 / rates[1]
		// The alignment is none for one request and half a step from two, and between them it grows
		// with the second request's share, so the form stays continuous in the running bound.
		p += 0.5 * ts * math.Min(math.Max(run-1, 0), 1)
		return p
	}
	runOf := func(k int) float64 { return math.Min(float64(k), bound) }
	engineRate := func(k int) float64 { run := runOf(k); return run / (D*ts + prefillOf(run)) }
	nw := network{
		clients: int(math.Round(l.Clients)),
		z:       l.PreEngine + l.TokenHost + l.CompletionHost,
		servers: l.AdmissionServers, service: l.AdmissionService,
		prefill: engineRate,
	}
	r := nw.solve()
	mm := r.lambda * D * ts
	// The running requests split between their prefill (with its alignment) and their decode in
	// proportion to the two times, at each population of the engine.
	served := r.engineMean(func(k int) float64 { run := runOf(k); p := prefillOf(run); return run * p / (D*ts + p) })
	atEngine := r.lPrefill / math.Max(r.lambda, 1e-300)
	st := State{M: mm, U: served, W: r.lDelay + r.lAdmit, Q: math.Max(r.lPrefill-mm-served, 0), Lambda: r.lambda,
		PrefillTime: math.Max(atEngine-D*ts, 0),
		StepDec:     dec, StepMix: mix, Step: ts, Chunk: c, Passes: passes, Decodes: D, Cap: bound, Kappa: kappa}
	if l.AdmissionServers > 0 {
		st.A = math.Max(r.lAdmit/math.Max(r.lambda, 1e-300)-l.AdmissionService, 0)
	}
	return st, mm
}

// solve finds the decode batch the network reproduces: m = lambda(m) x D x step(m), by bisection
// on [0, C].
func (l Load) solve(p Pricer, s Summary, kappa float64) State {
	lo, hi := 0.0, l.Clients
	for i := 0; i < 50; i++ {
		mid := 0.5 * (lo + hi)
		if _, implied := l.at(p, s, mid, kappa); implied > mid {
			lo = mid
		} else {
			hi = mid
		}
	}
	st, _ := l.at(p, s, 0.5*(lo+hi), kappa)
	return st
}

// Solve answers the load: the fluid state and, when the engine reports preemption, the
// recompute inflation; then the start-up wave and the outputs.
func Solve(l Load, p Pricer, s Summary) (Result, error) {
	if err := l.Validate(); err != nil {
		return Result{}, err
	}
	// No mean-field curvature correction: in its first form it lowered the throughput when clients
	// or the request bound grew (a generated property test found it), so it waits for a form that
	// keeps the order.
	st := l.solve(p, s, 0)
	if nu := l.recompute(st, s); nu > 0 { // preemption recompute lengthens the step a request sees
		st = l.solve(p, s, nu)
	}
	if l.lockstepHolds() {
		return l.lockstep(p, st), nil
	}
	wave, last := l.wave(p, st)
	return l.outputs(st, wave, last, l.steadyShape(p, st)), nil
}

// sample is one value of a distribution with its weight.
type sample struct{ v, w float64 }

// steadyShape is the shape of a steady request's time at the prefill path. The engine station
// has the running slots but not the prefill path the prompts share, so with free slots every
// steady arrival would get the same time. The shape is that of the shared path as a closed queue
// of the clients: a delay of h + D step (the rest of the cycle), one prefill path packing the
// prompts waiting (promptRate), and, by the arrival theorem, an arrival that sees k of the C - 1
// others with probability proportional to (C-1)!/(C-1-k)! / prod_{j<=k} Z' mu(j). It then waits
// for the k before it, less half of the one in service, and is prefilled itself. The samples
// are scaled so that their mean is the engine station's prefill time, which keeps every mean, the
// throughput and the occupancy of the form; only the spread comes from here.
func (l Load) steadyShape(p Pricer, st State) []sample {
	n := int(math.Round(l.Clients)) - 1
	if n <= 0 || st.PrefillTime <= 0 {
		return []sample{{st.PrefillTime, 1}}
	}
	var rates [packCap + 2]float64
	for k := 1; k <= packCap+1; k++ {
		rates[k] = l.promptRate(p, st.M, float64(k))
	}
	mu := func(k int) float64 { return rates[min(k, packCap+1)] }
	z := math.Max(l.PreEngine+st.Decodes*st.Step, 1e-12)
	out := make([]sample, 0, n+1)
	logp, mx := 0.0, 0.0
	logs := make([]float64, n+1)
	for k := 1; k <= n; k++ {
		logp += math.Log(float64(n-k+1)) - math.Log(z*mu(k))
		logs[k] = logp
		mx = math.Max(mx, logp)
	}
	soj, sum, mean := 0.0, 0.0, 0.0
	for k := 0; k <= n; k++ {
		soj += 1 / mu(k+1)
		v := soj
		if k > 0 {
			v -= 0.5 / mu(k+1)
		}
		w := math.Exp(logs[k] - mx)
		out = append(out, sample{v, w})
		sum += w
		mean += w * v
	}
	scale := st.PrefillTime / (mean / sum)
	for i := range out {
		out[i].v *= scale
		out[i].w /= sum
	}
	return out
}

// recompute is the share of step time a request spends recomputing after preemption: the
// engine's preemptions per request when it gave them, else none (the form has no preemption of
// its own; a KV-bound load without a summary is answered without it).
func (l Load) recompute(st State, s Summary) float64 {
	if !s.Given || s.PreemptionsPer <= 0 {
		return 0
	}
	return s.PreemptionsPer * st.Passes * st.StepMix / math.Max(st.Decodes*st.Step, 1e-12)
}

// packCap is the most waiting prompts the packing rate distinguishes; deeper queues pack as
// this many.
const packCap = 32

// promptRate is the prefill path's rate in prompts per second with k prompts waiting at decode
// batch m: the engine fills the budget the decoding requests leave with the waiting prompts in
// turn, so a step carries min(k prompts, budget left) prompt tokens, priced as such a step.
// With a budget below one prompt it is the one-prompt-a-step rate, chunk by chunk.
func (l Load) promptRate(p Pricer, m, k float64) float64 {
	k = math.Max(1, math.Min(math.Round(k), packCap))
	left := math.Max(l.TokenBudget-m*(1+l.DraftTokens), 1)
	tokens := math.Min(k*l.PromptMean, left)
	prompts := math.Max(1, math.Ceil(tokens/l.PromptMean-1e-9))
	ctx := l.PromptMean + l.OutputMean/2
	step := p.Seconds(StepShape{NDec: m, DecTokens: m * (1 + l.DraftTokens), CtxDecSum: m * ctx,
		NPre: prompts, PreTokens: tokens, PreCtxSum: tokens * (l.PromptMean / 2)})
	return tokens / l.PromptMean / step
}

// waveGrid is the number of points on which the start-up wave is evaluated.
const waveGrid = 48

// admissionStart is when client j of the first wave, all sent at once, is done with the
// admission queue: the j-th of them in arrival order, on the earliest free of the servers.
func (l Load) admissionStart(j float64) float64 {
	if l.AdmissionServers == 0 || l.AdmissionService == 0 {
		return 0
	}
	// The j-th client starts its service after (j - 1) / servers services, counted as a fluid so
	// the wave's grid of clients sees no step; the first client's time is exact.
	return (1 + (j-1)/float64(l.AdmissionServers)) * l.AdmissionService
}

// wave is the first generation's time to first token, on a grid over the clients j = 1..C: all
// clients send at the start, so client j's prompt finishes after the prefill steps of the j - 1
// before it, each priced at the decode batch then running; clients past the admission cap wait
// for a slot at the steady completion rate. It returns the grid and the last client's time.
func (l Load) wave(p Pricer, st State) ([]float64, float64) {
	out := make([]float64, waveGrid)
	admit := math.Max(st.Cap, 1) // the clients the engine admits at once
	// prefillTo advances the prefill path from client a to client b (b - a clients), pricing each
	// step at the decode batch then running.
	cum := 0.0
	prefillTo := func(a, b float64) {
		// The engine prefills the prompts in arrival order, packing those still waiting (C - a)
		// into each step as the budget allows: client b's prefill ends after the prefills before
		// it, or after its own admission and its own prefill, whichever is later.
		cum = math.Max(cum+(b-a)/l.promptRate(p, st.M, l.Clients-a), l.admissionStart(b)+1/l.promptRate(p, st.M, 1))
	}
	prefillTo(0, 1)
	capT, crossed := l.PreEngine+cum+l.TokenHost, false
	prev := 1.0
	for g := 0; g < waveGrid; g++ {
		j := 1 + float64(g)/float64(waveGrid-1)*(math.Max(l.Clients, 1)-1)
		switch {
		case j <= admit:
			if j > prev {
				prefillTo(prev, j)
				prev = j
			}
			out[g] = l.PreEngine + cum + l.TokenHost
			capT = out[g]
		default:
			if !crossed { // the last admitted client, exactly at the bound
				prefillTo(prev, admit)
				capT, crossed = l.PreEngine+cum+l.TokenHost, true
			}
			// Clients past the bound wait for a slot at the steady completion rate.
			out[g] = capT + (j-admit)/math.Max(st.Lambda, 1e-12)
		}
	}
	return out, out[waveGrid-1]
}

// outputs makes the reported values: the wave's share of requests takes the wave's times, the
// rest the steady time to first token (the delay before the engine, the admission queue, the
// prefill path with its wait, and half a step of alignment); output time per token is the step over
// the acceptance length; the run's duration is the wave, the steady completions and one drain.
func (l Load) outputs(st State, wave []float64, last float64, shape []sample) Result {
	share := math.Min(l.Clients/l.Requests, 1)
	fixed := l.PreEngine + l.admissionService() + st.A + l.TokenHost
	steady := fixed + st.PrefillTime
	dist := make([]sample, 0, len(wave)+len(shape))
	for _, v := range wave {
		dist = append(dist, sample{v, share / float64(len(wave))})
	}
	for _, s := range shape {
		dist = append(dist, sample{fixed + s.v, (1 - share) * s.w})
	}
	wm := 0.0
	for _, v := range wave {
		wm += v
	}
	wm /= float64(len(wave))
	res := Result{State: st, TPOTMean: st.Step / l.AcceptLen}
	res.TTFTMean = share*wm + (1-share)*steady
	res.TTFTP90 = quantile(dist, 0.9)
	res.Duration = (l.Requests-l.Clients)/math.Max(st.Lambda, 1e-12) + last + st.Decodes*st.Step + l.TokenHost + l.CompletionHost
	res.Throughput = l.Requests * (l.PromptMean + l.OutputMean) / res.Duration
	return res
}

// quantile is the q-quantile of a weighted sample: the smallest value whose cumulative weight
// reaches q.
func quantile(dist []sample, q float64) float64 {
	s := append([]sample(nil), dist...)
	sort.Slice(s, func(i, j int) bool { return s[i].v < s[j].v })
	total := 0.0
	for _, x := range s {
		total += x.w
	}
	acc := 0.0
	for _, x := range s {
		acc += x.w
		if acc >= q*total*(1-1e-12) {
			return x.v
		}
	}
	return s[len(s)-1].v
}

// lockstepHolds says the lockstep form answers the load: the caller states the clients stay in
// step and the whole wave prefills within two budgets of tokens. A larger wave splits into cohorts
// of one step each, which return together in bursts and not in one wave; run's own rows at 128 clients
// show a time to first token between the steady stream's and the single wave's, which this form has no
// model of (lane EST's EST-H1 result), so the steady form answers it.
func (l Load) lockstepHolds() bool {
	return l.Lockstep && l.Clients*l.PromptMean <= 2*l.TokenBudget
}

// lockstep answers a load whose clients stay in step: each generation is the start-up wave (all
// prompts arrive together and prefill with no decode batch, packed as the budget allows), then
// every client decodes together at the full batch, then all finish and send again. A request's time
// to first token is its place in the wave, for every generation; the cycle is the wave, the decode
// steps at the full batch and the host's completion work.
func (l Load) lockstep(p Pricer, st State) Result {
	atStart := st
	atStart.M = 0 // no request is decoding while the wave prefills
	wave, last := l.wave(p, atStart)
	dec, _, _, _ := l.times(p, l.Clients)
	D := math.Max((l.OutputMean-1)/l.AcceptLen, 1e-9)
	cycle := last + D*dec + l.CompletionHost
	dist := make([]sample, len(wave))
	mean := 0.0
	for i, v := range wave {
		dist[i] = sample{v, 1 / float64(len(wave))}
		mean += v / float64(len(wave))
	}
	st.Step, st.StepDec, st.Decodes, st.M = dec, dec, D, l.Clients
	res := Result{State: st, TPOTMean: dec / l.AcceptLen, TTFTMean: mean, TTFTP90: quantile(dist, 0.9)}
	res.Duration = l.Requests / l.Clients * cycle
	res.Throughput = l.Requests * (l.PromptMean + l.OutputMean) / res.Duration
	return res
}
