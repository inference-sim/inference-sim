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
	"github.com/inference-sim/inference-sim/sim/fpmath"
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

// CohortStepCap is the most steps the cohort recurrence takes before the loop is left to the timed form.
const CohortStepCap = 4000000

// Load is one pool under a closed loop, as the reduced form sees it. Lengths are in tokens and
// times in seconds.
type Load struct {
	Clients              float64 // C, the closed loop's concurrency
	Requests             float64 // requests the frame counts, at least Clients
	PromptMean, PromptSD float64
	// PromptLaw is the prompt law's lengths, equally likely (nil or one length: the mean alone), whose mean is PromptMean. The
	// form prices the step a prompt's chunk rides over the law (the mean of the prices) and not at the mean prompt (the price of
	// the mean) where the two differ (see lawFactor): a price that is not linear in the prompt, such as a kernel's tile boundary,
	// makes the mean prompt's price the wrong one for the prompts on its far side.
	PromptLaw []float64
	// lawG, from Solve, is the factor on what a prompt's chunk adds to a step (its price less the decode-only step's): the mean
	// over the law of that increment, over the increment at the mean prompt, at the decode batch the mean-priced form solved.
	// Zero is no factor.
	lawG float64
	// Cached is the prompt tokens an engine holds from an earlier request (a prefix hit) on top of PromptMean, the tokens it
	// prefills: a chunk is priced at the context of the whole prompt, which starts at the hit, and a decoding request holds
	// the whole prompt.
	Cached               float64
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
	// Identical says every request has the same lengths (no spread) and nothing is preempted, whatever the running
	// set: the loop is deterministic, and the cohort form can run it step by step, including a running bound below
	// the clients (the others wait in the engine's queue). Lockstep implies it.
	Identical bool
	// Timeout is the client's deadline in seconds from its send (0 none): the cohort form ends a request at it.
	Timeout float64
	// InFlight is the batches the engine's scheduler forms before the first completes, and ChunksPrompts whether a step
	// that cannot hold the next prompt whole takes the part that fits: the engine's own answers (engine.PrefillRule),
	// which the cohort form reads. Zero InFlight is one (a step is formed when the last has ended).
	InFlight      int
	ChunksPrompts bool
	// Budget is the engine's own answer to how many prompt tokens a step carries when m requests
	// decode (engine.PrefillRule, read from its scheduler); nil is the token budget less the decoding
	// requests' tokens, which is vLLM's rule and what the engine states for it.
	Budget func(m float64) float64
	// MaxChunk is the most prompt tokens one prompt takes in a step (what the engine's scheduler gives a lone prompt),
	// when that is less than the budget: a data-parallel group cuts each prompt to its rank's chunk. Zero is no cap.
	MaxChunk float64
	// NoMix says the engine does not carry decoding requests in a step that carries prompt tokens
	// (engine.PrefillRule.MixesDecode false): the chunk step is a prefill step alone, and the decode
	// steps of a request wait for the prefill steps in between.
	NoMix bool
	// Ablate removes one part of the form, for the measurement of what each part buys (the paper's
	// ablation of the design); the zero value is the form.
	Ablate Ablation
}

// Ablation names the parts of the form a measurement may remove, one at a time or together.
type Ablation struct {
	// NoStation: the engine is not an occupancy-bounded station; the running set is not bounded
	// (every client has a slot), so the form is a delay and a prefill path with no cap.
	NoStation bool
	// NoWave: neither the start-up wave nor the shape of the steady time to first token; every
	// request has the steady mean.
	NoWave bool
	// NoHostLag: a request that has company is seen no later than its step ends, and no prompt waits
	// behind another at the prefill path (the form before the host's one-step lag and the queue).
	NoHostLag bool
	// NoCohort: a closed loop of identical requests is answered by the steady form and its wave, not by
	// the cohort form's step-by-step trajectory.
	NoCohort bool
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
	// PromptSvc is the time the prefill path takes for one prompt at the packing the loop settles at: as many prompts waiting as
	// its packed rate needs to carry the loop's completion rate (at most the packing the form prices), so a saturated path's wait
	// is the packed service's, not a lone prompt's.
	PromptSvc float64
	// PathRate is the prompts a second the prefill path carries at the most packing one step's budget allows: the budget the
	// decoding requests leave, over a prompt's tokens in a step. It is below 1 / (a lone prompt's service) only where a step prices
	// its prompts at more than their number (zero means the path takes one prompt a step).
	PathRate float64
	StepDec  float64 // decode-only step time
	StepMix  float64 // chunk-carrying step time
	Step     float64 // mean step time a decoding request sees
	Chunk    float64 // mean prefill chunk
	Passes   float64 // prefill steps per prompt
	Decodes  float64 // decode steps per request
	Cap      float64 // the running set's bound: request bound, budget, KV pool, the engine's set
	Kappa    float64 // recompute factor applied to the step
	Phi      float64 // share of decode steps that carry a prefill chunk
}

// Result is the reduced form's answer.
type Result struct {
	State    State
	TTFTMean float64
	TTFTP90  float64
	TTFTP95  float64
	// Steps is the engine steps the cohort recurrence stepped through (its cost grows with it; it stops at CohortStepCap).
	Steps int
	// RunningPeak and RequestSteps are what the same step-by-step run counts at no extra price: the most requests the engine
	// ran in one step, and the requests scheduled summed over its steps (a request in a step is one scheduled). They are set
	// by the cohort and trajectory forms and zero otherwise.
	RunningPeak float64
	// HeldPeak is the most requests the engine held at once, waiting or running (the trajectory form only).
	HeldPeak     float64
	RequestSteps float64
	// Served is the requests that completed, where the cohort form ended some at their client's deadline; 0 means all of them.
	Served int
	// Cohort says the closed loop of identical requests was run step by step (the cohort form).
	Cohort bool
	// Trajectory says the open loop was run step by step from empty (the trajectory form): too short for the steady form.
	Trajectory bool
	// DecodeStep is the mean length of the steps that ran decode tokens only (run's decode_step_mean_ms).
	DecodeStep float64
	TTFTMax    float64 // the last request's first token: of a static batch, the batch's time to first token
	TTFTP99    float64 // of a wave of fewer than 100 requests, the last one's time: the batch's maximum
	TPOTMean   float64
	// TPOTService, when positive, is the time per output token a request's duration follows (every output token
	// weighed alike), where TPOTMean is the mean over requests of a request's own (the modulated form's two differ:
	// modulated.go). Zero: TPOTMean is both.
	TPOTService float64
	TPOTP90     float64 // 90th percentile of a request's time per output token
	Throughput  float64 // tokens (prompt and output) per second over the run
	Duration    float64
}

// PerToken is the time per output token that a request's duration follows.
func (r Result) PerToken() float64 {
	if r.TPOTService > 0 {
		return r.TPOTService
	}
	return r.TPOTMean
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
	left := l.budget(m)
	// A prompt longer than the budget left takes that many steps, counted in the mean as a
	// fraction: the balance stays continuous in m as the budget left shrinks.
	c := math.Min(left, l.PromptMean)
	if l.MaxChunk >= 1 {
		c = math.Min(c, l.MaxChunk)
	}
	return c, l.PromptMean / c
}

// law is the prompt law's lengths when the form may price over them, nil when it prices at the mean.
func (l Load) law() []float64 {
	if len(l.PromptLaw) > 1 {
		return l.PromptLaw
	}
	return nil
}

// inc applies the law's factor to a step price p that carries a chunk, over base, the price of the step less its chunk.
func (l Load) inc(price, base float64) float64 {
	if l.lawG == 0 {
		return price
	}
	return base + float64(l.lawG*(price-base))
}

// budget is the prompt tokens a step carries when m requests decode, at least one.
func (l Load) budget(m float64) float64 {
	if l.Budget != nil {
		return math.Max(l.Budget(m), 1)
	}
	return math.Max(l.TokenBudget-float64(m*(1+l.DraftTokens)), 1)
}

// times prices the decode-only and the chunk-carrying step at decode batch m.
func (l Load) times(p Pricer, m float64) (dec, mix, c, passes float64) {
	ctx := l.PromptMean + l.Cached + l.OutputMean/2
	c, passes = l.chunk(m)
	d := StepShape{NDec: m, DecTokens: m * (1 + l.DraftTokens), CtxDecSum: m * ctx}
	if l.OutputMean > 1 { // a request that samples only its first token never decodes: there is no decode-only step
		dec = p.Seconds(d)
	} else {
		d = StepShape{}
	}
	if l.NoMix {
		d = StepShape{}
	}
	base := 0.0
	if d.NDec > 0 {
		base = dec
	}
	d.NPre, d.PreTokens, d.PreCtxSum = 1, c, float64(c*(l.PromptMean/2+l.Cached))
	mix = l.inc(p.Seconds(d), base)
	return dec, mix, c, passes
}

// runningBound is the most requests the engine runs at once, decoding and prefilling: its
// request bound, its token budget and its KV pool, or the admitted set its summary states.
func (l Load) runningBound(s Summary) float64 {
	if s.Given && s.Running > 0 {
		return math.Min(s.Running, l.Clients)
	}
	return math.Min(math.Min(l.MaxSeqs, l.TokenBudget), l.KVTokens/(l.PromptMean+l.Cached+l.OutputMean/2))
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
	// phi is the chunks a step carries on average: a loop whose decoding batch turns over faster than one chunk a step can prefill
	// the prompts it brings packs more than one chunk into a step, as many as the budget the decoding requests leave holds, and
	// the step costs what the chunks add to a decode step.
	phi := math.Min(m*passes/D, math.Max(1, math.Floor(l.budget(m)/math.Max(c, 1))))
	ts := (float64((1-phi)*dec) + float64(phi*mix)) * (1 + kappa)
	if fit := l.chunksFit(m, c); fit > 1 && !l.NoMix && l.OutputMean > 1 {
		// The budget holds several chunks, so the chunks that arrive in one step share it: the number a step carries is the
		// arrivals in it (Poisson, at most what the budget holds), and a step with n chunks costs what the engine prices it at, which
		// is less than n lone chunks' steps (the first chunk pays the step's fixed cost, the rest only their own tokens).
		x := m * passes / D
		ts, phi = l.packedStep(p, m, c, x, fit, dec)
		ts *= 1 + kappa
	}
	if l.NoMix { // a prefill step is a step of its own between a request's decode steps
		phi = m * passes / D
		ts = (dec + float64(phi*mix)) * (1 + kappa)
	}
	if l.OutputMean <= 1 { // no request decodes (each samples only its first token): every step is a chunk step
		phi, ts = 1, mix*(1+kappa)
	}
	bound := math.Max(l.runningBound(s), 1)
	if l.Ablate.NoStation {
		bound = math.Max(l.Clients, 1)
	}
	// The rate at k waiting prompts is priced when it is read: this form reads it at one prompt, at the deepest packing and at the
	// packing the budget holds, so the other packings are not priced (a price is the same whenever it is asked).
	var rateOf [packCap + 1]float64
	rate := func(k int) float64 {
		if rateOf[k] == 0 {
			rateOf[k] = l.promptRate(p, m, float64(k))
		}
		return rateOf[k]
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
		p := 1 / rate(1)
		// The alignment is none for one request and half a step from two, and between them it grows
		// with the second request's share, so the form stays continuous in the running bound.
		// A first token is seen when the step after the one that computed it ends, as the host
		// processes a step's tokens while the next runs, so a request that has company waits one
		// more step; alone, the engine has nothing else to run and the token is seen at once.
		// What company costs a request (the wait for the step under way and the step its token is seen after) is bounded by its
		// own service, the prefill and its decode steps: a request cannot wait longer for one other than that other's service, so a
		// second client never lowers the rate of a loop shorter than those steps (E4).
		p += math.Min(float64((0.5+l.hostLag())*ts), p+float64(D*ts)) * math.Min(math.Max(run-1, 0), 1)
		return p
	}
	runOf := func(k int) float64 { return math.Min(float64(k), bound) }
	engineRate := func(k int) float64 { run := runOf(k); return run / (float64(D*ts) + prefillOf(run)) }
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
	served := r.engineMean(func(k int) float64 { run := runOf(k); p := prefillOf(run); return float64(run*p) / (float64(D*ts) + p) })
	atEngine := r.lPrefill / math.Max(r.lambda, 1e-300)
	st := State{M: mm, U: served, W: r.lDelay + r.lAdmit, Q: math.Max(r.lPrefill-mm-served, 0), Lambda: r.lambda,
		PrefillTime: math.Max(atEngine-float64(D*ts), 0),
		PromptSvc:   1 / math.Max(math.Max(rate(1), math.Min(r.lambda, rate(packCap))), 1e-300),
		StepDec:     dec, StepMix: mix, Step: ts, Chunk: c, Passes: passes, Decodes: D, Cap: bound, Kappa: kappa, Phi: phi}
	each := l.PromptMean
	if l.MaxChunk >= 1 {
		each = math.Min(each, l.MaxChunk)
	}
	if fit := int(math.Floor(l.budget(m)/each + 1e-9)); fit > 1 {
		st.PathRate = rate(min(fit, packCap))
	}
	if l.AdmissionServers > 0 {
		st.A = math.Max(r.lAdmit/math.Max(r.lambda, 1e-300)-l.AdmissionService, 0)
	}
	return st, mm
}

// chunksFit is how many chunks of size c the budget left at decode batch m holds in one step: never more than the loop has clients
// nor the packing the form prices (packCap).
func (l Load) chunksFit(m, c float64) int {
	fit := int(math.Floor(l.budget(m)/math.Max(c, 1) + 1e-9))
	return max(min(fit, packCap, int(math.Round(l.Clients))), 1)
}

// packedStep is the mean step time and the mean chunks a step carries when chunks of size c arrive at x a step and a step holds
// at most fit of them: the price of a step with n chunks (dec with none), averaged over the Poisson arrivals of the step, the
// arrivals beyond fit waiting for the next step.
func (l Load) packedStep(p Pricer, m, c, x float64, fit int, dec float64) (ts, chunks float64) {
	ctx := l.PromptMean + l.Cached + l.OutputMean/2
	priceOf := func(n int) float64 {
		if n == 0 {
			return dec
		}
		return l.inc(p.Seconds(StepShape{NDec: m, DecTokens: m * (1 + l.DraftTokens), CtxDecSum: m * ctx,
			NPre: float64(n), PreTokens: float64(n) * c, PreCtxSum: float64(float64(n)*c) * (l.PromptMean/2 + l.Cached)}), dec)
	}
	pmf, cum, last := fpmath.Exp(-x), 0.0, 0.0
	for n := 0; n <= fit; n++ {
		w := pmf
		if n == fit {
			w = math.Max(1-cum, 0) // the arrivals of fit or more fill the step
		}
		last = priceOf(n)
		ts += float64(w * last) // rounded: no FMA, the same bits on every architecture
		chunks += float64(w * float64(n))
		cum += w
		pmf *= x / float64(n+1)
	}
	// The arrivals beyond what a step holds are carried by the steps after it, so every chunk that arrives (up to what the budget
	// carries in the mean) is carried: the chunks the truncation dropped come at the price of the step's last chunk.
	if deficit := math.Min(x, float64(fit)) - chunks; deficit > 0 {
		ts += float64(deficit * (last - priceOf(fit-1)))
		chunks += deficit
	}
	return ts, chunks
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

// lawGap is the share of what a prompt's chunk adds to a step by which the mean of the prices over the prompt law may differ from
// the price at the mean prompt before the form prices over the law: below it the time to first token moves by less than that
// share of the prefill, a thirty-fifth of the smallest bound the contract states for it (35 percent), and a price linear in the
// prompt has no gap at all.
const lawGap = 0.01

// lawFactor is the mean over the prompt law of what a prompt's chunk steps add to the decode-only step (each length priced at the
// chunk it takes, the steps it needs counted), over what the mean prompt's chunk adds, at decode batch m: the factor that turns the
// price of the mean into the mean of the prices. It is zero (no factor) without a law or where the two are within lawGap. The
// chunk's price is a function of the prompt and little of the decode batch, so one factor, read at the batch the mean-priced form
// solves, stands for the form at every batch: pricing every length at every batch the form visits costs a kernel call a length each
// (the start-up wave alone visits one batch a client).
func (l Load) lawFactor(p Pricer, m float64) float64 {
	lens := l.law()
	if lens == nil {
		return 0
	}
	ctx := l.PromptMean + l.Cached + l.OutputMean/2
	var d StepShape
	if !l.NoMix && l.OutputMean > 1 {
		d = StepShape{NDec: m, DecTokens: m * (1 + l.DraftTokens), CtxDecSum: m * ctx}
	}
	base := 0.0
	if d.NDec > 0 {
		base = p.Seconds(d)
	}
	left := l.budget(m)
	var over float64
	for _, n := range lens {
		c := math.Min(left, n)
		if l.MaxChunk >= 1 {
			c = math.Min(c, l.MaxChunk)
		}
		s := d
		s.NPre, s.PreTokens, s.PreCtxSum = 1, c, float64(c*(n/2+l.Cached))
		over += float64(n / c * (p.Seconds(s) - base)) // the steps the prompt takes, each adding the chunk's price
	}
	over /= float64(len(lens))
	c, passes := l.chunk(m)
	s := d
	s.NPre, s.PreTokens, s.PreCtxSum = 1, c, float64(c*(l.PromptMean/2+l.Cached))
	at := float64(passes * (p.Seconds(s) - base))
	if !(at > 0) || math.Abs(over-at) <= lawGap*at {
		return 0
	}
	return over / at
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
	if g := l.lawFactor(p, st.M); g != 0 { // the prompt law's price differs from the mean prompt's: solve again with it
		l.lawG = g
		st = l.solve(p, s, 0)
	}
	if nu := l.recompute(st, s); nu > 0 { // preemption recompute lengthens the step a request sees
		st = l.solve(p, s, nu)
	}
	if l.lockstepHolds() && !l.Ablate.NoWave {
		return l.lockstep(p, st), nil
	}
	if (l.Lockstep || l.Identical) && !l.Ablate.NoWave && !l.Ablate.NoCohort {
		if r, ok := l.cohort(p, st); ok {
			return r, nil
		}
	}
	if l.Ablate.NoWave {
		steady := l.PreEngine + l.admissionService() + st.A + l.TokenHost + st.PrefillTime
		return l.outputs(st, []float64{steady}, steady, []sample{{st.PrefillTime, 1}}), nil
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
	z := math.Max(l.PreEngine+float64(st.Decodes*st.Step), 1e-12)
	out := make([]sample, 0, n+1)
	logp, mx := 0.0, 0.0
	logs := make([]float64, n+1)
	for k := 1; k <= n; k++ {
		logp += fpmath.Log(float64(n-k+1)) - fpmath.Log(z*mu(k))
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
		w := fpmath.Exp(logs[k] - mx)
		out = append(out, sample{v, w})
		sum += w
		mean += float64(w * v)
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
	// No more prompts wait than the loop has clients: past them the rate is that of all of them waiting.
	k = math.Max(1, math.Min(math.Min(math.Round(k), packCap), math.Round(l.Clients)))
	left := l.budget(m)
	each := l.PromptMean // the tokens one prompt takes in a step
	if l.MaxChunk >= 1 {
		each = math.Min(each, l.MaxChunk)
	}
	tokens := math.Min(k*each, left)
	prompts := math.Max(1, math.Ceil(tokens/each-1e-9))
	ctx := l.PromptMean + l.Cached + l.OutputMean/2
	shape := StepShape{NDec: m, DecTokens: m * (1 + l.DraftTokens), CtxDecSum: m * ctx,
		NPre: prompts, PreTokens: tokens, PreCtxSum: float64(tokens * (l.PromptMean/2 + l.Cached))}
	if l.NoMix {
		shape = StepShape{NPre: prompts, PreTokens: tokens, PreCtxSum: float64(tokens * (l.PromptMean/2 + l.Cached))}
	}
	step := p.Seconds(shape)
	if l.lawG != 0 {
		base := 0.0
		if !l.NoMix {
			base = p.Seconds(StepShape{NDec: m, DecTokens: m * (1 + l.DraftTokens), CtxDecSum: m * ctx})
		}
		step = l.inc(step, base)
	}
	return tokens / l.PromptMean / step
}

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

// wave is the first generation's time to first token for each client j = 1..C: all clients send at
// the start, so client j's prompt finishes after the prefill of the j - 1 before it, each priced at
// the decode batch then running; clients past the admission cap wait for a slot at the steady
// completion rate. The clients are counted one by one, so the wave is exact for the form and a
// client more adds a sample and moves none of the others. It returns the times and the last
// client's.
func (l Load) wave(p Pricer, st State) ([]float64, float64) {
	n := max(int(math.Round(l.Clients)), 1)
	out := make([]float64, n)
	admit := math.Max(st.Cap, 1) // the clients the engine admits at once
	cum := 0.0
	// advance moves the prefill path from client a to client b (b - a clients): the engine prefills
	// the prompts in arrival order, packing those still waiting (C - a) into each step as the budget
	// allows, so client b's prefill ends after the prefills before it, or after its own admission and
	// its own prefill, whichever is later. The requests decoding while client b prefills are those
	// prefilled before it (b - 1 of them, at most the running bound).
	advance := func(a, b float64) {
		mb := math.Min(math.Max(b-1, 0), admit)
		// A static batch has no steady decode batch: the prompts' packing is read at the decoders there are, those prefilled before.
		m := st.M
		if l.Requests <= l.Clients*(1+1e-9) {
			m = mb
		}
		cum = math.Max(cum+float64((b-a)*l.waveService(p, m, mb, l.Clients-a)), l.admissionStart(b)+l.waveService(p, m, mb, 1))
	}
	at := func() float64 { return l.PreEngine + cum + l.TokenHost }
	whole := min(n, int(math.Floor(admit+1e-9)))
	capT := 0.0
	lag := float64(float64(l.hostLag()*st.Step) * math.Min(float64(n-1), 1)) // the token is seen a step later when there is company (prefillOf)
	for j := 1; j <= whole; j++ {
		advance(float64(j-1), float64(j))
		out[j-1] = at() + lag
		capT = out[j-1]
	}
	if whole < n {
		if f := admit - float64(whole); f > 1e-9 { // the last admitted client, a part of one, exactly at the bound
			advance(float64(whole), admit)
			// Its token is seen a step later too, as the admitted clients' are: without the step the part of a client past the
			// bound (a bound a hair under the clients) would see its first token before the client whose slot it took, and a
			// client more would lower the mean time to first token (E4).
			capT = at() + lag
		}
		// Clients past the bound wait for a slot at the steady completion rate.
		for j := whole + 1; j <= n; j++ {
			out[j-1] = capT + (float64(j)-admit)/math.Max(st.Lambda, 1e-12)
		}
	}
	return out, out[n-1]
}

// waveService is the time the prefill path spends on one prompt of the start-up wave when k prompts
// wait and mb requests decode: its own passes at the chunk-carrying step priced at mb decoders, shortened
// by the packing of the waiting prompts, rho(k), the ratio of the packed prompt rate with k waiting to
// that with one at the steady decode batch m (the fast form's wave, ported as it is).
func (l Load) waveService(p Pricer, m, mb, k float64) float64 {
	_, mix, _, passes := l.times(p, mb)
	return passes * mix * l.promptRate(p, m, 1) / l.promptRate(p, m, k)
}

// outputs makes the reported values: the wave's share of requests takes the wave's times, the
// rest the steady time to first token (the delay before the engine, the admission queue, the
// prefill path with its wait, and half a step of alignment); output time per token is the step over
// the acceptance length; the run's duration is the wave, the steady completions and one drain.
func (l Load) outputs(st State, wave []float64, last float64, shape []sample) Result {
	share := math.Min(l.Clients/l.Requests, 1)
	fixed := l.PreEngine + l.admissionService() + st.A + l.TokenHost + l.prefillQueue(st)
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
	res := Result{State: st, TPOTMean: l.meanStep(st) / l.AcceptLen, DecodeStep: st.StepDec}
	res.TPOTP90 = l.tpotP90(st, res.TPOTMean)
	// float64() rounds the first product so arm64 does not fuse it into an FMA: the mean is the same double on every architecture.
	res.TTFTMean = float64(share*wm) + float64((1-share)*steady)
	res.TTFTP90, res.TTFTP95, res.TTFTP99, res.TTFTMax = quantile(dist, 0.9), quantile(dist, 0.95), quantile(dist, 0.99), quantile(dist, 1)
	// The wait at the prefill path is part of every steady request's cycle, which the solved rate
	// left out: a client's cycle is C / lambda and the wait lengthens it, so the rate falls to match
	// (a client is never busy more than all the time).
	lam := 1 / (1/math.Max(st.Lambda, 1e-12) + l.prefillQueue(st)/math.Max(l.Clients, 1))
	res.Duration = (l.Requests-l.Clients)/lam + last + float64(st.Decodes*st.Step) + l.TokenHost + l.CompletionHost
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
// step and the whole wave prefills within two budgets of tokens, or the load is a single wave. A larger wave splits into cohorts
// of one step each, which return together in bursts and not in one wave; run's own rows at 128 clients
// show a time to first token between the steady stream's and the single wave's, which this form has no
// model of (lane EST's EST-H1 result), so the steady form answers it.
func (l Load) lockstepHolds() bool {
	// A static batch (every client sends one request, none after) has no re-entry, so no cohort of a
	// step returns in a burst: its one wave is the lockstep form's at any size.
	single := l.Requests <= l.Clients*(1+1e-9)
	// Clients the host's admission stage served one after another leave it spaced by its service time, and stay spaced as they
	// re-enter: the later generations meet no queue there, which a wave that all return together would. Measured for a prompt
	// held in the prefix cache, where nothing else spreads the wave (the cold waves' lockstep form is checked against run as it is).
	spread := l.Cached > 0 && l.Clients > 1 && l.AdmissionService > 0 && l.AdmissionServers > 0
	return l.Lockstep && (single || (l.Clients*l.PromptMean <= 2*l.TokenBudget && !spread))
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
	cycle := last + float64(D*dec) + l.CompletionHost
	dist := make([]sample, len(wave))
	mean := 0.0
	for i, v := range wave {
		dist[i] = sample{v, 1 / float64(len(wave))}
		mean += v / float64(len(wave))
	}
	st.Step, st.StepDec, st.Decodes, st.M = dec, dec, D, l.Clients
	res := Result{State: st, DecodeStep: dec, TPOTMean: dec / l.AcceptLen, TTFTMean: mean, TTFTP90: quantile(dist, 0.9), TTFTP95: quantile(dist, 0.95), TTFTP99: quantile(dist, 0.99), TTFTMax: quantile(dist, 1)}
	res.TPOTP90 = l.tpotP90(st, res.TPOTMean)
	if l.NoMix && len(wave) > 1 && l.OutputMean > 1 {
		// An engine that does not carry decoding requests in a prefill step stops the decode of every
		// request already prefilled while the later prompts prefill: request j loses the time from the end
		// of its own prefill to the end of the wave, the sum of the later prompts' prefill steps as the
		// pricer prices them, and its time per output token is the decode step plus that over its
		// output tokens. Per request, in wave order, not a mean.
		perToken := 1 / (l.OutputMean - 1)
		tp := make([]sample, len(wave))
		res.TPOTMean = 0
		for j, v := range wave {
			x := dec/l.AcceptLen + float64((last-v)*perToken)
			tp[j] = sample{x, 1 / float64(len(wave))}
			res.TPOTMean += x / float64(len(wave))
		}
		// the spread of a step within a request (chunk steps, acceptance) scales this request's value
		// The wave's own spread is the interference here (the later prefill steps); only the speculative
		// variance of the decode steps is left to add.
		spec := specSD(l.DraftTokens, l.AcceptLen) / (l.AcceptLen * math.Sqrt(math.Max(st.Decodes, 1)))
		res.TPOTP90 = quantile(tp, 0.9) * (1 + float64(z90*spec))
	}
	res.Duration = l.Requests / l.Clients * cycle
	res.Throughput = l.Requests * (l.PromptMean + l.OutputMean) / res.Duration
	return res
}

// z90 is the 90th percentile of the standard normal law.
const z90 = 1.2815515655446004

// tpotP90 is the 90th percentile of a request's time per output token, from the spread of its
// mean step over its decode (lane PF's PF-2a, with the speculative term of the fast form): a
// request decodes D steps, of which a Poisson count with mean phi D carry another request's
// prefill chunk and cost tm - td more than a decode-only step, so its time per token has the
// standard deviation sqrt(phi D) (tm - td) / (D AL); with speculation each step also emits a
// random number of tokens (specSD, with constant acceptance per position), which adds the
// variance (specSD / (AL sqrt(D)))^2 to the relative variance. The spread is normal.
func (l Load) tpotP90(st State, mean float64) float64 {
	D := math.Max(st.Decodes, 1)
	extra := math.Max(st.StepMix-st.StepDec, 0) // what another request's chunk adds to a step
	if l.NoMix {
		extra = st.StepMix // a prefill step of its own
	}
	chunk := math.Sqrt(math.Max(st.Phi, 0)*D) * extra / (D * l.AcceptLen)
	rel := chunk / math.Max(mean, 1e-300)
	spec := specSD(l.DraftTokens, l.AcceptLen) / (l.AcceptLen * math.Sqrt(D))
	return mean * (1 + float64(z90*math.Sqrt(float64(rel*rel)+float64(spec*spec))))
}

// specSD is the standard deviation of the tokens a decode step emits, 1 + min(G, K) with G the
// accepted drafts, when each of the K drafts is accepted with the same probability p, which is
// solved so that the mean tokens per step are al (zero without speculation).
func specSD(k, al float64) float64 {
	K := int(math.Round(k))
	if K < 1 {
		return 0
	}
	target := math.Min(math.Max(al, 1+1e-6), float64(K)+1-1e-6) - 1
	lo, hi := 0.0, 1.0
	for i := 0; i < 60; i++ {
		p := 0.5 * (lo + hi)
		mean, pj := 0.0, 1.0
		for j := 1; j <= K; j++ {
			pj *= p
			mean += pj
		}
		if mean < target {
			lo = p
		} else {
			hi = p
		}
	}
	p := 0.5 * (lo + hi)
	m1, m2 := 0.0, 0.0
	for j := 0; j <= K; j++ {
		pr := fpmath.Pow(p, float64(j))
		if j < K {
			pr *= 1 - p
		}
		m1 += float64(pr * float64(1+j))
		m2 += float64(float64(pr*float64(1+j)) * float64(1+j))
	}
	return math.Sqrt(math.Max(m2-float64(m1*m1), 0))
}

// Queue is the state's split of the clients at the engine into those running and those waiting,
// by Little's law applied to the time a request spends beyond its own service.
type Queue struct {
	Host      float64 // time before the engine: gateway, host delay, admission, token host
	Prefill   float64 // a prompt's own prefill service, its passes at the mixed step time
	Alignment float64 // the wait for the step in progress to end
	Waiting   float64 // request rate x max(mean TTFT - Host - Prefill - Alignment, 0)
}

// WaitingQueue is the parameter-free waiting rule of the state: the requests that are neither in
// service nor in the host path, as many as the rate times the time a request waits beyond them.
// The summary holds every client at the engine, so it states no waiting where no cap binds; this
// states the prefill path's and the token budget's queue. clients is the closed loop's size.
func (l Load) WaitingQueue(r Result, clients float64) Queue {
	st := r.State
	q := Queue{Host: l.PreEngine + l.admissionService() + st.A + l.TokenHost, Prefill: float64(st.Passes * st.StepMix)}
	if clients > 0 {
		q.Alignment = 0.5 * st.StepDec * math.Min(st.M+st.U, 1) * (clients - 1) / clients
	}
	q.Waiting = float64(st.Lambda * math.Max(r.TTFTMean-q.Host-q.Prefill-q.Alignment, 0))
	if clients > 0 { // the mean TTFT carries the start-up wave, which the steady rate does not: never more than the clients
		q.Waiting = math.Min(q.Waiting, clients)
	}
	return q
}

// prefillQueue is the time a steady prompt waits behind the prompts already at the prefill path, which takes one prompt's
// passes at a time (where the token budget holds one prompt's tokens; where it holds several, the path's capacity is its packed rate): an M/D/1 wait at the rate the path
// can sustain, rho / (2 (1 - rho)) of a service, with the arrivals of the other clients only (one client alone never queues).
// The network does not see the path's one-at-a-time service, so where it completes faster than the path can serve (rate above
// 1 / service) the loop runs at the path's rate and the cycle it lengthens by is the wait too: the larger of the two, which is
// continuous where the path saturates, keeps every client busy exactly the cycle (E1) and, with the rate it is taken at, never
// lowers the rate when a client is added (E4).
func (l Load) prefillQueue(st State) float64 {
	svc := st.Passes * st.StepMix
	packed := svc // the service of a saturated path, which packs the prompts waiting into its steps
	if st.PromptSvc > 0 && st.PromptSvc < svc {
		packed = st.PromptSvc
	}
	// Only the clients the engine admits can be at its prefill path: the rest wait for a slot, not for the path.
	c := math.Max(math.Min(l.Clients, st.Cap), 1)
	if l.Ablate.NoHostLag || svc <= 0 || st.Lambda <= 0 {
		return 0
	}
	sat := math.Max(c*(packed-1/st.Lambda), 0)
	// A step whose budget holds several prompts carries those waiting together, so the path's capacity is its packed rate where
	// that is above a lone prompt's: a prompt then queues only behind the load beyond that capacity.
	rho := math.Min(math.Min(st.Lambda, 1/svc)*svc*(c-1)/c, 0.95)
	if st.PathRate > 1/svc {
		rho = math.Min(math.Min(st.Lambda, st.PathRate)/st.PathRate*(c-1)/c, 0.95)
	}
	return math.Max(sat, math.Max(rho, 0)*svc/(2*(1-math.Max(rho, 0))))
}

// hostLag is the steps a first token is seen after the step that computes it when the request has
// company: the host processes a step's tokens while the next step runs.
func (l Load) hostLag() float64 {
	if l.Ablate.NoHostLag {
		return 0
	}
	return 1
}

// meanStep is the step a request of the run sees on average, over the run's finite horizon. The
// steady step carries a prompt's chunk on the share of steps in which the other clients' prompts
// arrive; the first generation's prompts arrive with no one decoding yet (the j-th sees j - 1, half
// the clients on average) and the last generation's requests see no later arrivals, so a run of N
// requests by C clients exposes its requests to 1 - C / (2N) of the steady chunk steps (the per-
// generation time per token of a run of 8 generations of 64 clients has the last at 35 ms and the
// others at 50, a mean 0.94 of the steady excess over the decode step, as the formula gives).
func (l Load) meanStep(st State) float64 {
	n := math.Max(l.Requests, l.Clients)
	if l.Ablate.NoWave || n <= 0 {
		return st.Step
	}
	f := 1 - l.Clients/(2*n)
	return st.StepDec + float64(f*(st.Step-st.StepDec))
}
