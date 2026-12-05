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
	pack                 float64 // prompts a chunk-carrying step carries, from the engine\'s summary
	PreEngine            float64 // h, a request's uncontended time from send to the engine (gateway, host delay)
	// The host's admission queue (plan.Host.Admission): AdmissionServers servers, each request
	// holding one for AdmissionService (tokenizing and rendering it), first come first served.
	// Zero servers means no queue.
	AdmissionServers int
	AdmissionService float64
	TokenHost        float64 // the host's work per emitted token, after the step that emits it
	CompletionHost   float64 // the host's work at a request's completion, before the client sees it
}

// Summary is the engine's summary of how it schedules this load (SIM-30): the admitted running
// set and the recompute preemptions per completed request, from its own scheduler on a short
// closed loop. A zero Summary means none was given, and the form caps the running set by the
// token budget, the request bound and the KV pool.
type Summary struct {
	Running        float64 // admitted running requests, decoding and prefilling
	PreemptionsPer float64 // preemptions per completed request
	// PromptsPerPrefillStep is the mean number of prompts a step that carries prefill carries:
	// the engine's scheduler fills the token budget with as many prompts as fit, so at load a
	// step packs several. Zero or one means one prompt a step.
	PromptsPerPrefillStep float64
	Given                 bool
}

// State is the fluid state at the solution: everything the outputs are made of.
type State struct {
	M       float64 // mean decode batch
	U       float64 // mean prefilling requests
	W       float64 // mean requests before the engine: the delay, the admission queue and its service
	A       float64 // mean wait in the admission queue
	Q       float64 // mean requests waiting above the admission cap
	Lambda  float64 // completions per second
	StepDec float64 // decode-only step time
	StepMix float64 // chunk-carrying step time
	Step    float64 // mean step time a decoding request sees
	Chunk   float64 // mean prefill chunk
	Passes  float64 // prefill steps per prompt
	Decodes float64 // decode steps per request
	Cap     float64 // the cap on the decode batch: the admitted running set less the prefilling requests
	Kappa   float64 // curvature and recompute factor applied to the step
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
	n := l.packed()
	if n <= 1 {
		c := math.Min(left, l.PromptMean)
		passes = math.Ceil(l.PromptMean / c)
		return l.PromptMean / passes, passes
	}
	// The engine fills the budget the decoding requests leave with the prompts in turn, so a step
	// that packs n prompts carries min(left, n prompts) prefill tokens, and a prompt is prefilled
	// over its share of them.
	total := math.Min(left, n*l.PromptMean)
	return total / n, l.PromptMean * n / total
}

// packed is the prompts a chunk-carrying step carries: the engine's figure, at least one.
func (l Load) packed() float64 { return math.Max(l.pack, 1) }

// times prices the decode-only and the chunk-carrying step at decode batch m.
func (l Load) times(p Pricer, m float64) (dec, mix, c, passes float64) {
	ctx := l.PromptMean + l.OutputMean/2
	c, passes = l.chunk(m)
	d := StepShape{NDec: m, DecTokens: m * (1 + l.DraftTokens), CtxDecSum: m * ctx}
	dec = p.Seconds(d)
	n := l.packed()
	d.NPre, d.PreTokens, d.PreCtxSum = n, n*c, n*c*(l.PromptMean/2)
	mix = p.Seconds(d)
	return dec, mix, c, passes
}

// capLoss is E(d - mu)^+ for a capacity mu with spread sigma (the Halfin-Whitt loss function);
// with no spread it is the hard (d - mu)^+.
func capLoss(d, mu, sigma float64) float64 {
	if sigma <= 0 {
		return math.Max(d-mu, 0)
	}
	z := (d - mu) / sigma
	pdf := math.Exp(-z*z/2) / math.Sqrt(2*math.Pi)
	cdf := 0.5 * math.Erfc(-z/math.Sqrt2)
	return sigma * (pdf + z*cdf)
}

// state is the fluid state at decode batch m and step factor 1 + kappa, and the residual of
// the conservation m + u + w + q = C.
func (l Load) state(p Pricer, s Summary, m, kappa, admWait float64) (State, float64) {
	dec, mix, c, passes := l.times(p, m)
	D := math.Max((l.OutputMean-1)/l.AcceptLen, 1e-9)
	phi := math.Min(1, m*passes/(D*l.packed())) // share of steps that carry a chunk; each carries packed prompts
	ts := ((1-phi)*dec + phi*mix) * (1 + kappa)
	lam := m / (D * ts)
	// Before the engine: the uncontended delay, the admission service and its wait; after the
	// last token: the completion work, after which the client sends again.
	// A request that reaches a busy engine waits for the running step to end before its first
	// step: half a step on average. It is part of the cycle, so it is part of the balance too.
	u := lam * passes * mix
	align := 0.5 * ts * math.Min(m+u, 1) * (l.Clients - 1) / l.Clients
	w := lam * (l.PreEngine + l.admissionService() + admWait + l.CompletionHost + align)
	ctx := l.PromptMean + l.OutputMean/2
	// The running set, decoding and prefilling, is bounded by the request bound, the budget and
	// the KV pool; the decode batch gets what the prefilling requests leave.
	capRun := math.Min(math.Min(l.MaxSeqs, l.TokenBudget), l.KVTokens/ctx) - u
	sigma := 0.0
	if !math.IsInf(l.KVTokens, 1) {
		sigma = math.Sqrt(l.KVTokens * (l.PromptSD*l.PromptSD + l.OutputSD*l.OutputSD) / (ctx * ctx * ctx))
	}
	if s.Given { // the engine's own admitted set holds the request bound, the budget and the block gate
		capRun, sigma = s.Running-u, 0
	}
	capRun = math.Max(capRun, 0)
	q := capLoss(l.Clients-w-u, capRun, sigma)
	st := State{M: m, U: u, W: w, Q: q, A: admWait, Lambda: lam, StepDec: dec, StepMix: mix, Step: ts, Chunk: c, Passes: passes, Decodes: D, Cap: capRun, Kappa: kappa}
	return st, w + q + u + m - l.Clients
}

// solve finds the decode batch that conserves the clients, by bisection on [0, C], with the
// admission queue's wait found by a damped fixed point: the wait sets the balance, and the
// balance sets the time each client spends away from the queue, which sets the wait.
func (l Load) solve(p Pricer, s Summary, kappa float64) State {
	wait := 0.0
	var st State
	for it := 0; it < 40; it++ {
		st = l.solveAt(p, s, kappa, wait)
		if l.AdmissionServers == 0 || l.AdmissionService == 0 {
			return st
		}
		away := l.Clients/math.Max(st.Lambda, 1e-12) - l.AdmissionService - wait
		next := admissionWait(int(math.Round(l.Clients)), l.AdmissionServers, l.AdmissionService, math.Max(away, 0))
		if math.Abs(next-wait) <= 1e-9*math.Max(1, wait) {
			return l.solveAt(p, s, kappa, next)
		}
		wait = 0.5 * (wait + next)
	}
	return l.solveAt(p, s, kappa, wait)
}

func (l Load) solveAt(p Pricer, s Summary, kappa, admWait float64) State {
	lo, hi := 1e-6, l.Clients
	for i := 0; i < 60; i++ {
		mid := 0.5 * (lo + hi)
		if _, r := l.state(p, s, mid, kappa, admWait); r < 0 {
			lo = mid
		} else {
			hi = mid
		}
	}
	st, _ := l.state(p, s, 0.5*(lo+hi), kappa, admWait)
	return st
}

func (l Load) admissionService() float64 {
	if l.AdmissionServers == 0 {
		return 0
	}
	return l.AdmissionService
}

// admissionWait is the mean wait for a server of a closed queue of n clients, c servers with
// mean service s, and a mean time z each client spends away from it (the machine-repairman
// model, M/M/c//n): P(k at the queue) is proportional to n!/(n-k)! (s/z)^k / (k! for k <= c, else
// c! c^(k-c)). The wait is the mean number waiting over the throughput (Little). One client never
// waits.
func admissionWait(n, c int, s, z float64) float64 {
	if n <= c || s <= 0 {
		return 0
	}
	if z <= 0 {
		z = 1e-12
	}
	r := s / z
	logp := make([]float64, n+1)
	for k := 1; k <= n; k++ {
		div := float64(k)
		if k > c {
			div = float64(c)
		}
		logp[k] = logp[k-1] + math.Log(float64(n-k+1)) + math.Log(r) - math.Log(div)
	}
	mx := logp[0]
	for _, v := range logp {
		mx = math.Max(mx, v)
	}
	var sum, L, Lq float64
	for k, v := range logp {
		pk := math.Exp(v - mx)
		sum += pk
		L += float64(k) * pk
		if k > c {
			Lq += float64(k-c) * pk
		}
	}
	L, Lq = L/sum, Lq/sum
	lam := (float64(n) - L) / z
	if lam <= 0 {
		return 0
	}
	return Lq / lam
}

// curvature is the mean-field correction of the mean step time: the step time is a convex or
// concave function of a decode batch that fluctuates about m with variance m (1 - m / C), so its
// mean differs from its value at the mean by f”(m) Var / 2, relative to f(m). It is clipped to
// half the step either way.
func (l Load) curvature(p Pricer, st State) float64 {
	m := st.M
	h := math.Max(1, 0.1*m)
	phi := math.Min(1, m*st.Passes/(st.Decodes*l.packed()))
	f := func(x float64) float64 { d, mx, _, _ := l.times(p, x); return (1-phi)*d + phi*mx }
	f0 := f(m)
	d2 := (f(m+h) - 2*f0 + f(math.Max(m-h, 1))) / (h * h)
	v := math.Max(m*(1-m/math.Max(l.Clients, m)), 0)
	return math.Max(-0.5, math.Min(0.5, 0.5*d2*v/math.Max(f0, 1e-12)))
}

// Solve answers the load: the fluid state with its curvature correction and, when the KV pool
// binds, the recompute inflation; then the start-up wave and the outputs.
func Solve(l Load, p Pricer, s Summary) (Result, error) {
	if err := l.Validate(); err != nil {
		return Result{}, err
	}
	if s.Given {
		l.pack = math.Min(s.PromptsPerPrefillStep, l.Clients)
	}
	st := l.solve(p, s, 0)
	kap := l.curvature(p, st)
	st = l.solve(p, s, kap)
	if nu := l.recompute(st, s); nu > 0 { // preemption recompute lengthens the step a request sees
		st = l.solve(p, s, (1+kap)*(1+nu)-1)
	}
	wave, last := l.wave(p, st)
	return l.outputs(st, wave, last), nil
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

// waveGrid is the number of points on which the start-up wave is evaluated.
const waveGrid = 48

// admissionStart is when client j of the first wave, all sent at once, is done with the
// admission queue: the j-th of them in arrival order, on the earliest free of the servers.
func (l Load) admissionStart(j float64) float64 {
	if l.AdmissionServers == 0 || l.AdmissionService == 0 {
		return 0
	}
	return math.Ceil(j/float64(l.AdmissionServers)) * l.AdmissionService
}

// wave is the first generation's time to first token, on a grid over the clients j = 1..C: all
// clients send at the start, so client j's prompt finishes after the prefill steps of the j - 1
// before it, each priced at the decode batch then running; clients past the admission cap wait
// for a slot at the steady completion rate. It returns the grid and the last client's time.
func (l Load) wave(p Pricer, st State) ([]float64, float64) {
	out := make([]float64, waveGrid)
	cum, prevJ := 0.0, 0.0
	var capT, capJ float64
	for g := 0; g < waveGrid; g++ {
		j := 1 + float64(g)/float64(waveGrid-1)*(math.Max(l.Clients, 1)-1)
		dj := j - prevJ
		if g == 0 {
			dj = 1
		}
		prevJ = j
		if admit := st.Cap + st.U; j <= admit || g == 0 {
			_, mix, _, passes := l.times(p, math.Min(j-1, st.Cap))
			// The engine prefills the prompts in arrival order: client j's prefill ends after the
			// prefills before it, or after its own admission and its own prefill, whichever is later.
			cum = math.Max(cum+passes*mix*dj/l.packed(), l.admissionStart(j)+passes*mix)
			out[g] = l.PreEngine + cum + l.TokenHost
			capT, capJ = out[g], j
			continue
		}
		out[g] = capT + (j-capJ)/math.Max(st.Lambda, 1e-12)
	}
	return out, out[waveGrid-1]
}

// outputs makes the reported values: the wave's share of requests takes the wave's times, the
// rest the steady time to first token (the delay before the engine, the wait above the cap, the
// prompt's prefill steps and half a step of alignment); output time per token is the step over
// the acceptance length; the run's duration is the wave, the steady completions and one drain.
func (l Load) outputs(st State, wave []float64, last float64) Result {
	share := math.Min(l.Clients/l.Requests, 1)
	steady := l.PreEngine + l.admissionService() + st.A + l.TokenHost + st.Q/math.Max(st.Lambda, 1e-12) + st.Passes*st.StepMix +
		0.5*st.Step*math.Min(st.M+st.U, 1)*(l.Clients-1)/l.Clients
	wm := 0.0
	for _, v := range wave {
		wm += v
	}
	wm /= float64(len(wave))
	res := Result{State: st, TPOTMean: st.Step / l.AcceptLen}
	res.TTFTMean = share*wm + (1-share)*steady
	res.TTFTP90 = quantile(wave, share, steady, 0.9)
	res.Duration = (l.Requests-l.Clients)/math.Max(st.Lambda, 1e-12) + last + st.Decodes*st.Step + l.TokenHost + l.CompletionHost
	res.Throughput = l.Requests * (l.PromptMean + l.OutputMean) / res.Duration
	return res
}

// quantile is the q-quantile of a mixture: the wave's grid, of total weight share, and a point
// mass at steady of weight 1 - share.
func quantile(wave []float64, share, steady, q float64) float64 {
	lo, hi := steady, steady
	for _, v := range wave {
		lo, hi = math.Min(lo, v), math.Max(hi, v)
	}
	cdf := func(x float64) float64 {
		n := 0
		for _, v := range wave {
			if v <= x {
				n++
			}
		}
		f := share * float64(n) / float64(len(wave))
		if steady <= x {
			f += 1 - share
		}
		return f
	}
	for i := 0; i < 60; i++ {
		mid := 0.5 * (lo + hi)
		if cdf(mid) < q {
			lo = mid
		} else {
			hi = mid
		}
	}
	return hi
}
