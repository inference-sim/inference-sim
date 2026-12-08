package estimate

// The open-loop form: one pool under arrivals that do not wait for completions (a rate the workload
// states, or a trace's recorded arrival times). Its service is the closed form's: the steps the
// pool's kernel prices, with the engine's own rule for the prompt tokens a step carries. Only the
// arrival side differs. A closed loop's rate is what the clients' cycle allows; an open loop's rate
// is given, so the form is the fixed point of Little's law for the decoding requests,
//
//	m = rate x D x step(1 + m),
//
// where D is a request's decode steps and step(n) the mean step a decoding request sees when it runs
// with n - 1 others (a Poisson arrival sees the time average, so the others are m on average).
//
// A step costs the decode-only step of its batch plus what each prompt chunk it carries adds (the
// chunk's marginal price, the kernel's price of the step with the chunk less the step without). The
// prompt work arriving per second is then rate x E[G], G a prompt's marginal work, and a decoding
// request's mean step is dec / (1 - rate E[G]). A prompt's time to first token follows the steps it
// meets: it arrives in a step found in proportion to its length, waits for the rest of it, rides the
// next step with the prompts that arrived in the same step (a Poisson count over that step's length,
// so a long step gathers more company), and its first token is seen after the step that follows, a
// step drawn from the law of the steps the pool runs (not conditioned on the prompt's own: a choice,
// which a canary against run on the same inputs preferred to the conditioned law). Evenly spaced
// arrivals (a stated constant rate) overlap fewer others and meet the pool in its decode-only steps.
// Where the arrivals exceed what the pool
// completes at its running bound, or its prompt work fills every step, the queue grows over the
// trace: requests wait in arrival order for the pool's rate, a fluid backlog.

import (
	"errors"
	"github.com/inference-sim/inference-sim/sim/fpmath"
	"math"
	"sort"
)

// Open is the arrival side of an open loop.
type Open struct {
	Rate       float64 // arrivals per second over the measured requests
	ArrivalSCV float64 // squared coefficient of variation of the gaps between arrivals (1 for Poisson)
	Span       float64 // first to last arrival, seconds
	// Prompts are the prompt law's lengths, equally likely (nil is the mean alone), and Host, when given,
	// each length's demand on the host: its uncontended delay and its service at the admission queue
	// (then the Load's PreEngine is the part common to every length, the gateway's).
	Prompts []float64
	Host    []HostPart
	// Cached is, for each prompt length, the prefix of the request's context the engine already holds
	// in its prefix cache (computed before the prompt's tokens, not prefilled); nil is none.
	Cached []float64
	// MaxRunning, when positive, bounds the requests the pool runs at once beside its own bounds: the
	// most a closed workload ever has in flight (an agentic replay's driver states it).
	MaxRunning float64
}

// HostPart is one prompt length's demand on the host, in seconds.
type HostPart struct{ Delay, Service float64 }

// promptLaw is the prompt law's lengths, equally likely: the tokens each prefills, and the prefix of
// each the engine already holds (nil for none).
type promptLaw struct{ lens, cached []float64 }

// openStep is the pool's steps at decode batch n.
type openStep struct {
	dec float64 // the decode-only step
	// chunks[i] are the prices of the steps that carry prompt length i's chunks, each alone with the
	// decode batch, in order; first[i] the marginal price of its first chunk (what it adds to a step it
	// shares with another prompt).
	chunks      [][]float64
	first       []float64
	work, work2 float64 // E[G], E[G^2] over the prompt law, G a prompt's marginal work
	passes      float64 // mean chunk steps per prompt
	ts          float64 // the mean step a decoding request sees
	rho         float64 // the prompt work arriving per second: the share of the pool's time it takes
	tokenLoad   float64 // prompt tokens arriving per mean step over those a step can carry
}

// poissonBelow is the mean batch below which the decode-only step is averaged over a Poisson count of
// the others decoding (an open loop's batch is the count of requests in an M/G/infinity station), not
// priced at the mean count: the price is not linear in a small batch.
const poissonBelow = 24

// openAt prices the steps at decode batch n = fixed + m under the rate, the m others a Poisson count
// (fixed is 1 for the step a decoding request sees, itself included, 0 for the step an arrival finds);
// lens are the prompt law's lengths.
//
// w is the weight of Poisson arrivals against evenly spaced ones (the arrivals' squared coefficient of
// variation, at most one): evenly spaced arrivals overlap fewer others, a request of a loop with m
// decoding meeting 2 sum_j max(0, 1 - j/m) others over its decode (evenOthers) and none below m = 1.
func (l Load) openAt(p Pricer, rate, fixed, m float64, pl promptLaw, w float64) openStep {
	lens := pl.lens
	n := fixed + m
	ctx := l.PromptMean + l.OutputMean/2
	left := l.budget(n)
	var s openStep
	nd := n
	if l.NoMix {
		nd = 0 // a prompt step carries no decoding request: its whole price is the prompt's
	}
	price := func(tokens, computed float64) float64 {
		return p.Seconds(StepShape{NDec: nd, DecTokens: nd * (1 + l.DraftTokens), CtxDecSum: nd * ctx,
			NPre: 1, PreTokens: tokens, PreCtxSum: float64(tokens * (computed + tokens/2))})
	}
	decOf := func(b float64) float64 {
		if b <= 0 {
			return 0
		}
		return p.Seconds(StepShape{NDec: b, DecTokens: b * (1 + l.DraftTokens), CtxDecSum: b * ctx})
	}
	even := m
	if fixed > 0 {
		even = evenOthers(m)
	}
	if w < 1 {
		s.dec = (1 - w) * decOf(fixed+even)
	}
	if w == 0 {
	} else if m > 0 && m < poissonBelow {
		// E[dec(fixed + K)], K Poisson with mean m; a step with no request decoding is no step (for
		// fixed 0 the law is of the steps run, given at least one decodes).
		pk := fpmath.Exp(-m)
		var sum, mass float64
		for k := 0; k < 4*poissonBelow; k++ {
			if k > 0 {
				pk *= m / float64(k)
			}
			if b := fixed + float64(k); b > 0 {
				sum += float64(pk * decOf(b))
				mass += pk
			}
		}
		if mass > 0 {
			s.dec += w * sum / mass
		}
	} else {
		s.dec += float64(w * decOf(n))
	}
	base := s.dec
	if l.NoMix {
		base = 0
	}
	k := float64(len(lens))
	for i, L := range lens {
		L = math.Max(L, 1)
		c0 := 0.0 // the prompt's prefix the engine holds in its prefix cache: computed, not prefilled
		if i < len(pl.cached) {
			c0 = pl.cached[i]
		}
		var cs []float64
		for done := c0; done < c0+L-1e-9; done += left {
			cs = append(cs, price(math.Min(left, c0+L-done), done))
		}
		g := 0.0
		for _, c := range cs {
			g += math.Max(c-base, 0)
		}
		s.chunks = append(s.chunks, cs)
		s.first = append(s.first, math.Max(cs[0]-base, 0))
		s.work += g / k
		s.work2 += g * g / k
		s.passes += float64(len(cs)) / k
	}
	s.rho = rate * s.work
	if w < 1 && s.rho < 1 {
		// Evenly spaced, the prompts that arrive while a request decodes for T are the whole gaps in T:
		// none when it decodes for less than a gap.
		dl := math.Max((l.OutputMean-1)/l.AcceptLen, 1e-9)
		x := rate * dl * s.dec / (1 - s.rho)
		frac := 0.0
		if x >= 1 {
			frac = math.Floor(x) / x
		}
		s.rho *= w + float64((1-w)*frac)
	}
	if s.dec > 0 {
		s.ts = s.dec / math.Max(1-s.rho, 1e-3)
	}
	s.tokenLoad = rate * s.stepOr() * l.PromptMean / left
	return s
}

// stepOr is the mean step, or with no decoding request the prompt work alone (a pool that steps
// only prompts).
func (s openStep) stepOr() float64 {
	if s.ts > 0 {
		return s.ts
	}
	return s.work
}

// evenOthers is the mean count of other requests a request meets over its decode when requests arrive
// evenly spaced and m decode at a time (each decoding for m gaps): the one j gaps before or after it
// overlaps 1 - j/m of its decode.
func evenOthers(m float64) float64 {
	k := math.Floor(m)
	if k < 1 {
		return 0
	}
	return 2 * (k - k*(k+1)/(2*m))
}

// law is a discrete distribution, its weights summing to one.
type law []sample

// lawPoints is the most points a law keeps: a sum or mixture is compressed to this many quantiles.
const lawPoints = 64

// compress keeps a law to lawPoints points of equal mass, each the mean of its share (so the mean is
// kept exactly).
func (a law) compress() law { return a.compressTo(lawPoints) }

// compressTo keeps a law to n points of equal mass, each the mean of its share.
func (a law) compressTo(n int) law {
	lawPoints := n
	if len(a) <= lawPoints {
		return a
	}
	out := append(law(nil), a...)
	sort.Slice(out, func(i, j int) bool { return out[i].v < out[j].v })
	var total float64
	for _, x := range out {
		total += x.w
	}
	res := make(law, 0, lawPoints+1)
	step := total / float64(lawPoints)
	var sum, mass float64
	for _, x := range out {
		w := x.w
		for w > 1e-300 {
			take := math.Min(w, step-mass)
			sum += float64(take * x.v)
			mass += take
			w -= take
			if mass >= step*(1-1e-12) {
				res = append(res, sample{sum / mass, mass / total})
				sum, mass = 0, 0
			}
		}
	}
	if mass > 1e-15*total {
		res = append(res, sample{sum / mass, mass / total})
	}
	return res
}

// plus is the law of the sum of two independent variables.
func (a law) plus(b law) law {
	out := make(law, 0, len(a)*len(b))
	for _, x := range a {
		for _, y := range b {
			if w := x.w * y.w; w > 0 {
				out = append(out, sample{x.v + y.v, w})
			}
		}
	}
	return out.compress()
}

// shift adds c to every value.
func (a law) shift(c float64) law {
	out := make(law, len(a))
	for i, x := range a {
		out[i] = sample{x.v + c, x.w}
	}
	return out
}

// scale multiplies every value by c.
func (a law) scale(c float64) law {
	out := make(law, len(a))
	for i, x := range a {
		out[i] = sample{x.v * c, x.w}
	}
	return out
}

func (a law) mean() float64 {
	var m float64
	for _, x := range a {
		m += float64(x.v * x.w) // rounded: no FMA, same bits on every architecture
	}
	return m
}

// expLaw is zero with probability 1 - p and else exponential, so that its mean is mean.
func expLaw(p, mean float64) law {
	if p <= 0 || mean <= 0 {
		return law{{0, 1}}
	}
	p = math.Min(p, 1)
	out := law{{0, 1 - p}}
	const n = 16
	// the mean of the exponential over each of n equal slices of its mass: the integral of its
	// quantile -ln(1-u) from a to 1 is (1-a)(1 - ln(1-a))
	tail := func(a float64) float64 {
		if a >= 1 {
			return 0
		}
		return float64((1 - a) * (1 - fpmath.Log(1-a)))
	}
	for k := 0; k < n; k++ {
		a, b := float64(k)/n, float64(k+1)/n
		out = append(out, sample{(tail(a) - tail(b)) * n * mean / p, p / n})
	}
	return out
}

// uniformLaw is uniform on [0, s].
func uniformLaw(s float64) law {
	const n = 8
	out := make(law, n)
	for k := range out {
		out[k] = sample{s * (float64(k) + 0.5) / n, 1.0 / n}
	}
	return out
}

// convolutions holds the k-fold sums of one law, built as they are asked for.
type convolutions struct {
	one    law
	powers []law
}

func (c *convolutions) power(k int) law {
	if len(c.powers) == 0 {
		c.powers = append(c.powers, law{{0, 1}})
	}
	for len(c.powers) <= k {
		c.powers = append(c.powers, c.powers[len(c.powers)-1].plus(c.one))
	}
	return c.powers[k]
}

// compound is the law of the sum of a Poisson count with mean mu of independent draws from c.one.
func (c *convolutions) compound(mu float64) law {
	if mu <= 0 {
		return law{{0, 1}}
	}
	const most = 24
	pk := fpmath.Exp(-mu)
	out := law{{0, pk}}
	acc := pk
	for k := 1; k <= most && 1-acc > 1e-4; k++ {
		pk = float64(pk * (mu / float64(k)))
		w := pk
		if k == most || 1-acc-pk <= 1e-4 {
			w = 1 - acc // the tail folded into the last count
		}
		for _, x := range c.power(k) {
			out = append(out, sample{x.v, float64(w * x.w)})
		}
		acc += pk
	}
	return out.compress()
}

// SolveOpen answers one pool under an open loop. The Load's Clients is ignored (the arrivals are not
// a loop); its Requests is the measured requests.
func SolveOpen(l Load, o Open, p Pricer) (Result, error) {
	r, _, err := SolveOpenByLength(l, o, p)
	return r, err
}

// SolveOpenByLength is SolveOpen with, beside the Result, each prompt length's mean time to first
// token (in the order of o.Prompts).
func SolveOpenByLength(l Load, o Open, p Pricer) (Result, []float64, error) {
	v := l
	v.Clients = 1
	v.Requests = math.Max(v.Requests, 1)
	if err := v.Validate(); err != nil {
		return Result{}, nil, err
	}
	if !(o.Rate > 0) || math.IsInf(o.Rate, 0) || o.Span < 0 || o.ArrivalSCV < 0 {
		return Result{}, nil, errors.New("estimate: an open loop needs a positive finite rate, a non-negative span and spread")
	}
	lens := o.Prompts
	if len(lens) == 0 {
		lens = []float64{v.PromptMean}
	}
	if len(o.Cached) > 0 && len(o.Cached) != len(lens) {
		return Result{}, nil, errors.New("estimate: an open loop's cached prefixes must be one per prompt length")
	}
	pl := promptLaw{lens, o.Cached}
	if len(o.Host) > 0 && len(o.Host) != len(lens) {
		return Result{}, nil, errors.New("estimate: an open loop's host demands must be one per prompt length")
	}
	l = v
	rate := o.Rate
	nlen := float64(len(lens))
	D := math.Max((l.OutputMean-1)/l.AcceptLen, 1e-9)
	// The KV pool holds 0.9 of its tokens' worth of running requests at the mean context: the rest is
	// the decode growth, page rounding and the room retraction leaves.
	bound := math.Max(math.Min(math.Min(l.MaxSeqs, l.TokenBudget), 0.9*l.KVTokens/(l.PromptMean+l.OutputMean/2)), 1)
	if o.MaxRunning > 0 {
		bound = math.Max(math.Min(bound, o.MaxRunning), 1)
	}
	// The pool's capacity: its completion rate with the running set full (each request its D decode
	// steps at that batch, the steps lengthened by the prompt work), and the rate at which prompt work
	// fills every step.
	capRate := math.Inf(1)
	held := bound
	self := 1.0            // the arriving request, which decodes in the steps after its prefill
	if l.OutputMean <= 1 { // requests that sample only their first token (a pair's prefill node) never decode
		held, self = 0, 0
	}
	if full := l.openAt(p, 0, held, 0, pl, 1); full.work > 0 || full.dec > 0 {
		// n requests decode D steps of dec each, and the n prompts' work in between: n / (D dec + n G)
		capRate = bound / (float64(D*full.dec) + float64(bound*full.work))
		if full.work > 0 {
			capRate = math.Min(capRate, 0.98/full.work)
		}
	}
	eff := math.Min(rate, capRate)  // the rate the pool sustains
	pw := math.Min(o.ArrivalSCV, 1) // the weight of Poisson arrivals against evenly spaced ones
	saturated := rate > capRate*(1+1e-9)
	// Little's law for the decoding requests: m = eff x D x step(1 + m), by bisection on [0, bound - 1].
	f := func(m float64) float64 {
		return float64(float64(eff*D)*l.openAt(p, eff, self, math.Min(m, bound-1), pl, pw).ts) - m
	}
	lo, hi := 0.0, math.Max(bound-1, 0)
	if held == 0 { // no request decodes: the decode batch is empty
		hi = 0
	}
	if f(hi) > 0 {
		lo = hi
	} else {
		for i := 0; i < 60; i++ {
			mid := 0.5 * (lo + hi)
			if f(mid) > 0 {
				lo = mid
			} else {
				hi = mid
			}
		}
	}
	m := 0.5 * (lo + hi)
	seen := math.Min(1+m, bound)
	s := l.openAt(p, eff, self, seen-1, pl, pw)
	sm := l.openAt(p, eff, 0, m, pl, pw) // the steps an arriving prompt finds: the others decoding

	// What a chunk adds to a step (its marginal price; with no mixing, its whole step), over the
	// lengths' chunks; and what a prompt adds to the step it shares with others, its first chunk's.
	base := sm.dec
	if l.NoMix {
		base = 0
	}
	var chunkAdd, firstAdd law
	for i := range sm.chunks {
		for _, c := range sm.chunks[i] {
			chunkAdd = append(chunkAdd, sample{math.Max(c-base, 0), 1 / nlen / float64(len(sm.chunks[i]))})
		}
		firstAdd = append(firstAdd, sample{sm.first[i], 1 / nlen})
	}
	chunks := &convolutions{one: chunkAdd.compress()}
	firsts := &convolutions{one: firstAdd.compress()}
	// The law of a step the pool runs: a decode-only step with the chunks that arrived during the one
	// before, a Poisson count; the step a Poisson arrival finds is that law biased by length.
	stepLaw := chunks.compound(eff * sm.passes * sm.stepOr()).shift(sm.dec)
	var found law
	if tot := stepLaw.mean(); tot > 0 {
		for _, x := range stepLaw {
			found = append(found, sample{x.v, x.v * x.w / tot})
		}
	}
	found = found.compressTo(16) // the step found is summed with three more laws: a coarse law keeps it cheap
	lagLaw := stepLaw.compressTo(16).scale(l.hostLag())
	// A Poisson arrival finds the pool busy with the time-average probability that some request is
	// there, decoding or prefilling.
	// A prompt's own steps carry the others decoding, not the prompt itself (it decodes after them).
	ownMean := 0.0
	for i := range lens {
		ownMean += sumOf(sm.chunks[i]) / nlen
	}
	inSystem := m + float64(eff*ownMean) // the requests in the pool, by Little
	// The time from reaching the engine to the first token seen, for each prompt length: the rest of
	// the step found, the prompt's own steps with the company that arrived in the step found, and the
	// step after its last. An idle pool steps it at once, alone, with nothing after it to wait for.
	lag := l.hostLag()
	busyP := 1 - fpmath.Exp(-inSystem) // Poisson arrivals: the time-average chance some request is there
	if len(found) == 0 {
		busyP = 0
	}
	gap := 1 / eff
	engine := make([]law, len(lens))
	for i := range lens {
		own := sumOf(sm.chunks[i])
		var mix law
		// Poisson arrivals: the step found, the company that arrived in it, the step after (one the
		// pool runs, its law the steps' own).
		for _, x := range found {
			comp := firsts.compound(eff * x.v)
			t := uniformLaw(x.v).plus(comp.shift(own)).plus(lagLaw)
			for _, y := range t {
				mix = append(mix, sample{y.v, pw * busyP * x.w * y.w})
			}
		}
		mix = append(mix, sample{own, pw * (1 - busyP)})
		// Evenly spaced arrivals: a request that leaves before the next arrives leaves it alone; else
		// the next arrives in a decode-only step when its prompt step ended a gap before, and the step
		// after its own is one too. Arrivals closer than their steps are taken as Poisson.
		if pw < 1 {
			var even law
			switch {
			case inSystem < 1 || len(found) == 0:
				even = law{{own, 1}}
			case gap >= sm.dec+own:
				even = uniformLaw(sm.dec).shift(own + float64(lag*sm.dec))
			default:
				for _, x := range found {
					comp := firsts.power(int(math.Floor(eff * x.v)))
					for _, y := range uniformLaw(x.v).plus(comp.shift(own)).plus(lagLaw) {
						even = append(even, sample{y.v, x.w * y.w})
					}
				}
			}
			for _, y := range even {
				mix = append(mix, sample{y.v, (1 - pw) * y.w})
			}
		}
		engine[i] = mix.compress()
	}
	// Prompts that arrive faster than a step's budget carries wait for later steps: a queue served by
	// the steps (Kingman's approximation, the arrivals' spread and the prompts' own).
	cs2 := 0.0
	if l.PromptMean > 0 {
		cs2 = (l.PromptSD / l.PromptMean) * (l.PromptSD / l.PromptMean)
	}
	rhoT := math.Min(sm.tokenLoad, 0.98)
	wait := 0.0
	if rhoT > 0 && !l.Ablate.NoHostLag {
		wait = (o.ArrivalSCV + cs2) / 2 * rhoT / (1 - rhoT) * sm.stepOr()
	}
	// The host: each length's uncontended delay and its service at the admission queue, c servers in
	// arrival order (Erlang's C formula for the chance to wait, the service's spread by Kingman's factor).
	host := o.Host
	if len(host) == 0 {
		host = make([]HostPart, len(lens))
		for i := range host {
			host[i] = HostPart{Service: l.admissionService()}
		}
	}
	var es, es2 float64
	for _, h := range host {
		es += h.Service / nlen
		es2 += h.Service * h.Service / nlen
	}
	admitWait, admitP := 0.0, 0.0
	if l.AdmissionServers > 0 && es > 0 {
		admitP, admitWait = erlangC(l.AdmissionServers, eff, es)
		admitWait *= es2 / (es * es) / 2 // Kingman's (1 + cs^2) / 2, with 1 + cs^2 = E[S^2] / E[S]^2
	}
	// Past capacity the requests wait in arrival order for the pool's rate: the i-th of N, arriving at
	// i / rate and admitted at i / capRate, waits i (1/capRate - 1/rate); uniform over the requests.
	backlogMax := 0.0
	if saturated {
		backlogMax = l.Requests * (1/capRate - 1/rate)
	}
	shared := expLaw(admitP, admitWait).plus(expLaw(rhoT, wait))
	if backlogMax > 0 {
		shared = shared.plus(uniformLaw(backlogMax))
	}
	var dist law
	byLength := make([]float64, len(host))
	for i, h := range host {
		c := l.PreEngine + h.Delay + h.Service + l.TokenHost
		byLength[i] = c + engine[i].mean() + shared.mean()
		for _, x := range engine[i].plus(shared) {
			dist = append(dist, sample{c + x.v, x.w / nlen})
		}
	}
	ttft := dist.mean()
	st := State{M: m, U: eff * ownMean, Lambda: eff, PrefillTime: wait + ownMean,
		StepDec: s.dec, StepMix: s.dec + s.work/math.Max(s.passes, 1), Step: s.ts, Passes: s.passes, Decodes: D, Cap: bound,
		Phi: math.Min(eff*s.passes*s.ts, 1), A: admitWait, Chunk: math.Min(l.budget(seen), l.PromptMean)}
	if saturated {
		st.Q = (rate - capRate) * l.Requests / rate / 2 // the mean backlog over the trace, by Little
	}
	res := Result{State: st, TTFTMean: ttft, TPOTMean: s.ts / l.AcceptLen, DecodeStep: s.dec}
	res.TTFTP90, res.TTFTP95, res.TTFTP99, res.TTFTMax = quantile(dist, 0.9), quantile(dist, 0.95), quantile(dist, 0.99), quantile(dist, 1)
	// A request's time per output token: its D steps take D dec plus the prompt work that arrives while
	// it decodes, a compound Poisson amount (variance rate x T x E[G^2], each unit of it lengthening the
	// time by 1 / (1 - rho)); with speculation each step also emits a random number of tokens. Normal.
	T := D * s.ts
	sd := math.Sqrt(eff*T*s.work2) / math.Max(1-s.rho, 1e-3) / (D * l.AcceptLen)
	rel := sd / math.Max(res.TPOTMean, 1e-300)
	spec := specSD(l.DraftTokens, l.AcceptLen) / (l.AcceptLen * math.Sqrt(math.Max(D, 1)))
	res.TPOTP90 = res.TPOTMean * (1 + float64(z90*math.Sqrt(float64(rel*rel)+float64(spec*spec))))
	// The window runs from the first arrival to the last completion: the arrivals' span, or the pool's
	// time to complete them past capacity, and the last request's own time in the system.
	// The last request decodes as the others drain: no prompt arrives after it, and the batch falls
	// from the m it met to none, half of it on average.
	drain := l.openAt(p, 0, self, m/2, pl, pw)
	e2e := ttft - backlogMax/2 + float64((l.OutputMean-1)*drain.ts)/l.AcceptLen + l.CompletionHost
	span := o.Span
	if saturated {
		span = math.Max(span, (l.Requests-1)/capRate)
	}
	res.Duration = span + e2e
	res.Throughput = l.Requests * (l.PromptMean + l.OutputMean) / res.Duration
	return res, byLength, nil
}

func sumOf(a []float64) float64 {
	var s float64
	for _, x := range a {
		s += x
	}
	return s
}

// erlangC is the chance an arrival waits at an M/M/c queue with arrival rate lam and service time s,
// and its mean wait; a load at or past the servers is held at 0.98 of them, so a saturated queue
// waits a bounded multiple of the service.
func erlangC(c int, lam, s float64) (float64, float64) {
	a := lam * s // offered load in servers
	rho := a / float64(c)
	if rho >= 0.98 {
		rho = 0.98
		a = rho * float64(c)
	}
	b := 1.0 // Erlang B by recursion, then C
	for k := 1; k <= c; k++ {
		b = float64(a*b) / (float64(k) + float64(a*b))
	}
	pc := b / (1 - float64(rho*(1-b)))
	return pc, pc * s / (float64(c) * (1 - rho))
}
