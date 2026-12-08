package estimate

import (
	"fmt"
	"math"

	"github.com/inference-sim/inference-sim/sim/fpmath"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
)

// ShapeTicks prices one step given in the kernel's request shapes, in microseconds: the pool's
// own cost model, as the engine prices a step it runs (for vLLM, kernelmodel.Model.StepTimeOfShapes).
// It is supplied by the command from the deployment it resolved, so the estimate evaluator reads
// the same coefficients as run and replay (VAL-17 way (a)).
type ShapeTicks func(reqs []kernel.ReqShape) int64

// KernelPricer prices a step at the mean state with the pool's cost model. A mean state has
// fractional counts; the kernel prices whole requests. The pricer prices the two whole batches
// around the mean decode batch and interpolates linearly between them, so the price is
// continuous in m and equals the kernel's price at every whole m. Each whole batch is priced
// once: the memo is keyed by every input of the shapes it builds, and the kernel is a pure
// function of its shapes and its data (§8.11), so a memo changes no price.
type KernelPricer struct {
	ticks ShapeTicks
	memo  map[shapeKey]int64
	// Calls and Priced count the prices asked for and the kernel calls made, for the speed report.
	Calls, Priced int
}

// NewKernelPricer returns a pricer over the pool's cost model.
func NewKernelPricer(t ShapeTicks) *KernelPricer {
	return &KernelPricer{ticks: t, memo: map[shapeKey]int64{}}
}

// shapeKey is every input of a whole batch the pricer builds: the decode requests, their verify
// width and context, and the prompts it packs, each with its chunk, prior context and prompt.
type shapeKey struct {
	nDec, decWidth, decCtx, decPrompt       int
	nPre, preTokens, preComputed, prePrompt int
}

// Seconds implements Pricer.
func (p *KernelPricer) Seconds(s StepShape) float64 {
	p.Calls++
	lo := math.Floor(s.NDec)
	frac := s.NDec - lo
	a := p.whole(s, int(lo))
	if frac == 0 {
		return a
	}
	return a + float64(frac*(p.whole(s, int(lo)+1)-a))
}

// whole prices the batch of n decoding requests at the shape's per-request width and context,
// plus its prefill chunk when it carries one.
func (p *KernelPricer) whole(s StepShape, n int) float64 {
	k := shapeKey{nDec: n}
	if s.NDec > 0 {
		k.decWidth = int(math.Round(s.DecTokens / s.NDec))
		ctx := int(math.Round(s.CtxDecSum / s.NDec))
		k.decCtx, k.decPrompt = ctx, ctx
	}
	if s.NPre > 0 {
		k.nPre = max(int(math.Round(s.NPre)), 1)
		k.preTokens = max(int(math.Round(s.PreTokens/s.NPre)), 1)
		// PreCtxSum / PreTokens is the mean context of a prompt token: the context already computed plus half the chunk.
		k.preComputed = max(int(math.Round(s.PreCtxSum/s.NPre/float64(k.preTokens)-float64(k.preTokens)/2)), 0)
		k.prePrompt = k.preComputed + k.preTokens
	}
	if v, ok := p.memo[k]; ok && memoOn {
		return float64(v) / 1e6
	}
	reqs := make([]kernel.ReqShape, 0, n+k.nPre)
	for i := 0; i < n; i++ {
		// A decoding request has computed its whole prompt (PromptLen <= Computed), as the engine states it: the
		// kernel prices a step of such requests alone as a decode-only step, with an overlay's decode-step factor.
		reqs = append(reqs, kernel.ReqShape{Scheduled: max(k.decWidth, 1), Computed: max(k.decCtx-1, 0), PromptLen: max(k.decCtx-1, 0)})
	}
	for i := 0; i < k.nPre; i++ { // the prompts the step packs, each with its chunk
		reqs = append(reqs, kernel.ReqShape{Scheduled: k.preTokens, Computed: k.preComputed, PromptLen: k.prePrompt})
	}
	var v int64
	if len(reqs) > 0 {
		v = p.ticks(reqs)
	}
	p.Priced++
	p.memo[k] = v
	return float64(v) / 1e6
}

// LinearPricer prices a step by a fitted law: a decode-only step costs A + B nDec + D context, and
// a step that carries a prefill chunk adds F + C tokens of the chunk. It stands for a law fitted
// to the kernel's own prices in the ablation that asks what the shared kernel buys over a fitted law.
type LinearPricer struct{ A, B, C, D, F float64 }

// Seconds implements Pricer.
func (p LinearPricer) Seconds(s StepShape) float64 {
	v := p.A + float64(p.B*s.NDec) + float64(p.D*s.CtxDecSum)
	if s.NPre > 0 {
		v += float64(p.F*s.NPre) + float64(p.C*s.PreTokens)
	}
	return v
}

// FitLinear fits a LinearPricer to the kernel's prices of the given decode batches, per-request
// contexts and prefill chunks (every combination), by least squares in two stages: the decode-only
// steps give A, B and D; the excess of the chunk-carrying steps over that gives F and C.
func FitLinear(ticks ShapeTicks, batches []int, contexts []int, chunks []int) LinearPricer {
	p := NewKernelPricer(ticks)
	var x [][]float64
	var y []float64
	for _, n := range batches {
		for _, ctx := range contexts {
			s := StepShape{NDec: float64(n), DecTokens: float64(n), CtxDecSum: float64(n * ctx)}
			x = append(x, []float64{1, s.NDec, s.CtxDecSum})
			y = append(y, p.Seconds(s))
		}
	}
	d := leastSquares(x, y)
	fit := LinearPricer{A: d[0], B: d[1], D: d[2]}
	x, y = nil, nil
	for _, n := range batches {
		for _, ctx := range contexts {
			for _, c := range chunks {
				s := StepShape{NDec: float64(n), DecTokens: float64(n), CtxDecSum: float64(n * ctx), NPre: 1, PreTokens: float64(c), PreCtxSum: float64(c) * float64(c) / 2}
				x = append(x, []float64{1, s.PreTokens})
				y = append(y, p.Seconds(s)-fit.Seconds(StepShape{NDec: s.NDec, CtxDecSum: s.CtxDecSum}))
			}
		}
	}
	e := leastSquares(x, y)
	fit.F, fit.C = e[0], e[1]
	return fit
}

// leastSquares solves the normal equations of min |X b - y|^2 by Gaussian elimination.
func leastSquares(x [][]float64, y []float64) []float64 {
	k := len(x[0])
	m := make([][]float64, k)
	for a := range m {
		m[a] = make([]float64, k+1)
	}
	for i, r := range x {
		for a := 0; a < k; a++ {
			for b := 0; b < k; b++ {
				m[a][b] += float64(r[a] * r[b])
			}
			m[a][k] += float64(r[a] * y[i])
		}
	}
	for c := 0; c < k; c++ {
		piv := c
		for r := c + 1; r < k; r++ {
			if math.Abs(m[r][c]) > math.Abs(m[piv][c]) {
				piv = r
			}
		}
		m[c], m[piv] = m[piv], m[c]
		if m[c][c] == 0 {
			continue
		}
		for r := 0; r < k; r++ {
			if r != c {
				f := m[r][c] / m[c][c]
				for j := c; j <= k; j++ {
					m[r][j] -= float64(f * m[c][j])
				}
			}
		}
	}
	out := make([]float64, k)
	for c := 0; c < k; c++ {
		if m[c][c] != 0 {
			out[c] = m[c][k] / m[c][c]
		}
	}
	return out
}

// StepSeconds prices one step the engine forms: decoding requests of decodeContext tokens each, and
// `prompts` prompts of promptTokens new tokens each, with priorContext tokens of prior context each, beside them
// (engine.StepPricer). It is the engine's own price, so an engine whose cost model the evaluator has
// no type for is priced the same way as one it has.
type StepSeconds func(decoding, decodeContext, prompts, promptTokens, priorContext int) (float64, error)

// EnginePricer prices a step at the mean state through the engine's own step price: the two whole
// decode batches around the mean are priced and interpolated, as KernelPricer does, each shape asked
// of the engine once. The prompts a step packs are asked as that many prompts of their mean length. A price the engine refuses is remembered (Err) and priced as zero, so the
// caller drops the answer.
type EnginePricer struct {
	price StepSeconds
	// scale is the busiest data-parallel rank's share of the group's load over its even share (1 when
	// the ranks are even): the group's lockstep step is priced by its busiest rank, and the engine
	// splits what it is asked evenly, so the decoding requests and the prompts asked are scaled by it.
	scale float64
	memo  map[shapeKey]float64
	err   error
	// Pool is the engine's KV pool in tokens (0 for none stated): a step that would hold more tokens than the pool allows is the
	// step of the batch the pool does hold, as the engine itself runs a KV-bound loop, so it is priced at that batch.
	Pool float64
	// MaxDec is the most decoding requests the engine runs at once (0 for none stated): the pricer asks the engine at nodes of the
	// decode batch above the mean, and a node above what the engine admits is the step of the batch it does admit.
	MaxDec float64
	// Calls and Priced count the prices asked for and the engine's prices made.
	Calls, Priced int
}

// NewEnginePricer returns a pricer over the engine's step price.
func NewEnginePricer(f StepSeconds) *EnginePricer {
	return &EnginePricer{price: f, scale: 1, memo: map[shapeKey]float64{}}
}

// NewGroupPricer is NewEnginePricer for a data-parallel group whose busiest rank carries imbalance
// times the even share of its load (the engine summary's Imbalance, at least 1).
func NewGroupPricer(f StepSeconds, imbalance float64) *EnginePricer {
	p := NewEnginePricer(f)
	p.scale = math.Max(imbalance, 1)
	return p
}

// Err is the first price the engine refused, nil if none.
func (p *EnginePricer) Err() error { return p.err }

// Seconds implements Pricer.
func (p *EnginePricer) Seconds(s StepShape) float64 {
	p.Calls++
	if p.scale != 1 {
		s.NDec *= p.scale
		s.DecTokens *= p.scale
		s.CtxDecSum *= p.scale
		s.NPre *= p.scale
		s.PreTokens *= p.scale
		s.PreCtxSum *= p.scale
	}
	lo := math.Floor(s.NDec)
	frac := s.NDec - lo
	a := p.whole(s, int(lo))
	if frac == 0 {
		return a
	}
	return a + float64(frac*(p.whole(s, int(lo)+1)-a))
}

// whole prices n decoding requests with the step's prompts. Asking the engine costs a twin built and
// warmed to n decoding requests, which grows with n, so the form asks on a grid and interpolates:
// the decode-only step at nodes a third of a doubling apart (what sets a request's time per token),
// and what the prompts add at coarser nodes of the decode batch and of the prompts packed, each
// linear between them. The step times of the engines this prices are smooth at that scale.
func (p *EnginePricer) whole(s StepShape, n int) float64 {
	ctx := 0
	if s.NDec > 0 {
		ctx = int(math.Round(s.CtxDecSum / s.NDec))
	}
	v := p.decodeOnly(n, ctx)
	if s.NPre > 0 && s.PreTokens > 0 {
		prompts := max(int(math.Round(s.NPre)), 1)
		ptoks := max(int(math.Round(s.PreTokens/s.NPre)), 1)
		// PreCtxSum / PreTokens is a prompt token's mean context: the context already computed plus half the chunk.
		prior := max(int(math.Round(s.PreCtxSum/s.PreTokens-float64(ptoks)/2)), 0)
		v += p.increment(n, ctx, prompts, ptoks, prior)
	}
	return v
}

// decodeOnly is the decode-only step of n requests at a context, interpolated between the engine's
// price at the nodes of n.
func (p *EnginePricer) decodeOnly(n, ctx int) float64 {
	if n <= 0 {
		return 0
	}
	lo, hi := nodeAround(n, 3)
	a := p.ask(lo, ctx, 0, 0, 0)
	if lo == hi {
		return a
	}
	return a + float64(float64(n-lo)/float64(hi-lo)*(p.ask(hi, ctx, 0, 0, 0)-a))
}

// increment is what `prompts` prompts of ptoks tokens add to a step of n decoding requests: the
// step with them less the step without, at nodes of n a doubling twice apart and of the prompts
// packed a doubling apart, interpolated between them.
func (p *EnginePricer) increment(n, ctx, prompts, ptoks, prior int) float64 {
	at := func(nn, pp int) float64 {
		if pp <= 0 {
			return 0
		}
		with := p.ask(nn, ctx, pp, ptoks, prior)
		if nn == 0 {
			return with
		}
		return with - p.ask(nn, ctx, 0, 0, 0)
	}
	byPrompts := func(nn int) float64 {
		lo, hi := nodeAround(prompts, 1)
		a := at(nn, lo)
		if lo == hi {
			return a
		}
		return a + float64(float64(prompts-lo)/float64(hi-lo)*(at(nn, hi)-a))
	}
	if n <= 0 {
		return byPrompts(0)
	}
	lo, hi := nodeAround(n, 0.5)
	if lo < 4 && lo > 0 {
		lo = 0
	}
	a := byPrompts(lo)
	if lo == hi {
		return a
	}
	return a + float64(float64(n-lo)/float64(hi-lo)*(byPrompts(hi)-a))
}

// nodeAround returns the nodes of the geometric grid with `per` nodes per doubling (at least one
// integer apart) on either side of n: lo <= n <= hi, equal when n is a node.
func nodeAround(n int, per float64) (lo, hi int) {
	if n <= 1 {
		return n, n
	}
	step := fpmath.Pow(2, 1/per)
	node := 1.0
	lo = 1
	for {
		next := math.Max(math.Ceil(node*step), node+1)
		if int(next) > n {
			return lo, int(next)
		}
		lo, node = int(next), next
		if lo == n {
			return lo, lo
		}
	}
}

// ask is the engine's price of one whole shape, asked once.
func (p *EnginePricer) ask(n, ctx, prompts, ptoks, prior int) float64 {
	if p.MaxDec >= 1 && n > int(math.Ceil(p.MaxDec)) {
		n = int(math.Ceil(p.MaxDec))
	}
	if p.Pool > 0 {
		if need := float64(n*ctx + prompts*(prior+ptoks)); need > 0.9*p.Pool {
			f := 0.9 * p.Pool / need
			if n > 0 {
				n = max(int(float64(n)*f), 1)
			}
			if prompts > 0 {
				prompts = max(int(float64(prompts)*f), 1)
			}
		}
	}
	k := shapeKey{nDec: n, decCtx: ctx, nPre: prompts, preTokens: ptoks, preComputed: prior}
	if n == 0 && prompts == 0 {
		return 0
	}
	if v, ok := p.memo[k]; ok && memoOn {
		return v
	}
	v, err := p.price(n, ctx, prompts, ptoks, prior)
	if err != nil && p.err == nil {
		p.err = fmt.Errorf("%d decoding at a context of %d with %d prompts of %d tokens after %d: %w", n, ctx, prompts, ptoks, prior, err)
	}
	p.Priced++
	p.memo[k] = v
	return v
}
