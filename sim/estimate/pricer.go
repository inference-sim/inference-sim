package estimate

import (
	"math"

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
	return a + frac*(p.whole(s, int(lo)+1)-a)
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
		k.preComputed = int(math.Round(s.PreCtxSum / s.NPre / float64(k.preTokens)))
		k.prePrompt = k.preComputed + k.preTokens
	}
	if v, ok := p.memo[k]; ok {
		return float64(v) / 1e6
	}
	reqs := make([]kernel.ReqShape, 0, n+k.nPre)
	for i := 0; i < n; i++ {
		reqs = append(reqs, kernel.ReqShape{Scheduled: max(k.decWidth, 1), Computed: k.decCtx - 1, PromptLen: k.decPrompt})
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
