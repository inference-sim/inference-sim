package estimate

// The modulated time per output token. The open-loop form takes the prompts of an open loop to arrive
// independently of the requests decoding, so a decoding request's step is priced at the batch and the
// prompt work of the time average. An agentic replay's arrivals are not independent of its decoders:
// sessions fan out and recycle, so prompts arrive in bursts, in the stretches where many requests decode,
// and the steps the decoding requests meet are longer than the independent form says: a long step with a
// prompt chunk carries many decoders, a short decode-only step few, and the step a request-step meets, on
// average, weighs the steps by their decoders. The replay's own driver states the time series, so the form
// is evaluated slice by slice on it. In a slice of length h where n requests decode on average, a decoding
// request's step is the open form's step with itself and the others it meets (the count weighed by itself,
// whatever its spread; the same pricing, the same prompt law), lengthened by the prompt work the engine does in the slice: dec / (1 - rho), rho the share of the slice's time in prompt
// chunks. The prompt work that arrives in a slice (each prompt's own work, its marginal chunk price at that
// batch) is a queue the engine serves at the share psi of its time that a full chunk step spends on the
// chunk, so a burst is served over the slices after it and rho never passes psi:
//
//	rho_i = min(psi, (B_i + W_i) / h),    B_{i+1} = B_i + W_i - rho_i h.
//
// A decoding request takes one step per step(t) seconds, so the requests' steps in the window number
// the integral of n(t) / step(t) dt over the n(t) h seconds they decode, and the mean step a request
// meets is the decode time over the steps. The time per output token is that step over the tokens a step
// emits (the token-weighted mean, which the run's inter-token latency is). With a constant series of
// work below psi the answer is the independent form's.

import "math"

// Modulation is an open loop's own time series: slices of equal length from the window's start.
type Modulation struct {
	Slice    float64   // the length of a slice, seconds
	Sends    []Send    // the prompts that reach the engine, in order of arrival
	Decoding []float64 // the requests decoding, averaged over each slice
	// DecodingSq is the time average of the square of that count in each slice: the count a decoding request meets is
	// weighed by itself (a request is among the n that decode, not at a random instant), so besides itself it meets
	// DecodingSq / Decoding - 1 others on average, whatever the count's spread (a Poisson count's is its mean, a closed
	// loop's below it).
	DecodingSq []float64
}

// Send is a prompt reaching the engine: when (seconds from the window's start) and the tokens it prefills.
type Send struct{ At, Fresh float64 }

// valid says the series can be read.
func (m *Modulation) valid() bool {
	return m != nil && m.Slice > 0 && len(m.Decoding) > 0 && len(m.DecodingSq) == len(m.Decoding)
}

// Modulate states a solved open loop's time per output token on the loop's own time series, in place of the
// time average of the independent form: TPOTMean is then the time per token of the steps the decoding requests
// meet (modulated.go), its 90th percentile keeps its spread about the mean, and TPOTService keeps the
// independent form's, which a request's duration follows. It returns the Result unchanged and false when the
// series states no decoding request. l, o and p are the loop's, as SolveOpenByLength was given them.
func Modulate(l Load, o Open, p Pricer, r Result, m *Modulation) (Result, bool) {
	lens := o.Prompts
	if len(lens) == 0 {
		lens = []float64{l.PromptMean}
	}
	t, ok := l.modulatedTPOT(p, promptLaw{lens, o.Cached}, m)
	if !ok || !(r.TPOTMean > 0) {
		return r, false
	}
	r.TPOTService = r.TPOTMean
	r.TPOTP90 *= t / r.TPOTMean
	r.TPOTMean = t
	return r, true
}

// modulatedTPOT is the time per output token of the steps the decoding requests meet in the series, from
// the pricer; false when the series states no decoding request.
func (l Load) modulatedTPOT(p Pricer, pl promptLaw, m *Modulation) (float64, bool) {
	if !m.valid() || !(l.AcceptLen > 0) {
		return 0, false
	}
	var decodeTime, steps, backlog float64
	next := 0 // the first send not yet counted
	for i, n := range m.Decoding {
		others := 0.0
		if n > 0 {
			others = math.Max(m.DecodingSq[i]/n-1, 0)
		}
		s := l.openAt(p, 0, 1, others, pl, 1)
		if !(s.dec > 0) {
			return 0, false
		}
		// the prompt work that arrives in the slice, each prompt's by the tokens it prefills
		end := float64(i+1) * m.Slice
		var work float64
		g := s.gOf() // each length's marginal work at this slice's batch, taken once for the slice's prompts
		for ; next < len(m.Sends) && (m.Sends[next].At < end || i == len(m.Decoding)-1); next++ {
			work += workOf(g, pl.lens, m.Sends[next].Fresh)
		}
		psi := 0.0
		if f := s.fullChunk(); f > 0 {
			psi = f / (s.dec + f)
		}
		done := math.Min(backlog+work, float64(psi*m.Slice))
		backlog += work - done
		step := s.dec / (1 - done/m.Slice)
		decodeTime += float64(n * m.Slice)
		steps += float64(n * m.Slice / step)
	}
	if !(steps > 0) {
		return 0, false
	}
	return decodeTime / steps / l.AcceptLen, true
}

// gOf is each prompt length's marginal work at this step's batch: what its chunks add to the decode-only step.
func (s openStep) gOf() []float64 {
	base := s.dec
	g := make([]float64, len(s.chunks))
	for i, cs := range s.chunks {
		for _, c := range cs {
			g[i] += math.Max(c-base, 0)
		}
	}
	return g
}

// workOf is the marginal work of a prompt that prefills fresh tokens, given each of the law's lengths' work g:
// linear between the lengths, proportional below the first and held above the last.
func workOf(g, lens []float64, fresh float64) float64 {
	switch {
	case len(g) == 0:
		return 0
	case len(g) == 1 || fresh <= lens[0]:
		return g[0] * fresh / math.Max(lens[0], 1)
	case fresh >= lens[len(g)-1]:
		return g[len(g)-1]
	}
	for i := 1; i < len(g); i++ {
		if fresh <= lens[i] {
			t := (fresh - lens[i-1]) / math.Max(lens[i]-lens[i-1], 1e-12)
			return g[i-1] + float64(t*(g[i]-g[i-1]))
		}
	}
	return g[len(g)-1]
}

// fullChunk is the marginal price of the largest first chunk of the law's prompts: what a step with a full
// chunk adds to the decode-only step.
func (s openStep) fullChunk() float64 {
	var f float64
	for _, x := range s.first {
		f = math.Max(f, x)
	}
	return f
}
