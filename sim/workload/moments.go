package workload

// The statistics of a generated length distribution, from the distribution's own model and not
// from a sample of its draws (design SIM-28). The estimate evaluator reads a generated source
// through these: the mean and the spread of a request's prompt and output lengths, and a fixed
// set of its quantiles. They are functions of the DistSpec alone, so one source gives one set of
// statistics under every scenario and every seed.

import (
	"fmt"
	"github.com/inference-sim/inference-sim/sim/fpmath"
	"math"
	"sort"
)

// LengthLaw is the exact probability mass function of the integer length a LengthSampler returns
// for a DistSpec: the values in increasing order and the probability of each. It follows each
// sampler's own rounding and bounds, so its mean and spread are those of the draws in the limit.
type LengthLaw struct {
	Values []int
	Probs  []float64
}

// Mean is the law's mean length.
func (l LengthLaw) Mean() float64 {
	m := 0.0
	for i, v := range l.Values {
		m += float64(float64(v) * l.Probs[i]) // float64(): round the product, so arm64 does not fuse it into an FMA and the sum matches amd64
	}
	return m
}

// SD is the law's standard deviation.
func (l LengthLaw) SD() float64 {
	m, s := l.Mean(), 0.0
	for i, v := range l.Values {
		d := float64(v) - m
		s += float64(float64(d*d) * l.Probs[i]) // as in Mean: no FMA
	}
	return math.Sqrt(s)
}

// Quantiles returns n lengths, the law's quantiles at the midpoints (i + 1/2) / n of n equal
// shares of probability, so the same law always gives the same lengths and their mean tracks the
// law's.
func (l LengthLaw) Quantiles(n int) []int {
	out := make([]int, n)
	acc, j := 0.0, 0
	for i := 0; i < n; i++ {
		q := (float64(i) + 0.5) / float64(n)
		for j < len(l.Values)-1 && acc+l.Probs[j] < q {
			acc += l.Probs[j]
			j++
		}
		out[i] = l.Values[j]
	}
	return out
}

// maxLawSupport bounds the number of integer values a law enumerates; a distribution with more
// is refused (it has no cheap exact form) and the caller answers it another way.
const maxLawSupport = 1 << 22

// LawOf returns the length law of a distribution. It refuses a type with no closed form here (the
// Pareto-lognormal mixture, a sequence or a file), naming it.
func LawOf(spec DistSpec) (LengthLaw, error) {
	if _, err := NewLengthSampler(spec); err != nil {
		return LengthLaw{}, err
	}
	p := spec.Params
	switch spec.Type {
	case "constant":
		return pointLaw(max(int(p["value"]), 1)), nil
	case "uniform":
		lo, hi := int(p["min"]), int(p["max"])
		l := LengthLaw{}
		for v := lo; v <= hi; v++ {
			l.Values = append(l.Values, v)
			l.Probs = append(l.Probs, 1/float64(hi-lo+1))
		}
		return l, nil
	case "gaussian":
		mean, sd, lo, hi := p["mean"], p["std_dev"], int(p["min"]), int(p["max"])
		if lo == hi {
			return pointLaw(max(lo, 1)), nil
		}
		if sd <= 0 {
			return pointLaw(max(int(math.Round(math.Min(float64(hi), math.Max(float64(lo), mean)))), 1)), nil
		}
		cdf := func(x float64) float64 { return stdNormalCDF((x - mean) / sd) }
		return lawFromCDF(cdf, lo, hi, true)
	case "exponential":
		mean := p["mean"]
		cdf := func(x float64) float64 { return 1 - fpmath.Exp(-x/mean) }
		return lawFromCDF(cdf, int(p["min"]), int(p["max"]), false)
	case "lognormal":
		mu, sg := p["mu"], p["sigma"]
		cdf := func(x float64) float64 {
			if x <= 0 {
				return 0
			}
			return stdNormalCDF((fpmath.Log(x) - mu) / sg)
		}
		return lawFromCDF(cdf, int(p["min"]), int(p["max"]), false)
	case "empirical":
		if spec.File != "" {
			return LengthLaw{}, fmt.Errorf("workload: the empirical distribution in file %q has no exact form here", spec.File)
		}
		s, _ := NewLengthSampler(spec)
		e := s.(*EmpiricalPDFSampler)
		l := LengthLaw{Values: append([]int(nil), e.values...)}
		prev := 0.0
		for _, c := range e.cdf {
			l.Probs = append(l.Probs, c-prev)
			prev = c
		}
		return l, nil
	}
	return LengthLaw{}, fmt.Errorf("workload: the %q distribution has no exact length law", spec.Type)
}

func pointLaw(v int) LengthLaw { return LengthLaw{Values: []int{v}, Probs: []float64{1}} }

// lawFromCDF enumerates the integer law of round(X) for a continuous X with the given cdf, held
// to [lo, hi] (lo and hi of 0 are no bound, as the samplers state it; clampFirst is the Gaussian's,
// which clamps before it rounds and so always has both) and to at least 1.
func lawFromCDF(cdf func(float64) float64, lo, hi int, clampFirst bool) (LengthLaw, error) {
	bounded := func(k int) int {
		if lo > 0 && k < lo {
			k = lo
		}
		if hi > 0 && k > hi {
			k = hi
		}
		return max(k, 1)
	}
	// The support runs up to hi, or until the tail is below 1e-13 of the mass.
	top := hi
	if top <= 0 {
		top = 1
		for cdf(float64(top)+0.5) < 1-1e-13 {
			top *= 2
			if top > maxLawSupport {
				return LengthLaw{}, fmt.Errorf("workload: the distribution's support is wider than %d tokens", maxLawSupport)
			}
		}
	}
	if top-max(lo, 0) > maxLawSupport {
		return LengthLaw{}, fmt.Errorf("workload: the distribution's support is wider than %d tokens", maxLawSupport)
	}
	mass := map[int]float64{}
	prev := 0.0 // mass already placed: everything at or below k - 1/2
	for k := 0; k <= top; k++ {
		c := cdf(float64(k) + 0.5)
		if k == top {
			c = 1 // the top value takes the whole upper tail
		}
		mass[bounded(k)] += c - prev
		prev = c
	}
	l := LengthLaw{}
	for v := range mass {
		l.Values = append(l.Values, v)
	}
	sort.Ints(l.Values)
	for _, v := range l.Values {
		l.Probs = append(l.Probs, mass[v])
	}
	return l, nil
}

func stdNormalCDF(z float64) float64 { return 0.5 * fpmath.Erfc(-z/math.Sqrt2) }

// LawOfSamples is the law of the lengths a trace records: each distinct length with the share of
// the records that have it. A trace is read whole, every record, so its law is exact for the trace
// and does not depend on the order of its records.
func LawOfSamples(lengths []int) LengthLaw {
	count := map[int]int{}
	for _, v := range lengths {
		count[max(v, 1)]++
	}
	l := LengthLaw{}
	for v := range count {
		l.Values = append(l.Values, v)
	}
	sort.Ints(l.Values)
	for _, v := range l.Values {
		l.Probs = append(l.Probs, float64(count[v])/float64(len(lengths)))
	}
	return l
}
