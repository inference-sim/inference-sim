// Package band computes the band of the search: the points of a case that an estimate cannot rule out of
// the exact front, and the width at which each enters it. It needs no fitted artifact and no decision
// stage; it is the arithmetic of the band theorem and nothing else.
//
// Setting. Each point has three objectives on the log scale, higher better (throughput per GPU,
// interactivity, and the negated time to first token). The estimate values them as y-hat. The exact
// evaluator's values y are unknown, but each estimated objective lies within eps_k(x) of y_k(x).
// tau >= 0 is the dominance tolerance (log scale): q dominates x when y_k(q) - y_k(x) > tau for every k.
//
// Band of width w. x is in the band of width w when no point q has
//
//	yhat_k(q) - yhat_k(x) > tau + w_k(q, x)    for every k,        w_k(q, x) = lambda (eps_k(q) + eps_k(x)).
//
// With the same eps for every point, w = 2 lambda eps, and lambda = 1 is the theorem's band of width 2 eps.
//
// Sufficiency (the theorem, per point). If |yhat_k - y_k| <= eps_k at every point, a point outside the band
// of lambda = 1 is dominated, under y, by a point q (because y_k(q) - y_k(x) >= yhat_k(q) - yhat_k(x) -
// eps_k(q) - eps_k(x) > tau), so it is not on the exact front: the exact front lies in the band, and the
// exact front of the band is the exact front of the case. The proof uses the bound only at x and q, so eps
// may differ from point to point (one for each regime).
//
// Nesting. x is in the band of width lambda exactly when lambda >= Entry(x), where
//
//	Entry(x) = max over q that beat x by more than tau on every objective of  min_k (gap_k - tau) / (eps_k(q) + eps_k(x)),
//
// the minimum over the objectives with a positive denominator; Entry(x) is 0 when no point beats x by more
// than tau, and +Inf when some point that beats x does so beyond every width (all its denominators zero).
// So the bands are nested: lambda <= lambda' puts every point of the first in the second. Running the
// points in increasing Entry order runs the band of every width lambda before any point outside it.
package band

import (
	"math"
	"sort"
)

// Value is a point's three objectives on the log scale, higher better.
type Value [3]float64

// Point is a point of the case: the estimate's value and the error bound of its regime. A point whose Value
// has a NaN or infinite entry has no estimate: it cannot be ruled out, so it enters at width 0, and it
// beats nothing.
type Point struct {
	Value Value
	Eps   Value
}

// HasEstimate reports whether every objective is finite.
func (p Point) HasEstimate() bool {
	for _, v := range p.Value {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return false
		}
	}
	return true
}

// beats reports the least width lambda at which q no longer beats x, and whether q beats x by more than tau
// on every objective at width 0. The returned lambda is +Inf when q beats x whatever the width.
func beats(q, x Point, tau float64) (lambda float64, ok bool) {
	lambda = math.Inf(1)
	for k := 0; k < 3; k++ {
		gap := q.Value[k] - x.Value[k]
		if !(gap > tau) {
			return 0, false
		}
		if den := q.Eps[k] + x.Eps[k]; den > 0 {
			lambda = math.Min(lambda, (gap-tau)/den)
		}
	}
	return lambda, true
}

// Entry returns, for each point, the least lambda at which it is in the band, as defined in the package
// comment. It runs in time quadratic in the number of points, since the width at which a point is excluded
// depends on the error bounds of both its points and the exact front is not known.
func Entry(pts []Point, tau float64) []float64 {
	out := make([]float64, len(pts))
	for x := range pts {
		if !pts[x].HasEstimate() {
			continue
		}
		for q := range pts {
			if q == x || !pts[q].HasEstimate() {
				continue
			}
			if l, ok := beats(pts[q], pts[x], tau); ok {
				out[x] = math.Max(out[x], l)
			}
		}
	}
	return out
}

// InBand reports directly from the definition whether each point is in the band of width lambda (lambda = 1
// is the theorem's). It does not use Entry.
func InBand(pts []Point, tau, lambda float64) []bool {
	out := make([]bool, len(pts))
	for x := range pts {
		out[x] = true
		if !pts[x].HasEstimate() {
			continue
		}
		for q := range pts {
			if q == x || !pts[q].HasEstimate() {
				continue
			}
			beaten := true
			for k := 0; k < 3 && beaten; k++ {
				beaten = pts[q].Value[k]-pts[x].Value[k] > tau+lambda*(pts[q].Eps[k]+pts[x].Eps[k])
			}
			if beaten {
				out[x] = false
				break
			}
		}
	}
	return out
}

// Order lists the indices of the points whose entry is at most maxLambda, in increasing entry, ties by
// index: the order in which to run the band from the inside out.
func Order(entry []float64, maxLambda float64) []int {
	var idx []int
	for i, e := range entry {
		if e <= maxLambda {
			idx = append(idx, i)
		}
	}
	sort.SliceStable(idx, func(a, b int) bool { return entry[idx[a]] < entry[idx[b]] })
	return idx
}

// Front returns the points no other point of the subset dominates by more than tau on every objective, on
// the values given. It is the front the theorem speaks of, at tolerance tau.
func Front(vals []Value, subset []int, tau float64) []int {
	var out []int
	for _, x := range subset {
		dominated := false
		for _, q := range subset {
			if q == x {
				continue
			}
			d := true
			for k := 0; k < 3 && d; k++ {
				d = vals[q][k]-vals[x][k] > tau
			}
			if d {
				dominated = true
				break
			}
		}
		if !dominated {
			out = append(out, x)
		}
	}
	return out
}
