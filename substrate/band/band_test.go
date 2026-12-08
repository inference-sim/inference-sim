package band

import (
	"math"
	"slices"
	"testing"

	"pgregory.net/rapid"
)

// genCase draws a case: exact values, estimates within the bound of each point's regime, and the bounds.
func genCase(t *rapid.T) (exact []Value, pts []Point, tau float64) {
	n := rapid.IntRange(1, 14).Draw(t, "n")
	tau = rapid.SampledFrom([]float64{0, 0.02, 0.05, 0.2}).Draw(t, "tau")
	regimes := [][3]float64{}
	for r := 0; r < 3; r++ {
		regimes = append(regimes, [3]float64{
			rapid.Float64Range(0, 0.4).Draw(t, "ex"), rapid.Float64Range(0, 0.4).Draw(t, "ei"), rapid.Float64Range(0, 0.4).Draw(t, "et")})
	}
	for i := 0; i < n; i++ {
		var y, e Value
		rg := regimes[rapid.IntRange(0, 2).Draw(t, "regime")]
		for k := 0; k < 3; k++ {
			y[k] = rapid.Float64Range(-1, 1).Draw(t, "y")
			e[k] = rg[k]
		}
		var yh Value
		for k := 0; k < 3; k++ {
			// |yhat - y| <= eps, allowing the extremes up to floating-point rounding (the theorem is exact over the reals)
			yh[k] = y[k] + (1-1e-9)*e[k]*rapid.SampledFrom([]float64{-1, 1, rapid.Float64Range(-1, 1).Draw(t, "u")}).Draw(t, "pick")
		}
		exact = append(exact, y)
		pts = append(pts, Point{Value: yh, Eps: e})
	}
	return
}

// The band of width 1 contains the exact front, and the exact front of the band is the exact front of the case,
// whenever every estimate is within its bound.
func TestBandContainsTheExactFrontWhenTheEstimateIsWithinItsBound(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		exact, pts, tau := genCase(t)
		all := make([]int, len(pts))
		for i := range all {
			all[i] = i
		}
		front := Front(exact, all, tau)
		in := InBand(pts, tau, 1)
		var members []int
		for i, b := range in {
			if b {
				members = append(members, i)
			}
		}
		for _, f := range front {
			if !in[f] {
				t.Fatalf("the exact front point %d is outside the band", f)
			}
		}
		if got := Front(exact, members, tau); !slices.Equal(got, front) {
			t.Fatalf("the front of the band is %v, the front of the case %v", got, front)
		}
	})
}

// A larger error bound never narrows the band, and a bound the estimate violates can lose a front point
// (so the property above is not vacuous).
func TestBandLosesAPointWhenTheBoundIsViolated(t *testing.T) {
	// q beats x by 0.5 in the estimate; in truth x is better than q by 0.5.
	exact := []Value{{0, 0, 0}, {0.5, 0.5, 0.5}}
	pts := []Point{{Value: Value{0.5, 0.5, 0.5}}, {Value: Value{0, 0, 0}}} // estimate swapped, eps 0
	front := Front(exact, []int{0, 1}, 0.05)
	if !slices.Equal(front, []int{1}) {
		t.Fatalf("exact front %v", front)
	}
	if in := InBand(pts, 0.05, 1); in[1] {
		t.Fatalf("the point is in the band with a zero bound: %v", in)
	}
}

// Entry widths are nested: x is in the band of width lambda exactly when lambda >= Entry(x), so the bands
// grow with lambda, every band contains the estimate's own front, and Entry agrees with the definition.
func TestEntryWidthsAreNested(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		_, pts, tau := genCase(t)
		entry := Entry(pts, tau)
		lams := []float64{0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 3}
		lams = append(lams, rapid.SliceOfN(rapid.Float64Range(0, 4), 0, 4).Draw(t, "extra")...)
		slices.Sort(lams)
		var prev []bool
		for _, l := range lams {
			in := InBand(pts, tau, l)
			for i := range in {
				// membership by entry; skip floating ties exactly at the entry
				if math.Abs(entry[i]-l) > 1e-9 && in[i] != (l >= entry[i]) {
					t.Fatalf("point %d: in band at lambda %v is %v, entry %v", i, l, in[i], entry[i])
				}
				if prev != nil && prev[i] && !in[i] {
					t.Fatalf("point %d leaves the band as lambda grows to %v", i, l)
				}
			}
			prev = in
		}
		own := InBand(pts, tau, 0)
		all := make([]int, len(pts))
		vals := make([]Value, len(pts))
		for i := range all {
			all[i], vals[i] = i, pts[i].Value
		}
		for _, f := range Front(vals, all, tau) {
			if entry[f] != 0 || !own[f] {
				t.Fatalf("the estimate's front point %d enters at %v", f, entry[f])
			}
		}
	})
}

// With one bound for every point, the band is found from the estimate's front alone (the theorem's part c).
func TestUniformBoundBandNeedsOnlyTheEstimatesFront(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		_, pts, tau := genCase(t)
		eps := pts[0].Eps
		for i := range pts {
			pts[i].Eps = eps
		}
		vals := make([]Value, len(pts))
		all := make([]int, len(pts))
		for i := range pts {
			vals[i], all[i] = pts[i].Value, i
		}
		front := Front(vals, all, tau)
		for _, l := range []float64{0, 0.3, 1} {
			in := InBand(pts, tau, l)
			for x := range pts {
				blocked := false
				for _, f := range front {
					b := f != x
					for k := 0; k < 3 && b; k++ {
						b = vals[f][k]-vals[x][k] > tau+2*l*eps[k]
					}
					blocked = blocked || b
				}
				if in[x] == blocked {
					t.Fatalf("point %d at lambda %v: in band %v but blocked by the front %v", x, l, in[x], blocked)
				}
			}
		}
	})
}

func TestAPointWithoutAnEstimateEntersAtZeroAndBlocksNothing(t *testing.T) {
	pts := []Point{{Value: Value{math.NaN(), 0, 0}}, {Value: Value{0, 0, 0}}, {Value: Value{-1, -1, -1}}}
	entry := Entry(pts, 0.05)
	if entry[0] != 0 || entry[1] != 0 || !(entry[2] > 0) {
		t.Fatalf("entries %v", entry)
	}
	if got := Order(entry, 0); !slices.Equal(got, []int{0, 1}) {
		t.Fatalf("order %v", got)
	}
}

// The band is a property of the set of points: permuting them permutes the entry widths and the membership with them.
func TestBandDoesNotDependOnPointOrder(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		_, pts, tau := genCase(t)
		idx := rapid.SliceOfNDistinct(rapid.IntRange(0, len(pts)-1), len(pts), len(pts), func(i int) int { return i }).Draw(t, "idx")
		perm := make([]Point, len(pts))
		for newPos, old := range idx {
			perm[newPos] = pts[old]
		}
		a, b := Entry(pts, tau), Entry(perm, tau)
		for newPos, old := range idx {
			if a[old] != b[newPos] {
				t.Fatalf("point %d has entry %v, moved to %d it has %v", old, a[old], newPos, b[newPos])
			}
		}
	})
}

// Entry agrees with the definition at every width: x is in the band of width lambda exactly when lambda reaches its entry.
func TestEntryIsTheLeastWidthOfTheDefinition(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		_, pts, tau := genCase(t)
		entry := Entry(pts, tau)
		for _, lam := range []float64{0, 0.25, 0.5, 1, 2} {
			in := InBand(pts, tau, lam)
			for i := range pts {
				if in[i] != (entry[i] <= lam) {
					t.Fatalf("point %d: InBand(%v)=%v but entry=%v", i, lam, in[i], entry[i])
				}
			}
		}
	})
}

// Larger error bounds never leave a point out of a band it was in: the band only widens as the bounds grow.
func TestLargerErrorBoundsOnlyWidenTheBand(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		_, pts, tau := genCase(t)
		big := make([]Point, len(pts))
		for i, p := range pts {
			big[i] = p
			for k := 0; k < 3; k++ {
				big[i].Eps[k] += rapid.Float64Range(0, 0.3).Draw(t, "d")
			}
		}
		a, b := InBand(pts, tau, 1), InBand(big, tau, 1)
		for i := range a {
			if a[i] && !b[i] {
				t.Fatalf("point %d left the band when the bounds grew", i)
			}
		}
	})
}
