package decision

import (
	"math"
	"testing"

	"pgregory.net/rapid"
)

// specStatus reads the status of point p straight from the design's definitions (section 15.7), with none of
// certify_points.go's tables: an ordered pair (q, p) is certified dominating when every predicted advantage of q
// exceeds the tolerance plus its requirement, and certified not dominating when some advantage falls short of the
// tolerance less its requirement.
func specStatus(s *Stage, f Front, pts []Point, ev []Evidence, p int) Status {
	bound, _ := s.CertifiedBound(f)
	tol := math.Log(1 + s.Epsilon)
	usable := func(i int) bool { return pts[i].Answered(f) && !ev[i].Withheld }
	if !usable(p) {
		return StatusOpen
	}
	allNot := true
	for q := range pts {
		if q == p {
			continue
		}
		if !usable(q) {
			allNot = false
			continue
		}
		d := f.objectives(pts[q], pts[p])
		eq, ep := ev[q].forFront(f), ev[p].forFront(f)
		dominating, notDominating := true, false
		for k := range d {
			t := bound + eq[k] + ep[k]
			if !(d[k]-tol > t) {
				dominating = false
			}
			if tol-d[k] > t {
				notDominating = true
			}
		}
		if dominating {
			return StatusOff
		}
		if !notDominating {
			allNot = false
		}
	}
	if allNot {
		return StatusOn
	}
	return StatusOpen
}

// A point's status is the design's rule over all its pairs: off when some certified pair dominates it, on when
// every other point is certified not to dominate it, open otherwise.
func TestStatusAgreesWithTheDesignRuleOverAllPairs(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		s := certStage(rapid.Float64Range(0, 0.2).Draw(t, "bound"))
		f := rapid.SampledFrom(Fronts).Draw(t, "front")
		pts := drawPoints(t, 9)
		ev := drawEvidence(t, len(pts), 0.3)
		for i := range ev {
			ev[i].Withheld = rapid.IntRange(0, 6).Draw(t, "w") == 0
			if rapid.IntRange(0, 6).Draw(t, "nan") == 0 {
				pts[i].LogT = math.NaN()
			}
		}
		c, ok, err := s.CertifyFront(f, pts, ev)
		if !ok || err != nil {
			t.Fatal(ok, err)
		}
		for p := range pts {
			if got, want := c.Points[p].Status, specStatus(s, f, pts, ev, p); got != want {
				t.Fatalf("point %d: status %s, the design's rule gives %s", p, got, want)
			}
		}
	})
}

// Relabelling or permuting the points leaves every point's status and margin unchanged.
func TestStatusesDoNotDependOnPointOrder(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		s := certStage(rapid.Float64Range(0, 0.2).Draw(t, "bound"))
		f := rapid.SampledFrom(Fronts).Draw(t, "front")
		pts := drawPoints(t, 9)
		ev := drawEvidence(t, len(pts), 0.3)
		idx := rapid.SliceOfNDistinct(rapid.IntRange(0, len(pts)-1), len(pts), len(pts), func(i int) int { return i }).Draw(t, "idx")
		pp := make([]Point, len(pts))
		pe := make([]Evidence, len(pts))
		for newPos, old := range idx {
			pp[newPos], pe[newPos] = pts[old], ev[old]
			pp[newPos].ID = pts[old].ID + "x"
		}
		a, _, _ := s.CertifyFront(f, pts, ev)
		b, _, _ := s.CertifyFront(f, pp, pe)
		for newPos, old := range idx {
			x, y := a.Points[old], b.Points[newPos]
			if x.Status != y.Status || !(x.Margin == y.Margin || (math.IsNaN(x.Margin) && math.IsNaN(y.Margin))) || len(x.Deciders) != len(y.Deciders) {
				t.Fatalf("point %d moved to %d: %+v became %+v", old, newPos, x, y)
			}
		}
	})
}
