package decision

import (
	"math"
	"testing"

	"pgregory.net/rapid"
)

// The tests state the rule of certify_points.go through what a caller sees: statuses, and what they say
// about a truth the stage never reads.

func drawPoints(t *rapid.T, nmax int) []Point {
	n := rapid.IntRange(1, nmax).Draw(t, "n")
	pts := make([]Point, n)
	for i := range pts {
		pts[i] = pt(rapid.Float64Range(-1, 1).Draw(t, "x"), rapid.Float64Range(-1, 1).Draw(t, "i"), rapid.Float64Range(-1, 1).Draw(t, "t"))
	}
	return pts
}

func drawEvidence(t *rapid.T, n int, maxEps float64) []Evidence {
	ev := make([]Evidence, n)
	for i := range ev {
		if rapid.Bool().Draw(t, "estimated") {
			ev[i] = Evidence{Estimated: true, Eps: Objectives{
				X: rapid.Float64Range(0, maxEps).Draw(t, "ex"), I: rapid.Float64Range(0, maxEps).Draw(t, "ei"), T: rapid.Float64Range(0, maxEps).Draw(t, "et")}}
		}
	}
	return ev
}

// trueDominates is dominance by more than the tolerance on every objective of the front, on given values.
func trueDominates(f Front, tol float64, q, p Point) bool {
	for _, d := range f.objectives(q, p) {
		if !(d > tol) {
			return false
		}
	}
	return true
}

// Theorem (deterministic case): when every pair's separating error is within its requirement, certified
// pairs agree with true dominance, every certified-on point is on the true front and no certified-off point is.
func TestCertifiedStatusesAgreeWithTheTruthWhenErrorsAreWithinTheirRequirements(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		bound := rapid.Float64Range(0, 0.2).Draw(t, "bound")
		f := rapid.SampledFrom(Fronts).Draw(t, "front")
		pred := drawPoints(t, 9)
		ev := drawEvidence(t, len(pred), 0.3)
		s := certStage(bound)
		tol := math.Log(1 + s.Epsilon)
		// truth = prediction + shared error + separating error; the separating errors of two points differ by
		// at most bound, plus the estimate's error of each estimated point.
		shared := Point{LogX: rapid.Float64Range(-2, 2).Draw(t, "sx"), LogI: rapid.Float64Range(-2, 2).Draw(t, "si"), LogT: rapid.Float64Range(-2, 2).Draw(t, "st")}
		truth := make([]Point, len(pred))
		draw := func(r float64) float64 { return rapid.Float64Range(-r, r).Draw(t, "err") }
		for i, p := range pred {
			u := 0.49 * bound
			ex, ei, et := 0.0, 0.0, 0.0
			if ev[i].Estimated {
				ex, ei, et = 0.99*ev[i].Eps.X, 0.99*ev[i].Eps.I, 0.99*ev[i].Eps.T
			}
			truth[i] = Point{LogX: p.LogX + shared.LogX + draw(u) + draw(ex), LogI: p.LogI + shared.LogI + draw(u) + draw(ei), LogT: p.LogT + shared.LogT + draw(u) + draw(et)}
		}
		c, ok, err := s.CertifyFront(f, pred, ev)
		if err != nil || !ok {
			t.Fatal(ok, err)
		}
		for q := range pred {
			for p := range pred {
				if q == p {
					continue
				}
				truly := trueDominates(f, tol, truth[q], truth[p])
				if c.dom[q][p] > 0 && !truly {
					t.Fatalf("pair (%d,%d) is certified dominating and is not a true dominance", q, p)
				}
				if c.nd[q][p] > 0 && truly {
					t.Fatalf("pair (%d,%d) is certified non-dominating and is a true dominance", q, p)
				}
			}
		}
		for p := range pred {
			dominated := false
			for q := range pred {
				dominated = dominated || (q != p && trueDominates(f, tol, truth[q], truth[p]))
			}
			switch c.Points[p].Status {
			case StatusOn:
				if dominated {
					t.Fatalf("point %d is certified on and is dominated in truth", p)
				}
			case StatusOff:
				if !dominated {
					t.Fatalf("point %d is certified off and is on the true front", p)
				}
			}
		}
	})
}

// A pair certified when both points are simulated is open when one is estimated with a large error, and
// stays certified when the error is small enough.
func TestAnEstimatedMemberWidensTheMarginAPairNeeds(t *testing.T) {
	s := certStage(0.1)
	// a leads b by 0.5 on every objective (tolerance log 1.05 = 0.0488): excess over the bound 0.1 is about 0.35.
	a, b := pt(0.5, 0.5, 0.5), pt(0, 0, -0.5) // LogT lower is better: b's TTFT is e^-0.5, a's e^0.5? see below
	a.LogT, b.LogT = 0, 0.5                   // a's TTFT lower by 0.5
	for _, f := range Fronts {
		sim, _, _ := s.CertifyFront(f, []Point{a, b}, []Evidence{{}, {}})
		if sim.Points[0].Status != StatusOn || sim.Points[1].Status != StatusOff {
			t.Fatalf("%s: both simulated: %v %v", f, sim.Points[0].Status, sim.Points[1].Status)
		}
		small, _, _ := s.CertifyFront(f, []Point{a, b}, []Evidence{{}, {Estimated: true, Eps: Objectives{X: 0.1, I: 0.1, T: 0.1}}})
		if small.Points[1].Status != StatusOff {
			t.Fatalf("%s: a small error leaves the pair certified: %v", f, small.Points[1].Status)
		}
		large, _, _ := s.CertifyFront(f, []Point{a, b}, []Evidence{{}, {Estimated: true, Eps: Objectives{X: 0.5, I: 0.5, T: 0.5}}})
		if large.Points[0].Status != StatusOpen || large.Points[1].Status != StatusOpen {
			t.Fatalf("%s: a large error opens both: %v %v", f, large.Points[0].Status, large.Points[1].Status)
		}
		if len(large.Points[1].Deciders) != 1 || large.Points[1].Deciders[0].Relation != "undecided" || large.Points[1].Deciders[0].Other != 0 {
			t.Fatalf("%s: open point's deciders %+v", f, large.Points[1].Deciders)
		}
	}
}

// Certified on and certified off exclude each other, open is the rest, and a point's margin and deciders
// match its status.
func TestCertifiedOnAndOffAreExclusiveAndOpenIsTheRemainder(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		s := certStage(rapid.Float64Range(0, 0.3).Draw(t, "bound"))
		f := rapid.SampledFrom(Fronts).Draw(t, "front")
		pts := drawPoints(t, 10)
		c, _, err := s.CertifyFront(f, pts, drawEvidence(t, len(pts), 0.3))
		if err != nil {
			t.Fatal(err)
		}
		for p := range pts {
			anyDom, allND := false, true
			for q := range pts {
				if q == p {
					continue
				}
				anyDom = anyDom || c.dom[q][p] > 0
				allND = allND && c.nd[q][p] > 0
				if c.dom[q][p] > 0 && c.nd[q][p] > 0 {
					t.Fatalf("ordered pair (%d,%d) is both certified dominating and non-dominating", q, p)
				}
			}
			if anyDom && allND {
				t.Fatalf("point %d is certifiable both on and off", p)
			}
			pc := c.Points[p]
			want := StatusOpen
			switch {
			case !pts[p].Answered(f):
			case anyDom:
				want = StatusOff
			case allND:
				want = StatusOn
			}
			if pc.Status != want {
				t.Fatalf("point %d: status %s, rule says %s", p, pc.Status, want)
			}
			if (pc.Status == StatusOpen) != math.IsNaN(pc.Margin) && (pc.Status != StatusOn || len(pts) != 1) {
				t.Fatalf("point %d: status %s with margin %v", p, pc.Status, pc.Margin)
			}
			if pc.Status == StatusOn {
				for _, d := range pc.Deciders {
					if d.Relation != "not_dominating" || !(d.Excess > 0) || d.Excess < pc.Margin {
						t.Fatalf("on-point decider %+v margin %v", d, pc.Margin)
					}
				}
			}
		}
	})
}

// A larger error of the estimate never certifies more: whatever is certified with the larger error has
// the same status with the smaller.
func TestALargerEstimateErrorNeverCertifiesMore(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		s := certStage(rapid.Float64Range(0, 0.2).Draw(t, "bound"))
		f := rapid.SampledFrom(Fronts).Draw(t, "front")
		pts := drawPoints(t, 9)
		small := drawEvidence(t, len(pts), 0.2)
		large := make([]Evidence, len(small))
		for i, e := range small {
			large[i] = Evidence{Estimated: e.Estimated || rapid.Bool().Draw(t, "flip"), Eps: Objectives{
				X: e.Eps.X + rapid.Float64Range(0, 0.3).Draw(t, "dx"), I: e.Eps.I + rapid.Float64Range(0, 0.3).Draw(t, "di"), T: e.Eps.T + rapid.Float64Range(0, 0.3).Draw(t, "dt")}}
		}
		cs, _, _ := s.CertifyFront(f, pts, small)
		cl, _, _ := s.CertifyFront(f, pts, large)
		for p := range pts {
			if cl.Points[p].Status != StatusOpen && cs.Points[p].Status != cl.Points[p].Status {
				t.Fatalf("point %d: %s with the larger error, %s with the smaller", p, cl.Points[p].Status, cs.Points[p].Status)
			}
			for q := range pts {
				if cl.PairCertified(p, q) && !cs.PairCertified(p, q) && p != q {
					t.Fatalf("pair (%d,%d) is certified only with the larger error", p, q)
				}
			}
		}
	})
}

// With no estimated point the pair certification is the stage's own (Stage.Certified), pair for pair.
func TestWithOnlySimulatedPointsPairCertificationIsTheStages(t *testing.T) {
	rapid.Check(t, func(t *rapid.T) {
		s := certStage(rapid.Float64Range(0, 0.4).Draw(t, "bound"))
		f := rapid.SampledFrom(Fronts).Draw(t, "front")
		pts := drawPoints(t, 10)
		c, _, _ := s.CertifyFront(f, pts, make([]Evidence, len(pts)))
		for i := range pts {
			for j := i + 1; j < len(pts); j++ {
				if got, want := c.PairCertified(i, j), s.Certified(f, pts[i], pts[j]); got != want {
					t.Fatalf("pair (%d,%d): certificate %v, stage %v", i, j, got, want)
				}
			}
		}
	})
}

// A point with no value, or one the caller withholds, is open, and leaves every other point open or off.
func TestAPointWithNoValueIsOpenAndBlocksCertifiedOn(t *testing.T) {
	s := certStage(0.05)
	good, bad := pt(1, 1, 0), pt(-1, -1, 2)
	f := FrontXIT
	c, _, _ := s.CertifyFront(f, []Point{good, bad, pt(nan, nan, nan)}, make([]Evidence, 3))
	if c.Points[0].Status != StatusOpen || c.Points[2].Status != StatusOpen || c.Points[1].Status != StatusOff {
		t.Fatalf("statuses %v %v %v", c.Points[0].Status, c.Points[1].Status, c.Points[2].Status)
	}
	w, _, _ := s.CertifyFront(f, []Point{good, bad}, []Evidence{{}, {Withheld: true}})
	if w.Points[0].Status != StatusOpen || w.Points[1].Status != StatusOpen {
		t.Fatalf("withheld: %v %v", w.Points[0].Status, w.Points[1].Status)
	}
	lone, _, _ := s.CertifyFront(f, []Point{good}, make([]Evidence, 1))
	if lone.Points[0].Status != StatusOn {
		t.Fatalf("a lone point is on its front: %v", lone.Points[0].Status)
	}
	if _, _, err := s.CertifyFront(f, []Point{good}, []Evidence{{Estimated: true, Eps: Objectives{X: -1}}}); err == nil {
		t.Fatal("a negative estimate error is accepted")
	}
	none := &Stage{Epsilon: 0.05}
	if _, ok, _ := none.CertifyFront(f, []Point{good}, make([]Evidence, 1)); ok {
		t.Fatal("a stage with no bound certifies")
	}
}

// A certified-off point reports the strongest dominating pair as its margin; a certified-on point the weakest pair.
func TestMarginIsTheStrongestCertificateOffAndTheWeakestOn(t *testing.T) {
	s := certStage(0.05)
	weak, strong, victim := pt(0.5, 0.5, -0.5), pt(1.5, 1.5, -1.5), pt(0, 0, 0)
	c, _, _ := s.CertifyFront(FrontXIT, []Point{weak, strong, victim}, make([]Evidence, 3))
	v := c.Points[2]
	if v.Status != StatusOff || len(v.Deciders) != 2 || v.Margin != c.dom[1][2] || !(c.dom[1][2] > c.dom[0][2]) {
		t.Fatalf("victim %+v", v)
	}
	top := c.Points[1]
	if top.Status != StatusOn || top.Margin != math.Min(c.nd[0][1], c.nd[2][1]) {
		t.Fatalf("leader %+v", top)
	}
}
