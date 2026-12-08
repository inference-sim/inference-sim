package decision

import (
	"fmt"
	"math"
)

// Certifying the place of a point on a front, from values of two kinds.
//
// A case may hold points valued by the detailed simulator (blis run, blis replay) and points valued only
// by the estimate (blis estimate). The artifact's bounds b_k, one for each objective k of the front and
// each workload regime of the pair, are the separating error of the detailed simulator against
// measurement, learned on training pairs. An estimated point carries a second error,
// its estimate's own, which the caller states for each objective as eps_k >= 0 (the largest log-scale
// distance the estimate has been seen to lie from the simulator on that objective). The stage never
// computes eps_k; blis-config-search supplies it.
//
// Notation, on a front f with objectives k (log scale, higher better; the time to first token is negated)
// and e = log(1 + Epsilon) the dominance tolerance. For an ordered pair (q, p) let d_k be the predicted
// advantage of q over p on objective k. The pair's requirement on objective k is
//
//	t_k(q, p) = b_k + [q estimated] eps_k(q) + [p estimated] eps_k(p)      (t_k >= 0 because b_k >= 0)
//
// and two excesses over it are defined:
//
//	dom(q, p) = min_k ( d_k - e - t_k )    q dominates p on every objective by more than the tolerance
//	nd(q, p)  = max_k ( e - d_k - t_k )    q fails to dominate p on some objective by more than the tolerance
//
// The ordered pair is certified dominating when dom(q, p) > 0 and certified non-dominating when
// nd(q, p) > 0. With every point detailed-simulated, t_k = b_k, and an unordered pair is certified in the
// sense of Stage.Certified exactly when it is certified dominating in one order, or certified
// non-dominating in both (a test checks that the two agree).
//
// The rule, as in the paper's step 4 of the search section, read pair by pair:
//
//	certified off   some other point q has dom(q, p) > 0: a certified pair dominates p;
//	certified on    every other point q has nd(q, p) > 0: no point can dominate p, each pair certified so;
//	open            otherwise.
//
// A point with no value on the front, or whose figures the caller withholds, certifies no pair, so it
// leaves every other point open (it could dominate them), and is itself open.
//
// Lemma (certified on and certified off exclude each other). Let t_k >= 0 for all k. If dom(q, p) > 0
// then d_k > e + t_k for every k. If nd(q, p) > 0 then, for some k, d_k < e - t_k. Together
// e + t_k < d_k < e - t_k gives t_k < 0, a contradiction. So no ordered pair is both certified dominating
// and certified non-dominating. A point certified off has a q with dom(q, p) > 0, so that q has no
// nd(q, p) > 0 and the point is not certified on. Open is what remains.
//
// Soundness (the deterministic case of the separating-error certificate). Write each true objective as
// the value plus an error shared by the case, plus a separating error s_k(.) of the point. If for every
// pair |s_k(q) - s_k(p)| <= t_k(q, p) (the objective's bound for the detailed simulator, and an estimated
// point's eps added to it) then a pair certified dominating is a true dominance, a pair certified non-dominating is
// a true non-dominance, so every certified-on point is on the true front and no certified-off point is.
// The shared error cancels in every difference. The proof is the inequality chain above with the true
// difference d_k + s_k(q) - s_k(p) in place of d_k.

// Objectives holds one number for each of the three objectives a front draws from.
type Objectives struct{ X, I, T float64 }

// Evidence says how a point's values were made.
type Evidence struct {
	// Estimated: the values are the estimate's, not the detailed simulator's, so the estimate's own
	// error Eps is added to every requirement the point enters.
	Estimated bool
	// Eps is the estimate's error against the detailed simulator, per objective, on the log scale. It is
	// read only for an estimated point.
	Eps Objectives
	// Withheld: the point certifies no pair, whatever its values.
	Withheld bool
}

// forFront lists the point's eps in the order Front.objectives lists the objectives.
func (e Evidence) forFront(f Front) []float64 {
	if !e.Estimated {
		return make([]float64, len(f.objectives(Point{}, Point{})))
	}
	x, i, t := f.uses()
	var out []float64
	if x {
		out = append(out, e.Eps.X)
	}
	if i {
		out = append(out, e.Eps.I)
	}
	if t {
		out = append(out, e.Eps.T)
	}
	return out
}

// Status is the place of a point on a front, as far as it is certified.
type Status string

const (
	StatusOn   Status = "certified_on"
	StatusOff  Status = "certified_off"
	StatusOpen Status = "open"
)

// Decider is one pair that decides a point's status.
type Decider struct {
	// Other is the index of the other point of the pair.
	Other int
	// Relation: "dominates" (Other certified dominating this point), "not_dominating" (Other certified not
	// to dominate it), or "undecided" (neither is certified).
	Relation string
	// Excess is how far the predicted margin stands beyond the requirement: dom(Other, p) for "dominates",
	// nd(Other, p) for "not_dominating" and "undecided" (negative or zero when undecided).
	Excess float64
}

// PointCertificate is the certification of one point on one front.
type PointCertificate struct {
	Status Status
	// Deciders: for a certified-on point the pair with every other point; for a certified-off point every
	// certified dominating pair; for an open point every undecided pair.
	Deciders []Decider
	// Margin is the smallest Excess over Deciders for a certified-on point (all its pairs were needed),
	// the largest for a certified-off point (one pair suffices, and this is the strongest), and NaN for an
	// open point.
	Margin float64
}

// FrontCertificate is the certification of every point of one case on one front.
type FrontCertificate struct {
	Front  Front
	Points []PointCertificate
	// dom[q][p] and nd[q][p] are the excesses of the ordered pair; -Inf where a point has no value.
	dom, nd [][]float64
	usable  []bool
}

// PairCertified reports whether the unordered pair is certified in the sense of Stage.Certified: one point
// certified dominating, or both orders certified non-dominating.
func (c *FrontCertificate) PairCertified(i, j int) bool {
	return c.dom[i][j] > 0 || c.dom[j][i] > 0 || (c.nd[i][j] > 0 && c.nd[j][i] > 0)
}

// PairDominates reports whether the pair is certified and one point of it dominates the other.
func (c *FrontCertificate) PairDominates(i, j int) bool { return c.dom[i][j] > 0 || c.dom[j][i] > 0 }

// CertifyFront certifies the place of every point of pts on front f. ev gives how each point's values
// were made, one entry for each point. It returns false when the stage has no bound for the front.
func (s *Stage) CertifyFront(f Front, pts []Point, ev []Evidence) (*FrontCertificate, bool, error) {
	if !s.HasCertification(f) {
		return nil, false, nil
	}
	if len(ev) != len(pts) {
		return nil, false, fmt.Errorf("certify: %d points and %d evidence entries", len(pts), len(ev))
	}
	for k, e := range ev {
		if !e.Estimated {
			continue
		}
		for _, v := range []float64{e.Eps.X, e.Eps.I, e.Eps.T} {
			if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
				return nil, false, fmt.Errorf("certify: point %s: the estimate's error %v is not a finite number of at least 0", pts[k].ID, v)
			}
		}
	}
	tol := math.Log(1 + s.Epsilon)
	n := len(pts)
	usable := make([]bool, n)
	eps := make([][]float64, n)
	for i := range pts {
		usable[i] = pts[i].Answered(f) && !ev[i].Withheld
		eps[i] = ev[i].forFront(f)
	}
	negInf := math.Inf(-1)
	c := &FrontCertificate{Front: f, Points: make([]PointCertificate, n), usable: usable}
	c.dom, c.nd = make([][]float64, n), make([][]float64, n)
	for q := range c.dom {
		c.dom[q], c.nd[q] = make([]float64, n), make([]float64, n)
		for p := range c.dom[q] {
			c.dom[q][p], c.nd[q][p] = negInf, negInf
			if q == p || !usable[q] || !usable[p] {
				continue
			}
			bound, has := s.PairBounds(f, pts[q], pts[p])
			if !has { // the pair's regime has no bound: nothing about the pair is certified
				continue
			}
			d := f.objectives(pts[q], pts[p])
			dom, nd := math.Inf(1), negInf
			for k := range d {
				t := bound[k] + eps[q][k] + eps[p][k]
				dom = math.Min(dom, d[k]-tol-t)
				nd = math.Max(nd, tol-d[k]-t)
			}
			c.dom[q][p], c.nd[q][p] = dom, nd
		}
	}
	for p := range pts {
		c.Points[p] = c.certifyPoint(p, n)
	}
	return c, true, nil
}

func (c *FrontCertificate) certifyPoint(p, n int) PointCertificate {
	if !c.usable[p] {
		return PointCertificate{Status: StatusOpen, Margin: math.NaN()}
	}
	var off, on, open []Decider
	for q := 0; q < n; q++ {
		if q == p {
			continue
		}
		switch {
		case c.dom[q][p] > 0:
			off = append(off, Decider{Other: q, Relation: "dominates", Excess: c.dom[q][p]})
		case c.nd[q][p] > 0:
			on = append(on, Decider{Other: q, Relation: "not_dominating", Excess: c.nd[q][p]})
		default:
			open = append(open, Decider{Other: q, Relation: "undecided", Excess: c.nd[q][p]})
		}
	}
	switch {
	case len(off) > 0:
		best := off[0].Excess
		for _, d := range off {
			best = math.Max(best, d.Excess)
		}
		return PointCertificate{Status: StatusOff, Deciders: off, Margin: best}
	case len(open) == 0:
		low := math.Inf(1)
		for _, d := range on {
			low = math.Min(low, d.Excess)
		}
		if len(on) == 0 { // the only point of its case: nothing can dominate it
			low = math.NaN()
		}
		return PointCertificate{Status: StatusOn, Deciders: on, Margin: low}
	}
	return PointCertificate{Status: StatusOpen, Deciders: open, Margin: math.NaN()}
}
