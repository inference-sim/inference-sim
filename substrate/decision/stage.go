package decision

import (
	"fmt"
	"math"
)

// Front names a set of objectives on which dominance is judged: X throughput per GPU, I
// interactivity, T the P90 time to first token.
type Front string

const (
	FrontXI  Front = "XI"
	FrontXT  Front = "XT"
	FrontIT  Front = "IT"
	FrontXIT Front = "XIT"
)

// Fronts lists the four fronts of a case, in the order outputs use.
var Fronts = []Front{FrontXI, FrontXT, FrontIT, FrontXIT}

// Objectives of a front: which of the point's three predictions it judges.
func (f Front) uses() (x, i, t bool) {
	return f == FrontXI || f == FrontXT || f == FrontXIT,
		f == FrontXI || f == FrontIT || f == FrontXIT,
		f == FrontXT || f == FrontIT || f == FrontXIT
}

// Answered reports whether the simulator predicted every objective the front judges. A point
// it did not answer on a front cannot be placed on it.
func (p Point) Answered(f Front) bool {
	x, i, t := f.uses()
	ok := func(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
	return (!x || ok(p.LogX)) && (!i || ok(p.LogI)) && (!t || ok(p.LogT))
}

// Stage is the decision stage: per front, the simulator model and the inputs each model takes, and
// the fallback model for the pairs the simulator does not answer.
type Stage struct {
	// Epsilon is the dominance tolerance the models were fitted with: a point dominates another
	// when it is better on every objective of a front by more than a factor 1+Epsilon.
	Epsilon  float64
	Features []string
	// Models is the simulator model of each front: fitted on pairs whose two points the simulator
	// answers, monotone in its predicted differences.
	Models map[Front]*Model
	// Fallback is the fallback model of each front, or nil. It takes the same inputs with the
	// simulator's differences missing, and was fitted on every pair. A stage without it places
	// only the points the simulator answered.
	Fallback map[Front]*Model
	// Cert is the certification of the artifact, or nil: a stage without it certifies no pair.
	Cert   *Certification
	masked []int // positions in Features that the fallback reads as missing
}

// Basis says which model answered a pair.
type Basis string

const (
	// BasisSimulator: the simulator answered both points on the front, and the simulator model gave the probabilities.
	BasisSimulator Basis = "simulator"
	// BasisFallback: the simulator did not answer one point or both; the fallback gave the probabilities, and they are estimates (DEC-3).
	BasisFallback Basis = "fallback"
)

// setMasked records which features the fallback models read as missing.
func (s *Stage) setMasked(names []string) {
	s.masked = nil
	for i, f := range s.Features {
		for _, n := range names {
			if f == n {
				s.masked = append(s.masked, i)
			}
		}
	}
}

// HasFallback reports whether the stage can place a point the simulator did not answer.
func (s *Stage) HasFallback() bool { return len(s.Fallback) > 0 }

// Raw is the model's estimate g_pq that p dominates q on the front, before normalisation.
func (s *Stage) Raw(f Front, p, q Point) (float64, error) {
	m := s.Models[f]
	if m == nil {
		return 0, fmt.Errorf("the stage has no model for front %s", f)
	}
	row, err := PairFeatures(s.Features, p, q)
	if err != nil {
		return 0, err
	}
	return m.Predict(row)
}

// RawFallback is the fallback model's estimate g_pq that p dominates q on the front, before normalisation.
// The simulator's differences are passed as missing, as they were in every row the model was fitted on.
func (s *Stage) RawFallback(f Front, p, q Point) (float64, error) {
	m := s.Fallback[f]
	if m == nil {
		return 0, fmt.Errorf("the stage has no fallback model for front %s", f)
	}
	row, err := PairFeatures(s.Features, p, q)
	if err != nil {
		return 0, err
	}
	for _, i := range s.masked {
		row[i] = float32(math.NaN())
	}
	return m.Predict(row)
}

// Pair returns the probabilities that p dominates q and that q dominates p. The model is trained on both
// orderings of every pair, and two points cannot dominate each other, so its two estimates are
// normalised: pi_pq = g_pq / max(1, g_pq + g_qp). Hence pi_pq + pi_qp <= 1, and Pair(f, q, p)
// returns the same two values swapped.
func (s *Stage) Pair(f Front, p, q Point) (pq, qp float64, err error) {
	gpq, err := s.Raw(f, p, q)
	if err != nil {
		return 0, 0, err
	}
	gqp, err := s.Raw(f, q, p)
	if err != nil {
		return 0, 0, err
	}
	d := math.Max(1, gpq+gqp)
	return gpq / d, gqp / d, nil
}

// Combined returns the probabilities that p dominates q and that q dominates p, and which model gave
// them. A pair whose two points the simulator answers on the front goes to the simulator model; any other
// pair goes to the fallback. Either way the two estimates of the pair are normalised together, so the
// two probabilities sum to at most one and asking in the other order returns the same two numbers
// swapped (DEC-4). Without a fallback a pair the simulator does not answer is an error.
func (s *Stage) Combined(f Front, p, q Point) (pq, qp float64, basis Basis, err error) {
	if p.Answered(f) && q.Answered(f) {
		pq, qp, err = s.Pair(f, p, q)
		return pq, qp, BasisSimulator, err
	}
	if !s.HasFallback() {
		return 0, 0, "", fmt.Errorf("the simulator did not answer %s or %s on front %s, and the stage has no fallback", p.ID, q.ID, f)
	}
	gpq, err := s.RawFallback(f, p, q)
	if err != nil {
		return 0, 0, "", err
	}
	gqp, err := s.RawFallback(f, q, p)
	if err != nil {
		return 0, 0, "", err
	}
	d := math.Max(1, gpq+gqp)
	return gpq / d, gqp / d, BasisFallback, nil
}

// PairBasis names the model that answers the pair on the front.
func (s *Stage) PairBasis(f Front, p, q Point) Basis {
	if p.Answered(f) && q.Answered(f) {
		return BasisSimulator
	}
	return BasisFallback
}

// Membership is the stage's answer for one point on one front.
type Membership struct {
	// Answered is false when the simulator gave no prediction for an objective of the front. Without a
	// fallback the point then has no membership: OnFront and FrontScore are zero and meaningless.
	Answered bool
	// Estimated is true when the stage placed a point the simulator did not answer, by its
	// fallback (DEC-3). Every value of such a point is an estimate. Exactly one of Answered and
	// Estimated is true when the point is placed.
	Estimated bool
	// OnFront: the point is in a source component of the dominance graph of the case (see
	// OnFrontSet). With no cycle among the pairwise judgements that is: no other placed point
	// dominates it with probability above one half.
	OnFront bool
	// FrontScore ranks the points of one case: the product over the other placed points q of
	// 1 - pi_qp, so it is 1 for a point nothing challenges and falls as challengers are added. It is
	// an uncalibrated score and not a probability. The pairwise events "q dominates p" are not
	// independent, the product shrinks mechanically with the number of candidates, and it was never
	// fitted or checked against measured fronts. Compare it between points of one case and nowhere else.
	FrontScore float64
}

// OnFrontSet says which points are on the predicted front, given pi[q][p], the probability that q
// dominates p (NaN where a pair is not judged), and placed, the points that take part. Draw an edge
// q -> p when pi[q][p] is above one half: q dominates p. The predicted front is the points of the
// source components of that graph, the strongly connected components that no edge from another
// component enters. Without a cycle every component is one point, a source is a point nothing
// dominates, and this is the rule "no point dominates it with probability above one half". With a
// cycle (a beats b, b beats c, c beats a, each above one half) the points of the cycle stand or fall
// together, where the one-point rule would drop every one of them. A graph with at least one placed
// point has a source component, so the predicted front is never empty.
func OnFrontSet(pi [][]float64, placed []bool) []bool {
	n := len(pi)
	edge := func(q, p int) bool { return q != p && placed[q] && placed[p] && pi[q][p] > 0.5 }
	// Kosaraju: order the points by finishing time on the graph, then label components on its reverse.
	seen := make([]bool, n)
	var order []int
	var visit func(v int)
	visit = func(v int) {
		seen[v] = true
		for w := 0; w < n; w++ {
			if !seen[w] && edge(v, w) {
				visit(w)
			}
		}
		order = append(order, v)
	}
	for v := 0; v < n; v++ {
		if placed[v] && !seen[v] {
			visit(v)
		}
	}
	comp := make([]int, n)
	for i := range comp {
		comp[i] = -1
	}
	var label func(v, c int)
	label = func(v, c int) {
		comp[v] = c
		for w := 0; w < n; w++ {
			if comp[w] < 0 && edge(w, v) {
				label(w, c)
			}
		}
	}
	ncomp := 0
	for i := len(order) - 1; i >= 0; i-- {
		if v := order[i]; comp[v] < 0 {
			label(v, ncomp)
			ncomp++
		}
	}
	entered := make([]bool, ncomp)
	for q := 0; q < n; q++ {
		for p := 0; p < n; p++ {
			if edge(q, p) && comp[q] != comp[p] {
				entered[comp[p]] = true
			}
		}
	}
	on := make([]bool, n)
	for v := 0; v < n; v++ {
		on[v] = placed[v] && !entered[comp[v]]
	}
	return on
}

// Front places each point of one case on front f. pi[p][q] is the probability that p dominates
// q (NaN on the diagonal, and, for a stage without a fallback, where either point is unanswered).
// With a fallback every point is placed: a pair the simulator answers on both points is judged by
// the simulator model, any other pair by the fallback, and a point the simulator did not answer
// is marked Estimated. Without a fallback only the answered points are compared.
func (s *Stage) Front(f Front, pts []Point) (m []Membership, pi [][]float64, err error) {
	n := len(pts)
	m = make([]Membership, n)
	pi = make([][]float64, n)
	fb := s.HasFallback()
	placed := make([]bool, n)
	for i := range pi {
		pi[i] = make([]float64, n)
		for j := range pi[i] {
			pi[i][j] = math.NaN()
		}
		a := pts[i].Answered(f)
		placed[i] = a || fb
		m[i] = Membership{Answered: a, Estimated: !a && fb, OnFront: true, FrontScore: 1}
	}
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			if !placed[i] || !placed[j] {
				continue
			}
			a, b, _, err := s.Combined(f, pts[i], pts[j])
			if err != nil {
				return nil, nil, err
			}
			pi[i][j], pi[j][i] = a, b
		}
	}
	on := OnFrontSet(pi, placed)
	for j := 0; j < n; j++ {
		if !placed[j] {
			m[j] = Membership{}
			continue
		}
		m[j].OnFront = on[j]
		for i := 0; i < n; i++ {
			if i != j && placed[i] {
				m[j].FrontScore *= 1 - pi[i][j]
			}
		}
	}
	return m, pi, nil
}

// objectiveNames names the objectives of the front in the order objectives lists them: X throughput per GPU, I interactivity, T time to first token.
func (f Front) objectiveNames() []string {
	x, i, t := f.uses()
	var n []string
	for _, o := range []struct {
		on   bool
		name string
	}{{x, "X"}, {i, "I"}, {t, "T"}} {
		if o.on {
			n = append(n, o.name)
		}
	}
	return n
}

// CertifiedBound is the one bound of a version 3 artifact on the front, and whether the stage has it. A version 4
// artifact has a bound for each objective and regime, which PairBounds gives; here it has none.
func (s *Stage) CertifiedBound(f Front) (float64, bool) {
	if s.Cert == nil {
		return 0, false
	}
	b, ok := s.Cert.Fronts[string(f)]
	if !ok || b.Bound == nil {
		return 0, false
	}
	return *b.Bound, true
}

// lengthsStated reports whether the point's workload has fixed input and output lengths: a replayed trace or an agentic workload states none.
func (p Point) lengthsStated() bool {
	return !math.IsNaN(p.LISL) && !math.IsNaN(p.LOSL)
}

// PairStratum is the stratum of the pair of points: the workload regime (fixed-length when both state their lengths) and the pair kind (one
// setting when the engines are the same and at most one setting differs).
func PairStratum(p, q Point) string {
	regime := RegimeOther
	if p.lengthsStated() && q.lengthsStated() {
		regime = RegimeFixedLength
	}
	kind := KindSeveral
	if sameFigure(p.Engine, q.Engine) && settingsDiffering(p, q) <= 1 {
		kind = KindOneSetting
	}
	return regime + "/" + kind
}

// sameFigure compares two figures a point may leave missing: two missing figures are equal.
func sameFigure(a, b float64) bool {
	if math.IsNaN(a) || math.IsNaN(b) {
		return math.IsNaN(a) && math.IsNaN(b)
	}
	return math.Round(a*1e9) == math.Round(b*1e9)
}

// settingsDiffering counts the settings in which two points differ: the layout kind, the parallel degrees of the main pool, disaggregation,
// speculation, the two batch limits and the prefill share. The GPU count follows from them.
func settingsDiffering(p, q Point) int {
	n := 0
	if p.Kind != q.Kind {
		n++
	}
	for _, c := range [][2]float64{{p.TP, q.TP}, {p.EP, q.EP}, {p.DP, q.DP}, {p.PD, q.PD}, {p.Spec, q.Spec}, {p.Seqs, q.Seqs}, {p.Btok, q.Btok}, {p.PDFrac, q.PDFrac}} {
		if !sameFigure(c[0], c[1]) {
			n++
		}
	}
	return n
}

// PairBounds gives the bound on each objective of the front, in the order objectives lists them, that the pair's
// margins must exceed, and whether the stage has them. A version 3 artifact's one bound stands for every objective of
// every pair. A version 4 artifact's are those of the pair's stratum; a stratum with too few training pairs has none.
func (s *Stage) PairBounds(f Front, p, q Point) ([]float64, bool) {
	if s.Cert == nil {
		return nil, false
	}
	fb, ok := s.Cert.Fronts[string(f)]
	if !ok {
		return nil, false
	}
	names := f.objectiveNames()
	out := make([]float64, len(names))
	if len(fb.Strata) == 0 {
		if fb.Bound == nil {
			return nil, false
		}
		for k := range out {
			out[k] = *fb.Bound
		}
		return out, true
	}
	r, ok := fb.Strata[PairStratum(p, q)]
	if !ok || r.Bounds == nil {
		return nil, false
	}
	for k, n := range names {
		v, ok := r.Bounds[n]
		if !ok {
			return nil, false
		}
		out[k] = v
	}
	return out, true
}

// HasCertification reports whether the stage can certify some pair on the front: it has a bound for it, in some stratum.
func (s *Stage) HasCertification(f Front) bool {
	if s.Cert == nil {
		return false
	}
	fb, ok := s.Cert.Fronts[string(f)]
	if !ok {
		return false
	}
	if len(fb.Strata) == 0 {
		return fb.Bound != nil
	}
	for _, r := range fb.Strata {
		if r.Bounds != nil {
			return true
		}
	}
	return false
}

// Certified reports whether the stage certifies that the predicted dominance relation of p and q on the
// front is the measured one: the simulator answered both points on the front, and the pair's margins exceed the
// bounds of its stratum, strictly, as Theorem 1 asks. A pair with a point the simulator did not answer on the front
// (an estimated point) is never certified, nor is any pair of a stratum the artifact has no bound for.
//
// With D the simulator's predicted difference p minus q on each objective of the front (log scale, time to first
// token negated), e = log(1 + Epsilon) and b the pair's bound on each objective, the ordered pair (p, q) is
// certified dominating when D_k - e > b_k on every objective, and certified non-dominating when e - D_k > b_k on
// some objective. The pair is certified when one order is certified dominating, or both are certified non-dominating.
func (s *Stage) Certified(f Front, p, q Point) bool {
	bound, ok := s.PairBounds(f, p, q)
	if !ok || !p.Answered(f) || !q.Answered(f) {
		return false
	}
	e := math.Log(1 + s.Epsilon)
	d := f.objectives(p, q)
	neg := make([]float64, len(d))
	for i := range d {
		neg[i] = -d[i]
	}
	dom, ndPQ, ndQP := true, false, false
	domRev := true
	for k := range d {
		dom = dom && d[k]-e > bound[k]
		domRev = domRev && neg[k]-e > bound[k]
		ndPQ = ndPQ || e-d[k] > bound[k]
		ndQP = ndQP || e-neg[k] > bound[k]
	}
	return dom || domRev || (ndPQ && ndQP)
}

// objectives lists the predicted differences p minus q on the front's objectives, higher better.
func (f Front) objectives(p, q Point) []float64 {
	x, i, t := f.uses()
	var d []float64
	if x {
		d = append(d, p.LogX-q.LogX)
	}
	if i {
		d = append(d, p.LogI-q.LogI)
	}
	if t {
		d = append(d, -(p.LogT - q.LogT))
	}
	return d
}

func margin(d []float64, e float64) float64 {
	dominates := true
	for _, v := range d {
		dominates = dominates && v > e
	}
	m := math.Inf(1)
	if !dominates {
		m = math.Inf(-1)
	}
	for _, v := range d {
		if dominates {
			m = math.Min(m, v-e)
		} else {
			m = math.Max(m, e-v)
		}
	}
	return m
}

// PredictedDominance reports whether the simulator's own predictions put p above q by more than the
// tolerance on every objective of the front: the relation whose margin Certified tests. False when
// either point is not answered on the front.
func (s *Stage) PredictedDominance(f Front, p, q Point) bool {
	if !p.Answered(f) || !q.Answered(f) {
		return false
	}
	e := math.Log(1 + s.Epsilon)
	for _, v := range f.objectives(p, q) {
		if !(v > e) {
			return false
		}
	}
	return true
}

// SimulatorFront places the points of one case on front f by the simulator's own predictions alone: pi[p][q] is 1 when p dominates q by
// more than the tolerance on every objective of the front, 0 when q dominates p, and 0.5 when neither does. The front is formed from it as
// Front forms it from the stage's probabilities. ok is false, and nothing else is returned, unless the simulator answered every point
// on the front: the simulator has no verdict on a point it did not answer.
func (s *Stage) SimulatorFront(f Front, pts []Point) (m []Membership, pi [][]float64, ok bool) {
	n := len(pts)
	for _, p := range pts {
		if !p.Answered(f) {
			return nil, nil, false
		}
	}
	pi = make([][]float64, n)
	placed := make([]bool, n)
	for i := range pi {
		pi[i] = make([]float64, n)
		for j := range pi[i] {
			pi[i][j] = math.NaN()
		}
		placed[i] = true
	}
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			switch {
			case s.PredictedDominance(f, pts[i], pts[j]):
				pi[i][j], pi[j][i] = 1, 0
			case s.PredictedDominance(f, pts[j], pts[i]):
				pi[i][j], pi[j][i] = 0, 1
			default:
				pi[i][j], pi[j][i] = 0.5, 0.5
			}
		}
	}
	on := OnFrontSet(pi, placed)
	m = make([]Membership, n)
	for j := range m {
		m[j] = Membership{Answered: true, OnFront: on[j], FrontScore: 1}
		for i := 0; i < n; i++ {
			if i != j {
				m[j].FrontScore *= 1 - pi[i][j]
			}
		}
	}
	return m, pi, true
}
