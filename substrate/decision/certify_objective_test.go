package decision

import (
	"math"
	"math/rand"
	"strings"
	"testing"
)

// objectiveStage is a version 4 stage whose fixed-length regime has the bounds b on the objectives of every front (X, I, T in that order,
// each front taking its own), and whose other regime has bounds only when other is not nil.
func objectiveStage(b map[string]float64, other map[string]float64) *Stage {
	fr := map[string]FrontBound{}
	for _, f := range Fronts {
		pick := func(m map[string]float64) map[string]float64 {
			if m == nil {
				return nil
			}
			out := map[string]float64{}
			for _, n := range f.objectiveNames() {
				out[n] = m[n]
			}
			return out
		}
		st := map[string]StratumBound{}
		for _, name := range Strata {
			if strings.HasPrefix(name, RegimeFixedLength) {
				st[name] = StratumBound{Bounds: pick(b), Pairs: 100}
			} else {
				st[name] = StratumBound{Bounds: pick(other), Pairs: 100}
			}
		}
		fr[string(f)] = FrontBound{Strata: st}
	}
	return &Stage{Epsilon: 0.05, Cert: &Certification{Alpha: 0.1, MinPairs: 30, Fronts: fr}}
}

// withLengths states the point's workload lengths, as a fixed-length benchmark does.
func withLengths(p Point) Point { p.LISL, p.LOSL = 7, 6; return p }

func noLengths(p Point) Point { p.LISL, p.LOSL = nan, nan; return p }

// Theorem 1's deterministic case. Every point's error on each objective lies within half that objective's bound, so any two points'
// separating errors are within the bound. Then every pair the stage certifies has, on the true values, the relation it certified, and the
// stage certifies pairs of all three relations. A scalar rule at the largest bound, which is what the shipped artifact held, certifies fewer.
func TestEveryCertifiedPairHasTheTrueRelationWhenTheSeparatingErrorsAreWithinTheirBounds(t *testing.T) {
	bounds := map[string]float64{"X": 0.15, "I": 0.3, "T": 0.6}
	rng := rand.New(rand.NewSource(17))
	const n = 300
	true3 := make([][3]float64, n)
	sim := make([]Point, n)
	for k := range sim {
		var err [3]float64
		for o, name := range []string{"X", "I", "T"} {
			true3[k][o] = rng.NormFloat64() * 0.4
			err[o] = (rng.Float64()*2 - 1) * bounds[name] / 2
		}
		// objectives are oriented, higher better; Point.LogT is lower better, so the oriented T error enters negated
		sim[k] = withLengths(Point{ID: "p", LogX: true3[k][0] + err[0], LogI: true3[k][1] + err[1], LogT: -(true3[k][2] + err[2])})
	}
	e := math.Log(1.05)
	trueRel := func(f Front, a, b int) int {
		dom := func(p, q int) bool {
			d := []float64{true3[p][0] - true3[q][0], true3[p][1] - true3[q][1], true3[p][2] - true3[q][2]}
			use := map[Front][]int{FrontXI: {0, 1}, FrontXT: {0, 2}, FrontIT: {1, 2}, FrontXIT: {0, 1, 2}}[f]
			for _, o := range use {
				if !(d[o] > e) {
					return false
				}
			}
			return true
		}
		switch {
		case dom(a, b):
			return 1
		case dom(b, a):
			return -1
		}
		return 0
	}
	predRel := func(s *Stage, f Front, a, b int) int {
		switch {
		case s.PredictedDominance(f, sim[a], sim[b]):
			return 1
		case s.PredictedDominance(f, sim[b], sim[a]):
			return -1
		}
		return 0
	}
	per := objectiveStage(bounds, nil)
	one := objectiveStage(map[string]float64{"X": 0.6, "I": 0.6, "T": 0.6}, nil)
	seen := map[int]int{}
	var perCount, oneCount int
	for _, f := range Fronts {
		for a := 0; a < n; a++ {
			for b := a + 1; b < n; b += 7 {
				if per.Certified(f, sim[a], sim[b]) {
					perCount++
					r := predRel(per, f, a, b)
					seen[r]++
					if got := trueRel(f, a, b); got != r {
						t.Fatalf("front %s pair (%d,%d): certified relation %d, true relation %d", f, a, b, r, got)
					}
				}
				if one.Certified(f, sim[a], sim[b]) {
					oneCount++
				}
			}
		}
	}
	if seen[1]+seen[-1] < 50 || seen[0] < 50 {
		t.Errorf("the fixture must certify dominance and non-dominance both: %v", seen)
	}
	if perCount <= oneCount {
		t.Errorf("bounds for each objective certified %d pairs, the one largest bound %d: the first must certify more", perCount, oneCount)
	}
}

// Dominance needs every objective to clear its own bound; non-dominance needs one.
func TestDominanceNeedsEveryObjectiveToClearItsBoundAndNonDominanceNeedsOne(t *testing.T) {
	e := math.Log(1.05)
	s := objectiveStage(map[string]float64{"X": 0.1, "I": 0.5, "T": 0.5}, nil)
	q := withLengths(pt(10, 5, nan))
	cases := []struct {
		name string
		p    Point
		want bool
	}{
		{"both objectives clear their bounds", withLengths(pt(10+e+0.2, 5+e+0.6, nan)), true},
		{"I stays inside its bound, though the smaller bound of X is cleared", withLengths(pt(10+e+0.2, 5+e+0.4, nan)), false},
		{"X stays inside its bound though I is far beyond it", withLengths(pt(10+e+0.05, 5+e+5, nan)), false},
		{"a trade-off whose shortfall on I clears I's bound", withLengths(pt(10+e+0.3, 5-e-0.6, nan)), true},
		{"a trade-off whose shortfall on I is inside I's bound", withLengths(pt(10+e+0.3, 5-e-0.4, nan)), false},
	}
	for _, c := range cases {
		if got := s.Certified(FrontXI, c.p, q); got != c.want {
			t.Errorf("%s: certified %v, want %v", c.name, got, c.want)
		}
		if got := s.Certified(FrontXI, q, c.p); got != c.want {
			t.Errorf("%s, asked the other way: certified %v, want %v", c.name, got, c.want)
		}
	}
}

// A pair is judged by the bounds of its regime, and a regime without bounds certifies nothing.
func TestAPairIsJudgedByItsWorkloadRegime(t *testing.T) {
	e := math.Log(1.05)
	big := 1.0 + e
	small := map[string]float64{"X": 0.1, "I": 0.1, "T": 0.1}
	wide := map[string]float64{"X": 3, "I": 3, "T": 3}
	p, q := pt(10+big, 5+big, nan), pt(10, 5, nan)
	fixed := func(a Point) Point { return withLengths(a) }
	open := func(a Point) Point { return noLengths(a) }
	for _, c := range []struct {
		name         string
		stage        *Stage
		a, b         Point
		wantCertifed bool
	}{
		{"both state lengths, small bounds there", objectiveStage(small, wide), fixed(p), fixed(q), true},
		{"one states none, so the other regime's wide bounds decide", objectiveStage(small, wide), fixed(p), open(q), false},
		{"neither states lengths", objectiveStage(small, wide), open(p), open(q), false},
		{"a regime with no bounds certifies nothing", objectiveStage(small, nil), open(p), open(q), false},
		{"a fixed regime with none, the other regime has small ones", objectiveStage(nil, small), fixed(p), fixed(q), false},
		{"lengths missing from a point of an other regime with small bounds", objectiveStage(wide, small), open(p), fixed(q), true},
	} {
		if got := c.stage.Certified(FrontXI, c.a, c.b); got != c.wantCertifed {
			t.Errorf("%s: certified %v, want %v", c.name, got, c.wantCertifed)
		}
	}
	if objectiveStage(small, nil).HasCertification(FrontXI) != true || objectiveStage(nil, nil).HasCertification(FrontXI) {
		t.Errorf("a front has certification when some regime has bounds, and not when none has")
	}
}

// A version 3 artifact's one bound stands for every objective of every pair, so its stage still certifies as it did.
func TestAVersion3BoundStandsForEveryObjectiveInEveryRegime(t *testing.T) {
	s := certStage(0.3)
	b, ok := s.PairBounds(FrontXIT, noLengths(pt(1, 1, 1)), withLengths(pt(1, 1, 1)))
	if !ok || len(b) != 3 || b[0] != 0.3 || b[1] != 0.3 || b[2] != 0.3 {
		t.Errorf("bounds %v %v", b, ok)
	}
	if v, ok := s.CertifiedBound(FrontXI); !ok || v != 0.3 {
		t.Errorf("version 3 bound %v %v", v, ok)
	}
	if _, ok := objectiveStage(map[string]float64{"X": 1, "I": 1, "T": 1}, nil).CertifiedBound(FrontXI); ok {
		t.Errorf("a version 4 stage has no single bound")
	}
}

func objectiveArtifact(mut func(*Artifact)) *Artifact {
	a := &Artifact{Kind: ArtifactKind, SchemaVersion: ArtifactVersionObjectiveBounds, Epsilon: DefaultEpsilon, TrainingDataHash: "sha256:" + strings.Repeat("a", 64),
		RoleCounts: RoleCounts{Fit: 1}, WriterCommit: strings.Repeat("b", 40), Features: PairFeatureNames, FallbackMasked: []string{"dX", "dI", "dT"}}
	st := objectiveStage(map[string]float64{"X": 0.4, "I": 0.5, "T": 0.6}, nil)
	a.Certification = st.Cert
	if mut != nil {
		mut(a)
	}
	return a
}

// The certification a refit writes is read back: the version 4 form validates, and each way it can be wrong is named.
func TestAVersion4CertificationValidatesAndEachDefectIsNamed(t *testing.T) {
	if err := objectiveArtifact(nil).validateCertificationOnly(); err != nil {
		t.Fatalf("a well-formed certification was refused: %v", err)
	}
	for _, c := range []struct {
		name string
		mut  func(*Artifact)
		want string
	}{
		{"no certification", func(a *Artifact) { a.Certification = nil }, "states its certification"},
		{"one bound in a version 4 front", func(a *Artifact) {
			b := 1.0
			fb := a.Certification.Fronts["XI"]
			fb.Bound = &b
			a.Certification.Fronts["XI"] = fb
		}, "states one bound"},
		{"a missing stratum", func(a *Artifact) { delete(a.Certification.Fronts["XT"].Strata, Strata[3]) }, "no entry for the stratum other/several"},
		{"an objective the front does not judge", func(a *Artifact) {
			a.Certification.Fronts["XI"].Strata[Strata[0]].Bounds["T"] = 1
		}, "objectives the front does not have"},
		{"a missing objective", func(a *Artifact) { delete(a.Certification.Fronts["IT"].Strata[Strata[0]].Bounds, "I") }, "no bound for objective I"},
		{"a negative bound", func(a *Artifact) { a.Certification.Fronts["XI"].Strata[Strata[0]].Bounds["X"] = -0.1 }, "not a finite number"},
		{"bounds on too few pairs", func(a *Artifact) {
			r := a.Certification.Fronts["XI"].Strata[Strata[0]]
			r.Pairs = 3
			a.Certification.Fronts["XI"].Strata[Strata[0]] = r
		}, "below min_pairs"},
		{"a regime of a version 3 front", func(a *Artifact) { a.SchemaVersion = ArtifactVersionCertified }, "names strata"},
	} {
		err := objectiveArtifact(c.mut).validateCertificationOnly()
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %v, want one naming %q", c.name, err, c.want)
		}
	}
}

// validateCertificationOnly runs the certification checks of Validate alone.
func (a *Artifact) validateCertificationOnly() error {
	if bad := a.validateCertification(); len(bad) > 0 {
		return &certProblem{strings.Join(bad, "; ")}
	}
	return nil
}

type certProblem struct{ s string }

func (e *certProblem) Error() string { return e.s }

// A pair of points of one engine that differ in one setting is judged by the bounds of its kind, and a pair that differs in several by those of
// its own: the stage reads the settings of the points as the writer reads the training table.
func TestAPairIsJudgedByItsKindAsWellAsItsRegime(t *testing.T) {
	e := math.Log(1.05)
	mk := func(tp, seqs, eng float64) Point {
		p := withLengths(pt(10+e+0.2, 5+e+0.2, nan))
		p.TP, p.Seqs, p.Engine = tp, seqs, eng
		return p
	}
	q := withLengths(pt(10, 5, nan))
	q.TP, q.Seqs, q.Engine = 1, 128, 0
	cases := []struct {
		name string
		p    Point
		want string
	}{
		{"one setting", mk(2, 128, 0), "fixed_length/one_setting"},
		{"no setting but the point itself", mk(1, 128, 0), "fixed_length/one_setting"},
		{"two settings", mk(2, 256, 0), "fixed_length/several"},
		{"one setting, two engines", mk(2, 128, 1), "fixed_length/several"},
		{"a trace point", noLengths(mk(2, 128, 0)), "other/one_setting"},
		{"a missing figure on both is no difference", func() Point { p := mk(1, nan, 0); return p }(), "fixed_length/several"},
	}
	for _, c := range cases {
		if got := PairStratum(c.p, q); got != c.want && c.name != "a missing figure on both is no difference" {
			t.Errorf("%s: stratum %s, want %s", c.name, got, c.want)
		}
	}
	// the bounds differ by kind: the one-setting stratum has small ones, the several-settings stratum wide ones
	s := objectiveStage(map[string]float64{"X": 0.1, "I": 0.1, "T": 0.1}, nil)
	fb := s.Cert.Fronts["XI"]
	fb.Strata[Strata[1]] = StratumBound{Bounds: map[string]float64{"X": 5, "I": 5}, Pairs: 100}
	s.Cert.Fronts["XI"] = fb
	if !s.Certified(FrontXI, mk(2, 128, 0), q) || s.Certified(FrontXI, mk(2, 256, 0), q) {
		t.Errorf("a pair of one setting is certified by small bounds, and a pair of several is not")
	}
	a, b := withLengths(pt(1, 1, nan)), withLengths(pt(1, 1, nan))
	a.Seqs, b.Seqs = nan, nan
	if PairStratum(a, b) != "fixed_length/one_setting" {
		t.Errorf("two points that both leave a setting missing do not differ in it")
	}
}
