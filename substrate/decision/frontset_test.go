package decision

import (
	"math/rand"
	"testing"
)

// matrix builds pi from the edges given: pi[q][p] = 0.9 for each (q, p) in dominates, 0 elsewhere.
func matrix(n int, dominates [][2]int) [][]float64 {
	pi := make([][]float64, n)
	for i := range pi {
		pi[i] = make([]float64, n)
	}
	for _, e := range dominates {
		pi[e[0]][e[1]] = 0.9
	}
	return pi
}

func allPlaced(n int) []bool {
	p := make([]bool, n)
	for i := range p {
		p[i] = true
	}
	return p
}

// oneHalfRule is the rule the stage used before cycles were handled: a point is on the front unless some other
// placed point dominates it with probability above one half.
func oneHalfRule(pi [][]float64, placed []bool) []bool {
	on := make([]bool, len(pi))
	for p := range pi {
		on[p] = placed[p]
		for q := range pi {
			if q != p && placed[q] && placed[p] && pi[q][p] > 0.5 {
				on[p] = false
			}
		}
	}
	return on
}

// With no cycle among the pairwise judgements the predicted front is exactly the points nothing dominates with probability above one half.
func TestTheFrontOfAnAcyclicCaseIsTheOneHalfRule(t *testing.T) {
	r := rand.New(rand.NewSource(5))
	for trial := 0; trial < 300; trial++ {
		n := 2 + r.Intn(9)
		order := r.Perm(n) // an edge only from an earlier to a later point of this order, so no cycle
		pi := make([][]float64, n)
		for i := range pi {
			pi[i] = make([]float64, n)
		}
		for a := 0; a < n; a++ {
			for b := a + 1; b < n; b++ {
				if r.Float64() < 0.5 {
					pi[order[a]][order[b]] = 0.5 + 0.5*r.Float64()
				} else {
					pi[order[b]][order[a]] = 0.5 * r.Float64() // at most one half: no edge
				}
			}
		}
		placed := allPlaced(n)
		got, want := OnFrontSet(pi, placed), oneHalfRule(pi, placed)
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("trial %d point %d: on front %v, the one-half rule says %v\n%v", trial, i, got[i], want[i], pi)
			}
		}
	}
}

// a beats b, b beats c, c beats a, each with probability 0.9, and nothing else dominates any of them: the one-half rule drops all three and the
// front would be empty. They stand or fall together, so all three are on the front.
func TestAThreeCycleWithNoOutsideDominatorIsAllOnTheFront(t *testing.T) {
	pi := matrix(3, [][2]int{{0, 1}, {1, 2}, {2, 0}})
	for _, on := range [][]bool{OnFrontSet(pi, allPlaced(3))} {
		if !on[0] || !on[1] || !on[2] {
			t.Errorf("on front %v, want all three", on)
		}
	}
	if w := oneHalfRule(pi, allPlaced(3)); w[0] || w[1] || w[2] {
		t.Fatalf("the one-half rule should drop all three here, got %v: the test no longer shows the cycle", w)
	}
}

// The same cycle, with a fourth point that dominates one of the three: the whole cycle is dominated from outside and is off the front; the dominator is on it.
func TestACycleDominatedFromOutsideIsOffTheFront(t *testing.T) {
	pi := matrix(4, [][2]int{{0, 1}, {1, 2}, {2, 0}, {3, 1}})
	on := OnFrontSet(pi, allPlaced(4))
	if on[0] || on[1] || on[2] || !on[3] {
		t.Errorf("on front %v, want only the outside dominator", on)
	}
}

// A point the stage does not place takes no part: it is on no front and dominates nothing.
func TestAnUnplacedPointTakesNoPartInTheFront(t *testing.T) {
	pi := matrix(3, [][2]int{{2, 0}, {2, 1}})
	placed := []bool{true, true, false}
	on := OnFrontSet(pi, placed)
	if !on[0] || !on[1] || on[2] {
		t.Errorf("on front %v, want the two placed points on it and the unplaced one off", on)
	}
}

// For any pairwise probabilities (each pair's two summing to at most one, as the stage's are), the predicted front is not empty and a point
// that nothing dominates with probability above one half is on it.
func TestTheFrontIsNeverEmptyAndKeepsEveryUndominatedPoint(t *testing.T) {
	r := rand.New(rand.NewSource(9))
	for trial := 0; trial < 2000; trial++ {
		n := 1 + r.Intn(12)
		pi := make([][]float64, n)
		for i := range pi {
			pi[i] = make([]float64, n)
		}
		for a := 0; a < n; a++ {
			for b := a + 1; b < n; b++ {
				x := r.Float64()
				pi[a][b], pi[b][a] = x, r.Float64()*(1-x)
				if r.Intn(2) == 0 {
					pi[a][b], pi[b][a] = pi[b][a], pi[a][b]
				}
				if r.Intn(7) == 0 { // a pair the stage did not judge
					pi[a][b], pi[b][a] = 0, 0
				}
			}
		}
		placed := allPlaced(n)
		on, rule := OnFrontSet(pi, placed), oneHalfRule(pi, placed)
		any := false
		for i := range on {
			any = any || on[i]
			if rule[i] && !on[i] {
				t.Fatalf("trial %d: point %d is dominated by none above one half yet is off the front\n%v", trial, i, pi)
			}
		}
		if !any {
			t.Fatalf("trial %d: an empty front\n%v", trial, pi)
		}
	}
}

// Stage.Front applies the rule to the stage's own probabilities: whatever the case, some point is on the front.
func TestStageFrontPlacesAtLeastOnePointOnEveryFront(t *testing.T) {
	s := loadArtifactStage(t)
	r := randSource(3)
	for trial := 0; trial < 60; trial++ {
		pts := randomPoints(t, r, 2+trial%7)
		for _, f := range Fronts {
			m, _, err := s.Front(f, pts)
			if err != nil {
				t.Fatal(err)
			}
			any := false
			for _, x := range m {
				any = any || x.OnFront
			}
			if !any {
				t.Fatalf("front %s trial %d: no point on the front", f, trial)
			}
		}
	}
}

func randSource(seed int64) *rand.Rand { return rand.New(rand.NewSource(seed)) }
