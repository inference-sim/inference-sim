package estimate

import (
	"math"
	"testing"
)

// series builds a modulation of n slices of one second: decoding(i) requests decoding in slice i, and sends(i)
// prompts of 1024 tokens reaching the engine in it.
// modPricer prices a prompt token high enough that a prompt's chunk is a large part of a step.
var modPricer = linearPricer{0.004, 2e-5, 8e-5}

func series(n int, decoding func(i int) float64, sends func(i int) int) *Modulation {
	m := &Modulation{Slice: 1}
	for i := 0; i < n; i++ {
		// the count is steady within a slice: its square's average is the square of its mean
		m.Decoding = append(m.Decoding, decoding(i))
		m.DecodingSq = append(m.DecodingSq, decoding(i)*decoding(i))
		for k := 0; k < sends(i); k++ {
			m.Sends = append(m.Sends, Send{At: float64(i) + (float64(k)+0.5)/float64(sends(i)), Fresh: 1024})
		}
	}
	return m
}

func modulatedTPOT(t *testing.T, m *Modulation, rate float64) Result {
	t.Helper()
	l := openLoad()
	o := Open{Rate: rate, ArrivalSCV: 1, Span: (l.Requests - 1) / rate}
	r, err := SolveOpen(l, o, modPricer)
	if err != nil {
		t.Fatal(err)
	}
	r, ok := Modulate(l, o, modPricer, r, m)
	if !ok {
		t.Fatal("the series was not read")
	}
	return r
}

// A series that never varies is the independent form's loop: its decoding requests meet the step the open form
// prices at that batch and that prompt rate.
func TestAModulatedSeriesThatNeverVariesIsTheIndependentStep(t *testing.T) {
	l := openLoad()
	p := modPricer
	const decoding, sends = 9, 3
	got := modulatedTPOT(t, series(120, func(int) float64 { return decoding }, func(int) int { return sends }), sends).TPOTMean
	want := l.openAt(p, sends, 1, decoding-1, promptLaw{lens: []float64{1024}}, 1).ts / l.AcceptLen
	if math.Abs(got/want-1) > 1e-6 {
		t.Fatalf("a constant series' time per token is %g, want the independent form's step %g", got, want)
	}
}

// Prompts that reach the engine while many requests decode lengthen the steps of more requests than the same
// prompts that reach it while few decode: with the prompt load and the decoding requests' time the same, the
// correlated series' time per output token is longer, and the independent form's lies between the two.
func TestPromptsThatArriveWhileManyDecodeLengthenTheirSteps(t *testing.T) {
	const n = 120
	busy := func(i int) bool { return i%4 < 2 } // half the slices: many decode
	dec := func(i int) float64 {
		if busy(i) {
			return 14
		}
		return 2
	}
	together := series(n, dec, func(i int) int {
		if busy(i) {
			return 6
		}
		return 0
	})
	apart := series(n, dec, func(i int) int {
		if busy(i) {
			return 0
		}
		return 6
	})
	flat := series(n, dec, func(int) int { return 3 })
	rate := 3.0
	hi, lo, mid := modulatedTPOT(t, together, rate).TPOTMean, modulatedTPOT(t, apart, rate).TPOTMean, modulatedTPOT(t, flat, rate).TPOTMean
	if !(hi > mid*1.01 && mid > lo*1.01) {
		t.Fatalf("time per output token: prompts with the many %g, spread evenly %g, with the few %g; want the first longest and the last shortest", hi, mid, lo)
	}
}

// The time per output token a request's duration follows is the independent form's: the modulation changes the
// statistic reported, not the service a stream is generated from.
func TestTheModulationLeavesTheServiceTimePerTokenAlone(t *testing.T) {
	l := openLoad()
	p := modPricer
	open := Open{Rate: 3, ArrivalSCV: 1, Span: (l.Requests - 1) / 3}
	plain, err := SolveOpen(l, open, p)
	if err != nil {
		t.Fatal(err)
	}
	mod, ok := Modulate(l, open, p, plain, series(120, func(i int) float64 { return float64(2 + 12*(i%2)) }, func(i int) int { return 6 * (i % 2) }))
	if !ok {
		t.Fatal("the series was not read")
	}
	if mod.PerToken() != plain.TPOTMean {
		t.Errorf("the service time per token is %g, want the independent form's %g", mod.PerToken(), plain.TPOTMean)
	}
	if mod.TPOTMean == plain.TPOTMean {
		t.Errorf("the reported time per token is the independent form's, %g: the series was not read", mod.TPOTMean)
	}
	if plain.TPOTService != 0 || plain.PerToken() != plain.TPOTMean {
		t.Errorf("a form with no series states a service time per token apart from its mean: %g", plain.TPOTService)
	}
	if _, ok := Modulate(l, open, p, plain, &Modulation{Slice: 1, Decoding: []float64{0}, DecodingSq: []float64{0}}); ok {
		t.Errorf("a series that states no decoding request was read")
	}
}
