package workload

import (
	"math"
	"math/rand"
	"testing"
)

// The law of a distribution has the mean and spread of the draws its sampler makes: for each type
// the estimate evaluator reads, 400,000 draws agree with the law within sampling error.
func TestLawOfMatchesTheSamplersDraws(t *testing.T) {
	cases := []DistSpec{
		{Type: "constant", Params: map[string]float64{"value": 1024}},
		{Type: "uniform", Params: map[string]float64{"min": 10, "max": 90}},
		{Type: "gaussian", Params: map[string]float64{"mean": 512, "std_dev": 128, "min": 64, "max": 4096}},
		{Type: "gaussian", Params: map[string]float64{"mean": 100, "std_dev": 200, "min": 16, "max": 300}}, // clamped both sides
		{Type: "gaussian", Params: map[string]float64{"mean": 1024, "std_dev": 0, "min": 1024, "max": 1024}},
		{Type: "exponential", Params: map[string]float64{"mean": 300}},
		{Type: "exponential", Params: map[string]float64{"mean": 300, "min": 50, "max": 600}},
		{Type: "lognormal", Params: map[string]float64{"mu": 5, "sigma": 0.6, "min": 8, "max": 5000}},
		{Type: "empirical", Params: map[string]float64{"10": 0.2, "50": 0.5, "200": 0.3}},
	}
	for _, c := range cases {
		law, err := LawOf(c)
		if err != nil {
			t.Fatalf("%s: %v", c.Type, err)
		}
		s, _ := NewLengthSampler(c)
		rng := rand.New(rand.NewSource(7))
		const n = 400000
		var sum, sq float64
		for i := 0; i < n; i++ {
			v := float64(s.Sample(rng))
			sum += v
			sq += v * v
		}
		m := sum / n
		sd := math.Sqrt(sq/n - m*m)
		tol := 5 * law.SD() / math.Sqrt(n)
		if math.Abs(m-law.Mean()) > tol+1e-9 {
			t.Errorf("%s %v: law mean %.3f, draws %.3f (tol %.3f)", c.Type, c.Params, law.Mean(), m, tol)
		}
		if law.SD() > 0 && math.Abs(sd-law.SD()) > 0.02*law.SD() {
			t.Errorf("%s %v: law SD %.3f, draws %.3f", c.Type, c.Params, law.SD(), sd)
		}
	}
}

// A distribution with no exact law is refused by name, and the quantiles are deterministic and
// track the law's mean.
func TestLawOfRefusesWhatHasNoFormAndQuantilesTrackTheMean(t *testing.T) {
	if _, err := LawOf(DistSpec{Type: "pareto_lognormal", Params: map[string]float64{"alpha": 2, "xm": 10, "mu": 5, "sigma": 1, "mix_weight": 0.5}}); err == nil {
		t.Fatal("pareto_lognormal has no exact law here")
	}
	law, _ := LawOf(DistSpec{Type: "gaussian", Params: map[string]float64{"mean": 512, "std_dev": 128, "min": 64, "max": 4096}})
	q := law.Quantiles(64)
	sum := 0
	for _, v := range q {
		sum += v
	}
	if got := float64(sum) / 64; math.Abs(got-law.Mean()) > 0.03*law.Mean() {
		t.Errorf("quantile mean %.1f, law mean %.1f", got, law.Mean())
	}
}
