package workload

import (
	"math/rand"
	"testing"
)

func TestUniformSampler_CoversTheClosedRangeAndOnlyIt(t *testing.T) {
	s, err := NewLengthSampler(DistSpec{Type: "uniform", Params: map[string]float64{"min": 409, "max": 512}})
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(1))
	seen := map[int]bool{}
	for i := 0; i < 20000; i++ {
		v := s.Sample(rng)
		if v < 409 || v > 512 {
			t.Fatalf("sample %d outside [409, 512]", v)
		}
		seen[v] = true
	}
	if !seen[409] || !seen[512] || len(seen) != 104 {
		t.Errorf("%d distinct values, ends seen %v %v; want all 104 of the closed range", len(seen), seen[409], seen[512])
	}
	for _, bad := range []map[string]float64{{"min": 0, "max": 5}, {"min": 9, "max": 5}, {"min": 5}} {
		if _, err := NewLengthSampler(DistSpec{Type: "uniform", Params: bad}); err == nil {
			t.Errorf("uniform %v accepted", bad)
		}
	}
}
