package estimate

import (
	"math"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
)

// A kernel stand-in: 1000 us plus 10 us per request and 1 us per scheduled token.
func fakeTicks(calls *int) ShapeTicks {
	return func(reqs []kernel.ReqShape) int64 {
		*calls++
		t := int64(1000)
		for _, r := range reqs {
			t += 10 + int64(r.Scheduled)
		}
		return t
	}
}

// At a whole decode batch the pricer returns the kernel's price; between two whole batches it is
// the straight line between their prices; each whole batch is priced by the kernel once.
func TestKernelPricerIsTheKernelAtWholeBatchesAndContinuousBetween(t *testing.T) {
	calls := 0
	p := NewKernelPricer(fakeTicks(&calls))
	at := func(m float64) float64 { return p.Seconds(StepShape{NDec: m, DecTokens: m, CtxDecSum: m * 2048}) }
	if got, want := at(8), (1000+8*11)/1e6; math.Abs(got-want) > 1e-15 {
		t.Fatalf("m=8: %g, want %g", got, want)
	}
	if got, want := at(8.25), at(8)+0.25*(at(9)-at(8)); math.Abs(got-want) > 1e-15 {
		t.Fatalf("m=8.25: %g, want %g", got, want)
	}
	before := calls
	for i := 0; i < 100; i++ {
		at(8.5)
	}
	if calls != before {
		t.Fatalf("repeated shapes called the kernel %d more times", calls-before)
	}
}
