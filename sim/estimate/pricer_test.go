package estimate

import (
	"errors"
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

// A step that packs prompts is priced with every prompt it carries.
func TestKernelPricerPricesEveryPackedPrompt(t *testing.T) {
	calls := 0
	p := NewKernelPricer(fakeTicks(&calls))
	one := p.Seconds(StepShape{NPre: 1, PreTokens: 512, PreCtxSum: 512 * 256})
	two := p.Seconds(StepShape{NPre: 2, PreTokens: 1024, PreCtxSum: 1024 * 256})
	if want := one + (10+512)/1e6; math.Abs(two-want) > 1e-15 {
		t.Fatalf("two packed prompts priced %g, want %g", two, want)
	}
}

// A law fitted to a kernel that is linear is that kernel: the fit recovers the stub's price at
// shapes it was not fitted on.
func TestFitLinearRecoversALinearKernel(t *testing.T) {
	calls := 0
	ticks := func(reqs []kernel.ReqShape) int64 {
		calls++
		v := int64(1000)
		for _, r := range reqs {
			v += 10 + int64(r.Scheduled)
		}
		return v
	}
	p := FitLinear(ticks, []int{1, 4, 16, 64}, []int{512, 2048}, []int{256, 1024})
	k := NewKernelPricer(ticks)
	for _, s := range []StepShape{{NDec: 8, DecTokens: 8, CtxDecSum: 8 * 1024}, {NDec: 30, DecTokens: 30, CtxDecSum: 30 * 700, NPre: 1, PreTokens: 512, PreCtxSum: 512 * 256}} {
		if got, want := p.Seconds(s), k.Seconds(s); math.Abs(got-want) > 0.02*want {
			t.Errorf("fitted %g, kernel %g at %+v", got, want, s)
		}
	}
}

// The engine's own price is asked for each whole shape once, interpolated between whole decode
// batches as the kernel's is, and a step the engine refuses is remembered, not priced as a guess.
func TestEnginePricerAsksOnceInterpolatesAndRemembersARefusal(t *testing.T) {
	asked := 0
	price := func(decoding, ctx, prompts, prefill, prior int) (float64, error) {
		asked++
		if prompts*prefill > 4096 {
			return 0, errTooBig
		}
		return 0.001 + 1e-5*float64(decoding) + 1e-7*float64(prompts*prefill) + 1e-9*float64(decoding*ctx), nil
	}
	p := NewEnginePricer(price)
	at := func(m float64) float64 { return p.Seconds(StepShape{NDec: m, DecTokens: m, CtxDecSum: m * 1000}) }
	if got, want := at(8), 0.001+8e-5+8e-6; math.Abs(got-want) > 1e-12 {
		t.Fatalf("m=8: %g, want %g", got, want)
	}
	if got, want := at(8.5), 0.5*(at(8)+at(9)); math.Abs(got-want) > 1e-12 {
		t.Fatalf("m=8.5: %g, want the line between 8 and 9: %g", got, want)
	}
	before := asked
	for i := 0; i < 50; i++ {
		at(8.5)
	}
	if asked != before {
		t.Fatalf("a repeated shape asked the engine %d more times", asked-before)
	}
	if p.Err() != nil {
		t.Fatal("no refusal yet")
	}
	p.Seconds(StepShape{NPre: 1, PreTokens: 8192, PreCtxSum: 8192 * 100})
	if p.Err() == nil {
		t.Fatal("a refused step is remembered")
	}
}

var errTooBig = errors.New("the engine does not form the step asked for")
