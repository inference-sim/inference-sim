package estimate

import (
	"math"
	"testing"
)

func openLoad() Load {
	l := baseLoad()
	l.PromptMean, l.OutputMean, l.Requests = 1024, 128, 2000
	return l
}

// At a vanishing rate a request has the pool to itself: its first token is its host delay and its own
// prefill step, alone, and each later token one decode step of a batch of one.
func TestAnOpenLoopAtAVanishingRateIsOneRequestAlone(t *testing.T) {
	l := openLoad()
	l.PreEngine = 0.02
	p := linearPricer{0.004, 2e-5, 1e-6}
	r, err := SolveOpen(l, Open{Rate: 1e-6, ArrivalSCV: 1, Span: 1e9}, p)
	if err != nil {
		t.Fatal(err)
	}
	alone := p.Seconds(StepShape{NPre: 1, PreTokens: l.PromptMean})
	if want := l.PreEngine + alone; math.Abs(r.TTFTMean-want) > 1e-6 {
		t.Errorf("TTFT %g, want host delay plus the lone prefill %g", r.TTFTMean, want)
	}
	if want := p.Seconds(StepShape{NDec: 1, DecTokens: 1}); math.Abs(r.TPOTMean-want)/want > 1e-3 {
		t.Errorf("TPOT %g, want one request's decode step %g", r.TPOTMean, want)
	}
}

// Below capacity every request completes in the window: the output throughput is the rate's, over
// the span and one request's time in the system; and more arrivals never shorten a latency.
func TestAnOpenLoopCompletesItsArrivalsAndSlowsAsTheRateGrows(t *testing.T) {
	l := openLoad()
	p := linearPricer{0.004, 2e-5, 1e-6}
	var prev Result
	for i, rate := range []float64{0.5, 2, 8, 16, 32} {
		span := (l.Requests - 1) / rate
		r, err := SolveOpen(l, Open{Rate: rate, ArrivalSCV: 1, Span: span}, p)
		if err != nil {
			t.Fatal(err)
		}
		// Little: the decoding requests are the rate times a request's decode time
		if got, want := r.State.M, rate*r.State.Decodes*r.TPOTMean; math.Abs(got-want) > 1e-3*math.Max(want, 1) {
			t.Errorf("rate %g: decode batch %g, want rate x decode time %g", rate, got, want)
		}
		if tput := l.Requests / r.Duration; tput > rate*l.Requests/(l.Requests-1)*(1+1e-9) || tput < 0.9*rate {
			t.Errorf("rate %g: completions %g/s over the window, want the rate (all arrivals complete; N arrivals span N - 1 gaps)", rate, tput)
		}
		if i > 0 {
			for name, ab := range map[string][2]float64{"ttft": {prev.TTFTMean, r.TTFTMean}, "tpot": {prev.TPOTMean, r.TPOTMean},
				"ttft p90": {prev.TTFTP90, r.TTFTP90}} {
				if ab[1] < ab[0]*(1-1e-9) {
					t.Errorf("rate up to %g: %s fell %g -> %g", rate, name, ab[0], ab[1])
				}
			}
		}
		if r.TTFTP90 < r.TTFTMean*0.999 && r.TTFTP99 < r.TTFTP90 {
			t.Errorf("rate %g: percentiles out of order: mean %g p90 %g p99 %g", rate, r.TTFTMean, r.TTFTP90, r.TTFTP99)
		}
		prev = r
	}
}

// Past capacity the pool completes at its own rate: the output throughput stops growing with the
// arrival rate, and the wait grows with the requests that queue (twice the requests, about twice the
// mean backlog).
func TestAnOpenLoopPastCapacityQueuesAtThePoolsRate(t *testing.T) {
	l := openLoad()
	l.MaxSeqs = 16
	p := linearPricer{0.004, 2e-5, 1e-6}
	run := func(rate, n float64) Result {
		ll := l
		ll.Requests = n
		r, err := SolveOpen(ll, Open{Rate: rate, ArrivalSCV: 1, Span: (n - 1) / rate}, p)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	a, b := run(200, 2000), run(400, 2000)
	ta, tb := 2000*l.OutputMean/a.Duration, 2000*l.OutputMean/b.Duration
	if math.Abs(ta-tb)/ta > 0.02 {
		t.Errorf("past capacity the throughput is the pool's: %g at rate 200, %g at 400", ta, tb)
	}
	c := run(200, 4000)
	if ratio := (c.TTFTMean - a.State.PrefillTime) / (a.TTFTMean - a.State.PrefillTime); ratio < 1.8 || ratio > 2.2 {
		t.Errorf("twice the queued requests, wait ratio %g, want about 2", ratio)
	}
}

// A Poisson arrival finds a long step more often than a short one. Here about one step in fifty
// carries a prompt and costs thirteen decode-only steps, so the rest of the step an arrival finds is
// E[S^2] / (2 E[S]), about 1.5 mean steps, not the half a step an unbiased draw gives; with the step
// after the prompt's own (one mean step) the wait exceeds 2.2 mean steps, which the unbiased draw
// (about 1.6) does not reach.
func TestAnArrivalFindsLongStepsInProportionToTheirLength(t *testing.T) {
	l := openLoad()
	p := linearPricer{0.004, 2e-5, 5e-5}
	r, err := SolveOpen(l, Open{Rate: 4, ArrivalSCV: 1, Span: 500}, p)
	if err != nil {
		t.Fatal(err)
	}
	alone, err := SolveOpen(l, Open{Rate: 1e-6, ArrivalSCV: 1, Span: 1e9}, p)
	if err != nil {
		t.Fatal(err)
	}
	if extra := r.TTFTMean - alone.TTFTMean; extra <= 2.2*r.State.Step {
		t.Errorf("waiting %g s at rate 4, want more than 2.2 mean steps (%g s)", extra, 2.2*r.State.Step)
	}
}

// decRecordingPricer prices as linearPricer and keeps the most decoding requests any priced step carries.
type decRecordingPricer struct {
	linearPricer
	maxDec *float64
}

func (p decRecordingPricer) Seconds(s StepShape) float64 {
	*p.maxDec = math.Max(*p.maxDec, s.NDec)
	return p.linearPricer.Seconds(s)
}

// An open loop whose requests sample only their first token (a prefill node of a disaggregated pair) never decodes, so
// the form asks for no step with requests in decode (an engine asked for one must bring that many into decode, which a
// node whose requests end at their first token cannot), and its pool's rate is its prompt work's.
func TestAnOpenLoopThatNeverDecodesPricesNoDecodingStep(t *testing.T) {
	l := openLoad()
	l.OutputMean = 1
	var most float64
	p := decRecordingPricer{linearPricer{0.004, 2e-5, 1e-6}, &most}
	r, err := SolveOpen(l, Open{Rate: 20, ArrivalSCV: 1, Span: 100}, p)
	if err != nil {
		t.Fatal(err)
	}
	if most >= 1 {
		t.Errorf("a priced step carries %g decoding requests; no request of this loop decodes", most)
	}
	alone := p.Seconds(StepShape{NPre: 1, PreTokens: l.PromptMean})
	if r.TTFTMean < alone*(1-1e-9) || math.IsNaN(r.TTFTMean) {
		t.Errorf("TTFT %g, below a lone prefill %g", r.TTFTMean, alone)
	}
}
