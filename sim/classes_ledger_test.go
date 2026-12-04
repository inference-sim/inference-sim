package sim

import (
	"math/rand"
	"reflect"
	"runtime"
	"sort"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// refStep and refOver are the ledger's report as it was first written: one map of class times per step, summed over the steps in order. The compact ledger must report the same bits.
type refStep struct {
	start, end int64
	phase      string
	nanos      map[string]int64
}

func refOver(steps []refStep, startUs, endUs int64) map[string]ClassShares {
	type acc struct {
		steps, seconds float64
		by             map[string]float64
	}
	got := map[string]*acc{}
	for _, s := range steps {
		a, z := max(s.start, startUs), min(s.end, endUs)
		if z <= a {
			continue
		}
		frac := float64(z-a) / float64(s.end-s.start)
		dur := float64(float64(z-a) * 1e-6)
		var total float64
		for _, v := range s.nanos {
			total += float64(v)
		}
		if total <= 0 {
			continue
		}
		p := got[s.phase]
		if p == nil {
			p = &acc{by: map[string]float64{}}
			got[s.phase] = p
		}
		p.steps += frac
		p.seconds += dur
		for k, v := range s.nanos {
			p.by[k] += dur * float64(v) / total
		}
	}
	out := map[string]ClassShares{}
	for ph, p := range got {
		sh := ClassShares{Steps: p.steps, Seconds: p.seconds, Shares: map[string]float64{}}
		keys := make([]string, 0, len(p.by))
		for k := range p.by {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			sh.Shares[k] = p.by[k] / p.seconds
		}
		out[ph] = sh
	}
	return out
}

// Over reports the same figures, bit for bit, as the per-step-map ledger did, on random step sequences (overlapping starts, zero-length steps, classes that appear late or only in one phase,
// zero class times) and random windows.
func TestClassLedgerReportsWhatTheMapPerStepLedgerReported(t *testing.T) {
	classes := []string{"dense_gemm", "attention", "collectives", "grouped_moe", "uncovered_host", "sampling"}
	batches := map[string]engine.Batch{
		PhaseDecode:  {Reqs: []engine.Scheduled{{Tokens: 1, PromptLen: 10, Computed: 10}}},
		PhasePrefill: {Reqs: []engine.Scheduled{{Tokens: 8, PromptLen: 8}}},
		PhaseMixed:   {Reqs: []engine.Scheduled{{Tokens: 8, PromptLen: 8}, {Tokens: 1, PromptLen: 10, Computed: 10}}},
	}
	phases := []string{PhaseDecode, PhasePrefill, PhaseMixed}
	for seed := int64(1); seed <= 40; seed++ {
		rng := rand.New(rand.NewSource(seed))
		var l ClassLedger
		var ref []refStep
		var refEnd int64
		var at int64
		for range 300 + rng.Intn(700) {
			start := at - rng.Int63n(300) // a pipelined step may start before the one ahead ends
			end := start + rng.Int63n(2000)
			ph := phases[rng.Intn(len(phases))]
			nanos := map[string]int64{}
			for _, c := range classes {
				// each phase states a subset, and a stated class may be zero
				if rng.Intn(3) > 0 && (c != "sampling" || ph != PhasePrefill) && (c != "grouped_moe" || seed%2 == 0) {
					nanos[c] = rng.Int63n(3_000_000) * rng.Int63n(2)
				}
			}
			l.RecordNanos(batches[ph], nanos, start, end)
			// the reference records what the first ledger recorded
			s := max(start, refEnd)
			if end > s && len(nanos) > 0 {
				ref = append(ref, refStep{s, end, ph, nanos})
				refEnd = end
			}
			at = max(at, end) + rng.Int63n(50)
		}
		for range 20 {
			a := rng.Int63n(at + 1)
			b := a + rng.Int63n(at+1)
			if got, want := l.Over(a, b), refOver(ref, a, b); !reflect.DeepEqual(got, want) {
				t.Fatalf("seed %d, window [%d, %d): got %v, want %v", seed, a, b, got, want)
			}
		}
		if got, want := l.Over(0, at+1), refOver(ref, 0, at+1); !reflect.DeepEqual(got, want) {
			t.Fatalf("seed %d, whole run: got %v, want %v", seed, got, want)
		}
	}
}

// What the ledger keeps of a step is a few words, not a map: recording many steps allocates a handful of times (the arrays growing), not once or more per step.
func TestClassLedgerMemoryDoesNotGrowAMapPerStep(t *testing.T) {
	const steps = 50_000
	b := engine.Batch{Reqs: []engine.Scheduled{{Tokens: 1, PromptLen: 10, Computed: 10}}}
	nanos := map[string]int64{"dense_gemm": 600, "attention": 300, "uncovered_host": 100}
	allocs := testing.AllocsPerRun(1, func() {
		var l ClassLedger
		for i := range int64(steps) {
			l.RecordNanos(b, nanos, i*10, i*10+10)
		}
	})
	if perStep := allocs / steps; perStep > 0.01 {
		t.Fatalf("%.0f allocations over %d steps: %.3f a step", allocs, steps, perStep)
	}
}

// The steps a ledger retains cost a few words each, whatever maps the engine built to state them.
func TestClassLedgerRetainsFewBytesPerStep(t *testing.T) {
	const steps = 100_000
	b := engine.Batch{Reqs: []engine.Scheduled{{Tokens: 1, PromptLen: 10, Computed: 10}}}
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	var l ClassLedger
	for i := range int64(steps) {
		nanos := map[string]int64{"dense_gemm": 600 + i, "attention": 300, "uncovered_host": 100, "collectives": 50, "grouped_moe": 70}
		l.RecordNanos(b, nanos, i*10, i*10+10)
	}
	runtime.GC()
	runtime.ReadMemStats(&after)
	runtime.KeepAlive(&l)
	if per := (int64(after.HeapAlloc) - int64(before.HeapAlloc)) / steps; per > 160 {
		t.Fatalf("%d bytes retained a step", per)
	}
}
