package sim

import (
	"math"
	"math/rand"
	"reflect"
	"sort"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/enginetest"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// classedFIFO is the fake FIFO engine that also states where each step's time goes by class (engine.ClassTimed): a step's classes
// are fixed multiples of its tokens plus a constant uncovered host. With probe set, every Schedule also prices a hypothetical batch
// it never returns, through StepTime and StepClassNanos: steps that are priced and not executed.
type classedFIFO struct {
	engine.Engine
	probe  bool
	probed int
}

func classNanosOf(b engine.Batch) map[string]int64 {
	n := int64(b.Tokens())
	return map[string]int64{"dense_gemm": 700 * n, "attention": 300 * n, "uncovered_host": 5000}
}

func (c *classedFIFO) StepClassNanos(b engine.Batch) map[string]int64 { return classNanosOf(b) }

func (c *classedFIFO) Schedule(now engine.Time) (engine.Batch, error) {
	if c.probe {
		hyp := engine.Batch{Reqs: []engine.Scheduled{{ID: "probe", Tokens: 64, PromptLen: 64}}}
		c.Engine.StepTime(hyp)
		c.StepClassNanos(hyp)
		c.probed++
	}
	return c.Engine.Schedule(now)
}

// runClassedWorkload runs a workload that has prefill, decode and mixed steps, and returns the driver. wrap says how the engine is
// presented to the driver.
func runClassedWorkload(t *testing.T, wrap func(engine.Engine) engine.Engine) *EngineDriver {
	t.Helper()
	f, err := enginetest.NewFIFO(enginetest.FIFOConfig{MaxRunning: 4, TokenBudget: 24, StepBaseUs: 40, StepPerTokenUs: 3})
	if err != nil {
		t.Fatal(err)
	}
	d := NewEngineDriver(wrap(f), EngineDriverConfig{Horizon: 1 << 40})
	for i := 0; i < 9; i++ {
		d.InjectArrival(&Request{ID: string(rune('a' + i)), InputTokens: tokens(10 + 7*i), OutputTokens: tokens(3 + i%4), ArrivalTime: int64(60 * i)})
	}
	d.Run()
	if d.Metrics.CompletedRequests != 9 {
		t.Fatalf("completed %d of 9", d.Metrics.CompletedRequests)
	}
	return d
}

// VAL-16: reporting the class shares changes no other field. The same run is made with the engine stating its class times (the
// ledger records them) and with that statement hidden (the ledger records nothing); every other recorded figure of the run, and every
// request's own times, are identical.
func TestRecordingClassSharesChangesNoOtherFieldOfTheRun(t *testing.T) {
	with := runClassedWorkload(t, func(e engine.Engine) engine.Engine { return &classedFIFO{Engine: e} })
	without := runClassedWorkload(t, func(e engine.Engine) engine.Engine { return struct{ engine.Engine }{e} })
	shares := with.Metrics.Classes.Over(0, with.Metrics.SimEndedTime)
	if len(shares) != 3 || len(without.Metrics.Classes.Over(0, without.Metrics.SimEndedTime)) != 0 {
		t.Fatalf("the comparison needs shares in one run (decode, prefill and mixed) and none in the other: got %v", shares)
	}
	a, b := with.Metrics, without.Metrics
	a.Classes, b.Classes = ClassLedger{}, ClassLedger{}
	if !reflect.DeepEqual(a, b) {
		t.Errorf("the run's metrics differ when class shares are recorded:\nwith:    %+v\nwithout: %+v", a, b)
	}
	if got, want := with.Metrics.Busy.Over(0, with.Metrics.SimEndedTime), without.Metrics.Busy.Over(0, without.Metrics.SimEndedTime); got != want {
		t.Errorf("busy figures differ: %+v and %+v", got, want)
	}
}

// VAL-16: a step that is priced and not executed adds to no share. Engines that price batches they never run (a probe of capacity
// or a plan) leave the shares those of the run without the probes; and steps timed by the driver and not executed, and batches priced
// straight through the engine, after the run leave the ledger as it was.
func TestAStepPricedAndNotExecutedAddsToNoShare(t *testing.T) {
	var probing *classedFIFO
	probed := runClassedWorkload(t, func(e engine.Engine) engine.Engine { probing = &classedFIFO{Engine: e, probe: true}; return probing })
	plain := runClassedWorkload(t, func(e engine.Engine) engine.Engine { return &classedFIFO{Engine: e} })
	if probing.probed == 0 {
		t.Fatal("the probing engine priced no hypothetical step")
	}
	end := plain.Metrics.SimEndedTime
	if probed.Metrics.SimEndedTime != end {
		t.Fatalf("the probes moved the run's end: %d and %d", probed.Metrics.SimEndedTime, end)
	}
	want := plain.Metrics.Classes.Over(0, end)
	if got := probed.Metrics.Classes.Over(0, end); !reflect.DeepEqual(got, want) {
		t.Errorf("shares with probes %v, without %v", got, want)
	}

	// Steps the driver times and the engine prices after the run, none of them executed.
	dry := engine.Batch{Reqs: []engine.Scheduled{{ID: "dry", Tokens: 8, PromptLen: 8}}}
	for i := 0; i < 5; i++ {
		_, _ = plain.timeBatch(dry, end+int64(i)*1000)
		plain.eng.StepTime(dry)
		plain.eng.(engine.ClassTimed).StepClassNanos(dry)
	}
	if got := plain.Metrics.Classes.Over(0, end+1_000_000); !reflect.DeepEqual(got, want) {
		t.Errorf("shares after dry steps %v, before %v", got, want)
	}
}

// recordSteps records steps of the given phases back to back; each step's class times are cls[i] and it runs us[i] microseconds.
func recordSteps(l *ClassLedger, phases []engine.Batch, cls []map[string]int64, us []int64) {
	var at int64
	for i := range phases {
		l.Record(classEngine{nanos: cls[i]}, phases[i], at, at+us[i])
		at += us[i]
	}
}

var phaseBatches = map[string]engine.Batch{
	PhaseDecode:  {Reqs: []engine.Scheduled{{Tokens: 1, PromptLen: 10, Computed: 10}}},
	PhasePrefill: {Reqs: []engine.Scheduled{{Tokens: 8, PromptLen: 8, Computed: 0}}},
	PhaseMixed:   {Reqs: []engine.Scheduled{{Tokens: 8, PromptLen: 8, Computed: 0}, {Tokens: 1, PromptLen: 10, Computed: 10}}},
}

var classNames = []string{"dense_gemm", "attention", "grouped_moe", "collectives", "uncovered_host"}

func randomSteps(rng *rand.Rand, n int) (phases []engine.Batch, cls []map[string]int64, us []int64, names []string) {
	order := []string{PhaseDecode, PhasePrefill, PhaseMixed}
	for i := 0; i < n; i++ {
		ph := order[rng.Intn(3)]
		m := map[string]int64{}
		for _, c := range classNames {
			if rng.Intn(3) > 0 {
				m[c] = 1 + rng.Int63n(5000)
			}
		}
		if len(m) == 0 {
			m["dense_gemm"] = 1
		}
		phases, cls, us, names = append(phases, phaseBatches[ph]), append(cls, m), append(us, 1+rng.Int63n(900)), append(names, ph)
	}
	return
}

// Property: over any window, every share is a fraction, the shares of each phase with a step sum to one, and a phase with no step is
// absent.
func TestClassSharesAreNonNegativeAndSumToOneInEveryPhase(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	for trial := 0; trial < 200; trial++ {
		var l ClassLedger
		phases, cls, us, _ := randomSteps(rng, 1+rng.Intn(30))
		recordSteps(&l, phases, cls, us)
		a := rng.Int63n(5000)
		got := l.Over(a, a+1+rng.Int63n(20000))
		for ph, sh := range got {
			var sum float64
			for c, s := range sh.Shares {
				if s < 0 || s > 1+1e-12 {
					t.Fatalf("trial %d %s: share of %s is %v", trial, ph, c, s)
				}
				sum += s
			}
			if math.Abs(sum-1) > 1e-9 {
				t.Fatalf("trial %d %s: shares sum to %v", trial, ph, sum)
			}
		}
	}
}

// Property: a further step of one class in a phase raises that class's share, and lowers no other class's share by more than the
// step's weight (its time over the phase's time with it); the other phases are unchanged.
func TestAStepOfOneClassRaisesThatShareAndLowersNoOtherByMoreThanItsWeight(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	for trial := 0; trial < 300; trial++ {
		var l ClassLedger
		phases, cls, us, _ := randomSteps(rng, 2+rng.Intn(25))
		recordSteps(&l, phases, cls, us)
		end := l.end
		before := l.Over(0, end+1_000_000)
		ph := []string{PhaseDecode, PhasePrefill, PhaseMixed}[rng.Intn(3)]
		c := classNames[rng.Intn(len(classNames))]
		d := 1 + rng.Int63n(2000)
		l.Record(classEngine{nanos: map[string]int64{c: 1 + rng.Int63n(100)}}, phaseBatches[ph], end, end+d)
		after := l.Over(0, end+1_000_000)
		b, a := before[ph], after[ph]
		weight := float64(d) * 1e-6 / a.Seconds
		if a.Shares[c] < b.Shares[c]-1e-12 || (b.Shares[c] < 1-1e-12 && a.Shares[c] <= b.Shares[c]) {
			t.Fatalf("trial %d: share of %s in %s went %v to %v", trial, c, ph, b.Shares[c], a.Shares[c])
		}
		names := make([]string, 0, len(b.Shares))
		for k := range b.Shares {
			names = append(names, k)
		}
		sort.Strings(names)
		for _, k := range names {
			if k != c && b.Shares[k]-a.Shares[k] > weight*b.Shares[k]+1e-9 {
				t.Fatalf("trial %d: share of %s fell %v to %v, more than weight %v of its old share", trial, k, b.Shares[k], a.Shares[k], weight)
			}
		}
		for other, sh := range before {
			if other != ph && !reflect.DeepEqual(sh, after[other]) {
				t.Fatalf("trial %d: phase %s changed by a step of %s", trial, other, ph)
			}
		}
	}
}
