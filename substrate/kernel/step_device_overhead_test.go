package latencykernel

import (
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// Design 9.4: kernels no engine setting decides (runtime checks, library-chosen split reductions)
// are priced as an engine-path device overhead, device time added once to every step, keyed by
// the engine's code identity and the chip. With no entry the overhead is 0 and every price is the
// one it was; with one, every step, decode or prefill, of any batch, costs exactly that much more,
// in the step's device time and its elementwise class, and never in its host time.
func TestAnEngineStepDeviceOverheadAddsOnceToEveryStep(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	k := mustKernel(t, planCase(t, d, "gpt-oss-120b", "b200", 1, "tp: 4, pp: 1, dp: 1", nil))
	if k.stepDeviceOverhead != 0 {
		t.Fatalf("the shipped registry carries an engine_step_device_overhead of %v; the default is none", k.stepDeviceOverhead)
	}
	batches := []kernel.Batch{
		{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 1, Computed: 1024, PromptLen: 1024}}},
		{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 2048, Computed: 0, PromptLen: 2048}}},
	}
	for i := 0; i < 64; i++ {
		batches[0].Reqs = append(batches[0].Reqs, kernel.ReqShape{Scheduled: 1, Computed: 512 + i, PromptLen: 512 + i})
	}
	before := make([]kernel.StepEstimate, len(batches))
	for i, b := range batches {
		before[i] = k.StepTime(b)
	}
	const over = 1500 * time.Microsecond
	k.stepDeviceOverhead = over
	for i, b := range batches {
		after := k.StepTime(b)
		if got := after.NoOverlap - before[i].NoOverlap; got != over {
			t.Errorf("batch %d: the step grew by %v, want the overhead %v", i, got, over)
		}
		if after.PerClass[kernel.ClassUncoveredHost] != before[i].PerClass[kernel.ClassUncoveredHost] {
			t.Errorf("batch %d: the overhead moved the host time", i)
		}
		if got := after.PerClass[kernel.ClassElementwise] - before[i].PerClass[kernel.ClassElementwise]; got != over {
			t.Errorf("batch %d: the elementwise class grew by %v, want %v", i, got, over)
		}
	}
}

// A calibration overlay may also carry an engine-path step factor (engine_step_factor, design 9.4
// and 3.3), fitted on decode steps: a step that runs decode tokens only costs that many times
// BLIS's price, device and host time alike, with the device overhead added on top unscaled; a step
// carrying any prompt token keeps its price. With no entry the factor is 1.
func TestAnEngineStepFactorScalesDecodeStepsOnly(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	k := mustKernel(t, planCase(t, d, "gpt-oss-120b", "b200", 1, "tp: 4, pp: 1, dp: 1", nil))
	decode := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 1, Computed: 1024, PromptLen: 1024}}}
	for i := 0; i < 32; i++ {
		decode.Reqs = append(decode.Reqs, kernel.ReqShape{Scheduled: 1, Computed: 900 + i, PromptLen: 512})
	}
	// A decode batch as blis estimate's pricer states it: each request one token past a context
	// it counts as its prompt (Computed one below PromptLen). The kernel's classifier is by
	// tokens scheduled, so it is a decode step too.
	priced := kernel.Batch{DecodeThreshold: 1}
	for i := 0; i < 33; i++ {
		priced.Reqs = append(priced.Reqs, kernel.ReqShape{Scheduled: 1, Computed: 1023, PromptLen: 1024})
	}
	prefill := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 2048, Computed: 0, PromptLen: 2048}}}
	mixed := kernel.Batch{DecodeThreshold: 1, Reqs: append([]kernel.ReqShape{{Scheduled: 256, Computed: 1792, PromptLen: 2048}}, decode.Reqs...)}
	before := map[string]kernel.StepEstimate{"decode": k.StepTime(decode), "priced": k.StepTime(priced),
		"prefill": k.StepTime(prefill), "mixed": k.StepTime(mixed)}
	const over = 700 * time.Microsecond
	k.stepFactor, k.stepDeviceOverhead = 1.5, over
	near := func(a, b time.Duration) bool { return a-b < 3*time.Microsecond && b-a < 3*time.Microsecond }
	got := k.StepTime(decode)
	if want := time.Duration(1.5*float64(before["decode"].NoOverlap)) + over; !near(got.NoOverlap, want) {
		t.Errorf("decode step %v, want 1.5 x %v + %v = %v", got.NoOverlap, before["decode"].NoOverlap, over, want)
	}
	if host, want := got.PerClass[kernel.ClassUncoveredHost], time.Duration(1.5*float64(before["decode"].PerClass[kernel.ClassUncoveredHost])); !near(host, want) {
		t.Errorf("decode host %v, want %v", host, want)
	}
	if got, want := k.StepTime(priced).NoOverlap, time.Duration(1.5*float64(before["priced"].NoOverlap))+over; !near(got, want) {
		t.Errorf("estimate-shaped decode step %v, want 1.5 x %v + %v = %v", got, before["priced"].NoOverlap, over, want)
	}
	for name, b := range map[string]kernel.Batch{"prefill": prefill, "mixed": mixed} {
		if got := k.StepTime(b).NoOverlap; !near(got, before[name].NoOverlap+over) {
			t.Errorf("%s step %v, want its price %v + the overhead %v: the factor applies to decode steps only", name, got, before[name].NoOverlap, over)
		}
	}
}
