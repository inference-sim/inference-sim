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
// and 3.3): every step, device and host time alike, is that many times BLIS's price, and the
// device overhead is added on top unscaled. With no entry the factor is 1 and every price is the
// one it was.
func TestAnEngineStepFactorScalesEveryStepAndTheOverheadJoinsUnscaled(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	k := mustKernel(t, planCase(t, d, "gpt-oss-120b", "b200", 1, "tp: 4, pp: 1, dp: 1", nil))
	batches := []kernel.Batch{
		{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 1, Computed: 1024, PromptLen: 1024}}},
		{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 2048, Computed: 0, PromptLen: 2048}}},
	}
	before := make([]kernel.StepEstimate, len(batches))
	for i, b := range batches {
		before[i] = k.StepTime(b)
	}
	const over = 700 * time.Microsecond
	k.stepFactor, k.stepDeviceOverhead = 1.5, over
	near := func(a, b time.Duration) bool { return a-b < 3*time.Microsecond && b-a < 3*time.Microsecond }
	for i, b := range batches {
		after := k.StepTime(b)
		if want := time.Duration(1.5*float64(before[i].NoOverlap)) + over; !near(after.NoOverlap, want) {
			t.Errorf("batch %d: step %v, want 1.5 x %v + %v = %v", i, after.NoOverlap, before[i].NoOverlap, over, want)
		}
		host := before[i].PerClass[kernel.ClassUncoveredHost]
		if want := time.Duration(1.5 * float64(host)); !near(after.PerClass[kernel.ClassUncoveredHost], want) {
			t.Errorf("batch %d: host %v, want 1.5 x %v", i, after.PerClass[kernel.ClassUncoveredHost], host)
		}
	}
}
