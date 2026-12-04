// Original to inference-sim.

package latencykernel_test

import (
	. "github.com/inference-sim/inference-sim/substrate/kernel"

	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
)

const blockingFixture = "minimax-m25-h200-tp8.yaml"

// blockingKernel prices the fixture with the engine environment stated (env empty: not stated),
// the graph mode and enforce_eager as given, and, when perLaunchUs is above zero, a registry that
// carries host_launch_blocking_per_kernel at that value.
func blockingKernel(t *testing.T, env map[string]string, mode string, eager bool, perLaunchUs float64) *Kernel {
	t.Helper()
	in := fixtureInputs(t, blockingFixture)
	editEngine(t, &in, func(e *engineconfig.Engine) {
		e.Env, e.CUDAGraphMode, e.EnforceEager = env, mode, eager
	})
	if perLaunchUs > 0 {
		in.Coefficients = append(append([]*coefficient.Set{}, in.Coefficients...), &coefficient.Set{
			Kind: "CoefficientSet", Name: "test-blocking", Coefficients: []coefficient.Entry{{
				Name: "host_launch_blocking_per_kernel", Value: perLaunchUs, Units: "us_per_transfer",
				Method: "assumed", Rationale: "test",
				Scope: coefficient.Scope{Hardware: []string{"h200"}}}}})
	}
	k, err := newKernel(in)
	if err != nil {
		t.Fatalf("mode %q eager %v env %v: %v", mode, eager, env, err)
	}
	return k
}

// A RUN THAT STATES CUDA_LAUNCH_BLOCKING=1 IS NEVER PRICED FASTER THAN THE SAME RUN WITHOUT IT, in
// any graph mode and for any step, and strictly slower where the registry prices the round trip.
// With blocking launches the host cannot run ahead of the device, so the launch's round trip is
// added to the step; the kernel already composes host and device without overlap, so nothing may
// make a blocking step shorter. An eager step launches every kernel and so pays the round trip
// many times; a full graph replay is one launch and pays it once.
func TestBlockingLaunchesAreNeverFasterAndEagerPaysMost(t *testing.T) {
	on := map[string]string{"CUDA_LAUNCH_BLOCKING": "1"}
	batches := map[string]kernel.Batch{
		"decode 1":     decodeBatch(1, 1, 4096),
		"decode 32":    decodeBatch(32, 1, 4096),
		"prefill 2k":   chunkOn(2048, 0),
		"past capture": decodeBatch(4096, 1, 4096),
	}
	gain := map[string]float64{}
	for _, c := range []struct {
		name, mode string
		eager      bool
	}{{"eager", "", true}, {"full", "FULL", false}, {"piecewise", "PIECEWISE", false}} {
		base := blockingKernel(t, nil, c.mode, c.eager, 50)
		blocked := blockingKernel(t, on, c.mode, c.eager, 50)
		for bn, b := range batches {
			was, now := base.StepTime(b).NoOverlap, blocked.StepTime(b).NoOverlap
			if now <= was {
				t.Errorf("%s, %s: blocking step %v is not slower than the asynchronous %v", c.name, bn, now, was)
			}
			if bn == "decode 1" {
				gain[c.name] = float64(now - was)
			}
		}
	}
	if !(gain["eager"] > gain["piecewise"] && gain["piecewise"] >= gain["full"]) {
		t.Errorf("one decode step's blocking cost: eager %.0f ns, piecewise %.0f, full %.0f; every kernel of an eager step "+
			"is a launch, a piece is one, a graph replay is one", gain["eager"], gain["piecewise"], gain["full"])
	}
}

// A RUN THAT STATES THE VARIABLE IS NEVER PRICED SILENTLY. With no registry value the step is the
// asynchronous one and the Result's assumptions say the variable is not modelled; with a value they
// say it is priced and that the value is calibrated on one deployment and not held out; stated 0 or
// not at all, nothing is said; any other value is refused.
func TestBlockingLaunchIsDisclosedWhenStated(t *testing.T) {
	disclosed := func(k *Kernel) string {
		for _, o := range k.Provenance() {
			if o.Name == "cuda_launch_blocking" {
				return o.Scope
			}
		}
		return ""
	}
	on := map[string]string{"CUDA_LAUNCH_BLOCKING": "1"}
	unpriced := blockingKernel(t, on, "", true, 0)
	if got := disclosed(unpriced); got == "" || !contains(got, "not modelled") {
		t.Errorf("a blocking run with no registry value discloses %q, want \"not modelled\"", got)
	}
	off := blockingKernel(t, nil, "", true, 0)
	if unpriced.StepTime(decodeBatch(1, 1, 4096)).NoOverlap != off.StepTime(decodeBatch(1, 1, 4096)).NoOverlap {
		t.Error("with no registry value the blocking run is priced differently from the asynchronous one")
	}
	if got := disclosed(blockingKernel(t, on, "", true, 50)); !contains(got, "not held out") {
		t.Errorf("a priced blocking run discloses %q, want the \"not held out\" calibration", got)
	}
	for _, env := range []map[string]string{nil, {"CUDA_LAUNCH_BLOCKING": "0"}} {
		if got := disclosed(blockingKernel(t, env, "", true, 50)); got != "" {
			t.Errorf("env %v states no blocking but discloses %q", env, got)
		}
	}
}

func contains(s, sub string) bool {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return true
		}
	}
	return false
}
