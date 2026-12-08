package latencykernel

import (
	"fmt"
	"math/rand"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// sglangHostCode is the CodeID of SGLang's host code path (registry/inputs/engine_code_ids.json), which the batch-path admission entries list.
const sglangHostCode = "633f073b5ee057417583d09b720db20df2545a8ff841c478d713743fc6bbe40a"

func clientPathKernel(t *testing.T, chip, path string) *Kernel {
	t.Helper()
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := planCase(t, d, "qwen3.5-397b-a17b-fp8", chip, 1, "tp: 8, pp: 1, dp: 1",
		func(l *plan.Lowered) { l.Plan.Host.CodeID = sglangHostCode })
	in.ClientPath = path
	return mustKernel(t, in)
}

// The client path is a fact of the client that sent the traffic, so two kernels for one scenario that differ only in it price every step, every memory
// figure and every transfer alike and differ in the host's admission delay alone. The step shapes are drawn at random and compared in full.
func TestTheClientPathChangesTheAdmissionDelayAndNothingElse(t *testing.T) {
	rnd := rand.New(rand.NewSource(7))
	for _, chip := range []string{"b200", "h200"} {
		api, batch := clientPathKernel(t, chip, "api"), clientPathKernel(t, chip, "batch")
		for i := 0; i < 40; i++ {
			var reqs []kernel.ReqShape
			for j, n := 0, 1+rnd.Intn(6); j < n; j++ {
				prompt := 256 + rnd.Intn(8000)
				if rnd.Intn(2) == 0 {
					reqs = append(reqs, kernel.ReqShape{Scheduled: 1, Computed: prompt - 1, PromptLen: prompt})
				} else {
					reqs = append(reqs, kernel.ReqShape{Scheduled: prompt, PromptLen: prompt})
				}
			}
			b := kernel.Batch{DecodeThreshold: 1, Reqs: reqs}
			if got, want := fmt.Sprint(batch.StepTime(b)), fmt.Sprint(api.StepTime(b)); got != want {
				t.Fatalf("%s: step %d is priced %s on the batch path and %s on the API path", chip, i, got, want)
			}
		}
		if got, want := fmt.Sprint(batch.FixedBytes(), batch.SequenceVariableBytes(4096), batch.PDTransferDemand(4096, kernel.Placement{}, kernel.Placement{})),
			fmt.Sprint(api.FixedBytes(), api.SequenceVariableBytes(4096), api.PDTransferDemand(4096, kernel.Placement{}, kernel.Placement{})); got != want {
			t.Errorf("%s: memory or transfer demand differs between the paths: %s against %s", chip, got, want)
		}
		if got, want := batch.OutputTokenOverhead(), api.OutputTokenOverhead(); got != want {
			t.Errorf("%s: per-token output cost differs between the paths: %v against %v", chip, got, want)
		}
		a, b := api.AdmissionDemand(1024), batch.AdmissionDemand(1024)
		if a.Service != b.Service {
			t.Errorf("%s: the per-token admission term (Service) differs between the paths: %v against %v", chip, a.Service, b.Service)
		}
		if b.Delay >= a.Delay {
			t.Errorf("%s: admission delay on the batch path is %v, not below the API path's %v: a batch post has no template, tokenizer call or stream to wait for", chip, b.Delay, a.Delay)
		}
	}
}

// Admission is a property of the path alone: for one path it is never negative, it is the same for a request whatever the batch it travels in (it reads
// no batch size), and a request of no tokens asks for nothing.
func TestAdmissionIsNonNegativeAndConstantInTheBatchForOnePath(t *testing.T) {
	for _, path := range []string{"", "api", "batch"} {
		k := clientPathKernel(t, "b200", path)
		base := k.AdmissionDemand(2048)
		if base.Delay < 0 || base.Service < 0 {
			t.Errorf("path %q: admission demand %+v is negative", path, base)
		}
		for _, batchSize := range []int{1, 2, 8, 16, 64, 512} {
			// The same prompt, asked for as a member of a batch of any size: the demand is a function of the prompt alone.
			var got [2]time.Duration
			for i := 0; i < batchSize && i < 3; i++ {
				d := k.AdmissionDemand(2048)
				got = [2]time.Duration{d.Service, d.Delay}
			}
			if got != [2]time.Duration{base.Service, base.Delay} {
				t.Errorf("path %q: a request's admission demand changed with batch size %d: %v against %v", path, batchSize, got, base)
			}
		}
		if z := k.AdmissionDemand(0); z != (kernel.HostDemand{}) {
			t.Errorf("path %q: a request of no tokens demands %+v, want nothing", path, z)
		}
		for _, n := range []int{1, 64, 1024, 8192, 65536} {
			if d := k.AdmissionDemand(n); d.Service < 0 || d.Delay < 0 {
				t.Errorf("path %q: %d tokens demand %+v", path, n, d)
			}
		}
	}
}
