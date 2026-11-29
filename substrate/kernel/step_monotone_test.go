package latencykernel

import (
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// Adding a decode request to a step that prefills can only add work, so the step never gets cheaper. The prefill-attention kernel's efficiency is a function of the query tokens it
// runs, the prefill chunks', and a decode row is not among them: evaluating the ramp at the step's whole token count made the kernel faster as decode rows joined, and a one-token
// request added to a nine-token prefill chunk lowered a step by a tick.
func TestAddingADecodeRowToAPrefillStepNeverLowersItsPrice(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	for _, chip := range []string{"h200", "b200"} {
		k := mustKernel(t, planCase(t, d, "llama-3.1-70b-instruct", chip, 1, "tp: 4, pp: 1, dp: 1", nil))
		for _, chunk := range []int{2, 3, 5, 9, 12, 17, 24, 33, 48, 64, 130, 257, 513} {
			prefill := kernel.ReqShape{Scheduled: chunk, Computed: 4065, PromptLen: 4065 + chunk + 1016}
			prev := k.StepTime(kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{prefill}}).NoOverlap
			for rows := 1; rows <= 12; rows++ {
				reqs := []kernel.ReqShape{prefill}
				for i := 0; i < rows; i++ {
					reqs = append(reqs, kernel.ReqShape{Scheduled: 1, Computed: 1024, PromptLen: 1024})
				}
				got := k.StepTime(kernel.Batch{DecodeThreshold: 1, Reqs: reqs}).NoOverlap
				if got < prev-time.Nanosecond {
					t.Fatalf("%s: a %d-token prefill chunk with %d decode rows costs %v, less than with %d (%v)", chip, chunk, rows, got, rows-1, prev)
				}
				prev = got
			}
		}
	}
}
