package latencykernel

import (
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// awaitsCase is samplingCase with the sampler awaiting the host or not, the scheduler host costing
// perRequest a request and async scheduling on or off.
func awaitsCase(t *testing.T, awaits, async bool, perRequest time.Duration) *Kernel {
	t.Helper()
	k := samplingCase(t, func(s *plan.SamplingPlan) { s.AwaitsHost = awaits })
	k.schedPerRequest, k.asyncScheduling = perRequest, async
	return k
}

// A sampler that awaits the host (plan.SamplingPlan.AwaitsHost) keeps the scheduler host from
// overlapping the head and sampling: under async scheduling, with the host longer than the step, a
// decode step is longer by exactly the head's device time than with a sampler that waits for nothing;
// with the host far shorter than the forward pass, or without async scheduling (the host is then
// added in full either way), or in a step of new prompts alone (no token is pending), nothing moves.
func TestASamplerThatAwaitsTheHostOverlapsTheHostWithTheForwardPassAlone(t *testing.T) {
	decode := decodeBatch(64)
	prompts := kernel.Batch{Reqs: make([]kernel.ReqShape, 64), DecodeThreshold: 1}
	for i := range prompts.Reqs {
		prompts.Reqs[i] = kernel.ReqShape{Scheduled: 16, PromptLen: 16}
	}
	long := 10 * time.Millisecond // 640 ms of host at 64 requests, far longer than either step
	for _, c := range []struct {
		name  string
		b     kernel.Batch
		async bool
		per   time.Duration
		moves bool
	}{
		{"async, host longer than the step, decode", decode, true, long, true},
		{"async, no host, decode", decode, true, 0, false},
		{"async, host longer than the step, prompts alone", prompts, true, long, false},
		{"sync, host longer than the step, decode", decode, false, long, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			plain := awaitsCase(t, false, c.async, c.per).StepTime(c.b)
			awaited := awaitsCase(t, true, c.async, c.per).StepTime(c.b)
			if !c.moves {
				if awaited.NoOverlap != plain.NoOverlap || awaited.Overlap != plain.Overlap {
					t.Fatalf("step %v awaiting the host, %v not; want them equal", awaited.NoOverlap, plain.NoOverlap)
				}
				return
			}
			k := awaitsCase(t, true, c.async, c.per)
			var head acct
			s := k.shapeOf(c.b)
			k.priceHead(k.plan.Head, &s, &head)
			want := plain.NoOverlap + seconds(deviceSeconds(&head))
			if d := awaited.NoOverlap - want; d < -time.Nanosecond || d > time.Nanosecond {
				t.Fatalf("step %v awaiting the host, %v not; want longer by the head's %v", awaited.NoOverlap,
					plain.NoOverlap, seconds(deviceSeconds(&head)))
			}
		})
	}
}

// SIM-9: a sampler that awaits the host is refused under pipeline parallelism, which the kernel does
// not price for it; the closest layout that runs is the same pool without pipeline stages.
func TestASamplerThatAwaitsTheHostIsRefusedUnderPipelineParallelism(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	awaits := func(l *plan.Lowered) { l.Plan.Sampling.AwaitsHost = true }
	if _, err := New(planCase(t, d, "llama-3.1-70b-instruct", "h100", 1, "tp: 4, pp: 1, dp: 1", awaits)); err != nil {
		t.Fatalf("pp 1: refused: %v", err)
	}
	_, err = New(planCase(t, d, "llama-3.1-70b-instruct", "h100", 1, "tp: 4, pp: 2, dp: 1", awaits))
	if err == nil || !strings.Contains(err.Error(), "pipeline_parallel_size 2") ||
		!strings.Contains(err.Error(), AwaitedSamplingIssue) {
		t.Fatalf("pp 2: err = %v, want a refusal naming pipeline_parallel_size 2 and %s", err, AwaitedSamplingIssue)
	}
}
