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

// awaitedIncrease is how much longer step b is when the sampler awaits the host than when it does
// not, under async scheduling with the scheduler host costing per a request.
func awaitedIncrease(t *testing.T, b kernel.Batch, per time.Duration) time.Duration {
	t.Helper()
	return awaitsCase(t, true, true, per).StepTime(b).NoOverlap - awaitsCase(t, false, true, per).StepTime(b).NoOverlap
}

// A sampler that awaits the host (plan.SamplingPlan.AwaitsHost) keeps the scheduler host from
// overlapping the step's sampling-time passes, under async scheduling, in a step that decodes a
// request. The laws, priced through StepTime alone:
//   - with the host longer than the step, the step grows by a fixed positive amount that does not
//     depend on how long the host is, and that is shorter than the whole device step;
//   - with a host between the forward pass and the step, it grows by less than that amount, and with
//     a host far shorter than the forward pass, not at all;
//   - a step that decodes even one request is deferred (a mixed step, and the first decode after a
//     prompt, Computed == PromptLen), a step of new prompts alone is not;
//   - without async scheduling (the host is added in full either way) nothing moves.
func TestASamplerThatAwaitsTheHostOverlapsTheHostWithTheForwardPassAlone(t *testing.T) {
	decode := decodeBatch(64)
	prompts := kernel.Batch{Reqs: make([]kernel.ReqShape, 64), DecodeThreshold: 1}
	for i := range prompts.Reqs {
		prompts.Reqs[i] = kernel.ReqShape{Scheduled: 16, PromptLen: 16}
	}
	mixed := kernel.Batch{Reqs: append(append([]kernel.ReqShape{}, prompts.Reqs[:63]...),
		kernel.ReqShape{Scheduled: 1, Computed: 4096, PromptLen: 1024}), DecodeThreshold: 1}
	first := kernel.Batch{Reqs: append(append([]kernel.ReqShape{}, prompts.Reqs[:63]...),
		kernel.ReqShape{Scheduled: 1, Computed: 1024, PromptLen: 1024}), DecodeThreshold: 1}
	device := awaitsCase(t, false, true, 0).StepTime(decode).NoOverlap
	long, longer := 10*time.Millisecond, 20*time.Millisecond // 640 and 1280 ms of host at 64 requests

	full := awaitedIncrease(t, decode, long)
	if full <= 0 || full >= device {
		t.Fatalf("host-bound decode step grows by %v awaiting the host; want more than 0 and less than the step's %v",
			full, device)
	}
	if again := awaitedIncrease(t, decode, longer); again != full {
		t.Errorf("host-bound decode step grows by %v at twice the host, %v at once; the exposed sampling must not "+
			"depend on the host", again, full)
	}
	// A host just over the forward pass alone: the step's device time less the sampling time, plus half of it.
	mid := (device - full + full/2) / 64
	if got := awaitedIncrease(t, decode, mid); got <= 0 || got >= full {
		t.Errorf("a host between the forward pass and the step grows the step by %v; want between 0 and %v", got, full)
	}
	if got := awaitedIncrease(t, decode, device/640); got != 0 {
		t.Errorf("a host a tenth of the step grows it by %v awaiting the host; want 0", got)
	}
	for _, c := range []struct {
		name  string
		b     kernel.Batch
		moves bool
	}{{"mixed step", mixed, true}, {"first decode after the prompt", first, true}, {"prompts alone", prompts, false}} {
		got := awaitedIncrease(t, c.b, long)
		if (got > 0) != c.moves {
			t.Errorf("%s: grows by %v awaiting the host; want a change %v", c.name, got, c.moves)
		}
	}
	plain := awaitsCase(t, false, false, long).StepTime(decode).NoOverlap
	if awaited := awaitsCase(t, true, false, long).StepTime(decode).NoOverlap; awaited != plain {
		t.Errorf("without async scheduling: %v awaiting the host, %v not; want them equal", awaited, plain)
	}
}

// With a drafter, its passes run at sampling too (sample_tokens proposes after the sampler), so a
// host-bound step that drafts grows by more, awaiting the host, than the same step whose drafter
// proposes nothing (kernel.Batch.SkipDrafts).
func TestASamplerThatAwaitsTheHostAlsoWaitsForTheDrafter(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	k := func(awaits bool) *Kernel {
		in := withNamedDrafter(t, d, "minimax-m3-mxfp8", "minimax-m3-eagle3", "b200", 3)
		in = withPlan(in, func(l *plan.Lowered) { l.Plan.Sampling.AwaitsHost = awaits })
		k := mustKernel(t, in)
		k.schedPerRequest, k.asyncScheduling = 10*time.Millisecond, true
		return k
	}
	awaited, plain := k(true), k(false)
	reqs := make([]kernel.ReqShape, 16)
	for i := range reqs {
		reqs[i] = kernel.ReqShape{Scheduled: 4, Computed: 4096, PromptLen: 1024}
	}
	grow := func(skip bool) time.Duration {
		b := kernel.Batch{DecodeThreshold: 4, SkipDrafts: skip, Reqs: reqs}
		return awaited.StepTime(b).NoOverlap - plain.StepTime(b).NoOverlap
	}
	if drafts, none := grow(false), grow(true); drafts <= none || none <= 0 {
		t.Errorf("host-bound step grows by %v with drafts and %v without, awaiting the host; want the drafter's "+
			"passes to add to it", drafts, none)
	}
}

// SIM-9: a sampler that awaits the host is refused under pipeline parallelism, which the kernel does
// not price for it; the closest layouts that run are the same pool without pipeline stages, and the
// same pipelined pool with a sampler that awaits nothing.
func TestASamplerThatAwaitsTheHostIsRefusedUnderPipelineParallelism(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	// Pipeline parallelism compares the stages' KV pools, which needs the engine's memory fraction.
	util := func(l *plan.Lowered) { l.Plan.MemoryFraction = 0.9 }
	awaits := func(l *plan.Lowered) { util(l); l.Plan.Sampling.AwaitsHost = true }
	if _, err := New(planCase(t, d, "llama-3.1-70b-instruct", "h200", 1, "tp: 2, pp: 1, dp: 1", awaits)); err != nil {
		t.Fatalf("pp 1: refused: %v", err)
	}
	if _, err := New(planCase(t, d, "llama-3.1-70b-instruct", "h200", 1, "tp: 2, pp: 2, dp: 1", util)); err != nil {
		t.Fatalf("pp 2 without a sampler that awaits the host: refused: %v", err)
	}
	_, err = New(planCase(t, d, "llama-3.1-70b-instruct", "h200", 1, "tp: 2, pp: 2, dp: 1", awaits))
	if err == nil || !strings.Contains(err.Error(), "pp 2") || !strings.Contains(err.Error(), AwaitedSamplingIssue) {
		t.Fatalf("pp 2: err = %v, want a refusal naming pp 2 and %s", err, AwaitedSamplingIssue)
	}
}
