package latencykernel

import (
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/price"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// samplingCase is a TP4 dense deployment whose plan states the sampling f sets.
func samplingCase(t *testing.T, f func(*plan.SamplingPlan)) *Kernel {
	t.Helper()
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	return mustKernel(t, planCase(t, d, "llama-3.1-70b-instruct", "h100", 1, "tp: 4, pp: 1, dp: 1",
		func(l *plan.Lowered) {
			if f != nil {
				f(&l.Plan.Sampling)
			}
		}))
}

// decodeBatch is n decode requests at 4,096 tokens of context.
func decodeBatch(n int) kernel.Batch {
	reqs := make([]kernel.ReqShape, n)
	for i := range reqs {
		reqs[i] = kernel.ReqShape{Scheduled: 1, Computed: 4096, PromptLen: 1024}
	}
	return kernel.Batch{Reqs: reqs, DecodeThreshold: 1}
}

// A head that returns FP32 logits (plan.SamplingPlan.LogitsElementBytes 4) has its vocabulary
// gather move twice the bytes of a BF16 one, and the profile's dummy sampler holds the FP32 logits
// beside its FP32 copy (8 bytes an element, not 6). An unstated width is the activation width.
func TestTheLogitsWidthThePlanStatesPricesTheGatherAndTheSamplerPeak(t *testing.T) {
	bf16 := samplingCase(t, nil)
	fp32 := samplingCase(t, func(s *plan.SamplingPlan) { s.LogitsElementBytes = 4 })
	const rows = 64.0
	b16, _ := bf16.logitsGather(bf16.plan.Head, rows, bf16.logitsElementBytes())
	b32, _ := fp32.logitsGather(fp32.plan.Head, rows, fp32.logitsElementBytes())
	big16, _ := bf16.logitsGather(bf16.plan.Head, 2*rows, bf16.logitsElementBytes())
	if b32 <= b16 || b32 != big16 {
		t.Errorf("logits gather of %v rows: %v s at fp32, %v s at bf16; want fp32 equal to bf16 at twice the rows (%v s)",
			rows, b32, b16, big16)
	}
	if got := bf16.logitsElementBytes(); got != price.ActivationBytes {
		t.Errorf("unstated logits width read as %v bytes, want the activation width %v", got, price.ActivationBytes)
	}
	g := bf16.graph
	if p16, p32 := bf16.samplerPeakBytes(g), fp32.samplerPeakBytes(g); p32*6 != p16*8 {
		t.Errorf("sampler peak %v B at fp32 logits, %v B at bf16; want the ratio 8:6", p32, p16)
	}
	if s16, s32 := bf16.StepTime(decodeBatch(64)), fp32.StepTime(decodeBatch(64)); s32.NoOverlap <= s16.NoOverlap {
		t.Errorf("a 64-row decode step is %v with fp32 logits and %v with bf16; the wider gather must cost more",
			s32.NoOverlap, s16.NoOverlap)
	}
}

// Row-sharded sampling (plan.SamplingPlan.RowSharded) delivers each rank its own requests' rows of
// the whole vocabulary, 1/tp of the gather's rows: the exchange is priced as the all-gather of that
// 1/tp payload, so a step's logits exchange of R rows costs what the gather of R/tp rows does, and
// the kernel records how it prices it. At TP 1 the setting moves nothing.
func TestRowShardedSamplingExchangesATPthOfTheLogits(t *testing.T) {
	gathered := samplingCase(t, nil)
	sharded := samplingCase(t, func(s *plan.SamplingPlan) { s.RowSharded = true })
	if r := sharded.exchangedLogitsRows(64); r != 16 {
		t.Errorf("TP4 row-sharded exchange delivers %v of 64 rows, want 16", r)
	}
	if r := gathered.exchangedLogitsRows(64); r != 64 {
		t.Errorf("TP4 gather delivers %v of 64 rows, want 64", r)
	}
	if s, g := sharded.StepTime(decodeBatch(64)), gathered.StepTime(decodeBatch(64)); s.NoOverlap >= g.NoOverlap {
		t.Errorf("a 64-row decode step is %v row-sharded and %v gathered; the smaller exchange must cost less",
			s.NoOverlap, g.NoOverlap)
	}
	noted := false
	for _, a := range sharded.assumptions {
		noted = noted || a.Name == "row_sharded_logits_exchange"
	}
	if !noted {
		t.Error("the row-sharded exchange is priced at the all-gather rate without saying so")
	}
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	one := func(sh bool) *Kernel {
		return mustKernel(t, planCase(t, d, "llama-3.1-70b-instruct", "h100", 1, "tp: 1, pp: 1, dp: 1",
			func(l *plan.Lowered) { l.Plan.Sampling.RowSharded = sh }))
	}
	if a, b := one(true).StepTime(decodeBatch(8)), one(false).StepTime(decodeBatch(8)); a.NoOverlap != b.NoOverlap || a.Overlap != b.Overlap {
		t.Errorf("at TP 1 row sharding moved a step from %v to %v", b, a)
	}
}

// The engine's logits processors (plan.SamplingPlan.ProcessorLaunches, ProcessorBytesPerElement) are
// priced in a step that samples: each launch is eager, at the registry's eager launch and per-kernel
// dispatch, and their traffic is that many bytes for every element of the vocabulary of every row
// the rank samples, read at the HBM rate. Under row-sharded sampling a rank processes its own rows.
func TestTheLogitsProcessorsThePlanStatesArePricedInASamplingStep(t *testing.T) {
	plain := samplingCase(t, nil)
	with := samplingCase(t, func(s *plan.SamplingPlan) { s.ProcessorLaunches, s.ProcessorBytesPerElement = 25, 8 })
	sharded := samplingCase(t, func(s *plan.SamplingPlan) {
		s.ProcessorLaunches, s.ProcessorBytesPerElement, s.RowSharded = 25, 8, true
	})
	want := time.Duration(25 * float64(with.launchEager+with.launchPerKernel))
	if got := with.processorHost(64); got != want || want <= 0 {
		t.Errorf("25 processor launches cost the host %v, want %v (eager launch plus dispatch each)", got, want)
	}
	if got := with.processorHost(0); got != 0 {
		t.Errorf("a step that samples nothing pays %v of processor launches", got)
	}
	vocab := float64(with.graph.Global.VocabSize)
	if got := with.processorBytes(64); got != 64*vocab*8 {
		t.Errorf("processor traffic of 64 rows is %v B, want %v", got, 64*vocab*8)
	}
	if got := sharded.processorBytes(64); got != 16*vocab*8 {
		t.Errorf("row-sharded at TP4, processor traffic of 64 rows is %v B, want a quarter (%v)", got, 16*vocab*8)
	}
	p, w := plain.StepTime(decodeBatch(64)), with.StepTime(decodeBatch(64))
	if w.NoOverlap <= p.NoOverlap {
		t.Errorf("a 64-row decode step is %v with the processors and %v without; they must cost", w.NoOverlap, p.NoOverlap)
	}
	if plain.processorHost(64) != 0 || plain.processorBytes(64) != 0 {
		t.Error("an unstated plan pays for logits processors")
	}
}
