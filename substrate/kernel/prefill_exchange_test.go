package latencykernel

import (
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
)

// gatheredCase is the TP2/PCP4 V4.1 layout every test here reads, with one exchange on every
// layer kind of the model.
func gatheredCase(t *testing.T) Inputs {
	t.Helper()
	in := planCase(t, mustEmbedded(t), "deepseek-v4.1-flash", "h200", 1,
		"tp: 2, pcp: 4, pp: 1, dp: 1, enable_expert_parallel: true", func(l *plan.Lowered) {
			l.Plan.Drafts = plan.DraftPolicy{}
			l.Plan.GatheredTokenRoles = []string{"index_wk", "compressor_rope_quant_insert", "index_k_norm_rope_store"}
			l.Plan.GatheredCacheWrites = true
			l.Plan.PrefillMetadataBytes = []int{8}
			l.Plan.PrefillTailMetadataBytes = []int{8}
			l.Plan.PrefillMetadataSegmentLimit = 128
			l.Plan.PrefillExpertsGathered = true
		})
	for _, kind := range in.Model.LayerKinds {
		in.Lowered.Plan.PrefillExchanges = append(in.Lowered.Plan.PrefillExchanges, plan.PrefillExchange{
			LayerKind: kind.ID, TokenBytes: []int{1024}, TailBytes: []int{8, 4096}, SegmentLimit: 128,
		})
	}
	return in
}

var gatheredStep = kernel.Batch{DecodeThreshold: 1,
	Reqs: []kernel.ReqShape{{Computed: 32768, Scheduled: 8192, PromptLen: 40960}}}

func TestGatheredPrefillPlanFieldsChangeTheirPrices(t *testing.T) {
	in := gatheredCase(t)
	build := func(t *testing.T, p *plan.Lowered) kernel.StepEstimate {
		t.Helper()
		c := in
		c.Lowered = p
		k, err := New(c)
		if err != nil {
			t.Fatal(err)
		}
		return k.StepTime(gatheredStep)
	}
	base := build(t, in.Lowered)
	for _, c := range []struct {
		name string
		edit func(*plan.PoolPlan)
	}{
		{"exchanges", func(p *plan.PoolPlan) { p.PrefillExchanges = nil }},
		{"token bytes", func(p *plan.PoolPlan) {
			for i := range p.PrefillExchanges {
				p.PrefillExchanges[i].TokenBytes = nil
			}
		}},
		{"tail bytes", func(p *plan.PoolPlan) {
			for i := range p.PrefillExchanges {
				p.PrefillExchanges[i].TailBytes = nil
			}
		}},
		{"segment limit", func(p *plan.PoolPlan) {
			for i := range p.PrefillExchanges {
				p.PrefillExchanges[i].SegmentLimit = 1
			}
		}},
		{"gathered roles", func(p *plan.PoolPlan) { p.GatheredTokenRoles = nil }},
		{"cache writes", func(p *plan.PoolPlan) { p.GatheredCacheWrites = false }},
		{"metadata", func(p *plan.PoolPlan) { p.PrefillMetadataBytes = nil }},
		{"tail metadata", func(p *plan.PoolPlan) { p.PrefillTailMetadataBytes = nil }},
		{"metadata segment limit", func(p *plan.PoolPlan) { p.PrefillMetadataSegmentLimit = 1 }},
		{"experts gathered", func(p *plan.PoolPlan) { p.PrefillExpertsGathered = false }},
	} {
		t.Run(c.name, func(t *testing.T) {
			p := cloneLowered(*in.Lowered)
			c.edit(&p.Plan)
			if got := build(t, &p); got.NoOverlap == base.NoOverlap {
				t.Fatal("plan edit changed no price")
			}
		})
	}
}

// PrefillExchange.LayerKind names WHICH layers gather the stated exchange; a layer kind no
// entry names keeps the gather pcpPrefillGathers infers from its geometry. So the same
// exchange priced on one kind is not the same price as on a kind of another depth, and that
// is this field's proof rather than a name the model does not have -- New refuses those
// (TestGatheredPrefillPlanRefusesNamesTheModelDoesNotHave), so an unpriced silent fallback
// can no longer stand in for one.
//
// Two kinds of EQUAL depth and like geometry do coincide, and that is not a defect: the
// exchange costs what its layers cost. What must not happen is every kind coinciding, which
// is what ignoring the name would look like.
func TestExchangeLayerKindSelectsTheLayersThatGather(t *testing.T) {
	in := gatheredCase(t)
	base, err := New(in)
	if err != nil {
		t.Fatal(err)
	}
	depth := map[string]int{}
	for _, l := range base.plan.Layers {
		depth[l.ID] += l.Count
	}
	priceOn := func(t *testing.T, kind string) time.Duration {
		t.Helper()
		p := cloneLowered(*in.Lowered)
		p.Plan.PrefillExchanges = []plan.PrefillExchange{{
			LayerKind: kind, TokenBytes: []int{1 << 16}, TailBytes: []int{8, 4096}, SegmentLimit: 128}}
		c := in
		c.Lowered = &p
		one, err := New(c)
		if err != nil {
			t.Fatal(err)
		}
		return one.StepTime(gatheredStep).NoOverlap
	}
	prices := map[string]time.Duration{}
	for _, kind := range in.Model.LayerKinds {
		prices[kind.ID] = priceOn(t, kind.ID)
	}
	distinct := map[time.Duration]bool{}
	for _, d := range prices {
		distinct[d] = true
	}
	if len(distinct) < 2 {
		t.Fatalf("one exchange prices the same (%v) on all %d layer kinds, so the kind it names "+
			"is not read", prices, len(prices))
	}
	// A deeper kind runs the exchange more times, so it cannot cost what a shallower one does.
	for a, pa := range prices {
		for b, pb := range prices {
			if depth[a] != depth[b] && pa == pb {
				t.Errorf("the exchange on %s (%d layers) prices the same as on %s (%d layers): %s",
					a, depth[a], b, depth[b], pa)
			}
		}
	}
}

// exchangeLaunches is the launch count the FIXTURE states, computed from the plan and the
// graph rather than from stepKernels: one per metadata gather, once per step, and one per
// exchange entry per layer of the kind it names. Deriving the expectation from the code under
// test would let an implementation that drops a term drop it from the expectation too.
func exchangeLaunches(t *testing.T, k *Kernel, p *plan.PoolPlan) int {
	t.Helper()
	n := len(p.PrefillMetadataBytes) + len(p.PrefillTailMetadataBytes)
	for _, l := range k.plan.Layers {
		for _, e := range p.PrefillExchanges {
			if e.LayerKind == l.ID {
				n += l.Count * (len(e.TokenBytes) + len(e.TailBytes))
			}
		}
	}
	if n == 0 {
		t.Fatal("the fixture states no exchange launches, so nothing here proves anything")
	}
	return n
}

// X13: the exchanges add one kernel launch per metadata gather and one per exchange entry per
// layer (stepKernels), and that count is charged as host time (launchSeconds, modeHost).
// Nothing pinned it before: every case of TestGatheredPrefillPlanFieldsChangeTheirPrices
// removes an exchange's BYTES along with its launches, and the bytes alone move the price, so
// all of them pass with the launch term at zero.
//
// All THREE sources vary together here -- token gathers, per-layer tail gathers and the
// per-step metadata -- because varying only the token gathers leaves a dropped
// len(e.TailBytes) passing.
func TestExchangeLaunchesAreCountedPerGatherAndLayer(t *testing.T) {
	in := gatheredCase(t)
	at := func(t *testing.T, copies int) (int, time.Duration) {
		t.Helper()
		p := cloneLowered(*in.Lowered)
		for i := range p.Plan.PrefillExchanges {
			p.Plan.PrefillExchanges[i].TokenBytes = slices.Repeat([]int{1024}, copies)
			p.Plan.PrefillExchanges[i].TailBytes = slices.Repeat([]int{4096}, copies)
		}
		p.Plan.PrefillMetadataBytes = slices.Repeat([]int{8}, copies)
		p.Plan.PrefillTailMetadataBytes = slices.Repeat([]int{8}, copies)
		c := in
		c.Lowered = &p
		k, err := New(c)
		if err != nil {
			t.Fatal(err)
		}
		return k.stepKernels(gatheredStep), k.StepTime(gatheredStep).PerResource[kernel.ResourceHost]
	}
	base, err := New(in)
	if err != nil {
		t.Fatal(err)
	}
	// One copy is one token gather and one tail gather on every stated kind, plus the two
	// per-step metadata gathers.
	perCopy := 2
	for _, l := range base.plan.Layers {
		for _, e := range in.Lowered.Plan.PrefillExchanges {
			if e.LayerKind == l.ID {
				perCopy += 2 * l.Count
			}
		}
	}
	if perCopy <= 2 {
		t.Fatal("the fixture states no per-layer exchanges, so this proves nothing")
	}
	n0, h0 := at(t, 0)
	n1, h1 := at(t, 1)
	n2, h2 := at(t, 2)
	if n1-n0 != perCopy || n2-n1 != perCopy {
		t.Errorf("a token gather and a tail gather on every stated layer kind, plus the metadata, "+
			"add %d then %d launches, want %d each", n1-n0, n2-n1, perCopy)
	}
	// Host time is affine in the launch count, so one more copy costs what the one before it
	// did. Equal to the nanosecond each term is rounded to: the two points truncate their own
	// float seconds independently (seconds()), so they may differ by one tick either way.
	if skew := (h2 - h1) - (h1 - h0); skew < -2*time.Nanosecond || skew > 2*time.Nanosecond {
		t.Errorf("the first added copy costs %s of host time and the second %s (%s apart); the "+
			"host term is affine in the launch count, so they are equal", h1-h0, h2-h1, skew)
	}
	if h1-h0 <= 0 {
		t.Fatalf("%d added launches cost %s of host time, so a dropped count would not be caught",
			perCopy, h1-h0)
	}
}

// The absolute host cost of the exchange launches, against the fixture's own per-launch
// coefficients, on a step whose launch mode is stated rather than inferred. Linearity alone
// would pass with every launch priced at twice its cost.
//
// Under a FULL decode graph modeHost returns replayPerStep and ignores the kernel count, so
// the whole per-launch cost here is launchPerKernel -- which is also why the exchanges' own
// launches must still be counted on a decode step (stepKernels charges them whenever
// dcp <= 1). This is the form TestRoutingLaunchSeparatesAModularFromAMonolithicResolution
// uses, with its tolerance.
func TestExchangeLaunchesCostTheirLaunchPriceUnderAFullDecodeGraph(t *testing.T) {
	in := gatheredCase(t)
	with, err := New(in)
	if err != nil {
		t.Fatal(err)
	}
	b := oneDecode()
	if !with.decodeGraphed(b) || with.graphDecode != graphModeFull {
		t.Skipf("the fixture does not replay a full decode graph (mode %v), so launchPerKernel is "+
			"not the whole per-launch cost", with.graphDecode)
	}
	if b.PaddedTokens() > with.captureTokens {
		t.Skipf("a %d-token decode step is past the %d-token capture ceiling, so it runs eager",
			b.PaddedTokens(), with.captureTokens)
	}
	want := time.Duration(exchangeLaunches(t, with, &in.Lowered.Plan)) * with.launchPerKernel
	bare := cloneLowered(*in.Lowered)
	bare.Plan.PrefillExchanges = nil
	bare.Plan.PrefillMetadataBytes = nil
	bare.Plan.PrefillTailMetadataBytes = nil
	c := in
	c.Lowered = &bare
	without, err := New(c)
	if err != nil {
		t.Fatal(err)
	}
	got := with.StepTime(b).PerResource[kernel.ResourceHost] -
		without.StepTime(b).PerResource[kernel.ResourceHost]
	if d := got - want; d < -time.Microsecond || d > time.Microsecond {
		t.Errorf("the exchange launches cost %s of host time on a graphed decode step, want %s "+
			"(%d launches at %v each)", got, want, exchangeLaunches(t, with, &in.Lowered.Plan),
			with.launchPerKernel)
	}
}

// The same absolute check on an EAGER step, where modeHost charges launchEager a kernel on top
// of launchPerKernel. The launch mode is stated on the plan rather than reached by exceeding
// the capture ceiling: past the ceiling targetHost returns max(eager, captured), so a step
// over it is not guaranteed to settle at the eager price.
func TestExchangeLaunchesCostTheirLaunchPriceUnderAnEagerStep(t *testing.T) {
	in := gatheredCase(t)
	eager := func(l *plan.Lowered) {
		l.Plan.Graphs = plan.GraphPolicy{CodeID: l.Plan.Graphs.CodeID,
			Decode: plan.LaunchEager, Other: plan.LaunchEager}
	}
	p := cloneLowered(*in.Lowered)
	eager(&p)
	c := in
	c.Lowered = &p
	with, err := New(c)
	if err != nil {
		t.Fatal(err)
	}
	if with.graphOther != graphModeEager {
		t.Fatalf("the plan states an eager launch but the kernel resolved %v", with.graphOther)
	}
	bare := cloneLowered(*in.Lowered)
	eager(&bare)
	bare.Plan.PrefillExchanges = nil
	bare.Plan.PrefillMetadataBytes = nil
	bare.Plan.PrefillTailMetadataBytes = nil
	c2 := in
	c2.Lowered = &bare
	without, err := New(c2)
	if err != nil {
		t.Fatal(err)
	}
	n := exchangeLaunches(t, with, &p.Plan)
	want := time.Duration(n) * (with.launchEager + with.launchPerKernel)
	got := with.StepTime(gatheredStep).PerResource[kernel.ResourceHost] -
		without.StepTime(gatheredStep).PerResource[kernel.ResourceHost]
	if d := got - want; d < -time.Microsecond || d > time.Microsecond {
		t.Errorf("the exchange launches cost %s of host time on an eager step, want %s (%d launches "+
			"at %v + %v each)", got, want, n, with.launchEager, with.launchPerKernel)
	}
}

// A name that matches nothing in the graph is a renamed role or layer kind, not a variant
// that lacks it: the plan would otherwise fall back to the inferred gather, or price nothing,
// with no error. This is the check New already makes for an added collective.
func TestGatheredPrefillPlanRefusesNamesTheModelDoesNotHave(t *testing.T) {
	in := gatheredCase(t)
	for _, c := range []struct {
		name string
		want string
		edit func(*plan.PoolPlan)
	}{
		{"absent layer kind", "is no layer kind of the model", func(p *plan.PoolPlan) {
			for i := range p.PrefillExchanges {
				p.PrefillExchanges[i].LayerKind = fmt.Sprintf("absent%d", i)
			}
		}},
		{"renamed gathered role", "no node of the model carries", func(p *plan.PoolPlan) {
			p.GatheredTokenRoles = []string{"index_wk_renamed"}
		}},
	} {
		t.Run(c.name, func(t *testing.T) {
			p := cloneLowered(*in.Lowered)
			c.edit(&p.Plan)
			cs := in
			cs.Lowered = &p
			_, err := New(cs)
			if err == nil {
				t.Fatal("the plan was accepted, so its gathers would go unpriced in silence")
			}
			if !strings.Contains(err.Error(), c.want) {
				t.Fatalf("error %q does not say %q", err, c.want)
			}
		})
	}
}

// Routing masks padded rows, unlike the latent gather and its dense projections.
func TestGatheredExpertPoolCountsRealRowsInRaggedChunks(t *testing.T) {
	for _, width := range []int{2, 4, 8} {
		in := planCase(t, mustEmbedded(t), "deepseek-v4.1-flash", "h200", 1,
			fmt.Sprintf("tp: 1, pcp: %d, pp: 1, dp: 1, enable_expert_parallel: true", width),
			func(l *plan.Lowered) { l.Plan.Drafts = plan.DraftPolicy{}; l.Plan.PrefillExpertsGathered = true })
		k, err := New(in)
		if err != nil {
			t.Fatal(err)
		}
		for _, n := range []int{2, 7, 17, 1001} {
			b := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: n, PromptLen: n}}}
			for i := 0; i < 5; i++ {
				b.Reqs = append(b.Reqs, kernel.ReqShape{Computed: 1024, Scheduled: 1})
			}
			shape := k.shapeOf(b)
			if shape.moeRows != float64(n+5) {
				t.Fatalf("PCP%d prefill%d + 5 decodes routes %g rows", width, n, shape.moeRows)
			}
		}
	}
}
