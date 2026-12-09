package latencykernel

import (
	"fmt"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"testing"
)

func TestGatheredPrefillPlanFieldsChangeTheirPrices(t *testing.T) {
	in := planCase(t, mustEmbedded(t), "deepseek-v4.1-flash", "h200", 1, "tp: 2, pcp: 4, pp: 1, dp: 1, enable_expert_parallel: true", func(l *plan.Lowered) {
		l.Plan.Drafts = plan.DraftPolicy{}
		l.Plan.GatheredTokenRoles = []string{"index_wk", "compressor_rope_quant_insert", "index_k_norm_rope_store"}
		l.Plan.GatheredCacheWrites = true
		l.Plan.PrefillMetadataBytes = []int{8}
		l.Plan.PrefillTailMetadataBytes = []int{8}
		l.Plan.PrefillMetadataSegmentLimit = 128
		l.Plan.PrefillExpertGroups = 4
	})
	for _, kind := range in.Model.LayerKinds {
		in.Lowered.Plan.PrefillExchanges = append(in.Lowered.Plan.PrefillExchanges, plan.PrefillExchange{
			LayerKind: kind.ID, TokenBytes: []int{1024}, TailBytes: []int{8, 4096}, SegmentLimit: 128,
		})
	}
	step := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Computed: 32768, Scheduled: 8192, PromptLen: 40960}}}
	build := func(t *testing.T, p *plan.Lowered) kernel.StepEstimate {
		t.Helper()
		c := in
		c.Lowered = p
		k, err := New(c)
		if err != nil {
			t.Fatal(err)
		}
		return k.StepTime(step)
	}
	base := build(t, in.Lowered)
	for _, c := range []struct {
		name string
		edit func(*plan.PoolPlan)
	}{
		{"exchanges", func(p *plan.PoolPlan) { p.PrefillExchanges = nil }},
		{"layer kind", func(p *plan.PoolPlan) {
			for i := range p.PrefillExchanges {
				p.PrefillExchanges[i].LayerKind = fmt.Sprintf("absent%d", i)
			}
		}},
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
		{"expert groups", func(p *plan.PoolPlan) { p.PrefillExpertGroups = 0 }},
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

// Routing masks padded rows, unlike the latent gather and its dense projections.
func TestGatheredExpertPoolCountsRealRowsInRaggedChunks(t *testing.T) {
	for _, width := range []int{2, 4, 8} {
		in := planCase(t, mustEmbedded(t), "deepseek-v4.1-flash", "h200", 1,
			fmt.Sprintf("tp: 1, pcp: %d, pp: 1, dp: 1, enable_expert_parallel: true", width),
			func(l *plan.Lowered) { l.Plan.Drafts = plan.DraftPolicy{}; l.Plan.PrefillExpertGroups = width })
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
