package plan

import (
	"slices"
	"strings"
	"testing"
)

// Every resolved setting a plan cannot mean is refused by name, and a plan of meaningful values
// is accepted.
func TestValidateResolvedRefusesEachMeaninglessSettingByName(t *testing.T) {
	if err := (PoolPlan{}).ValidateResolved(); err != nil {
		t.Fatalf("the zero plan, which states nothing, is refused: %v", err)
	}
	ok := PoolPlan{Batch: BatchLimits{Requests: 64, Tokens: 8192}, MaxContext: 8192, PageTokens: 16,
		MemoryFraction: 0.9, Cache: CacheFormat{ElementBytes: 2, LatentCellBytes: 656, StateElementBytes: 4,
			Recurrent: RecurrentPageAligned}, MoE: MoEPlan{RedundantExperts: 16},
		DecodeContext: DecodeContextPlan{Combine: CombineAllToAll, Interleave: 16},
		Engram:        EngramPlacement{Host: true, Shards: 2},
		Graphs:        GraphPolicy{Decode: LaunchGraph, Other: LaunchPiecewise, Ceiling: 512, CodeID: "0123456789abcdef"},
		Host:          HostPlan{CodeID: "fedcba9876543210"},
		Drafts:        DraftPolicy{RetainedTokens: 2}, InFlight: 2,
		Launches:          []LaunchChange{{FromTokens: 1, ToTokens: 128, PerLayer: -3}, {FromTokens: 129, ToTokens: 256, PerLayer: -2}},
		DecodeShards:      []DecodeShard{{Role: "pooler", FromTokens: 1, ToTokens: 256}, {Role: "unpooler", FromTokens: 32, ToTokens: 256}},
		TokenShardedRoles: []string{"router", "experts"},
		FusedGEMMRoles:    []string{"shared_up", "shared_down"},
		Collectives: CollectivePlan{Runs: []CollectiveRun{
			{Section: LayerSection("dense"), Op: "AllReduce", Role: "attn_out", Runs: true},
			{Section: LayerSection("dense"), Op: "AllReduce", Role: "mlp_out"},
			{Section: SectionHead, Op: "AllGather", Role: "logits", Runs: true}}}}
	if err := ok.ValidateResolved(); err != nil {
		t.Fatalf("a plan of meaningful values is refused: %v", err)
	}
	for _, c := range []struct {
		field string
		edit  func(*PoolPlan)
	}{
		{"Host.CodeID", func(p *PoolPlan) { p.Host.CodeID = "NotAHash" }},
		{"Host.CodeID", func(p *PoolPlan) { p.Host.CodeID = "abc" }},
		{"Graphs.CodeID", func(p *PoolPlan) { p.Graphs.CodeID = "0123456789ABCDEF" }},
		{"Batch.Requests", func(p *PoolPlan) { p.Batch.Requests = -1 }},
		{"Batch.Tokens", func(p *PoolPlan) { p.Batch.Tokens = -1 }},
		{"MaxContext", func(p *PoolPlan) { p.MaxContext = -1 }},
		{"PageTokens", func(p *PoolPlan) { p.PageTokens = -1 }},
		{"MemoryFraction", func(p *PoolPlan) { p.MemoryFraction = 1.5 }},
		{"MemoryFraction", func(p *PoolPlan) { p.MemoryFraction = -0.1 }},
		{"Cache.Recurrent", func(p *PoolPlan) { p.Cache.Recurrent = "sometimes" }},
		{"Cache.TrackingSlots", func(p *PoolPlan) { p.Cache.Recurrent = RecurrentTracked }},
		{"Cache.TrackingSlots", func(p *PoolPlan) { p.Cache.TrackingSlots = 1 }},
		{"Cache.TrackingSlots", func(p *PoolPlan) { p.Cache.TrackingSlots = -1 }},
		{"Cache.ElementBytes", func(p *PoolPlan) { p.Cache.ElementBytes = -1 }},
		{"Cache.LatentCellBytes", func(p *PoolPlan) { p.Cache.LatentCellBytes = -1 }},
		{"Cache.StateElementBytes", func(p *PoolPlan) { p.Cache.StateElementBytes = -1 }},
		{"MoE.RedundantExperts", func(p *PoolPlan) { p.MoE.RedundantExperts = -1 }},
		{"MoE.Routing", func(p *PoolPlan) { p.MoE.Routing = "inline" }},
		{"DecodeContext.Combine", func(p *PoolPlan) { p.DecodeContext.Combine = "ring" }},
		{"DecodeContext.Interleave", func(p *PoolPlan) { p.DecodeContext.Interleave = -1 }},
		{"Engram.Shards", func(p *PoolPlan) { p.Engram.Shards = -1 }},
		{"Graphs.Decode", func(p *PoolPlan) { p.Graphs.Decode = "full" }},
		{"Graphs.Other", func(p *PoolPlan) { p.Graphs.Other = "full" }},
		{"Graphs.Ceiling", func(p *PoolPlan) { p.Graphs.Ceiling = -1 }},
		{"Drafts.RetainedTokens", func(p *PoolPlan) { p.Drafts.RetainedTokens = -1 }},
		{"InFlight", func(p *PoolPlan) { p.InFlight = -1 }},
		{"Launches[0] covers 0 to 128", func(p *PoolPlan) { p.Launches = []LaunchChange{{ToTokens: 128, PerLayer: -3}} }},
		{"Launches[0] covers 129 to 128", func(p *PoolPlan) { p.Launches = []LaunchChange{{FromTokens: 129, ToTokens: 128, PerLayer: -3}} }},
		{"Launches[0] changes no launch", func(p *PoolPlan) { p.Launches = []LaunchChange{{FromTokens: 1, ToTokens: 8}} }},
		{"Launches[1] (100 to 256 tokens) overlaps Launches[0]", func(p *PoolPlan) {
			p.Launches = []LaunchChange{{FromTokens: 1, ToTokens: 128, PerLayer: -3}, {FromTokens: 100, ToTokens: 256, PerLayer: -2}}
		}},
		{"DecodeShards[0] names no role", func(p *PoolPlan) { p.DecodeShards[0].Role = "" }},
		{"DecodeShards[0] covers 0 to 256", func(p *PoolPlan) { p.DecodeShards[0].FromTokens = 0 }},
		{"DecodeShards[1] covers 300 to 256", func(p *PoolPlan) { p.DecodeShards[1].FromTokens = 300 }},
		{"DecodeShards[1] names role \"pooler\", which DecodeShards[0] already does", func(p *PoolPlan) { p.DecodeShards[1].Role = "pooler" }},
		{"Collectives.Runs[0] names no section or no op", func(p *PoolPlan) { p.Collectives.Runs[0].Section = "" }},
		{"Collectives.Runs[0] names no section or no op", func(p *PoolPlan) { p.Collectives.Runs[0].Op = "" }},
		{"Collectives.Runs[1] names op \"GEMM\", which is not a collective", func(p *PoolPlan) { p.Collectives.Runs[1].Op = "GEMM" }},
		{"Collectives.Runs[1] names AllReduce \"attn_out\" in \"layer:dense\", which Collectives.Runs[0] already does", func(p *PoolPlan) {
			p.Collectives.Runs[1].Role = "attn_out"
		}},
		{"Collectives.Added[0] names section \"head\", which is not a layer kind", func(p *PoolPlan) {
			p.Collectives.Added = []AddedCollective{{Section: SectionHead, Op: "AllReduce", BytesPerToken: 8}}
		}},
		{"Collectives.Added[0] names op \"All2All\", which is not a tensor-parallel collective", func(p *PoolPlan) {
			p.Collectives.Added = []AddedCollective{{Section: LayerSection("dense"), Op: "All2All", BytesPerToken: 8}}
		}},
		{"Collectives.Added[0] moves 0 bytes a token", func(p *PoolPlan) {
			p.Collectives.Added = []AddedCollective{{Section: LayerSection("dense"), Op: "AllReduce"}}
		}},
		{"TokenShardedRoles[0] names no role", func(p *PoolPlan) { p.TokenShardedRoles[0] = "" }},
		{"GatheredTokenRoles", func(p *PoolPlan) { p.GatheredTokenRoles = []string{"k", "k"} }},
		{"GatheredTokenRoles", func(p *PoolPlan) { p.GatheredTokenRoles = []string{""} }},
		{"PrefillTailMetadataBytes", func(p *PoolPlan) { p.PrefillTailMetadataBytes = []int{0} }},
		{"PrefillMetadataSegmentLimit", func(p *PoolPlan) { p.PrefillTailMetadataBytes = []int{8} }},
		{"PrefillMetadataSegmentLimit", func(p *PoolPlan) { p.PrefillMetadataSegmentLimit = -1 }},
		{"PrefillMetadataBytes", func(p *PoolPlan) { p.PrefillMetadataBytes = []int{0} }},
		{"PrefillExchanges[0] names no layer kind", func(p *PoolPlan) { p.PrefillExchanges = []PrefillExchange{{TokenBytes: []int{8}}} }},
		{"repeats a layer kind", func(p *PoolPlan) { p.PrefillExchanges = []PrefillExchange{{LayerKind: "x"}, {LayerKind: "x"}} }},
		{"positive segment limit", func(p *PoolPlan) { p.PrefillExchanges = []PrefillExchange{{LayerKind: "x", TailBytes: []int{8}}} }},
		{"TokenBytes", func(p *PoolPlan) { p.PrefillExchanges = []PrefillExchange{{LayerKind: "x", TokenBytes: []int{-1}}} }},
		{"TailBytes", func(p *PoolPlan) {
			p.PrefillExchanges = []PrefillExchange{{LayerKind: "x", TailBytes: []int{0}, SegmentLimit: 1}}
		}},
		{"TokenShardedRoles[1] names role \"router\", which TokenShardedRoles[0] already does", func(p *PoolPlan) { p.TokenShardedRoles[1] = "router" }},
		{"FusedGEMMRoles[0] names no role", func(p *PoolPlan) { p.FusedGEMMRoles[0] = "" }},
		{"FusedGEMMRoles[1] names role \"shared_up\", which FusedGEMMRoles[0] already does", func(p *PoolPlan) { p.FusedGEMMRoles[1] = "shared_up" }},
	} {
		p := ok
		p.Launches = slices.Clone(ok.Launches)
		p.DecodeShards = slices.Clone(ok.DecodeShards)
		p.TokenShardedRoles = slices.Clone(ok.TokenShardedRoles)
		p.FusedGEMMRoles = slices.Clone(ok.FusedGEMMRoles)
		p.Collectives.Runs = slices.Clone(ok.Collectives.Runs)
		c.edit(&p)
		err := p.ValidateResolved()
		if err == nil || !strings.Contains(err.Error(), c.field) {
			t.Errorf("%s: err %v, want a refusal naming the field", c.field, err)
		}
	}
}

func TestTPLayoutByOp(t *testing.T) {
	for _, c := range []struct {
		l    TPLayout
		o    string
		want bool
	}{
		{TPDefault, "AllReduce", true}, {TPColumn, "GEMM", true}, {TPRow, "GEMM", true},
		{TPReplicated, "GEMM", true}, {TPSharded, "GEMM", false},
		{TPSharded, "Elementwise", true}, {TPReplicated, "Attention", true},
		{TPColumn, "Attention", false}, {TPReplicated, "GroupedGEMM", false},
		{TPReplicated, "AllGather", false},
		{TPExpertRows, "Gather", true}, {TPExpertRows, "GEMM", false}, {TPReplicated, "Gather", false},
	} {
		if got := c.l.ValidFor(c.o); got != c.want {
			t.Errorf("%q on %s: %v, want %v", c.l, c.o, got, c.want)
		}
	}
}

// The engine's layouts are refused where the op does not accept them, as the graph's were.
func TestAPlanThatStatesALayoutItsNodeDoesNotAcceptIsRefused(t *testing.T) {
	p := PoolPlan{Sharding: []NodeLayout{{Section: "layer:a", Op: "GEMM", TP: TPSharded}}}
	if err := p.ValidateResolved(); err == nil || !strings.Contains(err.Error(), "Sharding[0]") {
		t.Errorf("a sharded GEMM was accepted: %v", err)
	}
}
