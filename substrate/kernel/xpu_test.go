package latencykernel

import (
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/scenario"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
	"github.com/inference-sim/inference-sim/substrate/load"
)

func b60PricingFixture(t *testing.T, d *load.Data) Inputs {
	t.Helper()
	return planCase(t, d, "qwen2.5-7b-instruct", "b60", 1, "tp: 4, dp: 1, pp: 1", func(l *plan.Lowered) {
		p := &l.Plan
		p.Batch = plan.BatchLimits{Requests: 16, Tokens: 2048}
		p.PageTokens = 64
		p.Graphs.Decode, p.Graphs.Other = plan.LaunchEager, plan.LaunchEager
		p.WeightFormat = "bf16"
		p.Collectives.AllReduce = plan.AllReduceXCCL
	})
}

func TestB60CatalogPricingAndOffloadRefusal(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := b60PricingFixture(t, d)
	k, err := New(in)
	if err != nil {
		t.Fatal(err)
	}
	e := k.StepTime(kernel.Batch{Reqs: []kernel.ReqShape{{Scheduled: 1, Computed: 4095, PromptLen: 4096}}, DecodeThreshold: 1})
	if e.Overlap <= 0 || e.NoOverlap < e.Overlap {
		t.Fatalf("invalid B60 decode price: %+v", e)
	}
	dep := *in.Deployment
	dep.Offload = &deployment.Offload{Tiers: []deployment.Tier{{Device: "cpu_dram", Bytes: 1 << 30}}}
	in.Deployment = &dep
	if _, err := New(in); err == nil || !strings.Contains(err.Error(), "offload") {
		t.Fatalf("got %v, want the XPU offload refusal", err)
	}
}

func TestB60PricesMultipleDenseLayerKinds(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := b60PricingFixture(t, d)
	graph := *in.Model
	extra := graph.LayerKinds[0]
	extra.ID = "dense_tail"
	graph.LayerKinds = append(slices.Clone(graph.LayerKinds), extra)
	graph.Stack.Repeat--
	graph.Stack.Epilogue = []string{extra.ID}
	in.Model = &graph
	in.Lowered.Plan.Sharding = nil
	in = completeRuns(in)
	k, err := New(in)
	if err != nil {
		t.Fatal(err)
	}
	e := k.StepTime(kernel.Batch{Reqs: []kernel.ReqShape{{Scheduled: 512, PromptLen: 512}}, DecodeThreshold: 1})
	if e.Overlap <= 0 || e.NoOverlap < e.Overlap {
		t.Fatalf("invalid multi-kind B60 prefill price: %+v", e)
	}
}

func TestPlatformCoefficientsKeepsB60AndFabricEntries(t *testing.T) {
	sets := []*coefficient.Set{
		{
			Name: "mixed",
			Coefficients: []coefficient.Entry{
				{Name: "cuda_wildcard", Value: 1.0},
				{Name: "b60_entry", Value: 0.95, Scope: coefficient.Scope{Hardware: []string{"b60"}}},
				{Name: "fabric_entry", Value: 0.85, Scope: coefficient.Scope{Fabric: []string{"roce-200g"}}},
			},
		},
	}
	filtered := platformCoefficients(sets, hardware.Chip{Name: "b60", Platform: "xpu"})
	if len(filtered) != 1 || len(filtered[0].Coefficients) != 2 {
		t.Fatalf("got %d entries, want 2 (b60 + fabric)", len(filtered[0].Coefficients))
	}
	if filtered[0].Coefficients[0].Name != "b60_entry" || filtered[0].Coefficients[1].Name != "fabric_entry" {
		t.Fatalf("unexpected filtered entries: %+v", filtered[0].Coefficients)
	}
}

func TestXPUPreflightAndAllReduceXCCL(t *testing.T) {
	if !plan.AllReduceXCCL.Valid() {
		t.Fatal("AllReduceXCCL should be valid")
	}
	if plan.AllReduceXCCL.UsesSMs() {
		t.Fatal("AllReduceXCCL should not report UsesSMs() == true")
	}

	b60 := hardware.Chip{
		Name:               "b60",
		Provenance:         vocab.ProvenanceVendorSpec,
		Platform:           "xpu",
		BF16Peak:           98.304,
		MemoryBandwidthTBs: 0.456,
		MemoryGiB:          24,
		IntraNodeBwGBps:    32,
		HostCPU:            "x86",
	}
	if p := b60.Validate(); !p.OK() {
		t.Fatalf("valid b60 chip failed Validate: %v", p)
	}

	baseInput := func(tp int, ar plan.AllReduceBackend) Inputs {
		return Inputs{
			Chip:     &b60,
			Scenario: &scenario.Scenario{Engine: &scenario.Engine{Kind: "vllm"}},
			Deployment: &deployment.Deployment{
				Pools: []deployment.Pool{{
					Role:     deployment.RoleColocated,
					Parallel: deployment.Parallelism{TP: tp, PP: 1, DP: 1},
				}},
			},
			PoolIndex: 0,
			Model: &model.Graph{
				Global:     model.GlobalShape{WeightDType: model.DTypeBF16},
				LayerKinds: []model.LayerKind{{ID: "dense"}},
			},
			Lowered: &plan.Lowered{
				Plan: plan.PoolPlan{
					Graphs:       plan.GraphPolicy{Decode: plan.LaunchEager, Other: plan.LaunchEager},
					Collectives:  plan.CollectivePlan{AllReduce: ar},
					PageTokens:   64,
					Cache:        plan.CacheFormat{ElementBytes: 2},
					WeightFormat: "bf16",
					Batch:        plan.BatchLimits{Requests: 16, Tokens: 2048},
					MaxContext:   9216,
					InFlight:     1,
				},
			},
		}
	}

	if err := xpuPreflight(baseInput(1, plan.AllReduceUnstated)); err != nil {
		t.Fatalf("TP=1 xpuPreflight failed: %v", err)
	}
	if err := xpuPreflight(baseInput(4, plan.AllReduceXCCL)); err != nil {
		t.Fatalf("TP=4 with AllReduceXCCL failed: %v", err)
	}
	if err := xpuPreflight(baseInput(4, plan.AllReduceNCCL)); err == nil {
		t.Fatal("TP=4 with AllReduceNCCL should fail xpuPreflight")
	}
	pd := baseInput(4, plan.AllReduceXCCL)
	pd.Deployment.Pools[0].Role = deployment.RolePrefill
	if err := xpuPreflight(pd); err == nil || !strings.Contains(err.Error(), "P/D disaggregation is not supported") {
		t.Fatalf("got %v, want the P/D support refusal", err)
	}

	k := &Kernel{chip: b60}
	k.checkXPUStep(kernel.Batch{})
}
