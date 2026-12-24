package latencykernel

import (
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/resolve"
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
	scope := resolve.Scope{Hardware: "b60", Fabric: "roce-200g", RequireHardwareOrFabric: true}
	filtered, err := resolve.Load(sets, scope)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"b60_entry", "fabric_entry"}; !slices.Equal(filtered.Names(), want) {
		t.Fatalf("resolved %v, want %v", filtered.Names(), want)
	}
}

func TestXPUPreflightAndAllReduceXCCL(t *testing.T) {
	if !plan.AllReduceXCCL.Valid() {
		t.Fatal("AllReduceXCCL should be valid")
	}
	if plan.AllReduceXCCL.UsesSMs() {
		t.Fatal("AllReduceXCCL should not report UsesSMs() == true")
	}

	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := b60PricingFixture(t, d)
	in.Lowered.Plan.Collectives.AllReduce = plan.AllReduceNCCL
	if err := validateXPUPlan(in); err == nil || !strings.Contains(err.Error(), "requires the engine to state the XCCL collective backend") {
		t.Fatalf("got %v, want the XCCL backend refusal", err)
	}
}
