package latencykernel

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/load"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"

	"github.com/inference-sim/inference-sim/substrate/kernel/internal/price"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/resolve"
)

func fabricSet(entries ...coefficient.Entry) []*coefficient.Set {
	return []*coefficient.Set{{Kind: "CoefficientSet", Name: "t", Coefficients: entries}}
}

func efficiency(v float64, scope coefficient.Scope) coefficient.Entry {
	return coefficient.Entry{Name: fabricEfficiencyName, Value: v, Units: vocab.UnitDimensionless,
		Method: vocab.MethodMeasured, Scope: scope}
}

// The fabric correction is read only from an entry scoped to the deployment's fabric, and
// refused outside (0, 1].
func TestTheFabricEfficiencyIsTheFabricsOwn(t *testing.T) {
	roce := &hardware.Fabric{Name: "roce-200g", InterNodeBwGBps: 25}
	load := func(sets []*coefficient.Set, f *hardware.Fabric) (float64, bool, error) {
		name := ""
		if f != nil {
			name = f.Name
		}
		c, err := resolve.Load(append(sets, fabricSet(coefficient.Entry{Name: "x", Value: 1,
			Units: vocab.UnitDimensionless, Method: vocab.MethodMeasured,
			Scope: coefficient.Scope{Hardware: []string{"h100"}}})...),
			resolve.Scope{Hardware: "h100", Fabric: name})
		if err != nil {
			t.Fatal(err)
		}
		return resolveFabricEfficiency(c, f)
	}
	scoped := fabricSet(efficiency(0.8, coefficient.Scope{Fabric: []string{"roce-200g"}}))
	if e, ok, err := load(scoped, roce); err != nil || !ok || e != 0.8 {
		t.Errorf("over roce-200g: %v %v %v, want 0.8 stated", e, ok, err)
	}
	ib := &hardware.Fabric{Name: "ib-400g", InterNodeBwGBps: 50}
	if e, ok, _ := load(scoped, ib); ok || e != 1 {
		t.Errorf("over ib-400g a roce-scoped entry applied: %v %v", e, ok)
	}
	partWide := fabricSet(efficiency(0.5, coefficient.Scope{Hardware: []string{"h100"}}))
	if e, ok, _ := load(partWide, roce); ok || e != 1 {
		t.Errorf("an entry scoped by hardware alone corrected the fabric: %v %v", e, ok)
	}
	if e, ok, _ := load(nil, nil); !ok || e != 1 {
		t.Errorf("no fabric: %v %v, want 1 stated", e, ok)
	}
	for _, bad := range []float64{0, -0.1, 1.2} {
		if _, _, err := load(fabricSet(efficiency(bad, coefficient.Scope{Fabric: []string{"roce-200g"}})), roce); err == nil {
			t.Errorf("efficiency %v was accepted", bad)
		}
	}
}

// A fabric that achieves less of its line rate prices a crossing byte higher: the effective
// rate falls and the intra-to-inter ratio a collective is scaled by rises.
func TestALowerFabricEfficiencyRaisesTheCrossNodeRatio(t *testing.T) {
	nominal := resolve.Fabric{IntraNodeBwGBps: 450, InterNodeBwGBps: 50}
	derated := nominal
	derated.InterNodeEfficiency = 0.8
	if got := derated.EffectiveInterNodeBwGBps(); got != 40 {
		t.Errorf("effective rate %v, want 40", got)
	}
	if !(derated.Ratio() > nominal.Ratio()) {
		t.Errorf("ratio %v at 0.8 is not above %v at nominal", derated.Ratio(), nominal.Ratio())
	}
	if nominal.EffectiveInterNodeBwGBps() != 50 {
		t.Error("an unset efficiency changed the nominal rate")
	}
}

// The grouped NVFP4 MoE on a native-FP4 part reads its own ramp, falling back to the dense
// NVFP4 one; on Hopper NVFP4 experts are Marlin W4A16, reading their own grouped ramp and
// falling back to the MXFP4 Marlin one. A dense NVFP4 GEMM keeps the dense ramp.
func TestGroupedNVFP4ReadsItsOwnRamp(t *testing.T) {
	blackwell := hardware.Chip{Name: "b200", BF16Peak: 2250, FP8Peak: 4500, NVFP4Peak: 9000}
	hopper := hardware.Chip{Name: "h100", BF16Peak: 989.5, FP8Peak: 1979}
	nv := price.Format{DType: model.DTypeNVFP4}
	for _, c := range []struct {
		chip     hardware.Chip
		grouped  bool
		suffix   string
		fallback string
	}{
		{blackwell, true, "nvfp4_grouped", "nvfp4"},
		{blackwell, false, "nvfp4", ""},
		{hopper, true, "w4a16_nvfp4_grouped", "w4a16_mxfp4_grouped"},
		{hopper, false, "bf16", ""},
	} {
		got := formatFit(nv, c.grouped, c.chip, true, false, plan.KernelImpl{})
		if got.suffix != c.suffix || got.fallback != c.fallback {
			t.Errorf("%s grouped=%v: %s (fallback %q), want %s (fallback %q)", c.chip.Name,
				c.grouped, got.suffix, got.fallback, c.suffix, c.fallback)
		}
	}
	if got := formatFit(price.Format{DType: model.DTypeMXFP4}, true, hopper, true, false, plan.KernelImpl{}); got.suffix != "w4a16_mxfp4_grouped" {
		t.Errorf("MXFP4 grouped on Hopper moved to %s", got.suffix)
	}
}

// An entry of the efficiency's name scoped by hardware or model alone does not hide the
// fabric-scoped one, whichever comes later in the sets and whatever the model precedence.
func TestANonFabricEntryDoesNotHideTheFabricsEfficiency(t *testing.T) {
	roce := &hardware.Fabric{Name: "roce-200g", InterNodeBwGBps: 25}
	for _, c := range []struct {
		what  string
		other coefficient.Scope
	}{
		{"hardware-only after it", coefficient.Scope{Hardware: []string{"h100"}}},
		{"model-only after it", coefficient.Scope{Model: []string{"m"}}},
		{"model and hardware after it", coefficient.Scope{Hardware: []string{"h100"}, Model: []string{"m"}}},
	} {
		sets := fabricSet(efficiency(0.6, coefficient.Scope{Fabric: []string{"roce-200g"}}),
			efficiency(0.3, c.other))
		co, err := resolve.Load(sets, resolve.Scope{Hardware: "h100", Model: "m", Fabric: "roce-200g"})
		if err != nil {
			t.Fatal(err)
		}
		if e, ok, err := resolveFabricEfficiency(co, roce); err != nil || !ok || e != 0.6 {
			t.Errorf("%s: %v stated=%v err=%v, want the fabric's 0.6", c.what, e, ok, err)
		}
	}
}

// SUB-6, end to end: a pipeline-parallel scenario whose engine settings omit
// gpu_memory_utilization is refused, naming the field and saying the engine resolves it, and
// the same scenario with 0.92 stated is priced. This is the path an engine repository's
// settings reader takes when it passes an omitted value through as zero.
func TestAPipelineScenarioNeedsTheUtilizationStated(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	const body = `kind: Scenario
name: pp2
model: llama-3.1-8b-instruct
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-memory, cost-model-fabric]
engine: {kind: vllm}
cluster:
  hardware: h100
  fabric: ib-400g
  nodes: 1
  gpus_per_node: 8
---
kind: Deployment
name: pp2
pools:
  - role: colocated
    nodes: 1
    parallel: {tp: 2, pp: 2, dp: 1}
`
	build := func(util float64) error {
		r, name := openRepos(t, d, body)
		r.Rules = func(string) enginefacts.EngineRules { return inertRules{} }
		r.DraftModel, r.Lower = noDrafter, lowerTo(8192, 16, util)
		in, err := OpenInputs(name, r, 0)
		if err != nil {
			t.Fatal(err)
		}
		_, err = New(in)
		return err
	}
	err = build(0)
	if err == nil {
		t.Fatal("a pipeline scenario with gpu_memory_utilization omitted was priced")
	}
	for _, want := range []string{"gpu_memory_utilization", "SUB-6", "engine"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("refusal %q does not name %q", err, want)
		}
	}
	if err := build(0.92); err != nil {
		t.Errorf("the same scenario with gpu_memory_utilization 0.92 stated: %v", err)
	}
}
