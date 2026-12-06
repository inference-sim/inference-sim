// Original to blis-sglang.

package lower

import (
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/internal/vendorfacts"

	"github.com/inference-sim/inference-sim/engines/sglang/config"
	"github.com/inference-sim/inference-sim/engines/sglang/internal/testgz"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// SGLang serves Kimi K2.5 (KimiK25ForConditionalGeneration): a DeepSeek-V3 text model with
// compressed-tensors int4 routed experts. It lowered as "architecture not lowered" before. Resolution is
// the oracle's (config TestResolveAgainstSGLang, cases kimik25-*): on a Blackwell part the TRT-LLM runner
// takes the int4 experts (_deepseek_moe_quant_resolution, is_kimi_k2_k25_thinking_int4) with the
// DeepSeek-V3 router fused into it; on a Hopper part the runner stays auto and the experts run Marlin
// W4A16 behind SGLang's own top-k.
func TestKimiK25LowersWithInt4Experts(t *testing.T) {
	for _, tc := range []struct {
		chip, runner string
		routing      plan.MoERouting
	}{
		{"b200", "flashinfer_trtllm", plan.RoutingFused},
		{"h200", "auto", plan.RoutingSeparate},
	} {
		d := pool(t, 8, "context_length: 32768\nmem_fraction_static: 0.85\n")
		in := PoolInput{Deployment: d, Model: catalogGraph(t, "kimi-k2.5"), Chip: chipFile(t, tc.chip)}
		res, err := Resolve(in)
		if err != nil {
			t.Fatalf("%s: %v", tc.chip, err)
		}
		// Resolution names the quantization on SM100 only (_deepseek_moe_quant_resolution); the loader reads
		// the checkpoint's on a Hopper part.
		if res.Args.MoeRunnerBackend != tc.runner || (tc.chip == "b200") != (res.Args.Quantization != nil) {
			t.Errorf("%s: runner %q quantization %v", tc.chip, res.Args.MoeRunnerBackend, res.Args.Quantization)
		}
		low, err := Pool(in)
		if err != nil {
			t.Fatalf("%s: %v", tc.chip, err)
		}
		if low.Plan.MoE.Routing != tc.routing || low.Plan.WeightFormat != "" {
			t.Errorf("%s: routing %q weight format %q, want %q and the checkpoint's own", tc.chip, low.Plan.MoE.Routing, low.Plan.WeightFormat, tc.routing)
		}
	}
}

// On a Blackwell part the int4 experts run SGLang's TRT-LLM MXINT4 kernel, which the registry does not measure: the
// plan states the substitution (the Marlin W4A16 grouped ramp prices them) as a note, so a Result names it. On a
// Hopper part the experts are Marlin's own and no substitution is stated.
func TestKimiK25NamesTheMxint4PriceSubstitutionOnBlackwellOnly(t *testing.T) {
	has := func(chip string) bool {
		d := pool(t, 8, "context_length: 32768\nmem_fraction_static: 0.85\n")
		low, err := Pool(PoolInput{Deployment: d, Model: catalogGraph(t, "kimi-k2.5"), Chip: chipFile(t, chip)})
		if err != nil {
			t.Fatal(err)
		}
		for _, n := range low.Notes {
			if n.Name == "int4_experts_ramp" {
				return true
			}
		}
		return false
	}
	if !has("b200") || has("h200") {
		t.Errorf("substitution noted on b200: %v, on h200: %v; want true, false", has("b200"), has("h200"))
	}
}

// The int4 fact is the checkpoint's, not the class's: the ModelOpt NVFP4 checkpoints of the same class (kimi-k2.5-nvfp4,
// kimi-k2.6-nvfp4: bf16 globals with NVFP4 expert nodes) are not int4 by SGLang's predicate on their own config.json.
// They are read as what their quantization_config states, ModelOpt with an FP4 algorithm (modelopt_fp4).
func TestKimiNVFP4CheckpointsAreNotReadAsInt4(t *testing.T) {
	for _, name := range []string{"kimi-k2.5-nvfp4", "kimi-k2.6-nvfp4"} {
		k, err := vendorfacts.KimiInt4("../../../substrate/catalog/models", name)
		if err != nil || k {
			t.Fatalf("%s: SGLang's predicate on config.json says int4 %v (%v); the fixture is not an NVFP4 checkpoint", name, k, err)
		}
		f, err := ModelFactsOf(catalogGraph(t, name))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if f.IsKimiInt4 || f.QuantMethod == nil || *f.QuantMethod != "modelopt_fp4" {
			t.Errorf("%s: int4 %v, quant method %v; want not int4 and modelopt_fp4", name, f.IsKimiInt4, f.QuantMethod)
		}
	}
}

// The facts the lowering reads from the Kimi K2.5 NVFP4 graph are the facts SGLang's ModelConfig derives from the
// checkpoint (the oracle's model_facts, case kimik25nvfp4-gb300-tp4). The text model's own type (text_config.model_type,
// deepseek_v3 in this checkpoint, kimi_k2 in the int4 one) is not a graph fact: its one reader, model_boundary_reduction,
// gives the same answer for both, so it is left out of the comparison.
func TestKimiK25NVFP4FactsAreTheOracles(t *testing.T) {
	want := oracleFactsOfCase(t, "kimik25nvfp4-gb300-tp4")
	got, err := ModelFactsOf(catalogGraph(t, "kimi-k2.5-nvfp4"))
	if err != nil {
		t.Fatal(err)
	}
	got.TextModelType, want.TextModelType = "", ""
	got.MixedPrecisionMoEQuantAlgos, want.MixedPrecisionMoEQuantAlgos = nil, nil
	if !reflect.DeepEqual(got, want) {
		t.Errorf("facts %+v\nSGLang derives %+v", got, want)
	}
}

// A ModelOpt graph that stores fp8 nodes beside its nvfp4 ones is another ModelOpt algorithm (MIXED_PRECISION or FP8),
// not modelopt_fp4: it is not read as one.
func TestAModelOptGraphWithFP8NodesIsNotReadAsNVFP4(t *testing.T) {
	g := catalogGraph(t, "kimi-k2.5-nvfp4")
	g.LayerKinds[0].Nodes[1].WeightDType = model.DTypeFP8
	f, err := ModelFactsOf(g)
	if err == nil && f.QuantMethod != nil && *f.QuantMethod == "modelopt_fp4" {
		t.Errorf("a modelopt graph with fp8 nodes read as modelopt_fp4")
	}
}

// An int4 checkpoint whose groups are not 32 wide is not the layout SGLang's Kimi resolution and kernels take: it is
// refused by that cause, not lowered as Kimi K2.5.
func TestInt4OfAnotherGroupIsRefused(t *testing.T) {
	g := catalogGraph(t, "kimi-k2.5")
	g.Global.WeightScale.Elements = 128
	_, err := ModelFactsOf(g)
	var nl *NotLowered
	if !errors.As(err, &nl) || !strings.Contains(nl.Name, "int4 weights other than") {
		t.Errorf("group 128: err %v, want the int4-layout refusal", err)
	}
}

// The vision tower's depth and width SGLang reads (adjust_mem_fraction_for_vlm) come from the graph's tower, which the
// deriver builds from the checkpoint's vision_config, not from a table: a tower of another depth or width is read as such.
func TestKimiK25VisionFactsComeFromTheGraphsTower(t *testing.T) {
	g := catalogGraph(t, "kimi-k2.5")
	f, err := ModelFactsOf(g)
	if err != nil {
		t.Fatal(err)
	}
	if *f.VisionNumHiddenLayers != 27 || *f.VisionHiddenSize != 1152 {
		t.Errorf("catalog tower: %d layers, width %d; the vendor config states 27 and 1152", *f.VisionNumHiddenLayers, *f.VisionHiddenSize)
	}
	tw := &g.Encoder.Towers[0]
	tw.Stack.Repeat = 20
	for i := range tw.Embedding {
		if tw.Embedding[i].Role == "patch_embed" {
			tw.Embedding[i].N = 1024
		}
	}
	if f, err = ModelFactsOf(g); err != nil {
		t.Fatal(err)
	}
	if *f.VisionNumHiddenLayers != 20 || *f.VisionHiddenSize != 1024 {
		t.Errorf("a 20-layer 1024-wide tower read as %d layers, width %d", *f.VisionNumHiddenLayers, *f.VisionHiddenSize)
	}
	g.Encoder = nil
	if _, err := ModelFactsOf(g); !isNotLowered(err) {
		t.Errorf("a graph with no tower: err %v, want a refusal (the tower's dimensions are read from it)", err)
	}
}

// Under moe_runner_backend auto on a Blackwell part (the TRT-LLM runner not resolved, e.g. a stated triton or an
// all-to-all-free deployment that keeps auto), SGLang runs the int4 experts on its Triton WNA16 kernel
// (use_blackwell_triton), not on Marlin: the plan names that kernel and notes that its price is the Marlin ramp's.
// On a Hopper part auto stays Marlin, the measured kernel, with no note.
func TestKimiK25AutoRunnerOnBlackwellIsTriton(t *testing.T) {
	g := catalogGraph(t, "kimi-k2.5")
	for _, tc := range []struct {
		chip, runner string
		want         plan.KernelImpl
		noted        bool
	}{
		{"b200", "auto", plan.KernelImpl{Library: "triton", Variant: "fused_moe_kernel_gptq_awq"}, true},
		{"b200", "triton", plan.KernelImpl{Library: "triton", Variant: "fused_moe_kernel_gptq_awq"}, true},
		{"h200", "triton", plan.KernelImpl{Library: "triton", Variant: "fused_moe_kernel_gptq_awq"}, true},
		{"h200", "auto", plan.KernelImpl{}, false},
	} {
		a := r1Args(t)
		a.MoeRunnerBackend = tc.runner
		noted := false
		k, routing, err := expertsKernel(&a, g, chipFile(t, tc.chip), func(name, _, _ string) { noted = noted || name == "int4_experts_ramp" })
		if err != nil || k != tc.want || routing != plan.RoutingSeparate || noted != tc.noted {
			t.Errorf("%s %s: kernel %+v routing %q noted %v err %v; want %+v, separate, noted %v", tc.chip, tc.runner, k, routing, noted, err, tc.want, tc.noted)
		}
	}
}

// SGLang holds Kimi K2.5's vision tower; the SGLang plan states no encoder run, so the tower's weights are not held.
// The plan names that substitution, so every Result states it; a text-only graph carries no such note.
func TestKimiK25NamesTheTowerItDoesNotHold(t *testing.T) {
	noted := func(graph string) bool {
		low, err := Pool(PoolInput{Deployment: pool(t, 8, "context_length: 32768\nmem_fraction_static: 0.85\n"), Model: catalogGraph(t, graph), Chip: chipFile(t, "h200")})
		if err != nil {
			t.Fatalf("%s: %v", graph, err)
		}
		if low.Encoder != nil {
			t.Fatalf("%s: the plan states an encoder run; this test reads the substitution of a plan without one", graph)
		}
		for _, n := range low.Notes {
			if n.Name == "vision_tower" && n.Value == "not_resident" {
				return true
			}
		}
		return false
	}
	if !noted("kimi-k2.5") || noted("deepseek-r1-0528") {
		t.Errorf("vision_tower note: kimi-k2.5 %v, deepseek-r1-0528 %v; want true, false", noted("kimi-k2.5"), noted("deepseek-r1-0528"))
	}
}

// oracleFactsOfCase is the model_facts the oracle recorded for one named ServerArgs case.
func oracleFactsOfCase(t *testing.T, name string) config.ModelFacts {
	t.Helper()
	b, err := testgz.ReadFile("../config/testdata/serverargs.json")
	if err != nil {
		t.Fatal(err)
	}
	var d struct {
		Cases []struct {
			Name       string            `json:"name"`
			ModelFacts config.ModelFacts `json:"model_facts"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(b, &d); err != nil {
		t.Fatal(err)
	}
	for _, c := range d.Cases {
		if c.Name == name {
			return c.ModelFacts
		}
	}
	t.Fatalf("the oracle recorded no case %s", name)
	return config.ModelFacts{}
}

// On GB300 (SM103) the Kimi K2.5 NVFP4 experts run SGLang's TRT-LLM NVFP4 fused MoE, which the registry does not
// measure on any part: the plan names the substitution with the part it applies to, so every Result states that
// the GB300's own dense NVFP4 linear ramp prices them and that its bias is measured on the B200 and B300 only.
func TestKimiK25NVFP4OnGB300NamesTheExpertRampSubstitutionForThatPart(t *testing.T) {
	var c hardware.Chip
	readYAML(t, "../../../substrate/catalog/hardware/gb300.yaml", &c)
	c.Name = "gb300"
	low, err := Pool(PoolInput{Deployment: pool(t, 4, "context_length: 32768\nmem_fraction_static: 0.8\n"),
		Model: catalogGraph(t, "kimi-k2.5-nvfp4"), Chip: &c})
	if err != nil {
		t.Fatal(err)
	}
	n := noteNamed(low, "nvfp4_experts_ramp")
	if n == nil || !strings.Contains(n.Reason, "gb300's own dense NVFP4 linear ramp") ||
		!strings.Contains(n.Reason, "the only parts it is measured on") || strings.Contains(n.Reason, "for the B200 or B300,") {
		t.Errorf("the expert-ramp substitution does not name the part it prices: %+v", n)
	}
}
