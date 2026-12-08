// Original to blis-sglang.

package lower

import (
	"errors"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/internal/vendorfacts"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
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
		experts      plan.KernelImpl
	}{
		{"b200", "flashinfer_trtllm", plan.RoutingFused, plan.ExpertsFlashInferTRTLLMMxInt4},
		{"h200", "auto", plan.RoutingSeparate, plan.KernelImpl{}},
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
		if low.Plan.MoE.Experts != tc.experts {
			t.Errorf("%s: the plan states experts kernel %+v, want %+v (SGLang runs CompressedTensorsMxInt4MoE under the TRT-LLM runner)", tc.chip, low.Plan.MoE.Experts, tc.experts)
		}
		if low.Plan.MoE.Routing != tc.routing || low.Plan.WeightFormat != "" {
			t.Errorf("%s: routing %q weight format %q, want %q and the checkpoint's own", tc.chip, low.Plan.MoE.Routing, low.Plan.WeightFormat, tc.routing)
		}
	}
}

// On a Blackwell part the int4 experts run SGLang's TRT-LLM MXINT4 kernel, whose ramp the registry holds as
// assumed (gemm_*_mxint4_grouped_trtllm), the plan stating the build gap as a note, so a Result names it. On a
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
// kimi-k2.6-nvfp4: bf16 globals with NVFP4 expert nodes) were read as int4 when the fact was keyed on the
// architecture, which also skipped the mixed-width refusal. They stay refused by that cause until their port
// lands, and SGLang's predicate on their own config.json says they are not int4.
func TestKimiNVFP4CheckpointsAreNotReadAsInt4(t *testing.T) {
	for _, name := range []string{"kimi-k2.5-nvfp4", "kimi-k2.6-nvfp4"} {
		k, err := vendorfacts.KimiInt4("../../../substrate/catalog/models", name)
		if err != nil || k {
			t.Fatalf("%s: SGLang's predicate on config.json says int4 %v (%v); the fixture is not an NVFP4 checkpoint", name, k, err)
		}
		f, err := ModelFactsOf(catalogGraph(t, name))
		if f.IsKimiInt4 {
			t.Errorf("%s: read as a compressed-tensors int4 checkpoint", name)
		}
		var nl *NotLowered
		if !errors.As(err, &nl) || !strings.Contains(nl.Name, "nvfp4 weight_dtype on nodes of a bf16 graph") {
			t.Errorf("%s: err %v, want the mixed-width refusal", name, err)
		}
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
