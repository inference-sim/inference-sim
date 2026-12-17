// Original to blis-sglang.

package lower

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// SGLang c4af57ff serves Nemotron-3-Super (NemotronHForCausalLM) in bf16 and NVFP4 on the B200 and the H200
// (the oracle's cases nemotron3super-*); BLIS refused it, first as an architecture not lowered, then by its MoE
// runner and its Mamba2 state. Each checkpoint now resolves to the runner SGLang picks (TRT-LLM on SM100,
// FlashInfer CUTLASS for bf16 and Marlin for NVFP4 on SM90) and lowers to a plan whose routed experts and
// recurrent state are priced.
func TestNemotronSuperLowersUnderTheRunnerSGLangResolves(t *testing.T) {
	for _, tc := range []struct {
		model, chip, runner string
		experts             plan.KernelImpl
		routing             plan.MoERouting
	}{
		{"nemotron-3-super-120b-a12b-bf16", "b200", "flashinfer_trtllm", plan.KernelImpl{}, plan.RoutingFused},
		{"nemotron-3-super-120b-a12b-bf16", "h200", "flashinfer_cutlass", plan.ExpertsFlashInferCutlass, plan.RoutingSeparate},
		{"nemotron-3-super-120b-a12b-nvfp4", "b200", "flashinfer_trtllm", plan.KernelImpl{}, plan.RoutingFused},
		{"nemotron-3-super-120b-a12b-nvfp4", "h200", "marlin", plan.KernelImpl{}, plan.RoutingSeparate},
	} {
		in := PoolInput{Deployment: pool(t, 8, "mem_fraction_static: 0.85\ndisable_radix_cache: true\n"),
			Model: catalogGraph(t, tc.model), Chip: chipFile(t, tc.chip)}
		res, err := Resolve(in)
		if err != nil {
			t.Fatalf("%s on %s: %v", tc.model, tc.chip, err)
		}
		if res.Args.MoeRunnerBackend != tc.runner {
			t.Errorf("%s on %s: runner %q, SGLang resolves %q", tc.model, tc.chip, res.Args.MoeRunnerBackend, tc.runner)
		}
		low, err := Pool(in)
		if err != nil {
			t.Fatalf("%s on %s: %v", tc.model, tc.chip, err)
		}
		if low.Plan.MoE.Experts != tc.experts || low.Plan.MoE.Routing != tc.routing {
			t.Errorf("%s on %s: experts %+v routing %q, want %+v %q", tc.model, tc.chip, low.Plan.MoE.Experts, low.Plan.MoE.Routing, tc.experts, tc.routing)
		}
		if low.Plan.Cache.Recurrent != plan.RecurrentLatest || low.Plan.Cache.StateElementBytes != 4 {
			t.Errorf("%s on %s: recurrent %q at %v bytes, want the latest fp32 state", tc.model, tc.chip, low.Plan.Cache.Recurrent, low.Plan.Cache.StateElementBytes)
		}
	}
}

// A Mamba2 layer's state on one rank is mamba_cache_per_req's (configs/mamba_utils.py:116-125, 194-243@c4af57ff):
// the convolution state (intermediate + 2 n_groups state_size)/tp by conv_kernel-1 in bfloat16 and the temporal
// state num_heads/tp by head_dim by state_size in fp32. For Nemotron-3-Super (128 heads of 64, 8 groups, state 128,
// kernel 4) at tp 8 that is 1280*3*2 + 16*64*128*4 = 531968 bytes a layer, over its 40 Mamba2 layers.
func TestMamba2StatePerRequestIsSGLangsShape(t *testing.T) {
	g := catalogGraph(t, "nemotron-3-super-120b-a12b-bf16")
	layers := 0
	kinds := map[string]bool{}
	for _, lk := range g.LayerKinds {
		for _, n := range lk.Nodes {
			if n.Op == model.OpRecurrentUpdate {
				kinds[lk.ID] = true
			}
		}
	}
	for _, id := range g.Stack.Expand() {
		if kinds[id] {
			layers++
		}
	}
	got, err := StatePerRequestBytes(g, 8, nil)
	if err != nil {
		t.Fatal(err)
	}
	if want := int64(layers) * (1280*3*2 + 16*64*128*4); layers != 40 || got != want {
		t.Errorf("%d Mamba2 layers, %d bytes a request at tp 8, want 40 layers and %d", layers, got, want)
	}
	bf16 := "bfloat16"
	if half, err := StatePerRequestBytes(g, 8, &bf16); err != nil || half != int64(layers)*(1280*3*2+16*64*128*2) {
		t.Errorf("--mamba-ssm-dtype bfloat16: %d bytes, err %v", half, err)
	}
	// 8 groups do not divide over 16 ranks: SGLang replicates them to 16 (extra_groups_for_head_shards,
	// mamba_utils.py:29-38), so the convolution is (8192 + 2*16*128)/16 channels.
	if wide, err := StatePerRequestBytes(g, 16, nil); err != nil || wide != int64(layers)*((8192+2*16*128)/16*3*2+8*64*128*4) {
		t.Errorf("tp 16: %d bytes, err %v", wide, err)
	}
	// 128 heads do not divide over 256 ranks: refused by name.
	if _, err := StatePerRequestBytes(g, 256, nil); !isNotLowered(err) {
		t.Errorf("tp 256: err %v, want a named refusal", err)
	}
}

// --quantization modelopt_mixed on the Nemotron-3-Super NVFP4 checkpoint (a ModelOpt MIXED_PRECISION block over
// FP8 and NVFP4 nodes, its graph bf16 at the top level) is the checkpoint's own method: SGLang keeps it
// (_verify_quantization, configs/model_config.py:2371-2394@c4af57ff) and serves the weights as stored, so it lowers
// as the unstated run does. On a checkpoint that states another method SGLang raises its ValueError; on one that
// states none (bf16) the method would quantize at load, which stays refused by name.
func TestStatedModeloptMixedIsTheCheckpointsOwnMethod(t *testing.T) {
	block := "mem_fraction_static: 0.85\ndisable_radix_cache: true\n"
	nvfp4 := catalogGraph(t, "nemotron-3-super-120b-a12b-nvfp4")
	in := func(g *model.Graph, extra string) PoolInput {
		return PoolInput{Deployment: pool(t, 8, block+extra), Model: g, Chip: chipFile(t, "b200")}
	}
	want, err := Pool(in(nvfp4, ""))
	if err != nil {
		t.Fatal(err)
	}
	for _, q := range []string{"modelopt_mixed", "modelopt_fp4"} {
		got, err := Pool(in(nvfp4, "quantization: "+q+"\n"))
		if err != nil {
			t.Fatalf("quantization %s: %v", q, err)
		}
		if got.Plan.WeightFormat != want.Plan.WeightFormat || got.Plan.MoE != want.Plan.MoE {
			t.Errorf("quantization %s: format %q MoE %+v, unstated %q %+v", q, got.Plan.WeightFormat, got.Plan.MoE, want.Plan.WeightFormat, want.Plan.MoE)
		}
	}
	if _, err := Resolve(in(catalogGraph(t, "deepseek-r1-0528"), "quantization: modelopt_mixed\n")); err == nil ||
		!strings.Contains(err.Error(), "does not match the quantization method specified in the `quantization` argument (modelopt_mixed)") {
		t.Errorf("modelopt_mixed on an fp8 checkpoint: err %v, want SGLang's ValueError", err)
	}
	if _, err := Pool(in(catalogGraph(t, "nemotron-3-super-120b-a12b-bf16"), "quantization: modelopt_mixed\n")); !isNotLowered(err) {
		t.Errorf("modelopt_mixed on a bf16 checkpoint: err %v, want a named refusal", err)
	}
}
