// Original to blis-sglang.

package lower

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	blissglang "github.com/inference-sim/inference-sim/engines/sglang"
)

func catalogGraph(t *testing.T, name string) *model.Graph {
	t.Helper()
	g, err := contracts.LoadModelGraph("../../../substrate/catalog/models/" + name + "/graph.yaml")
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func dsv4Pool(t *testing.T, name, chip string) *plan.Lowered {
	t.Helper()
	l, err := Pool(PoolInput{Deployment: pool(t, 8, "mem_fraction_static: 0.82\ncontext_length: 4096\nattention_backend: dsv4\n"),
		Model: catalogGraph(t, name), Chip: chipFile(t, chip)})
	if err != nil {
		t.Fatalf("%s on %s: %v", name, chip, err)
	}
	return l
}

// SGLang serves DeepSeek-V4 and V4.1 (models/deepseek_v4.py; configs/deepseek_v41.py:38-39 reads
// DeepseekV41ForCausalLM as DeepseekV4ForCausalLM), so both lower. The experts' kernel is what
// Mxfp4MoEMethod picks by the part (layers/quantization/mxfp4.py:379-407@c4af57ff): FlashInfer's
// TRT-LLM-gen MXFP4 MoE on a Blackwell part, which the registry measures, and the CUTLASS
// mixed-input kernel on a Hopper part, which it does not, so none is named there.
func TestDeepSeekV4AndV41LowerAndNameTheirExpertsKernelByThePart(t *testing.T) {
	for _, name := range []string{"deepseek-v4-pro", "deepseek-v4.1-flash"} {
		b := dsv4Pool(t, name, "b200")
		if b.Plan.MoE.Experts != plan.ExpertsFlashInferTRTLLMMXFP4 || b.Plan.MoE.Routing != plan.RoutingSeparate {
			t.Errorf("%s on b200: experts %+v routing %q, want the TRT-LLM MXFP4 kernel with separate routing", name, b.Plan.MoE.Experts, b.Plan.MoE.Routing)
		}
		h := dsv4Pool(t, name, "h200")
		if h.Plan.MoE.Experts != (plan.KernelImpl{}) || h.Plan.MoE.Routing != plan.RoutingSeparate {
			t.Errorf("%s on h200: experts %+v routing %q, want no named kernel (no ramp is measured for the CUTLASS kernel)", name, h.Plan.MoE.Experts, h.Plan.MoE.Routing)
		}
		noted := false
		for _, n := range h.Notes {
			noted = noted || (n.Name == "moe_runner_backend" && n.Value == "flashinfer_mxfp4")
		}
		if !noted {
			t.Errorf("%s on h200: the substitution of the experts' price is not a note on the plan", name)
		}
	}
}

// A model with a sliding-window cache holds a bounded ring of pages per request, not the whole
// context: SGLang sizes a request's window slots for compute_swa_request_cap's worst case and the
// scheduler evicts the rest periodically. The numbers are worked from the pinned source by hand
// (pool_configurator.py:1068-1103, allocation_sizing.py:60-96@c4af57ff), not from the code under test:
//
//	no speculation, window 128, page 256:   128 + 128x1 + 256 + 256 = 768 tokens          -> 3 pages
//	no speculation, window 128, page 128:   128 + 128 + 128 + 128 = 512                  -> 4 pages
//	EAGLE 3 steps, 4 draft tokens, page 128: write_len = max(3, 4) = 4, reach = 2x4 + 127 = 135,
//	                                         128 + 128x4 + 128 + 135 = 903                 -> 8 pages
//	the same at page 256:                    128 + 512 + 256 + (8 + 255) = 1159            -> 5 pages
func TestWindowPagesAreTheEnginesWorstCaseRequest(t *testing.T) {
	for _, tc := range []struct{ window, page, draft, write, want int }{
		{128, 256, 1, 0, 3},
		{128, 128, 1, 0, 4},
		{128, 128, 4, 4, 8},
		{128, 256, 4, 4, 5},
	} {
		if got := blissglang.SWAPagesPerRequest(tc.window, tc.page, tc.draft, tc.write); got != tc.want {
			t.Errorf("window %d page %d draft %d write %d: %d pages, want %d", tc.window, tc.page, tc.draft, tc.write, got, tc.want)
		}
	}
}

// The plan states that hold for every ring the graph names, from the pool's own speculation.
func TestDeepSeekV4RequestHoldsItsWindowRingInPages(t *testing.T) {
	l := dsv4Pool(t, "deepseek-v4-pro", "b200")
	if len(l.Plan.Cache.WindowHolds) == 0 {
		t.Fatal("the plan states no window ring for a model with a sliding window")
	}
	for _, h := range l.Plan.Cache.WindowHolds {
		if h.Window == 128 && (h.Steady != 3 || h.Admission != 3) {
			t.Errorf("window 128 at page 256 without speculation: steady %d admission %d pages, want 3", h.Steady, h.Admission)
		}
	}
	spec, err := Pool(PoolInput{Deployment: pool(t, 8, "mem_fraction_static: 0.82\ncontext_length: 4096\nspeculative_algorithm: EAGLE\nspeculative_num_steps: 3\nspeculative_eagle_topk: 1\nspeculative_num_draft_tokens: 4\n"),
		Model: catalogGraph(t, "deepseek-v4-pro"), Chip: chipFile(t, "b200")})
	if err != nil {
		t.Fatal(err)
	}
	for _, h := range spec.Plan.Cache.WindowHolds {
		if h.Window == 128 && h.Steady != 5 {
			t.Errorf("window 128 at page 256 with 3 steps and 4 draft tokens: %d pages, want 5", h.Steady)
		}
	}
}

// A larger window and a wider verify step each hold at least as many pages.
func TestWindowPagesGrowWithWindowAndDraftTokens(t *testing.T) {
	const page = 256
	base := blissglang.SWAPagesPerRequest(128, page, 1, 0)
	if blissglang.SWAPagesPerRequest(4096, page, 1, 0) <= base {
		t.Error("a 4096-token window holds no more pages than a 128-token one")
	}
	if blissglang.SWAPagesPerRequest(128, page, 8, 8) <= base {
		t.Error("a verify step of 8 tokens holds no more pages than a plain decode step")
	}
	if blissglang.SWAPagesPerRequest(0, page, 1, 0) != 0 {
		t.Error("a cache with no window holds pages")
	}
}

// SGLang resolves a DeepSeek-V4 checkpoint with NVFP4 expert metadata to flashinfer_trtllm_routed
// (model_overrides/deepseek_v4.py:76-81@c4af57ff). A graph that stores the experts as NVFP4 is that
// checkpoint: resolution picks the routed runner, and a run that states flashinfer_mxfp4 for it names a
// different checkpoint, which is refused by name rather than priced as the other.
func TestNVFP4DeepSeekV4ResolvesToTheRoutedRunnerAndRefusesTheMXFP4One(t *testing.T) {
	res, err := Resolve(PoolInput{Deployment: pool(t, 8, "mem_fraction_static: 0.82\n"), Model: catalogGraph(t, "deepseek-v4-pro-nvfp4"), Chip: chipFile(t, "b200")})
	if err != nil {
		t.Fatal(err)
	}
	if got := res.Args.MoeRunnerBackend; got != "flashinfer_trtllm_routed" {
		t.Errorf("an NVFP4 checkpoint resolves to %q, want flashinfer_trtllm_routed", got)
	}
	mx, err := Resolve(PoolInput{Deployment: pool(t, 8, "mem_fraction_static: 0.82\n"), Model: catalogGraph(t, "deepseek-v4-pro"), Chip: chipFile(t, "b200")})
	if err != nil {
		t.Fatal(err)
	}
	if got := mx.Args.MoeRunnerBackend; got != "flashinfer_mxfp4" {
		t.Errorf("an MXFP4 checkpoint resolves to %q, want flashinfer_mxfp4", got)
	}
	// The graph's own resolution reaches a runner this lowering does not price: refused by name.
	if _, err := Lower(&res.Args, catalogGraph(t, "deepseek-v4-pro-nvfp4"), chipFile(t, "b200")); !isNotLowered(err) || !strings.Contains(err.Error(), "flashinfer_trtllm_routed") {
		t.Errorf("the routed runner: %v, want a refusal naming flashinfer_trtllm_routed", err)
	}
	// And the MXFP4 runner on the NVFP4 graph is refused, not priced as the other checkpoint.
	forced := res.Args
	forced.MoeRunnerBackend = "flashinfer_mxfp4"
	if _, err := Lower(&forced, catalogGraph(t, "deepseek-v4-pro-nvfp4"), chipFile(t, "b200")); !isNotLowered(err) {
		t.Errorf("flashinfer_mxfp4 on the NVFP4 graph: %v, want a refusal by name", err)
	}
}

// V4.1 is read as V4 by SGLang's own configuration translation, so stating the dsv4 attention
// backend (which resolution sets for the architecture anyway) changes no resolved value.
func TestStatingTheDSV4BackendChangesNothingResolved(t *testing.T) {
	for _, name := range []string{"deepseek-v4-pro", "deepseek-v4.1-flash"} {
		stated, err := Resolve(PoolInput{Deployment: pool(t, 8, "mem_fraction_static: 0.82\nattention_backend: dsv4\n"), Model: catalogGraph(t, name), Chip: chipFile(t, "b200")})
		if err != nil {
			t.Fatal(err)
		}
		unstated, err := Resolve(PoolInput{Deployment: pool(t, 8, "mem_fraction_static: 0.82\n"), Model: catalogGraph(t, name), Chip: chipFile(t, "b200")})
		if err != nil {
			t.Fatal(err)
		}
		if got, want := *stated.Args.AttentionBackend, *unstated.Args.AttentionBackend; got != "dsv4" || want != "dsv4" {
			t.Errorf("%s: attention backend stated %q unstated %q, want dsv4 for both", name, got, want)
		}
		if *stated.Args.PageSize != 256 {
			t.Errorf("%s: page size %d, want the 256 DeepSeek-V4 resolves", name, *stated.Args.PageSize)
		}
	}
}

// DeepSeek-V4.1's Engram tables are in device memory by default and sharded over the tensor-parallel
// group (layers/engram.py shard_range; EngramPlacement.GPU), unlike the host tables of vLLM's
// default. Priced as host tables read over the host link, or as whole tables on every GPU (about 190
// GiB each), the pool would not fit a GPU at all.
func TestEngramTablesSitOnTheDeviceSplitOverTheTensorParallelGroup(t *testing.T) {
	l := dsv4Pool(t, "deepseek-v4.1-flash", "b200")
	if l.Plan.Engram.Host || l.Plan.Engram.Shards != 8 {
		t.Errorf("engram placement %+v, want device-resident and split 8 ways", l.Plan.Engram)
	}
	if p := dsv4Pool(t, "deepseek-v4-pro", "b200"); p.Plan.Engram != (plan.EngramPlacement{}) {
		t.Errorf("a model with no Engram table states a placement: %+v", p.Plan.Engram)
	}
}
