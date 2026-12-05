// Original to blis-sglang.

package lower

import (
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
// scheduler evicts the rest periodically. The plan states that hold for every ring the graph names.
func TestDeepSeekV4RequestHoldsItsWindowRingInPages(t *testing.T) {
	l := dsv4Pool(t, "deepseek-v4-pro", "b200")
	if len(l.Plan.Cache.WindowHolds) == 0 {
		t.Fatal("the plan states no window ring for a model with a sliding window")
	}
	page := int(l.Plan.PageTokens)
	for _, h := range l.Plan.Cache.WindowHolds {
		want := (h.Window + blissglang.SWAEvictionInterval + 2*page + page - 1) / page
		if h.Steady != want || h.Admission != want {
			t.Errorf("window %d: steady %d admission %d pages, want %d (window + eviction interval + 2 pages of %d tokens)", h.Window, h.Steady, h.Admission, want, page)
		}
		if h.Steady*page < h.Window {
			t.Errorf("window %d: %d pages cannot hold the window", h.Window, h.Steady)
		}
	}
}

// A larger window, a wider verify step and a longer eviction lag each hold at least as many pages.
func TestWindowPagesGrowWithWindowAndDraftTokens(t *testing.T) {
	const page = 256
	base := blissglang.SWAPagesPerRequest(128, page, 1)
	if blissglang.SWAPagesPerRequest(4096, page, 1) <= base {
		t.Error("a 4096-token window holds no more pages than a 128-token one")
	}
	if blissglang.SWAPagesPerRequest(128, page, 8) <= base {
		t.Error("a verify step of 8 tokens holds no more pages than a plain decode step")
	}
	if blissglang.SWAPagesPerRequest(0, page, 1) != 0 {
		t.Error("a cache with no window holds pages")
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

// SGLang's ModelConfig runs DeepSeek-V4 and V4.1 on its compressed-KV attention path, not the MLA
// one (configs/model_config.py: the architecture is not in the MLA list, and
// uses_compressed_kv_attention sets attention_arch MHA), so resolution takes its non-MLA branches
// (the prefill CUDA-graph batch bound, the graph memory reserve, the default backend). The fact the
// lowering hands config.Resolve is the one SGLang derives, which the oracle records for every V4.1
// case, although the catalog graphs mark the layers' attention as sparse MLA.
func TestDeepSeekV4RunsSGLangsCompressedKVPathNotMLA(t *testing.T) {
	a := readAnswers(t)
	var want string
	for _, f := range a.cases {
		if f.Architecture == "DeepseekV4ForCausalLM" {
			want = f.AttentionArch
		}
	}
	if want == "" {
		t.Fatal("the oracle resolved no DeepSeek-V4 case")
	}
	for _, name := range []string{"deepseek-v4-pro", "deepseek-v4.1-flash"} {
		f, err := ModelFactsOf(catalogGraph(t, name))
		if err != nil {
			t.Fatal(err)
		}
		if f.AttentionArch != want {
			t.Errorf("%s: attention_arch %q, SGLang derives %q", name, f.AttentionArch, want)
		}
	}
}
