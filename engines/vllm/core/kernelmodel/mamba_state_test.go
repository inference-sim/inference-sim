// Original to blis-vllm.

package kernelmodel

import (
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
)

// kda is the Kimi-K3 catalog graph's KDA node, mamba2 the Nemotron-3-Ultra graph's and gdn the
// Qwen3.5-397B graph's (blis-catalog models/*/graph.yaml).
var (
	kda    = model.Node{Op: model.OpRecurrentUpdate, RecurrentKind: model.RecurrentKDA, NumHeads: 96, StateSize: 128, ConvKernel: 4, StateDType: model.DTypeFP32}
	mamba2 = model.Node{Op: model.OpRecurrentUpdate, RecurrentKind: model.RecurrentMamba2, NumHeads: 256, StateSize: 128,
		NumGroups: 8, ConvKernel: 4, IntermediateSize: 16384, StateDType: model.DTypeFP32}
	gdn = model.Node{Op: model.OpRecurrentUpdate, RecurrentKind: model.RecurrentGDN, NumHeads: 64, StateSize: 128, ConvKernel: 4,
		IntermediateSize: 12288, StateDType: model.DTypeFP32}
	mla = model.Node{Op: model.OpAttention, AttentionKind: model.AttentionMLA, NumQHeads: 96, NumKVHeads: 1, HeadDim: 576}
	gqa = model.Node{Op: model.OpAttention, AttentionKind: model.AttentionGQA, NumQHeads: 64, NumKVHeads: 2, HeadDim: 128}
)

// hybridGraph is a model of a recurrent layer and, when attn is not nil, an attention layer.
func hybridGraph(rec model.Node, attn *model.Node) *model.Graph {
	g := &model.Graph{
		Global:     model.GlobalShape{WeightDType: model.DTypeBF16, ContextWindow: 131072},
		LayerKinds: []model.LayerKind{{ID: "rec", Nodes: []model.Node{rec}}},
		Stack:      model.Stack{Pattern: []string{"rec"}, Repeat: 3},
	}
	if attn != nil {
		g.LayerKinds = append(g.LayerKinds, model.LayerKind{ID: "attn", Nodes: []model.Node{*attn}})
		g.Stack = model.Stack{Pattern: []string{"rec", "rec", "rec", "attn"}, Repeat: 2}
	}
	return g
}

func mustPlan(t *testing.T, g *model.Graph, e engineconfig.Engine, tp int) *mambaPlan {
	t.Helper()
	p, err := planMamba(g, e, mambaEnv{tp: tp, dcp: 1, pcp: 1, capability: 9, maxModelLen: 131072})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// The per-rank state bytes are the sum over the state tensors of their elements times their dtype,
// from vLLM's shape calculators (vllm/model_executor/layers/mamba/mamba_utils.py:166-337@3b3ffc97). Each case is worked by hand.
//
//	Kimi-K3, tp 8: conv (3 x 96 x 128 / 8 = 4608) x 3 = 13824 bf16 (27648 B), ssm 12 x 128 x 128 = 196608 fp32 (786432 B).
//	Nemotron-3-Ultra, tp 8: conv (16384 + 2 x 8 x 128) / 8 = 2304, x 3 = 6912 bf16 (13824 B), ssm 32 x 64 x 128 = 262144 fp32.
//	Qwen3.5-397B, tp 8: conv 12288 / 8 = 1536, x 3 = 4608 bf16 (9216 B), ssm 8 x 128 x 128 = 131072 fp32 (524288 B).
func TestRecurrentStateBytesAreTheCalculators(t *testing.T) {
	for _, c := range []struct {
		name string
		rec  model.Node
		e    engineconfig.Engine
		tp   int
		want int
	}{
		{"kimi-k3 tp8", kda, engineconfig.Engine{}, 8, 27648 + 786432},
		{"nemotron-3-ultra tp8", mamba2, engineconfig.Engine{}, 8, 13824 + 1048576},
		{"qwen3.5 tp8", gdn, engineconfig.Engine{}, 8, 9216 + 524288},
		// tp 1: the whole conv (36864 x 3 bf16) and the whole state (96 x 128 x 128 fp32).
		{"kimi-k3 tp1", kda, engineconfig.Engine{}, 1, 36864*3*2 + 96*128*128*4},
		// n_groups 1 at tp 4 is extended to 4 groups, one for each head shard
		// (extra_groups_for_head_shards): conv (16384 + 2 x 4 x 128) / 4 = 4352, x 3 bf16; ssm 64 x 64 x 128 fp32.
		{"mamba2 tp4 groups not divisible", withGroups(mamba2, 1), engineconfig.Engine{}, 4, 4352*3*2 + 64*64*128*4},
		// Speculative tokens widen the conv window: 3 + 3 = 6 rather than 3.
		{"nemotron tp8 3 spec tokens", mamba2, engineconfig.Engine{Speculative: &engineconfig.Speculative{Method: "mtp", NumSpecTokens: 3}}, 8,
			2304*6*2 + 1048576},
		// mamba_cache_dtype float32 widens the conv state; mamba_ssm_cache_dtype bfloat16 narrows KDA's.
		{"kimi-k3 conv fp32 ssm bf16", kda, engineconfig.Engine{MambaCacheDType: "float32", MambaSSMCacheDType: "bfloat16"}, 8,
			4608*3*4 + 196608*2},
		// A stated dtype equal to the resolved auto changes nothing.
		{"nemotron stated ssm fp32", mamba2, engineconfig.Engine{MambaSSMCacheDType: "float32"}, 8, 13824 + 1048576},
	} {
		p := mustPlan(t, hybridGraph(c.rec, nil), c.e, c.tp)
		if got := p.run.StateBytes; got != c.want {
			t.Errorf("%s: state bytes %d, want %d", c.name, got, c.want)
		}
	}
}

func withGroups(n model.Node, groups int) model.Node { n.NumGroups = groups; return n }

// The rest of the spec: with prefix caching every recurrent layer takes one prefill checkpoint
// block at the alignment it exports (get_cache_checkpoint_alignment at 3b3ffc97): Mamba-2 1, KDA 16
// on the FlashKDA prefill backend (which "auto" takes on compute capability 9, 10 and 12 for a
// bfloat16 model with a 128-wide head) and 64 on Triton, GDN 64 (on FlashInfer, SM90 here, kept to
// the prefix-cache grid, the 64-token block); the speculative blocks are the draft length.
func TestMambaSpecFieldsAsLayersBuildThem(t *testing.T) {
	spec := &engineconfig.Speculative{Method: "mtp", NumSpecTokens: 2}
	for _, c := range []struct {
		name      string
		rec       model.Node
		capab     int
		weights   model.DType
		ckpt, aln int
		spec      int
	}{
		{"mamba2", mamba2, 9, model.DTypeBF16, 1, 1, 2},
		{"kda on hopper", kda, 9, model.DTypeBF16, 1, 16, 2},
		{"kda on blackwell", kda, 10, model.DTypeBF16, 1, 16, 2},
		{"kda on ampere", kda, 8, model.DTypeBF16, 1, 64, 2},
		{"kda in fp16", kda, 9, model.DTypeFP16, 1, 64, 2},
		{"gdn on hopper", gdn, 9, model.DTypeBF16, 1, 64, 2},
		{"gdn on ampere", gdn, 8, model.DTypeBF16, 1, 64, 2},
	} {
		g := hybridGraph(c.rec, nil)
		g.Global.WeightDType = c.weights
		p, err := planMamba(g, engineconfig.Engine{Speculative: spec}, mambaEnv{tp: 8, dcp: 1, pcp: 1, capability: c.capab, maxModelLen: 4096})
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		r := p.run
		if r.Spec != "mamba" || r.Count != 1 || r.MambaCacheMode != "align" || r.NumSpeculativeBlocks != c.spec ||
			r.NumPrefillCheckpointBlocks != c.ckpt || r.PrefillCheckpointAlignment != c.aln {
			t.Errorf("%s: %+v, want a mamba run in align mode with %d speculative blocks and checkpoint %d at %d",
				c.name, r, c.spec, c.ckpt, c.aln)
		}
		if got := len(p.assumptions) > 0; got != (c.aln == 16) {
			t.Errorf("%s: assumptions %v", c.name, p.assumptions)
		}
	}
}

// With prefix caching on a recurrent layer's state is cached in align mode; with it off the mode is
// "none" and a state covers max_model_len tokens. The engine's block size is then the aligned one in
// align mode only. A stated mamba_cache_mode is refused: the release has none (vllm-project/vllm#63830).
func TestMambaCacheModeAsTheHookRunsIt(t *testing.T) {
	off, on := false, true
	g := hybridGraph(mamba2, &gqa)
	if _, err := planMamba(g, engineconfig.Engine{BlockSize: 16, MambaCacheMode: "align"}, mambaEnv{tp: 8, dcp: 1, pcp: 1, capability: 9}); err == nil || !strings.Contains(err.Error(), "mamba_cache_mode") {
		t.Errorf("a stated mamba_cache_mode: %v, want it refused by name", err)
	}
	for _, c := range []struct {
		name       string
		e          engineconfig.Engine
		mode       string
		mambaBlock int
	}{
		{"default", engineconfig.Engine{BlockSize: 16}, "align", 2080},
		{"prefix caching on", engineconfig.Engine{BlockSize: 16, EnablePrefixCaching: &on}, "align", 2080},
		{"prefix caching off", engineconfig.Engine{BlockSize: 16, EnablePrefixCaching: &off}, "none", 131072},
	} {
		p := mustPlan(t, g, c.e, 8)
		if p.run.MambaCacheMode != c.mode || p.run.BlockSize != c.mambaBlock || p.blockSize != 2080 {
			t.Errorf("%s: mode %q, mamba block %d, engine block %d; want %q, %d, 2080",
				c.name, p.run.MambaCacheMode, p.run.BlockSize, p.blockSize, c.mode, c.mambaBlock)
		}
	}
	// None mode with a window the engine fits to memory has no block size to state.
	_, err := planMamba(g, engineconfig.Engine{BlockSize: 16, EnablePrefixCaching: &off}, mambaEnv{tp: 8, dcp: 1, pcp: 1, capability: 9})
	if err == nil || !strings.Contains(err.Error(), "mamba_cache_mode none") {
		t.Errorf("none mode with no window: %v, want it refused by name", err)
	}
}

// The engine's block size is the aligned one for a hybrid model, from the attention page of the
// model's layers (Platform._align_hybrid_block_size): Kimi-K3's MLA layers are 1152 bytes a token at
// the model's dtype and 576 at fp8; Nemotron-3-Ultra's GQA layer on a rank is 2 x 1 x 128 x 2 = 512 bytes
// at bf16 and 256 at fp8. A Mamba page that is the attention page needs no padding, so the run states none.
func TestHybridEngineBlockSizeIsAligned(t *testing.T) {
	for _, c := range []struct {
		name          string
		rec           model.Node
		attn          model.Node
		e             engineconfig.Engine
		block, padded int
	}{
		{"kimi-k3 bf16, block unstated", kda, mla, engineconfig.Engine{}, 768, 884736},
		{"kimi-k3 bf16, block stated 16", kda, mla, engineconfig.Engine{BlockSize: 16}, 768, 884736},
		{"kimi-k3 fp8", kda, mla, engineconfig.Engine{CacheDType: "fp8"}, 1536, 884736},
		{"nemotron bf16, block stated 16", mamba2, gqa, engineconfig.Engine{BlockSize: 16}, 2080, 1064960},
		{"nemotron fp8", mamba2, gqa, engineconfig.Engine{BlockSize: 16, CacheDType: "fp8_e4m3"}, 4160, 4160 * 256},
		{"nemotron stated block above the aligned", mamba2, gqa, engineconfig.Engine{BlockSize: 4096}, 4096, 4096 * 512},
	} {
		attn := c.attn
		p := mustPlan(t, hybridGraph(c.rec, &attn), c.e, 8)
		if p.blockSize != c.block || p.run.PageSizePadded != c.padded || p.run.BlockSize != c.block {
			t.Errorf("%s: engine block %d, mamba block %d, padded %d; want %d, %d, %d", c.name,
				p.blockSize, p.run.BlockSize, p.run.PageSizePadded, c.block, c.block, c.padded)
		}
	}
}

// A model with no attention layer has no attention backend, so the platform aligns nothing
// (update_block_size_for_backend returns before it chooses a size, interface.py:810-812@3b3ffc97):
// the block size is the stated one or CacheConfig.DEFAULT_BLOCK_SIZE, 64 at the pin
// (cache.py:185@3b3ffc97, 732e49d442), the page is not padded, and with prefix caching the state
// block is it.
func TestAttentionFreeModelKeepsItsBlockSize(t *testing.T) {
	p := mustPlan(t, hybridGraph(mamba2, nil), engineconfig.Engine{}, 8)
	if p.blockSize != 64 || p.run.BlockSize != 64 || p.run.PageSizePadded != 0 {
		t.Errorf("block %d, mamba block %d, padded %d; want 64, 64, 0", p.blockSize, p.run.BlockSize, p.run.PageSizePadded)
	}
	p = mustPlan(t, hybridGraph(mamba2, nil), engineconfig.Engine{BlockSize: 64}, 8)
	if p.blockSize != 64 || p.run.BlockSize != 64 {
		t.Errorf("stated 64: block %d, mamba block %d", p.blockSize, p.run.BlockSize)
	}
}

// What the graph or the engine block cannot state, or the pinned vLLM does not accept, is refused by
// name, and the text is stable.
func TestRecurrentLayersRefuseWhatTheyDoNotMap(t *testing.T) {
	noDType := mamba2
	noDType.StateDType = ""
	noConv := gdn
	noConv.ConvKernel = 0
	noInter := gdn
	noInter.IntermediateSize = 0
	otherGeometry := mamba2
	otherGeometry.NumHeads = 128
	swa := gqa
	swa.AttentionKind = model.AttentionSparseMLA
	wider := gqa
	wider.HeadDim = 512
	cached := gqa
	cached.Caches = []model.Cache{{Kind: model.CacheState}}
	mixed := hybridGraph(mamba2, &gqa)
	mixed.LayerKinds = append(mixed.LayerKinds, model.LayerKind{ID: "rec2", Nodes: []model.Node{otherGeometry}})
	mixed.Stack.Pattern = append(mixed.Stack.Pattern, "rec2")
	drafted := hybridGraph(mamba2, &gqa)
	drafted.Speculator = &model.Speculator{Method: "mtp", NumSpec: 1, Stack: model.Stack{Pattern: []string{"rec"}, Repeat: 1}}
	off := false

	for _, c := range []struct {
		name string
		g    *model.Graph
		e    engineconfig.Engine
		tp   int
		dcp  int
		want string
	}{
		{"mamba_cache_mode all", hybridGraph(kda, &mla), engineconfig.Engine{MambaCacheMode: "all"}, 8, 1, `mamba_cache_mode "all"`},
		{"state_dtype missing", hybridGraph(noDType, &gqa), engineconfig.Engine{BlockSize: 16}, 8, 1, "states no state_dtype"},
		{"conv_kernel missing", hybridGraph(noConv, nil), engineconfig.Engine{}, 8, 1, "states no conv_kernel"},
		{"intermediate_size missing", hybridGraph(noInter, nil), engineconfig.Engine{}, 8, 1, "states no intermediate_size"},
		{"kda ssm dtype fp16", hybridGraph(kda, &mla), engineconfig.Engine{MambaSSMCacheDType: "float16"}, 8, 1, "KDA recurrent state supports only"},
		{"unknown conv dtype", hybridGraph(kda, &mla), engineconfig.Engine{MambaCacheDType: "fp8"}, 8, 1, `mamba_cache_dtype "fp8"`},
		{"heads not divisible", hybridGraph(kda, &mla), engineconfig.Engine{}, 7, 1, "not divisible by tensor_parallel_size 7"},
		{"context parallel", hybridGraph(kda, &mla), engineconfig.Engine{}, 8, 2, "decode_context_parallel_size 2"},
		{"two geometries", mixed, engineconfig.Engine{BlockSize: 16}, 8, 1, "another geometry"},
		{"recurrent drafter", drafted, engineconfig.Engine{BlockSize: 16, Speculative: &engineconfig.Speculative{Method: "mtp", NumSpecTokens: 1}}, 8, 1,
			"drafter layer kind rec holds a recurrent layer"},
		{"sparse attention beside", hybridGraph(mamba2, &swa), engineconfig.Engine{BlockSize: 16}, 8, 1, "sparse_mla attention beside recurrent layers"},
		{"attention caches", hybridGraph(mamba2, &cached), engineconfig.Engine{BlockSize: 16}, 8, 1, "stating caches"},
		{"head size 512, block stated", hybridGraph(mamba2, &wider), engineconfig.Engine{BlockSize: 16}, 8, 1, "attention head size 512"},
		{"head size 512, block unstated", hybridGraph(mamba2, &wider), engineconfig.Engine{}, 8, 1, "inference-sim/issues/2425"},
		{"packed cache dtype", hybridGraph(mamba2, &gqa), engineconfig.Engine{BlockSize: 16, CacheDType: "nvfp4"}, 8, 1, `cache_dtype "nvfp4"`},
		{"mla block off the multiple", hybridGraph(kda, &mla), engineconfig.Engine{BlockSize: 200}, 8, 1, "block_size 200 beside MLA"},
		{"none mode, no window", hybridGraph(kda, &mla), engineconfig.Engine{EnablePrefixCaching: &off}, 8, 1, "mamba_cache_mode none"},
	} {
		env := mambaEnv{tp: c.tp, dcp: c.dcp, pcp: 1, capability: 9}
		if c.name != "none mode, no window" {
			env.maxModelLen = 4096
		}
		_, err := planMamba(c.g, c.e, env)
		if err == nil || !strings.HasPrefix(err.Error(), "recurrent layers: ") || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want a recurrent-layers refusal containing %q", c.name, err, c.want)
		}
	}
}

// A 256-wide attention head beside recurrent layers is sized like a 128-wide one. At the modelled vLLM
// no FlashAttention version chooses a kernel block for it: get_supported_kernel_block_sizes is
// MultipleOf(16) (flash_attn.py:472-479@3b3ffc97), as FlashInfer's and Triton's smallest are
// (flashinfer.py:678-700@3b3ffc97, triton_attn.py:345-346@3b3ffc97), so whichever backend the install selects the
// smallest kernel block is 16 and the platform keeps CacheConfig.DEFAULT_BLOCK_SIZE for an unstated
// block_size, 64 at the pin, so the hybrid alignment starts from 64 (#2678; it took 16 before).
// Laws, for every head size up to 256 and both stated and unstated block: the kernel block is 16, the
// aligned block is a multiple of it, its attention page holds the Mamba page, and no smaller multiple
// of the block the alignment starts from does.
func TestWideHeadBesideRecurrentLayersIsSizedByTheAlignment(t *testing.T) {
	for _, c := range []struct {
		name  string
		rec   model.Node
		head  int
		e     engineconfig.Engine
		tp    int
		block int // 0 when only the laws are checked
	}{
		// The block is also a multiple of the 64-token GDN checkpoint alignment under prefix caching
		// (interface.py:1180-1187@3b3ffc97): 576, not the 528 the page alone needs.
		{"gdn head 256 stated 16", gdn, 256, engineconfig.Engine{BlockSize: 16}, 8, 576},
		{"gdn head 256 unstated", gdn, 256, engineconfig.Engine{}, 8, 576},
		{"gdn head 256 fp8", gdn, 256, engineconfig.Engine{BlockSize: 16, CacheDType: "fp8_e4m3"}, 8, 1088},
		{"gdn head 256 stated above", gdn, 256, engineconfig.Engine{BlockSize: 1024}, 8, 1024},
		{"mamba2 head 256", mamba2, 256, engineconfig.Engine{BlockSize: 16}, 8, 0},
		{"gdn head 192", gdn, 192, engineconfig.Engine{}, 4, 0},
		{"gdn head 128", gdn, 128, engineconfig.Engine{}, 8, 0},
	} {
		attn := gqa
		attn.HeadDim = c.head
		g := hybridGraph(c.rec, &attn)
		facts, err := attentionOf(g, c.e, c.tp)
		if err != nil || facts.kernelErr != nil || facts.kernelMin != 16 {
			t.Fatalf("%s: facts %+v, error %v; want the 16-token kernel block and no refusal", c.name, facts, err)
		}
		p := mustPlan(t, g, c.e, c.tp)
		state := int64(p.run.StateBytes)
		bs := int64(p.blockSize)
		if p.blockSize%16 != 0 || bs*facts.page1Token < state {
			t.Errorf("%s: block %d, attention page %d B a token: not a multiple of 16 or its page does not hold the %d B Mamba page",
				c.name, p.blockSize, facts.page1Token, state)
		}
		start := int64(max(c.e.BlockSize, 16))
		if c.e.BlockSize <= 0 {
			start = int64(vllm.DefaultBlockSize())
		}
		start = lcm64(start, checkpointOf(c.rec)) // prefix caching is on: the block keeps to the checkpoint alignment
		if bs%start != 0 || bs > start && (bs-start)*facts.page1Token >= state {
			t.Errorf("%s: block %d is not the smallest multiple of the starting block %d whose page holds the %d B Mamba page", c.name, p.blockSize, start, state)
		}
		if c.block != 0 && p.blockSize != c.block {
			t.Errorf("%s: block %d, want %d", c.name, p.blockSize, c.block)
		}
	}
}

// A graph with no recurrent layer has no plan.
func TestAGraphWithoutRecurrentLayersHasNoPlan(t *testing.T) {
	g := &model.Graph{LayerKinds: []model.LayerKind{{ID: "attn", Nodes: []model.Node{gqa}}}, Stack: model.Stack{Pattern: []string{"attn"}, Repeat: 2}}
	if p, err := planMamba(g, engineconfig.Engine{}, mambaEnv{tp: 1}); p != nil || err != nil {
		t.Errorf("plan %v, %v for a graph without recurrent layers", p, err)
	}
}

// ownScenario writes the catalog scenario fixture with its engine settings edited, and opens it.
func ownScenario(t *testing.T, fixture string, edit func(string) string) *Model {
	t.Helper()
	src, err := os.ReadFile(filepath.Join(ownRoot(), "kerneltests", "testdata", fixture))
	if err != nil {
		t.Fatal(err)
	}
	r := repos()
	r.Scenarios = t.TempDir()
	if err := os.WriteFile(filepath.Join(r.Scenarios, "s.yaml"), []byte(edit(string(src))), 0o644); err != nil {
		t.Fatal(err)
	}
	m, err := Open("s.yaml", r)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// dropLines removes the lines that contain any of the markers.
func dropLines(s string, markers ...string) string {
	var out []string
	for _, l := range strings.Split(s, "\n") {
		keep := true
		for _, m := range markers {
			keep = keep && !strings.Contains(l, m)
		}
		if keep {
			out = append(out, l)
		}
	}
	return strings.Join(out, "\n")
}

// Kimi-K3 on H200 at tp 8, every engine setting at its default (prefix caching on, so the mode is
// align; cache dtype auto, so bf16): 24 MLA layers, and 69 KDA layers in runs of three, then the
// first KDA layer's two dense and sparse ones before the first MLA layer. Its state is 814080 bytes a
// rank, its block the 768 tokens whose MLA page (768 x 1152 = 884736 bytes) holds it, and the KDA
// layers checkpoint a prefill at block 16 (FlashKDA on compute capability 9).
func TestKimiK3KVLayersAreVLLMs(t *testing.T) {
	m := ownScenario(t, "kimi-k3-h100-nospec.yaml", func(s string) string {
		s = strings.Replace(s, "hardware: h100", "hardware: h200", 1)
		return dropLines(s, "kv_cache_dtype:", "mamba_cache_mode:", "block_size:", "cudagraph_mode")
	})
	runs, err := m.KVLayers()
	if err != nil {
		t.Fatal(err)
	}
	want := KVLayerRun{Spec: "mamba", StateBytes: 814080, BlockSize: 768, PageSizePadded: 884736, MambaCacheMode: "align",
		NumPrefillCheckpointBlocks: 1, PrefillCheckpointAlignment: 16}
	mamba, mlaLayers := 0, 0
	for _, r := range runs {
		switch r.Spec {
		case "mamba":
			mamba += r.Count
			w := want
			w.Count = r.Count
			if r != w {
				t.Errorf("mamba run %+v, want %+v", r, w)
			}
		case "mla":
			// Beside recurrent layers a model is a hybrid, and an MLA layer's page is one latent a
			// token (MLAAttentionSpec), not keys and values.
			mlaLayers += r.Count
			if r.NumKVHeads != 1 || r.HeadSize != 576 || r.TokensPerState != 1 {
				t.Errorf("attention run %+v, want one latent of 576", r)
			}
		default:
			t.Errorf("run of spec %q", r.Spec)
		}
	}
	if mamba != 69 || mlaLayers != 24 {
		t.Errorf("%d mamba and %d attention layers, want 69 and 24", mamba, mlaLayers)
	}
	if runs[0].Spec != "mamba" || runs[0].Count != 3 || runs[1].Spec != "mla" || runs[1].Count != 1 {
		t.Errorf("first runs %+v %+v, want three KDA layers then one MLA layer", runs[0], runs[1])
	}
	e, err := m.Engine()
	if err != nil || e.BlockSize != 768 {
		t.Errorf("engine block size %d (%v), want the aligned 768", e.BlockSize, err)
	}
	if got := m.EngineSources()["block_size"]; !strings.Contains(got, "_align_hybrid_block_size") {
		t.Errorf("block_size source %q does not name the alignment", got)
	}
	named := false
	for _, a := range m.EngineAssumptions() {
		named = named || strings.Contains(a, "gate_lower_bound")
	}
	if !named {
		t.Errorf("assumptions %v do not name the KDA gate bound", m.EngineAssumptions())
	}
}

// Nemotron-3-Ultra on H200 at tp 8: its Mamba-2 layers' state is 1062400 bytes a rank (13824 conv bf16 + 1048576
// ssm fp32), and a block size of 16 stated by the deployment aligns to the 2080 tokens whose GQA page
// (2 x 1 x 128 x 2 = 512 bytes a token) holds it. An unstated one starts the alignment from
// CacheConfig.DEFAULT_BLOCK_SIZE, 64 at the pin (Platform.update_block_size_for_backend phase 1 keeps it,
// and _align_hybrid_block_size takes max(smallest kernel block, block_size), interface.py:1159-1165@3b3ffc97),
// so it aligns to the next multiple of 64, 2112 tokens (#2678).
func TestNemotronUltraKVLayersAreVLLMs(t *testing.T) {
	for _, stated := range []bool{true, false} {
		m := ownScenario(t, "nemotron3-ultra-h100-agg.yaml", func(s string) string {
			s = strings.Replace(s, "hardware: h100", "hardware: h200", 1)
			s = dropLines(s, "kv_cache_dtype:", "mamba_cache_mode:", "speculative_config", "cudagraph_mode")
			if !stated {
				s = dropLines(s, "block_size:")
			}
			return s
		})
		runs, err := m.KVLayers()
		if err != nil {
			t.Fatalf("block_size stated %t: %v", stated, err)
		}
		wantBlock, wantPadded := 2080, 1064960
		if !stated {
			wantBlock, wantPadded = 2112, 1081344
		}
		mamba, attn := 0, 0
		for _, r := range runs {
			switch r.Spec {
			case "mamba":
				mamba += r.Count
				w := KVLayerRun{Count: r.Count, Spec: "mamba", StateBytes: 1062400, BlockSize: wantBlock, PageSizePadded: wantPadded,
					MambaCacheMode: "align", NumPrefillCheckpointBlocks: 1, PrefillCheckpointAlignment: 1}
				if r != w {
					t.Errorf("block_size stated %t: mamba run %+v, want %+v", stated, r, w)
				}
			case "full":
				attn += r.Count
				if r.NumKVHeads != 1 || r.HeadSize != 128 {
					t.Errorf("attention run %+v, want one head of 128", r)
				}
			default:
				t.Errorf("run of spec %q", r.Spec)
			}
		}
		if mamba == 0 || attn == 0 {
			t.Errorf("block_size stated %t: %d mamba and %d attention layers", stated, mamba, attn)
		}
		if e, err := m.Engine(); err != nil || e.BlockSize != wantBlock {
			t.Errorf("block_size stated %t: engine block size %d (%v), want %d", stated, e.BlockSize, err, wantBlock)
		}
	}
}

// Settings vLLM reads that change a recurrent layer's spec and that the engine block cannot state
// are refused where the block is read, naming the key; so is mamba_cache_mode, whatever its value,
// which the release no longer has (vllm-project/vllm#63830).
func TestUnmatchedRecurrentSettingsStayRefusals(t *testing.T) {
	const fixture = "nemotron3-ultra-h100-agg.yaml"
	src, err := os.ReadFile(filepath.Join(ownRoot(), "kerneltests", "testdata", fixture))
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"use_replayssm", "use_kda_recoverssm", "enable_mamba_shared_prefix_checkpoint", "additional_config"} {
		r := repos()
		r.Scenarios = t.TempDir()
		body := strings.Replace(string(src), "      block_size: 16\n", "      block_size: 16\n      "+key+": true\n", 1)
		if err := os.WriteFile(filepath.Join(r.Scenarios, "s.yaml"), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := Open("s.yaml", r); err == nil || !strings.Contains(err.Error(), key) {
			t.Errorf("%s stated: %v, want the engine block refused naming it", key, err)
		}
	}
	// The scenario is refused when it is opened: the lowering refuses a stated mode before any
	// layer is read.
	for _, mode := range []string{"none", "align", "all"} {
		r := repos()
		r.Scenarios = t.TempDir()
		body := strings.Replace(string(src), "      block_size: 16\n", "      block_size: 16\n      mamba_cache_mode: "+mode+"\n", 1)
		if err := os.WriteFile(filepath.Join(r.Scenarios, "s.yaml"), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := Open("s.yaml", r); err == nil || !strings.Contains(err.Error(), "mamba_cache_mode \""+mode+"\"") ||
			!strings.Contains(err.Error(), "has no mamba_cache_mode") {
			t.Errorf("mamba_cache_mode %s: %v, want the refusal naming it", mode, err)
		}
	}
}

// A recurrent drafter beside a full-attention target is refused by name, not skipped: the target has
// no recurrent layer, so planMamba never runs, and the drafter mapping reads attention nodes only.
func TestRecurrentDrafterBesideAnAttentionOnlyTargetIsRefused(t *testing.T) {
	g := &model.Graph{
		LayerKinds: []model.LayerKind{{ID: "attn", Nodes: []model.Node{gqa}}, {ID: "rec", Nodes: []model.Node{mamba2}}},
		Stack:      model.Stack{Pattern: []string{"attn"}, Repeat: 2},
		Speculator: &model.Speculator{Method: "mtp", NumSpec: 1, Stack: model.Stack{Pattern: []string{"rec"}, Repeat: 1}},
	}
	on := engineconfig.Engine{Speculative: &engineconfig.Speculative{Method: "mtp", NumSpecTokens: 1}}
	runs, err := kvLayersOf(g, deployment.Pool{}, on, deepseekServing{})
	if err == nil || !strings.Contains(err.Error(), "drafter layer kind rec holds a recurrent layer") {
		t.Errorf("enabled recurrent drafter: runs %v, err %v; want a refusal naming the drafter layer", runs, err)
	}
	// A speculator the engine does not enable runs no drafter layers, so nothing is refused.
	if _, err := kvLayersOf(g, deployment.Pool{}, engineconfig.Engine{}, deepseekServing{}); err != nil {
		t.Errorf("speculation off: %v", err)
	}
}

// The hybrid alignment sizes the attention page only for cache dtypes whose page no CUDA
// backend's customize_spec changes (vLLM 43c7ceb404 applies it to the MLA page,
// vllm/platforms/interface.py:1020-1045@3b3ffc97). MLACommonBackend changes the page only for
// the per-token-head modes (mla_attention.py:1999-2012@3b3ffc97), so those, and every packed format,
// stay refused beside recurrent layers; the dtypes that are sized keep their width.
func TestHybridPageDTypesAreTheOnesCustomizeSpecLeaves(t *testing.T) {
	g := &model.Graph{Global: model.GlobalShape{WeightDType: model.DTypeBF16}}
	for d, want := range map[string]int64{"": 2, "auto": 2, "bfloat16": 2, "float16": 2, "fp8": 1, "fp8_e4m3": 1, "fp8_e5m2": 1} {
		if got, err := attentionElemBytes(d, g); err != nil || got != want {
			t.Errorf("%q: %d B (%v), want %d", d, got, err, want)
		}
	}
	for _, d := range []string{"fp8_per_token_head", "int8_per_token_head", "int4_per_token_head", "nvfp4", "nvfp4_ds_mla",
		"fp8_ds_mla", "mxfp4_mla", "turboquant_4bit", "ultraquant_4bit"} {
		if _, err := attentionElemBytes(d, g); err == nil {
			t.Errorf("%q beside recurrent layers was sized; its page is the backend's customize_spec's", d)
		}
	}
}

// checkpointOf is the checkpoint alignment the hybrid block is a multiple of for a layer of rec's
// kind on CUDA with prefix caching (prefillCheckpointAlignment).
func checkpointOf(rec model.Node) int64 {
	a, _ := prefillCheckpointAlignment(rec, "", 9)
	return int64(a)
}

// A GDN layer on FlashInfer (SM90, 128-wide heads) keeps its checkpoint offsets on the prefix-cache
// grid, the mamba_block_size, and on Triton (SM80) at 64 (get_mamba_prefill_checkpoint_grid,
// abstract.py:162-192@3b3ffc97); a stated prefix_match_unit makes the grid lcm(unit, 64).
func TestGDNCheckpointsKeepToTheGridOnFlashInfer(t *testing.T) {
	attn := gqa
	attn.HeadDim = 256
	g := hybridGraph(gdn, &attn)
	for _, c := range []struct {
		name  string
		capab int
		e     engineconfig.Engine
		want  int
	}{
		{"flashinfer", 9, engineconfig.Engine{BlockSize: 16}, 576},
		{"triton", 8, engineconfig.Engine{BlockSize: 16}, 64},
		{"flashinfer with a prefix_match_unit", 9, engineconfig.Engine{BlockSize: 16, PrefixMatchUnit: 96}, 192},
	} {
		p, err := planMamba(g, c.e, mambaEnv{tp: 8, dcp: 1, pcp: 1, capability: c.capab, maxModelLen: 131072})
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if p.blockSize != 576 || p.run.PrefillCheckpointAlignment != c.want {
			t.Errorf("%s: block %d, checkpoint alignment %d; want 576, %d", c.name, p.blockSize, p.run.PrefillCheckpointAlignment, c.want)
		}
	}
	off := false
	if p, err := planMamba(g, engineconfig.Engine{BlockSize: 16, EnablePrefixCaching: &off},
		mambaEnv{tp: 8, dcp: 1, pcp: 1, capability: 9, maxModelLen: 131072}); err != nil || p.run.NumPrefillCheckpointBlocks != 0 || p.blockSize != 528 {
		t.Errorf("without prefix caching: %+v, %v; want no checkpoint block and the 528-token block the page alone needs", p, err)
	}
}

// The FlashKDA assumption names what the other backend does: at the pin Triton KDA exports a
// prefill checkpoint at FLA_CHUNK_SIZE, 64, and FlashKDA at 16 (_KDA_PREFILL_CHECKPOINT_ALIGNMENT,
// vllm/model_executor/layers/mamba/kda_checkpoint.py:24-29@3b3ffc97). The text states the values
// prefillCheckpointAlignment gives, and never that Triton takes no checkpoint block.
func TestKDAAssumptionStatesTheTritonCheckpointAlignment(t *testing.T) {
	triton, _ := prefillCheckpointAlignment(kda, "triton", 8)
	flash, _ := prefillCheckpointAlignment(kda, "flashkda", 9)
	if triton != 64 || flash != 16 {
		t.Fatalf("triton %d, flashkda %d; want 64 and 16", triton, flash)
	}
	if strings.Contains(kdaGateLowerBoundAssumption, "no prefill checkpoint") ||
		!strings.Contains(kdaGateLowerBoundAssumption, "64") || !strings.Contains(kdaGateLowerBoundAssumption, "16") {
		t.Errorf("assumption %q does not state Triton's 64 and FlashKDA's 16", kdaGateLowerBoundAssumption)
	}
}
