// Original to blis-vllm.

package lowering

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	vllmrules "github.com/inference-sim/inference-sim/engines/vllm/core/rulepack"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	blisschemas "github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// vLLM parses a stated backend name as AttentionBackendEnum[value.upper()], "auto" (any case) being
// automatic selection (vllm/config/attention.py:306-318@3b3ffc97); an unknown name raises the enum
// metaclass's message (registry.py:18-31), and TORCH_SDPA is refused for a decoder (attention.py:257-264).
func TestAStatedAttentionBackendIsParsedAsVLLMParsesIt(t *testing.T) {
	for _, c := range []struct {
		stated, want, err string
	}{
		{"", "", ""},
		{"auto", "", ""},
		{"AUTO", "", ""},
		{"flashinfer", "FLASHINFER", ""},
		{"FLASH_ATTN", "FLASH_ATTN", ""},
		{"BOGUS", "", "Unknown attention backend: 'BOGUS'. Valid options are: FLASH_ATTN, FLASH_ATTN_DIFFKV,"},
		{"torch_sdpa", "", "TORCH_SDPA is only supported for multi-modal encoder attention"},
	} {
		got, err := parseAttentionBackend(c.stated)
		if got != c.want || (c.err == "") != (err == nil) || (err != nil && !strings.HasPrefix(err.Error(), c.err)) {
			t.Errorf("parse %q = %q, %v; want %q, %q", c.stated, got, err, c.want, c.err)
		}
	}
}

// The draft model's backend, by method (dspark/utils.py:15-32@3b3ffc97, dflash/utils.py:24-33@3b3ffc97,
// SpeculativeConfig.apply_draft_overrides speculative.py:1940-1951@3b3ffc97).
func TestTheDraftModelsBackendIsVLLMsByMethod(t *testing.T) {
	for _, c := range []struct {
		method, draft, target string
		v4                    bool
		want                  string
	}{
		{"dspark", "FLASH_ATTN", "FLASHINFER", false, "FLASH_ATTN"},
		{"dspark", "", "FLASHINFER", false, ""},
		{"dspark", "", "FLASHINFER", true, "FLASHINFER"},
		{"dflash", "", "FLASHINFER", false, ""},
		{"dflash", "TRITON_ATTN", "FLASHINFER", false, "TRITON_ATTN"},
		{"eagle3", "", "FLASHINFER", false, "FLASHINFER"},
		{"mtp", "", "FLASH_ATTN", false, "FLASH_ATTN"},
		{"mtp", "TRITON_ATTN", "FLASH_ATTN", false, "TRITON_ATTN"},
	} {
		if got := draftAttentionBackend(c.method, c.draft, c.target, c.v4); got != c.want {
			t.Errorf("%s draft %q target %q v4 %t: %q, want %q", c.method, c.draft, c.target, c.v4, got, c.want)
		}
	}
}

// tryLowerEngine lowers the deployment with an engine block stating engine (YAML flow keys), so the
// lowering sees what the deployment states, as well as the settings s.
func tryLowerEngine(t *testing.T, at where, engine string, s vllmsettings.Settings, graph ...*model.Graph) (*plan.Lowered, error) {
	t.Helper()
	chip, err := data.Chip(at.chip)
	if err != nil {
		t.Fatal(err)
	}
	perNode := ""
	if chip.GPUsPerNode == 0 {
		perNode = "  gpus_per_node: 8\n"
	}
	body := fmt.Sprintf("kind: Scenario\nname: l\nmodel: %s\ncoefficients: [cost-model-primitives]\n"+
		"engine: {kind: vllm}\ncluster:\n  hardware: %s\n  fabric: ib-400g\n  nodes: 1\n%s---\n"+
		"kind: Deployment\nname: d\npools:\n  - role: colocated\n    nodes: 1\n    parallel: {%s}\n    engine: {%s}\n",
		at.model, at.chip, perNode, at.parallel, engine)
	path := filepath.Join(t.TempDir(), "s.yaml")
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	sc, dep, err := blisschemas.LoadBundle(path)
	if err != nil {
		t.Fatal(err)
	}
	g, err := data.Model(at.model)
	if err != nil {
		t.Fatal(err)
	}
	if len(graph) > 0 && graph[0] != nil {
		g = graph[0]
	}
	return Lower(Input{Scenario: sc, Deployment: dep, Model: g, Draft: draftOf(graph), Chip: chip,
		Rules: vllmrules.Lookup(rulesVersion), Settings: s})
}

// A stated backend is built for each layer where vLLM's own selection accepts it, and refused with
// vLLM's own message where it does not (CudaPlatform.get_attn_backend_cls, platforms/cuda.py:462-491@3b3ffc97,
// as attention_backends.json.gz records it). A backend that is vLLM's automatic choice for every layer is
// priced as before; one that is not is priced from the automatic choice's pairs and says so, and then needs
// a stated block size. A backend this build does not model, or a sparse layer, is refused by name.
func TestAStatedAttentionBackendIsVLLMsSelection(t *testing.T) {
	gb200 := where{"ergo", "gb200-nvl72", "tp: 4, pp: 1, dp: 1, enable_expert_parallel: true"}
	h200 := where{"llama-3.1-70b-instruct", "h200", "tp: 4, pp: 1, dp: 1"}
	l40s := where{"llama-3.1-70b-instruct", "l40s", "tp: 4, pp: 1, dp: 1"}
	mla := where{"deepseek-v3", "h200", "tp: 8, pp: 1, dp: 1"}
	block := "block_size: 64"
	fp8 := vllmsettings.Settings{CacheDType: "fp8", BlockSize: 64}
	for _, c := range []struct {
		name     string
		at       where
		engine   string
		s        vllmsettings.Settings
		runs     string // the attention_backend note's value, "" when refused
		pricedAs bool   // whether the attention_backend_priced_as note is recorded
		refusal  string // a substring of the refusal
	}{
		{"FLASHINFER on SM100 is the automatic choice", gb200, block,
			vllmsettings.Settings{AttentionBackend: "FLASHINFER", BlockSize: 64},
			"target swa_dense: FLASHINFER", false, ""},
		{"FLASH_ATTN on SM100 runs, priced as FlashInfer", gb200, block,
			vllmsettings.Settings{AttentionBackend: "FLASH_ATTN", BlockSize: 64},
			"target swa_dense: FLASH_ATTN", true, ""},
		{"FLASH_ATTN on SM100 with no stated block size", gb200, "",
			vllmsettings.Settings{AttentionBackend: "FLASH_ATTN", BlockSize: 64},
			"", false, "block_size is not stated"},
		{"FLASH_ATTN on SM90 is the automatic choice", h200, block,
			vllmsettings.Settings{AttentionBackend: "flash_attn", BlockSize: 64},
			"target dense: FLASH_ATTN", false, ""},
		{"TRITON_ATTN on SM90 runs, priced as FlashAttention", h200, block,
			vllmsettings.Settings{AttentionBackend: "TRITON_ATTN", BlockSize: 64},
			"target dense: TRITON_ATTN", true, ""},
		{"FLASH_ATTN with an fp8 cache on SM89 is refused as vLLM refuses it", l40s, block,
			vllmsettings.Settings{AttentionBackend: "FLASH_ATTN", CacheDType: "fp8", BlockSize: 64},
			"", false, "Selected backend AttentionBackendEnum.FLASH_ATTN is not valid for this configuration. Reason: ['kv_cache_dtype not supported'"},
		{"FLASHINFER for a latent layer is refused as vLLM refuses it", mla, block,
			vllmsettings.Settings{AttentionBackend: "FLASHINFER", BlockSize: 64},
			"", false, "Selected backend AttentionBackendEnum.FLASHINFER is not valid for this configuration. Reason: ['head_size not supported', 'MLA not supported']"},
		{"FLASHINFER at a block size it has no kernel for", h200, "block_size: 8",
			vllmsettings.Settings{AttentionBackend: "FLASHINFER", BlockSize: 8},
			"", false, "is not in the table"},
		{"an unmodelled backend", gb200, block, vllmsettings.Settings{AttentionBackend: "CUTLASS_MLA", BlockSize: 64},
			"", false, "attention_backend CUTLASS_MLA is not modelled"},
		{"FLASHINFER with fp8 on SM100", gb200, block,
			vllmsettings.Settings{AttentionBackend: "FLASHINFER", CacheDType: "fp8", BlockSize: 64,
				KVCacheDTypeSkipLayers: []string{"sliding_window"}},
			"target swa_dense: FLASHINFER", false, ""},
		{"no backend stated changes nothing", gb200, block, fp8, "", false, ""},
	} {
		l, err := tryLowerEngine(t, c.at, c.engine, c.s)
		if c.refusal != "" {
			if err == nil || !strings.Contains(err.Error(), c.refusal) {
				t.Errorf("%s: %v, want a refusal containing %q", c.name, err, c.refusal)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		v, ok := noted(l, "attention_backend")
		if c.runs == "" {
			if ok {
				t.Errorf("%s: attention_backend noted %q with no backend stated", c.name, v)
			}
		} else if !strings.Contains(v, c.runs) {
			t.Errorf("%s: attention_backend noted %q, want it to contain %q", c.name, v, c.runs)
		}
		if _, ok := noted(l, "attention_backend_priced_as"); ok != c.pricedAs {
			t.Errorf("%s: attention_backend_priced_as noted %t, want %t", c.name, ok, c.pricedAs)
		}
	}
}

// The Ergo GB200 recipe states --attention-backend FLASHINFER for the target and FLASH_ATTN for the
// DSpark drafter (recipes/models/Amazon-FMR/Ergo.yaml@3b3ffc97). vLLM builds the target's sliding-window
// and global layers with FlashInfer and the drafter's with FlashAttention (FA4 on SM100); the draft
// layers' backend is its own and is not the target's. Left unstated, the DSpark drafter's backend is
// vLLM's automatic choice, not the target's (dspark/utils.py:15-32@3b3ffc97), so nothing is noted for it.
func TestErgoRecipeBackendsPerLayerKind(t *testing.T) {
	gb200 := where{"ergo", "gb200-nvl72", "tp: 4, pp: 1, dp: 1, enable_expert_parallel: true"}
	target, err := data.Model("ergo")
	if err != nil {
		t.Fatal(err)
	}
	draft, err := data.Model("ergo-dspark")
	if err != nil {
		t.Fatal(err)
	}
	base := vllmsettings.Settings{CacheDType: "fp8", KVCacheDTypeSkipLayers: []string{"sliding_window"}, BlockSize: 64,
		AttentionBackend: "FLASHINFER"}
	recipe := base
	recipe.Speculative = &vllmsettings.Speculative{Method: "dspark", NumSpecTokens: 8, DraftModel: "ergo-dspark",
		AttentionBackend: "FLASH_ATTN"}
	l, err := tryLowerEngine(t, gb200, "block_size: 64", recipe, target, draft)
	if err != nil {
		t.Fatal(err)
	}
	v, _ := noted(l, "attention_backend")
	for _, want := range []string{"target swa_dense: FLASHINFER", "target full_moe: FLASHINFER", "drafter dspark_layer: FLASH_ATTN"} {
		if !strings.Contains(v, want) {
			t.Errorf("attention_backend noted %q, want %q", v, want)
		}
	}
	if strings.Contains(v, "target full_moe: FLASH_ATTN") || strings.Contains(v, "drafter dspark_layer: FLASHINFER") {
		t.Errorf("attention_backend noted %q: the drafter's backend leaked to the target or back", v)
	}
	if p, ok := noted(l, "attention_backend_priced_as"); !ok || !strings.Contains(p, "drafter dspark_layer layers run FLASH_ATTN") {
		t.Errorf("attention_backend_priced_as %q, %t: the drafter's FLASH_ATTN is not the automatic FLASHINFER, so it is priced as it", p, ok)
	}
	unstated := base
	unstated.Speculative = &vllmsettings.Speculative{Method: "dspark", NumSpecTokens: 8, DraftModel: "ergo-dspark"}
	l, err = tryLowerEngine(t, gb200, "block_size: 64", unstated, target, draft)
	if err != nil {
		t.Fatal(err)
	}
	if v, _ := noted(l, "attention_backend"); strings.Contains(v, "drafter") {
		t.Errorf("attention_backend noted %q: a DSpark drafter with no backend of its own selects automatically", v)
	}
}

// A layer a stated attention_backend builds with another backend runs no FlashInfer trtllm-gen prefill,
// so its prefill kernel is not stated.
func TestAStatedNonFlashInferBackendStatesNoTRTLLMPrefill(t *testing.T) {
	gb200 := where{"ergo", "gb200-nvl72", "tp: 4, pp: 1, dp: 1, enable_expert_parallel: true"}
	on := true
	for _, c := range []struct {
		backend string
		want    bool
	}{{"FLASHINFER", true}, {"FLASH_ATTN", false}} {
		l, err := tryLowerEngine(t, gb200, "block_size: 64", vllmsettings.Settings{BlockSize: 64, UseTRTLLMAttention: &on,
			AttentionBackend: c.backend})
		if err != nil {
			t.Fatal(err)
		}
		got := false
		for _, ll := range l.Plan.Layers {
			got = got || ll.KernelImpl.Variant == trtllmPrefillKernel
		}
		if got != c.want {
			t.Errorf("%s: a trtllm-gen prefill kernel stated %t, want %t", c.backend, got, c.want)
		}
	}
}

// DeepSeek-V4.1's _select_dsv4_attn_cls (vllm/models/deepseek_v41/nvidia/model.py:226-307@3b3ffc97), by its
// branches: SM80 takes no backend, PCP takes only FlashMLA sparse, an unstated backend is the Hopper class on
// SM90 and mega attention on SM100 where it serves the layout, the generic FlashInfer sparse names are refused,
// LoRA turns a stated mega attention into FlashMLA, and an unrelated name falls through to the default.
func TestDeepSeekV41AttentionClassIsVLLMs(t *testing.T) {
	for _, c := range []struct {
		backend      string
		family, pcp  int
		lora, mega   bool
		want, refuse string
	}{
		{"", 8, 1, false, false, v41AmpereAttention, ""},
		{"FLASHMLA_SPARSE_DSV41", 8, 1, false, false, "", "takes no attention backend choice"},
		{"FLASHMLA_SPARSE_DSV41", 10, 2, false, true, v4FlashMLA, ""},
		{"", 10, 2, false, true, v4FlashMLA, ""},
		{"FLASHINFER_MLA_SPARSE_DSV41", 10, 2, false, true, "", "DeepSeek-V4.1 PCP requires FlashMLA sparse attention."},
		{"", 9, 1, false, false, v41HopperAttention, ""},
		{"FLASHMLA_SPARSE", 9, 1, false, false, v4FlashMLA, ""},
		{"FLASHINFER_MLA_SPARSE", 10, 1, false, true, "", "is not a DeepSeek V4.1 attention backend"},
		{"FLASHINFER_MLA_SPARSE_DSV41", 12, 1, false, false, v4FlashInferSM120, ""},
		{"FLASHINFER_MLA_SPARSE_DSV41", 10, 1, false, true, v4FlashInferMLA, ""},
		{"FLASHMLA_MEGA_ATTN_DSV41", 10, 1, true, false, v4FlashMLA, ""},
		{"FLASHMLA_MEGA_ATTN_DSV41", 10, 1, false, false, v4MegaAttn, ""},
		{"", 10, 1, false, true, v4MegaAttn, ""},
		{"", 10, 1, false, false, v4FlashMLA, ""},
		{"FLASH_ATTN", 10, 1, false, true, v4MegaAttn, ""},
		{"", 12, 1, false, false, v4FlashInferSM120, ""},
	} {
		got, err := v41AttentionClass(c.backend, c.family, c.pcp, c.lora, c.mega)
		if got != c.want || (c.refuse == "") != (err == nil) || (err != nil && !strings.Contains(err.Error(), c.refuse)) {
			t.Errorf("%+v: %q, %v", c, got, err)
		}
	}
}

// A stated backend for a sparse-MLA layer: DeepSeek-V4.1's own class selection, and for GLM-5's DSA layers
// vLLM's generic selector as attention_backends.json.gz records it. A stated backend equal to the choice the
// lowering resolves (sparseMLABackend, or the V4.1 class it prices) is exact; another is priced as that choice
// and named.
func TestAStatedSparseBackendIsVLLMsSelection(t *testing.T) {
	v41 := where{"deepseek-v4.1-flash", "b200", "tp: 4, pp: 1, dp: 1"}
	v41pcp := where{"deepseek-v4.1-flash", "b200", "tp: 4, pp: 1, dp: 1, pcp: 2"}
	glm := where{"glm-5", "h200", "tp: 8, pp: 1, dp: 1"}
	for _, c := range []struct {
		name     string
		at       where
		backend  string
		runs     string
		pricedAs bool
		refusal  string
	}{
		{"V4.1 PCP FLASHMLA_SPARSE_DSV41 is the PCP choice", v41pcp, "FLASHMLA_SPARSE_DSV41", v4FlashMLA, false, ""},
		{"V4.1 SM100 FLASHMLA_SPARSE_DSV41 is not mega attention", v41, "FLASHMLA_SPARSE_DSV41", v4FlashMLA, true, ""},
		{"V4.1 mega attention stated is the default", v41, "FLASHMLA_MEGA_ATTN_DSV41", v4MegaAttn, false, ""},
		{"V4.1 generic FlashInfer sparse", v41, "FLASHINFER_MLA_SPARSE", "", false, "is not a DeepSeek V4.1 attention backend"},
		{"GLM-5 SM90 FlashAttention sparse is the default", glm, "FLASH_ATTN_MLA_SPARSE", "FLASH_ATTN_MLA_SPARSE", false, ""},
		{"GLM-5 SM90 FlashMLA sparse runs, priced as FlashAttention", glm, "FLASHMLA_SPARSE", "FLASHMLA_SPARSE", true, ""},
		{"GLM-5 SM90 a dense backend is refused as vLLM refuses it", glm, "FLASHINFER", "", false,
			"Selected backend AttentionBackendEnum.FLASHINFER is not valid for this configuration. Reason: ['head_size not supported', 'MLA not supported', 'sparse not supported']"},
		{"GLM-5 SM90 an SM100 sparse backend", glm, "FLASHINFER_MLA_SPARSE", "", false, "compute capability not supported"},
	} {
		bs := 64
		if c.at.model == "deepseek-v4.1-flash" {
			bs = 128 // the family's kernel block on SM100 (v4BlockSize)
		}
		l, err := tryLowerEngine(t, c.at, fmt.Sprintf("block_size: %d", bs), vllmsettings.Settings{AttentionBackend: c.backend, BlockSize: bs})
		if c.refusal != "" {
			if err == nil || !strings.Contains(err.Error(), c.refusal) {
				t.Errorf("%s: %v, want a refusal containing %q", c.name, err, c.refusal)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if v, _ := noted(l, "attention_backend"); !strings.Contains(v, ": "+c.runs) {
			t.Errorf("%s: attention_backend noted %q, want %s", c.name, v, c.runs)
		}
		if _, ok := noted(l, "attention_backend_priced_as"); ok != c.pricedAs {
			t.Errorf("%s: attention_backend_priced_as noted %t, want %t", c.name, ok, c.pricedAs)
		}
	}
}

// attention_config.backend is the same choice as attention_backend, and vLLM refuses a run stating both
// (vllm/engine/arg_utils.py:2805-2814@3b3ffc97); a stated mega attention needs WV_GROUP_SIZE heads per
// group and SM100 (flash_mla_mega_attn.py:191-226@3b3ffc97); a name outside AttentionBackendEnum is
// vLLM's unknown-backend refusal; the draft model's measured backends run on its layers.
func TestMeasuredAttentionBackendsAreVLLMs(t *testing.T) {
	v41 := where{"deepseek-v4.1-flash", "b200", "tp: 4, pp: 1, dp: 1"}
	v41tp16 := where{"deepseek-v4.1-flash", "b200", "tp: 16, pp: 1, dp: 1"}
	v41h200 := where{"deepseek-v4.1-flash", "h200", "tp: 4, pp: 1, dp: 1"}
	gb200 := where{"ergo", "gb200-nvl72", "tp: 4, pp: 1, dp: 1, enable_expert_parallel: true"}
	target, _ := data.Model("ergo")
	draft, _ := data.Model("ergo-dspark")
	for _, c := range []struct {
		name    string
		at      where
		block   int
		s       vllmsettings.Settings
		graphs  []*model.Graph
		runs    string
		refusal string
	}{
		{"mega attention stated is SM100's automatic class", v41, 128, vllmsettings.Settings{AttentionBackend: "FLASHMLA_MEGA_ATTN_DSV41"}, nil, v4MegaAttn, ""},
		{"both stated", v41, 128, vllmsettings.Settings{AttentionBackend: "FLASHINFER", AttentionConfigBackend: "FLASHMLA_SPARSE_DSV41"}, nil,
			"", "attention_backend and attention_config.backend are mutually exclusive"},
		{"attention_backend auto beside attention_config.backend", v41, 128,
			vllmsettings.Settings{AttentionBackend: "auto", AttentionConfigBackend: "FLASHINFER_MLA_SPARSE_DSV41"}, nil, v4FlashInferMLA, ""},
		{"mega attention at tp 16", v41tp16, 128, vllmsettings.Settings{AttentionBackend: "FLASHMLA_MEGA_ATTN_DSV41"}, nil,
			"", "mega attention needs the local head count (4) to be a multiple of 8."},
		{"mega attention on SM90", v41h200, 64, vllmsettings.Settings{AttentionBackend: "FLASHMLA_MEGA_ATTN_DSV41"}, nil,
			"", "runs on SM100 only"},
		{"a name not in vLLM", gb200, 64, vllmsettings.Settings{Speculative: &vllmsettings.Speculative{Method: "dspark",
			NumSpecTokens: 8, DraftModel: "ergo-dspark", AttentionBackend: "KIMI_K3_FLYDSL_SWA_GQA"}}, []*model.Graph{target, draft},
			"", "Unknown attention backend: 'KIMI_K3_FLYDSL_SWA_GQA'"},
		{"draft FLASHINFER_TS", gb200, 64, vllmsettings.Settings{Speculative: &vllmsettings.Speculative{Method: "dspark",
			NumSpecTokens: 8, DraftModel: "ergo-dspark", AttentionBackend: "FLASHINFER_TS"}}, []*model.Graph{target, draft},
			"drafter dspark_layer: FLASHINFER_TS", ""},
		{"draft TRITON_ATTN", gb200, 64, vllmsettings.Settings{Speculative: &vllmsettings.Speculative{Method: "dspark",
			NumSpecTokens: 8, DraftModel: "ergo-dspark", AttentionBackend: "TRITON_ATTN"}}, []*model.Graph{target, draft},
			"drafter dspark_layer: TRITON_ATTN", ""},
		{"draft TOKENSPEED_MLA on a GQA drafter", gb200, 64, vllmsettings.Settings{Speculative: &vllmsettings.Speculative{Method: "dspark",
			NumSpecTokens: 8, DraftModel: "ergo-dspark", AttentionBackend: "TOKENSPEED_MLA"}}, []*model.Graph{target, draft},
			"", "Selected backend AttentionBackendEnum.TOKENSPEED_MLA is not valid for this configuration"},
	} {
		s := c.s
		s.BlockSize = c.block
		l, err := tryLowerEngine(t, c.at, fmt.Sprintf("block_size: %d", c.block), s, c.graphs...)
		if c.refusal != "" {
			if err == nil || !strings.Contains(err.Error(), c.refusal) {
				t.Errorf("%s: %v, want a refusal containing %q", c.name, err, c.refusal)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if v, _ := noted(l, "attention_backend"); !strings.Contains(v, c.runs) {
			t.Errorf("%s: attention_backend noted %q, want %s", c.name, v, c.runs)
		}
	}
}

// The Beam-1.0 DFlash2 recipe states speculative_config.attention_backend FLASH_ATTN for a
// non-causal DFlash2 drafter (is_causal false), with adaptive verification on or off. vLLM builds
// the drafter's layers with use_non_causal (dflash/utils.py:24-33@3b3ffc97), and, under adaptive
// verification, with use_adaptive_verification, which only the dspark_head tag clears
// (selector.py:148-157@3b3ffc97); on SM100 its automatic choice for a non-causal layer is FLASH_ATTN
// (cuda.py:154-166@3b3ffc97), so a stated FLASH_ATTN is priced as it runs and nothing is priced as
// another backend. Stated FLASHINFER, vLLM accepts the layer but captures no full graph of a
// non-causal FlashInfer draft off the XQA parts, SM100 among them, and drafts eagerly
// (flashinfer.py:1459-1492@3b3ffc97), which the cost model does not price, so it is refused;
// FLASH_ATTN on the same drafter is the closest deployment that runs.
// Beam-1.0's DFlash2 drafter (is_causal false, every layer sliding-window) is looked up the same way.
func TestADFlashDrafterIsLookedUpNonCausal(t *testing.T) {
	for _, pair := range []struct{ target, draft, parallel string }{
		{"muse-spark-open-816b-a42b-nvfp4", "muse-spark-open-dflash2", "tp: 4, pp: 1, dp: 1, enable_expert_parallel: true"},
		{"beam-1.0-501b-a23b-nvfp4", "beam-1.0-501b-a23b-dflash2", "tp: 4, pp: 1, dp: 1"},
	} {
		t.Run(pair.draft, func(t *testing.T) { testDFlashDrafterNonCausal(t, pair.target, pair.draft, pair.parallel) })
	}
}

func testDFlashDrafterNonCausal(t *testing.T, targetName, draftName, parallel string) {
	gb200 := where{targetName, "gb200-nvl72", parallel}
	target, err := data.Model(targetName)
	if err != nil {
		t.Fatal(err)
	}
	draft, err := data.Model(draftName)
	if err != nil {
		t.Fatal(err)
	}
	if c, ok := knownDrafterCausality[draft.Name]; !ok || c.Causal {
		t.Fatalf("%s: causality %+v, %t; its config states is_causal false", draft.Name, c, ok)
	}
	for _, c := range []struct {
		name     string
		backend  string
		adaptive bool
		refusal  string
	}{
		{"FLASH_ATTN, fixed width", "FLASH_ATTN", false, ""},
		{"FLASH_ATTN, adaptive verification", "FLASH_ATTN", true, ""},
		{"FLASHINFER", "FLASHINFER", false, "captures in no full CUDA graph"},
		{"FLASHINFER, adaptive verification", "FLASHINFER", true, "captures in no full CUDA graph"},
	} {
		s := vllmsettings.Settings{BlockSize: 64, Speculative: &vllmsettings.Speculative{Method: "dflash", NumSpecTokens: 7,
			DraftModel: draft.Name, AttentionBackend: c.backend, EnableAdaptiveVerification: c.adaptive}}
		l, err := tryLowerEngine(t, gb200, "block_size: 64", s, target, draft)
		if c.refusal != "" {
			if err == nil || !strings.Contains(err.Error(), c.refusal) {
				t.Errorf("%s: %v, want a refusal containing %q", c.name, err, c.refusal)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if v, _ := noted(l, "attention_backend"); !strings.Contains(v, "drafter dflash_layer: FLASH_ATTN") {
			t.Errorf("%s: attention_backend noted %q, want the drafter's layers on FLASH_ATTN", c.name, v)
		}
		if p, ok := noted(l, "attention_backend_priced_as"); ok {
			t.Errorf("%s: attention_backend_priced_as %q: FLASH_ATTN is vLLM's own choice for a non-causal layer on SM100", c.name, p)
		}
		if got := l.Plan.Drafts.BlockQueries; got != 8 {
			t.Errorf("%s: the plan states %d block queries, want K + 1 = 8 (DFlash's fill-in block)", c.name, got)
		}
	}
}

// A stated FLASHINFER for a non-causal drafter is refused exactly where vLLM's FlashInfer offers the
// drafter's layers only single-token decode graphs, so the draft runs eagerly
// (FlashInferMetadataBuilder.get_cudagraph_support, flashinfer.py:1448-1492@3b3ffc97): below SM90
// (fa2 native decode: a100, l40s), off the XQA parts (b200), and on an XQA part with
// use_trtllm_attention false. Each refusal's closest deployment runs (SIM-9): FLASH_ATTN on the same
// part, and FLASHINFER on SM90 and SM12x with use_trtllm_attention unset, where XQA graphs the
// non-causal block as a uniform batch (:1489-1490).
func TestANonCausalFlashInferDrafterIsRefusedWhereVLLMDraftsEagerly(t *testing.T) {
	target, err := data.Model("beam-1.0-501b-a23b-fp8")
	if err != nil {
		t.Fatal(err)
	}
	draft, err := data.Model("beam-1.0-501b-a23b-dflash2")
	if err != nil {
		t.Fatal(err)
	}
	off := false
	for _, c := range []struct {
		chip, backend string
		trtllm        *bool
		refusal       string
	}{
		{"a100-80", "FLASHINFER", nil, "below SM90 FlashInfer decodes with fa2"},
		{"a100-80", "FLASH_ATTN", nil, ""},
		{"l40s", "FLASHINFER", nil, "below SM90 FlashInfer decodes with fa2"},
		{"l40s", "FLASH_ATTN", nil, ""},
		{"b200", "FLASHINFER", nil, "off the XQA parts"},
		{"b200", "FLASH_ATTN", nil, ""},
		{"h200", "FLASHINFER", &off, "attention_config.use_trtllm_attention is false"},
		{"h200", "FLASHINFER", nil, ""},
		{"h100", "FLASHINFER", &off, "attention_config.use_trtllm_attention is false"},
		{"h100", "FLASHINFER", nil, ""},
		{"rtx6000pro-server", "FLASHINFER", &off, "attention_config.use_trtllm_attention is false"},
		{"rtx6000pro-server", "FLASHINFER", nil, ""},
	} {
		name := c.chip + " " + c.backend
		if c.trtllm != nil {
			name += fmt.Sprintf(", use_trtllm_attention %t", *c.trtllm)
		}
		s := vllmsettings.Settings{BlockSize: 64, UseTRTLLMAttention: c.trtllm, Speculative: &vllmsettings.Speculative{
			Method: "dflash", NumSpecTokens: 7, DraftModel: draft.Name, AttentionBackend: c.backend}}
		l, err := tryLowerEngine(t, where{target.Name, c.chip, "tp: 8, pp: 1, dp: 1"}, "block_size: 64", s, target, draft)
		if c.refusal != "" {
			if err == nil || !strings.Contains(err.Error(), "captures in no full CUDA graph ("+c.refusal) {
				t.Errorf("%s: %v, want the eager-draft refusal for %q", name, err, c.refusal)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		if v, _ := noted(l, "attention_backend"); !strings.Contains(v, "drafter dflash_layer: "+c.backend) {
			t.Errorf("%s: attention_backend noted %q, want the drafter's layers on %s", name, v, c.backend)
		}
	}
}

// flashInferNonCausalSingleTokenOnly is get_cudagraph_support's use_non_causal branch
// (flashinfer.py:1448-1492@3b3ffc97), including the conditions no catalog drafter reaches: decode
// context parallelism, an NVFP4 cache on SM90 (not on SM12x), and a head dimension XQA lacks.
func TestFlashInferNonCausalSingleTokenOnlyFollowsGetCudagraphSupport(t *testing.T) {
	on, off := true, false
	for _, c := range []struct {
		major, minor, headDim int
		cache                 string
		dcp                   int
		trtllm                *bool
		want                  string
	}{
		{9, 0, 128, "auto", 1, nil, ""},
		{9, 0, 128, "fp8", 1, &on, ""},
		{12, 0, 128, "nvfp4", 1, nil, ""},
		{12, 1, 256, "auto", 1, nil, ""},
		{9, 0, 128, "auto", 2, nil, "decode context parallelism 2"},
		{8, 0, 128, "auto", 1, nil, "below SM90"},
		{8, 9, 128, "auto", 1, &on, "below SM90"},
		{10, 0, 128, "auto", 1, nil, "off the XQA parts"},
		{10, 3, 128, "auto", 1, &on, "off the XQA parts"},
		{11, 0, 128, "auto", 1, nil, "off the XQA parts"},
		{9, 0, 128, "auto", 1, &off, "use_trtllm_attention is false"},
		{9, 0, 128, "nvfp4", 1, nil, "NVFP4 KV cache on SM90"},
		{9, 0, 8, "auto", 1, nil, "head dimension 8"},
		{9, 0, 272, "auto", 1, nil, "head dimension 272"},
		{12, 0, 72, "auto", 1, nil, "head dimension 72"},
	} {
		got := flashInferNonCausalSingleTokenOnly(c.major, c.minor, c.headDim, c.cache, c.dcp, c.trtllm)
		if (c.want == "") != (got == "") || !strings.Contains(got, c.want) {
			stated := "unset"
			if c.trtllm != nil {
				stated = fmt.Sprint(*c.trtllm)
			}
			t.Errorf("SM%d.%d head %d cache %s dcp %d use_trtllm_attention %s: %q, want %q",
				c.major, c.minor, c.headDim, c.cache, c.dcp, stated, got, c.want)
		}
	}
}
