// Original to blis-vllm.

package lowering

import (
	"bytes"
	"compress/gzip"
	_ "embed"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// A stated attention backend (attention_backend, the CLI --attention-backend, and
// speculative_config.attention_backend for the draft model) is honoured by vLLM's selector for every
// attention layer it builds: get_attn_backend hands the stated backend to
// CudaPlatform.get_attn_backend_cls, which runs that backend's validate_configuration for the layer and
// raises "Selected backend ... is not valid for this configuration. Reason: [...]" when it refuses
// (vllm/v1/attention/selector.py:110-230@3b3ffc97, vllm/platforms/cuda.py:462-491@3b3ffc97). The engine answers
// that question from a table of vLLM's own answers (attention_backends.json.gz), recorded by running
// get_attn_backend_cls on a CPU with the GPU-only wheels replaced (oracle/attnbackend), for every layer
// shape of the catalog's models: a stated backend vLLM refuses for a layer is refused with vLLM's
// message, and an accepted one runs on that layer.
//
// Three backends are modelled, the dense ones kernel_impls.json lists and the selector picks for a
// non-latent layer on CUDA: FLASHINFER, FLASH_ATTN and TRITON_ATTN (_get_backend_priorities,
// platforms/cuda.py:154-181@3b3ffc97). The cost model prices dense attention from the registry's pooled
// attention pairs, which are timings of the backend vLLM selects when none is stated; no registry entry
// is keyed to another backend's kernels. So a stated backend that is the one vLLM would select anyway is
// priced exactly, and one that is not is priced from the selected backend's pairs and says so by name
// (the attention_backend_priced_as note, and a substitution in the Result). Any other backend is refused
// by name as not modelled.

// attentionBackendIssue is the open issue a not-modelled attention backend cites (design X28).
const attentionBackendIssue = "https://github.com/inference-sim/inference-sim/issues/2627"

// modelledAttentionBackends are the backends whose validity the table records and whose layers the
// cost model prices.
var modelledAttentionBackends = []string{backendFlashInfer, backendFlashAttn, backendTritonAttn, backendFlashInferTS,
	backendTokenSpeedMLA}

// backendFlashInferTS and backendTokenSpeedMLA are the dense FlashInfer TS backend and the TokenSpeed MLA
// backend, which measured runs state for the draft model (speculative_config.attention_backend).
const (
	backendFlashInferTS  = "FLASHINFER_TS"
	backendTokenSpeedMLA = "TOKENSPEED_MLA"
)

// modelKeyed reports whether a query's answer reads its model's config.json: a sparse-MLA layer's (its
// backends' supports_combination read the latent and indexer dimensions) and TokenSpeed MLA's on a latent
// layer (it takes DeepSeek-R1's dimensions only, tokenspeed_mla.py:155-170@3b3ffc97).
func modelKeyed(q attnQuery) bool {
	return q.Sparse || (q.UseMLA && q.Backend == backendTokenSpeedMLA)
}

const backendTritonAttn = "TRITON_ATTN"

// selectorSparseArchs are the architectures whose sparse-MLA layers are vLLM's MLAAttention with
// use_sparse, built by the generic selector: GLM-5's DSA (GlmMoeDsaForCausalLM) and GLM-5.3-Flash
// (Glm5Next), the layers sparseMLABackend resolves. Another sparse-MLA architecture is not looked up.
var selectorSparseArchs = []string{"GlmMoeDsaForCausalLM", "Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"}

// selectorSparseMLA reports whether g's sparse-MLA layers are built by the generic selector.
func selectorSparseMLA(g *model.Graph) bool {
	return g != nil && slices.Contains(selectorSparseArchs, g.Global.Architecture) && !deepseekV4Family(g) &&
		(isDSA(g) || nopeSparseMLA(g, false))
}

// modelledSparseBackends are the sparse-MLA backends the table records for a sparse-MLA layer the
// selector builds (the DSA family and GLM-5.3-Flash, MLAAttention with use_sparse), the candidates
// sparseMLABackend resolves among.
var modelledSparseBackends = []string{backendFlashAttnMLASparse, backendFlashAttnMLASparseFA4, backendFlashMLASparse,
	backendFlashInferMLASparse, backendFlashInferSM90}

// attentionBackendNames are the members of AttentionBackendEnum at the pin, in declaration order
// (vllm/v1/attention/backends/registry.py:34-181@3b3ffc97). vLLM parses a stated name with
// AttentionBackendEnum[value.upper()] after mapping "auto" to None (vllm/config/attention.py:306-318,
// vllm/config/speculative.py:1973-1980@3b3ffc97).
var attentionBackendNames = []string{
	"FLASH_ATTN", "FLASH_ATTN_DIFFKV", "TRITON_ATTN", "TRITON_ATTN_DIFFKV", "TRITON_FLASH_ATTN", "ROCM_ATTN",
	"ROCM_SEGMENTED_ATTN", "ROCM_RDNA_ATTN", "ROCM_AITER_MLA", "ROCM_AITER_TRITON_MLA", "ROCM_AITER_FA",
	"ROCM_AITER_MLA_SPARSE", "XPU_MLA_SPARSE", "TORCH_SDPA", "FLASHINFER", "FLASHINFER_TS", "TRITON_FLASHINFER",
	"FLASHINFER_MLA", "TOKENSPEED_MLA", "FLASHINFER_MLA_SPARSE", "FLASHINFER_MLA_SPARSE_SM120",
	"FLASHINFER_MLA_SPARSE_SM90", "TRITON_MLA", "CUTLASS_MLA", "FLASHMLA", "FLASHMLA_SPARSE", "FLASHMLA_SPARSE_DSV4",
	"FLASHINFER_MLA_SPARSE_DSV4", "ROCM_FLASHMLA_SPARSE_DSV4", "FLASHMLA_SPARSE_DSV41", "FLASHINFER_MLA_SPARSE_DSV41",
	"ROCM_FLASHMLA_SPARSE_DSV41", "FLASHMLA_MEGA_ATTN_DSV41", "B12X", "FLASH_ATTN_MLA", "FLASH_ATTN_MLA_SPARSE",
	"FLASH_ATTN_MLA_SPARSE_FA4", "MINIMAX_M3_SPARSE", "CUTLASS_MSA", "TRITON_MSA", "STEP5_DSA",
	"NEMOTRON_SHORTCUT_SDSA", "CAKE", "KIMI_K3_KV_BALANCED_MLA", "NO_ATTENTION", "FLEX_ATTENTION", "HPC_ATTN",
	"ROCM_AITER_UNIFIED_ATTN", "CPU_ATTN", "CPU_MLA", "AMX_MLA", "TURBOQUANT", "ROCM_OCTAVE", "ULTRAQUANT", "CUSTOM",
}

// parseAttentionBackend is vLLM's parse of a stated backend name: "" or "auto" (any case) is automatic
// selection, any other name is upper-cased and must be a member of AttentionBackendEnum, else vLLM's
// metaclass raises "Unknown attention backend: ..." (registry.py:18-31@3b3ffc97). TORCH_SDPA is refused
// for a decoder by AttentionConfig's validation (vllm/config/attention.py:257-264@3b3ffc97).
func parseAttentionBackend(stated string) (string, error) {
	if stated == "" || strings.EqualFold(stated, "auto") {
		return "", nil
	}
	name := strings.ToUpper(stated)
	if !slices.Contains(attentionBackendNames, name) {
		return "", fmt.Errorf("Unknown attention backend: '%s'. Valid options are: %s (it is not a member of "+ //nolint:staticcheck // vLLM's message, verbatim (registry.py:28-31@3b3ffc97), then the citation
			"AttentionBackendEnum at vLLM 3b3ffc97, vllm/v1/attention/backends/registry.py:34-181)", name,
			strings.Join(attentionBackendNames, ", "))
	}
	if name == "TORCH_SDPA" {
		return "", errors.New("TORCH_SDPA is only supported for multi-modal encoder attention " + //nolint:staticcheck // vLLM's message, verbatim (attention.py:261-264@3b3ffc97)
			"and cannot be used as a decoder attention backend.")
	}
	return name, nil
}

// attnQuery is what one attention layer hands CudaPlatform.get_attn_backend_cls, in the terms the
// table records: the backend stated for it ("" selects automatically), the device's compute
// capability, the layer's head size and per-rank head counts, its cache dtype, the block size the user
// stated (0 when none, which the selector passes as None, selector.py:134-138@3b3ffc97), and the layer's flags.
// Every other selector input is vLLM's default for these runs: a bfloat16 model, a decoder layer, no
// multimodal prefix, causal attention, no batch invariance, no KV connector, no context parallelism, no
// adaptive verification and no per-head quantization scales (AttentionSelectorConfig,
// selector.py:25-44@3b3ffc97). A layer for which any of those differs is not looked up, but for a
// DFlash-family drafter's: NonCausal is its use_non_causal (dflash/utils.py:24-33@3b3ffc97), and Adaptive
// the use_adaptive_verification the selector gives a DFlash drafter's layer under adaptive verification
// (only the dspark_head model tag clears it, selector.py:148-157@3b3ffc97).
type attnQuery struct {
	Backend       string `json:"backend"`
	Capability    string `json:"capability"`
	HeadSize      int    `json:"head_size"`
	NumHeads      int    `json:"num_heads"`
	NumKVHeads    int    `json:"num_kv_heads"`
	KVCacheDType  string `json:"kv_cache_dtype"`
	BlockSize     int    `json:"block_size"`
	HasSink       bool   `json:"has_sink"`
	SlidingWindow bool   `json:"has_sliding_window"`
	UseMLA        bool   `json:"use_mla"`
	// Sparse is a sparse-MLA layer (use_sparse); Model is then the catalog model whose config.json
	// the sparse backends' supports_combination reads (its latent and indexer dimensions).
	Sparse bool   `json:"use_sparse,omitempty"`
	Model  string `json:"model,omitempty"`
	// NonCausal and Adaptive are the drafter flags above.
	NonCausal bool `json:"use_non_causal,omitempty"`
	Adaptive  bool `json:"use_adaptive_verification,omitempty"`
}

func (q attnQuery) key() string {
	b := func(v bool) string {
		if v {
			return "1"
		}
		return "0"
	}
	k := strings.Join([]string{q.Backend, q.Capability, strconv.Itoa(q.HeadSize), strconv.Itoa(q.NumHeads),
		strconv.Itoa(q.NumKVHeads), q.KVCacheDType, strconv.Itoa(q.BlockSize), b(q.HasSink), b(q.SlidingWindow),
		b(q.UseMLA)}, "|")
	switch {
	case q.Sparse:
		k += "|S|" + q.Model
	case q.Model != "":
		k += "|M|" + q.Model
	}
	if q.NonCausal {
		k += "|N"
	}
	if q.Adaptive {
		k += "|A"
	}
	return k
}

// attnAnswer is vLLM's answer to one query: the backend it builds the layer with, or its refusal.
// Depends names the facts a CPU cannot discover that the answer differs by, when it does.
type attnAnswer struct {
	Selected string
	Refusal  string
	Depends  []string
	// Assumed are the facts the answer rests on, each with its evidence (attnTable.Assumptions).
	Assumed []string
}

// attnTable is attention_backends.json.gz, the oracle's output.
type attnTable struct {
	VLLM         string                            `json:"vllm"`
	DomainSHA256 string                            `json:"domain_sha256"`
	Facts        map[string]string                 `json:"facts"`
	Assumptions  map[string]map[string]attnAssumed `json:"assumptions"`
	Replacements []struct {
		What string `json:"what"`
		Why  string `json:"why"`
	} `json:"replacements"`
	// Messages are vLLM's refusals, each once; a row names one by its index.
	Messages []string `json:"messages"`
	// Domain is the domain the oracle ran (oracle/attnbackend/domain.json); its queries, expanded by
	// attentionQueries and sorted by key, are the table's rows in order.
	Domain attnDomain `json:"domain"`
	// Answers are the distinct answers, each once: "=NAME" the backend selected, "!N" the refusal
	// Messages[N], "?fact,fact" an answer that differs by those facts; a suffix "@fact,fact" names the
	// assumed facts the answer rests on.
	Answers []string `json:"answers"`
	// Index is, for each query in order, the index of its answer in Answers: little-endian uint16s,
	// base64-encoded.
	Index string `json:"index"`
}

type attnAssumed struct {
	Value    bool   `json:"value"`
	Evidence string `json:"evidence"`
}

//go:embed attention_backends.json.gz
var attentionBackendsGz []byte

// readAttentionTable parses the embedded table.
func readAttentionTable() (attnTable, error) {
	var t attnTable
	z, err := gzip.NewReader(bytes.NewReader(attentionBackendsGz))
	if err != nil {
		return t, fmt.Errorf("attention_backends.json.gz: %w", err)
	}
	dec := json.NewDecoder(z)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&t); err != nil {
		return t, fmt.Errorf("attention_backends.json.gz: %w", err)
	}
	return t, nil
}

var attentionBackends = sync.OnceValues(func() (map[string]attnAnswer, error) {
	t, err := readAttentionTable()
	if err != nil {
		return nil, err
	}
	if t.VLLM != upstream.Commit {
		return nil, fmt.Errorf("attention_backends.json.gz was recorded at vLLM %s, and this build models %s; "+
			"re-run oracle/attnbackend at the pin", t.VLLM, upstream.Commit)
	}
	answers := make([]attnAnswer, len(t.Answers))
	for i, raw := range t.Answers {
		v, assumed, _ := strings.Cut(raw, "@")
		a := attnAnswer{}
		if assumed != "" {
			a.Assumed = strings.Split(assumed, ",")
		}
		switch {
		case strings.HasPrefix(v, "="):
			a.Selected = v[1:]
		case strings.HasPrefix(v, "!"):
			m, err := strconv.Atoi(v[1:])
			if err != nil || m < 0 || m >= len(t.Messages) {
				return nil, fmt.Errorf("attention_backends.json.gz: answer %q names no message", raw)
			}
			a.Refusal = t.Messages[m]
		case strings.HasPrefix(v, "?"):
			a.Depends = strings.Split(v[1:], ",")
		default:
			return nil, fmt.Errorf("attention_backends.json.gz: answer %q is not one", raw)
		}
		answers[i] = a
	}
	index, err := base64.StdEncoding.DecodeString(t.Index)
	if err != nil {
		return nil, fmt.Errorf("attention_backends.json.gz: index: %w", err)
	}
	qs := attentionQueries(t.Domain)
	if len(index) != 2*len(qs) {
		return nil, fmt.Errorf("attention_backends.json.gz: %d index bytes for %d queries", len(index), len(qs))
	}
	out := make(map[string]attnAnswer, len(qs))
	for i, q := range qs {
		n := int(binary.LittleEndian.Uint16(index[2*i:]))
		if n >= len(answers) {
			return nil, fmt.Errorf("attention_backends.json.gz: query %s names answer %d of %d", q.key(), n, len(answers))
		}
		out[q.key()] = answers[n]
	}
	return out, nil
})

// attnLayerKind is the selection for one layer kind: who builds it (the target, or the drafter), the
// backend stated for it, the backend vLLM builds it with, and the one it selects when none is stated
// ("" when that is not resolved).
type attnLayerKind struct {
	Drafter            bool
	Kind               string
	Stated, Runs, Auto string
}

// attentionSelection is what resolveAttentionBackends found: each layer kind's selection, and the
// target kinds' backends by kind id (nil when no backend is stated for the target).
type attentionSelection struct {
	Kinds  []attnLayerKind
	Target map[string]string
}

// drafterCausality is what this build has read of a drafter checkpoint's causality: whether every
// layer is causal, and the evidence.
type drafterCausality struct {
	Causal bool
	Why    string
}

// knownDrafterCausality are the separate drafter checkpoints of the DSpark and DFlash methods whose
// causality this build has read. Those methods build the drafter's layers with
// use_non_causal = dflash_has_any_non_causal(draft config) (vllm/v1/worker/gpu/spec_decode/dspark/
// utils.py:108-112@3b3ffc97, dflash/utils.py:24-33@3b3ffc97): a layer is causal by its config's is_causal,
// else dflash_config.causal, else when layer_types names it sliding_attention, and non-causal when
// the config has no layer_types (vllm/model_executor/models/qwen3_dflash.py:88-107@3b3ffc97). A drafter
// with a non-causal layer is looked up non-causal (attnQuery.NonCausal), as the oracle records its shapes.
var knownDrafterCausality = map[string]drafterCausality{
	// Amazon-FMR/Ergo-dspark at dd6ea892, config.json sha256 38942926d974e23d...: no is_causal, a
	// dflash_config with no causal key, and layer_types sliding_attention for all 5 layers.
	"ergo-dspark": {Causal: true, Why: "its config.json (sha256 38942926d974e23d70d97892c3dfe293933fd0e74dbf83cade0ac8252110c5c7) " +
		"states no is_causal, no dflash_config.causal, and sliding_attention for each of its 5 layer_types, so every layer is causal"},
	// RadixArk/Muse-Spark-Open-DFlash2 at 46c90f41, config.json sha256 2f88d111... (the catalog's
	// config.sha256): is_causal false.
	"muse-spark-open-dflash2": {Causal: false, Why: "its config.json (sha256 " +
		"2f88d111418b4018678b8a80ed0bdf83c14b0e395cd6cc163153bce4dd8ba0ae) states is_causal false, so every layer is non-causal"},
	// reflection/Beam-1.0-501B-A23B-DFlash2 at 163b276b, config.json sha256 baf609fb... (the catalog's
	// committed config.json): is_causal false, and its model asserts it for each sliding_attention layer
	// (DFlash2BeamAttention, vllm/models/beam/nvidia/dflash2.py:78-81@3b3ffc97).
	"beam-1.0-501b-a23b-dflash2": {Causal: false, Why: "its config.json (sha256 " +
		"baf609fba9dd9c8c42b5dd49deff50ee52d515ff8a25758ba166607b1385648b) states is_causal false, so every layer is non-causal"},
	// poolside/Laguna-S-2.1-DFlash at 13349818, config.json sha256 6195643943c01daa... (the catalog's
	// config.sha256): no is_causal and dflash_config.causal true, which wins over the layer types.
	"laguna-s-2.1-dflash": {Causal: true, Why: "its config.json (sha256 " +
		"6195643943c01daa06379a5ee7fce70d9535463bcc02e60733bcd9a9cd2ccda6) states no is_causal and dflash_config.causal true, so every layer is causal"},
}

// DrafterNonCausal reports whether the layers of the named drafter checkpoint are built with
// use_non_causal (knownDrafterCausality); ok is false for a drafter whose causality this build has not read.
func DrafterNonCausal(name string) (nonCausal, ok bool) {
	c, ok := knownDrafterCausality[name]
	return ok && !c.Causal, ok
}

// draftAttentionBackend is the backend the draft model's layers are built with, by method: DSpark takes
// speculative_config.attention_backend when stated, else the target's for a DeepSeek-V4-family draft and
// automatic selection otherwise (_resolve_dspark_attention_backend, dspark/utils.py:15-32@3b3ffc97);
// DFlash takes speculative_config.attention_backend or automatic selection (dflash/utils.py:24-33@3b3ffc97); every
// other drafter applies speculative_config.attention_backend over the target's attention_config when it is
// stated, and keeps the target's otherwise (SpeculativeConfig.apply_draft_overrides,
// vllm/config/speculative.py:430-438, 1940-1951; eagle/utils.py:127, standalone_ar/speculator.py:114@3b3ffc97).
func draftAttentionBackend(method, draft, target string, v4Draft bool) string {
	if draft != "" {
		return draft
	}
	switch method {
	case "dspark":
		if v4Draft {
			return target
		}
		return ""
	case "dflash":
		return ""
	}
	return target
}

// resolveAttentionBackends resolves the stated attention backends for each attention layer kind the
// pool builds, or refuses as vLLM does. It reads nothing and changes nothing when no backend is stated.
func resolveAttentionBackends(in Input, eng vllmsettings.Settings, g *model.Graph, sp *model.Speculator,
	c lowerContext, sparseAuto string, note func(name, value, reason string)) (*attentionSelection, error) {
	target, err := parseAttentionBackend(eng.AttentionBackend)
	if err != nil {
		return nil, err
	}
	if both, err := parseAttentionBackend(eng.AttentionConfigBackend); err != nil {
		return nil, err
	} else if both != "" {
		if target != "" {
			return nil, errors.New("attention_backend and attention_config.backend are mutually exclusive")
		}
		target = both // attention_backend "auto" is None, so attention_config.backend stands
	}
	draft := ""
	if s := eng.Speculative; s != nil {
		if draft, err = parseAttentionBackend(s.AttentionBackend); err != nil {
			return nil, err
		}
	}
	if target == "" && draft == "" {
		return nil, nil
	}
	sel := &attentionSelection{}
	stated, lora := 0, false
	if block, derr := engineconfig.Decode(c.pool.Engine); derr == nil {
		stated, lora = block.BlockSize, block.MaxLoRAs > 0
	} else {
		stated = eng.BlockSize
	}
	kv := eng.CacheDType
	if kv == "" {
		kv = "auto"
	}
	skipSWA := slices.Contains(eng.KVCacheDTypeSkipLayers, "sliding_window")
	tp := max(c.pool.Parallel.TP, 1)
	major, minor := capability(c.chip)
	cap := fmt.Sprintf("%d.%d", major, minor)
	if major == 0 {
		cap = ""
	}
	type group struct {
		drafter bool
		kinds   []model.LayerKind
		backend string
		field   string
		causal  string
		holder  *model.Graph
		// nonCausal and adaptive are the drafter's use_non_causal and use_adaptive_verification.
		nonCausal, adaptive bool
	}
	groups := []group{{kinds: stackKinds(g.LayerKinds, g.Stack), backend: target, field: "attention_backend", holder: g}}
	if s := eng.Speculative; s != nil && sp != nil && s.NumSpecTokens > 0 {
		holder := g
		if in.Draft != nil {
			holder = in.Draft
		}
		kinds := stackKinds(c.speculatorKinds, sp.Stack)
		if sp.ContextStack != nil {
			for _, lk := range stackKinds(c.speculatorKinds, *sp.ContextStack) {
				if !slices.ContainsFunc(kinds, func(k model.LayerKind) bool { return k.ID == lk.ID }) {
					kinds = append(kinds, lk)
				}
			}
		}
		field := "attention_backend"
		if draft != "" {
			field = "speculative_config.attention_backend"
		}
		gr := group{drafter: true, kinds: kinds, field: field, holder: holder,
			backend: draftAttentionBackend(s.Method, draft, target, deepseekV4Family(holder))}
		if s.Method == "dspark" || s.Method == "dflash" {
			c, ok := knownDrafterCausality[holder.Name]
			gr.causal = "-"
			if ok {
				gr.causal, gr.nonCausal = c.Why, !c.Causal
			}
			// The selector clears use_adaptive_verification for the dspark_head model tag only, so a
			// DFlash drafter's layers are built with it (selector.py:148-157@3b3ffc97; set_model_tag
			// "dflash_head", dflash/utils.py:44@3b3ffc97).
			gr.adaptive = s.Method == "dflash" && s.EnableAdaptiveVerification
		}
		groups = append(groups, gr)
	}
	var substituted []string
	record := func(k attnLayerKind, who string) {
		sel.Kinds = append(sel.Kinds, k)
		if !k.Drafter {
			if sel.Target == nil {
				sel.Target = map[string]string{}
			}
			sel.Target[k.Kind] = k.Runs
		}
		if k.Auto != k.Runs {
			auto := k.Auto
			if auto == "" {
				auto = "unresolved"
			}
			substituted = append(substituted, fmt.Sprintf("%s %s layers run %s, priced as vLLM's automatic "+
				"selection (%s)", strings.TrimSuffix(who, "'s"), k.Kind, k.Runs, auto))
		}
	}
	for _, gr := range groups {
		if gr.backend == "" {
			continue
		}
		who := "the target's"
		if gr.drafter {
			who = "the drafter's"
		}
		v4 := deepseekV4Family(gr.holder)
		selectorSparse := selectorSparseMLA(gr.holder)
		modelled := modelledAttentionBackends
		if selectorSparse {
			modelled = append(append([]string{}, modelledAttentionBackends...), modelledSparseBackends...)
		}
		if !v4 && !slices.Contains(modelled, gr.backend) {
			return nil, fmt.Errorf("%s %s is not modelled: only %s are; no other backend's validity is recorded from "+
				"vLLM's selector, and no coefficient is keyed to its kernels (%s)", gr.field, gr.backend,
				strings.Join(modelled, ", "), attentionBackendIssue)
		}
		if gr.causal == "-" {
			return nil, fmt.Errorf("%s %s for %s layers: the drafter builds its layers with use_non_causal from its "+
				"config (dflash_has_any_non_causal, vllm/model_executor/models/qwen3_dflash.py:102-107@3b3ffc97), "+
				"which this build has not read for this drafter, so the backend's validity is not modelled (%s)",
				gr.field, gr.backend, who, attentionBackendIssue)
		}
		if cap == "" {
			return nil, fmt.Errorf("%s %s: the chip states no ComputeCapability, which the backend's validity reads",
				gr.field, gr.backend)
		}
		for _, lk := range gr.kinds {
			for _, n := range lk.Nodes {
				if !n.ReadsEngineKV() {
					continue
				}
				if v4 && n.AttentionKind == model.AttentionSparseMLA {
					k, err := v4AttentionKind(gr.holder.Global.Architecture, gr.backend, c, lora, in)
					if err != nil {
						return nil, err
					}
					k.Drafter, k.Kind = gr.drafter, lk.ID
					record(k, who)
					break
				}
				if n.AttentionKind.Sparse() && (!selectorSparse || n.AttentionKind != model.AttentionSparseMLA) {
					return nil, fmt.Errorf("%s %s for %s %s layers: a sparse attention layer's backend is chosen by "+
						"the model's own attention code, which is not modelled here (%s)", gr.field, gr.backend, who,
						lk.ID, attentionBackendIssue)
				}
				layerKV := kv
				if skipSWA && n.AttentionKind == model.AttentionSWA {
					// kv_cache_dtype_skip_layers sliding_window builds the layer with "auto"
					// (vllm/model_executor/layers/attention/attention.py:333-348@3b3ffc97).
					layerKV = "auto"
				}
				q := attnQueryFor(n, cap, tp, layerKV, stated, gr.backend)
				q.NonCausal, q.Adaptive = gr.nonCausal, gr.adaptive
				if modelKeyed(q) {
					q.Model = attentionConfigModel(gr.holder)
				}
				a, err := lookupAttention(q)
				if err != nil {
					return nil, fmt.Errorf("%s %s for %s %s layers: %w", gr.field, gr.backend, who, lk.ID, err)
				}
				if a.Refusal != "" {
					// vLLM's own refusal (platforms/cuda.py:478-488@3b3ffc97).
					return nil, errors.New(a.Refusal)
				}
				if q.NonCausal && a.Selected == backendFlashInfer {
					if why := flashInferNonCausalSingleTokenOnly(major, minor, n.HeadDim, layerKV, c.pool.Parallel.DCP,
						eng.UseTRTLLMAttention); why != "" {
						// The drafter's manager then captures no graph and its draft runs eagerly
						// (DFlashSpeculator.init_cudagraph_manager, vllm/v1/worker/gpu/spec_decode/dflash/
						// speculator.py:157-193@3b3ffc97), while the cost model charges a parallel-block
						// drafter graph replays.
						return nil, fmt.Errorf("%s %s for %s %s layers: the drafter's layers are non-causal, which "+
							"FlashInfer on compute capability %s captures in no full CUDA graph (%s), so vLLM runs the draft eagerly "+
							"(FlashInferMetadataBuilder.get_cudagraph_support, flashinfer.py:1455-1492; dflash/speculator.py:157-193@3b3ffc97), "+
							"which is not modelled (%s)", gr.field, gr.backend, who, lk.ID, cap, why, attentionBackendIssue)
					}
				}
				k := attnLayerKind{Drafter: gr.drafter, Kind: lk.ID, Stated: gr.backend, Runs: a.Selected}
				q.Model = ""
				switch {
				case q.Sparse:
					// The automatic choice for a sparse-MLA layer is the one the lowering resolved and
					// prices (sparseMLABackend).
					k.Auto = sparseAuto
				case !q.UseMLA:
					q.Backend = ""
					if auto, err := lookupAttention(q); err == nil && auto.Refusal == "" {
						k.Auto = auto.Selected
					}
				}
				record(k, who)
				break
			}
		}
	}
	if len(sel.Kinds) == 0 {
		return sel, nil
	}
	parts := make([]string, 0, len(sel.Kinds))
	for _, k := range sel.Kinds {
		who := "target"
		if k.Drafter {
			who = "drafter"
		}
		parts = append(parts, fmt.Sprintf("%s %s: %s", who, k.Kind, k.Runs))
	}
	note("attention_backend", strings.Join(parts, ", "),
		"the backend vLLM builds each attention layer kind with for the stated attention_backend: its own "+
			"get_attn_backend_cls with that backend selected (vllm/v1/attention/selector.py:110-230, "+
			"vllm/platforms/cuda.py:462-491@3b3ffc97), as recorded on a CPU in core/lowering/attention_backends.json.gz "+
			"(oracle/attnbackend)")
	if len(substituted) > 0 {
		sort.Strings(substituted)
		if stated <= 0 {
			return nil, fmt.Errorf("block_size is not stated, and the stated attention_backend is not the one vLLM "+
				"selects for every layer (%s): vLLM then resolves the block size from the stated backend "+
				"(Platform.update_block_size_for_backend, vllm/platforms/interface.py:814-828@3b3ffc97), which the "+
				"block-size oracle does not run; state block_size (%s)", strings.Join(substituted, "; "),
				"https://github.com/inference-sim/inference-sim/issues/2425")
		}
		note("attention_backend_priced_as", strings.Join(substituted, "; "),
			"no registry coefficient is keyed to the stated backend's kernels: the cost model prices dense attention "+
				"from the part's pooled attention pairs, which time the backend vLLM selects when none is stated, so "+
				"these layers carry that backend's speed, not the stated one's ("+attentionBackendIssue+")")
	}
	return sel, nil
}

// flashInferNonCausalSingleTokenOnly is why FlashInfer offers a non-causal layer only single-token decode
// graphs (AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE), or "" when it offers UNIFORM_BATCH:
// FlashInferMetadataBuilder.get_cudagraph_support (vllm/v1/attention/backends/flashinfer.py:1448-1492@3b3ffc97)
// ported for use_non_causal. Decode context parallelism above 1 gives single-token graphs (:1456-1457);
// below SM90 the native decode is fa2, which graphs no non-causal query (_use_fa2_native_decode,
// :167-169; :1460-1464); and a non-causal layer is graphed as a uniform batch only on the XQA parts,
// compute capability 9.0 or the 12.x family (is_xqa_arch, :1466-1468, 1489), and there only when
// trtllm attention is not forced off (force_use_trtllm_attention, vllm/utils/flashinfer.py:910-920)
// and is supported for decode (supports_trtllm_attention, :885-907: true on the XQA parts, with
// NVIDIA's artifactory reachable and no VLLM_BATCH_INVARIANT, which the engine block does not accept),
// unless the cache is NVFP4 on 9.0 or XQA lacks the head dimension (16 to 256, a multiple of 16,
// _is_xqa_head_dim_supported, flashinfer.py:946-947; :1474-1487). headDim is the layer's KV head
// size and cache its cache dtype.
func flashInferNonCausalSingleTokenOnly(major, minor, headDim int, cache string, dcp int, useTRTLLM *bool) string {
	sm90 := major == 9 && minor == 0
	switch {
	case dcp > 1:
		return fmt.Sprintf("decode context parallelism %d", dcp)
	case major < 9:
		return "below SM90 FlashInfer decodes with fa2"
	case !sm90 && major != 12:
		return "off the XQA parts, compute capability 9.0 and 12.x"
	case useTRTLLM != nil && !*useTRTLLM:
		return "attention_config.use_trtllm_attention is false"
	case sm90 && strings.HasPrefix(cache, "nvfp4"):
		return "an NVFP4 KV cache on SM90"
	case headDim < 16 || headDim > 256 || headDim%16 != 0:
		return fmt.Sprintf("XQA lacks head dimension %d", headDim)
	}
	return ""
}

// attnQueryFor is the query one attention node makes on a pool of tensor-parallel width tp: each rank
// builds the layer with its share of the query heads and of the KV heads, a KV head replicated when tp
// exceeds them (Attention(num_heads // tp, ...), e.g. llama.py:158-219@3b3ffc97; QKVParallelLinear
// num_kv_head_replicas, vllm/model_executor/layers/linear.py:1147-1155@3b3ffc97), and a latent layer
// hands the selector its cache width, kv_lora_rank + qk_rope_head_dim (mla_attention.py:506@3b3ffc97),
// which the graph states as d_h.
func attnQueryFor(n model.Node, cap string, tp int, kv string, blockSize int, backend string) attnQuery {
	tp = max(tp, 1)
	return attnQuery{Backend: backend, Capability: cap, HeadSize: n.HeadDim,
		NumHeads: max(1, n.NumQHeads/tp), NumKVHeads: max(1, n.NumKVHeads/tp), KVCacheDType: kv,
		BlockSize: max(blockSize, 0), HasSink: n.Sinks, SlidingWindow: n.AttentionKind == model.AttentionSWA,
		UseMLA: n.AttentionKind.LatentKV(), Sparse: n.AttentionKind == model.AttentionSparseMLA}
}

// lookupAttention is the table's answer to q, or why there is none.
func lookupAttention(q attnQuery) (attnAnswer, error) {
	t, err := attentionBackends()
	if err != nil {
		return attnAnswer{}, err
	}
	a, ok := t[q.key()]
	if !ok {
		return attnAnswer{}, fmt.Errorf("vLLM's answer for this layer (head size %d, %d query and %d KV heads a rank, "+
			"cache %s, block size %d, compute capability %s) is not in the table the attention-backend oracle recorded "+
			"(core/lowering/attention_backends.json.gz, oracle/attnbackend), so the backend's validity is not modelled (%s)",
			q.HeadSize, q.NumHeads, q.NumKVHeads, q.KVCacheDType, q.BlockSize, q.Capability, attentionBackendIssue)
	}
	if len(a.Depends) == 1 && a.Depends[0] == "config_unavailable" {
		return attnAnswer{}, fmt.Errorf("vLLM's answer for this layer reads %s's config.json, which the oracle could not "+
			"read and verify (oracle/attnbackend), so it is not modelled (%s)", q.Model, attentionBackendIssue)
	}
	if len(a.Depends) > 0 {
		return attnAnswer{}, fmt.Errorf("vLLM's answer for this layer differs by %s, which a CPU cannot discover and "+
			"this build does not assume for compute capability %s (oracle/attnbackend), so it is not modelled (%s)",
			strings.Join(a.Depends, ", "), q.Capability, attentionBackendIssue)
	}
	return a, nil
}

// attentionConfigModels maps the digest of each model-keyed config of the table's domain to the model
// its rows are recorded under (attnShape).
var attentionConfigModels = sync.OnceValues(func() (map[string]string, error) {
	t, err := readAttentionTable()
	if err != nil {
		return nil, err
	}
	out := map[string]string{}
	for _, s := range append(append([]attnShape{}, t.Domain.SparseShapes...), t.Domain.MLAShapes...) {
		if s.ConfigSHA256 != "" {
			out[s.ConfigSHA256] = s.Model
		}
	}
	return out, nil
})

// attentionConfigModel is the model whose rows answer g's model-keyed layers: the one the domain records
// g's config under, or g itself when the domain does not hold its config (the lookup then names the gap).
func attentionConfigModel(g *model.Graph) string {
	if m, err := attentionConfigModels(); err == nil && g.DerivedFrom.SHA256 != "" {
		if name, ok := m[g.DerivedFrom.SHA256]; ok {
			return name
		}
	}
	return g.Name
}

// targetBackend is the backend a stated attention_backend builds the target's layer kind with, and
// whether one is stated for it.
func (s *attentionSelection) targetBackend(kind string) (string, bool) {
	if s == nil || s.Target == nil {
		return "", false
	}
	b, ok := s.Target[kind]
	return b, ok
}

// attnShape is one attention layer shape of the domain: what attnQueryFor reads of a node.
type attnShape struct {
	HeadSize      int  `json:"head_size"`
	NumQHeads     int  `json:"num_q_heads"`
	NumKVHeads    int  `json:"num_kv_heads"`
	HasSink       bool `json:"has_sink"`
	SlidingWindow bool `json:"has_sliding_window"`
	UseMLA        bool `json:"use_mla"`
	// Model is the catalog model of a model-keyed shape (sparse-MLA, or latent for the backends of
	// modelKeyed), whose config.json the backends read; ConfigSHA256 is that config's digest (the
	// graph's derived_from). The backends read nothing else of the model, so the domain holds one shape
	// per config, under one of the models that share it, and every model with that config reads its row
	// (attentionConfigModel): a model added with a config already in the catalog re-records nothing.
	Model        string `json:"model,omitempty"`
	ConfigSHA256 string `json:"config_sha256,omitempty"`
	// NonCausal and Adaptive are a non-causal drafter's layer, under adaptive verification or not
	// (attnQuery).
	NonCausal bool `json:"use_non_causal,omitempty"`
	Adaptive  bool `json:"use_adaptive_verification,omitempty"`
}

// attnDomain is domain.json: the shapes and the lists the oracle crosses them with.
type attnDomain struct {
	Shapes        []attnShape `json:"shapes"`
	Capabilities  []string    `json:"capabilities"`
	TP            []int       `json:"tp"`
	KVCacheDTypes []string    `json:"kv_cache_dtypes"`
	BlockSizes    []int       `json:"block_sizes"`
	Backends      []string    `json:"backends"`
	// The sparse-MLA layers the selector builds (the DSA family and GLM-5.3-Flash): each stated
	// backend, no automatic row (the lowering resolves that choice, sparseMLABackend).
	SparseShapes        []attnShape `json:"sparse_shapes"`
	SparseKVCacheDTypes []string    `json:"sparse_kv_cache_dtypes"`
	SparseBackends      []string    `json:"sparse_backends"`
	// MLAShapes are the latent (non-sparse) layers, each with a model of its config (attnShape), for
	// the backends whose answer reads the model's config.json (modelKeyed); the dense shapes answer
	// the others.
	MLAShapes   []attnShape `json:"mla_shapes"`
	MLABackends []string    `json:"mla_backends"`
}

// attentionQueries are the domain's queries sorted by key, as oracle/attnbackend expands them: every
// dense shape (no automatic row for a latent layer, and no model-keyed row) and every model-keyed shape
// (sparse-MLA layers, and latent layers for the backends whose answer reads the model's config), crossed
// with the capabilities, tensor-parallel widths, cache dtypes, block sizes and backends listed for it.
func attentionQueries(d attnDomain) []attnQuery {
	seen := map[string]bool{}
	var out []attnQuery
	add := func(q attnQuery) {
		if k := q.key(); !seen[k] {
			seen[k] = true
			out = append(out, q)
		}
	}
	cross := func(s attnShape, kind model.AttentionKind, kvs []string, backends []string, keyed bool) {
		n := model.Node{HeadDim: s.HeadSize, NumQHeads: s.NumQHeads, NumKVHeads: s.NumKVHeads, Sinks: s.HasSink,
			AttentionKind: kind}
		for _, c := range d.Capabilities {
			for _, tp := range d.TP {
				for _, kv := range kvs {
					for _, bs := range d.BlockSizes {
						for _, b := range backends {
							q := attnQueryFor(n, c, tp, kv, bs, b)
							q.NonCausal, q.Adaptive = s.NonCausal, s.Adaptive
							switch {
							case keyed:
								q.Model = s.Model
							case b == "" && q.UseMLA || modelKeyed(q):
								continue
							}
							add(q)
						}
					}
				}
			}
		}
	}
	for _, s := range d.Shapes {
		kind := model.AttentionGQA
		switch {
		case s.UseMLA:
			kind = model.AttentionMLA
		case s.SlidingWindow:
			kind = model.AttentionSWA
		}
		cross(s, kind, d.KVCacheDTypes, d.Backends, false)
	}
	for _, s := range d.SparseShapes {
		cross(s, model.AttentionSparseMLA, d.SparseKVCacheDTypes, d.SparseBackends, true)
	}
	for _, s := range d.MLAShapes {
		cross(s, model.AttentionMLA, d.SparseKVCacheDTypes, d.MLABackends, true)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].key() < out[j].key() })
	return out
}
