// Original to blis-vllm.

package vllm

import (
	"bytes"
	"compress/gzip"
	_ "embed"
	"encoding/json"
	"fmt"
	"io"
	"slices"
	"sort"
	"strings"
	"sync"

	"github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"
)

// BlockSizeIssue is the open issue an unresolved block_size cites (design X28).
const BlockSizeIssue = "https://github.com/inference-sim/inference-sim/issues/2425"

// DefaultBlockSize is CacheConfig.DEFAULT_BLOCK_SIZE at the pin (64): the size the platform's selection
// starts from, and the one it keeps when the attention backends accept it and prefer no other.
func DefaultBlockSize() int { return blockSizes().DefaultBlockSize }

// MaxBlockSizeTP is the widest tensor-parallel width the block-size oracle ran (its TP_WIDTHS are
// every width from 1 to 16). The per-rank head counts it feeds vLLM's selection shrink with the width, and
// a backend may accept a head count at one width and not at another, so a wider pool is refused.
const MaxBlockSizeTP = 16

// blockSizeTable is the output of the block-size oracle (oracle/blocksize/oracle.py) at the commit
// this build models (upstream.Commit). For each attention shape (BlockSizeShape: what vLLM's selection
// reads of a model, not the model's name), GPU compute capability and KV dtype it holds
// the block size vLLM resolves an unstated block_size to. A combination is resolved only if that size is the same under every
// setting of the facts a CPU cannot discover: FlashAttention 3 and 4 in the wheel, FlashInfer's
// TRTLLM kernels, and FlashMLA in the wheel. Otherwise it is refused, naming the fact.
//
// One of those facts is assumed rather than discovered: for compute capability 9.0 the oracle
// assumes vLLM's wheel ships FlashAttention 3 (oracle.ASSUMED_FACTS, with its evidence), so a
// Hopper combination resolves if the size is the same under the settings that agree with it. Such
// a combination carries the assumption in AssumedFacts, and ResolveBlockSize puts it in the
// source it returns. The assumption is about vLLM's release images, not derived from the pinned
// tree; an engine built without FlashAttention 3 is resolved wrongly.
//
// The oracle runs each combination at every tensor-parallel width from 1 to 16 (TP_WIDTHS), and a
// combination resolves only if the size is the same at all of them. The table is therefore
// valid for a tensor-parallel width up to MaxBlockSizeTP, and ResolveBlockSize refuses a wider one.
// CI regenerates the table from vLLM's own code and fails if the committed file differs.
// It is committed gzip-compressed (gzip -n -9), as the recorded table is, so the module stays under
// 100 MB (SUB-13).
//
//go:embed blocksize_table.json.gz
var blockSizeTableGz []byte

// blockSizeRecordedTable is the same oracle's output at v0.33.0 (recordedRunsCommit), the release
// the committed server logs of recorded runs come from. The two commits differ in
// CacheConfig.DEFAULT_BLOCK_SIZE, 16 there and 64 at the pin (vllm/config/cache.py:185, commit
// 732e49d44), which update_block_size_for_backend starts the selection from; the selection code is
// the same. It is read only by ResolveBlockSizeAsRecorded: a comparison value for restating measured
// runs of the releases whose default was 16 (#2678). The modelled engine sizes its blocks from the
// pin's table (blockSizeTable).
// Regenerate it with the command in oracle/README.md; CI does not, since that needs a second checkout.
// It is committed gzip-compressed (gzip -n -9), so the module stays under 100 MB (SUB-13).
//
//go:embed blocksize_table_recorded.json.gz
var blockSizeRecordedTableGz []byte

type blockSizeCombination struct {
	// Shape is the attention shape the row was run for; every model of that shape reads the row.
	Shape        BlockSizeShape `json:"shape"`
	GPU          string         `json:"gpu"`
	Capability   string         `json:"capability"`
	KVCacheDType string         `json:"kv_cache_dtype"`
	Status       string         `json:"status"`
	// Path is how the size was resolved: "selector" (the platform's attention selector per layer) or
	// "layer_backends" (the model hands the platform its own backend classes, as DeepSeek-V4 does).
	Path      string   `json:"path"`
	BlockSize int      `json:"block_size"`
	Backends  []string `json:"backends"`
	// AssumedFacts are the facts the resolution assumes, each with its evidence; empty when the
	// size is the same under every setting.
	AssumedFacts map[string]string `json:"assumed_facts"`
	ByFacts      map[string]int    `json:"by_facts"`
	Note         string            `json:"note"`
	// Speculative is the drafter a row was run with, its layers joining the target's in the
	// selection; nil for a row of the target alone.
	Speculative *blockSizeSpeculative `json:"speculative,omitempty"`
}

// blockSizeSpeculative is the drafter a speculative row was run with (oracle DRAFTERS).
type blockSizeSpeculative struct {
	Method string `json:"method"`
	// DraftShape is the drafter's layers the row was run with.
	DraftShape BlockSizeDraftShape `json:"draft_shape"`
	// AttentionBackend is speculative_config.attention_backend, nil when unstated.
	AttentionBackend *string `json:"attention_backend"`
	// AdaptiveVerification is speculative_config.enable_adaptive_verification.
	AdaptiveVerification bool `json:"adaptive_verification"`
}

// matches reports whether the row was run with the input's drafter.
func (s *blockSizeSpeculative) matches(in BlockSizeInput) bool {
	backend := ""
	if s.AttentionBackend != nil {
		backend = *s.AttentionBackend
	}
	return in.DraftShape != nil && s.Method == in.SpeculativeMethod && shapeKey(s.DraftShape) == shapeKey(*in.DraftShape) &&
		backend == in.DraftAttentionBackend && s.AdaptiveVerification == in.AdaptiveVerification
}

// blockSizeAssumption is a fact the oracle assumes for a compute capability.
type blockSizeAssumption struct {
	Value    bool   `json:"value"`
	Evidence string `json:"evidence"`
}

type blockSizeFile struct {
	VLLM string `json:"vllm"`
	// DefaultBlockSize is CacheConfig.DEFAULT_BLOCK_SIZE at VLLM, the size the selection starts from.
	DefaultBlockSize int               `json:"default_block_size"`
	Facts            map[string]string `json:"facts"`
	Replacements     []struct {
		What string `json:"what"`
		Why  string `json:"why"`
	} `json:"replacements"`
	// Assumptions are the facts assumed per compute capability.
	Assumptions map[string]map[string]blockSizeAssumption `json:"assumptions"`
	// Architectures are the ones the oracle has a rule for (oracle ARCHITECTURES): only a model of
	// one of them reads a row, since only for those does the oracle vouch that vLLM's model code builds
	// the attention layers the shape states.
	Architectures []string `json:"architectures"`
	// NotResolved are architectures the oracle does not resolve, with the reason.
	NotResolved  map[string]string      `json:"not_resolved"`
	Combinations []blockSizeCombination `json:"combinations"`
}

var (
	// Each table is parsed once, on its first use, not at start-up.
	blockSizes = sync.OnceValue(func() blockSizeFile {
		return mustLoadBlockSizes(mustGunzip(blockSizeTableGz, "blocksize_table.json.gz"), "blocksize_table.json.gz")
	})
	recordedBlockSizes = sync.OnceValue(func() blockSizeFile {
		return mustLoadBlockSizes(mustGunzip(blockSizeRecordedTableGz, "blocksize_table_recorded.json.gz"), "blocksize_table_recorded.json.gz")
	})
)

func mustGunzip(gz []byte, name string) []byte {
	z, err := gzip.NewReader(bytes.NewReader(gz))
	if err != nil {
		panic(fmt.Sprintf("vllm: %s: %v", name, err))
	}
	raw, err := io.ReadAll(z)
	if err != nil {
		panic(fmt.Sprintf("vllm: %s: %v", name, err))
	}
	return raw
}

func mustLoadBlockSizes(raw []byte, name string) blockSizeFile {
	var f blockSizeFile
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&f); err != nil {
		panic(fmt.Sprintf("vllm: %s: %v", name, err))
	}
	if _, ok := blockSizeCites[f.VLLM]; !ok || f.DefaultBlockSize <= 0 {
		panic(fmt.Sprintf("vllm: %s: recorded at vLLM %q with default block size %d, which blockSizeCites has no citations for", name, f.VLLM, f.DefaultBlockSize))
	}
	return f
}

// blockSizeCite is where, in one vLLM commit, the resolution a table row records is defined. A
// row's source cites the lines of the commit its table was recorded at, which is the pin: the
// oracle records at the pin (upstream.OracleCommit == upstream.Commit).
type blockSizeCite struct {
	release string // how the commit is named in a source
	// update is Platform.update_block_size_for_backend's phase 1, which resolves the size when none
	// is stated, starting from CacheConfig.DEFAULT_BLOCK_SIZE (defaultAt); preferred is
	// _preferred_block_size_for_backends.
	update, preferred, defaultAt string
	// mmPrefix is ModelConfig._supports_multimodal_for_mm_prefix.
	mmPrefix string
}

// recordedRunsCommit is vLLM v0.33.0, the release blocksize_table_recorded.json was taken at: the
// last whose default block size was 16, as on the releases the committed run logs and the measured
// points BlockSizeAsRecorded restates come from (#2678). It is a comparison with those releases, not
// the release the engine models.
const recordedRunsCommit = "4ba787ec9959e566d3b587a796dff07673324da5"

var blockSizeCites = map[string]blockSizeCite{
	recordedRunsCommit: {
		release:   "vLLM v0.33.0",
		update:    "vllm/platforms/interface.py:797-841@3b3ffc97",
		preferred: ":700-746",
		defaultAt: "vllm/config/cache.py:72@3b3ffc97",
		mmPrefix:  "vllm/config/model.py:1082-1104@3b3ffc97",
	},
	upstream.Commit: {
		release:   "vLLM " + upstream.Tag,
		update:    "vllm/platforms/interface.py:814-828@3b3ffc97",
		preferred: ":728-794",
		defaultAt: "vllm/config/cache.py:185@3b3ffc97",
		mmPrefix:  "vllm/config/model.py:1082-1107@3b3ffc97",
	},
}

// BlockSizeInput is what vLLM's block-size resolution depends on that BLIS knows.
type BlockSizeInput struct {
	// Model is the catalog model name, which only the messages name, and Capability the chip's
	// ComputeCapability ("9.0").
	Model, Capability string
	// Architecture is the model's architecture, and Shape its attention shape (BlockSizeShapeOf),
	// nil when its layers are not ones the oracle runs. The rows are looked up by these, not by Model.
	Architecture string
	Shape        *BlockSizeShape
	// KVCacheDType is the KV dtype that runs, "auto" when unstated.
	KVCacheDType string
	// Speculative is whether the pool's speculation adds attention layers whose backends join the
	// selection (platforms/interface.py:708-726@3b3ffc97, _find_non_ssm_backends): see
	// SpeculationAddsAttentionLayers.
	Speculative bool
	// SpeculativeMethod and DraftModel are speculative_config.method and the catalog drafter
	// (speculative_config.model, "" for the target's own speculator), which only the messages name;
	// DraftShape is the drafter's layers (BlockSizeDraftShapeOf), nil when it has none the oracle runs. DraftAttentionBackend is
	// speculative_config.attention_backend upper-cased, "" when unstated or "auto". DraftKVCacheDType is
	// speculative_config.kv_cache_dtype, "" when unstated. AdaptiveVerification is
	// speculative_config.enable_adaptive_verification. A speculative input resolves only from a row
	// the oracle ran with the same drafter.
	SpeculativeMethod, DraftModel, DraftAttentionBackend, DraftKVCacheDType string
	AdaptiveVerification                                                    bool
	DraftShape                                                              *BlockSizeDraftShape
	// ContextParallel is whether the pool shards a sequence (dcp or pcp above 1), which the
	// selector's validity filter reads (v1/attention/selector.py:175-177@3b3ffc97, use_pcp and use_dcp).
	ContextParallel bool
	// TP is the pool's tensor-parallel width; zero reads as one.
	TP int
	// Env are the pool's stated environment variables.
	Env map[string]string
	// UsesTRTLLMAttention is attention_config.use_trtllm_attention when stated.
	UsesTRTLLMAttention bool
	// MLAPrefillBackend is attention_config.mla_prefill_backend when stated.
	MLAPrefillBackend string
	// LanguageModelOnly is engine.language_model_only when true: every modality's limit is 0, so a
	// multimodal model is text-only and its attention carries no multimodal prefix.
	LanguageModelOnly bool
}

// SpeculationAddsAttentionLayers reports whether a pool's speculative_config adds attention
// layers to the model, so that their backends join the block-size selection. vLLM selects the
// size after the model and the drafter are loaded (uniproc_executor.py:71-72,
// multiproc_executor.py:889-890@3b3ffc97), from every attention layer in the static forward
// context (Platform._find_non_ssm_backends, vllm/platforms/interface.py:703-726@3b3ffc97). A
// drafter with a model loads layers into it: the EAGLE family, MTP, DFlash, DSpark and
// draft_model, whose SpeculatorConfig.speculator_class names a DraftModelSpeculator (e.g.
// vllm/v1/worker/gpu/spec_decode/eagle/config.py:36@3b3ffc97, mtp/config.py:21@3b3ffc97). The
// n-gram proposers and suffix decoding have no model to load (the model runner loads only a
// DraftModelSpeculator, vllm/v1/worker/gpu/model_runner.py:445-447@3b3ffc97; NgramGPUSpeculator and
// SuffixSpeculator are BaseSpeculators, vllm/v1/worker/gpu/spec_decode/speculator.py:74@3b3ffc97), so the selection sees
// only the target's layers. No speculation, or zero tokens, adds none. Any other method is taken
// to add layers, which refuses rather than guesses.
func SpeculationAddsAttentionLayers(method string, numSpecTokens int) bool {
	if method == "" || numSpecTokens <= 0 {
		return false
	}
	switch method {
	case "ngram", "ngram_gpu", "suffix":
		return false
	}
	return true
}

// BlockSize is a resolved block size and where it came from.
type BlockSize struct {
	Size   int
	Source string
}

// selectorEnv reports an environment variable the attention selector or a backend's validity
// check reads: VLLM_BATCH_INVARIANT (v1/attention/selector.py:173@3b3ffc97), VLLM_MLA_DISABLE (envs.py:1499),
// VLLM_KV_CACHE_LAYOUT (envs.py:1888), and the FlashAttention, FlashInfer, MLA and TRTLLM
// switches. The oracle ran with none set.
//
// The list is by name pattern and is not exhaustive. Four variables it does not match are read
// near attention, and none decides a block size: VLLM_USE_NCCL_SYMM_MEM (gates splitting
// prefill rows over TP, ampere/row_shard.py:104@3b3ffc97), VLLM_SPARSE_INDEXER_MAX_LOGITS_MB (a logits budget,
// mla/indexer.py:1653@3b3ffc97), VLLM_TRITON_USE_TD (tensor-descriptor loads inside the Triton kernel,
// triton_attn.py:590@3b3ffc97) and VLLM_USE_OINK_OPS (the rms_norm op, platforms/cuda.py:724). None of them
// enters a backend's validity check or its supported sizes.
func selectorEnv(name string) bool {
	if !strings.HasPrefix(name, "VLLM_") {
		return false
	}
	for _, k := range []string{"ATTN", "ATTENTION", "FLASH", "MLA", "TRTLLM", "KV_CACHE", "BATCH_INVARIANT"} {
		if strings.Contains(name, k) {
			return true
		}
	}
	return false
}

// ResolveBlockSize returns the block size the pinned vLLM (upstream.Commit) resolves an unstated
// block_size to. It does so for the models, GPUs and KV dtypes the block-size oracle
// (oracle/blocksize) resolves, at a tensor-parallel width up to MaxBlockSizeTP. Otherwise it
// returns an error naming why, and https://github.com/inference-sim/inference-sim/issues/2425.
//
// A model is looked up by its architecture and attention shape (BlockSizeInput.Shape), never by its
// name (design X3): a model of a shape the table holds reads that row, whatever it is called.
//
// vLLM picks the size in Platform.update_block_size_for_backend
// (vllm/platforms/interface.py:814-828@3b3ffc97). When the user did not state block_size, it calls
// _preferred_block_size_for_backends (:728-794) with CacheConfig.DEFAULT_BLOCK_SIZE, 64 at the pin
// (vllm/config/cache.py:185). One backend gives its get_preferred_block_size; several give a
// preference only if all agree on it and accept it, else the default stands; otherwise the
// smallest size they all accept is searched for.
//
// The backends are the ones the platform selects per layer (platforms/cuda.py:419-452). The answer
// therefore depends on the model's layers, the GPU's compute capability and the KV dtype. The
// oracle runs vLLM's own selection on a CPU for each combination under every setting of the facts
// it cannot discover. A combination resolves only if the size is the same under all of them.
//
// Not modelled, so refused: a hybrid model's alignment to the recurrent page (:812-816, :969) and
// the heterogeneous-KV-dtype alignment (:818-822, :855, when kv_cache_dtype_skip_layers is set),
// which apply after this size is chosen and can change it; a model that selects backends outside
// the selector; a speculative drafter the oracle did not run with the model (oracle DRAFTERS);
// context parallelism; the attention settings the oracle did not run. A table recorded at another
// commit is not read: a build that moves the pin must re-run oracle/blocksize first.
func ResolveBlockSize(in BlockSizeInput) (BlockSize, error) {
	return resolveAtCommit(blockSizes(), upstream.Commit, in)
}

func resolveAtCommit(t blockSizeFile, commit string, in BlockSizeInput) (BlockSize, error) {
	if t.VLLM != commit {
		return BlockSize{}, fmt.Errorf("block_size is not stated, and the block-size oracle's table was recorded at vLLM %s while this build models %s, "+
			"whose selection is not re-derived here; state block_size, or re-run oracle/blocksize at the pin (%s)",
			t.VLLM, commit, BlockSizeIssue)
	}
	return resolveBlockSizeFrom(t, in)
}

// ResolveBlockSizeAsRecorded is the table recorded at v0.33.0 (recordedRunsCommit) looked up,
// whatever commit the build models: the block size a measured run of a release whose default was 16
// ran with, where the pin's is 64 (#2678). The engine never sizes its blocks from it. The kernel
// model resolves it beside the pin's answer for an unstated block_size
// (kernelmodel/engine_settings.go:164), and the scoring harness restates a measured run's scenario
// with it (build/runsettings.go:84, StatedBlockSize); tests compare the oracle with the logged runs.
func ResolveBlockSizeAsRecorded(in BlockSizeInput) (BlockSize, error) {
	return resolveBlockSizeFrom(recordedBlockSizes(), in)
}

// readsRow reports whether the row c answers a model of the input's architecture and shape.
func readsRow(blockSizes blockSizeFile, c blockSizeCombination, in BlockSizeInput) bool {
	return in.Shape != nil && slices.Contains(blockSizes.Architectures, in.Architecture) && shapeKey(c.Shape) == shapeKey(*in.Shape)
}

// BlockSizeArchitectures are the architectures the pin's block-size oracle has a rule for: a model of
// another reads no row.
func BlockSizeArchitectures() []string { return slices.Clone(blockSizes().Architectures) }

// runsDrafter reports whether the table holds a row run with the input's target shape, drafter, method
// and stated draft attention backend.
func runsDrafter(blockSizes blockSizeFile, in BlockSizeInput) bool {
	for _, c := range blockSizes.Combinations {
		if c.Speculative != nil && readsRow(blockSizes, c, in) && c.Speculative.matches(in) {
			return true
		}
	}
	return false
}

func resolveBlockSizeFrom(blockSizes blockSizeFile, in BlockSizeInput) (BlockSize, error) {
	cite := blockSizeCites[blockSizes.VLLM]
	refuse := func(why string) (BlockSize, error) {
		return BlockSize{}, fmt.Errorf("block_size is not stated, and %s (%s)", why, BlockSizeIssue)
	}
	if why, ok := blockSizes.NotResolved[in.Architecture]; ok {
		return refuse(fmt.Sprintf("%s resolves it from the attention backends of the model's layers, which are not resolved for %s: %s", cite.release, in.Model, why))
	}
	switch {
	case in.TP > MaxBlockSizeTP:
		return refuse(fmt.Sprintf("tensor_parallel_size %d is wider than the %d the oracle ran, and the per-rank head counts it feeds vLLM's selection change with the width", in.TP, MaxBlockSizeTP))
	case in.Speculative && !runsDrafter(blockSizes, in):
		return refuse("a speculative drafter adds attention layers whose backends join the selection, which the oracle does not run")
	case in.Speculative && in.DraftKVCacheDType != "":
		// The drafter's layers then take that cache dtype (v1/worker/gpu/spec_decode/dflash/utils.py:33-40@3b3ffc97).
		return refuse("speculative_config.kv_cache_dtype is stated, which the oracle does not run")
	case in.ContextParallel:
		return refuse("decode or prefill context parallelism changes which backends are valid (use_pcp and use_dcp, v1/attention/selector.py:175-177@3b3ffc97, refused by a backend without PCP or DCP support, v1/attention/backend.py:364-367@3b3ffc97), which the oracle does not run")
	case in.UsesTRTLLMAttention:
		return refuse("attention_config.use_trtllm_attention is stated, which the oracle does not run")
	case in.MLAPrefillBackend != "":
		return refuse("attention_config.mla_prefill_backend is stated, which the oracle does not run")
	case in.LanguageModelOnly && in.Shape != nil && in.Shape.MMPrefixLM:
		return refuse(fmt.Sprintf("language_model_only is true, which switches off %s's multimodal-prefix attention and so changes the backends the selector may pick; the oracle ran it with multimodal inputs on (%s)", in.Model, cite.mmPrefix))
	}
	for k := range in.Env {
		if selectorEnv(k) {
			return refuse(fmt.Sprintf("%s is stated, which the attention selector reads and the oracle does not run", k))
		}
	}
	if in.Capability == "" {
		return refuse("the chip states no ComputeCapability")
	}
	for _, c := range blockSizes.Combinations {
		if c.Capability != in.Capability || c.KVCacheDType != in.KVCacheDType || !readsRow(blockSizes, c, in) {
			continue
		}
		if (c.Speculative != nil) != in.Speculative || (in.Speculative && !c.Speculative.matches(in)) {
			continue
		}
		if c.Status != "resolved" {
			return refuse(fmt.Sprintf("%s on compute capability %s with KV dtype %s is not the same under every setting of what a CPU cannot discover: %s",
				in.Model, c.Capability, c.KVCacheDType, c.Note))
		}
		var src string
		switch {
		case c.Speculative != nil:
			src = fmt.Sprintf(
				"%s resolves an unstated block_size from the attention backends it selects (%s) for %s's layers and its %s drafter %s's on compute capability %s with KV dtype %s, "+
					"since it sizes the blocks after it loads both (uniproc_executor.py:71-72, multiproc_executor.py:889-890@3b3ffc97; Platform._find_non_ssm_backends, "+
					"vllm/platforms/interface.py:708-726@3b3ffc97), starting from CacheConfig.DEFAULT_BLOCK_SIZE %d (%s): Platform.update_block_size_for_backend, %s, "+
					"_preferred_block_size_for_backends %s, backend selection platforms/cuda.py; the oracle's table, oracle/blocksize",
				cite.release, strings.Join(c.Backends, ", "), in.Model, c.Speculative.Method, in.DraftModel, c.Capability, c.KVCacheDType,
				blockSizes.DefaultBlockSize, cite.defaultAt, cite.update, cite.preferred)
		case c.Path == "layer_backends":
			src = fmt.Sprintf(
				"%s resolves an unstated block_size to the smallest size the attention backends of %s's layers all accept (%s) on compute capability %s, starting from "+
					"CacheConfig.DEFAULT_BLOCK_SIZE %d (%s): Platform.update_block_size_for_backend, %s, _preferred_block_size_for_backends %s; "+
					"the oracle's table, oracle/blocksize",
				cite.release, in.Model, strings.Join(c.Backends, ", "), c.Capability, blockSizes.DefaultBlockSize, cite.defaultAt, cite.update, cite.preferred)
		default:
			src = fmt.Sprintf(
				"%s resolves an unstated block_size from the attention backend it selects (%s) for %s on compute capability %s with KV dtype %s, starting from "+
					"CacheConfig.DEFAULT_BLOCK_SIZE %d (%s): Platform.update_block_size_for_backend, %s, _preferred_block_size_for_backends %s, backend selection platforms/cuda.py; "+
					"the oracle's table, oracle/blocksize",
				cite.release, strings.Join(c.Backends, ", "), in.Model, c.Capability, c.KVCacheDType, blockSizes.DefaultBlockSize, cite.defaultAt, cite.update, cite.preferred)
		}
		facts := make([]string, 0, len(c.AssumedFacts))
		for f := range c.AssumedFacts {
			facts = append(facts, f)
		}
		sort.Strings(facts)
		for _, f := range facts {
			src += fmt.Sprintf("; assuming %s: %s", f, c.AssumedFacts[f])
		}
		return BlockSize{Size: c.BlockSize, Source: src}, nil
	}
	return refuse(fmt.Sprintf("%s on compute capability %s with KV dtype %q is not a combination the oracle resolves", in.Model, in.Capability, in.KVCacheDType))
}
