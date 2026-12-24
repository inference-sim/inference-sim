// Original to blis-vllm.

package kernelmodel

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	latencykernel "github.com/inference-sim/inference-sim/substrate/kernel"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/lowering"
	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/v0_35"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
)

// resolvedEngine is a pool's engine block with the settings its release resolves filled in,
// and where each resolved setting came from.
type resolvedEngine struct {
	engine engineconfig.Engine
	// sources names, for each setting the release resolves, "stated" or the rule that set it:
	// gpu_memory_utilization, max_num_seqs, max_num_batched_tokens and block_size for a pool of the
	// pin (vllm.Version), and nothing for another release.
	sources map[string]string
	// extensible is the resolved enable_extensible_kv_cache: the KV cache is sized from measured
	// memory (KVMemory). It is kept beside the engine block, which stays as stated, and reported
	// in sources.
	extensible bool
	// extensibleErr is vLLM's refusal of a stated enable_extensible_kv_cache, nil when it resolves.
	extensibleErr error
	// blockSizeErr is why an unstated block_size is not resolved, naming inference-sim/inference-sim#2425; nil when
	// it is stated or resolved.
	blockSizeErr error
	// recordedBlockSize is the size an unstated block_size resolves to in the table recorded at the
	// release the committed run logs come from (core/vllm.ResolveBlockSizeAsRecorded; default 16
	// where the pin's is 64), and zero where the pool states one, the model has recurrent layers,
	// or that table does not resolve the combination (recordedBlockSizeErr says why).
	recordedBlockSize    int
	recordedBlockSizeErr error
	// mamba is the spec the model's recurrent layers build, and the block size vLLM aligns a
	// hybrid model to (planMamba); nil for a model with no recurrent layer. mambaErr is why they
	// are not mapped.
	mamba    *mambaPlan
	mambaErr error
	// skipRaised is whether kv_cache_dtype_skip_layers raised the block size over the one stated or
	// resolved (skipAlignedBlockSize), as vLLM raises CacheConfig.block_size itself, which every
	// layer and the KV manager read.
	skipRaised bool
}

// resolveEngine resolves the pool's engine settings as the pin does. For a pool of the pin
// (vllm.Version) an unstated max_num_seqs or max_num_batched_tokens takes vLLM's own default for
// the GPU (vllm.ResolveBatch, vllm/engine/arg_utils.py:3023-3123, 3235-3324@3b3ffc97). A deployment
// generated under X19 states only what the run stated, so these defaults are the engine's to
// fill, not the generator's. For another release the block is returned as stated.
func resolveEngine(in latencykernel.Inputs, e engineconfig.Engine) resolvedEngine {
	r := resolvedEngine{engine: e}
	release := in.Scenario.EngineRelease()
	if _, ok := vllm.DefaultMemoryUtilization(release, false); ok {
		// enable_extensible_kv_cache first: an unstated gpu_memory_utilization is resolved by it
		// (resolved_gpu_memory_utilization, vllm/config/cache.py:494-500@3b3ffc97), and with it on
		// the KV budget is sized from measured memory (KVMemory).
		var ext vllm.ExtensibleKVCache
		if in.Chip != nil && in.Chip.EffectivePlatform() == "xpu" {
			ext.Source = "off: vLLM's extensible KV cache is only supported on CUDA and ROCm"
			if e.EnableExtensibleKVCache != nil {
				if *e.EnableExtensibleKVCache {
					r.extensibleErr = fmt.Errorf("vllm: enable_extensible_kv_cache: it is only supported on CUDA and ROCm")
				} else {
					ext.Source = vllm.SourceStated
				}
			}
		} else {
			ext, r.extensibleErr = vllm.ResolveExtensibleKVCache(vllm.ExtensibleKVCacheInput{
				Stated:             e.EnableExtensibleKVCache,
				KVCacheMemoryBytes: e.KVCacheMemoryBytes != nil,
				Connectors:         poolConnectors(in.Deployment, in.PoolIndex),
			})
		}
		on := ext.On
		r.extensible = on
		r.sources = map[string]string{"gpu_memory_utilization": vllm.SourceStated, "enable_extensible_kv_cache": ext.Source}
		d, _ := vllm.DefaultMemoryUtilization(release, on)
		if e.GPUMemoryUtilization == 0 {
			// 0 reads as unstated: the field is a number with omitempty, and the schema says
			// "0 means unset" (core/engineconfig/validate.go:65). A negative value or one above 1
			// is not unstated, and stays what it is, for KVMemory to refuse.
			r.engine.GPUMemoryUtilization = d.Value
			r.sources["gpu_memory_utilization"] = d.Source
		}
	}
	// An unstated cache dtype is "auto", which an architecture's own hook can change on the
	// chip that runs it (GlmMoeDsaForCausalLM on SM10x: fp8_e4m3, core/rulepack/v0_35). A stated dtype is
	// never changed here. A DeepSeek-V4 or V4.1 graph is left to the kernel, which resolves that
	// packed layout itself. Every other graph is resolved here, whether it names its architecture
	// (the catalog's GLM-5 graphs do since the layer-10 pin) or is named by its config digest.
	if in.Rules != nil && in.Model != nil && !kernelResolvesCacheDType(in.Model.Global.Architecture) && (e.CacheDType == "" || e.CacheDType == "auto") {
		fam, _ := in.Chip.CapabilityMajor()
		if arch := architectureOf(in.Model); arch != "" {
			if kv := in.Rules.ResolveCacheDType(arch, fam, max(in.Deployment.Pools[in.PoolIndex].Parallel.TP, 1), "auto"); kv != "auto" {
				r.engine.CacheDType = kv
				r.sources["cache_dtype"] = "vllm/model_executor/models/config.py:190-202@3b3ffc97 changes an unstated cache dtype to " + kv +
					" for " + arch + " on compute capability " + strconv.Itoa(fam) + ".x (rules pack CacheDTypeResolutions)"
			}
		}
	}
	if release != vllm.Version {
		if hasRecurrent(in.Model) {
			r.mambaErr = fmt.Errorf("recurrent layers: their KV cache spec is mapped for vLLM %s only, and this pool runs %s",
				vllm.Version, release)
		}
		return r
	}
	pool := in.Deployment.Pools[in.PoolIndex]
	maxLen, _ := e.MaxModelLen.Stated()
	if maxLen == 0 {
		// An unstated window is the model's own, which the graph states
		// (vllm/config/model.py _get_and_verify_max_len, :2833@3b3ffc97).
		_, maxLen, _ = engineconfig.MaxModelLenWindow(in.Model)
	}
	backend := e.All2AllBackend
	if in.Rules != nil {
		backend = in.Rules.EffectiveAll2AllBackend(backend)
	}
	b := vllm.ResolveBatch(vllm.BatchInput{
		MaxNumSeqs:          e.MaxNumSeqs,
		MaxNumBatchedTokens: e.MaxNumBatchedTokens,
		DeviceMemoryBytes:   int64(in.Chip.MemoryGiB * float64(int64(1)<<30)),
		DeviceName:          in.Chip.Name,
		// current_platform.is_device_capability((12, 1)): a GB10 stays on the small tier
		// (vllm/engine/arg_utils.py:3045-3047@3b3ffc97, 2631afd3fe).
		GB10: in.Chip.ComputeCapability == "12.1",
		// use_batched_dp_moe (vllm/config/parallel.py:1020-1032@3b3ffc97; 944ec109da adds mooncake_ep).
		BatchedDPMoE: (backend == "deepep_low_latency" || backend == "nixl_ep" || backend == "mooncake_ep" || backend == "alltoall_batched") &&
			pool.Parallel.EnableExpertParallel && pool.Parallel.DP > 1,
		// The deployment schema has no performance_mode, so it is vLLM's default, balanced
		// (vllm/config/vllm.py:547@3b3ffc97).
		ThroughputMode: false,
		// The stated enable_chunked_prefill, else vLLM's default, on (core/vllm ResolveChunkedPrefill).
		ChunkedPrefill: vllm.ResolveChunkedPrefill(e.EnableChunkedPrefill),
		MaxModelLen:    maxLen,
	})
	r.engine.MaxNumSeqs, r.engine.MaxNumBatchedTokens = b.MaxNumSeqs, b.MaxNumBatchedTokens
	r.sources["max_num_seqs"] = b.MaxNumSeqsSource
	r.sources["max_num_batched_tokens"] = b.MaxNumBatchedTokensSource
	r.sources["block_size"] = vllm.SourceStated
	if hasRecurrent(in.Model) {
		// A model with recurrent layers is a hybrid (or attention-free) model: the platform aligns
		// its block size to the Mamba page instead of reading it from the attention backends
		// (Platform.update_block_size_for_backend, vllm/platforms/interface.py:797-841@3b3ffc97), and
		// the recurrent layers' spec is built with that block size.
		fam, _ := in.Chip.CapabilityMajor()
		window, _ := e.MaxModelLen.Stated()
		if window == 0 && !e.MaxModelLen.Auto() {
			_, window, _ = engineconfig.MaxModelLenWindow(in.Model)
		}
		r.mamba, r.mambaErr = planMamba(in.Model, r.engine, mambaEnv{tp: max(pool.Parallel.TP, 1),
			dcp: max(pool.Parallel.DCP, 1), pcp: max(pool.Parallel.PCP, 1), capability: fam, maxModelLen: window})
		switch {
		case r.mambaErr == nil:
			r.engine.BlockSize, r.sources["block_size"] = r.mamba.blockSize, r.mamba.source
			if e.BlockSize == r.mamba.blockSize {
				r.sources["block_size"] = vllm.SourceStated
			}
		case e.BlockSize <= 0:
			r.blockSizeErr = r.mambaErr
			delete(r.sources, "block_size")
		}
		return r
	}
	if e.BlockSize <= 0 {
		if rbs, rerr := resolveBlockSizeWith(vllm.ResolveBlockSizeAsRecorded, in, e, pool); rerr != nil {
			r.recordedBlockSizeErr = rerr
		} else {
			r.recordedBlockSize = rbs.Size
		}
		bs, err := resolveBlockSize(in, e, pool)
		if err != nil {
			r.blockSizeErr = err
			delete(r.sources, "block_size")
		} else {
			r.engine.BlockSize, r.sources["block_size"] = bs.Size, bs.Source
		}
	}
	if b, ok := skipAlignedBlockSize(in.Model, r.engine); ok {
		r.skipRaised = true
		r.engine.BlockSize, r.sources["block_size"] = b, "vllm/platforms/interface.py:951-975@3b3ffc97 raises block_size "+
			strconv.Itoa(r.engine.BlockSize)+" to "+strconv.Itoa(b)+" so the fp8 page covers a window page kept at the "+
			"model dtype by kv_cache_dtype_skip_layers (Platform._align_heterogeneous_kv_block_size)"
	}
	return r
}

// skipAlignedBlockSize is the block size Platform._align_heterogeneous_kv_block_size raises the
// engine's to under kv_cache_dtype_skip_layers (vllm/platforms/interface.py:951-975@3b3ffc97): the
// smallest multiple of max(16, block_size) whose quantized page covers a model-dtype page of the
// smallest kernel block, 16 on every GQA backend vLLM selects on CUDA (FlashInfer
// _kernel_block_sizes, flashinfer.py:678-700; FlashAttention and Triton MultipleOf(16)). ok is false
// when it keeps the block: no skip, an unquantized cache, an unresolved block, or a block already
// large enough (every one of 32 or more for FP8 beside BF16).
func skipAlignedBlockSize(g *model.Graph, e engineconfig.Engine) (int, bool) {
	if len(e.KVCacheDTypeSkipLayers) == 0 || e.BlockSize <= 0 || g == nil {
		return 0, false
	}
	quant, err := attentionElemBytes(e.CacheDType, g)
	if err != nil || quant <= 0 {
		return 0, false
	}
	auto, err := attentionElemBytes("auto", g)
	if err != nil || auto <= quant {
		return 0, false
	}
	const kmin = 16
	align := int64(max(kmin, e.BlockSize))
	b := align * ((auto*kmin + align*quant - 1) / (align * quant))
	if b <= int64(e.BlockSize) {
		return 0, false
	}
	return int(b), true
}

// blockSizeResolver is core/vllm.ResolveBlockSize, which refuses while the block-size oracle's table
// was recorded at another commit than the pin. A test replaces it to run the plumbing over the table
// as recorded.
var blockSizeResolver = vllm.ResolveBlockSize

// resolveBlockSize resolves an unstated block_size as the pin does, for the models, GPUs
// and KV dtypes the block-size oracle resolves (core/vllm.ResolveBlockSize).
func resolveBlockSize(in latencykernel.Inputs, e engineconfig.Engine, pool deployment.Pool) (vllm.BlockSize, error) {
	return resolveBlockSizeWith(blockSizeResolver, in, e, pool)
}

// resolveBlockSizeWith is resolveBlockSize through the given table's resolver.
func resolveBlockSizeWith(resolve func(vllm.BlockSizeInput) (vllm.BlockSize, error), in latencykernel.Inputs, e engineconfig.Engine, pool deployment.Pool) (vllm.BlockSize, error) {
	kv := e.CacheDType
	if kv == "" {
		kv = "auto"
	}
	if in.Rules != nil {
		// The KV dtype that runs: the release's rules resolve a requested one for the model's
		// architecture, the chip's family and the TP width (rules.EngineRules.ResolveCacheDType).
		fam, _ := in.Chip.CapabilityMajor()
		kv = in.Rules.ResolveCacheDType(architectureOf(in.Model), fam, max(pool.Parallel.TP, 1), kv)
	}
	spec := e.Speculative
	var method, draftModel, draftBackend, draftKV string
	adaptive := false
	if spec != nil {
		method, draftModel, draftKV = spec.Method, spec.DraftModel, spec.KVCacheDType
		adaptive = spec.EnableAdaptiveVerification != nil && *spec.EnableAdaptiveVerification
		// vLLM's parse of the name: "auto" in any case is unstated, any other is upper-cased
		// (vllm/config/speculative.py:1973-1980@3b3ffc97).
		if b := strings.ToUpper(spec.AttentionBackend); b != "AUTO" {
			draftBackend = b
		}
	}
	// The rows are keyed by the attention shape the graphs state, not by the model's name: the drafter's
	// layers are built non-causal as its checkpoint states (lowering.DrafterNonCausal).
	arch := architectureOf(in.Model)
	var draftShape *vllm.BlockSizeDraftShape
	if in.Draft != nil {
		if nonCausal, ok := lowering.DrafterNonCausal(in.Draft.Name); ok {
			draftShape = vllm.BlockSizeDraftShapeOf(in.Draft, nonCausal)
		}
	}
	return resolve(vllm.BlockSizeInput{
		Model:        in.Scenario.Model,
		Architecture: arch,
		Shape:        vllm.BlockSizeShapeOf(in.Model, arch),
		DraftShape:   draftShape,
		Capability:   in.Chip.ComputeCapability,
		TP:           max(pool.Parallel.TP, 1),
		KVCacheDType: kv,
		// Only a drafter with a model adds attention layers to the selection.
		Speculative: spec != nil && vllm.SpeculationAddsAttentionLayers(spec.Method, spec.NumSpecTokens),
		// The drafter, and what changes its layers' backends (dflash/utils.py:24-40@3b3ffc97).
		SpeculativeMethod:     method,
		DraftModel:            draftModel,
		DraftAttentionBackend: draftBackend,
		DraftKVCacheDType:     draftKV,
		AdaptiveVerification:  adaptive,
		ContextParallel:       max(pool.Parallel.DCP, 1) > 1 || max(pool.Parallel.PCP, 1) > 1,
		Env:                   e.Env,
		UsesTRTLLMAttention:   e.UseTRTLLMAttention != nil,
		MLAPrefillBackend:     e.MLAPrefillBackend,
		LanguageModelOnly:     e.LanguageModelOnly != nil && *e.LanguageModelOnly,
	})
}

// Engine reports the engine settings of the pool this kernel prices, as its release resolves
// them.
//
// A caller configuring a simulator needs the same block size, token budget and sequence cap
// the kernel resolved against. Otherwise the two would describe different deployments, and the
// numbers would not reveal it: a scheduler admitting 512 sequences while the kernel priced a
// 256-sequence engine.
//
// For a pool of the pin (vllm.Version) an unstated gpu_memory_utilization is vLLM's default for the
// sizing mode, 1.0 with the extensible KV cache and 0.92 without (memoryUtilizationDefaults), the
// extensible KV cache is resolved (core/vllm ResolveExtensibleKVCache), an unstated max_num_seqs or max_num_batched_tokens is vLLM's
// own default for the GPU (resolveEngine), and EngineSources says which values were stated. An
// unstated block_size is vLLM's own too, for the models, GPUs and KV dtypes the block-size oracle
// resolves (core/vllm.ResolveBlockSize); for any other it is refused, naming why and
// https://github.com/inference-sim/inference-sim/issues/2425. For another release it returns the
// deployment's own values, and refuses an unstated max_num_seqs, max_num_batched_tokens or
// block_size.
//
// The settings live on the DEPLOYMENT: engine knobs are tunable configuration chosen against
// a scenario, not part of the problem it states, so the error text says "deployment".
func (m *Model) Engine() (engineconfig.Engine, error) {
	e := m.resolved.engine
	if m.resolved.extensibleErr != nil {
		return e, m.resolved.extensibleErr
	}
	if e.BlockSize <= 0 {
		if m.resolved.blockSizeErr != nil {
			return e, fmt.Errorf("kernelmodel: deployment %w", m.resolved.blockSizeErr)
		}
		return e, fmt.Errorf("kernelmodel: deployment states no block_size")
	}
	if e.MaxNumSeqs <= 0 {
		return e, fmt.Errorf("kernelmodel: deployment states no max_num_seqs")
	}
	if e.MaxNumBatchedTokens <= 0 {
		return e, fmt.Errorf("kernelmodel: deployment states no max_num_batched_tokens")
	}
	return e, nil
}

// SkipLayersRaiseBlockSize reports whether kv_cache_dtype_skip_layers raised the block size over the
// one the deployment states (skipAlignedBlockSize). vLLM raises CacheConfig.block_size itself
// (Platform._align_heterogeneous_kv_block_size, vllm/platforms/interface.py:951-975@3b3ffc97), so the
// engine's KV manager runs the raised size, as Engine returns it, and not the stated one.
func (m *Model) SkipLayersRaiseBlockSize() bool {
	return m != nil && m.resolved.skipRaised
}

// BlockSizeAsRecorded is the block size an unstated block_size resolves to on the vLLM releases
// whose default was 16, as the oracle recorded it at core/vllm.recordedRunsCommit
// (core/vllm.ResolveBlockSizeAsRecorded).
// It returns zero when the pool states a block_size (nothing is resolved), when the model has
// recurrent layers (their alignment is not re-derived for that release), or when the recorded
// table does not resolve the combination; the error then says why, and is nil for a stated one.
// A harness scoring a run of such a release restates the point with this size instead of the
// pin's (#2678).
func (m *Model) BlockSizeAsRecorded() (int, error) {
	if m.resolved.recordedBlockSize > 0 {
		return m.resolved.recordedBlockSize, nil
	}
	return 0, m.resolved.recordedBlockSizeErr
}

// EngineSources reports where each setting Engine resolves came from: "stated", or the rule
// that set it, with its citation. It names max_num_seqs and max_num_batched_tokens for a
// pool of the pin, and nothing for a release whose settings are returned as stated.
func (m *Model) EngineSources() map[string]string {
	out := make(map[string]string, len(m.resolved.sources))
	for k, v := range m.resolved.sources {
		out[k] = v
	}
	return out
}

// kernelResolvesCacheDType says whether the kernel itself resolves an unstated cache dtype for the
// architecture: DeepSeek-V4 and V4.1 keep a packed cache whose layout the kernel owns.
func kernelResolvesCacheDType(architecture string) bool {
	return architecture == enginefacts.ArchDeepseekV4 || architecture == enginefacts.ArchDeepseekV41
}

// glmMoeDsaConfigs are the sha256 of the vendor config.json each catalog model whose
// architectures[0] is GlmMoeDsaForCausalLM was derived from (graph.yaml derived_from). The catalog
// graph of these models stated no global.architecture before the layer-10 pin and states it now;
// a graph derived from one of these configs that still states none (a copy kept by a user) is
// named by the hash, since the rules key behaviour on the architecture. TestGLMConfigHashesNameTheArchitecture checks each against the
// pinned catalog's config.json and that no other catalog model is of the class.
var glmMoeDsaConfigs = map[string]string{
	"5ea2d79d3a77fe90836c18893de00996d096cd01516b52b88c6fc18993cb4df8": "glm-5",
	"308d3ceebe7bd9c2246d20550d5b793098dd03838d1e504f8236063ae152bcae": "glm-5-nvfp4",
	"69b4e81fafca7389fa1e102046ea13aa1c6ec9ed64a9a00f2056fe402034c8ec": "glm-5.1-fp8",
	"cdd21b8a536b06387c099363df529d6bebdd4c88a890686a7bbbcc32c196f0d6": "glm-5.1-nvfp4",
	"185f93ee6d12548e16a847e279dc0c3c90b1524c970b0866b42fb545747d859a": "glm-5.2",
	"22e49334abf8562fecf70ca3292ba3f5b33f5602fb2bf10b52dd64a66cfe65ff": "glm-5.2-fp8",
	"d3783a603e5aa9cb58eff7a5d8ac9c42d83156b229efe185c72e9e2dc8444923": "glm-5.2-nvfp4",
	"3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69": "glm-5.3",
	"431f24a513b8eb7a57b103d00584547ffa1c934b9806c81b3bf996631bac6dd4": "glm-5.2-nvfp4-fp8",
	"6b60cb5262933f94354c727060ed8477bb365fb679254fc7964f83ec693fe34d": "glm-5.3-mxfp4",
}

// architectureOf is the architecture the rules key on: the graph's own, else GlmMoeDsaForCausalLM
// for a graph derived from one of glmMoeDsaConfigs.
func architectureOf(g *model.Graph) string {
	if g == nil {
		return ""
	}
	if g.Global.Architecture != "" {
		return g.Global.Architecture
	}
	if _, ok := glmMoeDsaConfigs[g.DerivedFrom.SHA256]; ok {
		return v0_35.ArchGlmMoeDsa
	}
	return ""
}

// poolConnectors are the kv_connector names pool i runs: its P/D connector, and the
// OffloadingConnector its offload tier replaces kv_connector with (kv_offloading_size,
// vllm/config/vllm.py:1279-1304@3b3ffc97).
func poolConnectors(d *deployment.Deployment, i int) []string {
	if d == nil {
		return nil
	}
	var out []string
	if t := d.PoolPDTransfer(i); t != nil && t.Connector != "" {
		out = append(out, t.Connector)
	}
	if d.PoolOffload(i) != nil {
		out = append(out, "OffloadingConnector")
	}
	return out
}
