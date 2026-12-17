// Moved from inference-sim/blis-schemas/spec/deployment/deployment.go at 70246460a379f8b1898fbf6c36a3091364118950: vLLM's engine
// block, which blis-schemas now holds unopened (deployment.EngineBlock, GOAL.md phase 2b).

// Package engineconfig is vLLM's engine configuration, the keys a deployment pool's engine:
// block states for a vLLM release: the Engine struct, its YAML decoding (Decode, Encode),
// its defaults and its release-independent field checks (Validate). blis-schemas holds the
// block unopened (deployment.EngineBlock); blis-vllm opens it here, so a simulator, a cost
// model and a validator all read one engine block the same way.
//
// It imports only blis-schemas and yaml.v3, never a rules pack or a cost model, so a cost
// model can read it and the packs can build on it.
package engineconfig

// Engine is the per-pool settings that change step time or occupancy. Values are
// held as declared, including the tri-state cases where a nil pointer means "let
// the engine decide" and the resolver reports what it decided.
type Engine struct {
	// All2AllBackend selects the MoE dispatch/combine implementation. It sets both
	// the volume basis and the cross-node scaling: an all-gather-family backend
	// moves dense per-token bytes in two ring phases, where a routed backend moves
	// top-k-selected bytes point to point.
	All2AllBackend string `yaml:"all2all_backend,omitempty"`
	// DisableCustomAllReduce mirrors the engine's own boolean. The SM-consuming
	// all-reduce kernel is used when this is false AND the layout permits it:
	// crossing a node boundary without multi-node NVLink disqualifies it whatever
	// the field says, moving the cost from SMs to the NIC. So this is a REQUEST, and
	// the resolver reports what will actually run.
	//
	// Tri-state: nil takes the engine default, which is false — the kernel is used
	// where reachable.
	DisableCustomAllReduce *bool `yaml:"disable_custom_all_reduce,omitempty"`

	// AllReduceBackend records the resolved choice where a caller wants to state it
	// directly rather than derive it. Values are "custom" and "nccl"; it is an
	// override, and a deployment that states both this and DisableCustomAllReduce in
	// conflict is rejected. It is the one key of the block with no vLLM name: the engine
	// decides it from disable_custom_all_reduce and the layout, and EngineArgs has no such
	// field. The rules packs read it (allreduce-backend-known, custom-allreduce-reachable), so
	// it stays, and TestEveryBlockKeyIsAVLLMName lists it as the exception.
	AllReduceBackend string `yaml:"allreduce_backend,omitempty"`
	// VLLMBuild names the vLLM build the pool runs (LookupBuild): empty is the pin, a name is the
	// pin plus one open vLLM PR's diff. It has no vLLM name: it says which vLLM, not how to run it.
	VLLMBuild string `yaml:"vllm_build,omitempty"`
	// CUDAGraphMode selects capture strategy, which sets the host launch term.
	CUDAGraphMode string `yaml:"cudagraph_mode,omitempty"`
	// EnforceEager is model_config.enforce_eager: vLLM sets compilation mode NONE and cudagraph
	// mode NONE whatever was stated (vllm/config/vllm.py:1951-1953, 2175-2180@3b3ffc97),
	// so no step replays a graph and none is fused by torch.compile. False is the default.
	EnforceEager bool `yaml:"enforce_eager,omitempty"`
	// MaxCUDAGraphCaptureSize is compilation_config.max_cudagraph_capture_size: the
	// largest step, in tokens, a CUDA graph is captured for. A larger step runs eager,
	// so with DSpark at K=5, where a decode step verifies 6 tokens per request, a size of
	// 64 sends every step of more than 10 decoding requests eager. Nil takes the release
	// default: one shared ladder up to min(max_num_seqs x decode query length x 2, 512) off
	// SM100, and on SM100 a prefill token grid up to 8192 beside a decode request grid up to
	// max_num_seqs (_set_cudagraph_sizes and _split_cudagraph_capture_sizes,
	// vllm/config/vllm.py:2587-3003@3b3ffc97; pack.DefaultCUDAGraphCapture). The engine caps it at
	// max_num_batched_tokens; Pack.CUDAGraphCaptureSizes resolves the sizes that run when it
	// is stated.
	//
	// A pointer, because a stated 0 is not unset: the engine refuses it.
	MaxCUDAGraphCaptureSize *int `yaml:"max_cudagraph_capture_size,omitempty"`
	// CUDAGraphCaptureSizes is compilation_config.cudagraph_capture_sizes: the exact
	// step sizes, in tokens, to capture. Nil generates them from the maximum. The engine
	// drops sizes above max_num_batched_tokens, and refuses a stated maximum that is not
	// the largest size it keeps.
	CUDAGraphCaptureSizes []int `yaml:"cudagraph_capture_sizes,omitempty"`
	// DecoderReplayCUDAGraphCaptureSizes is
	// compilation_config.decoder_replay_cudagraph_capture_sizes, the decoder-replay graph sizes
	// of a YOCO model such as DeepSeek-V4.1 (vllm/config/compilation.py:704@3b3ffc97). Nil
	// generates them from the sliding window.
	DecoderReplayCUDAGraphCaptureSizes []int `yaml:"decoder_replay_cudagraph_capture_sizes,omitempty"`
	// CustomOps is compilation_config.custom_ops: which ops run as custom kernels rather than
	// compiled ones, "all", "none", or +name / -name entries
	// (vllm/config/compilation.py:611@3b3ffc97). Nil is the engine default.
	CustomOps []string `yaml:"custom_ops,omitempty"`
	// UseTRTLLMAttention is attention_config.use_trtllm_attention: use or skip FlashInfer's
	// TRT-LLM attention backend (vllm/config/attention.py:77@3b3ffc97). Tri-state: nil
	// auto-detects.
	UseTRTLLMAttention *bool `yaml:"use_trtllm_attention,omitempty"`
	// DisableFlashInferQQuantization is attention_config.disable_flashinfer_q_quantization: with an
	// fp8 KV cache, keep FlashInfer's query at the model dtype instead of quantizing it to fp8
	// (vllm/config/attention.py:81@3b3ffc97). Nil is vLLM's default, false.
	DisableFlashInferQQuantization *bool `yaml:"disable_flashinfer_q_quantization,omitempty"`
	// AttentionBackend is attention_backend, the attention backend vLLM is told to use
	// (vllm/engine/arg_utils.py:812, AttentionConfig.backend vllm/config/attention.py:40@3b3ffc97). Empty selects automatically
	// (_get_backend_priorities, vllm/platforms/cuda.py:82-179@3b3ffc97).
	AttentionBackend string `yaml:"attention_backend,omitempty"`
	// AttentionConfigBackend is attention_config.backend, the same choice as attention_backend
	// (AttentionConfig.backend, vllm/config/attention.py:40@3b3ffc97); vLLM refuses a run that states
	// both ("attention_backend and attention_config.backend are mutually exclusive",
	// vllm/engine/arg_utils.py:2805-2814@3b3ffc97).
	AttentionConfigBackend string `yaml:"attention_config_backend,omitempty"`
	// OverrideGenerationConfig is override_generation_config, the generation parameters the server
	// applies over the model's generation config (vllm/config/model.py:386-387, 2152-2174@3b3ffc97).
	// Only max_new_tokens is a key: the server's cap on every request's output tokens.
	OverrideGenerationConfig *GenerationOverride `yaml:"override_generation_config,omitempty"`
	// EnableAutoToolChoice, ToolCallParser and ToolStrictLevel are the API server's
	// enable_auto_tool_choice, tool_call_parser and tool_strict_level (FrontendArgs,
	// vllm/entrypoints/common/cli_args.py:124,131,139@3b3ffc97), and ReasoningParser is
	// reasoning_parser (vllm/engine/arg_utils.py@3b3ffc97). They parse a request's tool calls and
	// reasoning out of its output text and, for a request that carries tools, attach a structural tag
	// to it (vllm/parser/abstract_parser.py:505-510@3b3ffc97). A simulated request carries no tools
	// and no structured-output or thinking-budget parameters, so none of them changes a step it runs
	// (core/rulepack/v0_35 TestToolAndReasoningParsersMatchSource), with one exception: on
	// BeamForCausalLM, reasoning_parser beam, or tool_call_parser beam with enable_auto_tool_choice,
	// constrains every chat request while VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT is on, which the lowering
	// prices (core/lowering beamConstrainedParser).
	EnableAutoToolChoice *bool  `yaml:"enable_auto_tool_choice,omitempty"`
	ToolCallParser       string `yaml:"tool_call_parser,omitempty"`
	ToolStrictLevel      string `yaml:"tool_strict_level,omitempty"`
	ReasoningParser      string `yaml:"reasoning_parser,omitempty"`
	// MLAPrefillBackend is attention_config.mla_prefill_backend: FLASH_ATTN, FLASHINFER or
	// TRTLLM_RAGGED (vllm/config/attention.py:84@3b3ffc97). Empty selects
	// automatically. Which names a release accepts is its rules pack's to say.
	MLAPrefillBackend string `yaml:"mla_prefill_backend,omitempty"`
	// IndexerKVDType is attention_config.indexer_kv_dtype, the sparse-attention indexer's key
	// cache dtype: "auto" (or empty) picks the model's default, bf16 for MiniMax M3 and fp8 for
	// DeepSeek's sparse indexer (vllm/config/attention.py:108-114, 281-287@3b3ffc97; its mxfp4
	// default for DeepSeek-V4 on ROCm CDNA4 is not modelled). It is
	// independent of cache_dtype.
	IndexerKVDType string `yaml:"indexer_kv_dtype,omitempty"`
	// LinearBackend is kernel_config.linear_backend, the GEMM backend of linear layers
	// (vllm/config/kernel.py:512@3b3ffc97). Empty is the engine's "auto".
	LinearBackend string `yaml:"linear_backend,omitempty"`
	// Env is the engine environment variables a deployment sets that change what the engine
	// runs, such as VLLM_FLASHINFER_ALLREDUCE_BACKEND (vllm/envs.py:248@3b3ffc97) or
	// VLLM_MARLIN_USE_ATOMIC_ADD (vllm/envs.py:208@3b3ffc97), as the launch gave them. This
	// schema checks only that each name is an environment-variable name. A consumer refuses,
	// or discloses as an assumption, every key it cannot honour; it never ignores one
	// silently.
	Env map[string]string `yaml:"env,omitempty"`
	// AsyncScheduling is tri-state: nil lets the engine resolve it through its
	// disqualifying conditions, which is what a real deployment does.
	AsyncScheduling *bool `yaml:"async_scheduling,omitempty"`
	// Frontend is the API server that renders and tokenizes each request before the
	// engine sees it: python, the default, or rust (VLLM_USE_RUST_FRONTEND=1). See
	// Frontend.
	Frontend Frontend `yaml:"frontend,omitempty"`

	// DisableCascadeAttn follows the engine default of true: cascade attention is
	// opt-in. When enabled it changes the attention primitive itself, reading a
	// shared prefix once per batch rather than once per request.
	DisableCascadeAttn *bool `yaml:"disable_cascade_attn,omitempty"`

	// EnablePrefixCaching decides whether a request may skip recomputing a prefix
	// another request already placed in the cache. It changes the WORK a prefill does,
	// not only the memory it occupies: with caching on, a matched prefix arrives as
	// already-computed tokens and only the remainder is charged, so the same prompt
	// costs a different number of scheduled tokens depending on this one field.
	//
	// A cost model cannot derive it. Whether a prefix hits depends on what else the
	// deployment served, so the engine's own setting is the only way to know whether
	// the hit was available at all.
	//
	// Tri-state: nil takes the engine default, which is TRUE in vLLM -- caching is on
	// unless disabled. A deployment that omits this therefore describes one WITH prefix
	// caching, which is why the field is a pointer: false and unstated are different
	// deployments, and a benchmark that passes --no-enable-prefix-caching cannot be
	// expressed by omission.
	//
	// The field name follows the engine's CLI flag (--enable-prefix-caching /
	// --no-enable-prefix-caching).
	EnablePrefixCaching *bool `yaml:"enable_prefix_caching,omitempty"`

	// SWABoundedReplay is CacheConfig.swa_bounded_replay, DeepSeek-V4.1's sliding-window
	// bounded replay (--swa-bounded-replay / --no-swa-bounded-replay). True keeps the
	// sliding-window cache out of prefix caching and recomputes a hit's last sliding window;
	// false lets the window cache take part in prefix caching (retained window tails).
	//
	// Tri-state: nil is the engine's resolution. vLLM defaults it to true
	// (vllm/config/cache.py:376@3b3ffc97) and turns it off under prefill context parallelism
	// without prefix caching, and on ROCm outside CDNA 3 and 4
	// (models/deepseek_v41/attention.py:632-653@3b3ffc97).
	// Only DeepSeek-V4.1 reads it.
	SWABoundedReplay *bool `yaml:"swa_bounded_replay,omitempty"`

	// EnableScaleOut is the frontend's --enable-scale-out (FrontendArgs.enable_scale_out,
	// vllm/entrypoints/common/cli_args.py:218@3b3ffc97). It does not change a step. It decides whether the
	// model server answers the router's render, derender and token-in/token-out endpoints:
	// without it (the default, false) every one returns HTTP 403 PermissionDeniedError
	// (vllm/entrypoints/scale_out/factories.py register_scale_out_api_routers), so a router that
	// asks the server to render a prompt gets no token IDs. A router's token producer therefore
	// needs it true. The engine reports the result through engine.RenderServing.
	//
	// Tri-state in form only: nil is false, vLLM's default.
	EnableScaleOut *bool `yaml:"enable_scale_out,omitempty"`

	BlockSize           int `yaml:"block_size,omitempty"`
	MaxNumBatchedTokens int `yaml:"max_num_batched_tokens,omitempty"`
	MaxNumSeqs          int `yaml:"max_num_seqs,omitempty"`
	// LongPrefillTokenThreshold is SchedulerConfig.long_prefill_token_threshold: the most
	// tokens of one prefill scheduled in a step, so a long prompt cannot take the whole
	// token budget and stall the decodes beside it. Zero, the default, leaves prefills
	// uncapped. The engine refuses one above max_model_len (vllm/config/scheduler.py
	// verify_max_model_len), and whether a request alone in the batch is exempt is a
	// release fact (rules.Pack.LongPrefillExemptsLoneRequest). The scheduler applies the cap
	// only with enable_chunked_prefill on; with it off a prompt is scheduled whole.
	//
	// The field name follows the engine's CLI flag (--long-prefill-token-threshold).
	LongPrefillTokenThreshold int `yaml:"long_prefill_token_threshold,omitempty"`
	// LongPrefillTokenThresholdAdaptive floors the long-prefill cap at a fair share of the
	// token budget, max_num_batched_tokens over the queued and running requests, when the
	// threshold is nonzero (vllm/config/scheduler.py:112@3b3ffc97). Tri-state: nil is the
	// engine default, false.
	LongPrefillTokenThresholdAdaptive *bool `yaml:"long_prefill_token_threshold_adaptive,omitempty"`
	// EnableChunkedPrefill lets a prefill be split across steps, so a waiting request whose
	// whole prompt does not fit the step's remaining token budget runs the part that fits
	// (--enable-chunked-prefill / --no-enable-chunked-prefill; SchedulerConfig default True,
	// vllm/config/scheduler.py:165@3b3ffc97). Off, such a request waits for a step that has
	// room (vllm/v1/core/sched/scheduler.py:1443@3b3ffc97), and an unstated max_num_batched_tokens
	// is raised to max_model_len (vllm/engine/arg_utils.py:3274-3279@3b3ffc97). Tri-state: nil is
	// the engine default for a causal decoder, true. vLLM refuses a stated max_num_batched_tokens
	// below max_model_len while it is off (vllm/config/scheduler.py:434-447@3b3ffc97).
	EnableChunkedPrefill *bool `yaml:"enable_chunked_prefill,omitempty"`
	// MaxNumScheduledTokens is the most tokens the scheduler may issue in a step, smaller than
	// max_num_batched_tokens where the model appends tokens to a batch, as speculative decoding
	// does (vllm/config/scheduler.py:54@3b3ffc97). Zero means unset: the engine uses
	// max_num_batched_tokens.
	MaxNumScheduledTokens int `yaml:"max_num_scheduled_tokens,omitempty"`
	// MaxNumActiveSeqs caps the requests admitted to RUNNING without shrinking max_num_seqs,
	// which also sizes the runner and graph capture (vllm/config/scheduler.py:68@3b3ffc97).
	// Zero means unset: max_num_seqs is the admission limit. The engine refuses one above
	// max_num_seqs.
	MaxNumActiveSeqs int `yaml:"max_num_active_seqs,omitempty"`
	// Watermark is the fraction of KV blocks kept free when admitting waiting or preempted
	// requests, in [0, 1) (vllm/config/scheduler.py:237@3b3ffc97). A pointer, because 0 is a
	// value the engine accepts and nil means its default (0).
	Watermark *float64 `yaml:"watermark,omitempty"`
	// DPSyncInterval is parallel_config.dp_sync_interval: the steps between a data-parallel
	// group's unfinished-request all-reduces (vllm/config/parallel.py:281@3b3ffc97, default 16).
	// It is a parallel_config field with no key in a deployment's parallel block, so a
	// deployment states it here, in the engine block, as it states the other settings the engine
	// reads. Zero means unset, the engine default of 16. Not negative.
	DPSyncInterval int `yaml:"dp_sync_interval,omitempty"`
	// PrefillScheduleInterval admits new prefills only once every N engine steps: aligned
	// across the ranks of a data-parallel group (vllm/config/scheduler.py:244@3b3ffc97; applied by
	// _should_throttle_prefills, vllm/v1/engine/core.py:2875-2882@3b3ffc97), and on an engine
	// without data parallelism deferred on every step whose executed-step count is not a multiple
	// of N (EngineCore._should_throttle_prefills, vllm/v1/engine/core.py:705-709@3b3ffc97), unless
	// the Scheduler is saturated (vllm/v1/core/sched/scheduler.py:806@3b3ffc97). Zero means
	// unset, which is the engine default of 1: no throttling. Not negative.
	PrefillScheduleInterval int `yaml:"prefill_schedule_interval,omitempty"`
	// StreamInterval is how many tokens the API server buffers before streaming them to the
	// client (vllm/config/scheduler.py:313@3b3ffc97, read by the output processor,
	// vllm/v1/engine/output_processor.py:252@3b3ffc97). It changes when a client sees tokens,
	// not what the scheduler does. Zero means unset, the engine default of 1.
	StreamInterval int `yaml:"stream_interval,omitempty"`
	// DisableHybridKVCacheManager allocates one KV size for every attention layer even when
	// they differ, such as full and sliding-window attention
	// (vllm/config/scheduler.py:223@3b3ffc97). Tri-state: nil lets the engine decide from the
	// environment and the configuration.
	DisableHybridKVCacheManager *bool `yaml:"disable_hybrid_kv_cache_manager,omitempty"`
	// LanguageModelOnly is MultiModalConfig.language_model_only (vllm/config/multimodal.py:330@3b3ffc97):
	// every modality's limit is 0 (:730-734), and a multimodal model then builds no vision tower
	// or projector, so their weights are not resident. Tri-state: nil states nothing, which is
	// vLLM's default, false. A text-only model has no MultiModalConfig and is unaffected.
	LanguageModelOnly *bool `yaml:"language_model_only,omitempty"`
	// CPUOffloadGB is UVAOffloadConfig.cpu_offload_gb (vllm/config/offload.py:23@3b3ffc97): the GiB
	// of model weights each GPU keeps in pinned host memory, read through UVA on every forward pass
	// (vllm/model_executor/offloader/uva.py). Zero is unset, the engine default: nothing offloaded.
	// Not negative.
	CPUOffloadGB float64 `yaml:"cpu_offload_gb,omitempty"`
	// MaxModelLen is the context length: omitted, auto, or a count. See MaxModelLen.
	MaxModelLen MaxModelLen `yaml:"max_model_len,omitempty"`
	// KVCacheMemoryBytes fixes the KV cache's size per GPU in bytes, instead of deriving it
	// from gpu_memory_utilization (vllm/config/cache.py:383@3b3ffc97). A run input, not an
	// engine outcome. Nil derives it; a stated value is positive.
	KVCacheMemoryBytes *int64 `yaml:"kv_cache_memory_bytes,omitempty"`
	// EnableExtensibleKVCache is CacheConfig.enable_extensible_kv_cache
	// (--[no-]enable-extensible-kv-cache, vllm/config/cache.py:392@3b3ffc97): the KV cache is sized
	// from the memory measured after warmup and CUDA graph capture, and an unstated
	// gpu_memory_utilization is 1.0 rather than 0.92. Nil is unstated: on unless something rules
	// it out (core/vllm ResolveExtensibleKVCache); false turns it off. The engine resolves it
	// (core/kernelmodel resolveEngine, reported by Model.ExtensibleKVCache and EngineSources).
	EnableExtensibleKVCache *bool `yaml:"enable_extensible_kv_cache,omitempty"`
	// DraftKVPool is CacheConfig.draft_kv_pool (--draft-kv-pool, vllm/config/cache.py:418@6cec31a2),
	// which only build pr-72024 takes (VLLMBuild; the pin refuses it, notInVLLM): a DFlash or DSpark
	// drafter's sliding-window KV gets its own block pool. vLLM's default is false.
	DraftKVPool bool `yaml:"draft_kv_pool,omitempty"`
	// DraftKVPoolCacheFraction is CacheConfig.draft_kv_pool_cache_fraction
	// (--draft-kv-pool-cache-fraction, vllm/config/cache.py:427@6cec31a2, build pr-72024 only): the
	// drafter pool's extra blocks for prefix-cached drafter KV, as a fraction of its running requests'
	// window tails. Nil is vLLM's default, 4.0 (DefaultDraftKVPoolCacheFraction); vLLM takes ge=0.
	DraftKVPoolCacheFraction *float64 `yaml:"draft_kv_pool_cache_fraction,omitempty"`
	// PrefixMatchUnit is the finest token boundary a prefix-cache hit can land on, which may
	// be finer than the KV block size where every group's block size divides by it
	// (vllm/config/cache.py:204@3b3ffc97). Zero means unset: the block size.
	PrefixMatchUnit int `yaml:"prefix_match_unit,omitempty"`
	// PrefixCacheRetentionInterval is the token interval between retained sliding-window and
	// Mamba prefix-cache checkpoints; 0 keeps only semantic checkpoints
	// (vllm/config/cache.py:289@3b3ffc97). A pointer, because 0 is the engine's default and a
	// stated value, and nil states nothing.
	PrefixCacheRetentionInterval *int `yaml:"prefix_cache_retention_interval,omitempty"`
	// KVEvents is the engine's KV-event publishing, which a router's precise prefix scorer
	// consumes. See KVEvents.
	KVEvents *KVEvents `yaml:"kv_events,omitempty"`
	// MaxLoRAs is the most distinct LoRA adapters one batch may hold; a request whose adapter
	// does not fit is skipped that step (vllm/config/lora.py:42@3b3ffc97;
	// vllm/v1/core/sched/scheduler.py:1090-1098, 1174-1185@3b3ffc97). Zero means unset, the engine default
	// of 1.
	MaxLoRAs int `yaml:"max_loras,omitempty"`
	// MaxCPULoRAs is how many LoRA adapters are kept loaded in CPU memory, an LRU set
	// (vllm/config/lora.py:58@3b3ffc97). Zero means unset: max_loras. That is the engine's own
	// reading of 0, not only this schema's: the launch path passes a non-positive
	// --max-cpu-loras as None (vllm/engine/arg_utils.py:2781-2783@3b3ffc97), which LoRAConfig
	// then sets to max_loras (vllm/config/lora.py:157-158@3b3ffc97). The engine refuses a
	// positive value below max_loras. A negative value is refused here: the CLI would read it
	// as unset, but LoRAConfig given one directly refuses it, as below max_loras, which is at
	// least 1 (vllm/config/lora.py:42,159-163@3b3ffc97), so no reading of it is safe to assume.
	MaxCPULoRAs int `yaml:"max_cpu_loras,omitempty"`

	// Quantization is the weight format the engine serves in, where it differs from
	// the format the checkpoint is stored in. A model whose config.json says bfloat16
	// can be served fp8, and the served format is what sets the weight-read bytes, the
	// compute peak and the GEMM efficiency envelope — so a deployment that omits this
	// when it set it is priced against the wrong three constants at once.
	//
	// Empty means the checkpoint's own format governs, which is the common case: a
	// checkpoint that already carries a quantization_config needs nothing here,
	// because the model graph records the format the weights are in.
	//
	// The field name follows the engine's CLI flag (--quantization).
	Quantization string `yaml:"quantization,omitempty"`
	// QuantizationConfig is --quantization-config, read with quantization "online" (quantconfig.go).
	QuantizationConfig *QuantizationConfig `yaml:"quantization_config,omitempty"`
	// KVCacheDTypeSkipLayers is --kv-cache-dtype-skip-layers (kvskip.go).
	KVCacheDTypeSkipLayers []string `yaml:"kv_cache_dtype_skip_layers,omitempty"`
	// EnableBatchShardedSampling is --enable-batch-sharded-sampling (vllm/config/parallel.py:310@3b3ffc97).
	EnableBatchShardedSampling bool `yaml:"enable_batch_sharded_sampling,omitempty"`

	// CacheDType is the KV cache format. With TP it is one of the two fields that
	// divide per-rank KV bytes, so a capacity answer is wrong without it.
	CacheDType string `yaml:"cache_dtype,omitempty"`
	// MambaCacheDType and MambaSSMCacheDType size a recurrent stack's state; the
	// second covers the SSM state alone where it differs from the convolutional one.
	MambaCacheDType    string `yaml:"mamba_cache_dtype,omitempty"`
	MambaSSMCacheDType string `yaml:"mamba_ssm_cache_dtype,omitempty"`
	// MoEBackend selects the expert-kernel backend (--moe-backend). Empty is the engine's
	// "auto". A mega-MoE backend changes more than the expert kernel: it is one of the
	// conditions under which DeepSeek-V4.1 turns on its own sequence parallelism, which
	// replaces each attention all-reduce with an all-gather and reduce-scatter pair.
	// Which names a release accepts is its rules pack's to say.
	MoEBackend string `yaml:"moe_backend,omitempty"`
	// MambaCacheMode decides whether recurrent state is fixed per sequence or
	// proportional to the context bound — a difference of three orders of magnitude,
	// and the reason a memory interface needs both a fixed and a variable term.
	MambaCacheMode string `yaml:"mamba_cache_mode,omitempty"`

	GPUMemoryUtilization float64 `yaml:"gpu_memory_utilization,omitempty"`

	// SchedulingPolicy affects which requests join a batch and whether one is
	// preempted, not what a batch costs — so a cost model reads it only to reproduce
	// a trace faithfully, and a preempted request's recompute arrives as ordinary
	// scheduled tokens on a later step.
	//
	// The field name follows the engine's CLI flag (--scheduling-policy) rather than
	// its internal config field (policy), because a deployment is written by whoever
	// launched the engine.
	SchedulingPolicy string `yaml:"scheduling_policy,omitempty"`

	DBO         *DBO         `yaml:"dbo,omitempty"`
	EPLB        *EPLB        `yaml:"eplb,omitempty"`
	Speculative *Speculative `yaml:"speculative,omitempty"`

	// EngramConfig is where DeepSeek-V4.1's Engram tables live and how they are shared.
	// It decides the residency of every model Gather whose residency_control is
	// engram_cpu_offload. Absent means the engine's defaults.
	EngramConfig *EngramConfig `yaml:"engram_config,omitempty"`

	// The decode-context-parallel knobs. Each changes what a DCP decode step costs, and
	// each is a REQUEST: the engine fills an unstated one with its default, and a model
	// may override the first two from its own configuration hook (set_dcp_defaults), so
	// the value that runs is the resolver's to report. They have no effect when dcp is 1.
	//
	// DCPCommBackend selects the collectives a DCP decode layer runs: "ag_rs" is a query
	// all-gather, an LSE all-gather and an output reduce-scatter; "a2a" replaces the last
	// two with one all-to-all. Empty takes the engine default, "ag_rs". Which names a
	// release accepts is that release's rules pack's to say.
	DCPCommBackend string `yaml:"dcp_comm_backend,omitempty"`
	// DCPQReplicate requests replicating the MLA query projection at load time, so each
	// rank materialises the full group-local head set and skips the query all-gather, at
	// the cost of computing the projection redundantly.
	//
	// Tri-state: nil lets the engine (or the model's hook) decide, which by default is
	// false.
	DCPQReplicate *bool `yaml:"dcp_q_replicate,omitempty"`
	// CPKVCacheInterleaveSize is how many consecutive tokens one DCP rank holds before
	// the next rank takes over, which sets each rank's share of a sequence: 1 stripes
	// token by token, block_size block by block.
	//
	// Zero means unstated, which is not the same request as 1 even though 1 is the
	// default. At the pin the engine core sets it to the local block size only on a NIXL or
	// MoRIIO KV-transfer instance with decode context parallelism above 1, and only when it
	// is unstated (adjust_dcp_kv_cache_interleave_size, vllm/config/vllm.py:3777-3840, and
	// _allow_auto_resolve_cp_interleave_size, vllm/engine/arg_utils.py:2678-2680@3b3ffc97). So the
	// size that runs is the resolver's to report, and stating 1 is a different request
	// from stating nothing. The deprecated dcp_kv_cache_interleave_size it replaced is
	// deliberately not carried.
	CPKVCacheInterleaveSize int `yaml:"cp_kv_cache_interleave_size,omitempty"`
	// DCPKVCacheInterleaveSize is the deprecated name cp_kv_cache_interleave_size replaced
	// (vllm/config/parallel.py:564-569@3b3ffc97). Above 1 it overrides cp_kv_cache_interleave_size
	// where the engine core resolves the interleave for a KV-transfer instance
	// (VllmConfig.adjust_dcp_kv_cache_interleave_size, vllm/config/vllm.py:3795-3806); on an engine
	// with no KV connector it changes nothing. Zero is unstated, which is the field's default of 1.
	DCPKVCacheInterleaveSize int `yaml:"dcp_kv_cache_interleave_size,omitempty"`
}

// DBO is dual-batch overlap: splitting a batch so one microbatch's communication
// hides under the other's compute. The thresholds are in total batch tokens, and
// which one applies turns on whether every request schedules the same token count.
//
// The YAML names match the engine's own flags (--enable-dbo,
// --dbo-decode-token-threshold) rather than being shortened by the nesting, because
// a deployment is written by whoever launched the engine and a renamed field makes
// them translate.
//
// The thresholds are pointers because a stated 0 and an unstated threshold are
// different launches: unstated takes the engine's default, and 0 is a value the engine
// accepts as a field and refuses at startup once dual-batch overlap is on.
type DBO struct {
	Enabled               bool `yaml:"enable_dbo"`
	DecodeTokenThreshold  *int `yaml:"dbo_decode_token_threshold,omitempty"`
	PrefillTokenThreshold *int `yaml:"dbo_prefill_token_threshold,omitempty"`
}

// EPLB is expert-parallel load balancing. NumRedundantExperts is not cosmetic: with
// EPLB enabled the EP width must divide the physical expert count, so this field
// decides whether a layout is feasible at all.
//
// NumRedundantExperts is a pointer because a stated 0 and an unstated count are different
// launches: with EPLB on, the engine replaces an unstated count with the smallest one that
// makes the expert-parallel width divide the experts (compute_eplb_num_redundant_experts,
// vllm/config/parallel.py:783, called from vllm/config/vllm.py:1730-1734@3b3ffc97),
// and refuses a stated count that does not divide.
type EPLB struct {
	Enabled             bool `yaml:"enable_eplb"`
	NumRedundantExperts *int `yaml:"num_redundant_experts,omitempty"`
	WindowSize          int  `yaml:"window_size,omitempty"`
	StepInterval        int  `yaml:"step_interval,omitempty"`
}

// RedundantExperts is the redundant expert count the engine runs with for experts routed
// experts over expert-parallel width ep: the stated count, or where none is stated, the
// smallest that makes ep divide the physical count (get_min_num_redundant_experts,
// vllm/config/parallel.py:39-41@3b3ffc97).
func RedundantExperts(stated *int, experts, ep int) int {
	if stated != nil {
		return *stated
	}
	if ep < 2 || experts <= 0 {
		return 0
	}
	return (ep - experts%ep) % ep
}

// KVEvents is vLLM's --kv-events-config: whether the engine publishes the changes to the
// set of KV blocks its prefix cache can serve, and where (vllm/config/kv_events.py:11-80@3b3ffc97).
// The router's precise prefix-cache scorer consumes the stream.
type KVEvents struct {
	EnableKVCacheEvents bool `yaml:"enable_kv_cache_events"`
	// Publisher is "null" or "zmq"; empty is the engine's resolution, zmq when events are
	// enabled.
	Publisher string `yaml:"publisher,omitempty"`
	// Topic is the topic a consumer subscribes to.
	Topic string `yaml:"topic,omitempty"`
}

// kvEventPublishers are the publishers vLLM accepts (vllm/config/kv_events.py:18@3b3ffc97).
var kvEventPublishers = map[string]bool{"null": true, "zmq": true}

// Speculative is the draft configuration. The method name is engine-version data,
// validated by a rules pack rather than by this schema.
//
// Acceptance is an input supplied by calibration (inference-sim/inference-sim#2021 B3), so
// the sampling knobs below are carried as the launch gave them and recorded, but they do not
// change which drafts a simulator accepts.
type Speculative struct {
	Method        string `yaml:"method"`
	NumSpecTokens int    `yaml:"num_spec_tokens"`
	// DraftModel names the catalog model whose graph is the drafter, where the drafter is a
	// separate checkpoint, as an EAGLE3 head is: vLLM's speculative_config.model
	// (vllm/config/speculative.py:451@3b3ffc97; https://github.com/inference-sim/blis-schemas/issues/97). Empty means the target
	// graph's own speculator.
	DraftModel string `yaml:"draft_model,omitempty"`
	// KVCacheDType is the drafter's KV cache format where it differs from the target's,
	// speculative_config.kv_cache_dtype, which overrides the draft's cache_config.cache_dtype
	// (vllm/config/speculative.py:437@3b3ffc97). Empty means the target's.
	KVCacheDType string `yaml:"kv_cache_dtype,omitempty"`
	// DraftSampleMethod is "greedy" or "probabilistic" (vllm/config/speculative.py:123,687@3b3ffc97).
	DraftSampleMethod string `yaml:"draft_sample_method,omitempty"`
	// RejectionSampleMethod is "standard", "synthetic" or "block"; vLLM also accepts "fly"
	// (vllm/config/speculative.py:122,606@3b3ffc97), which is refused as not modelled (validate.go).
	RejectionSampleMethod string `yaml:"rejection_sample_method,omitempty"`
	// AttentionBackend is speculative_config.attention_backend, the draft model's attention
	// backend (vllm/config/speculative.py:509@3b3ffc97). Empty selects automatically.
	AttentionBackend string `yaml:"attention_backend,omitempty"`
	// EnableAdaptiveVerification sizes the verification budget from per-request confidence;
	// DSpark only (vllm/config/speculative.py:629@3b3ffc97). Tri-state: nil is false.
	EnableAdaptiveVerification *bool `yaml:"enable_adaptive_verification,omitempty"`
	// SyntheticAcceptanceLength is the target mean acceptance length of synthetic rejection
	// sampling, in [1, num_spec_tokens+1]: vLLM resolves it to per-position unconditional rates
	// by the minimum-variance schedule (vllm/config/speculative.py:623-627, 644-685@3b3ffc97). It
	// is valid only with rejection_sample_method synthetic. Here it is the supplied acceptance
	// profile of the run, at the rank of the scenario's own pin (core/kernelmodel
	// AcceptanceWithEngine); the schedule is the one blis-substrate's acceptance.MinimumVarianceRates
	// derives. Nil is unstated.
	SyntheticAcceptanceLength *float64 `yaml:"synthetic_acceptance_length,omitempty"`
}

// Sample-method vocabularies of vLLM (vllm/config/speculative.py:122-123@3b3ffc97), less fly,
// which is refused by name. They are closed literals, so an unknown value is a field error rather
// than a rule.
var (
	draftSampleMethods     = map[string]bool{"greedy": true, "probabilistic": true}
	rejectionSampleMethods = map[string]bool{"standard": true, "synthetic": true, "block": true}
)

// EngramConfig mirrors the cost-bearing keys of vLLM's --engram-config
// (vllm/config/engram.py:44-110@3b3ffc97). Each is a tri-state request: nil takes the engine default.
//
// Together they decide where each table lives and how many ranks split it. A table is
// always split by hash head across the tensor-parallel ranks. When the node's
// data-parallel replicas do not share one host copy and more than one of them is on the
// node, it is split across those replicas too, tp x local-dp ways, and each lookup is
// all-gathered over them (vllm/models/deepseek_v41/nvidia/engram.py _get_shard_info).
// When they share one, each replica keeps the TP split and the node holds one copy.
//
// embedding_across_dp is not carried, so its default, false, is what runs
// (vllm/config/engram.py:56@3b3ffc97). At the pin it does reach DeepSeek-V4.1: with the tables
// on the GPU at TP 1 it widens the Engram DP group to every DP rank
// (vllm/distributed/parallel_state.py:2278-2285 and
// vllm/models/deepseek_v41/common/engram.py:1065-1073@3b3ffc97), a placement a deployment
// cannot state here.
type EngramConfig struct {
	// CPUOffload keeps the tables in pinned host memory, read over the host link through
	// UVA. Nil is the default, true. False allocates them in HBM, split the same way.
	CPUOffload *bool `yaml:"cpu_offload,omitempty"`
	// DPSharedMemory keeps one host copy of every tensor-parallel shard per node, in
	// /dev/shm, shared by the node's data-parallel replicas. Nil lets the engine decide,
	// which it does by enabling it when cpu_offload is on, use_thp is off, dp exceeds
	// one and elastic EP is off (resolve_dp_shared_memory). It then falls back to
	// splitting the table across the replicas when they are not co-located or /dev/shm
	// cannot hold it.
	DPSharedMemory *bool `yaml:"dp_shared_memory,omitempty"`
	// UseTHP backs a per-rank host table with transparent huge pages. It is carried
	// because it changes placement, not only page size: the engine refuses it with
	// dp_shared_memory, and its default resolution leaves sharing off when it is on.
	UseTHP *bool `yaml:"use_thp,omitempty"`
}

// Frontend is the API server process a pool serves through, which renders the chat
// template and tokenizes every prompt before the request reaches the engine core. vLLM
// selects it with an environment variable, not a flag: VLLM_USE_RUST_FRONTEND defaults to
// 0 (vllm/envs.py:187, 1591-1592@3b3ffc97), and only when it is set
// does `vllm serve` launch the vllm-rs binary instead of the Python API server
// (vllm/entrypoints/cli/serve.py:67@3b3ffc97). The two tokenize the same prompt at very
// different rates -- the Rust frontend loads its tokenizer through fastokens -- so the
// per-prompt-token admission time a request waits before it is scheduled depends on it.
//
//   - python, the default: the Python OpenAI server, which renders and tokenizes with the
//     HF fast tokenizer before it answers (vllm/entrypoints/openai/chat_completion/
//     serving.py:285, 378).
//   - rust: the vllm-rs frontend (rust/src/chat/src/lib.rs:364-368 prepares, then
//     generates).
type Frontend string

const (
	FrontendPython Frontend = "python"
	FrontendRust   Frontend = "rust"
)

// Valid reports whether f is a recognized frontend; empty is the default, python.
func (f Frontend) Valid() bool { return f == "" || f == FrontendPython || f == FrontendRust }

// Effective returns the frontend with its default applied.
func (f Frontend) Effective() Frontend {
	if f == "" {
		return FrontendPython
	}
	return f
}

// GenerationOverride is override_generation_config. MaxNewTokens is max_new_tokens, which vLLM renames
// max_tokens (vllm/config/model.py:2171-2174@3b3ffc97) and serving passes as override_max_tokens: a
// request's max_tokens is min(its own or the default, max_new_tokens, max_model_len - prompt)
// (vllm/entrypoints/serve/utils/api_utils.py:231-264, chat_completion/serving.py:173-179,352-360@3b3ffc97).
// The other generation parameters change what is sampled, which a simulated request's assigned output
// already fixes, and are not keys: the strict decoder refuses them. Nil is unstated; a stated 0 is a
// value (vLLM keeps any value that is not None, vllm/config/model.py:2151, 2167@3b3ffc97).
type GenerationOverride struct {
	MaxNewTokens *int `yaml:"max_new_tokens,omitempty"`
}

// DefaultDraftKVPoolCacheFraction is draft_kv_pool_cache_fraction's default,
// Field(default=4.0, ge=0) (vllm/config/cache.py:427@6cec31a2).
const DefaultDraftKVPoolCacheFraction = 4.0
