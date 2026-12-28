// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/config/vllm.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/config/scheduler.py, vllm/config/cache.py and vllm/config/lora.py (the defaults a
// launch inherits).

package vllm

import (
	"bytes"
	"fmt"
	"maps"
	"slices"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/pack"
	"github.com/inference-sim/inference-sim/substrate/contracts/check"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engine"
	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/engines/vllm/core/placement"
	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/v0_35"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// Config is the engine block of one pool, as the simulator hands it over in engine.Spec.Config.
//
// The pool's engine settings are blis-vllm's engineconfig.Engine, inline, which is what a
// scenario's engine: block holds. Two facts the scheduler needs are not engine settings and sit
// beside them:
//
//   - NumGPUBlocks is the KV cache's block count. vLLM derives it from the GPU memory left after
//     loading the model (vllm/v1/core/kv_cache_planning.py:99-138@3b3ffc97); that is a cost
//     model's answer, not this engine's, so the caller states it (#2021 B5).
//   - PipelineParallelSize is the pool's parallel.pp, which sets max_concurrent_batches with
//     async scheduling (vllm/config/vllm.py:659-666@3b3ffc97). The parallel block is not part of
//     the engine block a Spec carries, so the caller restates it here, and it must be stated: an
//     unstated one would build a one-batch engine for a pool that pipelines.
//   - MTPNextnPredictLayers is an MTP drafter's module count, the draft config's n_predict, which
//     vLLM's MTP config conversions set from the checkpoint's num_nextn_predict_layers
//     (vllm/config/speculative.py:875-1002@3b3ffc97). It sets the prefill lookahead the scheduler
//     reserves: num_speculative_tokens for multi-module MTP (min(n_predict, K) > 1), else one
//     (VllmConfig.num_prefill_lookahead_tokens, vllm/config/vllm.py:733-748; the speculator
//     configs, vllm/v1/worker/gpu/spec_decode/speculator_config.py:150-154@3b3ffc97 and
//     multi_module_mtp/config.py:15-20@3b3ffc97; use_multi_module_mtp, vllm/config/speculative.py:2132-2146
//     @3b3ffc97). use_multi_module_mtp also excludes index_share_for_mtp_iteration and MiniMax-M3's
//     MTP, which this engine does not read (the drafter is not one the factory builds with them).
//     It is the model's, not the deployment's, so the caller states it from the checkpoint's
//     config.json; an MTP drafter without it is refused.
//
// There is no model-runner setting: Model Runner V1 is removed and V2 is the only runner
// (aac1b2a4f3, #63373), so nothing resolves from use_v2_model_runner, Triton or a list of
// features V1 lacks. The env key VLLM_USE_V2_MODEL_RUNNER is read as the platform reads it
// (checkV2RunnerEnv).
type Config struct {
	engineconfig.Engine   `yaml:",inline"`
	NumGPUBlocks          int  `yaml:"num_gpu_blocks"`
	PipelineParallelSize  *int `yaml:"pipeline_parallel_size"`
	MTPNextnPredictLayers int  `yaml:"mtp_nextn_predict_layers,omitempty"`
	// DecodeContextParallelSize is the pool's parallel.dcp, restated as pipeline_parallel_size is
	// (the parallel block is not part of the engine block): the ranks that shard a full-attention
	// group's token positions (vllm/config/parallel.py:553-557@3b3ffc97). Above 1 each such
	// group's block spans block_size x dcp tokens, which the scheduler's block sizes, the pool's
	// capacity and the start-up check follow (#2599). Unstated or 1 is no sharding.
	DecodeContextParallelSize int `yaml:"decode_context_parallel_size,omitempty"`
	// DataParallelSize is the pool's parallel.dp, restated as pipeline_parallel_size is: above 1
	// the factory builds a data-parallel group of that many ranks behind one endpoint (DPGroup).
	// Unstated or 1 is one engine.
	DataParallelSize int `yaml:"data_parallel_size,omitempty"`
	// APIServerCount is vLLM's api_server_count: the API-server processes in front of a
	// data-parallel group, each a DPLBAsyncMPClient that balances the ranks with its own in-flight
	// counts scaled by this count, from its own scan start (vllm/v1/engine/core_client.py:1833-1836,
	// 1872, 1886@3b3ffc97). Requests reach the clients in turn. Unstated or 1 is one client, which
	// sees every request; vLLM's own default for an internal balancer is the group's size
	// (vllm/entrypoints/cli/serve.py:124-127@3b3ffc97), which a caller states. A single engine has
	// no balancer, so the count does not change it.
	APIServerCount int `yaml:"api_server_count,omitempty"`
	// DataParallelSizeLocal is vLLM's data_parallel_size_local: the data-parallel ranks on one
	// node (vllm/config/parallel.py:261@3b3ffc97). It sizes a hybrid balancer's front end, which
	// balances only its node's ranks. Unstated is every rank.
	DataParallelSizeLocal int `yaml:"data_parallel_size_local,omitempty"`
	// DataParallelHybridLB, DataParallelExternalLB and DataParallelMultiPortExternalLB are vLLM's
	// load-balancing flags. External (or the multi-port launcher, which starts one external rank
	// server per local rank) gives every rank its own endpoint and front end, a DPAsyncMPClient
	// that balances nothing; hybrid gives each node one endpoint whose front end, a
	// DPLBAsyncMPClient, balances that node's ranks. The router outside the engine picks the
	// endpoint (DPGroup.AddToEndpoint). See resolveDPBalancing for the flags' resolution.
	DataParallelHybridLB            bool `yaml:"data_parallel_hybrid_lb,omitempty"`
	DataParallelExternalLB          bool `yaml:"data_parallel_external_lb,omitempty"`
	DataParallelMultiPortExternalLB bool `yaml:"data_parallel_multi_port_external_lb,omitempty"`
	// MambaModel is whether the model runs vLLM's MambaModelConfig hook: a Mamba or hybrid
	// attention/Mamba model (ModelConfig.is_hybrid, vllm/config/model.py:2313-2322@3b3ffc97, or a
	// Mamba architecture, vllm/model_executor/models/config.py:2037@3b3ffc97). It is the model's,
	// not the deployment's, so the caller states it from the graph's recurrent layers. Unstated is a
	// model without recurrent layers. checkMambaCache reads it.
	MambaModel bool `yaml:"mamba_model,omitempty"`
	// MambaSSMCacheDTypeDefault is what the model's hook resolves mamba_ssm_cache_dtype "auto" to:
	// NemotronH's checkpoint value or float32 (config.py:1415-1431@3b3ffc97) and Qwen3.5's checkpoint
	// value (:1588-1601). It is the checkpoint's, so the caller states it; empty means the model's hook
	// rewrites nothing and the default stays "auto".
	MambaSSMCacheDTypeDefault string `yaml:"mamba_ssm_cache_dtype_default,omitempty"`
	// KVLayers are the model's attention layers by KV cache spec, which vLLM groups into the
	// scheduler's KV cache groups (KVGroups). Unstated is one full-attention group.
	KVLayers []KVLayerRun `yaml:"kv_layers,omitempty"`
	// DPStatsIntervalUs is how often the DP coordinator publishes the ranks' request counts to
	// the front end's load balancer: min_stats_update_interval_ms = 100
	// (vllm/v1/engine/coordinator.py:157-165, 270-272@3b3ffc97), 100000 µs unstated. A
	// behavioural test states it as a step count's worth of time.
	DPStatsIntervalUs int64 `yaml:"dp_stats_interval_us,omitempty"`
	// KVAvailableBytes is the memory one rank's KV cache was sized from, when the caller sized
	// num_gpu_blocks from memory: the start-up check then states vLLM's numbers in GiB
	// (kv_cache_planning.py:130-138@3b3ffc97). Unstated, it states them in blocks.
	KVAvailableBytes int64 `yaml:"kv_available_bytes,omitempty"`
	// KVPageBytes is the kernel's bytes for one block of every KV layer, which the caller sized
	// num_gpu_blocks from (vllmengine stagePoolsOf, KVPoolBytesPerBlock's kernelPerBlock). Stated
	// beside kv_available_bytes, it lets --draft-kv-pool (build pr-72024) re-plan the shared pool in
	// the memory the drafter's private pool leaves (draftPool).
	KVPageBytes int64 `yaml:"kv_page_bytes,omitempty"`
	// KVExtensible and KVMemoryUtilization are what the start-up check's messages read
	// (_more_kv_cache_memory_hint, kv_cache_planning.py:63-96@3b3ffc97): the resolved
	// enable_extensible_kv_cache and resolved_gpu_memory_utilization, stated by the caller that
	// sized the pool. Unstated, the messages take the hint without the extensible KV cache.
	KVExtensible        bool    `yaml:"kv_extensible,omitempty"`
	KVMemoryUtilization float64 `yaml:"kv_memory_utilization,omitempty"`
	// Placement is where the pool sits: its chip, network, layout and the node this engine is on. The
	// engine states every transfer it starts against it (engine.Transfer.Move) and builds the plan
	// those transfers are priced against from it (Plan), so a pool that can start a transfer (a P/D
	// connector or a KV offload) must state it, and a refusal says so. A pool that starts none needs
	// no placement, and its Plan is empty.
	Placement *placement.Placement `yaml:"placement,omitempty"`
	// KVTransfer is the pool's kv_transfer_config for P/D: the connector and the pool's kv_role.
	// The deployment states the connector (pd_transfer.connector) and the pool's role; a caller
	// restates them here. Unstated is no connector.
	KVTransfer *connectorConfig `yaml:"kv_transfer,omitempty"`
	// UseMLA is model_config.use_mla, the model's: vLLM's NIXL pull worker refuses a pipeline-parallel
	// hybrid layout with MLA caches (base_worker.py:839-848@3b3ffc97). The caller states it from the
	// graph. Unstated, the factory cannot tell, and a pipeline-parallel NIXL pool keeps the stricter
	// refusal (nixl.CheckWorker).
	UseMLA *bool `yaml:"use_mla,omitempty"`
	// KVOffload is the pool's KV offload connector and its CPU tier (offload.go). The deployment
	// states it (offload: connector, tiers, eviction_policy); a caller restates it here with the
	// bytes a block its memory model sizes. Unstated is no offload.
	KVOffload *offloadConfig `yaml:"kv_offload,omitempty"`
	// SchedulerCls is vLLM's scheduler_cls, the qualified name it resolves the scheduler class from
	// (vllm/config/scheduler.py:218, 328-353@3b3ffc97). The engine runs vLLM's own Scheduler or
	// AsyncScheduler, so a stated one is refused (refuseNotVisible).
	SchedulerCls string `yaml:"scheduler_cls,omitempty"`

	// statedZero names the scheduler fields the block stated as 0 (max_num_seqs,
	// max_num_batched_tokens). The settings struct reads 0 as unstated, and a block that states 0
	// is refused for vLLM's own rule (ge=1) rather than told to state the value it did state.
	// decodeConfig fills it; a Config built in Go has none.
	statedZero []string
}

// decodeConfig reads an engine block strictly: a key that is not a field is an error, as it
// is for every blis-schemas loader, so a misspelt setting can never be silently dropped.
func decodeConfig(node yaml.Node) (Config, error) {
	var c Config
	if node.Kind == 0 {
		return c, fmt.Errorf("vllm: the engine block is empty")
	}
	if err := checkStatedParallelDrafting(node); err != nil {
		return c, err
	}
	// The block is written in vLLM's own setting names (blis-vllm#93); Config decodes the Go-shaped
	// block, with the factory's own extras beside it.
	inner, err := engineconfig.FromVLLM(&node)
	if err != nil {
		return c, fmt.Errorf("vllm: engine block: %w", err)
	}
	raw, err := yaml.Marshal(inner)
	if err != nil {
		return c, fmt.Errorf("vllm: engine block: %w", err)
	}
	dec := yaml.NewDecoder(bytes.NewReader(raw))
	dec.KnownFields(true)
	if err := dec.Decode(&c); err != nil {
		return c, fmt.Errorf("vllm: engine block: %w", err)
	}
	c.statedZero = statedZeroFields(node)
	return c, nil
}

// checkStatedParallelDrafting refuses speculative_config.parallel_drafting true for a method whose
// speculator does not draft in parallel (draft_model, eagle3, ...) with vLLM's own message
// (SpeculativeConfig.__post_init__, vllm/config/speculative.py:2026-2029@3b3ffc97; sched.CheckParallelDrafting).
// vLLM checks it before any other refusal this factory makes for the method. Any other stated
// parallel_drafting stays an unknown key of the engine block (not modelled, #2487): at the pin it
// has no effect, the methods that support it always draft in parallel (:2030-2034@3b3ffc97).
func checkStatedParallelDrafting(node yaml.Node) error {
	if node.Kind != yaml.MappingNode {
		return nil
	}
	for i := 0; i+1 < len(node.Content); i += 2 {
		if node.Content[i].Value != "speculative_config" || node.Content[i+1].Kind != yaml.MappingNode {
			continue
		}
		var sc struct {
			Method           string `yaml:"method"`
			ParallelDrafting *bool  `yaml:"parallel_drafting"`
		}
		if err := node.Content[i+1].Decode(&sc); err != nil || sc.ParallelDrafting == nil {
			return nil // the strict decoder reports a malformed block
		}
		if err := sched.CheckParallelDrafting(sched.SpecOptions{Method: sc.Method,
			ParallelDrafting: *sc.ParallelDrafting}); err != nil {
			return fmt.Errorf("vllm: speculative_config: %w (vllm/config/speculative.py:2026-2029@3b3ffc97)", err)
		}
	}
	return nil
}

// statedZeroFields lists the scheduler fields a block states as 0, which the decoded integer
// cannot tell from a field left out.
func statedZeroFields(node yaml.Node) []string {
	var zero []string
	if node.Kind != yaml.MappingNode {
		return nil
	}
	for i := 0; i+1 < len(node.Content); i += 2 {
		key, val := node.Content[i].Value, node.Content[i+1]
		if key != "max_num_seqs" && key != "max_num_batched_tokens" {
			continue
		}
		var n int
		if val.Tag == "!!int" && val.Decode(&n) == nil && n == 0 {
			zero = append(zero, key)
		}
	}
	return zero
}

// settings are a Config resolved into the scheduler's and engine core's inputs.
type settings struct {
	sched     sched.Config
	queueSize int
	// layout is what the offloading connector's layout gates read (offloadLayout).
	layout offloadLayoutFacts
	// connector is the pool's P/D connector, nil for none; pp is pipeline_parallel_size, which
	// vLLM's NIXL worker checks it against.
	connector *connectorConfig
	pp        int
	// useMLA is Config.UseMLA (nil: unstated); disableHybrid is disable_hybrid_kv_cache_manager.
	// The NIXL worker's pipeline-parallel refusals read both (pdLayout).
	useMLA        *bool
	disableHybrid bool
	// offload is the pool's KV offload, nil for none; specMethod the drafter's method.
	offload    *offloadConfig
	specMethod string
	// placement is where the pool sits, nil when the caller states none (Config.Placement).
	placement *placement.Placement
	// dp is the data-parallel group: ranks (1 for one engine), the sync interval, the
	// coordinator's publish interval and the prefill throttle interval.
	dp dpSettings
	// hashSeed is PYTHONHASHSEED when the deployment sets it (nil: unset), which roots every
	// request's block-hash chain (resolve_none_hash_seed, vllm/v1/core/kv_cache_utils.py:115-130
	// @3b3ffc97). It changes the hashes a KV-event stream publishes, never which blocks hit.
	hashSeed *string
	// maxCPULoRAs is the capacity of the worker's adapter cache (max_cpu_loras, resolved); 0 when LoRA is off.
	maxCPULoRAs int
	// kvCapacity is the KV cache size the engine core logs at start-up (kv.KVCapacity), the
	// pool's tokens at max_model_len.
	kvCapacity kv.Capacity
	// servesRender is whether the model server answers the router's render endpoints: the
	// frontend's --enable-scale-out (Engine.EnableScaleOut), false by default. vLLM's
	// register_scale_out_api_routers answers every render, derender and token-in/token-out route
	// with HTTP 403 unless it is set or the server runs in a dedicated token-only mode, which
	// this engine does not model (tokens_only stays refused).
	servesRender bool
	// overrideMaxTokens is override_generation_config.max_new_tokens, 0 when unstated.
	overrideMaxTokens int
}

// dpSettings are a data-parallel group's settings.
type dpSettings struct {
	ranks, syncInterval, prefillInterval int
	statsIntervalUs                      int64
	// clients is the number of load-balancing clients (api_server_count), at least 1.
	clients int
	// balancing is how the ranks are exposed (dpInternal, dpHybrid or dpExternal) and local the
	// ranks behind one endpoint: every rank for internal, the node's for hybrid, one for external.
	balancing string
	local     int
}

// The data-parallel balancing modes the engine runs (vllm/v1/engine/core_client.py:169-180@3b3ffc97
// for the client each makes).
const (
	dpInternal = "internal"
	dpHybrid   = "hybrid"
	dpExternal = "external"
)

// resolveDPBalancing is EngineArgs.create_engine_config's resolution of the load-balancing flags
// for a group of dp ranks (vllm/engine/arg_utils.py:2435-2444, 2499-2590@3b3ffc97) and
// make_async_mp_client's choice of client. The group is the whole data-parallel deployment: a
// rank's own --data-parallel-rank or --data-parallel-start-rank only says which pod runs it.
//   - hybrid and external together are refused;
//   - external, or the multi-port launcher that starts external rank servers, runs one rank per
//     endpoint, and a stated data_parallel_size_local other than 1 is refused;
//   - hybrid needs data_parallel_size_local, runs as external when it is 1, and as internal when
//     it is every rank;
//   - a group of one rank has no balancer.
func resolveDPBalancing(c Config, dp int) (mode string, local int, err error) {
	external := c.DataParallelExternalLB || c.DataParallelMultiPortExternalLB
	if c.DataParallelSizeLocal < 0 {
		return "", 0, fmt.Errorf("vllm: data_parallel_size_local %d: it counts ranks and is not negative", c.DataParallelSizeLocal)
	}
	if c.DataParallelHybridLB && external {
		return "", 0, fmt.Errorf("vllm: data_parallel_hybrid_lb and data_parallel_external_lb cannot be enabled together; " +
			"vLLM refuses the pair (arg_utils.py:2435-2442@3b3ffc97)")
	}
	if dp <= 1 {
		return dpInternal, 1, nil
	}
	local = c.DataParallelSizeLocal
	switch {
	case external:
		if local != 0 && local != 1 {
			return "", 0, fmt.Errorf("vllm: an external data-parallel rank requires data_parallel_size_local 1; got %d "+
				"(arg_utils.py:2528-2534@3b3ffc97)", local)
		}
		return dpExternal, 1, nil
	case c.DataParallelHybridLB && local == 0:
		return "", 0, fmt.Errorf("vllm: data_parallel_hybrid_lb requires data_parallel_size_local, the ranks on each node " +
			"(arg_utils.py:2579-2584@3b3ffc97)")
	case c.DataParallelHybridLB && local == 1:
		return dpExternal, 1, nil // not eligible with one rank per node: vLLM switches to external
	case c.DataParallelHybridLB && local < dp:
		if dp%local != 0 {
			return "", 0, fmt.Errorf("vllm: data_parallel_size %d is not a whole number of nodes of data_parallel_size_local %d: "+
				"each hybrid front end balances the same number of ranks", dp, local)
		}
		return dpHybrid, local, nil
	}
	return dpInternal, dp, nil // hybrid with every rank local disables itself
}

// maxModelLenIssue is the open issue an unstated max_model_len cites (design X28).
const maxModelLenIssue = "https://github.com/inference-sim/inference-sim/issues/2625"

// resolve turns an engine block into the scheduler configuration vLLM would run, or
// refuses it. A setting that changes scheduling and that this engine does not model is refused
// rather than ignored (refuseUnmodelled): a run that drops one would still produce numbers, and
// nothing would say they describe another engine. Settings that change only step time or
// memory (backends, graph modes, quantization, memory utilization, cache dtypes) are the
// caller's Pricer's and pass through unread.
func resolve(c Config) (settings, error) {
	var s settings
	e := c.Engine
	// Code BLIS does not have is refused first: the reason takes precedence (design §11.4).
	if err := refuseNotVisible(c); err != nil {
		return s, err
	}
	if err := refuseUnmodelled(e); err != nil {
		return s, err
	}
	if err := checkAllocatorWithConnector(c); err != nil {
		return s, err
	}
	if c.NumGPUBlocks < 2 {
		// One block is the null block (vllm/v1/core/block_pool.py:164-165@3b3ffc97); with
		// none left vLLM refuses to start (kv_cache_planning.py:107-112@3b3ffc97).
		return s, fmt.Errorf("vllm: num_gpu_blocks %d leaves no block for KV: the caller sizes the cache, "+
			"as vLLM sizes it from the memory left after the model loads", c.NumGPUBlocks)
	}
	if c.PipelineParallelSize == nil || *c.PipelineParallelSize < 1 {
		// The pool's parallel.pp is not in the engine block, and it changes how many batches
		// vLLM keeps in flight (vllm/config/vllm.py:659-666@3b3ffc97), so it is not assumed.
		return s, fmt.Errorf("vllm: pipeline_parallel_size must be stated, at least 1: it is the pool's parallel.pp, " +
			"which is not in the engine block, and it sets max_concurrent_batches (vllm/config/vllm.py:659-666@3b3ffc97)")
	}
	pp := *c.PipelineParallelSize

	blockSize := e.BlockSize
	if blockSize <= 0 {
		// CacheConfig.block_size defaults to None, which the platform resolves from the
		// attention backends (vllm/config/cache.py:188-190@3b3ffc97;
		// vllm/platforms/interface.py:729-828@3b3ffc97): a fact of the model and the GPU, not
		// of the deployment, so the caller states it.
		return s, fmt.Errorf("vllm: block_size must be stated; vLLM resolves an unstated one from the " +
			"attention backends of the model and GPU, which the caller knows")
	}
	maxLen, ok := e.MaxModelLen.Stated()
	if !ok {
		// An unstated or auto window is the model's own, or one fitted to memory
		// (vllm/config/model.py@3b3ffc97); either is the caller's to resolve. The engine will
		// resolve an unstated one from the graph's context window, with the model values moved
		// into graph fields (https://github.com/inference-sim/inference-sim/issues/2625).
		return s, fmt.Errorf("vllm: max_model_len must be stated; an unstated or auto window is the model's "+
			"or the memory's, which the caller resolves (%s)", maxModelLenIssue)
	}
	// vLLM refuses to start when the KV cache cannot hold one max_model_len sequence: a
	// full-attention group needs cdiv(max_model_len, block_size) blocks
	// (SingleTypeKVCacheManager.max_allocated_blocks_per_request, vllm/v1/core/single_type_kv_cache_manager.py:121-141@3b3ffc97),
	// checked against the blocks left beside the null block
	// (vllm/v1/core/kv_cache_planning.py:1426-1447, 99-138@3b3ffc97). A request the cache could
	// never hold would otherwise wait for ever.
	// A model stating its KV layers is checked over its KV cache groups instead, with vLLM's own
	// message (checkKVLayersFit, check_enough_kv_cache_memory): a hybrid model's groups share the
	// pool, so one full-attention group's need is not the whole of it.
	// Under decode context parallelism the block spans block_size x dcp tokens: the spec divides
	// max_model_len by dcp first (SingleTypeKVCacheManager.max_allocated_blocks_per_request,
	// vllm/v1/core/single_type_kv_cache_manager.py:121-141@3b3ffc97), cdiv(cdiv(L, dcp), block_size) =
	// cdiv(L, block_size x dcp). The scheduler's pool holds the same spans (kv.Options.DCP), so a
	// request this check lets through fits.
	span := blockSize * max(c.DecodeContextParallelSize, 1)
	if need := (maxLen + span - 1) / span; len(c.KVLayers) == 0 && need > c.NumGPUBlocks-1 {
		return s, fmt.Errorf("vllm: num_gpu_blocks %d cannot hold one max_model_len %d sequence (%d blocks of %d "+
			"beside the null block), which vLLM refuses at startup (vllm/v1/core/kv_cache_planning.py:1443-1447@3b3ffc97)",
			c.NumGPUBlocks, maxLen, need, span)
	}
	seqs, budget := e.MaxNumSeqs, e.MaxNumBatchedTokens
	if len(c.statedZero) > 0 {
		// A stated 0 is not an unstated value: vLLM's SchedulerConfig refuses it (ge=1).
		return s, fmt.Errorf("vllm: %s is stated as 0, below the minimum of 1, which vLLM refuses "+
			"(vllm/config/scheduler.py:47,61@3b3ffc97, ge=1)", strings.Join(c.statedZero, " and "))
	}
	if seqs == 0 || budget == 0 {
		// SchedulerConfig's own defaults, 128 and 2048, are "mainly for convenience when testing"
		// (vllm/config/scheduler.py:46-65@3b3ffc97); vllm serve resolves unstated values from the
		// usage context and the GPU's memory (vllm/engine/arg_utils.py:3023-3123, 3235-3324@3b3ffc97; ResolveBatch),
		// which the caller knows, so they must be stated rather than guessed.
		return s, fmt.Errorf("vllm: max_num_seqs and max_num_batched_tokens must be stated (got %d and %d); vllm "+
			"serve resolves unstated ones from the usage context and the GPU (vllm/engine/arg_utils.py:3235-3324@3b3ffc97)",
			seqs, budget)
	}
	// The scheduler fields' own bounds (vllm/config/scheduler.py:47,54,61,68,104@3b3ffc97; ge=1, or
	// ge=0 for the long-prefill threshold), and max_loras's (vllm/config/lora.py:42@3b3ffc97). Zero
	// means unset where the field is optional.
	for _, f := range []struct {
		name  string
		value int
	}{{"max_num_seqs", seqs}, {"max_num_batched_tokens", budget}, {"max_num_scheduled_tokens", e.MaxNumScheduledTokens},
		{"max_num_active_seqs", e.MaxNumActiveSeqs}, {"long_prefill_token_threshold", e.LongPrefillTokenThreshold},
		{"max_loras", e.MaxLoRAs}} {
		if f.value < 0 {
			return s, fmt.Errorf("vllm: %s %d is negative, which vLLM refuses (vllm/config/scheduler.py:47-104@3b3ffc97, "+
				"vllm/config/lora.py:42@3b3ffc97)", f.name, f.value)
		}
	}
	if budget < seqs {
		return s, fmt.Errorf("vllm: max_num_batched_tokens %d is below max_num_seqs %d, which vLLM refuses "+
			"(vllm/config/scheduler.py:448-452@3b3ffc97)", budget, seqs)
	}
	policy := sched.FCFS
	switch e.SchedulingPolicy {
	case "", "fcfs":
	case "priority":
		policy = sched.Priority
	default:
		return s, fmt.Errorf("vllm: scheduling_policy %q; vLLM 3b3ffc97 accepts fcfs and priority "+
			"(vllm/config/scheduler.py:20@3b3ffc97)", e.SchedulingPolicy)
	}
	watermark := 0.0
	if e.Watermark != nil {
		watermark = *e.Watermark
	}
	if !(watermark >= 0 && watermark < 1) { // also refuses NaN, which fails every comparison
		return s, fmt.Errorf("vllm: watermark %v is outside [0, 1) (vllm/config/scheduler.py:237@3b3ffc97)", watermark)
	}
	if e.MaxNumActiveSeqs > seqs {
		return s, fmt.Errorf("vllm: max_num_active_seqs %d is above max_num_seqs %d, which vLLM refuses "+
			"(vllm/config/scheduler.py:68@3b3ffc97)", e.MaxNumActiveSeqs, seqs)
	}
	if e.LongPrefillTokenThreshold > maxLen {
		return s, fmt.Errorf("vllm: long_prefill_token_threshold %d is above max_model_len %d, which vLLM "+
			"refuses (vllm/config/scheduler.py verify_max_model_len@3b3ffc97)", e.LongPrefillTokenThreshold, maxLen)
	}

	spec := sched.Spec{}
	method := ""
	if sp := e.Speculative; sp != nil && sp.NumSpecTokens > 0 {
		method = sp.Method
		if !specMethodModelled(method) {
			// draft_model's numbers come from its speculator config (StandaloneARSpeculatorConfig:
			// lookahead K, one draft slot; vllm/v1/worker/gpu/spec_decode/standalone_ar/config.py:20-27
			// @3b3ffc97), but tier 2 does not diff-test it, nor the other methods.
			return s, fmt.Errorf("vllm: speculative method %q is not built by this factory; it builds eagle, "+
				"eagle3, mtp, dflash, dspark and ngram, whose scheduler numbers the engine block fully states (docs/feature-matrix.md)", method)
		}
		if method == "mtp" && c.MTPNextnPredictLayers < 1 {
			// The prefill lookahead depends on the drafter checkpoint's layer count
			// (vllm/config/vllm.py:733-748; vllm/v1/worker/gpu/spec_decode/multi_module_mtp/config.py:15-20@3b3ffc97), which only its config.json holds.
			return s, fmt.Errorf("vllm: an mtp drafter needs mtp_nextn_predict_layers, its checkpoint's " +
				"num_nextn_predict_layers, which sets the prefill lookahead (vllm/config/vllm.py:733-748@3b3ffc97)")
		}
		spec = sched.ResolveSpec(sched.SpecOptions{Method: method, NumTokens: sp.NumSpecTokens,
			NextnPredictLayers: c.MTPNextnPredictLayers})
	}

	if err := checkV2RunnerEnv(c); err != nil {
		return s, err
	}
	if e.SWABoundedReplay != nil && !*e.SWABoundedReplay {
		// CacheConfig.swa_bounded_replay: true (vllm/config/cache.py:376@3b3ffc97). False makes
		// DeepSeek-V4.1's sliding-window MLA specs prefix-cacheable with no replay window
		// (SlidingWindowManager.prefix_cacheable and prefix_replay_tokens over Params.bounded_replay,
		// vllm/v1/core/single_type_kv_cache_manager.py:1083-1093@3b3ffc97), which is also the layout prefill context
		// parallelism without prefix caching and ROCm force
		// (vllm/models/deepseek_v41/attention.py:632-653@3b3ffc97). It is carried
		// by the layers: each kv_layers run states its own bounded_replay, which the host sets
		// from this flag, and the groups, the pool and the lookup follow the runs. A run that
		// still states a bounded replay contradicts the flag.
		for _, r := range c.KVLayers {
			if r.BoundedReplay {
				return s, fmt.Errorf("vllm: swa_bounded_replay is false but a %s run in kv_layers states "+
					"bounded_replay: the layers of a deployment without bounded replay state none", r.Spec)
			}
		}
	}
	// The V2 runner, the only one, runs DSpark and takes async scheduling with any drafter and with
	// PP: the V1 runner's refusals of DSpark and adaptive verification and its async drafter and PP
	// incompatibilities are gone (aac1b2a4f3, vllm/config/vllm.py:1852-1891@3b3ffc97).
	if err := checkAdaptiveVerification(e, pp); err != nil {
		return s, err
	}
	async := resolveAsync(e.AsyncScheduling)
	if err := engine.CheckConfig(pp); err != nil {
		return s, fmt.Errorf("vllm: %w", err)
	}
	// max_concurrent_batches is pp + async_scheduling_depth - 1 with async scheduling, else pp
	// (vllm/config/vllm.py:659-666@3b3ffc97). The engine block has no async_scheduling_depth key,
	// so it is its default 2 (vllm/config/scheduler.py:304@3b3ffc97): pp + 1.
	queue := engine.MaxConcurrentBatches(pp, async)
	// Async scheduling with a drafter runs the AsyncScheduler's placeholder drafts
	// (async_scheduler.py:18-62@3b3ffc97), diff-tested with MTP, DFlash and DSpark against vLLM's own
	// EngineCore through the batch queue (core/engine/testdata/golden/t3-async-mtp*.json,
	// t3-async-dflash.json, t3-async-dspark.json, t3-async-ngram.json). The runner takes any drafter with it, ngram
	// included, stated or resolved on.
	// max_concurrent_batches > 1 runs vLLM's batch queue: the adapter keeps step_with_batch_queue's
	// loop state (an empty schedule occupies a slot, a full queue blocks on the oldest batch, and a
	// blocked step schedules nothing until that batch completes; vllm/v1/engine/core.py:774-900@3b3ffc97;
	// core/engine.Core.StepBegin).

	s.servesRender = e.EnableScaleOut != nil && *e.EnableScaleOut
	if o := e.OverrideGenerationConfig; o != nil {
		// A stated value below 1 becomes every request's max_tokens (get_max_tokens takes the min of
		// the values that are not None, vllm/entrypoints/serve/utils/api_utils.py:231-264@3b3ffc97),
		// and SamplingParams refuses each request (vllm/sampling_params.py:731-733@3b3ffc97).
		if n := o.MaxNewTokens; n != nil && *n < 1 {
			return settings{}, fmt.Errorf("vllm: override_generation_config.max_new_tokens %d: vLLM refuses every request "+
				"it caps with \"max_tokens must be at least 1, got %d.\" (vllm/sampling_params.py:731-733@3b3ffc97)", *n, *n)
		}
		if n := o.MaxNewTokens; n != nil {
			s.overrideMaxTokens = *n
		}
	}
	prefixCaching := e.EnablePrefixCaching == nil || *e.EnablePrefixCaching
	if err := checkMambaCache(c, prefixCaching); err != nil {
		return settings{}, err
	}
	chunked := ResolveChunkedPrefill(e.EnableChunkedPrefill)
	maxLoRAs := 0
	if e.MaxLoRAs > 0 {
		maxLoRAs = e.MaxLoRAs
	}
	// The engine's block size is passed: layers of unequal pages are unified against it (kv.unifyPageSizes).
	dflash := DFlashManager(method, spec, queue)
	groupOpts := kv.GroupOptions{DisableHybrid: e.DisableHybridKVCacheManager != nil && *e.DisableHybridKVCacheManager,
		BlockSize: blockSize, DFlash: dflash}
	var groups []kv.Group
	var err error
	draftBlocks := 0
	if e.DraftKVPool {
		// --draft-kv-pool (build pr-72024): the drafter's window grouped in its own pool, apart from
		// the target's layers, and the shared pool planned in the memory that pool leaves (draftPool).
		var dp draftPoolPlan
		if dp, err = draftPool(c, groupOpts, draftPoolInput{seqs: seqs, budget: budget, queue: queue, maxLen: maxLen,
			blockSize: blockSize, prefillLookahead: spec.PrefillLookahead, pp: pp, dflash: dflash}); err != nil {
			return settings{}, err
		}
		groups, draftBlocks, c = dp.groups, dp.draftBlocks, dp.shared
	} else if groups, err = KVGroupsWith(c.KVLayers, groupOpts); err != nil {
		return settings{}, err
	}
	if err := checkKVLayersFit(c, blockSize, maxLen, queue*budget, spec.PrefillLookahead, method, dflash); err != nil {
		return settings{}, err
	}
	if s.kvCapacity, err = kvCapacityOf(c, blockSize, maxLen, queue*budget, spec.PrefillLookahead, method, dflash); err != nil {
		return settings{}, err
	}
	if err := checkChunkedPrefill(c, chunked, chunkedInput{prefixCaching: prefixCaching, maxModelLen: maxLen,
		budget: budget, groups: groups, method: method, pp: pp}); err != nil {
		return settings{}, err
	}
	s.sched = sched.Config{
		MaxNumSeqs:                seqs,
		MaxNumActiveSeqs:          e.MaxNumActiveSeqs,
		MaxNumBatchedTokens:       budget,
		MaxNumScheduledTokens:     e.MaxNumScheduledTokens,
		LongPrefillTokenThreshold: e.LongPrefillTokenThreshold,
		LongPrefillAdaptive:       e.LongPrefillTokenThresholdAdaptive != nil && *e.LongPrefillTokenThresholdAdaptive,
		// enable_chunked_prefill defaults to true (vllm/config/scheduler.py:165@3b3ffc97); the
		// stated value stands (ResolveChunkedPrefill, checkChunkedPrefill).
		EnableChunkedPrefill: chunked,
		Policy:               policy,
		MaxModelLen:          maxLen,
		BlockSize:            blockSize,
		NumBlocks:            c.NumGPUBlocks,
		EnablePrefixCaching:  prefixCaching,
		Watermark:            watermark,
		// scheduler_reserve_full_isl defaults to true (vllm/config/scheduler.py:231@3b3ffc97).
		ReserveFullSequence:  true,
		Spec:                 spec,
		MaxLoRAs:             maxLoRAs,
		KVEvents:             e.KVEvents != nil && e.KVEvents.EnableKVCacheEvents,
		MaxConcurrentBatches: queue,
		Async:                async,
		DecodeStagger:        pp,
		// skip_idle_steps: PP without DP (vllm/v1/core/sched/scheduler.py:420-426@3b3ffc97).
		SkipIdleSteps:        pp > 1 && max(c.DataParallelSize, 1) == 1,
		PipelineParallelSize: pp,
		// pp_microbatch_min_tokens is not an engine key here: vLLM's default
		// (vllm/config/scheduler.py:118-121@3b3ffc97).
		PPMicrobatchMinTokens: 4096,
		KVGroups:              groups,
		DraftPoolBlocks:       draftBlocks,
		DCP:                   c.DecodeContextParallelSize,
	}
	// vLLM defaults to semantic checkpoints for Mamba. A nil interval
	// would also cache intermediate chunk boundaries (cache.py:289@3b3ffc97).
	if slices.ContainsFunc(groups, func(g kv.Group) bool { return g.Kind == kv.Mamba }) {
		s.sched.RetentionInterval = new(int)
	}
	s.queueSize = queue
	s.layout = offloadLayoutFacts{plainGroup: len(c.KVLayers) == 0, pp: pp}
	if v, ok := e.Env["PYTHONHASHSEED"]; ok {
		s.hashSeed = &v
	}
	s.connector, s.pp = c.KVTransfer, pp
	s.useMLA, s.disableHybrid = c.UseMLA, e.DisableHybridKVCacheManager != nil && *e.DisableHybridKVCacheManager
	s.offload, s.specMethod = c.KVOffload, method
	if s.offload != nil {
		o := *s.offload
		o.env = e.Env
		s.offload = &o
	}
	// max_cpu_loras: None resolves to max_loras (vllm/config/lora.py:157-158@3b3ffc97); the worker's
	// adapter cache (core/lora) has that capacity. Validate has refused a value below max_loras.
	if maxLoRAs > 0 {
		s.maxCPULoRAs = max(e.MaxCPULoRAs, maxLoRAs)
	}
	if c.Placement != nil {
		if err := c.Placement.Validate(); err != nil {
			return settings{}, fmt.Errorf("vllm: placement: %w", err)
		}
	}
	s.placement = c.Placement
	if s.offload, err = checkConnectorPair(s.connector, s.offload); err != nil {
		return settings{}, err
	}
	if c.APIServerCount < 0 {
		return settings{}, fmt.Errorf("vllm: api_server_count %d: it counts API-server processes and is not negative", c.APIServerCount)
	}
	s.dp = dpSettings{ranks: max(c.DataParallelSize, 1), syncInterval: e.DPSyncInterval,
		prefillInterval: max(e.PrefillScheduleInterval, 1), statsIntervalUs: c.DPStatsIntervalUs,
		clients: max(c.APIServerCount, 1)}
	if s.dp.balancing, s.dp.local, err = resolveDPBalancing(c, s.dp.ranks); err != nil {
		return settings{}, err
	}
	if s.dp.syncInterval == 0 {
		s.dp.syncInterval = 16
	}
	if s.dp.statsIntervalUs == 0 {
		s.dp.statsIntervalUs = 100_000
	}
	if s.dp.ranks > 1 && pp > 1 {
		// A DP rank's batch queue is diff-tested inside vLLM's DP loop with async scheduling on one
		// pipeline stage (oracle/run_dp.py, core/engine/testdata/golden-dp-async); pipeline
		// parallelism inside a DP rank is not.
		return settings{}, fmt.Errorf("vllm: data parallelism with pipeline parallelism (dp %d, pp %d) is not built "+
			"yet: the DP group is diff-tested on one pipeline stage per rank (oracle/run_dp.py; "+
			"https://github.com/inference-sim/inference-sim/issues/2605)", s.dp.ranks, pp)
	}
	if pp > 1 && !async {
		// Synchronous pipeline parallelism runs vLLM's batch queue at max_concurrent_batches = pp
		// without the async scheduler (vllm/config/vllm.py:659-666@3b3ffc97). The adapter's loop
		// matches step_with_batch_queue (core.py:774-900@3b3ffc97) with async scheduling
		// (TestBatchQueueAgainstVLLM: t3-async-v2-pp2, t3-v2-pp2-async-stagger), but not
		// without it (t3-pp2-concurrent and t3-pp4-sync diverge), so it is refused rather than run.
		return settings{}, fmt.Errorf("vllm: synchronous pipeline parallelism (pp %d, async_scheduling off) is not "+
			"built yet: the adapter's batch queue matches vLLM's step_with_batch_queue only with async scheduling "+
			"(https://github.com/inference-sim/inference-sim/issues/2605)", pp)
	}
	// The release's own accepted values and refusals, for what the checks above do not cover.
	if err := checkRules(e, pp); err != nil {
		return settings{}, err
	}
	// After the release's own checks, so a value the release rejects is reported as it rejects it.
	if err := refuseUnreadSettings(e); err != nil {
		return settings{}, err
	}
	return s, nil
}

// checkMambaCache refuses a stated mamba_cache_mode, and mamba_ssm_cache_dtype only where no
// layer of the model reads it, compared with what an unstated value resolves to for this model
// (X1).
//
// mamba_cache_mode: the release has no such field (9a4930a797, #63830). Whether a recurrent
// layer's state is cached block by block follows enable_prefix_caching alone: MambaModelConfig
// sets mamba_block_size to block_size under prefix caching and to max_model_len otherwise
// (vllm/model_executor/models/config.py:1361-1368@3b3ffc97), and the scheduler splits prefill
// chunks on block boundaries when the model has Mamba layers and prefix caching is on
// (need_mamba_block_aligned_split, vllm/v1/core/sched/scheduler.py:463-465@3b3ffc97). The KV cache groups
// carry the mode that runs (kv.Group.MambaCacheMode), which the caller derives from prefix
// caching. A stated value is refused, as vLLM's argument parser refuses the flag.
//
// mamba_ssm_cache_dtype: the initializer is "auto" (vllm/config/cache.py:315@3b3ffc97). NemotronH
// and Qwen3.5 replace a stated "auto" with the checkpoint's value and keep any other stated value
// (vllm/model_executor/models/config.py:1415-1431, 1585-1601@3b3ffc97). A model with recurrent
// layers sizes its state at the dtype that runs (the engine block's kv_layers state bytes), so any
// stated value is built; a model without them reads none, and a stated value away from the
// default would be dropped.
func checkMambaCache(c Config, prefixCaching bool) error {
	e := c.Engine
	if e.MambaCacheMode != "" {
		return fmt.Errorf("vllm: mamba_cache_mode %q: vLLM 3b3ffc97 has no mamba_cache_mode (9a4930a797); whether a "+
			"recurrent layer's state is cached follows enable_prefix_caching (%t here)", e.MambaCacheMode, prefixCaching)
	}
	if v := e.MambaSSMCacheDType; v != "" && v != "auto" && v != c.MambaSSMCacheDTypeDefault && !c.MambaModel {
		return fmt.Errorf("vllm: mamba_ssm_cache_dtype %q differs from the default %q, and this model has no recurrent layer "+
			"to read it, so a stated value would be dropped (%s)", v, defaultOr(c.MambaSSMCacheDTypeDefault, "auto"), issueSim+"2628")
	}
	return nil
}

func defaultOr(v, def string) string {
	if v == "" {
		return def
	}
	return v
}

// specMethodModelled reports whether this factory builds a draft method: one tier 2 diff-tests
// (docs/feature-matrix.md, "Speculative decoding") whose scheduler numbers depend only on the
// method and num_speculative_tokens. DFlash's depend on its drafter's sample_from_anchor too
// (num_query_tokens, vllm/v1/worker/gpu/spec_decode/dflash/config.py:72-111@3b3ffc97); the factory takes its
// default, false, which the DFlash drafter configs this build has read keep: neither
// RadixArk/Muse-Spark-Open-DFlash2@46c90f41 nor reflection/Beam-1.0-501B-A23B-DFlash2@163b276b states it.
func specMethodModelled(method string) bool {
	return slices.Contains([]string{"eagle", "eagle3", "mtp", "dflash", "dspark", "ngram"}, method)
}

// checkV2RunnerEnv reads the env key VLLM_USE_V2_MODEL_RUNNER as the pinned release reads it:
// Model Runner V1 is removed, and Platform.validate_environ accepts the value 1 (a warning that it
// is redundant) and raises for any other (vllm/platforms/interface.py:1690-1706@3b3ffc97, called
// from EngineArgs.create_engine_config). No value chooses a runner.
func checkV2RunnerEnv(c Config) error {
	if v, ok := c.Env["VLLM_USE_V2_MODEL_RUNNER"]; ok && v != "1" {
		return fmt.Errorf("vllm: env VLLM_USE_V2_MODEL_RUNNER=%q is no longer supported: Model Runner V1 has been "+
			"removed; vLLM accepts only 1 and raises for any other value (vllm/platforms/interface.py:1696-1701@3b3ffc97)", v)
	}
	return nil
}

// resolveAsync is SchedulerConfig.async_scheduling as VllmConfig resolves it
// (vllm/config/vllm.py:1852-1891@3b3ffc97): a stated value stands, and an unstated one is on.
// vLLM turns an unstated one off only for a pooling model, an executor backend without async
// support and ROCm DeepEP high-throughput DBO, which are not deployments this engine models; no
// drafter and no pipeline parallelism turns it off (the V1 runner's incompatibilities went with
// it, aac1b2a4f3).
func resolveAsync(stated *bool) bool {
	if stated != nil {
		return *stated
	}
	return true
}

// refuseUnmodelled refuses engine settings whose effect on scheduling this engine does not
// model, each with the reason. Settings that only change step time (backends, graph modes,
// quantization, memory utilization) are the cost model's and pass through untouched.
func refuseUnmodelled(e engineconfig.Engine) error {
	if keys := unreadEnv(e.Env); len(keys) > 0 {
		// blis-schemas' Env rule: a consumer refuses, or discloses, every key it cannot honour,
		// and never ignores one (spec/deployment/deployment.go Engine.Env).
		return fmt.Errorf("vllm: env %s is not read by this engine, which reads only %s; the keys that "+
			"change step time are the latency kernel's to price (https://github.com/inference-sim/inference-sim/issues/2627)",
			strings.Join(keys, ", "), strings.Join(readEnv, ", "))
	}
	if err := checkNCCLEnv(e.Env); err != nil {
		return err
	}
	if v, ok := e.Env["CUDA_LAUNCH_BLOCKING"]; ok && v != "0" && v != "1" {
		// The CUDA runtime reads the variable as 0 (asynchronous launches) or 1 (each launch
		// waits for its work); another value is not a mode this engine prices.
		return fmt.Errorf("vllm: env CUDA_LAUNCH_BLOCKING=%q is not 0 or 1, the two launch modes the CUDA runtime documents "+
			"(CUDA_LAUNCH_BLOCKING is modelled for those two, e3be6cda)", v)
	}
	switch {
	case e.PrefixMatchUnit != 0:
		return fmt.Errorf("vllm: prefix_match_unit is not modelled (https://github.com/inference-sim/inference-sim/issues/2483)")
	case e.PrefixCacheRetentionInterval != nil && *e.PrefixCacheRetentionInterval != 0:
		// CacheConfig.prefix_cache_retention_interval: 0 (vllm/config/cache.py:289@3b3ffc97); a stated 0
		// is the default and keeps only the semantic checkpoints, which this engine builds.
		return fmt.Errorf("vllm: prefix_cache_retention_interval is not modelled (https://github.com/inference-sim/inference-sim/issues/2483)")
	case e.PrefillScheduleInterval < 0:
		// SchedulerConfig.prefill_schedule_interval: Field(default=1, ge=1)
		// (vllm/config/scheduler.py:244@3b3ffc97); 0 is the block's unstated.
		return fmt.Errorf("vllm: prefill_schedule_interval %d is below 1, which vLLM refuses "+
			"(vllm/config/scheduler.py:244@3b3ffc97)", e.PrefillScheduleInterval)
	case e.MaxCPULoRAs > 0 && e.MaxCPULoRAs < max(e.MaxLoRAs, 1):
		// LoRAConfig._validate_lora_config (vllm/config/lora.py:159-162@3b3ffc97).
		return fmt.Errorf("vllm: max_cpu_loras (%d) must be >= max_loras (%d)", e.MaxCPULoRAs, max(e.MaxLoRAs, 1))
	case e.MaxCPULoRAs > 1 && e.MaxLoRAs == 0:
		// LoRAConfig exists only when LoRA is on (max_loras stated); without it the cache the field
		// sizes does not exist. A 1 is what an unset max_loras resolves to (core/lora, vllm/config/lora.py).
		return fmt.Errorf("vllm: max_cpu_loras %d sizes the adapter cache of a LoRA engine; set max_loras", e.MaxCPULoRAs)
	}
	// mamba_cache_mode (gone from the release) and mamba_ssm_cache_dtype (on its resolved value) are
	// checked by checkMambaCache, and swa_bounded_replay against the layers (resolve).
	return nil
}

// unreadSetting is an engine-block key that nothing in blis-vllm reads, neither this engine nor
// the latency kernel (enginesettings.Settings has no field for it), with the open issue that
// tracks modelling it. VLM-3 and X1: a field not modelled is refused when it is set away from
// vLLM's default, not when it is merely stated, so a user who hands BLIS the flags they gave vLLM,
// with a value equal to the default, is not refused. away reports whether e states the key at a
// value other than vLLM's default; each entry cites the line that sets the default.
type unreadSetting struct {
	key, field, issue string
	away              func(engineconfig.Engine) bool
}

const issueBase = "https://github.com/inference-sim/blis-vllm/issues/"

// issueSim is the base of an issue that was transferred out of blis-vllm: it keeps its new number.
const issueSim = "https://github.com/inference-sim/inference-sim/issues/"

var unreadSettings = []unreadSetting{
	// AttentionConfig.use_trtllm_attention: None, auto-detect (vllm/config/attention.py:77@3b3ffc97).
	// A stated true is modelled: the lowering reports the trtllm-gen prefill kernel for each layer
	// FlashInfer runs it for (core/lowering trtllmPrefillKernels), which the cost model prices from
	// the registry's trtllm-gen lane. A stated false runs FlashInfer's native prefill, which no
	// registry entry is keyed to, and the pooled pair would price it as the default (VAL-8).
	{"use_trtllm_attention", "attention_config.use_trtllm_attention", issueSim + "2627", func(e engineconfig.Engine) bool {
		return e.UseTRTLLMAttention != nil && !*e.UseTRTLLMAttention
	}},
	// AttentionConfig.mla_prefill_backend: None, selected automatically (vllm/config/attention.py:84@3b3ffc97).
	{"mla_prefill_backend", "attention_config.mla_prefill_backend", issueSim + "2627", func(e engineconfig.Engine) bool { return e.MLAPrefillBackend != "" }},
	// KernelConfig.linear_backend: "auto" (vllm/config/kernel.py:512@3b3ffc97). A value is lower-cased
	// and its dashes become underscores before it is validated (config/kernel.py:583-587@3b3ffc97, arg_utils.py:1809),
	// so "AUTO" is the default too.
	{"linear_backend", "kernel_config.linear_backend", issueSim + "2627",
		func(e engineconfig.Engine) bool {
			v := strings.ReplaceAll(strings.ToLower(e.LinearBackend), "-", "_")
			return v != "" && v != "auto"
		}},
	// CompilationConfig.custom_ops: [] (vllm/config/compilation.py:611@3b3ffc97).
	{"custom_ops", "compilation_config.custom_ops", issueSim + "2627", func(e engineconfig.Engine) bool { return len(e.CustomOps) > 0 }},
	// SpeculativeConfig.kv_cache_dtype: None, the draft keeps the target's layout
	// (vllm/config/speculative.py:513@3b3ffc97). A stated "auto" is a value, not None: it overrides
	// the draft's cache_config.cache_dtype (:437), so it differs from the default.
	{"speculative.kv_cache_dtype", "speculative_config.kv_cache_dtype", issueSim + "2627",
		func(e engineconfig.Engine) bool { return e.Speculative != nil && e.Speculative.KVCacheDType != "" }},
	// SpeculativeConfig.rejection_sample_method: "standard" (vllm/config/speculative.py:606@3b3ffc97).
	// Only "synthetic" fixes the acceptance length (:609-626). It is accepted with
	// synthetic_acceptance_length, the run's supplied acceptance profile, which vLLM resolves to the
	// rates the acceptance resolver derives; stated alone it is refused, as vLLM refuses it (:662).
	// "block", which recorded runs state, decides which drafts are accepted, and acceptance is an
	// input.
	{"speculative.rejection_sample_method", "speculative_config.rejection_sample_method", issueBase + "106",
		func(e engineconfig.Engine) bool {
			return e.Speculative != nil && e.Speculative.RejectionSampleMethod == "synthetic" &&
				e.Speculative.SyntheticAcceptanceLength == nil
		}},
	// mamba_cache_mode and mamba_ssm_cache_dtype are not listed: checkMambaCache refuses the first,
	// which the release no longer has, and decides the second on the value a model hook resolves.
	// ParallelConfig.dbo_decode_token_threshold: 32 (vllm/config/parallel.py:404@3b3ffc97)..
	{"dbo.dbo_decode_token_threshold", "dbo_decode_token_threshold", issueSim + "2428",
		func(e engineconfig.Engine) bool {
			return e.DBO != nil && e.DBO.DecodeTokenThreshold != nil && *e.DBO.DecodeTokenThreshold != 32
		}},
	// ParallelConfig.dbo_prefill_token_threshold: 512 (vllm/config/parallel.py:409@3b3ffc97).
	{"dbo.dbo_prefill_token_threshold", "dbo_prefill_token_threshold", issueSim + "2428",
		func(e engineconfig.Engine) bool {
			return e.DBO != nil && e.DBO.PrefillTokenThreshold != nil && *e.DBO.PrefillTokenThreshold != 512
		}},
	// EPLBConfig.window_size: 1000 (vllm/config/parallel.py:175@3b3ffc97).
	{"eplb.window_size", "eplb_config.window_size", issueSim + "2430",
		func(e engineconfig.Engine) bool {
			return e.EPLB != nil && e.EPLB.WindowSize != 0 && e.EPLB.WindowSize != 1000
		}},
	// EPLBConfig.step_interval: 3000 (vllm/config/parallel.py:177@3b3ffc97).
	{"eplb.step_interval", "eplb_config.step_interval", issueSim + "2430",
		func(e engineconfig.Engine) bool {
			return e.EPLB != nil && e.EPLB.StepInterval != 0 && e.EPLB.StepInterval != 3000
		}},
	// KVEventsConfig.publisher: None, resolved in __post_init__ to "zmq" when enable_kv_cache_events
	// is set and "null" otherwise (vllm/config/kv_events.py:18, 56-58, 80-82@3b3ffc97), so the default depends on
	// that setting.
	{"kv_events.publisher", "kv_events_config.publisher", issueSim + "2618",
		func(e engineconfig.Engine) bool {
			if e.KVEvents == nil || e.KVEvents.Publisher == "" {
				return false
			}
			def := "null"
			if e.KVEvents.EnableKVCacheEvents {
				def = "zmq"
			}
			return e.KVEvents.Publisher != def
		}},
	// KVEventsConfig.topic: "" (vllm/config/kv_events.py:46@3b3ffc97).
	{"kv_events.topic", "kv_events_config.topic", issueSim + "2618",
		func(e engineconfig.Engine) bool { return e.KVEvents != nil && e.KVEvents.Topic != "" }},
}

// RefuseUnreadSettings is refuseUnreadSettings for a host that opens the cost model first: the
// cost model's kernel also refuses a stated kernel-facing setting it cannot price, but by the
// registry's issue, and the engine refuses these with its own, so the host asks the engine first.
func RefuseUnreadSettings(e engineconfig.Engine) error { return refuseUnreadSettings(e) }

// refuseUnreadSettings refuses the first key of unreadSettings stated away from vLLM's default,
// naming the key, the field as vLLM names it and the issue.
func refuseUnreadSettings(e engineconfig.Engine) error {
	for _, u := range unreadSettings {
		if u.away(e) {
			return fmt.Errorf("vllm: %s (vLLM's %s) is not modelled: this engine and the cost model read no such setting, so a "+
				"value other than vLLM's default would be dropped (%s)", u.key, u.field, u.issue)
		}
	}
	return nil
}

// readEnv are the engine environment variables this engine reads (checkV2RunnerEnv; VLLM_ENABLE_GEMM_RS
// is the lowering's, core/lowering gemmRS; VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT is the lowering's,
// core/lowering beamConstrainedParser).
var readEnv = append([]string{"PYTHONHASHSEED", "VLLM_USE_V2_MODEL_RUNNER", "UCX_CUDA_IPC_ENABLE_MNNVL", "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS",
	"PYTORCH_CUDA_ALLOC_CONF", "CUDA_LAUNCH_BLOCKING", "VLLM_ENABLE_GEMM_RS", "VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT"}, p2pEnvNames...)

// checkAllocatorWithConnector refuses PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True beside a KV
// connector, as VllmConfig._verify_kv_transfer_compat does (vllm/config/vllm.py:1373-1425@3b3ffc97):
// the expandable-segments allocator can remap the KV cache's virtual addresses to other physical
// pages, which invalidates the memory a connector registered. vLLM exempts the CuMem allocator
// (enable_cumem_allocator, which sleep mode turns on); a deployment cannot state either, so both are
// off here and the combination is refused. A KV offload tier is the OffloadingConnector in vLLM
// (vllm/config/vllm.py:1279-1304@3b3ffc97), so it counts as a connector. Any other value of the
// variable changes allocator fragmentation, not a step's time or the KV budget the caller sizes.
func checkAllocatorWithConnector(c Config) error {
	conf, ok := c.Env["PYTORCH_CUDA_ALLOC_CONF"]
	if !ok || !strings.Contains(conf, "expandable_segments:True") {
		return nil
	}
	name := ""
	switch {
	case c.KVTransfer != nil && c.KVTransfer.Connector != "":
		name = c.KVTransfer.Connector
	case c.KVOffload != nil:
		name = c.KVOffload.Connector
		if name == "" {
			name = offloadChild
		}
	default:
		return nil
	}
	return fmt.Errorf("vllm: KV connector %s is incompatible with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "+
		"unless enable_cumem_allocator is also enabled: PyTorch's CUDA VMM allocator can remap KV cache virtual "+
		"addresses to different physical pages, invalidating the KV memory a connector registered "+
		"(vllm/config/vllm.py:1373-1425@3b3ffc97)", name)
}

// inertEnv are the environment variables the engine accepts without reading: fields.json proves each
// inert (oracle/inertness/<name>.json), so stating one changes nothing the engine decides. Python
// reads PYTHONUNBUFFERED to write its standard streams unbuffered; vLLM's serving process names it
// nowhere. HF_HUB_CACHE, HUGGINGFACE_HUB_CACHE and TRANSFORMERS_CACHE name the directory model files
// are looked for in while the model is loaded: they change where a load reads, not what a step costs
// (the proofs cite the read sites), and the engine has no model files to look for.
// VLLM_ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD is named by no file of the pinned release (the cut-off it
// suggests is a constant of the Kimi-K3 model file), so vLLM ignores a stated value. VLLM_USE_FLASHINFER_MOE_FP4 is
// read by no code of the pinned release either (an earlier release chose the NVFP4 MoE backend with it).
// VLLM_ENGINE_READY_TIMEOUT_S bounds only start-up waits for an engine to report ready.
var inertEnv = []string{"PYTHONUNBUFFERED", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE",
	"VLLM_ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD", "VLLM_USE_FLASHINFER_MOE_FP4", "VLLM_ENGINE_READY_TIMEOUT_S"}

// ncclEnv are the NCCL variables a GB200 recipe states (recipes/models/Amazon-FMR/Ergo.yaml@3b3ffc97),
// with the values the engine takes. vLLM does not read them; NCCL does, so each is a choice of the
// collectives the cost model prices. NCCL_CUMEM_ENABLE=1 restates NCCL's own choice since 2.19 (cuMem
// allocations wherever the system supports them), so it prices as unset. NCCL_MNNVL_ENABLE 2 is the
// default and 1 forces the multi-node NVLink check on single-node communicators too (src/init.cc:1074,
// 1377 at NVIDIA/nccl v2.32.6-1 ad2d192c); NCCL_NVLS_ENABLE 1 and 2 keep NVLink SHARP and 0 turns it off.
// The lowering states what the cost model does with 1 and 0 (core/lowering ncclNotes). 0 for cuMem or
// multi-node NVLink takes a cross-tray communicator off NVLink, which no coefficient measures, so it is
// refused.
var ncclEnv = map[string][]string{
	"NCCL_CUMEM_ENABLE": {"1"},
	"NCCL_MNNVL_ENABLE": {"1", "2"},
	"NCCL_NVLS_ENABLE":  {"0", "1", "2"},
}

// checkNCCLEnv refuses an NCCL variable of ncclEnv at a value the engine does not take.
func checkNCCLEnv(env map[string]string) error {
	for _, k := range slices.Sorted(maps.Keys(ncclEnv)) {
		if v, ok := env[k]; ok && !slices.Contains(ncclEnv[k], v) {
			return fmt.Errorf("vllm: env %s=%q is not modelled: the engine takes %s=%s, NCCL's own values that keep "+
				"its collectives on the paths the registry's NCCL sweeps measure (https://github.com/inference-sim/inference-sim/issues/2809)",
				k, v, k, strings.Join(ncclEnv[k], " or "))
		}
	}
	return nil
}

// unreadEnv are env's keys this engine neither reads nor knows to be inert, sorted.
func unreadEnv(env map[string]string) []string {
	var out []string
	for k := range env {
		if !TakesEnv(k) {
			out = append(out, k)
		}
	}
	sort.Strings(out)
	return out
}

// TakesEnv reports whether the engine block's env may state the variable name: the engine reads
// it (readEnv, ncclEnv) or knows it inert (inertEnv). Every other variable is refused at its name
// (refuseUnmodelled), whatever its value. The field list's write_as is generated from it
// (cmd/writeas).
func TakesEnv(name string) bool {
	_, nccl := ncclEnv[name]
	return nccl || slices.Contains(readEnv, name) || slices.Contains(inertEnv, name)
}

// checkAdaptiveVerification refuses speculative.enable_adaptive_verification where vLLM refuses
// it at startup, for what the engine block states: _validate_adaptive_verification
// (vllm/config/vllm.py:3557-3600@3b3ffc97) refuses it with LoRA, without full CUDA graphs and with
// pipeline parallelism. It also refuses it with an empty decode_cudagraph_capture_request_sizes,
// a key the engine block does not have. The V1 runner, which refused it outright, is removed
// (aac1b2a4f3). The verify width it trims is step time, which is the latency kernel's
// (docs/feature-matrix.md, "DSpark adaptive verification").
func checkAdaptiveVerification(e engineconfig.Engine, pp int) error {
	sp := e.Speculative
	if sp == nil || sp.EnableAdaptiveVerification == nil || !*sp.EnableAdaptiveVerification {
		return nil
	}
	switch {
	case e.MaxLoRAs > 0:
		// LoRAConfig exists whenever LoRA is enabled, which max_loras states here
		// (vllm/engine/arg_utils.py:2765-2787@3b3ffc97).
		return fmt.Errorf("vllm: speculative_config.enable_adaptive_verification: \"Adaptive verification is not currently " +
			"compatible with LoRA\" (vllm/config/vllm.py:3561-3566@3b3ffc97)")
	case !fullCUDAGraphs(e.CUDAGraphMode):
		return fmt.Errorf("vllm: speculative_config.enable_adaptive_verification: \"Adaptive verification requires full CUDA "+
			"graphs\", and compilation_config.cudagraph_mode %s captures none (vllm/config/vllm.py:3568-3573@3b3ffc97)", e.CUDAGraphMode)
	case pp > 1:
		return fmt.Errorf("vllm: speculative_config.enable_adaptive_verification: \"Adaptive verification is not currently " +
			"compatible with pipeline parallelism\" (vllm/config/vllm.py:3591-3600@3b3ffc97)")
	}
	return nil
}

// fullCUDAGraphs is CUDAGraphMode.has_full_cudagraphs for a stated mode: FULL, FULL_DECODE_ONLY
// and FULL_AND_PIECEWISE capture full graphs (vllm/config/compilation.py:169-201@3b3ffc97). An
// unstated mode is vLLM's default, FULL_AND_PIECEWISE (vllm/config/vllm.py:366@3b3ffc97).
func fullCUDAGraphs(mode string) bool {
	// CompilationConfig upper-cases a string before it parses the mode
	// (vllm/config/compilation.py:1072-1078@3b3ffc97).
	switch strings.ToUpper(mode) {
	case "", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE":
		return true
	}
	return false
}

// checkRules runs the pin's rules pack (core/rulepack/v0_35) over the engine block, the startup check
// inference-sim issue 2021 B11 step 2 gives the engine: the values the release accepts and the refusals it makes.
// The block is one pool's engine, and it is all the engine is given: the model graph, the cluster
// and the pool's parallel widths other than pipeline_parallel_size are not in it. So a refusal
// stands only where the block decides it whatever those widths are: the pack runs once for each
// parallel shape in blockShapes (tensor and data widths at 1 and at 2, with and without expert
// parallelism), and only an error every run reports refuses. A clause that
// turns on a width the block does not state, such as engram-config-valid's "dp_shared_memory
// requires dp above 1" (vllm/config/engram.py@3b3ffc97), is left to the caller that validates
// the whole document set, as is every rule that needs the model graph, which checks nothing
// without one. Warnings are not refusals. pp is the pool's pipeline_parallel_size.
func checkRules(e engineconfig.Engine, pp int) error { return checkRulesWith(v0_35.Pack(), e, pp) }

// blockShapes are the parallel shapes checkRules runs the pack under: the tensor and data widths
// each at 1 and at 2, so that a clause turning on either width, whichever way, is silent in one of
// them.
var blockShapes = []struct {
	tp, dp         int
	expertParallel bool
}{
	{1, 1, false}, {1, 2, false}, {2, 1, false}, {2, 2, false},
	// Expert parallelism is a fact of the pool's parallel block too, and a rule that turns on it
	// (eplb-needs-expert-parallelism) must be silent in a shape that has it, so the shapes with
	// it are run beside the shapes without.
	{1, 1, true}, {1, 2, true}, {2, 1, true}, {2, 2, true},
}

// checkRulesWith is checkRules for a given rules pack.
func checkRulesWith(rs pack.RuleSet, e engineconfig.Engine, pp int) error {
	block, err := engineconfig.Encode(e)
	if err != nil {
		return fmt.Errorf("vllm: encoding the engine block: %w", err)
	}
	var first []validate.Problem    // the first shape's errors, in the order the pack reports them
	in := map[string]map[int]bool{} // an error's key: the shapes that reported it
	for i, shape := range blockShapes {
		doc := pack.Input{Deployment: &deployment.Deployment{Pools: []deployment.Pool{{
			Role: deployment.RoleColocated,
			Parallel: deployment.Parallelism{TP: shape.tp, PP: max(pp, 1), DP: shape.dp,
				EnableExpertParallel: shape.expertParallel},
			Engine: block,
		}}}}
		for _, p := range rs.Check(doc).Errors() {
			key := p.Rule + "\x00" + p.Message
			if in[key] == nil {
				in[key] = map[int]bool{}
				if i == 0 {
					first = append(first, p)
				}
			}
			in[key][i] = true
		}
	}
	// The block is checked as the one pool of a document, so its findings are named from the
	// engine block, not from a pool index the caller never wrote.
	var lines []string
	for _, p := range first {
		if len(in[p.Rule+"\x00"+p.Message]) == len(blockShapes) {
			lines = append(lines, fmt.Sprintf("[%s] %s", p.Rule, strings.TrimPrefix(p.Message, "pools[0].")))
		}
	}
	if len(lines) == 0 {
		return nil
	}
	return fmt.Errorf("vllm: the engine block fails vLLM %s's rules: %s", rs.EngineVersion(),
		strings.Join(lines, "; "))
}

// offloadLayoutFacts are what the offloading connector's layout gates read of the pool: plainGroup
// that the model states no kv_layers (MLA or not), and pp the pipeline_parallel_size.
type offloadLayoutFacts struct {
	plainGroup bool
	pp         int
}

// offloadLayout is the pair of layout flags the p2p and fs tiers read: is_parallelism_agnostic and
// replicated_layout (vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py@3b3ffc97).
//
// is_parallelism_agnostic drops the parallel sizes from the layout the p2p handshake compares and the
// fs tier names files by (FileMapper.from_offloading_spec, vllm/v1/kv_offload/file_mapper.py:100-127@3b3ffc97).
// At this pin only kv_connector_extra_config.canonical_layout can make it true: the V1 model runner,
// which made a plain full-attention group agnostic, is removed. The engine does not model
// canonical_layout (the key is refused), so no layout it runs is agnostic, and pools of different
// tensor parallelism reject each other's p2p connect (config fingerprint mismatch).
//
// An MLA model's latent is replicated across the tensor-parallel ranks, which vLLM names
// replicated_layout when the pool is tensor-parallel only: tp above 1, no pipeline parallelism, world
// size equal to tp. The run config of such a pool names no parallel size, so MLA pools of different
// tensor parallelism handshake; a pool with pipeline parallelism names them, so it does not. An MLA
// model that states kv_layers (DeepSeek V4's groups) is taken as not replicated: whether its groups'
// replicas equal tp is not read here.
// Not read: the mp executor and a single node (replicated_layout's last two terms), and
// decode or prefill context parallelism.
func offloadLayout(f offloadLayoutFacts, mla bool, world int) (agnostic, replicated bool) {
	return false, mla && f.plainGroup && f.pp <= 1 && world > 1
}
