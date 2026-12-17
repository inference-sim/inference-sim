// Original to blis-vllm.

package vllm

import (
	"encoding/binary"
	"fmt"
	"sort"
	"strconv"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"

	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/multi"
	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/offloading"
	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/engines/vllm/core/placement"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// KV offload through engine.Engine, with vLLM's OffloadingConnector (core/connector/offloading)
// on the scheduler and its CPU tier.
//
// Each schedule's connector metadata lists the step's load and store jobs. The engine reports
// each job as a Transfer among the batch's TransfersStarted (a load into the device cache, a
// store out of it, both Tier "cpu"), and the simulator prices it and reports its end with
// TransferDone. The outcome reaches the scheduler with the next applied output, as vLLM's
// workers report completed jobs in the next step's kv_connector_worker_meta and a completed
// load's request in finished_recving (offloading/worker.py:311-355@3b3ffc97). Nothing waits on
// a store: vLLM's worker submits it at the start of the next step and runs it beside the
// forward passes (prepare_store_kv, offloading/worker.py:297-309@3b3ffc97), so a store in flight holds no step open.
// The engine only steps again for it, as vLLM's loop does (has_pending_push_work keeps
// has_requests true, vllm/v1/core/sched/scheduler.py:3660-3676@3b3ffc97), when its completion is due.
//
// Two of the worker's protocol points are the simulator's to time: jobs_to_flush, the in-flight
// jobs a step's metadata tells the worker to finish before the step runs (a preempted
// request's, or one reading a block the step reallocated; handle_preemptions,
// offloading/worker.py:240-266@3b3ffc97), are reported done with that step's output, whatever the simulator's
// price, since vLLM's worker waits for them there; and every worker of the engine's world size
// reports a job in the same step (the one-transfer-per-job price is the slowest worker's).
//
// With a batch queue (async scheduling or pipeline parallelism) several batches are in flight.
// Their metadata reaches the worker in schedule order, and a batch's output reports what the
// worker finished up to it: the transfers the simulator ended since the last applied output, and
// the batch's own flushed jobs. That is the oracle's order (oracle/run_offloading.py run_queued),
// diff-tested against vLLM's step_with_batch_queue.

// offloadConfig is the engine block's kv_offload: the offload connector and its CPU tier, as
// kv_connector_extra_config states them for the OffloadingConnector
// (vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py:107-144@3b3ffc97,
// vllm/v1/kv_offload/cpu/spec.py:173-241@3b3ffc97).
type offloadConfig struct {
	// Connector is kv_connector: OffloadingConnector.
	Connector string `yaml:"connector"`
	// Spec is spec_name: CPUOffloadingSpec (vLLM's default) or TieringOffloadingSpec with no
	// secondary tiers.
	Spec string `yaml:"spec,omitempty"`
	// CPUBytes is cpu_bytes_to_use: required for the OffloadingConnector (cpu/spec.py:173-177@3b3ffc97),
	// but OPTIONAL for the SimpleCPUOffloadConnector, which defaults it to 8 GiB
	// (DEFAULT_CPU_CAPACITY_BYTES, simple_cpu_offload_connector.py:55-56, 106-108@3b3ffc97;
	// buildSimpleCPUOffload applies the default).
	CPUBytes int64 `yaml:"cpu_bytes"`
	// BlockSize is block_size, the CPU chunk's tokens, a multiple of the GPU block size; 0 is one
	// GPU block a chunk (offloading/config.py:107-144@3b3ffc97).
	BlockSize int `yaml:"block_size,omitempty"`
	// BlocksPerChunk is blocks_per_chunk, the chunk size in GPU blocks; vLLM refuses it beside
	// block_size and refuses a value of 0 or less (offloading/config.py:107-121@3b3ffc97). Nil is
	// unstated, which is one block a chunk unless block_size says otherwise.
	BlocksPerChunk *int `yaml:"blocks_per_chunk,omitempty"`
	// EvictionPolicy is eviction_policy, lru unstated (cpu/spec.py:238@3b3ffc97).
	EvictionPolicy string `yaml:"eviction_policy,omitempty"`
	// OffloadPromptOnly is offload_prompt_only, true unstated (vllm/v1/kv_offload/base.py:877-883@3b3ffc97).
	OffloadPromptOnly *bool `yaml:"offload_prompt_only,omitempty"`
	// BytesPerBlock is one worker's KV bytes for one GPU block over the offloaded groups
	// (worker_kv_bytes_per_block, offloading/config.py:160-186@3b3ffc97): the caller's memory model states it, as it
	// states num_gpu_blocks. With PageSize, the host's mmap.PAGESIZE (4096 unstated), and Copies
	// it sizes the CPU tier in chunks (cpu/spec.py:179-226@3b3ffc97).
	BytesPerBlock int64 `yaml:"bytes_per_block"`
	PageSize      int64 `yaml:"page_size,omitempty"`
	// MLA is model_config.use_mla: the model's attention is compressed (MLA), which the connector's
	// layout gates read (offloadLayout).
	MLA bool `yaml:"mla,omitempty"`
	// Workers is the engine's world size, the connector's num_workers (offloading/state.py:234@3b3ffc97;
	// pending_count, offloading/scheduler.py:1432, 1549@3b3ffc97):
	// every job is pending on each worker. 1 unstated.
	Workers int `yaml:"workers,omitempty"`
	// Copies is how many copies of a block the CPU tier holds: the world size, or, under the
	// replicated latent layout, one a host, world_size // local_world_size (num_copies and
	// region_copies, cpu/spec.py:184-190,272-273@3b3ffc97; offloading/config.py:187-198@3b3ffc97).
	// Workers unstated. The oracle runs num_copies = world size only (its CPU platform has no
	// shared region, cpu/spec.py:183, 272-273@3b3ffc97); 1 changes only the chunk count.
	Copies int `yaml:"copies,omitempty"`
	// SharedRegion is the device runtime's capabilities.shared_region: the worker CPU buffer is the
	// shared mmap region (CUDA and XPU; vllm/v1/kv_offload/cpu/platforms/cuda.py:171@3b3ffc97), so
	// CPUOffloadingSpec page-aligns each rank's slot of a chunk (SHARED_REGION_PER_RANK,
	// cpu/spec.py:204-210@3b3ffc97, df763962fc). The host states it for a GPU deployment. Unstated
	// is the oracle's CPU platform (no shared region), except that copies 1, the replicated
	// layout, exists only on a shared region (cpu/spec.py:184@3b3ffc97).
	SharedRegion *bool `yaml:"shared_region,omitempty"`
	// ModulePath is kv_connector_module_path; SpecModulePath, CachePolicyModulePath, SecondaryTiers and
	// Backpressure are kv_connector_extra_config's spec_module_path (vllm/v1/kv_offload/factory.py:30-51@3b3ffc97),
	// cache_policy_module_path (cpu/spec.py:239-241@3b3ffc97), secondary_tiers and backpressure
	// (tiering/spec.py:367-413@3b3ffc97). They choose the code vLLM runs: what it would load from
	// outside the release is refused (refuseNotVisible), and a secondary tier is refused by its type.
	ModulePath            *string          `yaml:"kv_connector_module_path,omitempty"`
	SpecModulePath        string           `yaml:"spec_module_path,omitempty"`
	CachePolicyModulePath string           `yaml:"cache_policy_module_path,omitempty"`
	SecondaryTiers        []map[string]any `yaml:"secondary_tiers,omitempty"`
	Backpressure          map[string]any   `yaml:"backpressure,omitempty"`
	// TierPollIntervalS is the extra config's tier_poll_interval_s: the pause between rounds of the
	// tier-poll thread, 1 ms unstated; zero or negative runs no thread (tiering/manager.py:70-75,
	// 536-538@3b3ffc97). Only a tier that asks for polling (p2p) reads it.
	TierPollIntervalS *float64 `yaml:"tier_poll_interval_s,omitempty"`
	// FSBackend and FSBackendModulePath are FSOffloadingSpec's fs_backend (gds unstated) and
	// fs_backend_module_path, which vLLM imports a backend from when fs_backend is not registered
	// (FSWorkerFactory.get_worker_cls, vllm/v1/kv_offload/fs/factory.py:63-87@3b3ffc97). They are
	// read so that an out-of-tree backend is refused (refuseNotVisible); the spec is not modelled.
	FSBackend           string `yaml:"fs_backend,omitempty"`
	FSBackendModulePath string `yaml:"fs_backend_module_path,omitempty"`
	// SyncLoadBudgetBytes is sync_load_budget_bytes (offloading/state.py:108, 244-246@3b3ffc97): the
	// bytes a step may load synchronously. 0, vLLM's default, loads every hit asynchronously; a
	// positive budget is refused (buildOffload).
	SyncLoadBudgetBytes int64 `yaml:"sync_load_budget_bytes,omitempty"`

	// --- SimpleCPUOffloadConnector (kv_connector: SimpleCPUOffloadConnector), its
	// kv_connector_extra_config (simple_cpu_offload_connector.py:95-237@3b3ffc97). The connector's
	// scheduler side is core/connector/simplecpu; buildSimpleCPUOffload reads these. ---
	// LazyOffload is lazy_offload: stores only GPU blocks near eviction instead of every computed
	// block (manager.py:637-683@3b3ffc97). Default false (eager).
	LazyOffload bool `yaml:"lazy_offload,omitempty"`
	// CanonicalKV is canonical_kv: the host pool is a byte-for-byte mirror of this engine's own KV
	// cache, which the operator opts into (only_restores_canonical_kv, connector.py:81-93@3b3ffc97);
	// honoured only for the cpu backend.
	CanonicalKV bool `yaml:"canonical_kv,omitempty"`
	// CPUBytesPerRank is cpu_bytes_to_use_per_rank: a per-rank host budget that overrides
	// cpu_bytes_to_use/world_size (connector.py:109-122@3b3ffc97). 0 is unset.
	CPUBytesPerRank int64 `yaml:"cpu_bytes_to_use_per_rank,omitempty"`
	// NumCPUBlocks is num_cpu_blocks: an explicit host pool size overriding automatic sizing from
	// the byte budget, bounded by it (connector.py:124-132@3b3ffc97; manager.py:299-311@3b3ffc97).
	// 0 is unset (automatic).
	NumCPUBlocks int `yaml:"num_cpu_blocks,omitempty"`
	// KVOffloadBackend is kv_offload_backend: "cpu" (host DRAM, default) or "disk" (a file-backed
	// pool sized from DiskCapacityBytes), the same scheduler path labelling a different medium
	// (connector.py:58, 136-178@3b3ffc97; #3114). Empty is "cpu".
	KVOffloadBackend string `yaml:"kv_offload_backend,omitempty"`
	// DiskCapacityBytes is disk_capacity_bytes: the disk pool's size (manager.py:160-163@3b3ffc97).
	DiskCapacityBytes int64 `yaml:"disk_capacity_bytes,omitempty"`

	// env is the engine's environment (the engine block's env:), which the p2p tier reads its
	// VLLM_P2P_* limits and the hash seed from. It is not a key of the block.
	env map[string]string
}

// offloadKeys are the block's code-choosing keys.
func (c *offloadConfig) offloadKeys() offloadKeys {
	return offloadKeys{spec: c.Spec, specModulePath: c.SpecModulePath, policy: c.EvictionPolicy,
		policyModulePath: c.CachePolicyModulePath, tiers: c.SecondaryTiers, backpressure: c.Backpressure,
		fsBackend: c.FSBackend, fsBackendModulePath: c.FSBackendModulePath}
}

// offload is an engine's KV offload side: its connector, the jobs in flight as transfers, and
// the outcome the next applied output reports.
type offload struct {
	conn      *offloading.Scheduler
	blockSize int
	// at is the node and rack that hold the CPU tier: the pool's node this engine's workers sit on,
	// where the bytes of a load or a store start and land.
	at plan.Endpoint
	// next is the last transfer ID started, shared with the P/D side of an engine that has one.
	next *engine.TransferID
	// stride and lane make the IDs of a data-parallel group's ranks distinct, as pd's do: rank r of n
	// states IDs r+1, r+1+n, ... A zero stride is an engine alone, whose IDs are 1, 2, 3 ...
	stride, lane int
	// multi is the MultiConnector the offloading connector is a child of, at index child; nil
	// when it runs alone. Its metadata and worker metadata are the child's slice of the list's.
	multi *multi.Connector
	child int
	// early are the transfers of flushed jobs already reported complete: their TransferDone is
	// accepted and changes nothing.
	early map[engine.TransferID]bool
	// jobs are the transfers in flight, by transfer, with the job each is; flushed are the jobs a
	// schedule told the worker to finish, which the next applied output reports done.
	jobs map[engine.TransferID]int
	ids  map[int]engine.TransferID
	// groups are the transfers in flight's GPU blocks in each KV cache group of the engine, in the
	// scheduler's group order (Job.GroupSizes, which count only the offloaded groups, expanded: a
	// group that is not offloaded moves no block).
	groups map[engine.TransferID][]int
	// kvGroups is the KV cache group of each offloaded group, and numGroups the engine's groups.
	kvGroups  []int
	numGroups int
	// flushed are, by the core batch whose metadata names them, the jobs its worker finishes
	// before the batch runs (handle_preemptions), which that batch's output reports.
	flushed map[int][]int
	// completed are the jobs completed since the last applied output, and recv the requests whose
	// load completed.
	completed []int
	recv      map[string]bool
	// loadReq are the loads in flight, by job, with their request.
	loadReq map[int]string
	// lastFlush are the last schedule's jobs_to_flush, for a test.
	lastFlush []int
	// tiers are TieringOffloadingSpec's secondary tiers (offloadtiers.go); nil with none.
	tiers *tierSet
	// stats are what the connector's Prometheus logger publishes from this engine (offloadmetrics.go).
	stats offloadStats
}

// buildOffload installs the OffloadingConnector on the scheduler, refusing what it does not
// model. Each KV cache group is offloaded at its block size, a sliding window with the
// extra_retained_tokens the drafter's prefill lookahead sets (get_global_kv_cache_groups,
// vllm/v1/core/kv_cache_planning.py:1551-1562@3b3ffc97).
func buildOffload(s *sched.Scheduler, c *offloadConfig, spec sched.Spec, method string, prefixCaching bool, layout offloadLayoutFacts, at plan.Endpoint, install installer) (*offload, error) {
	if c.Connector == simpleCPUConnector {
		// The SimpleCPUOffloadConnector's scheduler-side model is implemented
		// (core/connector/simplecpu, buildSimpleCPUOffload). Validate+construct it so a malformed
		// config is refused by name here, then report the one remaining gap: the worker-side
		// transfer translation through the engine (engine.Transfer pricing) and the sched.Connector
		// adapter are not yet threaded, gated on the oracle diff-test (#2604 / #3114). Until
		// registry/connectors.yaml marks it modelled, a run must not configure it.
		if _, err := buildSimpleCPUOffload(s, c); err != nil {
			return nil, err
		}
		return nil, fmt.Errorf("vllm: kv_offload.connector SimpleCPUOffloadConnector: its scheduler-side model is "+
			"modelled and diff-tested against vLLM 3b3ffc97 (core/connector/simplecpu, oracle/scenarios/simplecpu, "+
			"TestSimpleCPUAgainstVLLM at 0 mismatches; registry/connectors.yaml marks it modelled), but the "+
			"worker-side transfer-latency pricing through the engine (the started/done/take translation, as "+
			"offload.go does for the OffloadingConnector) is not yet wired (the disk backend's cited disk/SSD "+
			"coefficient is in place: offload_tier_nvme_gen4_local, registry cost-model-offload-tiers, catalog "+
			"devices/storage.yaml nvme_gen4_local), a follow-up (%s); until then a live run is refused so offload "+
			"does not run with unpriced transfers", issueSim+"3114")
	}
	if c.Connector != "OffloadingConnector" {
		return nil, fmt.Errorf("vllm: kv_offload.connector %q is not modelled through the engine (modelled: "+
			"OffloadingConnector; registry/connectors.yaml)", c.Connector)
	}
	if c.CPUBytes <= 0 {
		return nil, fmt.Errorf("vllm: kv_offload.cpu_bytes must be stated: vLLM requires cpu_bytes_to_use " +
			"(vllm/v1/kv_offload/cpu/spec.py:174-178@3b3ffc97)")
	}
	if c.BytesPerBlock <= 0 {
		return nil, fmt.Errorf("vllm: kv_offload.bytes_per_block must be stated: one worker's KV bytes a GPU block, " +
			"which sizes the CPU tier in chunks (offloading/config.py:160-181@3b3ffc97); the caller's memory model states it")
	}
	if c.Spec == "FSOffloadingSpec" {
		// Registered in-tree (vllm/v1/kv_offload/factory.py:70@3b3ffc97): a file-system
		// tier behind the CPU tier, which the engine does not build.
		return nil, fmt.Errorf("vllm: kv_offload spec_name \"FSOffloadingSpec\" is not modelled: vLLM 3b3ffc97 "+
			"registers it (vllm/v1/kv_offload/factory.py:70@3b3ffc97), and the engine builds CPUOffloadingSpec and "+
			"TieringOffloadingSpec (%s)", issueSim+"2889")
	}
	if c.Spec == "TieringOffloadingSpec" {
		// Each secondary tier type vLLM 3b3ffc97 registers is built if modelledTiers holds it and
		// refused by name otherwise; refuseNotVisible has refused any other. CPUOffloadingSpec reads
		// no secondary_tiers.
		for i, t := range c.SecondaryTiers {
			typ, _ := t["type"].(string)
			if modelledTiers[typ] {
				continue
			}
			return nil, fmt.Errorf("vllm: kv_offload secondary_tiers[%d] type %q is not modelled: TieringOffloadingSpec runs only "+
				"its CPU primary tier here (vllm/v1/kv_offload/tiering/factory.py:146-174@3b3ffc97; %s)", i, typ, issueSim+"2621")
		}
	}
	if c.SyncLoadBudgetBytes != 0 {
		// A positive budget loads a hit inside the step that schedules it (_reserve_sync_load,
		// offloading/scheduler.py:1195-1218@3b3ffc97); the engine models only the asynchronous load.
		return nil, fmt.Errorf("vllm: kv_offload sync_load_budget_bytes %d is not modelled: vLLM 3b3ffc97 loads a hit "+
			"synchronously within that budget (_reserve_sync_load, offloading/scheduler.py:1195-1218@3b3ffc97), and "+
			"the engine models only the asynchronous load; leave it out or state 0 (%s)", c.SyncLoadBudgetBytes, issueSim+"2889")
	}
	if err := offloading.Check(offloading.Options{SpecName: c.Spec, EvictionPolicy: c.EvictionPolicy}); err != nil {
		return nil, fmt.Errorf("vllm: %w", err)
	}
	bs := s.BlockSize()
	bpc := 1
	if c.BlocksPerChunk != nil && c.BlockSize != 0 {
		return nil, fmt.Errorf("vllm: kv_offload states both block_size and blocks_per_chunk: vLLM accepts only " +
			"one of them (vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py:111-115@3b3ffc97)")
	}
	if c.BlocksPerChunk != nil {
		if *c.BlocksPerChunk <= 0 {
			return nil, fmt.Errorf("vllm: kv_offload.blocks_per_chunk %d must be greater than 0, which vLLM requires "+
				"(vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py:117-121@3b3ffc97)", *c.BlocksPerChunk)
		}
		bpc = *c.BlocksPerChunk
	} else if c.BlockSize != 0 {
		if c.BlockSize < 0 || c.BlockSize%bs != 0 {
			return nil, fmt.Errorf("vllm: kv_offload.block_size %d must be a multiple of the GPU block size %d "+
				"(offloading/config.py:130-143@3b3ffc97)", c.BlockSize, bs)
		}
		bpc = c.BlockSize / bs
	}
	// vLLM offloads only the prefix-cacheable groups (get_offloading_group_ids, offloading/config.py:38-45
	// @3b3ffc97): a ring or a bounded-replay window (DeepSeek V4.1's) is not offloaded.
	var groups []offloading.Group
	var kvGroups []int
	extra := max(0, spec.PrefillLookahead-1)
	for g := 0; g < s.KV.NumGroups(); g++ {
		if !s.KV.PrefixCacheable(g) {
			continue
		}
		spec := s.KV.GroupSpec(g)
		gb := s.KV.GroupBlockSize(g)
		gr := offloading.Group{BlockSize: gb}
		if spec.Window > 0 {
			gr.Window, gr.ExtraRetained = spec.Window, extra
		}
		if spec.Kind == kv.Mamba {
			if spec.MambaCacheMode != "align" {
				return nil, fmt.Errorf("vllm: a KV connector beside Mamba cache mode %q is not modelled: only align keeps "+
					"states a connector can store (%s)", spec.MambaCacheMode, issueSim+"2597")
			}
			// A prefix-cacheable Mamba group is one with mamba_cache_mode align
			// (is_mamba_prefix_caching_group); the connector stores its states from the KV cache manager's hand-offs.
			gr.Mamba = true
		}
		groups = append(groups, gr)
		kvGroups = append(kvGroups, g)
	}
	if len(groups) == 0 {
		return nil, fmt.Errorf("vllm: kv_offload finds no eligible KV cache group: none is prefix-cacheable " +
			"(KV offloading found no eligible cache groups, offloading/config.py:89-90@3b3ffc97)")
	}
	page := c.PageSize
	if page == 0 {
		page = 4096
	}
	promptOnly := c.OffloadPromptOnly == nil || *c.OffloadPromptOnly
	world := max(c.Workers, 1)
	copies := c.Copies
	if copies == 0 {
		copies = world
	}
	if copies < 1 || copies > world || world%copies != 0 {
		return nil, fmt.Errorf("vllm: kv_offload.copies %d: the CPU tier holds one copy of a block per worker (%d) or, "+
			"for the replicated latent layout, one a host, a divisor of the workers (cpu/spec.py:184-190, 272-273@3b3ffc97)", copies, world)
	}
	// CPUOffloadingSpec's sizing (cpu/spec.py:181-229@3b3ffc97): fewer copies than workers is the
	// replicated layout, one copy a host (kernelmodel OffloadCopies), so local_world_size is
	// world / copies and region_copies is copies. TieringOffloadingSpec keeps one shared row a
	// chunk (SHARED_REGION_PER_RANK False, tiering/spec.py:107@3b3ffc97).
	replicated := copies < world
	shared := replicated
	if c.SharedRegion != nil {
		// Without a shared region vLLM keeps world_size copies whatever replicated_layout says
		// (replicated_layout and _uses_shared_region, cpu/spec.py:184@3b3ffc97).
		shared = *c.SharedRegion
		replicated = replicated && shared
	}
	perRankShared := shared && (c.Spec != "TieringOffloadingSpec" || replicated)
	chunks, chunkBytes, infoBytesPerChunk := offloading.CPUSizing(offloading.CPUSizingInput{CPUBytes: c.CPUBytes,
		WorkerBytesPerBlock: c.BytesPerBlock, WorldSize: world, LocalWorldSize: world / copies, BlocksPerChunk: bpc,
		Alignment: page, Replicated: replicated, SharedRegion: perRankShared})
	if chunks < 1 {
		return nil, fmt.Errorf("vllm: kv_offload.cpu_bytes %d holds no chunk of %d block(s) of %d bytes for %d "+
			"worker copies (cpu/spec.py:184-211@3b3ffc97)", c.CPUBytes, bpc, c.BytesPerBlock, copies)
	}
	tiers, err := buildTiers(c, bpc, bs, chunkBytes, chunks, tierNamespace(s, bpc, world, layout, c.MLA))
	if err != nil {
		return nil, err
	}
	// The connector reads prefix_cache_retention_interval from the same CacheConfig as the KV cache
	// manager (offloading/state.py:162@3b3ffc97); with Mamba groups only 0 or unset is accepted
	// (offloading/state.py:211-216@3b3ffc97; MambaModelConfig, vllm/model_executor/models/config.py:1354-1359@3b3ffc97).
	// A model without Mamba groups is modelled with dense retention, as before.
	var retention *int
	for _, g := range groups {
		if g.Mamba {
			retention = s.RetentionInterval()
		}
	}
	conn, err := offloading.New(offloading.Config{RetentionInterval: retention, Groups: groups, KVGroups: kvGroups, BlocksPerChunk: bpc, TokensPerHash: s.KV.HashBlockSize(),
		NumChunks: chunks, OffloadPromptOnly: promptOnly, PrefixCaching: prefixCaching, Workers: world,
		EvictionPolicy: c.EvictionPolicy, Manager: tiers.manager()})
	if err != nil {
		return nil, fmt.Errorf("vllm: %w", err)
	}
	stats, err := newOffloadStats(c, conn, tiers, chunks, bpc, infoBytesPerChunk, s.MaxModelLen(), world, copies)
	if err != nil {
		return nil, err
	}
	o := &offload{stats: stats, conn: conn, kvGroups: kvGroups, numGroups: s.KV.NumGroups(), blockSize: bs, at: at, next: new(engine.TransferID), early: map[engine.TransferID]bool{}, jobs: map[engine.TransferID]int{}, ids: map[int]engine.TransferID{},
		groups: map[engine.TransferID][]int{}, flushed: map[int][]int{}, recv: map[string]bool{}, loadReq: map[int]string{}, tiers: tiers}
	// kv_both: the CPU tier is both stored to and loaded from.
	if err := install(conn, sched.ConnectorConfig{Consumer: true, Producer: true}); err != nil {
		return nil, fmt.Errorf("vllm: %w", err)
	}
	return o, nil
}

// started reports the jobs a schedule's metadata lists as transfers: the step's loads, then its
// stores, each in job order. The jobs it tells the worker to flush complete with the step.
func (o *offload) started(batch int, cb any) []engine.Transfer {
	if o == nil {
		return nil
	}
	if o.multi != nil {
		cb = cb.(multi.Meta).At(o.child)
	}
	m, ok := cb.(offloading.Meta)
	if !ok {
		return nil
	}
	var out []engine.Transfer
	add := func(j offloading.Job, kind engine.TransferKind) {
		id := o.newID()
		o.jobs[id], o.ids[j.ID] = j.ID, id
		sizes := make([]int, o.numGroups)
		for i, n := range j.GroupSizes {
			sizes[o.kvGroups[i]] = n
		}
		o.groups[id] = sizes
		// Tokens are the widest group's blocks: every group is at one block size (offloading.New),
		// and a full-attention group moves every block of the range, a window only its own.
		widest := 0
		for _, n := range j.GroupSizes {
			widest = max(widest, n)
		}
		// Move is the same transfer in the cost model's terms: the catalog device the tier name "cpu" stands
		// for (cpu_dram), a load from it or a store to it, on the node that holds the tier at both ends.
		move := plan.Transfer{Tokens: units.Tokens(widest * o.blockSize), From: o.at, To: o.at, Tier: placement.CPUDRAM,
			Kind: plan.TransferToTier}
		if kind == engine.TransferLoad {
			move.Kind = plan.TransferFromTier
		}
		o.stats.started(j, kind == engine.TransferLoad)
		out = append(out, engine.Transfer{ID: id, Request: j.Req, Kind: kind, Tier: "cpu",
			Tokens: widest * o.blockSize, Blocks: len(j.GPU), Move: move})
	}
	for _, j := range m.Loads {
		o.loadReq[j.ID] = j.Req
		add(j, engine.TransferLoad)
	}
	for _, j := range m.Stores {
		add(j, engine.TransferStore)
	}
	out = append(out, o.tierTransfers()...)
	if len(m.Flush) > 0 {
		o.flushed[batch] = append([]int(nil), m.Flush...)
	}
	o.lastFlush = append(o.lastFlush[:0], m.Flush...)
	return out
}

// newID is the next transfer's ID (stride, lane).
func (o *offload) newID() engine.TransferID {
	*o.next++
	return (*o.next-1)*engine.TransferID(max(o.stride, 1)) + engine.TransferID(o.lane) + 1
}

// groupSizes is a transfer in flight's GPU blocks in each KV cache group, nil for one this
// offload did not start.
func (o *offload) groupSizes(id engine.TransferID) []int {
	if o == nil {
		return nil
	}
	return o.groups[id]
}

// done records a transfer's end for the next applied output. A failed transfer is refused as not
// modelled: at the pin vLLM's offloading worker marks a failed job completed unsuccessfully, a
// failed load fails its request's receive and a failed sync load raises
// (vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py:326-336@3b3ffc97; fa3b9d1377),
// none of which this engine runs.
func (o *offload) done(id engine.TransferID, ok bool) error {
	if o == nil {
		return engine.ErrUnknownTransfer
	}
	if o.early[id] {
		delete(o.early, id)
		return nil
	}
	if tier, err := o.tierDone(id, ok); tier {
		return err
	}
	j, known := o.jobs[id]
	if !known {
		return engine.ErrUnknownTransfer
	}
	if !ok {
		return fmt.Errorf("vllm: offload transfer %d failed, which is not modelled: vLLM's offloading worker "+
			"then fails the request's receive or raises (offloading/worker.py:326-336@3b3ffc97)", id)
	}
	o.complete(j)
	return nil
}

func (o *offload) complete(j int) {
	id := o.ids[j]
	delete(o.jobs, id)
	delete(o.groups, id)
	delete(o.ids, j)
	delete(o.flushed, j)
	o.completed = append(o.completed, j)
	if r, isLoad := o.loadReq[j]; isLoad {
		delete(o.loadReq, j)
		o.recv[r] = true
	}
}

// take is the outcome the workers report with batch's applied output, once: the jobs completed
// since the last, and the jobs batch's own metadata flushed, each by every worker, in job order, and the requests whose
// load completed, by request ID (the transport's order, oracle/mocks.json).
func (o *offload) take(batch int) (jobs []offloading.Completion, recv []string) {
	if o == nil {
		return nil, nil
	}
	for _, j := range o.flushed[batch] {
		if id, inFlight := o.ids[j]; inFlight {
			o.early[id] = true
			o.complete(j)
		}
	}
	delete(o.flushed, batch)
	o.tierStep()
	sort.Ints(o.completed)
	for _, j := range o.completed {
		o.stats.completed(j)
		jobs = append(jobs, offloading.Completion{Job: j, Workers: o.conn.Workers()})
	}
	for r := range o.recv {
		recv = append(recv, r)
	}
	sort.Strings(recv)
	o.completed, o.recv = nil, map[string]bool{}
	return jobs, recv
}

// offloadTiers are the KV tiers below GPU memory a pool's offload makes: the CPU tier, the catalog's
// cpu_dram. Its capacity per rank is cpu_bytes_to_use over the workers, which each hold their share
// (cpu/spec.py:173-226@3b3ffc97). A pool with no offload has none.
func offloadTiers(c *offloadConfig) []plan.KVTier {
	if c == nil {
		return nil
	}
	cpu := plan.KVTier{Device: placement.CPUDRAM, Bytes: units.Rank(units.Bytes(c.CPUBytes / int64(max(c.Workers, 1))))}
	return append([]plan.KVTier{cpu}, secondaryPlanTiers(c)...)
}

// workerMeta is the worker metadata the next applied output carries for the jobs completed: the
// offload connector's own, or, beside other connectors, the list's with the offload's at its index
// (MultiKVConnectorWorkerMetadata, multi_connector.py:57-74@3b3ffc97).
func (o *offload) workerMeta(jobs []offloading.Completion) any {
	if o.multi == nil {
		return jobs
	}
	wm := make(multi.WorkerMeta, o.multi.Len())
	wm[o.child] = jobs
	return wm
}

// enableKVEvents turns on the offload connector's KV events — the CPU tier's, and each secondary
// tier's whose enable_kv_events is set — so each step's Result carries them beside the GPU block
// pool's. The engine calls it when the global enable_kv_cache_events is on (EnableKVEvents).
func (o *offload) enableKVEvents() {
	if o == nil {
		return
	}
	o.conn.EnableEvents()
	o.tiers.enableEvents()
}

// kvEvents is the offload connector's KV events of the last step in the contract's form, published
// beside the GPU block pool's (OffloadingConnector.take_events, offloading_connector.py:250-252@3b3ffc97).
// Each block names the tier it cached on — "cpu" for the CPU tier, "storage" for a storage tier (fs
// or obj, medium STORAGE) — and its hash is the decimal 64-bit the GPU event used
// (maybe_convert_block_hash), so the router keys the tier's copy onto the same prefix chain. Only
// prefix-indexable groups' blocks are kept, as the GPU path's indexable is, and the events are
// location-only (no tokens or parent), which the router takes for a non-device tier.
func (o *offload) kvEvents(s *sched.Scheduler) []engine.KVEvent {
	if o == nil {
		return nil
	}
	var out []engine.KVEvent
	for _, ev := range o.conn.TakeEvents() {
		tier := offloadTierName(ev.Medium)
		for _, k := range ev.Keys {
			// The key's group is the index into the offloaded groups, not the KV cache group id; they
			// differ on a model that offloads only some groups (a hybrid model, e.g. DeepSeek V4.1).
			// kvGroups maps it to the KV group the router keys by and PrefixIndexable is asked about,
			// as the GPU path's events carry the KV group id directly.
			oi := k.Group()
			if oi < 0 || oi >= len(o.kvGroups) {
				continue
			}
			g := o.kvGroups[oi]
			if !s.KV.PrefixIndexable(uint32(g)) {
				continue
			}
			hb := k.HashBytes()
			if len(hb) < 8 {
				continue
			}
			gi := g
			out = append(out, engine.KVEvent{Removed: ev.Removed, Tier: tier, GroupIdx: &gi,
				Hash: strconv.FormatUint(binary.BigEndian.Uint64(hb[len(hb)-8:]), 10)})
		}
	}
	return out
}

// offloadTierName is the router tier a medium names: the llm-d router keys a block's tier by the
// medium string, lowercased (DeviceTier). vLLM 3b3ffc97 publishes only CPU and STORAGE from the
// connector.
func offloadTierName(m offloading.Medium) string {
	switch m {
	case offloading.MediumCPU:
		return "cpu"
	case offloading.MediumStorage:
		return "storage"
	}
	return ""
}
