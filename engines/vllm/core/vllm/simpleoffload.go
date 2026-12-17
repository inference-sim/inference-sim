// Original to blis-vllm.

package vllm

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/simplecpu"
	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/engines/vllm/core/placement"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// simpleCPUConnector is vLLM's SimpleCPUOffloadConnector, selected by kv_offload.connector
// (vllm/distributed/kv_transfer/kv_connector/v1/simple_cpu_offload_connector.py@3b3ffc97). Its
// scheduler side is modelled in core/connector/simplecpu; this file is the engine's build path for
// it, the sibling of buildOffload.
const simpleCPUConnector = "SimpleCPUOffloadConnector"

// validKVOffloadBackends are kv_offload_backend's accepted values
// (simple_cpu_offload_connector.py:58@3b3ffc97).
var validKVOffloadBackends = map[string]bool{"cpu": true, "disk": true}

// defaultCPUCapacityBytes is DEFAULT_CPU_CAPACITY_BYTES (8 GiB), the SimpleCPUOffloadConnector's
// cpu_bytes_to_use when it is unstated (simple_cpu_offload_connector.py:55-56, 106-108@3b3ffc97).
const defaultCPUCapacityBytes int64 = 8 * (1 << 30)

// defaultDiskCapacityBytes is the disk backend's disk_capacity_bytes when it is unstated: vLLM's
// 100 GiB default (simple_cpu_offload_connector.py:148-149@3b3ffc97).
const defaultDiskCapacityBytes int64 = 100 * (1 << 30)

// buildSimpleOffload installs vLLM's SimpleCPUOffloadConnector on the scheduler and returns its
// worker side (simpleoffloadworker.go). It sizes the host pool from the per-rank byte budget (cpu
// backend) or disk_capacity_bytes (disk backend) via the sizing helpers that mirror
// _derive_cpu_config, builds the Scheduler over that pool bound to the engine's real GPU block pool
// (bind_gpu_block_pool: s.KV.Pool), wraps it as a sched.Connector, and installs it. The worker side
// prices each step's load/store move from Move.Tier — the cpu backend's host DRAM copy at cpu_dram,
// the disk backend's CPU-mediated local write/read at the disk device class (DiskDeviceClass,
// nvme_gen4_local), its sourced coefficient in registry cost-model-offload-tiers (#3114).
//
// Scope, matching the model (core/connector/simplecpu): one full-attention KV cache group,
// synchronous scheduling, no drafter. A multi-group/hybrid layout is refused by name.
func buildSimpleOffload(s *sched.Scheduler, c *offloadConfig, at plan.Endpoint, install installer) (*simpleOffload, error) {
	if c.Connector != simpleCPUConnector {
		return nil, fmt.Errorf("vllm: buildSimpleOffload called for connector %q", c.Connector)
	}
	// One full-attention KV cache group only: the model and its oracle (run_simplecpu.py) cover no
	// hybrid/HMA, Mamba-boundary or multi-group layout, so refuse rather than mis-run one.
	if n := s.KV.NumGroups(); n != 1 {
		return nil, fmt.Errorf("vllm: kv_offload.connector SimpleCPUOffloadConnector is modelled for one "+
			"full-attention KV cache group, but the model has %d groups (core/connector/simplecpu, #3114)", n)
	}
	if spec := s.KV.GroupSpec(0); spec.Kind == kv.Mamba || spec.Window > 0 || !s.KV.PrefixCacheable(0) {
		return nil, fmt.Errorf("vllm: kv_offload.connector SimpleCPUOffloadConnector is modelled for a single " +
			"prefix-cacheable full-attention group (no sliding window, no Mamba); this model's group is not one (#3114)")
	}
	// cpu_bytes_to_use is OPTIONAL for the SimpleCPUOffloadConnector: vLLM defaults it to
	// DEFAULT_CPU_CAPACITY_BYTES (8 GiB) when unstated (simple_cpu_offload_connector.py:106-108,
	// 55-56@3b3ffc97), unlike the OffloadingConnector (which requires it). Apply the default rather
	// than refuse a config vLLM accepts.
	cpuBytes := c.CPUBytes
	if cpuBytes <= 0 {
		cpuBytes = defaultCPUCapacityBytes
	}
	if c.BytesPerBlock <= 0 {
		return nil, fmt.Errorf("vllm: kv_offload.bytes_per_block must be stated: one worker's KV bytes a GPU block, " +
			"which sizes the host pool (manager.py:280-328@3b3ffc97); the caller's memory model states it")
	}
	backend := c.KVOffloadBackend
	if backend == "" {
		backend = "cpu"
	}
	if !validKVOffloadBackends[backend] {
		return nil, fmt.Errorf("vllm: kv_offload.kv_offload_backend %q: want cpu or disk "+
			"(simple_cpu_offload_connector.py:58@3b3ffc97)", backend)
	}

	world := c.Workers
	if world < 1 {
		world = 1
	}
	// cpu_bytes_to_use is server-wide and divided among the ranks; cpu_bytes_to_use_per_rank
	// overrides (simple_cpu_offload_connector.py:109-122@3b3ffc97).
	perRank := cpuBytes / int64(world)
	if c.CPUBytesPerRank > 0 {
		perRank = c.CPUBytesPerRank
	}
	// The disk backend sizes the pool from disk_capacity_bytes, which is also OPTIONAL: vLLM
	// defaults it to 100 GiB when unstated (simple_cpu_offload_connector.py:148-149@3b3ffc97).
	capacity := perRank
	if backend == "disk" {
		disk := c.DiskCapacityBytes
		if disk <= 0 {
			disk = defaultDiskCapacityBytes
		}
		capacity = disk
	}
	var override *int
	if c.NumCPUBlocks > 0 {
		n := c.NumCPUBlocks
		override = &n
	}
	// num_cpu_blocks from the byte budget (no pipeline stages here; the GPU per-block size is
	// BytesPerBlock, so local capacity == capacity / BytesPerBlock) (manager.py:280-328@3b3ffc97).
	numCPUBlocks, err := simplecpu.DeriveNumCPUBlocks(1, c.BytesPerBlock, capacity, nil, override)
	if err != nil {
		return nil, fmt.Errorf("vllm: kv_offload: %w", err)
	}
	// The medium labels the backend: the cpu backend writes host DRAM ("cpu", priced at cpu_dram),
	// the disk backend a local file-backed pool ("storage", priced at the disk device class). The
	// disk device class comes from the scenario tier (offloadOf), required for the disk backend.
	medium, device, label := simplecpu.MediumCPU, placement.CPUDRAM, "cpu"
	if backend == "disk" {
		if c.DiskDeviceClass == "" {
			return nil, fmt.Errorf("vllm: kv_offload.disk_device_class must be stated for the disk backend: the " +
				"local disk's catalog device class, which prices its CPU-mediated transfers (#3114)")
		}
		medium, device, label = simplecpu.MediumStorage, c.DiskDeviceClass, "storage"
	}
	cfg := simplecpu.Config{
		BlockSize:     s.BlockSize(),
		HashBlockSize: s.KV.HashBlockSize(),
		Lazy:          c.LazyOffload,
		WorldSize:     world,
		NumCPUBlocks:  numCPUBlocks,
		Medium:        medium,
	}
	// Lazy mode keeps target_free GPU blocks available each step (_estimate_lazy_target_blocks over
	// the single full-attention group); eager mode does not read it.
	if cfg.Lazy {
		cfg.TargetFree = simplecpu.EstimateLazyTargetBlocks([]simplecpu.LazyGroup{{
			PrefixCacheable: true, Mamba: false, SlidingWindow: 0, BlockSize: s.KV.GroupBlockSize(0)}},
			s.MaxNumBatchedTokens())
	}
	host := simplecpu.NewBlockPool(numCPUBlocks)
	// bind_gpu_block_pool: the model reads and pins the engine's real GPU block pool through a bridge.
	bridge := simplecpu.NewGPUBridge(s.KV.Pool)
	model := simplecpu.New(cfg, host, bridge)
	conn := simplecpu.NewConnector(s, model, s.KV.HashBlockSize())
	// kv_both: the host pool is both loaded from and stored to.
	if err := install(conn, sched.ConnectorConfig{Consumer: true, Producer: true}); err != nil {
		return nil, fmt.Errorf("vllm: %w", err)
	}
	return newSimpleOffload(s.BlockSize(), world, at, device, label), nil
}
