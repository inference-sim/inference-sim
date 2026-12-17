// Original to blis-vllm.

package vllm

import (
	"fmt"

	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/simplecpu"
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

// buildSimpleCPUOffload validates a SimpleCPUOffloadConnector engine block and constructs its
// scheduler-side model (core/connector/simplecpu): it sizes the host pool from the per-rank byte
// budget (cpu) or disk_capacity_bytes (disk) via the sizing helpers that mirror
// _derive_cpu_config, and builds the Scheduler over that pool. It is the sibling of buildOffload.
//
// The worker-side transfer translation (turning the connector's per-step load/store metadata into
// engine.Transfer jobs the cost model prices, as offload.go's *offload does for the
// OffloadingConnector) is NOT yet threaded through the engine. That — together with the
// sched.Connector adapter that maps a sched.Request/StepOutput onto simplecpu's own view, and the
// GPU block pool binding (bind_gpu_block_pool) — is the remaining engine integration, gated on the
// oracle diff-test (oracle/run_simplecpu.py, #2604 / #3114). Until then this function validates and
// constructs the model (so a malformed config is refused by name), and buildOffload reports the
// gated boundary rather than running a half-wired connector.
func buildSimpleCPUOffload(s *sched.Scheduler, c *offloadConfig) (*simplecpu.Scheduler, error) {
	if c.Connector != simpleCPUConnector {
		return nil, fmt.Errorf("vllm: buildSimpleCPUOffload called for connector %q", c.Connector)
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
	medium := simplecpu.MediumCPU
	if backend == "disk" {
		medium = simplecpu.MediumStorage
	}
	cfg := simplecpu.Config{
		BlockSize:     s.BlockSize(),
		HashBlockSize: s.KV.HashBlockSize(),
		Lazy:          c.LazyOffload,
		WorldSize:     world,
		NumCPUBlocks:  numCPUBlocks,
		Medium:        medium,
	}
	host := simplecpu.NewBlockPool(numCPUBlocks)
	// GPU block pool binding (bind_gpu_block_pool) and the lazy target_free (which reads
	// max_num_batched_tokens) are supplied by the gated engine integration; nil/0 here keeps the
	// constructed model inert until that lands.
	return simplecpu.New(cfg, host, nil), nil
}
