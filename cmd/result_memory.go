package cmd

import (
	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/sim/cluster"
)

// poolMemory is the memory breakdown of one pool's GPU, as the engine sized its KV pool at
// start-up: the device's memory as the driver reports it, the share the engine budgets for the
// pool, and what that share is spent on. It is the Result's reports.kernel.<role>.memory, carried
// as an untyped component report: blis schema result does not describe its fields yet, so its
// shape is unstable until SUB-19 types it in substrate/contracts/spec/result
// (inference-sim/inference-sim#2761). A client that reads it, including ConfigIQ, must treat it as
// provisional. Every figure is in bytes; the figures in PerGPU are one GPU's (the kernel's rank,
// one tensor-parallel shard), and PerReplica holds the same figures summed over the GPUs of one
// replica.
//
// The parts add up to the budget:
//
//	weights + activation_peak + cuda_graph + eplb_redundant + comm_buffers + non_torch_in_budget
//	  + engine_buffers + lora_reserved + kv_pool + slack == budget
//
// except that cuda_graph is left out of the sum when CUDAGraphInBudget is false: vLLM's
// profiler then does not estimate the graphs, and the engine does not take them from the
// budget. Slack is the part of the budget no term claims: zero for an engine that charges every
// admitted term (vLLM), and the figure an engine that subtracts its weights and a flat
// memory-fraction slack leaves instead (SGLang). It can be negative when the kernel's other
// fixed terms exceed the share such an engine sets aside, which is stated rather than hidden.
//
// Engine is the serving runtime whose sizing the block states, so a client that models more than
// one engine can read each block on its own terms. DataParallel is the width of one instance's
// data-parallel group, and AggregateBlocks is the KV blocks one instance holds: blocks x
// DataParallel where the engine sizes its DP cores into one pool (a model with experts), and the
// per-rank count where data parallelism is replicas.
type poolMemory struct {
	Engine string      `json:"engine"`
	PerGPU memoryBytes `json:"per_gpu"`
	// PerReplica is PerGPU times GPUsPerReplica. Absent under pipeline parallelism, where the
	// stages hold different weights and the per-GPU figures are one stage's.
	PerReplica *memoryBytes `json:"per_replica,omitempty"`
	// CUDAGraphInBudget is whether the CUDA-graph estimate was taken from the budget.
	CUDAGraphInBudget bool `json:"cuda_graph_in_budget"`
	// GPUsPerReplica is the GPUs one replica (one engine core) occupies.
	GPUsPerReplica int `json:"gpus_per_replica"`
	// DataParallel is the data-parallel width of one instance.
	DataParallel int `json:"data_parallel"`
	// BlockSizeTokens is the tokens one KV block holds.
	BlockSizeTokens int64 `json:"block_size_tokens"`
	// KVBytesPerBlock is the bytes one KV block takes on one GPU, as the kernel prices it.
	// Absent when the kernel states none (a model whose every layer's cache is bounded).
	KVBytesPerBlock int64 `json:"kv_bytes_per_block,omitempty"`
	// NumGPUBlocks is the blocks the KV pool is sized to hold on one GPU, the count the engine's
	// start-up sizing produces (vLLM's num_gpu_blocks). Where the pool holds one KV cache group,
	// NumGPUBlocks x BlockSizeTokens is the pool's token capacity on one GPU.
	NumGPUBlocks int64 `json:"num_gpu_blocks,omitempty"`
	// KVBlocks is the blocks of the pool a request can use on one data-parallel rank: the
	// instance's per-rank count. An engine that reserves a null block reports it one less than
	// NumGPUBlocks (vLLM keeps block 0 as its null block); one that does not reports the two the
	// same. For a pool of several instances it is the smallest. Absent when no instance of the
	// pool ran.
	KVBlocks int64 `json:"kv_blocks,omitempty"`
	// AggregateBlocks is the usable KV blocks one instance holds: KVBlocks times DataParallel
	// where the engine sizes its DP cores into one pool, KVBlocks otherwise. Absent when no
	// instance of the pool ran.
	AggregateBlocks int64 `json:"aggregate_blocks,omitempty"`
}

// memoryBytes is the split of a GPU's memory, or of a replica's.
type memoryBytes struct {
	// DeviceTotal is the device's total memory: the CUDA driver's figure, or the memory.total
	// nvidia-smi states where the engine reads that instead.
	DeviceTotal int64 `json:"device_total_bytes"`
	// Budget is the memory the pool may use: DeviceTotal times gpu_memory_utilization, rounded
	// up to a byte, or Fixed plus kv_cache_memory_bytes when kv_cache_memory_bytes is stated. An
	// engine that budgets from the device's free memory before the weights load states that
	// figure instead.
	Budget int64 `json:"budget_bytes"`
	// Weights is the model parameters resident on the GPU.
	Weights int64 `json:"weights_bytes"`
	// ActivationPeak is the transient scratch at the batched-token bound.
	ActivationPeak int64 `json:"activation_peak_bytes"`
	// CUDAGraph is the CUDA-graph capture estimate; zero when capture is off.
	CUDAGraph int64 `json:"cuda_graph_bytes"`
	// EPLBRedundant is the redundant expert replicas; zero when EPLB is off.
	EPLBRedundant int64 `json:"eplb_redundant_bytes"`
	// CommBuffers is the collective and all-to-all buffers.
	CommBuffers int64 `json:"comm_buffers_bytes"`
	// NonTorchInBudget is the non-torch memory the GPU grows inside the budget while the
	// engine loads and profiles.
	NonTorchInBudget int64 `json:"non_torch_in_budget_bytes"`
	// EngineBuffers is the GPU buffers and workspaces the engine allocates before the
	// budget's profiling.
	EngineBuffers int64 `json:"engine_buffers_bytes"`
	// LoRAReserved is the static LoRA adapter reservation the GPU gives up before the KV pool
	// is sized; zero without adapters or when kv_cache_memory_bytes is stated (the profiling
	// that nets it out is skipped).
	LoRAReserved int64 `json:"lora_reserved_bytes"`
	// KVPool is what is left for the KV cache: Budget minus every part above and Slack.
	KVPool int64 `json:"kv_pool_bytes"`
	// Slack is the part of the budget that neither an admitted fixed term nor the KV pool
	// claims: an engine's memory-fraction slack and any device reservation it leaves. Zero when
	// the engine charges every admitted term to the budget.
	SlackBytes int64 `json:"slack_bytes"`
}

// scaled is b with every figure multiplied by n.
func (b memoryBytes) scaled(n int64) memoryBytes {
	return memoryBytes{
		DeviceTotal:      b.DeviceTotal * n,
		Budget:           b.Budget * n,
		Weights:          b.Weights * n,
		ActivationPeak:   b.ActivationPeak * n,
		CUDAGraph:        b.CUDAGraph * n,
		EPLBRedundant:    b.EPLBRedundant * n,
		CommBuffers:      b.CommBuffers * n,
		NonTorchInBudget: b.NonTorchInBudget * n,
		EngineBuffers:    b.EngineBuffers * n,
		LoRAReserved:     b.LoRAReserved * n,
		KVPool:           b.KVPool * n,
		SlackBytes:       b.SlackBytes * n,
	}
}

// poolKVBlocks is the per-rank KV blocks each opened pool's instances were built with, by pool
// role: the smallest per-rank count among the instances taking that pool's configuration (every
// instance of a colocated run; shared prefill-decode instances take the decode pool's per
// cluster.DeploymentConfig.resolveConfigForRole, "decode wins"). A role with no such instance
// is absent.
func poolKVBlocks(cs *cluster.ClusterSimulator) map[string]int64 {
	out := map[string]int64{}
	membership := cs.PoolMembership()
	for _, inst := range cs.Instances() {
		role := "colocated"
		if len(membership) > 0 {
			r := membership[string(inst.ID())]
			switch {
			case r.Has(cluster.PoolRoleDecode):
				role = "decode"
			case r.Has(cluster.PoolRolePrefill):
				role = "prefill"
			default:
				continue
			}
		}
		if n := inst.PerRankKVBlocks(); n > 0 && (out[role] == 0 || n < out[role]) {
			out[role] = n
		}
	}
	return out
}

// memorySection is each opened pool's memory breakdown, keyed by pool role, for the Result's
// reports.kernel. Empty when no kernel was opened. A pool whose memory cannot be split is left
// out with a warning: the run has already sized its KV pool from the same figures, so this does
// not happen for a run that started.
func memorySection(models []*engineModel, cs *cluster.ClusterSimulator) map[string]poolMemory {
	if scenarioEngine.Kind == engineKindSGLang {
		return sglangMemorySection()
	}
	out := map[string]poolMemory{}
	blocks := poolKVBlocks(cs)
	for _, m := range models {
		role := string(m.Role())
		pm, err := poolMemoryOf(m, loraReservedBytesForKV, blocks[role])
		if err != nil {
			logrus.Warnf("reports.kernel.%s.memory omitted: %v", role, err)
			continue
		}
		out[role] = pm
	}
	return out
}
