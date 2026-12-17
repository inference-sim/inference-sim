// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/simple_kv_offload/sizing.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also the _derive_cpu_config and _estimate_lazy_target_blocks helpers of
// vllm/v1/simple_kv_offload/manager.py at the same commit.

// Package simplecpu models vLLM's SimpleCPUOffloadConnector scheduler side
// (vllm/distributed/kv_transfer/kv_connector/v1/simple_cpu_offload_connector.py and
// vllm/v1/simple_kv_offload/manager.py@3b3ffc97): a block-granular host (CPU or disk) KV mirror of
// one engine's own cache, with asynchronous whole-block stores and loads, an eager and a lazy
// store policy, and a host BlockPool whole-block LRU (cpupool.go). It is the SimpleCPUOffload
// counterpart of core/connector/offloading, which models the richer chunk-granular
// OffloadingConnector.
package simplecpu

import "fmt"

// cdiv is vllm.utils.math_utils.cdiv.
func cdiv(a, b int) int {
	if b <= 0 {
		return 0
	}
	return (a + b - 1) / b
}

// NumOffloadBlocks is num_offload_blocks (sizing.py@3b3ffc97): how many blocks of the pipeline
// stage with the largest blocks fit in capacityBytes, or, with no pipeline stages,
// blocks of defaultBytesPerBlock. Never fewer than one.
func NumOffloadBlocks(capacityBytes int64, stageBytesPerBlock []int64, defaultBytesPerBlock int64) int {
	largest := defaultBytesPerBlock
	if len(stageBytesPerBlock) > 0 {
		largest = stageBytesPerBlock[0]
		for _, b := range stageBytesPerBlock[1:] {
			if b > largest {
				largest = b
			}
		}
	}
	if largest <= 0 {
		return 1
	}
	n := capacityBytes / largest
	if n < 1 {
		return 1
	}
	return int(n)
}

// DeriveNumCPUBlocks is _derive_cpu_config's num_cpu_blocks (manager.py:280-328@3b3ffc97): the
// offload pool's block count. Without an explicit override it is num_offload_blocks over
// cpuCapacityBytes with the GPU's own per-block size (gpu_total_bytes // num_gpu_blocks) as the
// default; an explicit override must lie in 1..local_capacity, local_capacity being the blocks the
// byte budget still bounds (num_gpu_blocks * cpu_capacity // gpu_total_bytes). stageBytesPerBlock
// are the GPU KVCacheConfig's pipeline-stage bytes_per_block (empty for a single stage).
func DeriveNumCPUBlocks(numGPUBlocks int, gpuTotalBytes, cpuCapacityBytes int64, stageBytesPerBlock []int64, override *int) (int, error) {
	if numGPUBlocks <= 0 || gpuTotalBytes <= 0 {
		return 0, fmt.Errorf("simplecpu: num_gpu_blocks (%d) and gpu_total_bytes (%d) must be > 0", numGPUBlocks, gpuTotalBytes)
	}
	localCapacity := int(int64(numGPUBlocks) * cpuCapacityBytes / gpuTotalBytes)
	if override == nil {
		return NumOffloadBlocks(cpuCapacityBytes, stageBytesPerBlock, gpuTotalBytes/int64(numGPUBlocks)), nil
	}
	if *override <= 0 || *override > localCapacity {
		return 0, fmt.Errorf("simplecpu: num_cpu_blocks=%d must be between 1 and local offload capacity %d", *override, localCapacity)
	}
	return *override, nil
}

// LazyGroup is one KV cache group as _estimate_lazy_target_blocks reads it
// (manager.py:330-352@3b3ffc97): whether it is prefix-cacheable, whether it is a Mamba group, its
// sliding window in tokens (0 for full attention), and its resolved block size (already scaled by
// decode_context_parallel_size via resolve_dcp_kv_block_size by the caller).
type LazyGroup struct {
	PrefixCacheable bool
	Mamba           bool
	SlidingWindow   int
	BlockSize       int
}

// EstimateLazyTargetBlocks is _estimate_lazy_target_blocks (manager.py:330-352@3b3ffc97): the GPU
// blocks to keep available (free or offloaded) per step in lazy mode. A non-prefix-cacheable
// sliding-window group (bounded-replay SWA, DSV4.1) is never offloaded but still draws blocks from
// the same free queue for each scheduled token; a Mamba group reserves two; a prefix-cacheable
// sliding window its window plus one; any other prefix-cacheable group a step's batched tokens. The
// sum is scaled by 1 + WATERMARK_RATIO, WATERMARK_RATIO being 1.0.
func EstimateLazyTargetBlocks(groups []LazyGroup, maxNumBatchedTokens int) int {
	target := 0
	for _, g := range groups {
		switch {
		case !g.PrefixCacheable:
			// Only a sliding-window (bounded-replay SWA) non-cacheable group draws blocks.
			if g.SlidingWindow > 0 {
				target += cdiv(maxNumBatchedTokens, g.BlockSize)
			}
		case g.Mamba:
			target += 2
		case g.SlidingWindow > 0:
			target += cdiv(g.SlidingWindow, g.BlockSize) + 1
		default:
			target += cdiv(maxNumBatchedTokens, g.BlockSize)
		}
	}
	// int(target * (1 + WATERMARK_RATIO)) with WATERMARK_RATIO = 1.0.
	return target * 2
}
