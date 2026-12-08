// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/mem_cache/pool_host/base.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d):
// HostKVCache.__init__ (:422-482) and _allocate_host_buffer's preflight (:484-512).

package cache

import "fmt"

// HostPoolInput is what HiCache's host KV pool is sized from.
type HostPoolInput struct {
	// DeviceCapacityTokens is the device pool's token capacity (max_total_num_tokens).
	DeviceCapacityTokens int
	// SizePerToken is the host bytes one token's KV takes, over the pool's layers.
	SizePerToken int64
	// HostToDeviceRatio is hicache_ratio; HostSizeGB is hicache_size, in GB (1e9 bytes), 0 when unset.
	HostToDeviceRatio float64
	HostSizeGB        int
	// PageSize is the device page; DCP is the decode-context-parallel width, 0 read as 1.
	PageSize, DCP int
}

// HostPoolTokens is the host pool's token capacity, as HostKVCache.__init__ sizes an independent
// pool (base.py:463-482@c4af57ff). A stated hicache_size wins, as hicache_size x 1e9 // bytes per
// token. Otherwise it is the device capacity times hicache_ratio. One padding page is added, and the
// result is whole pages of page_size / dcp. sync_fixed_hicache_size's minimum over pipeline stages
// changes nothing at pp 1, the only pipeline width Resolve accepts.
func HostPoolTokens(in HostPoolInput) (int, error) {
	dcp := max(in.DCP, 1)
	if in.PageSize < 1 || in.PageSize%dcp != 0 {
		return 0, fmt.Errorf("cache: HiCache host pool page_size (%d) must be a multiple of dcp_size (%d)", in.PageSize, dcp)
	}
	if in.SizePerToken <= 0 {
		return 0, fmt.Errorf("cache: HiCache host pool size per token %d", in.SizePerToken)
	}
	page := in.PageSize / dcp
	var size int
	if in.HostSizeGB > 0 {
		size = int(float64(in.HostSizeGB) * 1e9 / float64(in.SizePerToken))
	} else {
		size = int(float64(in.DeviceCapacityTokens) * in.HostToDeviceRatio)
	}
	pages := size/page + 1
	return pages * page, nil
}

// CheckHostPoolFits is _allocate_host_buffer's preflight (base.py:497-512@c4af57ff): a host pool
// whose bytes exceed the host memory available is refused with SGLang's message. availableBytes is
// what the node leaves to the pool. Hugepage rounding of the mapping (host_memory_preflight) is not
// modelled: the pool is one plain mapping of tokens x bytes per token.
func CheckHostPoolFits(tokens int, sizePerToken, availableBytes int64) error {
	need := int64(tokens) * sizePerToken
	if need > availableBytes {
		return fmt.Errorf("SGLang refuses this configuration: Not enough host memory available. Requesting %.2f GB "+
			"but only have %.2f GB free. Please reduce the size of the hierarchical cache", float64(need)/1e9, float64(availableBytes)/1e9)
	}
	return nil
}
