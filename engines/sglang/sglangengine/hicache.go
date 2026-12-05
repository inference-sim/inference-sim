// Original to blis-sglang.

package sglangengine

import (
	"fmt"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"

	"github.com/inference-sim/inference-sim/engines/sglang/config"
	"github.com/inference-sim/inference-sim/engines/sglang/core/hicache"
	"github.com/inference-sim/inference-sim/engines/sglang/core/sched"
)

// storageRefusalIssue is the open issue HiCache's L3 storage is refused with.
const storageRefusalIssue = hicache.StorageRefusalIssue

// refuseHiCache names the part of an enabled hierarchical cache the engine does not run: what
// SGLang's own resolution accepts and the host tier (L2) does not model. The L2 host tier runs; a
// storage backend (L3), the buffer-only host memory mode and the layouts the oracle cannot trace do not.
func refuseHiCache(a *config.ServerArgs) error {
	l2 := hicache.L2Config{WritePolicy: a.HicacheWritePolicy, IOBackend: a.HicacheIoBackend, Layout: a.HicacheMemLayout,
		HostMemoryMode: a.HicacheHostMemoryMode}
	if a.HicacheStorageBackend != nil {
		l2.StorageBackend = *a.HicacheStorageBackend
	}
	if err := l2.Check(); err != nil {
		return fmt.Errorf("sglangengine: %w", err)
	}
	if a.HicacheWritePolicy == "write_back" {
		// The oracle's write-back replay at this pin evicts 6 tokens where the port evicts 30: SGLang's
		// eviction walk now queues write-back victims and demotes them in one batch
		// (unified_radix_cache.py _evict_device_walk, c4af57ff), which the port's walk does not do.
		return fmt.Errorf("sglangengine: hicache_write_policy write_back is not modelled: the eviction walk's write-back batching is not ported (%s)", sched.HiCacheRefusal)
	}
	if a.HicacheStoragePrefetchPolicy != "" && a.HicacheStoragePrefetchPolicy != "timeout" {
		// The prefetch policy decides what a read from storage waits for; its default, timeout, is inert without a backend
		// (SGLang accepts it), and the engine states no setting of L3 it does not run.
		return fmt.Errorf("sglangengine: hicache_storage_prefetch_policy %s belongs to HiCache's storage tier, which is not modelled (%s)", a.HicacheStoragePrefetchPolicy, storageRefusalIssue)
	}
	if a.DcpSize > 1 {
		return fmt.Errorf("sglangengine: HiCache beside decode context parallelism (dcp_size %d) is not modelled by the engine (%s)", a.DcpSize, sched.HiCacheRefusal)
	}
	return nil
}

// hostTierConfig is the host tier the engine runs for a pool whose hierarchical cache is on: the
// settings SGLang resolved, the host pool's size and what a copy over the host link costs.
//
// The host pool is sized as HostKVCache.__init__ sizes it (pool_host/base.py:204-226@c4af57ff): when the
// deployment names a tier, its bytes are shared by the ranks, each holding its share of the tokens;
// otherwise --hicache-ratio times the device pool. A copy's price is the kernel's price of a transfer
// between the device and the tier (TierTime): the slower of the tier's rate and the host link.
//
// What the engine does not carry: the draft model's host mirror (a drafter's KV is a small share of
// the target's), the host pool's alignment padding page, and the host link shared between the two
// directions and between ranks (each rank copies over its own link).
func hostTierConfig(r resolution, k kernel.Kernel, layers int) (*hicache.TierConfig, error) {
	a, rt := r.args, r.rt
	if r.sa.MambaStrategy != "" || rt.MambaSize > 0 {
		return nil, fmt.Errorf("sglangengine: HiCache with a hybrid model's recurrent-state pool is not modelled by the engine: the state's host pool is not ported (%s)", sched.HiCacheRefusal)
	}
	if rt.CellBytes <= 0 {
		return nil, fmt.Errorf("sglangengine: HiCache needs the bytes one token of KV takes on a rank, which the pool's sizing did not state")
	}
	tier := "cpu_dram"
	c := hicache.TierConfig{WritePolicy: a.HicacheWritePolicy, IOBackend: a.HicacheIoBackend, Layout: a.HicacheMemLayout,
		DeviceTokens: rt.MaxTotalNumTokens, PageSize: r.sa.PageSize, BytesPerToken: rt.CellBytes, Layers: layers}
	if t := r.pool.HostTier; t != nil {
		tier = t.Device
		if t.Ranks < 1 || t.Bytes <= 0 {
			return nil, fmt.Errorf("sglangengine: the host tier names %d bytes over %d ranks", t.Bytes, t.Ranks)
		}
		c.HostTokens = int(t.Bytes / int64(t.Ranks) / rt.CellBytes)
	} else {
		if a.HicacheRatio == nil {
			return nil, fmt.Errorf("sglangengine: hicache_ratio did not resolve")
		}
		c.Ratio = *a.HicacheRatio
	}
	// A tier the registry does not price is not a free copy: refuse it at build time.
	if k.TierTime(tier, kernel.DirectionFromTier, rt.CellBytes, 1) == time.Duration(1<<63-1) {
		return nil, fmt.Errorf("sglangengine: the registry prices no transfer between the device and the host tier %q for this chip", tier)
	}
	bpt := rt.CellBytes
	c.Price = func(write bool, tokens int) float64 {
		dir := kernel.DirectionFromTier
		if write {
			dir = kernel.DirectionToTier
		}
		return k.TierTime(tier, dir, int64(tokens)*bpt, 1).Seconds()
	}
	return &c, nil
}
