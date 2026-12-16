// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/hisparse/ (HiSparseCoordinator host allocation, HiSparseSourceManager) at
// vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).

package hisparse

import "fmt"

// GiB is one gibibyte in bytes, the unit host_pool_gib is stated in.
const GiB int64 = 1 << 30

// HostPool is the private host cache a HiSparse coordinator offloads cold pages to: host_pool_gib
// is "the usable host-cache capacity per data-parallel replica, not a node-wide memory budget"
// (vLLM HiSparse design). It is an accounting model in whole pages, not a byte allocator: a page
// is one GPU block's worth of KV at the model's HiSparse hot-spec stride (bytesPerPage). The
// coordinator allocates a host page when a GPU page is written back, publishes it as a host prefix
// once it is host-synced, and evicts a page only when no device lease pins it.
type HostPool struct {
	// capacity is the whole number of pages host_pool_gib buys at bytesPerPage. A pool of zero
	// pages holds nothing: every write-back fails to find room.
	capacity int
	// used is the pages currently allocated (host-synced or in write-back).
	used int
	// pinned counts, per host page id, the device leases that still read it; a page with a
	// positive count is not evictable (is_evictable, mirrors the CPU tier's refCnt).
	pinned map[int]int
	// synced marks the host pages whose write-back has completed, so they may be published as
	// host prefixes and their device blocks released.
	synced map[int]bool
	// next is the next host page id to hand out.
	next int
	// free holds evicted page ids for reuse, so ids are stable and bounded.
	free []int
}

// NewHostPool is a host pool of hostPoolGiB gibibytes, each page bytesPerPage bytes. It panics on a
// non-positive page size, a caller error the coordinator never makes.
func NewHostPool(hostPoolGiB float64, bytesPerPage int64) *HostPool {
	if bytesPerPage <= 0 {
		panic(fmt.Sprintf("hisparse: host pool page size %d bytes", bytesPerPage))
	}
	capBytes := int64(hostPoolGiB * float64(GiB))
	return &HostPool{
		capacity: int(capBytes / bytesPerPage),
		pinned:   map[int]int{},
		synced:   map[int]bool{},
	}
}

// Capacity is the whole number of host pages the pool holds.
func (p *HostPool) Capacity() int { return p.capacity }

// Used is the pages currently allocated.
func (p *HostPool) Used() int { return p.used }

// Usage is vllm:hisparse_host_cache_usage_perc as a fraction in [0,1], the host BlockPool's
// get_usage (vllm/v1/core/block_pool.py:929-940@3b3ffc97): 1 - free/(capacity-1), one block
// subtracted for the null block. Crucially, "Evictable cached blocks count as free"
// (vllm/distributed/kv_transfer/kv_connector/v1/hisparse/stats.py:131-136@3b3ffc97): a page that
// is allocated but unpinned is reclaimable and so counts as free, not as used. Only pinned
// (non-evictable) pages raise usage. A pool of one page or fewer reports zero rather than dividing
// by a non-positive total.
func (p *HostPool) Usage() float64 {
	total := p.capacity - 1 // the null block (block_pool.py:937@3b3ffc97)
	if total <= 0 {
		return 0
	}
	free := total - len(p.pinned) // evictable + never-allocated pages are free
	if free < 0 {
		free = 0
	}
	return 1.0 - float64(free)/float64(total)
}

// Allocate reserves one host page for a write-back, returning its id. ok is false when the pool is
// full and no page is evictable: the coordinator then cannot write back this step. A reused id
// comes from the free list, so ids stay bounded by the high-water mark.
func (p *HostPool) Allocate() (id int, ok bool) {
	if p.used >= p.capacity {
		return 0, false
	}
	p.used++
	if n := len(p.free); n > 0 {
		id = p.free[n-1]
		p.free = p.free[:n-1]
		return id, true
	}
	id = p.next
	p.next++
	return id, true
}

// Sync marks a host page's write-back complete: it is now host-synced and publishable as a host
// prefix. It panics on an unknown page, a caller error.
func (p *HostPool) Sync(id int) {
	if id >= p.next || p.freed(id) {
		panic(fmt.Sprintf("hisparse: sync of unallocated host page %d", id))
	}
	p.synced[id] = true
}

// Synced reports whether a page's write-back has completed.
func (p *HostPool) Synced(id int) bool { return p.synced[id] }

// Pin records a device lease that reads a host page (a restore in flight, or a revivable GPU
// copy): the page may not be evicted while pinned.
func (p *HostPool) Pin(id int) { p.pinned[id]++ }

// Unpin drops one device lease on a host page. It panics on an underflow, a caller error.
func (p *HostPool) Unpin(id int) {
	if p.pinned[id] == 0 {
		panic(fmt.Sprintf("hisparse: unpin of host page %d with no lease", id))
	}
	p.pinned[id]--
	if p.pinned[id] == 0 {
		delete(p.pinned, id)
	}
}

// Evictable reports whether a host page can be reclaimed: no device lease pins it.
func (p *HostPool) Evictable(id int) bool { return p.pinned[id] == 0 }

// Evict reclaims an unpinned host page, returning its id to the free list. ok is false when the
// page is pinned, so the coordinator keeps it.
func (p *HostPool) Evict(id int) (ok bool) {
	if !p.Evictable(id) {
		return false
	}
	if p.used == 0 {
		return false
	}
	p.used--
	delete(p.synced, id)
	p.free = append(p.free, id)
	return true
}

// freed reports whether an id is on the free list.
func (p *HostPool) freed(id int) bool {
	for _, f := range p.free {
		if f == id {
			return true
		}
	}
	return false
}
