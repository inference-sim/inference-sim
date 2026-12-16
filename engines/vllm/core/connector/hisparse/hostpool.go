// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/block_pool.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/v1/hisparse/coordinator.py (HiSparseCoordinator host allocation) and its
// HiSparseSourceManager.

package hisparse

import "fmt"

// GiB is one gibibyte in bytes, the unit host_pool_gib is stated in.
const GiB int64 = 1 << 30

// HostPool is the private host cache a HiSparse coordinator offloads cold pages to: host_pool_gib
// is "the usable host-cache capacity per data-parallel replica, not a node-wide memory budget"
// (vLLM HiSparse design). It is an accounting model in whole pages over vLLM's host BlockPool
// (vllm/v1/core/block_pool.py@3b3ffc97), not a byte allocator: a page is one GPU block's worth of
// KV at the model's HiSparse hot-spec stride (bytesPerPage).
//
// As in BlockPool, an unpinned allocated page is cached-but-reclaimable: it sits in the free queue
// and a later Allocate reuses (evicts) it. So allocation draws down a free queue that holds both
// never-used slots and evictable cached pages (get_new_blocks pops from free_block_queue,
// block_pool.py:673-688@3b3ffc97), and only a page a device lease pins is off-limits. Eviction
// order is first-in-first-out over the evictable pages, a deterministic stand-in for BlockPool's
// LRU free queue (determinism, INV-6).
type HostPool struct {
	// capacity is the whole number of pages host_pool_gib buys at bytesPerPage.
	capacity int
	// pinned counts, per page id, the device leases that hold it; a page with a positive count is
	// not evictable (is_evictable; a referenced block is not in the free queue). Keys are dropped
	// at zero, so len(pinned) is the number of pinned (non-free) pages.
	pinned map[int]int
	// alloc is every currently-allocated page id (pinned or evictable-cached).
	alloc map[int]bool
	// synced marks host pages whose write-back has completed, so they may be published as host
	// prefixes and their device blocks released.
	synced map[int]bool
	// evictQ is the evictable allocated pages (pinned == 0) in eviction order, front first: the
	// free queue's cached entries. An id appears at most once.
	evictQ []int
	// freeIDs are ids of fully-evicted pages, reused before fresh ids so ids stay bounded.
	freeIDs []int
	// next is the next fresh page id to hand out.
	next int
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
		alloc:    map[int]bool{},
		synced:   map[int]bool{},
	}
}

// Capacity is the whole number of host pages the pool holds.
func (p *HostPool) Capacity() int { return p.capacity }

// Used is the pages currently allocated (pinned or evictable-cached).
func (p *HostPool) Used() int { return len(p.alloc) }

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

// Evictable reports whether a host page can be reclaimed: it is allocated and no device lease pins
// it.
func (p *HostPool) Evictable(id int) bool { return p.alloc[id] && p.pinned[id] == 0 }

// Allocate reserves one host page for a write-back, returning its id. Mirroring
// BlockPool.get_new_blocks (block_pool.py:673-688@3b3ffc97), it reclaims an evictable cached page
// when every slot is allocated: ok is false only when the pool holds no free slot and no evictable
// page — that is, every page is pinned by a device lease. A reclaimed or fully-freed id is reused,
// so ids stay bounded by the high-water mark. A freshly allocated page is unpinned and so itself
// evictable until a lease pins it.
func (p *HostPool) Allocate() (id int, ok bool) {
	if len(p.alloc) >= p.capacity {
		// The pool is full: evict the oldest evictable page, as get_new_blocks pops a cached block
		// from the free queue. If none is evictable, every page is pinned and allocation fails.
		if len(p.evictQ) == 0 {
			return 0, false
		}
		victim := p.evictQ[0]
		p.evictQ = p.evictQ[1:]
		delete(p.alloc, victim)
		delete(p.synced, victim)
		p.freeIDs = append(p.freeIDs, victim)
	}
	if n := len(p.freeIDs); n > 0 {
		id = p.freeIDs[n-1]
		p.freeIDs = p.freeIDs[:n-1]
	} else {
		id = p.next
		p.next++
	}
	p.alloc[id] = true
	p.evictQ = append(p.evictQ, id) // unpinned, hence evictable, until a lease pins it
	return id, true
}

// Sync marks a host page's write-back complete: it is now host-synced and publishable as a host
// prefix. It panics on a page that is not allocated, a caller error.
func (p *HostPool) Sync(id int) {
	if !p.alloc[id] {
		panic(fmt.Sprintf("hisparse: sync of unallocated host page %d", id))
	}
	p.synced[id] = true
}

// Synced reports whether a page's write-back has completed.
func (p *HostPool) Synced(id int) bool { return p.synced[id] }

// Pin records a device lease that reads a host page (a restore in flight, or a revivable GPU
// copy): the page may not be evicted while pinned, so it leaves the free queue on its first lease.
// It panics on a page that is not allocated, a caller error.
func (p *HostPool) Pin(id int) {
	if !p.alloc[id] {
		panic(fmt.Sprintf("hisparse: pin of unallocated host page %d", id))
	}
	if p.pinned[id] == 0 {
		p.removeFromEvictQ(id)
	}
	p.pinned[id]++
}

// Unpin drops one device lease on a host page; at zero leases the page rejoins the free queue as an
// evictable cached page. It panics on an underflow, a caller error.
func (p *HostPool) Unpin(id int) {
	if p.pinned[id] == 0 {
		panic(fmt.Sprintf("hisparse: unpin of host page %d with no lease", id))
	}
	p.pinned[id]--
	if p.pinned[id] == 0 {
		delete(p.pinned, id)
		if p.alloc[id] {
			p.evictQ = append(p.evictQ, id)
		}
	}
}

// Evict reclaims an unpinned allocated host page, returning its id to the free pool. ok is false
// when the page is pinned, so the coordinator keeps it. It panics on a page that is not allocated
// — an unallocated or already-evicted id — the same guard Sync uses, so a double evict cannot
// corrupt the counts.
func (p *HostPool) Evict(id int) (ok bool) {
	if !p.alloc[id] {
		panic(fmt.Sprintf("hisparse: evict of unallocated host page %d", id))
	}
	if p.pinned[id] > 0 {
		return false
	}
	p.removeFromEvictQ(id)
	delete(p.alloc, id)
	delete(p.synced, id)
	p.freeIDs = append(p.freeIDs, id)
	return true
}

// removeFromEvictQ drops id from the eviction queue if present.
func (p *HostPool) removeFromEvictQ(id int) {
	for i, e := range p.evictQ {
		if e == id {
			p.evictQ = append(p.evictQ[:i], p.evictQ[i+1:]...)
			return
		}
	}
}
