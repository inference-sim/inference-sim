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
// A page is reclaimable only once its write-back has completed, its request has released it, and no
// device lease holds it: it is then a cached-but-free entry that a later Allocate reuses. A freshly
// allocated page is a live write-back target — like a block vLLM's get_new_blocks hands out with
// ref_cnt = 1 (block_pool.py:697-711@3b3ffc97), it is NOT in the free queue, so reclaiming it would
// hand one page to two write-backs. So the free queue a full-pool Allocate draws from holds only
// synced, released, unpinned pages; it also draws never-used slots (get_new_blocks pops from
// free_block_queue, block_pool.py:673-688@3b3ffc97).
//
// DISCLOSED APPROXIMATION (blis-design §11/VAL, G2): eviction order is first-in-first-out over the
// free queue by release order. vLLM's FreeKVCacheBlockQueue is LRU by free order — least-recently-
// freed at the front, popleft on allocate (kv_cache_utils.py:257-264@3b3ffc97) — which this matches
// for the across-request case (a page released earlier is reused first). It does NOT replicate
// vLLM's per-request tail-first reversal within one request's freed blocks (kv_cache_utils.py:263),
// and the oracle scenarios never force a host-pool-full eviction, so the eviction ORDER is
// unit-tested for determinism (hostpool_test.go, TestHostPoolAllocateReclaimsEvictable) rather than
// oracle-matched. The impact is bounded: it changes only which cached host page a reuse evicts when
// the per-replica host pool is full, not the page counts, transfers, or residency the oracle pins.
// Backlog: a host-pool-full oracle scenario to diff-test the order (then this becomes `modelled`).
type HostPool struct {
	// capacity is the whole number of pages host_pool_gib buys at bytesPerPage.
	capacity int
	// pinned counts, per page id, the device leases that hold it; a page with a positive count is
	// not evictable (is_evictable; a referenced block is not in the free queue). Keys are dropped
	// at zero, so len(pinned) is the number of pinned (non-free) pages.
	pinned map[int]int
	// alloc is every currently-allocated page id (a live write-back target, or synced and cached).
	alloc map[int]bool
	// synced marks host pages whose write-back has completed, so they hold a durable, published host
	// prefix. A synced page is NOT reclaimable on its own: it stays referenced (used) by the request
	// that wrote it, exactly as a vLLM host BlockPool block keeps ref_cnt >= 1 while a request
	// references its cached prefix (so get_usage counts it used). It becomes reclaimable only when
	// its request releases it (Release), as a finished request's blocks drop to ref_cnt 0 and join
	// the free queue as evictable cached blocks.
	synced map[int]bool
	// released marks pages whose owning request has finished, so they are evictable cached blocks
	// ("evictable counts as free", stats.py:131-136@3b3ffc97) rather than referenced ones.
	released map[int]bool
	// evictQ is the free queue's cached entries: pages that are synced, released and unpinned, in
	// eviction order, front first. inEvictQ is its membership set, so a page joins at most once.
	evictQ   []int
	inEvictQ map[int]bool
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
	return NewHostPoolBlocks(int(capBytes / bytesPerPage))
}

// NewHostPoolBlocks is a host pool of exactly numBlocks pages, as HiSparse sizes it from
// hisparse_host_num_blocks (coordinator.py:142 bind_host_pool@3b3ffc97). Block 0 is the null block
// (never handed out), mirroring vLLM's BlockPool, so the first page allocated is id 1; capacity
// counts the null block, and Usage divides by capacity-1.
func NewHostPoolBlocks(numBlocks int) *HostPool {
	return &HostPool{
		capacity: numBlocks,
		next:     1, // reserve id 0 as the null block, as vLLM's BlockPool does
		pinned:   map[int]int{},
		alloc:    map[int]bool{},
		synced:   map[int]bool{},
		released: map[int]bool{},
		inEvictQ: map[int]bool{},
	}
}

// Capacity is the whole number of host pages the pool holds.
func (p *HostPool) Capacity() int { return p.capacity }

// Used is the pages currently allocated (a live write-back target, or synced and cached).
func (p *HostPool) Used() int { return len(p.alloc) }

// Usage is vllm:hisparse_host_cache_usage_perc as a fraction in [0,1], the host BlockPool's
// get_usage (vllm/v1/core/block_pool.py:929-940@3b3ffc97): 1 - free/(capacity-1), one block
// subtracted for the null block. "free" is exactly the free queue, as get_num_free_blocks counts
// it: never-allocated slots plus the reclaimable cached pages (the evictQ: synced, released and
// unpinned). A synced page a live request still references is USED, not free, exactly as a vLLM host
// block keeps ref_cnt >= 1 while its prefix is referenced — so a pool holding N durable prefixes for
// running requests reports N used, not 0. A not-yet-synced write-back target (ref_cnt = 1) is used
// too. Only the "evictable counts as free" rule (stats.py:131-136@3b3ffc97) adds the released cached
// pages. A pool of one page or fewer reports zero rather than dividing by a non-positive total.
func (p *HostPool) Usage() float64 {
	total := p.capacity - 1 // the null block (block_pool.py:937@3b3ffc97)
	if total <= 0 {
		return 0
	}
	// Free queue = never-allocated slots + reclaimable cached pages, less the null block.
	free := (p.capacity - len(p.alloc)) + len(p.evictQ) - 1
	if free < 0 {
		free = 0
	}
	return 1.0 - float64(free)/float64(total)
}

// Evictable reports whether a host page can be reclaimed: it is allocated, synced, released by its
// request, and no device lease pins it. A synced page a request still references, or a live
// not-yet-synced write-back target, is never evictable — like a vLLM host block with ref_cnt >= 1.
func (p *HostPool) Evictable(id int) bool {
	return p.alloc[id] && p.pinned[id] == 0 && p.synced[id] && p.released[id]
}

// Allocate reserves one host page for a write-back, returning its id. Mirroring
// BlockPool.get_new_blocks (block_pool.py:673-688@3b3ffc97), it reclaims a cached page from the
// free queue when every slot is allocated. Only a synced, unpinned page is in that queue, so a
// freshly allocated write-back target (which get_new_blocks hands out with ref_cnt = 1,
// block_pool.py:697-711@3b3ffc97) is never reclaimed from under its in-flight write-back. ok is
// false only when the pool holds no free slot and no reclaimable page. A reclaimed or fully-freed
// id is reused, so ids stay bounded by the high-water mark.
//
// The usable capacity is capacity-1: block 0 is the null block, reserved and never handed out, as
// vLLM's BlockPool reserves it (block_pool.py:164@3b3ffc97). So the pool is full at capacity-1
// live pages, matching get_num_free_blocks over capacity-1.
func (p *HostPool) Allocate() (id int, ok bool) {
	if len(p.alloc) >= p.capacity-1 {
		// The pool is full: evict the oldest reclaimable page, as get_new_blocks pops a cached
		// block from the free queue. If the queue is empty, every page is either a live write-back
		// target or pinned, and allocation fails.
		if len(p.evictQ) == 0 {
			return 0, false
		}
		victim := p.evictQ[0]
		p.evictQ = p.evictQ[1:]
		delete(p.inEvictQ, victim)
		delete(p.alloc, victim)
		delete(p.synced, victim)
		delete(p.released, victim)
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
	// A new page is a live write-back target (ref_cnt = 1): unsynced, hence not in the free queue.
	return id, true
}

// Sync marks a host page's write-back complete: it now holds a durable, publishable host prefix. It
// does NOT become reclaimable here — the request that wrote it still references the prefix (ref_cnt
// >= 1), so it stays used until Release. It panics on a page that is not allocated, a caller error.
func (p *HostPool) Sync(id int) {
	if !p.alloc[id] {
		panic(fmt.Sprintf("hisparse: sync of unallocated host page %d", id))
	}
	p.synced[id] = true
}

// Release marks a host page's owning request as finished: its prefix is no longer referenced
// (ref_cnt drops to 0), so a synced, unpinned page becomes an evictable cached block and joins the
// free queue — "evictable counts as free". A not-yet-synced or pinned page joins once it is both. It
// panics on a page that is not allocated, a caller error.
func (p *HostPool) Release(id int) {
	if !p.alloc[id] {
		panic(fmt.Sprintf("hisparse: release of unallocated host page %d", id))
	}
	p.released[id] = true
	if p.synced[id] && p.pinned[id] == 0 {
		p.addToEvictQ(id)
	}
}

// Synced reports whether a page's write-back has completed.
func (p *HostPool) Synced(id int) bool { return p.synced[id] }

// ForceFree returns a host page to the pool unconditionally — regardless of its synced, pinned or
// released state — for when the request that owns it finishes: its blocks drop to ref_cnt 0, so any
// in-flight write-back or restore against it is abandoned and the slot is reclaimed. It is a no-op
// on an unallocated id, so a finish that races a completion cannot double-free.
func (p *HostPool) ForceFree(id int) {
	if !p.alloc[id] {
		return
	}
	p.removeFromEvictQ(id)
	delete(p.alloc, id)
	delete(p.synced, id)
	delete(p.released, id)
	delete(p.pinned, id)
	p.freeIDs = append(p.freeIDs, id)
}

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

// Unpin drops one device lease on a host page; at zero leases a synced page rejoins the free queue
// as a reclaimable cached page. A not-yet-synced page does not: its write-back is still pending. It
// panics on an underflow, a caller error.
func (p *HostPool) Unpin(id int) {
	if p.pinned[id] == 0 {
		panic(fmt.Sprintf("hisparse: unpin of host page %d with no lease", id))
	}
	p.pinned[id]--
	if p.pinned[id] == 0 {
		delete(p.pinned, id)
		if p.alloc[id] && p.synced[id] && p.released[id] {
			p.addToEvictQ(id)
		}
	}
}

// Evict reclaims a host page, returning its id to the free pool. ok is false when the page cannot
// be reclaimed — a device lease pins it, its write-back has not completed (not synced), or its
// request still references it (not released) — so evicting it would lose data, orphan an in-flight
// write-back, or drop a live prefix. It panics on a page that is not allocated — an unallocated or
// already-evicted id — so a double evict cannot corrupt the counts.
func (p *HostPool) Evict(id int) (ok bool) {
	if !p.alloc[id] {
		panic(fmt.Sprintf("hisparse: evict of unallocated host page %d", id))
	}
	if p.pinned[id] > 0 || !p.synced[id] || !p.released[id] {
		return false
	}
	p.removeFromEvictQ(id)
	delete(p.alloc, id)
	delete(p.synced, id)
	delete(p.released, id)
	p.freeIDs = append(p.freeIDs, id)
	return true
}

// addToEvictQ appends id to the free queue unless already present.
func (p *HostPool) addToEvictQ(id int) {
	if p.inEvictQ[id] {
		return
	}
	p.inEvictQ[id] = true
	p.evictQ = append(p.evictQ, id)
}

// removeFromEvictQ drops id from the free queue if present.
func (p *HostPool) removeFromEvictQ(id int) {
	if !p.inEvictQ[id] {
		return
	}
	delete(p.inEvictQ, id)
	for i, e := range p.evictQ {
		if e == id {
			p.evictQ = append(p.evictQ[:i], p.evictQ[i+1:]...)
			return
		}
	}
}
