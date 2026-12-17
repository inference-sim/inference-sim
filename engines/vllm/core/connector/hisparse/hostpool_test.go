// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

package hisparse

import "testing"

// A pool's capacity is the whole number of pages host_pool_gib buys at the page stride; a
// remainder does not buy a partial page.
func TestHostPoolCapacityIsWholePages(t *testing.T) {
	for _, c := range []struct {
		name         string
		gib          float64
		bytesPerPage int64
		want         int
	}{
		{"one page exactly", 1, GiB, 1},
		{"two pages", 2, GiB, 2},
		{"remainder rounds down", 1, GiB*2/3 + 1, 1}, // 1 GiB / (just over 2/3 GiB) = 1 page
		{"many small pages", 1, GiB / 1024, 1024},
		{"too small for a page", 0, GiB, 0},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := NewHostPool(c.gib, c.bytesPerPage).Capacity(); got != c.want {
				t.Errorf("capacity %d, want %d", got, c.want)
			}
		})
	}
}

// Allocate hands out distinct pages up to capacity.
func TestHostPoolAllocateDistinctUpToCapacity(t *testing.T) {
	p := NewHostPool(5, GiB) // 4 usable pages (capacity 5 less the null block)
	ids := map[int]bool{}
	for i := 0; i < 4; i++ {
		id, ok := p.Allocate()
		if !ok {
			t.Fatalf("allocation %d refused with room left", i)
		}
		if ids[id] {
			t.Fatalf("page id %d handed out twice while live", id)
		}
		ids[id] = true
	}
	if p.Used() != 4 {
		t.Fatalf("used %d, want 4", p.Used())
	}
}

// A pool of N blocks hands out only N-1 pages: block 0 is the null block, reserved as vLLM's
// BlockPool reserves it (mtoslalibu review issue M3). Before the fix an N-block pool gave out N
// pages, and a 2-block pool's first allocation already reported 100% usage while the second still
// succeeded.
func TestHostPoolBlocksReservesNullBlock(t *testing.T) {
	// A 2-block pool has exactly one usable page.
	p := NewHostPoolBlocks(2)
	a, ok := p.Allocate()
	if !ok || a == 0 {
		t.Fatalf("first allocation of a 2-block pool: id=%d ok=%v, want a non-null id and true", a, ok)
	}
	if _, ok := p.Allocate(); ok {
		t.Fatal("a 2-block pool handed out a second page; the null block's slot leaked")
	}
	// A 4-block pool has three usable pages; the first is not 100% usage.
	q := NewHostPoolBlocks(4)
	id, _ := q.Allocate()
	if id == 0 {
		t.Fatal("handed out the null block (id 0)")
	}
	if u := q.Usage(); u < 0.33 || u > 0.34 {
		t.Fatalf("first-of-three usage %v, want ~1/3 (not 100%% on the first allocation)", u)
	}
}

// Allocation reclaims a cached (synced, unpinned) page when the pool is full, mirroring
// BlockPool.get_new_blocks popping a cached block from the free queue. It fails only when no page
// is reclaimable. This is mtoslalibu review issue #2 — the old contract wrongly refused while
// reclaimable pages existed. (Fails before the reclaim fix: the full pool returned ok=false.)
func TestHostPoolAllocateReclaimsEvictable(t *testing.T) {
	p := NewHostPool(3, GiB) // 2 usable pages (capacity 3 less the null block)
	a, _ := p.Allocate()
	b, _ := p.Allocate()
	// Both write-backs complete, both requests release them and neither is pinned => both are
	// reclaimable cached pages. A third allocation reclaims the oldest slot (as get_new_blocks pops a
	// cached block), reusing its id with its content reset.
	p.Sync(a)
	p.Sync(b)
	p.Release(a)
	p.Release(b)
	c, ok := p.Allocate()
	if !ok {
		t.Fatal("full pool with two reclaimable pages refused a reclaiming allocation")
	}
	if p.Used() != 2 {
		t.Fatalf("used %d after reclaim, want 2 (one slot reused, not grown)", p.Used())
	}
	if c != a {
		t.Fatalf("reclaim handed out a fresh id %d, want the reused slot %d (FIFO)", c, a)
	}
	if p.Synced(c) {
		t.Fatalf("the reclaimed slot %d kept the evicted page's host-synced flag", c)
	}
	// The two live pages are b and c. Pin both: no page is reclaimable, so allocation must fail.
	p.Pin(b)
	p.Pin(c)
	if _, ok := p.Allocate(); ok {
		t.Fatal("allocated from a pool whose every page is pinned")
	}
}

// A full pool whose pages are all live, not-yet-synced write-back targets refuses a new allocation:
// reclaiming one would hand its page to two write-backs (the M3-regression mtoslalibu caught). This
// is the probe from the recheck: a=Allocate(); b=Allocate(); c,ok=Allocate() must give ok=false
// while a is unsynced. (Fails before the fix: fresh pages joined the free queue, so the third
// Allocate reclaimed the unsynced page a and returned ok=true.)
func TestHostPoolAllocateFullUnsyncedRefuses(t *testing.T) {
	p := NewHostPool(3, GiB) // 2 usable (capacity 3 less the null block)
	a, _ := p.Allocate()
	b, _ := p.Allocate()
	_ = b
	c, ok := p.Allocate()
	if ok {
		t.Fatalf("reclaimed a page (got id %d) from a full pool of unsynced write-back targets", c)
	}
	if p.Used() != 2 {
		t.Fatalf("used %d after the refused allocation, want 2", p.Used())
	}
	if p.Synced(a) {
		t.Fatal("page a was spuriously marked synced")
	}
	// Once a's write-back completes and its request releases it, the page becomes reclaimable and a
	// third allocation succeeds.
	p.Sync(a)
	p.Release(a)
	if _, ok := p.Allocate(); !ok {
		t.Fatal("allocation refused after a synced, released page became reclaimable")
	}
}

// Usage counts the free queue — never-allocated slots plus synced, RELEASED, unpinned (reclaimable)
// pages — as free; everything else is used, over capacity less the null block. A synced page a
// request still references is used, exactly as a vLLM host block with ref_cnt >= 1; it counts as
// free only once released.
func TestHostPoolUsageCountsReferencedAsUsed(t *testing.T) {
	p := NewHostPool(4, GiB) // capacity 4; total for usage is 4-1 = 3
	a, _ := p.Allocate()
	p.Sync(a)
	// Synced but still referenced by its request: used, not free. 1 - 2/3 = 1/3.
	if got := p.Usage(); got < 0.3333 || got > 0.3334 {
		t.Fatalf("usage %v with a synced, referenced page, want ~1/3 (a live prefix is used)", got)
	}
	p.Release(a)
	if p.Usage() != 0 {
		t.Fatalf("usage %v after the page was released, want 0 (reclaimable counts as free)", p.Usage())
	}
	// Re-reference via a pin (a restore reading it): used again.
	p.Pin(a)
	if got := p.Usage(); got < 0.3333 || got > 0.3334 {
		t.Fatalf("usage %v with one of three pinned, want ~1/3", got)
	}
	b, _ := p.Allocate()
	p.Pin(b)
	c, _ := p.Allocate()
	p.Pin(c)
	if got := p.Usage(); got != 1.0 {
		t.Fatalf("usage %v with all three non-null pages pinned, want 1.0", got)
	}
}

// An allocated, UNSYNCED, unpinned page is a live write-back target (ref_cnt = 1), out of the free
// queue and non-reclaimable (M5), so it must raise usage — not read as free (mtoslalibu M6). Once
// its write-back completes it becomes reclaimable and usage drops back. (Fails before the M6 fix:
// Usage counted only len(pinned), so an unsynced unpinned page read as 0%.)
func TestHostPoolUsageCountsUnsyncedAsUsed(t *testing.T) {
	p := NewHostPool(4, GiB) // total for usage is 4-1 = 3
	a, _ := p.Allocate()     // unsynced, unpinned: a live write-back target
	// free = never-allocated(3) + evictQ(0) - null(1) = 2; usage = 1 - 2/3 = 1/3.
	if got := p.Usage(); got < 0.3333 || got > 0.3334 {
		t.Fatalf("usage %v with one unsynced in-flight write-back, want ~1/3 (not 0)", got)
	}
	if p.Usage() == 0 {
		t.Fatal("an in-flight write-back read as 0%% usage")
	}
	// Its write-back completes but its request still references the prefix: still used.
	p.Sync(a)
	if got := p.Usage(); got < 0.3333 || got > 0.3334 {
		t.Fatalf("usage %v with a synced, referenced page, want ~1/3 (not free until released)", got)
	}
	// Released: now reclaimable and counts as free.
	p.Release(a)
	if got := p.Usage(); got != 0 {
		t.Fatalf("usage %v after the page was released, want 0", got)
	}
}

// A full pool of in-flight (unsynced) write-back targets refuses allocation AND reports ~100%
// usage: the two readers of "free" agree that an unsynced page is used/non-reclaimable (M5/M6).
func TestHostPoolUsageFullInflightIsSaturated(t *testing.T) {
	p := NewHostPool(4, GiB) // 3 usable (capacity 4 less the null block); usage total is 4-1 = 3
	for i := 0; i < 3; i++ {
		if _, ok := p.Allocate(); !ok {
			t.Fatalf("allocation %d failed", i)
		}
	}
	if _, ok := p.Allocate(); ok {
		t.Fatal("allocated from a full pool of in-flight write-backs")
	}
	if got := p.Usage(); got != 1.0 {
		t.Fatalf("usage %v with every page an in-flight write-back, want 1.0 (full and refusing)", got)
	}
}

// An empty pool, or one too small to hold a non-null page, reports zero usage rather than dividing
// by a non-positive total.
func TestHostPoolEmptyUsageIsZero(t *testing.T) {
	if u := NewHostPool(0, GiB).Usage(); u != 0 {
		t.Errorf("empty-pool usage %v, want 0", u)
	}
	if u := NewHostPool(1, GiB).Usage(); u != 0 { // capacity 1: all of it is the null block
		t.Errorf("one-page-pool usage %v, want 0", u)
	}
}

// A page is publishable as a host prefix only once host-synced.
func TestHostPoolPublishOnlyWhenSynced(t *testing.T) {
	p := NewHostPool(2, GiB)
	id, _ := p.Allocate()
	if p.Synced(id) {
		t.Fatal("a freshly allocated page is host-synced before its write-back")
	}
	p.Sync(id)
	if !p.Synced(id) {
		t.Fatal("a page is not host-synced after Sync")
	}
}

// A page is not reclaimable until its write-back completes: unpinned but unsynced is not evictable
// (write-back-before-release). (Fails before the regression fix: Evictable ignored synced.)
func TestHostPoolUnsyncedNotEvictable(t *testing.T) {
	p := NewHostPool(2, GiB)
	a, _ := p.Allocate() // fresh, unpinned, unsynced
	if p.Evictable(a) {
		t.Fatal("a not-yet-synced write-back target is evictable")
	}
	if p.Evict(a) {
		t.Fatal("evicted a not-yet-synced write-back target")
	}
	p.Sync(a)
	if p.Evictable(a) {
		t.Fatal("a synced page its request still references is evictable (should be used until released)")
	}
	p.Release(a)
	if !p.Evictable(a) {
		t.Fatal("a synced, released, unpinned page is not evictable")
	}
}

// A pinned page is not evictable; a synced, unpinned one is, and eviction frees capacity and the id
// for reuse.
func TestHostPoolEvictOnlyUnpinned(t *testing.T) {
	p := NewHostPool(2, GiB)
	a, _ := p.Allocate()
	p.Sync(a)
	p.Release(a)
	p.Pin(a)
	if p.Evictable(a) {
		t.Fatal("a pinned page is evictable")
	}
	if ok := p.Evict(a); ok {
		t.Fatal("evicted a pinned page")
	}
	p.Unpin(a)
	if !p.Evictable(a) {
		t.Fatal("a synced, released, unpinned page is not evictable")
	}
	if ok := p.Evict(a); !ok || p.Used() != 0 {
		t.Fatalf("evict ok=%v used=%d, want true and 0", ok, p.Used())
	}
	if p.Synced(a) {
		t.Fatal("an evicted page is still host-synced")
	}
}

// Evict guards against a double evict and an unallocated id: both panic, as Sync does, rather than
// corrupting the counts or double-freeing an id (mtoslalibu review issue #1). Fails before the
// guard: the old Evict returned true twice for the same id and drove a live page's id to two
// write-backs.
func TestHostPoolEvictGuardsBadIDs(t *testing.T) {
	for _, c := range []struct {
		name string
		call func(*HostPool)
	}{
		{"double evict", func(p *HostPool) {
			a, _ := p.Allocate()
			p.Sync(a)
			p.Release(a) // a synced, released, unpinned page is reclaimable
			if !p.Evict(a) {
				t.Fatal("first evict of a synced, released, unpinned page failed")
			}
			p.Evict(a) // second evict of the now-unallocated id must panic
		}},
		{"never allocated", func(p *HostPool) { p.Evict(999) }},
	} {
		t.Run(c.name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Fatalf("%s did not panic", c.name)
				}
			}()
			c.call(NewHostPool(4, GiB))
		})
	}
}

// After an evict, the pool's accounting is intact: a live page keeps its id, and fresh allocations
// never collide with it (the double-free the guard prevents would have handed it out again).
func TestHostPoolNoDoubleFreeCollision(t *testing.T) {
	p := NewHostPool(5, GiB) // 4 usable (capacity 5 less the null block)
	a, _ := p.Allocate()
	b, _ := p.Allocate()
	p.Pin(b)     // keep b live
	p.Sync(a)    // write-back done
	p.Release(a) // request released => reclaimable
	if !p.Evict(a) {
		t.Fatal("evict of synced, released, unpinned a failed")
	}
	for i := 0; i < 3; i++ {
		id, ok := p.Allocate()
		if !ok {
			t.Fatalf("allocation %d failed", i)
		}
		if id == b {
			t.Fatalf("allocation handed out live page id %d", b)
		}
	}
}

// A page under several device leases stays pinned until the last lease drops; once synced and
// unpinned it is evictable.
func TestHostPoolPinRefCount(t *testing.T) {
	p := NewHostPool(2, GiB) // 1 usable (capacity 2 less the null block)
	a, _ := p.Allocate()
	p.Sync(a)    // write-back done
	p.Release(a) // request released, so only the leases gate evictability
	p.Pin(a)
	p.Pin(a)
	p.Unpin(a)
	if p.Evictable(a) {
		t.Fatal("a page with one remaining lease is evictable")
	}
	p.Unpin(a)
	if !p.Evictable(a) {
		t.Fatal("a synced, released page with no leases is not evictable")
	}
}

func TestHostPoolUnpinUnderflowPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("unpin of an unleased page did not panic")
		}
	}()
	p := NewHostPool(2, GiB) // 1 usable (capacity 2 less the null block)
	a, _ := p.Allocate()
	p.Unpin(a)
}
