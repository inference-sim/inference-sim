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
	p := NewHostPool(4, GiB) // 4 pages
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

// Allocation reclaims an evictable cached page when the pool is full, mirroring
// BlockPool.get_new_blocks popping a cached block from the free queue. It fails only when every
// page is pinned. This is mtoslalibu review issue #2 — the old contract wrongly refused while
// evictable pages existed. (Fails before the reclaim fix: the full pool returned ok=false.)
func TestHostPoolAllocateReclaimsEvictable(t *testing.T) {
	p := NewHostPool(2, GiB) // 2 pages
	a, _ := p.Allocate()
	b, _ := p.Allocate()
	p.Sync(a) // give the oldest evictable page durable content
	// Both allocated and unpinned => both evictable. A third allocation reclaims the oldest slot
	// (as get_new_blocks pops a cached block), reusing its id with its content reset.
	c, ok := p.Allocate()
	if !ok {
		t.Fatal("full pool with two evictable pages refused a reclaiming allocation")
	}
	if p.Used() != 2 {
		t.Fatalf("used %d after reclaim, want 2 (one slot reused, not grown)", p.Used())
	}
	if c != a {
		t.Fatalf("reclaim handed out a fresh id %d, want the reused slot %d", c, a)
	}
	if p.Synced(c) {
		t.Fatalf("the reclaimed slot %d kept the evicted page's host-synced flag", c)
	}
	// The two live pages are b and c. Pin both: no page is evictable, so allocation must fail.
	p.Pin(b)
	p.Pin(c)
	if _, ok := p.Allocate(); ok {
		t.Fatal("allocated from a pool whose every page is pinned")
	}
}

// Usage counts only pinned (non-evictable) pages, over capacity less the null block: an allocated
// but unpinned (evictable) page counts as free.
func TestHostPoolUsageCountsPinnedOnly(t *testing.T) {
	p := NewHostPool(4, GiB) // capacity 4; total for usage is 4-1 = 3
	a, _ := p.Allocate()
	p.Sync(a)
	if p.Usage() != 0 {
		t.Fatalf("usage %v with an unpinned page, want 0 (evictable counts as free)", p.Usage())
	}
	p.Pin(a)
	// 1 - free/total = 1 - 2/3; compare with tolerance to avoid float-literal drift.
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

// A pinned page is not evictable; an unpinned one is, and eviction frees capacity and the id for
// reuse.
func TestHostPoolEvictOnlyUnpinned(t *testing.T) {
	p := NewHostPool(2, GiB)
	a, _ := p.Allocate()
	p.Sync(a)
	p.Pin(a)
	if p.Evictable(a) {
		t.Fatal("a pinned page is evictable")
	}
	if ok := p.Evict(a); ok {
		t.Fatal("evicted a pinned page")
	}
	p.Unpin(a)
	if !p.Evictable(a) {
		t.Fatal("an unpinned page is not evictable")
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
			if !p.Evict(a) {
				t.Fatal("first evict of an unpinned page failed")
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
	p := NewHostPool(4, GiB)
	a, _ := p.Allocate()
	b, _ := p.Allocate()
	p.Pin(b) // keep b live
	if !p.Evict(a) {
		t.Fatal("evict of unpinned a failed")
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

// A page under several device leases stays pinned until the last lease drops.
func TestHostPoolPinRefCount(t *testing.T) {
	p := NewHostPool(1, GiB)
	a, _ := p.Allocate()
	p.Pin(a)
	p.Pin(a)
	p.Unpin(a)
	if p.Evictable(a) {
		t.Fatal("a page with one remaining lease is evictable")
	}
	p.Unpin(a)
	if !p.Evictable(a) {
		t.Fatal("a page with no leases is not evictable")
	}
}

func TestHostPoolUnpinUnderflowPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("unpin of an unleased page did not panic")
		}
	}()
	p := NewHostPool(1, GiB)
	a, _ := p.Allocate()
	p.Unpin(a)
}
