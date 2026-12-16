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

// Allocate hands out pages up to capacity and then refuses; usage tracks the fraction used.
func TestHostPoolAllocateUpToCapacity(t *testing.T) {
	p := NewHostPool(4, GiB) // 4 pages
	ids := map[int]bool{}
	for i := 0; i < 4; i++ {
		id, ok := p.Allocate()
		if !ok {
			t.Fatalf("allocation %d refused with room left", i)
		}
		if ids[id] {
			t.Fatalf("page id %d handed out twice", id)
		}
		ids[id] = true
	}
	if _, ok := p.Allocate(); ok {
		t.Fatal("allocated a fifth page from a four-page pool")
	}
	// All four pages are allocated but unpinned, so all are evictable and count as free: usage is
	// zero even with the pool physically full (stats.py:131-136@3b3ffc97).
	if p.Used() != 4 || p.Usage() != 0 {
		t.Errorf("used %d usage %v, want 4 and 0 (evictable pages count as free)", p.Used(), p.Usage())
	}
}

// Usage counts only pinned (non-evictable) pages, over capacity less the null block.
func TestHostPoolUsageCountsPinnedOnly(t *testing.T) {
	p := NewHostPool(4, GiB) // capacity 4; total for usage is 4-1 = 3
	a, _ := p.Allocate()
	p.Sync(a)
	if p.Usage() != 0 {
		t.Fatalf("usage %v with an unpinned page, want 0", p.Usage())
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
	// The freed id is reused, keeping ids bounded.
	b, ok := p.Allocate()
	if !ok || b != a {
		t.Errorf("reused id %d ok=%v, want the freed id %d", b, ok, a)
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
