package kv

import (
	"reflect"
	"testing"
)

func iterIDs(p *Pool) []int {
	var ids []int
	for _, f := range p.IterFree() {
		ids = append(ids, f.ID)
	}
	return ids
}

// TestIterFreeExpandsVirginRun walks the free queue head-to-tail, with the lazily-materialized
// virgin run expanded to the ids vLLM would iterate there, and always NumFree entries.
func TestIterFreeVirginAndOrder(t *testing.T) {
	p := NewPool(5, true) // null=0, free virgin run {1,2,3,4}
	if got := iterIDs(p); !reflect.DeepEqual(got, []int{1, 2, 3, 4}) {
		t.Fatalf("virgin run: IterFree ids %v, want [1 2 3 4]", got)
	}
	if len(p.IterFree()) != p.NumFree() {
		t.Fatalf("IterFree len %d != NumFree %d", len(p.IterFree()), p.NumFree())
	}
	bs := p.New(2) // take 1,2 from the virgin head; queue now {3,4}
	if got := iterIDs(p); !reflect.DeepEqual(got, []int{3, 4}) {
		t.Fatalf("after New(2): IterFree ids %v, want [3 4]", got)
	}
	// BlockByID resolves a materialized (allocated) block, and the null block; an unmaterialized
	// virgin id is nil.
	if p.BlockByID(bs[0].ID) != bs[0] || p.BlockByID(0) != p.null {
		t.Fatalf("BlockByID did not resolve an allocated block or the null block")
	}
	if p.BlockByID(4) != nil {
		t.Fatalf("BlockByID of an unmaterialized virgin id should be nil")
	}
	// Freeing an uncached block prepends it (evicted first), ahead of the virgin run.
	p.Free([]*Block{bs[0]})
	if got := iterIDs(p); !reflect.DeepEqual(got, []int{1, 3, 4}) {
		t.Fatalf("after Free(uncached 1): IterFree ids %v, want [1 3 4]", got)
	}
	if len(p.IterFree()) != p.NumFree() {
		t.Fatalf("IterFree len %d != NumFree %d", len(p.IterFree()), p.NumFree())
	}
}

// TestFreeEvictFirstPlacesCachedAtHead: a cached block freed with evict_first goes to the eviction
// end (head), not the tail, so it is reused before other cached blocks. Free (evict_first=False)
// keeps a cached block at the tail.
func TestFreeEvictFirstPlacesCachedAtHead(t *testing.T) {
	// Default (evict_first=False): a cached block goes to the tail.
	p := NewPool(4, true)     // null=0, free virgin run {1,2,3}
	bs := p.New(2)            // take 1,2
	bs[0].Hash = []byte("h0") // mark cached
	bs[1].Hash = nil          // uncached
	p.Free([]*Block{bs[0], bs[1]})
	// uncached (2) prepends ahead of virgin {3}; cached (1) appends after it.
	if got := iterIDs(p); !reflect.DeepEqual(got, []int{2, 3, 1}) {
		t.Fatalf("Free: IterFree ids %v, want [2 3 1] (uncached head, cached tail)", got)
	}

	// evict_first=True: the cached block goes to the head instead.
	p2 := NewPool(4, true)
	b2 := p2.New(2)
	b2[0].Hash = []byte("h0")
	b2[1].Hash = []byte("h1")
	p2.FreeEvictFirst([]*Block{b2[0], b2[1]})
	if got := iterIDs(p2); !reflect.DeepEqual(got, []int{1, 2, 3}) {
		t.Fatalf("FreeEvictFirst: IterFree ids %v, want [1 2 3] (both cached, at head before virgin)", got)
	}
}
