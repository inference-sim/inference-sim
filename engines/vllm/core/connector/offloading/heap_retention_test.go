// Original to blis-vllm.

package offloading

import (
	"runtime"
	"sync/atomic"
	"testing"
	"time"
)

// collected reports whether the finalizer of an object has run, collecting garbage for a bounded
// time: an object that nothing reaches is collected within a few cycles, one that something still
// reaches is not however long this waits.
func collected(done *atomic.Bool) bool {
	for i := 0; i < 60 && !done.Load(); i++ {
		runtime.GC()
		time.Sleep(10 * time.Millisecond)
	}
	return done.Load()
}

// addTracked inserts into p an evictable chunk under key and arranges for done to be set when the
// chunk is collected. It does not return the chunk, so the caller holds no reference to it.
//
//go:noinline
func addTracked(p *lruPolicy, key Key, done *atomic.Bool) {
	c := &chunk{refCnt: 0}
	runtime.SetFinalizer(c, func(*chunk) { done.Store(true) })
	p.insert(key, c, nil)
}

// Resetting the cache releases every chunk of the old tier. The eviction heap survives a reset of
// the cache, so a chunk left in the heap's backing array past its length would stay reachable
// until later pushes overwrote the slot.
func TestResetReleasesTheOldTier(t *testing.T) {
	p := newLRU()
	var done [3]atomic.Bool
	for i := range done {
		addTracked(p, makeKey([]byte{byte(i), 9}, 0), &done[i])
	}
	if p.heaps[0].Len() != 3 {
		t.Fatalf("heap holds %d chunks, want 3", p.heaps[0].Len())
	}
	p.clear()
	for i := range done {
		if !collected(&done[i]) {
			t.Fatalf("chunk %d of the old tier is still reachable after the cache was reset", i)
		}
	}
	if p.heaps[0].Len() != 0 {
		t.Fatalf("heap holds %d chunks after the reset", p.heaps[0].Len())
	}
}

// A chunk that is evicted, or that fails its store and is removed, is released too.
func TestEvictedAndRemovedChunksAreReleased(t *testing.T) {
	p := newLRU()
	var evicted, removed atomic.Bool
	addTracked(p, makeKey([]byte{1}, 0), &evicted)
	if out := p.evict(1, nil); len(out) != 1 {
		t.Fatalf("evicted %d chunks, want 1", len(out))
	}
	if !collected(&evicted) {
		t.Fatal("an evicted chunk is still reachable")
	}
	k := makeKey([]byte{2}, 0)
	addTracked(p, k, &removed)
	p.remove(k)
	if !collected(&removed) {
		t.Fatal("a removed chunk is still reachable")
	}
	runtime.KeepAlive(p)
}
