// Original to blis-vllm.

package offloading

import (
	"fmt"
	"math/rand"
	"slices"
	"testing"
)

// lazyLRU is the policy as it was before the eviction heap held each chunk once: the
// lazy-invalidating heap vLLM's LRU policy kept until b365572548 (#69540), a recency change pushing a new entry and a
// popped entry that no longer matches its key's rank or evictability being dropped, with the
// rebuild and compaction rules. It is the reference the indexed heap must give the same evictions
// as: the same keys, in the same order, whatever sequence of operations led there.
type lazyLRU struct {
	m            map[Key]*lazyChunk
	items        []lazyEntry
	numEvictable int
	next         int
	generation   int
	// ranks are the requests' provisional ranks taken in generation rankGen.
	ranks   map[*reqAccess]int
	rankGen int
	// counters for the benchmarks: heap pops made by evict, those dropped as stale, the most entries held
	pops, stale, peak int
}

type lazyChunk struct {
	rank      rank
	refCnt    int
	evictable bool
	picked    bool
}

type lazyEntry struct {
	rank rank
	key  Key
}

func newLazyLRU() *lazyLRU { return &lazyLRU{m: map[Key]*lazyChunk{}} }

func (h *lazyLRU) less(i, j int) bool {
	a, b := &h.items[i], &h.items[j]
	if a.rank != b.rank {
		return a.rank.less(b.rank)
	}
	return a.key < b.key
}
func (h *lazyLRU) up(j int) {
	for {
		i := (j - 1) / 2
		if i == j || !h.less(j, i) {
			break
		}
		h.items[i], h.items[j] = h.items[j], h.items[i]
		j = i
	}
}
func (h *lazyLRU) down(i0, n int) {
	i := i0
	for {
		j1 := 2*i + 1
		if j1 >= n || j1 < 0 {
			break
		}
		j := j1
		if j2 := j1 + 1; j2 < n && h.less(j2, j1) {
			j = j2
		}
		if !h.less(j, i) {
			break
		}
		h.items[i], h.items[j] = h.items[j], h.items[i]
		i = j
	}
}
func (h *lazyLRU) push(e lazyEntry) {
	h.items = append(h.items, e)
	h.peak = max(h.peak, len(h.items))
	h.up(len(h.items) - 1)
}
func (h *lazyLRU) pop() lazyEntry {
	n := len(h.items) - 1
	h.items[0], h.items[n] = h.items[n], h.items[0]
	h.down(0, n)
	e := h.items[n]
	h.items = h.items[:n]
	return e
}
func (h *lazyLRU) rebuild() {
	h.items = h.items[:0]
	for k, c := range h.m {
		if c.evictable {
			h.items = append(h.items, lazyEntry{c.rank, k})
		}
	}
	for i := len(h.items)/2 - 1; i >= 0; i-- {
		h.down(i, len(h.items))
	}
}
func (h *lazyLRU) maybeCompact() {
	if len(h.items) >= max(64, 2*h.numEvictable) {
		h.rebuild()
	}
}
func (h *lazyLRU) updateHeap(updated []Key) {
	if len(updated) == 0 {
		return
	}
	if len(updated) >= max(64, h.numEvictable/4) {
		h.rebuild()
		return
	}
	for _, k := range updated {
		h.push(lazyEntry{h.m[k].rank, k})
	}
	h.maybeCompact()
}
func (h *lazyLRU) touch(keys []Key) {
	var updated []Key
	for _, k := range keys {
		if c := h.m[k]; c != nil {
			h.next++
			c.rank = rank{h.next, 0}
			if c.evictable {
				updated = append(updated, k)
			}
		}
	}
	h.updateHeap(updated)
}
func (h *lazyLRU) requestRank(a *reqAccess) int {
	if h.ranks == nil || h.rankGen != h.generation {
		h.ranks, h.rankGen = map[*reqAccess]int{}, h.generation
	}
	if h.ranks[a] == 0 {
		h.next++
		h.ranks[a] = h.next
	}
	return h.ranks[a]
}
func (h *lazyLRU) onRequestAccess(keys []Key, a *reqAccess) {
	if len(keys) == 0 {
		return
	}
	rr := h.requestRank(a)
	var updated []Key
	for _, k := range keys {
		pos, ok := a.positions[k]
		c := h.m[k]
		if !ok || c == nil {
			continue
		}
		nr := rank{rr, -pos}
		if !c.rank.less(nr) {
			continue
		}
		c.rank = nr
		if c.evictable {
			updated = append(updated, k)
		}
	}
	h.updateHeap(updated)
}
func (h *lazyLRU) insert(k Key, c *lazyChunk, a *reqAccess) {
	if c.evictable {
		h.numEvictable++
	}
	h.m[k] = c
	if pos, ok := a.positions[k]; ok {
		c.rank = rank{h.requestRank(a), -pos}
	} else {
		h.next++
		c.rank = rank{h.next, 0}
	}
	if c.refCnt == 0 {
		h.setEvictable(c)
		h.push(lazyEntry{c.rank, k})
	}
}
func (h *lazyLRU) setEvictable(c *lazyChunk) {
	if !c.evictable {
		c.evictable = true
		h.numEvictable++
	}
}
func (h *lazyLRU) markEvictable(k Key) {
	if c := h.m[k]; c != nil {
		h.setEvictable(c)
		h.push(lazyEntry{c.rank, k})
		h.maybeCompact()
	}
}
func (h *lazyLRU) markNonEvictable(k Key) {
	if c := h.m[k]; c != nil && c.evictable {
		c.evictable = false
		h.numEvictable--
	}
}
func (h *lazyLRU) remove(k Key) {
	if c := h.m[k]; c != nil && c.evictable {
		h.numEvictable--
	}
	delete(h.m, k)
}
func (h *lazyLRU) clear() {
	h.m = map[Key]*lazyChunk{}
	h.numEvictable, h.next = 0, 0
	h.items = h.items[:0]
	h.generation++
}
func (h *lazyLRU) evict(n int, protected map[Key]bool) []Key {
	if n == 0 {
		return []Key{}
	}
	var selected, deferred []lazyEntry
	var chosen []*lazyChunk
	for len(h.items) > 0 && len(selected) < n {
		e := h.pop()
		h.pops++
		c := h.m[e.key]
		if c == nil || !c.evictable || c.rank != e.rank || c.picked {
			h.stale++
			continue
		}
		if protected[e.key] {
			deferred = append(deferred, e)
			continue
		}
		selected = append(selected, e)
		c.picked = true
		chosen = append(chosen, c)
	}
	for _, c := range chosen {
		c.picked = false
	}
	if len(selected) < n {
		for _, e := range append(selected, deferred...) {
			h.push(e)
		}
		return nil
	}
	for _, e := range deferred {
		h.push(e)
	}
	out := make([]Key, n)
	for i, e := range selected {
		out[i] = e.key
		chosen[i].evictable = false
		h.numEvictable--
		delete(h.m, e.key)
	}
	h.maybeCompact()
	return out
}

// The indexed heap gives the evictions of vLLM's lazy heap over random sequences of the policy's
// operations: stores that complete or fail, loads that pin and release chunks, recency touches,
// request accesses, finishes, resets and evictions with and without protected keys, including ones
// that cannot be met. Keys of two groups at one position under one request share a rank, so the
// key bytes decide ties; touches repeat keys and reach most of the heap, so the bulk path runs.
func TestIndexedHeapEvictsAsTheLazyHeapDoes(t *testing.T) {
	for seed := int64(1); seed <= 60; seed++ {
		t.Run(fmt.Sprint("seed", seed), func(t *testing.T) {
			rng := rand.New(rand.NewSource(seed))
			p, ref := newLRU(), newLazyLRU()
			mkAccess := func() [2]*reqAccess { return [2]*reqAccess{newReqAccess(nextTestID()), newReqAccess(nextTestID())} }
			reqs := []([2]*reqAccess){mkAccess(), mkAccess(), mkAccess()}
			pos := make([]int, len(reqs))
			var keys []Key // every key ever inserted
			state := map[Key]string{}
			evictions, lastOp := 0, 0
			for step := 0; step < 4000; step++ {
				ri := rng.Intn(len(reqs))
				acc := reqs[ri]
				op := rng.Intn(14)
				lastOp = op
				switch {
				case op < 4: // insert a chunk whose store is pending, at a position of the request
					pos[ri]++
					h := []byte{byte(rng.Intn(9)), byte(pos[ri] % 5)}
					for g := 0; g < 2; g++ {
						k := makeKey(h, g)
						if _, in := p.chunks.m[k]; in {
							continue
						}
						for _, a := range acc {
							if _, ok := a.positions[k]; !ok {
								a.positions[k] = 16 * pos[ri]
							}
						}
						p.insert(k, &chunk{refCnt: -1}, acc[0])
						ref.insert(k, &lazyChunk{refCnt: -1}, acc[1])
						keys = append(keys, k)
						state[k] = "pending"
					}
				case op == 4 || op == 5: // a pending store completes, or fails
					for _, k := range keys {
						if state[k] != "pending" || rng.Intn(3) != 0 {
							continue
						}
						if rng.Intn(8) == 0 {
							p.remove(k)
							ref.remove(k)
							state[k] = ""
							continue
						}
						p.chunks.stored(p.get(k))
						ref.m[k].refCnt = 0
						p.markEvictable(k)
						ref.markEvictable(k)
						state[k] = "ready"
						break
					}
				case op == 6: // a load pins a ready chunk
					for _, k := range keys {
						if state[k] == "ready" && rng.Intn(4) == 0 {
							p.markNonEvictable(k)
							ref.markNonEvictable(k)
							state[k] = "loading"
							break
						}
					}
				case op == 7: // a load completes
					for _, k := range keys {
						if state[k] == "loading" && rng.Intn(2) == 0 {
							p.markEvictable(k)
							ref.markEvictable(k)
							state[k] = "ready"
							break
						}
					}
				case op == 8: // a recency touch of a random subset, with repeats; sometimes nearly all
					var ks []Key
					frac := 3 + rng.Intn(3)
					if rng.Intn(5) == 0 {
						frac = 1
					}
					for _, k := range keys {
						if _, in := p.chunks.m[k]; in && rng.Intn(frac) == 0 {
							ks = append(ks, k)
							if rng.Intn(6) == 0 {
								ks = append(ks, k)
							}
						}
					}
					p.updateRecency(ks)
					ref.touch(ks)
				case op == 9: // a request accesses cached keys
					var ks []Key
					for _, k := range keys {
						if _, in := p.chunks.m[k]; in && rng.Intn(3) == 0 {
							ks = append(ks, k)
						}
					}
					// The manager reports only a non-empty access (cpu/manager.py:211-212@3b3ffc97).
					if len(ks) > 0 {
						p.onRequestAccess(ks, acc[0])
						ref.onRequestAccess(ks, acc[1])
					}
				case op == 10 && rng.Intn(60) == 0: // reset
					p.clear()
					ref.clear()
					for k := range state {
						state[k] = ""
					}
					keys = keys[:0]
				default: // an eviction, with protected keys or without
					n := rng.Intn(7)
					if rng.Intn(20) == 0 {
						n = 40
					}
					var protected map[Key]bool
					if rng.Intn(2) == 0 {
						protected = map[Key]bool{}
						for _, k := range keys {
							if rng.Intn(4) == 0 {
								protected[k] = true
							}
						}
					}
					got := p.evict(n, protected)
					want := ref.evict(n, protected)
					if (got == nil) != (want == nil) {
						t.Fatalf("step %d: evict(%d) evicted %v, the lazy heap %v", step, n, got != nil, want != nil)
					}
					var gk []Key
					for _, e := range got {
						gk = append(gk, e.key)
						state[e.key] = ""
					}
					if got != nil {
						evictions += len(gk)
						if !slices.Equal(gk, want) {
							t.Fatalf("step %d: evict(%d) = %x, the lazy heap %x", step, n, gk, want)
						}
					}
				}
				if len(p.chunks.m) != len(ref.m) {
					t.Fatalf("step %d: %d cached chunks, the lazy heap %d", step, len(p.chunks.m), len(ref.m))
				}
				for k, c := range p.chunks.m {
					r := ref.m[k]
					if r == nil || r.rank != c.rank || r.evictable != c.evictable {
						t.Fatalf("step %d: chunk %x is %+v%v here and %+v there (op %d)", step, []byte(k), c.rank, c.evictable, r, lastOp)
					}
				}
				if p.numEvictable != ref.numEvictable {
					t.Fatalf("step %d: %d evictable chunks, the lazy heap %d", step, p.numEvictable, ref.numEvictable)
				}
			}
			if evictions == 0 {
				t.Fatal("no chunk was evicted")
			}
		})
	}
}

// Every evictable chunk is in the heap once and nothing else is: the heap order holds after any
// of the operations above.
func TestIndexedHeapHoldsExactlyTheEvictableChunks(t *testing.T) {
	rng := rand.New(rand.NewSource(9))
	p := newLRU()
	a := newReqAccess(nextTestID())
	var keys []Key
	for i := 0; i < 300; i++ {
		k := makeKey([]byte{byte(i), byte(i >> 8)}, 0)
		a.positions[k] = 16 * (i % 40)
		p.insert(k, &chunk{refCnt: 0}, a)
		keys = append(keys, k)
	}
	check := func(when string) {
		in := 0
		for i, c := range p.heaps[0].items {
			if c.hidx != i+1 || !c.evictable {
				t.Fatalf("%s: item %d has index %d, evictable %v", when, i, c.hidx, c.evictable)
			}
			if l := 2*i + 1; l < len(p.heaps[0].items) && p.heaps[0].less(l, i) {
				t.Fatalf("%s: item %d is below its child", when, i)
			}
			in++
		}
		ev := 0
		for _, c := range p.chunks.m {
			if c.evictable {
				ev++
			}
		}
		if in != ev || ev != p.numEvictable {
			t.Fatalf("%s: %d chunks in the heap, %d evictable, count %d", when, in, ev, p.numEvictable)
		}
	}
	check("after inserts")
	for step := 0; step < 200; step++ {
		k := keys[rng.Intn(len(keys))]
		switch rng.Intn(4) {
		case 0:
			p.markNonEvictable(k)
		case 1:
			p.markEvictable(k)
		case 2:
			p.updateRecency([]Key{k, keys[rng.Intn(len(keys))]})
		default:
			p.evict(1+rng.Intn(3), nil)
		}
		check(fmt.Sprint("step ", step))
	}
}

// testIDs numbers the requests of these tests: the policy keeps a request's provisional rank by its id.
var testIDs int

func nextTestID() string {
	testIDs++
	return fmt.Sprint("t", testIDs)
}
