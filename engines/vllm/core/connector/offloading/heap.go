// Original to blis-vllm.

package offloading

// entryHeap is the eviction order of the LRU policy: a min-heap of the chunks that can be
// evicted, ordered by rank and then by the key's bytes, which is the (rank, key) order of vLLM's
// eviction index within a retention class (LRUCachePolicy, _EvictionIndex, _SortedEntries,
// vllm/v1/kv_offload/cpu/policies/lru.py:25-134, 137-153@3b3ffc97). vLLM keeps each evictable
// chunk once, in an ordered tail or in sorted sublists; this heap holds each chunk once, at an
// index kept in the chunk (hidx), and moves it when its rank changes. Both evict the chunks in
// the same order, because the order is a strict total order
// on (rank, key): a key is in the cache once, so no two live entries compare equal.
//
// compared counts the entries the heap has compared, the cost of the policy's heap work.
type entryHeap struct {
	items    []*chunk
	compared int
}

func (h *entryHeap) Len() int { return len(h.items) }

// less is the heap's order; it counts the comparison.
func (h *entryHeap) less(i, j int) bool {
	h.compared++
	a, b := h.items[i], h.items[j]
	if a.rank != b.rank {
		return a.rank.less(b.rank)
	}
	return a.key < b.key
}

func (h *entryHeap) swap(i, j int) {
	h.items[i], h.items[j] = h.items[j], h.items[i]
	h.items[i].hidx, h.items[j].hidx = i+1, j+1
}

// push adds a chunk that is not in the heap.
func (h *entryHeap) push(c *chunk) {
	h.items = append(h.items, c)
	c.hidx = len(h.items)
	h.up(len(h.items) - 1)
}

// pop removes and returns the least chunk.
func (h *entryHeap) pop() *chunk {
	n := len(h.items) - 1
	h.swap(0, n)
	h.down(0, n)
	c := h.items[n]
	h.items[n] = nil
	h.items = h.items[:n]
	c.hidx = 0
	return c
}

// remove takes a chunk in the heap out of it.
func (h *entryHeap) remove(c *chunk) {
	i, n := c.hidx-1, len(h.items)-1
	if i != n {
		h.swap(i, n)
		if !h.down(i, n) {
			h.up(i)
		}
	}
	h.items[n] = nil
	h.items = h.items[:n]
	c.hidx = 0
}

// fix restores the order after the rank of a chunk in the heap changed.
func (h *entryHeap) fix(c *chunk) {
	if i := c.hidx - 1; !h.down(i, len(h.items)) {
		h.up(i)
	}
}

// init restores the order of the whole heap after any number of ranks changed.
func (h *entryHeap) init() {
	n := len(h.items)
	for i := n/2 - 1; i >= 0; i-- {
		h.down(i, n)
	}
}

// reset empties the heap. The slots are cleared before the slice is shortened: a pointer left
// in the backing array past the length would keep every chunk of the old tier reachable until
// later pushes overwrote the slots.
func (h *entryHeap) reset() {
	for _, c := range h.items {
		c.hidx = 0
	}
	clear(h.items)
	h.items = h.items[:0]
}

func (h *entryHeap) up(j int) {
	for {
		i := (j - 1) / 2 // parent
		if i == j || !h.less(j, i) {
			break
		}
		h.swap(i, j)
		j = i
	}
}

// down sifts item i0 toward the leaves of the first n items and reports whether it moved.
func (h *entryHeap) down(i0, n int) bool {
	i := i0
	for {
		j1 := 2*i + 1
		if j1 >= n || j1 < 0 { // j1 < 0 after int overflow
			break
		}
		j := j1 // left child
		if j2 := j1 + 1; j2 < n && h.less(j2, j1) {
			j = j2 // = 2*i + 2  // right child
		}
		if !h.less(j, i) {
			break
		}
		h.swap(i, j)
		i = j
	}
	return i > i0
}
