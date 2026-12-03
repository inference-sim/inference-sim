// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/kv_offload/cpu/manager.py at vLLM v0.34.0+0fda86a35419 (0fda86a35419c9c70dbfada224c838c10fbb62ad).
// Also vllm/v1/kv_offload/cpu/policies/lru.py (LRUCachePolicy), cpu/policies/base.py
// (ChunkStatus, order_request_keys) and cpu/spec.py (num_chunks from cpu_bytes_to_use).

package offloading

import (
	"cmp"
	"fmt"
	"slices"
	"sort"
)

// Key is an OffloadKey: a block hash with its KV cache group index appended as 4 big-endian
// bytes (make_offload_key, vllm/v1/kv_offload/base.py:29-31@5df63a72), as a string.
type Key string

func makeKey(hash []byte, group int) Key {
	b := append(append(make([]byte, 0, len(hash)+4), hash...), byte(group>>24), byte(group>>16), byte(group>>8), byte(group))
	return Key(b)
}

// group is get_offload_group_idx (base.py:39-41).
func (k Key) group() int {
	n := len(k)
	return int(k[n-4])<<24 | int(k[n-3])<<16 | int(k[n-2])<<8 | int(k[n-1])
}

// lookup is LookupResult (base.py:120-126) for a CPU tier, which never defers: MISS, HIT or
// HIT_PENDING (a chunk whose store is still in flight).
type lookup int

const (
	miss lookup = iota
	hit
	hitPending
)

// chunk is ChunkStatus (cpu/policies/base.py:29-49): ref_cnt is -1 until the chunk's store
// completes, then the number of loads reading it.
type chunk struct {
	refCnt int
	id     int
	// The LRU policy's state for the chunk's key, kept here so that one lookup of the key reaches
	// all of it. They are the policy's alone, and exist exactly while the chunk is in its cache.
	rank      rank
	born      int
	evictable bool
	picked    bool
}

func (c *chunk) ready() bool { return c.refCnt >= 0 }

// NumChunks is CPUOffloadingSpec's num_chunks (vllm/v1/kv_offload/cpu/spec.py:100-130@4ba787ec):
// cpu_bytes_to_use over one chunk's bytes, a worker's KV bytes per block times the workers
// times blocks_per_chunk, rounded up to the page size (the host's mmap.PAGESIZE).
func NumChunks(cpuBytes, workerBytesPerBlock int64, worldSize, blocksPerChunk int, pageSize int64) int {
	perChunk := ChunkBytes(workerBytesPerBlock, worldSize, blocksPerChunk, pageSize)
	if perChunk == 0 {
		return 0
	}
	return int(cpuBytes / perChunk)
}

// ChunkBytes is CPUOffloadingSpec's kv_bytes_per_chunk (vllm/v1/kv_offload/cpu/spec.py:106-130@4ba787ec):
// one chunk's bytes over the workers, rounded up to the page size, padding included; 0 when a
// worker holds no KV bytes.
func ChunkBytes(workerBytesPerBlock int64, worldSize, blocksPerChunk int, pageSize int64) int64 {
	if workerBytesPerBlock <= 0 || worldSize <= 0 {
		return 0
	}
	perChunk := workerBytesPerBlock * int64(worldSize) * int64(blocksPerChunk)
	return (perChunk + pageSize - 1) / pageSize * pageSize
}

// OffloadGroup is one KV cache group as the CPU tier's info reads it (OffloadingGroupConfig,
// vllm/v1/kv_offload/config.py:11-21@4ba787ec): its tokens a block and, for a sliding-window group,
// the chunks a request keeps (nil for a full-attention group).
type OffloadGroup struct {
	TokensPerBlock int  `json:"tokens_per_block"`
	WindowChunks   *int `json:"window_chunks"`
}

// ConfigInfo is CPUOffloadingManager.config_info's one series (vllm/v1/kv_offload/cpu/common.py:34-72
// and cpu/manager.py:482-485@4ba787ec): the vllm:kv_offload_config_info labels, the tier's chunks,
// blocks a chunk, bytes, and the tokens it holds for requests of maxModelLen tokens ("None" when
// maxModelLen is not known). A tiering manager adds its tier label (tiering/manager.py:1231-1248),
// which core/connector/tiering answers.
func ConfigInfo(numChunks, blocksPerChunk int, bytesPerChunk int64, maxModelLen int, groups []OffloadGroup) map[string]any {
	var tokens any = "None"
	if maxModelLen > 0 && len(groups) > 0 {
		perRequest := 0
		for _, g := range groups {
			per := g.TokensPerBlock * blocksPerChunk
			n := (maxModelLen + per - 1) / per
			if g.WindowChunks != nil && *g.WindowChunks < n {
				n = *g.WindowChunks
			}
			perRequest += n
		}
		tokens = numChunks * maxModelLen / perRequest
	}
	return map[string]any{"cpu_num_chunks": numChunks, "cpu_blocks_per_chunk": blocksPerChunk,
		"cpu_kv_cache_size_bytes": int64(numChunks) * bytesPerChunk, "cpu_kv_cache_size_tokens": tokens}
}

// cpuManager is CPUOffloadingManager (vllm/v1/kv_offload/cpu/manager.py:47-483@5df63a72) with the
// LRU cache policy (cpu/policies/lru.py:16-173), store_threshold below 2 (no admission filter)
// and no events. Request-scoped access state is reqAccess. Each method named after an
// OffloadingManager method (vllm/v1/kv_offload/base.py:235-421) is that method, and
// fid5_test.go replays vLLM's recorded and directly driven calls at the interface against them.
type cpuManager struct {
	numChunks, numAllocated int
	freeList                []int
	numEvictable            int
	lru                     *lruPolicy
	// writePending counts chunks whose store is in flight (_num_write_pending_chunks), and
	// allocations each prepare_store's chunk count since the last get_stats
	// (allocation_sizes_in_current_batch, manager.py:85-92).
	writePending int
	allocations  []int
	// generation is _cache_generation: reset_cache starts a new one, and a request's access
	// state from an earlier one is discarded (manager.py:144-155).
	generation int
}

func newCPUManager(numChunks int) *cpuManager {
	return &cpuManager{numChunks: numChunks, lru: newLRU()}
}

// current is _get_request_cache_access (manager.py:144-155): a request's state from before the
// last reset_cache is started afresh.
func (m *cpuManager) current(a *reqAccess) *reqAccess {
	if a.generation != m.generation {
		positions := a.positions
		*a = *newReqAccess()
		a.positions, a.generation = positions, m.generation
	}
	return a
}

// onNewRequest is on_new_request (manager.py:184-187): the request's access state, offloaded at
// chunk level (RequestOffloadingContext's default, base.py:139-141).
func (m *cpuManager) onNewRequest(a *reqAccess) string {
	m.current(a)
	return "CHUNK_LEVEL"
}

// loadSource is get_load_source (manager.py:197-202): a CPU tier's hits are the host's.
func (m *cpuManager) loadSource() string { return "HOST" }

// touch is touch (manager.py:234-236), the policy's.
func (m *cpuManager) touch(keys []Key) { m.lru.touchReq(keys) }

// hasPendingWork is has_pending_work (base.py:403-409): a CPU tier keeps no work of its own.
func (m *cpuManager) hasPendingWork() bool { return false }

// resetCache is reset_cache (manager.py:429-442).
func (m *cpuManager) resetCache() {
	m.lru.clear()
	m.generation++
	m.numEvictable, m.writePending = 0, 0
	m.freeList = m.freeList[:0]
	m.numAllocated = 0
}

// cpuStats are get_stats's CPU gauges and allocation sizes (manager.py:449-483), after which the
// allocation sizes start again.
type cpuStats struct {
	usage, write, read float64
	allocations        []int
}

func (m *cpuManager) stats() cpuStats {
	var st cpuStats
	used := m.numAllocated - len(m.freeList) - m.numEvictable
	if m.numChunks > 0 {
		st.usage = float64(used) / float64(m.numChunks)
		st.write = float64(m.writePending) / float64(m.numChunks)
	}
	st.read = max(st.usage-st.write, 0)
	st.allocations, m.allocations = m.allocations, nil
	return st
}

// reqAccess is _RequestCacheAccess (manager.py:33-44): the keys a request observed, grouped by
// KV cache group in observation order, with their token end positions (ReqContext's
// _offload_key_positions, base.py:103-117).
type reqAccess struct {
	groups    map[int][]Key
	seen      map[Key]bool
	positions map[Key]int
	finished  bool
	// storeMisses are the keys this request already reported to on_store_miss (store_miss_keys).
	storeMisses map[Key]bool
	generation  int
	// lruRank is the request's provisional LRU rank and the cache generation it was taken in
	// (_RequestRank, vllm/v1/kv_offload/cpu/policies/lru.py:20-23@4ba787ec); 0 is none yet.
	lruRank, lruGeneration int
}

// positionOf is ReqContext.get_offload_key_position (vllm/v1/kv_offload/base.py@4ba787ec).
func (a *reqAccess) positionOf(k Key) (int, bool) {
	if a == nil {
		return 0, false
	}
	p, ok := a.positions[k]
	return p, ok
}

func newReqAccess() *reqAccess {
	return &reqAccess{groups: map[int][]Key{}, seen: map[Key]bool{}, positions: map[Key]int{}, storeMisses: map[Key]bool{}}
}

func (m *cpuManager) numFree() int { return len(m.freeList) + m.numChunks - m.numAllocated }

// allocate is _allocate_chunks (manager.py:97-111): fresh chunks first, then reused ones off the
// free list's tail.
func (m *cpuManager) allocate(n int) []*chunk {
	fresh := min(n, m.numChunks-m.numAllocated)
	out := make([]*chunk, 0, n)
	for i := 0; i < fresh; i++ {
		out = append(out, &chunk{refCnt: -1, id: m.numAllocated})
		m.numAllocated++
	}
	for i := fresh; i < n; i++ {
		id := m.freeList[len(m.freeList)-1]
		m.freeList = m.freeList[:len(m.freeList)-1]
		out = append(out, &chunk{refCnt: -1, id: id})
	}
	return out
}

// record is _record_request_cache_access (vllm/v1/kv_offload/cpu/manager.py:163-189@4ba787ec)
// for the keys' order. It returns the keys the request observes for the first time, which the
// manager reports to the policy (on_request_access, :182-183).
func (a *reqAccess) record(keys []Key) []Key {
	var fresh []Key
	for _, k := range keys {
		if a.seen[k] {
			continue
		}
		if a.finished {
			panic("offloading: new cache keys observed after request finalization")
		}
		a.groups[k.group()] = append(a.groups[k.group()], k)
		a.seen[k] = true
		fresh = append(fresh, k)
	}
	return fresh
}

// lookup is lookup (manager.py:188-195).
func (m *cpuManager) lookup(k Key) lookup {
	c := m.lru.chunks.get(k)
	switch {
	case c == nil:
		return miss
	case !c.ready():
		return hitPending
	}
	return hit
}

// prepareLoad is prepare_load (manager.py:203-231): it pins each chunk and returns their ids.
func (m *cpuManager) prepareLoad(keys []Key, a *reqAccess) []int {
	a = m.current(a)
	ids := make([]int, len(keys))
	for i, k := range keys {
		c := m.lru.chunks.get(k)
		if c == nil || !c.ready() {
			panic(fmt.Sprintf("offloading: chunk %x is not ready for reading", []byte(k)))
		}
		if c.refCnt == 0 {
			m.lru.markNonEvictable(k)
			m.numEvictable--
		}
		c.refCnt++
		ids[i] = c.id
	}
	m.lru.onRequestAccess(a.record(keys), a)
	return ids
}

// completeLoad is complete_load (manager.py:237-248).
func (m *cpuManager) completeLoad(keys []Key) {
	for _, k := range keys {
		c := m.lru.chunks.get(k)
		c.refCnt--
		if c.refCnt == 0 {
			m.numEvictable++
			m.lru.markEvictable(k)
		}
	}
}

// prepareStore is prepare_store (manager.py:250-362) without a store threshold: the keys not yet
// in the cache are stored, evicting LRU chunks for room; ok is false when that fails (the
// caller's "cannot store chunks", scheduler.py:1735-1740). Chunk ids are the store's
// destinations; evicted are the keys evicted for room.
func (m *cpuManager) prepareStore(keys []Key, a *reqAccess) (stored []Key, chunkIDs []int, evicted []Key, ok bool) {
	a = m.current(a)
	// recorded marks the keys stored or already ready: the keys whose access is recorded.
	recorded := make([]bool, len(keys))
	for i, k := range keys {
		c := m.lru.chunks.get(k)
		if c == nil {
			stored = append(stored, k)
			recorded[i] = true
		} else if c.ready() {
			recorded[i] = true
		}
	}
	// on_store_miss (manager.py:283-291), once per request and key.
	var misses []Key
	for _, k := range stored {
		if !a.storeMisses[k] {
			misses = append(misses, k)
		}
	}
	if len(misses) > 0 {
		m.lru.onStoreMiss(misses)
		for _, k := range misses {
			a.storeMisses[k] = true
		}
	}
	var rec []Key
	for i, k := range keys {
		if recorded[i] {
			rec = append(rec, k)
		}
	}
	m.lru.onRequestAccess(a.record(rec), a)
	if len(stored) == 0 {
		return nil, nil, nil, true
	}
	m.allocations = append(m.allocations, len(stored))
	if need := len(stored) - m.numFree(); need > 0 {
		if need > m.numEvictable {
			return nil, nil, nil, false
		}
		protected := make(map[Key]bool, len(keys))
		for _, k := range keys {
			protected[k] = true
		}
		out := m.lru.evict(need, protected)
		if out == nil {
			return nil, nil, nil, false
		}
		m.numEvictable -= len(out)
		for _, e := range out {
			m.freeList = append(m.freeList, e.chunk.id)
			evicted = append(evicted, e.key)
		}
	}
	chunks := m.allocate(len(stored))
	chunkIDs = make([]int, len(chunks))
	for i, k := range stored {
		m.lru.insert(k, chunks[i], a)
		chunkIDs[i] = chunks[i].id
	}
	m.writePending += len(stored)
	return stored, chunkIDs, evicted, true
}

// completeStore is complete_store (manager.py:364-397): a stored chunk becomes readable, and a
// failed store's chunk is dropped and its slot freed.
func (m *cpuManager) completeStore(keys []Key, success bool) {
	for _, k := range keys {
		c := m.lru.get(k)
		if c == nil || c.ready() {
			continue
		}
		m.writePending--
		if success {
			m.lru.chunks.stored(c)
			m.numEvictable++
			m.lru.markEvictable(k)
		} else {
			m.lru.remove(k)
			m.freeList = append(m.freeList, c.id)
		}
	}
}

// requestFinished is on_request_finished (manager.py:399-426) and the LRU's
// (lru.py:578-587): the request's keys, each group's in position order, then across groups in
// head-to-tail order (order_request_keys, cpu/policies/base.py:12-24), become most recent, the
// head last.
func (m *cpuManager) requestFinished(a *reqAccess) {
	if a.finished || a.generation != m.generation {
		return
	}
	a.finished = true
	gs := make([]int, 0, len(a.groups))
	for g := range a.groups {
		gs = append(gs, g)
	}
	sort.Ints(gs)
	groups := make([][]Key, 0, len(gs))
	for _, g := range gs {
		ks := append([]Key(nil), a.groups[g]...)
		sortByPosition(ks, a.positions)
		groups = append(groups, ks)
	}
	m.lru.onRequestFinished(groups, a.positions)
}

// sortByPosition orders the keys by position when every key has one, keeping the order of equal
// positions, and leaves them as they are otherwise. It is sort.SliceStable on positions[key] (a
// stable sort's result is determined by the comparison alone), reading each position once.
func sortByPosition(keys []Key, positions map[Key]int) {
	type positioned struct {
		key Key
		pos int
	}
	ps := make([]positioned, len(keys))
	sorted := true
	for i, k := range keys {
		p, ok := positions[k]
		if !ok {
			return
		}
		ps[i] = positioned{k, p}
		sorted = sorted && (i == 0 || ps[i-1].pos <= p)
	}
	if sorted {
		return
	}
	slices.SortStableFunc(ps, func(a, b positioned) int { return cmp.Compare(a.pos, b.pos) })
	for i := range ps {
		keys[i] = ps[i].key
	}
}

// rank is an LRU recency rank (lru.py:16, _HeapEntry@4ba787ec): a request's keys share its
// provisional rank, ordered by minus their token position so its tails precede its heads; every
// other rank is (n, 0). Ranks order lexicographically.
type rank struct{ major, minor int }

func (r rank) less(o rank) bool {
	return r.major < o.major || (r.major == o.major && r.minor < o.minor)
}

// lruPolicy is LRUCachePolicy (vllm/v1/kv_offload/cpu/policies/lru.py:26-230@4ba787ec): every
// chunk has a recency rank, assigned on insert and on a request's access; eviction takes the
// evictable chunks of lowest rank. At v0.33.0 an active request's keys share one provisional
// rank across store batches, so a running request's prefix is not evicted between its batches;
// finalization commits its recency. The evictable chunks live in vLLM's lazy-invalidating
// min-heap of (rank, key) entries (lru.py:16, 70-102): a recency change pushes a new entry,
// and an entry that no longer matches its key's rank or evictability is dropped when popped, so
// an eviction of k chunks costs O(k log n) rather than a sort of every evictable chunk.
type lruPolicy struct {
	// chunks holds each cached chunk with its rank, its evictability and the order it entered the
	// cache in (Python's dict order of LRUCachePolicy.chunks, which a trace's listing of equal
	// ranks follows; the eviction order breaks ties by key bytes).
	chunks chunkSet
	heap   entryHeap
	// numEvictable is the number of chunks whose evictable flag is set.
	numEvictable int
	nextBorn     int
	next         int
	// generation is _cache_generation, which clear advances so no request keeps a rank taken
	// before the reset.
	generation int
}

// chunkSet is the policy's chunks (LRUCachePolicy.chunks). Every change to which keys it holds,
// or to whether a chunk's store has completed, is made by its methods, and each advances epoch:
// a lookup answer computed at one epoch holds while the epoch is unchanged (lookupMemo).
type chunkSet struct {
	m     map[Key]*chunk
	epoch uint64
}

func (s *chunkSet) get(k Key) *chunk { return s.m[k] }

func (s *chunkSet) has(k Key) bool {
	_, ok := s.m[k]
	return ok
}

func (s *chunkSet) put(k Key, c *chunk) {
	s.m[k] = c
	s.epoch++
}

func (s *chunkSet) del(k Key) {
	delete(s.m, k)
	s.epoch++
}

func (s *chunkSet) reset() {
	s.m = map[Key]*chunk{}
	s.epoch++
}

// stored marks the chunk's store complete: it becomes readable.
func (s *chunkSet) stored(c *chunk) {
	c.refCnt = 0
	s.epoch++
}

// heapEntry is _HeapEntry: a rank and the key it was taken for.
type heapEntry struct {
	rank rank
	key  Key
}

// entryHeap is the min-heap of heapq, ordered by rank and then by the key's bytes. compared
// counts the entries it has compared, which is the cost of the policy's heap work.
type entryHeap struct {
	items    []heapEntry
	compared int
}

func (h *entryHeap) Len() int { return len(h.items) }

// less is the heap's order; it counts the comparison.
func (h *entryHeap) less(i, j int) bool {
	h.compared++
	a, b := &h.items[i], &h.items[j]
	if a.rank != b.rank {
		return a.rank.less(b.rank)
	}
	return a.key < b.key
}

// push, pop and init are container/heap's Push, Pop and Init (the same sifts, so the same
// comparisons and the same layout), called without the interface.
func (h *entryHeap) push(e heapEntry) {
	h.items = append(h.items, e)
	h.up(len(h.items) - 1)
}

func (h *entryHeap) pop() heapEntry {
	n := len(h.items) - 1
	h.items[0], h.items[n] = h.items[n], h.items[0]
	h.down(0, n)
	e := h.items[n]
	h.items = h.items[:n]
	return e
}

func (h *entryHeap) init() {
	n := len(h.items)
	for i := n/2 - 1; i >= 0; i-- {
		h.down(i, n)
	}
}

func (h *entryHeap) up(j int) {
	for {
		i := (j - 1) / 2 // parent
		if i == j || !h.less(j, i) {
			break
		}
		h.items[i], h.items[j] = h.items[j], h.items[i]
		j = i
	}
}

func (h *entryHeap) down(i0, n int) {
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
		h.items[i], h.items[j] = h.items[j], h.items[i]
		i = j
	}
}

func newLRU() *lruPolicy {
	return &lruPolicy{chunks: chunkSet{m: map[Key]*chunk{}}}
}

// get is get (lru.py:104-105).
func (p *lruPolicy) get(k Key) *chunk { return p.chunks.get(k) }

// remove is remove, after a failed store.
func (p *lruPolicy) remove(k Key) {
	if c := p.chunks.get(k); c != nil && c.evictable {
		p.numEvictable--
	}
	p.chunks.del(k)
}

// clear is clear (lru.py:165-172): it also advances the cache generation.
func (p *lruPolicy) clear() {
	p.chunks.reset()
	p.numEvictable, p.next = 0, 0
	p.heap.items = p.heap.items[:0]
	p.generation++
}

// requestRank is _get_request_rank (lru.py:51-61): the request's provisional rank, taken once
// per cache generation.
func (p *lruPolicy) requestRank(a *reqAccess) int {
	if a == nil {
		p.next++
		return p.next
	}
	if a.lruRank == 0 || a.lruGeneration != p.generation {
		p.next++
		a.lruRank, a.lruGeneration = p.next, p.generation
	}
	return a.lruRank
}

// touchReq is touch (lru.py:128-130): the keys, last first, become most recent.
func (p *lruPolicy) touchReq(keys []Key) {
	rev := make([]Key, len(keys))
	for i, k := range keys {
		rev[len(keys)-1-i] = k
	}
	p.touch(rev)
}

// onStoreMiss is the base policy's on_store_miss, a touch. The keys are not in the cache yet,
// so for the LRU it changes nothing.
func (p *lruPolicy) onStoreMiss(keys []Key) { p.touchReq(keys) }

// onRequestAccess is on_request_access (lru.py:132-152): each newly observed key with a token
// position takes the request's shared rank at minus that position, unless it already ranks at or
// above it.
func (p *lruPolicy) onRequestAccess(keys []Key, a *reqAccess) {
	if len(keys) == 0 || a == nil {
		return
	}
	rr := p.requestRank(a)
	var updated []Key
	for _, k := range keys {
		pos, ok := a.positions[k]
		if !ok {
			continue
		}
		c := p.chunks.get(k)
		if c == nil {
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
	p.updateHeap(updated)
}

// onRequestFinished is on_request_finished (lru.py:154-163): the request's keys in head-to-tail
// order across groups (order_request_keys), the head made most recent.
func (p *lruPolicy) onRequestFinished(groups [][]Key, positions map[Key]int) {
	var keys []Key
	for _, g := range groups {
		keys = append(keys, g...)
	}
	sortByPosition(keys, positions)
	p.touchReq(keys)
}

// insert is insert (lru.py:107-121): a key the request positions takes the request's shared
// rank at minus its position; any other the next rank.
func (p *lruPolicy) insert(k Key, c *chunk, a *reqAccess) {
	// A key already cached keeps its evictable flag, as the policy's flag was the key's, not the chunk's.
	if old := p.chunks.get(k); old != nil && old != c {
		c.evictable = old.evictable
		if old.evictable {
			p.numEvictable--
		}
	}
	if c.evictable {
		p.numEvictable++
	}
	p.chunks.put(k, c)
	p.nextBorn++
	c.born = p.nextBorn
	if pos, ok := a.positionOf(k); ok {
		c.rank = rank{p.requestRank(a), -pos}
	} else {
		p.next++
		c.rank = rank{p.next, 0}
	}
	if c.refCnt == 0 {
		p.setEvictable(c)
		p.push(k, c)
	}
}

// setEvictable sets the chunk's evictable flag, keeping the count.
func (p *lruPolicy) setEvictable(c *chunk) {
	if !c.evictable {
		c.evictable = true
		p.numEvictable++
	}
}

// touch is _update_recency (lru.py:86-88, _assign_new_rank :63-68): each present key, in order,
// gets the next rank.
func (p *lruPolicy) touch(keys []Key) {
	var updated []Key
	for _, k := range keys {
		if c := p.chunks.get(k); c != nil {
			p.next++
			c.rank = rank{p.next, 0}
			if c.evictable {
				updated = append(updated, k)
			}
		}
	}
	p.updateHeap(updated)
}

// push is _push_evictable (lru.py:70-74): an entry for the key at its current rank.
func (p *lruPolicy) push(k Key, c *chunk) { p.heap.push(heapEntry{c.rank, k}) }

// isCurrent is _is_current (lru.py:76-78): the entry still names its key's rank, and the key is
// still evictable.
func (p *lruPolicy) isCurrent(e heapEntry) bool {
	c := p.chunks.get(e.key)
	return c != nil && c.evictable && c.rank == e.rank
}

// rebuild is the heap rebuilt from the evictable keys alone, with each at its current rank.
func (p *lruPolicy) rebuild() {
	p.heap.items = p.heap.items[:0]
	for k, c := range p.chunks.m {
		if c.evictable {
			p.heap.items = append(p.heap.items, heapEntry{c.rank, k})
		}
	}
	p.heap.init()
}

// maybeCompact is _maybe_compact_heap (lru.py:80-84): once lazy entries outnumber the evictable
// keys twice over (and 64), they are dropped.
func (p *lruPolicy) maybeCompact() {
	if len(p.heap.items) < max(64, 2*p.numEvictable) {
		return
	}
	p.rebuild()
}

// updateHeap is _update_heap (lru.py:90-102): a large update rebuilds the heap, a small one pushes.
func (p *lruPolicy) updateHeap(updated []Key) {
	if len(updated) == 0 {
		return
	}
	if len(updated) >= max(64, p.numEvictable/4) {
		p.rebuild()
		return
	}
	for _, k := range updated {
		p.push(k, p.chunks.get(k))
	}
	p.maybeCompact()
}

// eviction is one evicted chunk with its key.
type eviction struct {
	key   Key
	chunk *chunk
}

// evict is evict (lru.py:175-220): the n evictable, unprotected chunks of lowest (rank, key),
// least recent first, or nil (and nothing changed) if there are fewer. Entries popped on the way
// that no longer match their key are dropped; protected keys are pushed back.
func (p *lruPolicy) evict(n int, protected map[Key]bool) []eviction {
	if n == 0 {
		return []eviction{}
	}
	var selected []heapEntry
	var deferred []heapEntry
	var chosen []*chunk
	// unpick clears the marks of the chunks chosen so far (a chunk's picked flag is a set of the keys picked in this call).
	unpick := func() {
		for _, c := range chosen {
			c.picked = false
		}
	}
	for p.heap.Len() > 0 && len(selected) < n {
		e := p.heap.pop()
		c := p.chunks.get(e.key)
		if c == nil || !c.evictable || c.rank != e.rank {
			continue
		}
		// Re-pinning without a recency change can leave an equivalent lazy entry behind: each
		// key is selected once.
		if c.picked {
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
	unpick()
	if len(selected) < n {
		for _, e := range selected {
			p.heap.push(e)
		}
		for _, e := range deferred {
			p.heap.push(e)
		}
		return nil
	}
	for _, e := range deferred {
		p.heap.push(e)
	}
	out := make([]eviction, n)
	for i, e := range selected {
		k := e.key
		c := chosen[i]
		out[i] = eviction{k, c}
		c.evictable = false
		p.numEvictable--
		p.chunks.del(k)
	}
	p.maybeCompact()
	return out
}

// markEvictable is mark_evictable (lru.py:222-229): a chunk whose store or last load completed.
func (p *lruPolicy) markEvictable(k Key) {
	c := p.chunks.get(k)
	if c == nil {
		return
	}
	p.setEvictable(c)
	p.push(k, c)
	p.maybeCompact()
}

// markNonEvictable is mark_non_evictable (lru.py:231-233): a load pins the chunk; its heap entries go stale.
func (p *lruPolicy) markNonEvictable(k Key) {
	if c := p.chunks.get(k); c != nil && c.evictable {
		c.evictable = false
		p.numEvictable--
	}
}

// inRankOrder lists the cached chunks, least recent first: a trace's view of the CPU tier.
func (p *lruPolicy) inRankOrder() []Key {
	out := make([]Key, 0, len(p.chunks.m))
	for k := range p.chunks.m {
		out = append(out, k)
	}
	// run_offloading.py lists chunks sorted by rank alone, so equal ranks follow the order the
	// chunks entered the cache in (a dict keeps insertion order), not the heap's key order.
	sort.Slice(out, func(i, j int) bool {
		ci, cj := p.chunks.m[out[i]], p.chunks.m[out[j]]
		if ci.rank != cj.rank {
			return ci.rank.less(cj.rank)
		}
		return ci.born < cj.born
	})
	return out
}
