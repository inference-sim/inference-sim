// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/kv_offload/cpu/manager.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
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
// bytes (make_offload_key, vllm/v1/kv_offload/base.py:39-41@3b3ffc97), as a string.
type Key string

func makeKey(hash []byte, group int) Key {
	b := append(append(make([]byte, 0, len(hash)+4), hash...), byte(group>>24), byte(group>>16), byte(group>>8), byte(group))
	return Key(b)
}

// group is get_offload_group_idx (vllm/v1/kv_offload/base.py:49-51@3b3ffc97).
func (k Key) group() int {
	n := len(k)
	return int(k[n-4])<<24 | int(k[n-3])<<16 | int(k[n-2])<<8 | int(k[n-1])
}

// lookup is LookupResult (vllm/v1/kv_offload/base.py:168-174@3b3ffc97) for a CPU tier, which never defers: MISS, HIT or
// HIT_PENDING (a chunk whose store is still in flight).
type lookup int

const (
	miss lookup = iota
	hit
	hitPending
)

// chunk is ChunkStatus (cpu/policies/base.py:25-62@3b3ffc97): ref_cnt is -1 until the chunk's store
// completes, then the number of loads reading it; lease_cnt is the retention leases preferring to
// keep it resident; ever_used is whether a load demanded it. The ready and demand times are not
// kept: the port has no clock, and the time histograms they feed count observations only here.
type chunk struct {
	refCnt   int
	leaseCnt int
	id       int
	everUsed bool
	// The LRU policy's state for the chunk's key, kept here so that one lookup of the key reaches
	// all of it. They are the policy's alone, and exist exactly while the chunk is in its cache.
	rank      rank
	born      int
	evictable bool
	// key is the chunk's key in the cache, hidx its place in the policy's eviction index of class
	// cls (heap.go), one more than its index, 0 when it is not indexed.
	key  Key
	hidx int
	cls  int
}

func (c *chunk) ready() bool { return c.refCnt >= 0 }

// retained is ChunkStatus.retained (policies/base.py:54-57@3b3ffc97): the chunk has an active retention lease.
func (c *chunk) retained() bool { return c.leaseCnt > 0 }

// NumChunks is CPUOffloadingSpec's num_chunks for one copy layout with no per-rank region
// (vllm/v1/kv_offload/cpu/spec.py:181-225@3b3ffc97 with region_copies 1 and SHARED_REGION_PER_RANK
// off): cpu_bytes_to_use over one chunk's bytes, a worker's KV bytes per block times the copies
// times blocks_per_chunk, rounded up to the page size. CPUSizing is the whole rule.
func NumChunks(cpuBytes, workerBytesPerBlock int64, worldSize, blocksPerChunk int, pageSize int64) int {
	perChunk := ChunkBytes(workerBytesPerBlock, worldSize, blocksPerChunk, pageSize)
	if perChunk == 0 {
		return 0
	}
	return int(cpuBytes / perChunk)
}

// ChunkBytes is CPUOffloadingSpec's kv_bytes_per_chunk for the same layout as NumChunks
// (cpu/spec.py:189-224@3b3ffc97): one chunk's bytes over the copies, rounded up to the page size,
// padding included; 0 when a worker holds no KV bytes.
func ChunkBytes(workerBytesPerBlock int64, worldSize, blocksPerChunk int, pageSize int64) int64 {
	if workerBytesPerBlock <= 0 || worldSize <= 0 {
		return 0
	}
	perChunk := workerBytesPerBlock * int64(worldSize) * int64(blocksPerChunk)
	return roundUp(perChunk, pageSize)
}

func roundUp(n, to int64) int64 { return (n + to - 1) / to * to }

// CPUSizingInput is what CPUOffloadingSpec.__init__ sizes the CPU tier from
// (vllm/v1/kv_offload/cpu/spec.py:181-229@3b3ffc97).
type CPUSizingInput struct {
	CPUBytes            int64 // cpu_bytes_to_use
	WorkerBytesPerBlock int64 // config.worker_kv_bytes_per_block
	WorldSize           int   // config.parallel.world_size
	LocalWorldSize      int   // config.parallel.local_world_size (the workers on one host)
	BlocksPerChunk      int
	Alignment           int64 // BLOCK_SIZE_ALIGNMENT
	// Replicated is config.replicated_layout; SharedRegion is the device runtime's
	// capabilities.shared_region (the worker CPU buffer is the shared mmap region: CUDA and XPU, not
	// a CPU-only build). The spec's replicated_layout is both.
	Replicated, SharedRegion bool
}

// CPUSizing is CPUOffloadingSpec's num_chunks, kv_bytes_per_chunk and the bytes per chunk its
// config_info reports (cpu_info's kv_bytes_per_chunk * region_copies)
// (vllm/v1/kv_offload/cpu/spec.py:181-229@3b3ffc97). Replicated workers share one row per host
// (region_copies = world_size // local_world_size) and the budget covers every host; a
// non-replicated layout keeps world_size KV copies (_num_kv_copies, :268-269), and with the
// shared region each rank's slot is page-aligned (SHARED_REGION_PER_RANK, df763962fc #59547).
func CPUSizing(in CPUSizingInput) (numChunks int, bytesPerChunk, infoBytesPerChunk int64) {
	replicated := in.Replicated && in.SharedRegion
	regionCopies := int64(1)
	if in.WorkerBytesPerBlock <= 0 || in.WorldSize <= 0 {
		return 0, 0, 0
	}
	if replicated {
		local := max(in.LocalWorldSize, 1)
		regionCopies = int64(in.WorldSize / local)
	}
	regionBudget := in.CPUBytes / regionCopies
	numCopies := int64(in.WorldSize)
	if replicated {
		numCopies = 1
	}
	kvBytesPerChunk := in.WorkerBytesPerBlock * numCopies * int64(in.BlocksPerChunk)
	pagePerWorker := kvBytesPerChunk / numCopies
	aligned := roundUp(kvBytesPerChunk, in.Alignment)
	if in.SharedRegion && !replicated {
		aligned = int64(in.WorldSize) * roundUp(pagePerWorker, in.Alignment)
	}
	n := int(regionBudget / aligned)
	return n, aligned, aligned * regionCopies
}

// OffloadGroup is one KV cache group as the CPU tier's info reads it (OffloadingGroupConfig,
// vllm/v1/kv_offload/config.py:56-66@3b3ffc97): its tokens a block and, for a sliding-window group,
// the chunks a request keeps (nil for a full-attention group).
type OffloadGroup struct {
	TokensPerBlock int  `json:"tokens_per_block"`
	WindowChunks   *int `json:"window_chunks"`
}

// ConfigInfo is CPUOffloadingManager.config_info's one series (vllm/v1/kv_offload/cpu/common.py:41-80@3b3ffc97
// and cpu/manager.py:660-662@3b3ffc97): the vllm:kv_offload_config_info labels, the tier's chunks,
// blocks a chunk, bytes, and the tokens it holds for requests of maxModelLen tokens ("None" when
// maxModelLen is not known). A tiering manager adds its tier label, which core/connector/tiering
// answers.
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

// policy is the manager's view of a CachePolicy (cpu/policies/base.py:65-167@3b3ffc97): the subset
// of its methods the CPUOffloadingManager calls, plus the two chunk-lifecycle helpers the Go
// manager keeps on the policy (markReady, epoch) and the human-facing dump (inRankOrder).
// LRUCachePolicy (cpu.go) and ARCCachePolicy (arc.go) both satisfy it, selected by eviction_policy.
// The manager tracks numEvictable itself for either policy; markEvictable/markNonEvictable maintain
// the LRU index and are no-ops for ARC, which reads chunk.ref_cnt at eviction time instead.
type policy interface {
	get(k Key) *chunk
	insert(k Key, c *chunk, a *reqAccess)
	remove(k Key)
	onStoreMiss(keys []Key, a *reqAccess)
	onRequestAccess(keys []Key, a *reqAccess)
	onRequestFinished(groups [][]Key, insertionOnly, reused map[Key]bool, a *reqAccess)
	evict(n int, protected map[Key]bool) []eviction
	clear()
	markEvictable(k Key)
	markNonEvictable(k Key)
	onRetentionChanged(k Key, retained bool)
	// markReady marks a chunk's store complete (ChunkStatus.ref_cnt -1 -> 0).
	markReady(c *chunk)
	// epoch advances on every change to which keys the policy holds or whether a chunk is ready,
	// so a lookup answer computed at one epoch holds while the epoch is unchanged (lookupMemo).
	epoch() uint64
	// inRankOrder lists the cached chunks for the connector's CPU() dump, least recent first.
	inRankOrder() []Key
}

// cpuManager is CPUOffloadingManager (vllm/v1/kv_offload/cpu/manager.py:63-712@3b3ffc97) with the
// LRU cache policy (cpu/policies/lru.py:137-319@3b3ffc97), store_threshold below 2 (no admission filter)
// and no events. Each method named after an OffloadingManager method (vllm/v1/kv_offload/base.py)
// is that method, and fid5_test.go replays vLLM's recorded and directly driven calls at the
// interface against them.
//
// Retention leases (RetentionLeases, cpu/retention.py, 94aad7755b #70151) are granted only by a
// request's cpu.retain KV hints (ReqContext.kv_hints), which no BLIS request carries: no chunk ever
// holds a lease, so the lease hooks (on_new_request, on_key_inserted, on_chunk_evicted,
// on_request_finished, sweep_expired) change nothing and the retained gauge is 0. The policy keeps
// both retention classes (policies/lru.py:156-319@3b3ffc97) for the lease count a chunk would carry.
type cpuManager struct {
	numChunks, numAllocated int
	freeList                []int
	numEvictable            int
	// pol is the active cache policy (LRU or ARC), driven through the policy interface; every
	// manager method calls it. lru is the same object when the policy is LRU, and nil for ARC,
	// kept so the LRU-specific tests and benchmarks can reach the concrete policy.
	pol policy
	lru *lruPolicy
	// writePending counts chunks whose store is in flight (_num_write_pending_chunks), and
	// allocations each prepare_store's chunk count since the last get_stats
	// (allocation_sizes_in_current_batch).
	writePending int
	allocations  []int
	// accesses are the unfinished requests' cache accesses by req_id (_request_accesses,
	// cpu/manager.py:108-112@3b3ffc97), dropped when the request finishes or the cache is reset.
	accesses map[string]*cacheAccess
	// chunkStats are the chunk metrics since the last get_stats (_chunk_stats).
	chunkStats chunkStats
	// deferred are the chunks of failed promotion writes whose release a tier defers
	// (CPUPrimaryTierOffloadingManager._deferred_release_chunk_ids, tiering/manager.py:310-312@3b3ffc97).
	deferred map[int]bool
	// events, when non-nil, collects the CPU tier's KV cache events (OffloadingEvent,
	// cpu/manager.py:480-488, 559-568@3b3ffc97) until takeEvents: a BlockRemoved (medium CPU) on each
	// eviction and a BlockStored (medium CPU) on each store that completes. nil until enableEvents,
	// which the engine calls when the global enable_kv_cache_events is on, so a run that publishes
	// none records none and stays byte-identical (INV-6). Gated by one manager-level flag, as vLLM's
	// is (self.events): the CPU tier has no per-tier switch.
	events *[]Event
}

// enableEvents starts recording the CPU tier's KV cache events (the manager's enable_events, set
// from the global enable_kv_cache_events). Idempotent, and keeps any events not yet taken.
func (m *cpuManager) enableEvents() {
	if m.events == nil {
		m.events = &[]Event{}
	}
}

// recordStored queues a BlockStored for the keys a store just made ready; a no-op when events are
// off or no key became ready.
func (m *cpuManager) recordStored(keys []Key) {
	if m.events != nil && len(keys) > 0 {
		*m.events = append(*m.events, Event{Keys: append([]Key(nil), keys...), Medium: MediumCPU})
	}
}

// recordRemoved queues a BlockRemoved for the keys an eviction just freed; a no-op when events are
// off or nothing was evicted.
func (m *cpuManager) recordRemoved(keys []Key) {
	if m.events != nil && len(keys) > 0 {
		*m.events = append(*m.events, Event{Keys: append([]Key(nil), keys...), Medium: MediumCPU, Removed: true})
	}
}

// takeEvents drains the CPU tier's events since the last call (take_events); nil when events are off.
func (m *cpuManager) takeEvents() []Event {
	if m.events == nil {
		return nil
	}
	out := *m.events
	*m.events = nil
	return out
}

// chunkStats are the CPU chunk eviction and demand metrics (cpu/manager.py:219-226, 446-470@3b3ffc97,
// e69335c6a7 #68178): capacity evictions by ever_used, and the observation counts of the chunk
// lifetime, idle-before-evict and time-to-first-demand histograms (their values are monotonic-clock
// seconds, which the port does not keep).
type chunkStats struct {
	evictionsUsed, evictionsUnused     int
	lifetime, idleBeforeEvict, toFirst int
}

func newCPUManager(numChunks int) *cpuManager {
	lru := newLRU()
	return &cpuManager{numChunks: numChunks, pol: lru, lru: lru, accesses: map[string]*cacheAccess{}, deferred: map[int]bool{}}
}

// newCPUManagerPolicy builds a CPU manager with the named eviction policy (cpu/spec.py:238@3b3ffc97):
// "" (vLLM's default) or "lru" (cpu.go), or "arc" (arc.go). The build layer (core/build/offload.go)
// and the connector's Check refuse anything else before reaching here, so an unknown non-empty name
// is a wiring bug and is refused rather than silently degraded to LRU (R1).
func newCPUManagerPolicy(numChunks int, evictionPolicy string) (*cpuManager, error) {
	switch evictionPolicy {
	case "", "lru":
		return newCPUManager(numChunks), nil
	case "arc":
		return &cpuManager{numChunks: numChunks, pol: newARC(numChunks), accesses: map[string]*cacheAccess{}, deferred: map[int]bool{}}, nil
	default:
		return nil, fmt.Errorf("offloading: unknown eviction policy %q (want lru or arc)", evictionPolicy)
	}
}

// reqAccess is ReqContext (vllm/v1/kv_offload/base.py@3b3ffc97) as the manager and the policy read
// it: the request's id and its keys' token end positions (get_offload_key_position). Per-request
// manager and policy state is kept by req_id in the manager and the policy (2b43e59e83 #70021).
type reqAccess struct {
	id        string
	positions map[Key]int
}

// positionOf is ReqContext.get_offload_key_position.
func (a *reqAccess) positionOf(k Key) (int, bool) {
	if a == nil {
		return 0, false
	}
	p, ok := a.positions[k]
	return p, ok
}

func newReqAccess(id string) *reqAccess {
	return &reqAccess{id: id, positions: map[Key]int{}}
}

// cacheAccess is _RequestCacheAccess (cpu/manager.py:48-60@3b3ffc97): the keys a request observed, grouped by
// KV cache group in observation order, the keys it inserted and the ready ones it reused, and the
// keys it already reported to on_store_miss.
type cacheAccess struct {
	groups      map[int][]Key
	seen        map[Key]bool
	inserted    map[Key]bool
	reused      map[Key]bool
	storeMisses map[Key]bool
}

func newCacheAccess() *cacheAccess {
	return &cacheAccess{groups: map[int][]Key{}, seen: map[Key]bool{}, inserted: map[Key]bool{},
		reused: map[Key]bool{}, storeMisses: map[Key]bool{}}
}

// access is _get_request_cache_access (cpu/manager.py:180-192@3b3ffc97): a request with none, including one
// that finished (vLLM logs it), starts afresh.
func (m *cpuManager) access(a *reqAccess) *cacheAccess {
	st := m.accesses[a.id]
	if st == nil {
		st = newCacheAccess()
		m.accesses[a.id] = st
	}
	return st
}

// onNewRequest is on_new_request (cpu/manager.py:252-257@3b3ffc97): the request's access state, offloaded at
// chunk level (RequestOffloadingContext's default).
func (m *cpuManager) onNewRequest(a *reqAccess) string {
	m.access(a)
	return "CHUNK_LEVEL"
}

// commitHits is commit_hits (cpu/manager.py:268-278@3b3ffc97, cc5f57ab40 #70759): every key is committable while
// present, even pending; the hits are the host's. ok is false (None) when keys is empty or a key
// misses.
func (m *cpuManager) commitHits(keys []Key) (source string, ok bool) {
	if len(keys) == 0 {
		return "", false
	}
	for _, k := range keys {
		if m.lookup(k) == miss {
			return "", false
		}
	}
	return "HOST", true
}

// resetCache is reset_cache (cpu/manager.py:613-629@3b3ffc97).
func (m *cpuManager) resetCache() {
	m.pol.clear()
	clear(m.accesses)
	m.numEvictable, m.writePending = 0, 0
	m.freeList = m.freeList[:0]
	m.numAllocated = 0
}

// cpuStats are get_stats's CPU gauges, allocation sizes and chunk metrics (cpu/manager.py:664-712@3b3ffc97),
// after which the allocation sizes and chunk metrics start again.
type cpuStats struct {
	usage, write, read, retained, resident float64
	allocations                            []int
	chunks                                 chunkStats
}

func (m *cpuManager) stats() cpuStats {
	var st cpuStats
	used := m.numAllocated - len(m.freeList) - m.numEvictable
	resident := m.numAllocated - len(m.freeList)
	if m.numChunks > 0 {
		st.usage = float64(used) / float64(m.numChunks)
		st.write = float64(m.writePending) / float64(m.numChunks)
		st.resident = float64(resident) / float64(m.numChunks)
		// No chunk holds a lease (cpuManager), so the retained share is 0.
	}
	st.read = max(st.usage-st.write, 0)
	st.allocations, m.allocations = m.allocations, nil
	st.chunks, m.chunkStats = m.chunkStats, chunkStats{}
	return st
}

func (m *cpuManager) numFree() int { return len(m.freeList) + m.numChunks - m.numAllocated }

// numAvailable is get_num_available_chunks (cpu/manager.py:240-242@3b3ffc97): free plus idle cached chunks.
func (m *cpuManager) numAvailable() int { return m.numFree() + m.numEvictable }

// allocate is _allocate_chunks (cpu/manager.py:125-139@3b3ffc97): fresh chunks first, then reused ones off the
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

// record is _record_request_cache_access (cpu/manager.py:194-217@3b3ffc97): the keys the request observes for
// the first time are reported to the policy (on_request_access) in the keys' order; reused keys are
// recorded unless this request inserted them.
func (m *cpuManager) record(keys []Key, a *reqAccess, reused []Key) {
	st := m.access(a)
	var fresh []Key
	for _, k := range keys {
		if st.seen[k] {
			continue
		}
		st.groups[k.group()] = append(st.groups[k.group()], k)
		st.seen[k] = true
		fresh = append(fresh, k)
	}
	if len(fresh) > 0 {
		m.pol.onRequestAccess(fresh, a)
	}
	for _, k := range reused {
		if !st.inserted[k] {
			st.reused[k] = true
		}
	}
}

// markDemand is _mark_demand (cpu/manager.py:219-226@3b3ffc97): a chunk's first demand is observed.
func (m *cpuManager) markDemand(c *chunk) {
	if !c.everUsed {
		c.everUsed = true
		m.chunkStats.toFirst++
	}
}

// onDemand is on_demand (cpu/manager.py:228-237@3b3ffc97): a consumer demanded the keys; keys no longer cached
// or not ready are skipped. The demand time is taken as no earlier than the chunk's readiness.
func (m *cpuManager) onDemand(keys []Key) {
	for _, k := range keys {
		if c := m.pol.get(k); c != nil && c.ready() {
			m.markDemand(c)
		}
	}
}

// lookup is lookup (cpu/manager.py:260-266@3b3ffc97).
func (m *cpuManager) lookup(k Key) lookup {
	c := m.pol.get(k)
	switch {
	case c == nil:
		return miss
	case !c.ready():
		return hitPending
	}
	return hit
}

// prepareLoad is prepare_load (cpu/manager.py:280-309@3b3ffc97): it pins each chunk and returns their ids.
// recordAccess false is prepare_read's _prepare_load (tiering's primary tier), which marks no demand
// and records no access.
func (m *cpuManager) prepareLoad(keys []Key, a *reqAccess, recordAccess bool) []int {
	ids := make([]int, len(keys))
	for i, k := range keys {
		c := m.pol.get(k)
		if c == nil || !c.ready() {
			panic(fmt.Sprintf("offloading: chunk %x is not ready for reading", []byte(k)))
		}
		if recordAccess {
			m.markDemand(c)
		}
		if c.refCnt == 0 {
			m.pol.markNonEvictable(k)
			m.numEvictable--
		}
		c.refCnt++
		ids[i] = c.id
	}
	if recordAccess {
		m.record(keys, a, keys)
	}
	return ids
}

// completeLoad is complete_load (cpu/manager.py:311-321@3b3ffc97).
func (m *cpuManager) completeLoad(keys []Key) {
	for _, k := range keys {
		c := m.pol.get(k)
		c.refCnt--
		if c.refCnt == 0 {
			m.numEvictable++
			m.pol.markEvictable(k)
		}
	}
}

// storeOutput is PrepareStoreOutput (vllm/v1/kv_offload/base.py@3b3ffc97): the keys stored, their
// chunk ids, the keys evicted for room, and the keys to offer again later (keys_to_retry).
type storeOutput struct {
	stored   []Key
	chunkIDs []int
	evicted  []Key
	retry    []Key
}

// unpositioned orders a key with no token position after every positioned one (math.inf).
const unpositioned = int(^uint(0) >> 1)

// prepareStore is prepare_store (cpu/manager.py:323-508@3b3ffc97) without a store threshold: the keys not yet in
// the cache are stored, evicting LRU chunks for room. With allowPartial (prepare_store's own
// call, e72fc9ae50 #66719) an offer larger than the room stores its lowest positions and returns,
// for each group cut short, the group's keys from the first that does not fit as keys_to_retry. ok
// is false (None) when eviction fails.
func (m *cpuManager) prepareStore(keys []Key, a *reqAccess, allowPartial bool) (out storeOutput, ok bool) {
	st := m.access(a)
	var toStore, readyExisting []Key
	evictableExisting := 0
	for _, k := range keys {
		c := m.pol.get(k)
		if c == nil {
			toStore = append(toStore, k)
			continue
		}
		if c.ready() {
			readyExisting = append(readyExisting, k)
		}
		if c.refCnt == 0 {
			evictableExisting++
		}
	}
	// on_store_miss, once per request and key, before insert removes any ghost entry
	// (cpu/manager.py:373-381@3b3ffc97): the keys not yet stored for this request go to the policy
	// in offer order. The LRU policy ignores them; ARC adapts its T1 target on a B1/B2 ghost hit.
	var newStoreMisses []Key
	for _, k := range toStore {
		if !st.storeMisses[k] {
			newStoreMisses = append(newStoreMisses, k)
		}
	}
	if len(newStoreMisses) > 0 {
		m.pol.onStoreMiss(newStoreMisses, a)
		for _, k := range newStoreMisses {
			st.storeMisses[k] = true
		}
	}
	recorded := make(map[Key]bool, len(toStore)+len(readyExisting))
	for _, k := range toStore {
		recorded[k] = true
	}
	for _, k := range readyExisting {
		recorded[k] = true
	}
	var rec []Key
	for _, k := range keys {
		if recorded[k] {
			rec = append(rec, k)
		}
	}
	m.record(rec, a, readyExisting)
	if len(toStore) == 0 {
		return storeOutput{}, true
	}
	if allowPartial {
		// Offered chunks are not evicted, so they are not room for the offer.
		storable := m.numFree() + m.numEvictable - evictableExisting
		if len(toStore) > storable {
			type order struct{ pos, idx int }
			ord := make(map[Key]order, len(keys))
			for i, k := range keys {
				p, okp := a.positionOf(k)
				if !okp {
					p = unpositioned
				}
				if _, seen := ord[k]; !seen {
					ord[k] = order{p, i}
				}
			}
			// The last occurrence's index wins in a dict comprehension.
			for i, k := range keys {
				o := ord[k]
				o.idx = i
				ord[k] = o
			}
			less := func(x, y order) bool { return x.pos < y.pos || (x.pos == y.pos && x.idx < y.idx) }
			byPos := append([]Key(nil), toStore...)
			sort.SliceStable(byPos, func(i, j int) bool { return less(ord[byPos[i]], ord[byPos[j]]) })
			cuts := map[int]order{}
			for _, k := range byPos[max(storable, 0):] {
				if _, done := cuts[k.group()]; !done {
					cuts[k.group()] = ord[k]
				}
			}
			retried := map[Key]bool{}
			for _, k := range keys {
				if cut, has := cuts[k.group()]; has && !less(ord[k], cut) {
					out.retry = append(out.retry, k)
					retried[k] = true
				}
			}
			kept := toStore[:0:0]
			for _, k := range toStore {
				if !retried[k] {
					kept = append(kept, k)
				}
			}
			toStore = kept
			if len(toStore) == 0 {
				return out, true
			}
		}
	}
	m.allocations = append(m.allocations, len(toStore))
	if need := len(toStore) - m.numFree(); need > 0 {
		if need > m.numEvictable {
			return storeOutput{}, false
		}
		protected := make(map[Key]bool, len(keys))
		for _, k := range keys {
			protected[k] = true
		}
		ev := m.pol.evict(need, protected)
		if ev == nil {
			return storeOutput{}, false
		}
		m.numEvictable -= len(ev)
		for _, e := range ev {
			m.chunkStats.lifetime++
			if e.chunk.everUsed {
				m.chunkStats.idleBeforeEvict++
				m.chunkStats.evictionsUsed++
			} else {
				m.chunkStats.evictionsUnused++
			}
			m.freeList = append(m.freeList, e.chunk.id)
			out.evicted = append(out.evicted, e.key)
		}
		// vLLM queues one BlockRemoved for the keys evicted to make room (cpu/manager.py:480-488@3b3ffc97).
		m.recordRemoved(out.evicted)
	}
	chunks := m.allocate(len(toStore))
	out.chunkIDs = make([]int, len(chunks))
	for i, k := range toStore {
		m.pol.insert(k, chunks[i], a)
		out.chunkIDs[i] = chunks[i].id
		st.inserted[k] = true
	}
	m.writePending += len(toStore)
	out.stored = toStore
	return out, true
}

// completeStore is complete_store (cpu/manager.py:510-569@3b3ffc97): a stored chunk becomes readable, and a
// failed store's chunk is dropped and its slot freed.
func (m *cpuManager) completeStore(keys []Key, success bool) {
	var stored []Key
	for _, k := range keys {
		c := m.pol.get(k)
		if c == nil || c.ready() {
			continue
		}
		m.writePending--
		if success {
			m.pol.markReady(c)
			m.numEvictable++
			m.pol.markEvictable(k)
			stored = append(stored, k)
		} else {
			m.pol.remove(k)
			m.freeList = append(m.freeList, c.id)
		}
	}
	// vLLM queues one BlockStored for the keys a successful store made ready (cpu/manager.py:559-568@3b3ffc97).
	// A failed store records nothing: success is false only for a tiering promotion write the manager
	// could not place (tiering/manager.go), never for the engine's own CPU offload, which does not
	// model a failed transfer (offload.go). vLLM's metadata-only removed event on failure would undo a
	// key that never became ready, so it was never announced to the router either.
	m.recordStored(stored)
}

// transfer is one TransferResult of a StepEndContext (vllm/v1/kv_offload/base.py@3b3ffc97): a
// completed load (store false) or store of the request's keys, and whether it succeeded.
type transfer struct {
	keys    []Key
	store   bool
	success bool
}

// onStepEnd is on_step_end (cpu/manager.py:631-642@3b3ffc97, 2bb7eba339 #70192): each completed transfer is
// complete_load or complete_store in order, then the step's stats. A CPU tier publishes no events
// here and has no pending work.
func (m *cpuManager) onStepEnd(ts []transfer) cpuStats {
	for _, t := range ts {
		if t.store {
			m.completeStore(t.keys, t.success)
		} else {
			m.completeLoad(t.keys)
		}
	}
	return m.stats()
}

// requestFinished is on_request_finished (cpu/manager.py:571-607@3b3ffc97): the request's access state is
// dropped and its keys, each group's in position order when every key has one, go to the policy.
func (m *cpuManager) requestFinished(a *reqAccess) {
	st := m.accesses[a.id]
	delete(m.accesses, a.id)
	if st == nil {
		return
	}
	gs := make([]int, 0, len(st.groups))
	for g := range st.groups {
		gs = append(gs, g)
	}
	sort.Ints(gs)
	groups := make([][]Key, 0, len(gs))
	for _, g := range gs {
		ks := append([]Key(nil), st.groups[g]...)
		sortByPosition(ks, a.positions)
		groups = append(groups, ks)
	}
	// on_request_finished takes the keys this request only created (inserted_keys - reused_keys)
	// apart from the ready ones it reused (cpu/manager.py:600-605@3b3ffc97), which ARC needs to
	// tell a store from a frequency hit; the LRU policy ignores both sets. record() already keeps
	// reused disjoint from inserted, so insertionOnly equals inserted, but it is computed as the
	// difference for faithfulness.
	insertionOnly := make(map[Key]bool, len(st.inserted))
	for k := range st.inserted {
		if !st.reused[k] {
			insertionOnly[k] = true
		}
	}
	m.pol.onRequestFinished(groups, insertionOnly, st.reused, a)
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

// rank is an LRU recency rank (policies/lru.py:18-19@3b3ffc97, _Rank and _IndexEntry@3b3ffc97): a request's keys share its
// provisional rank, ordered by minus their token position so its tails precede its heads; every
// other rank is (n, 0). Ranks order lexicographically.
type rank struct{ major, minor int }

func (r rank) less(o rank) bool {
	return r.major < o.major || (r.major == o.major && r.minor < o.minor)
}

// Retention classes of the eviction index (LRUCachePolicy._indexes, policies/lru.py:162@3b3ffc97).
const (
	unretained = 0
	retainedCl = 1
)

// lruPolicy is LRUCachePolicy (vllm/v1/kv_offload/cpu/policies/lru.py:137-319@3b3ffc97): every
// chunk has a recency rank, assigned on insert and on a request's access; eviction takes the
// evictable unretained chunks of lowest (rank, key) first, then the retained ones (f202e4b04b
// #70026). An active request's keys share one provisional rank across store batches, kept by
// req_id until the request finishes, so a running request's prefix is not evicted between its
// batches; finalization commits its recency. vLLM indexes each evictable chunk exactly once under
// its retention class (_EvictionIndex, b365572548 #69540); this port keeps the same order with each
// evictable chunk in an indexed heap of its class exactly once, moved in place when its rank changes
// (heap.go).
type lruPolicy struct {
	// chunks holds each cached chunk with its rank, its evictability and the order it entered the
	// cache in (Python's dict order of LRUCachePolicy.chunks, which a trace's listing of equal
	// ranks follows; the eviction order breaks ties by key bytes).
	chunks chunkSet
	heaps  [2]entryHeap
	// numEvictable is the number of chunks whose evictable flag is set.
	numEvictable int
	nextBorn     int
	next         int
	// requestRanks is _request_ranks: each unfinished request's provisional rank by req_id.
	requestRanks map[string]int
}

// chunkSet is the policy's chunks (LRUCachePolicy.chunks). Every change to which keys it holds,
// or to whether a chunk's store has completed, is made by its methods, and each advances epoch:
// a lookup answer computed at one epoch holds while the epoch is unchanged (lookupMemo).
type chunkSet struct {
	m     map[Key]*chunk
	epoch uint64
}

func (s *chunkSet) get(k Key) *chunk { return s.m[k] }

func (s *chunkSet) put(k Key, c *chunk) {
	c.key = k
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

func newLRU() *lruPolicy {
	return &lruPolicy{chunks: chunkSet{m: map[Key]*chunk{}}, requestRanks: map[string]int{}}
}

// get is get (policies/lru.py:204-205@3b3ffc97).
func (p *lruPolicy) get(k Key) *chunk { return p.chunks.get(k) }

// onStoreMiss is the base policy's no-op (policies/base.py:92-100@3b3ffc97): the LRU policy does
// not learn from store misses. ARC overrides it.
func (p *lruPolicy) onStoreMiss(keys []Key, a *reqAccess) {}

// markReady marks a chunk's store complete (chunkSet.stored): it becomes readable.
func (p *lruPolicy) markReady(c *chunk) { p.chunks.stored(c) }

// epoch is the policy's change counter (chunkSet.epoch), for the connector's lookupMemo.
func (p *lruPolicy) epoch() uint64 { return p.chunks.epoch }

// unindex is _unindex (policies/lru.py:174-177@3b3ffc97): the chunk leaves its class's index.
func (p *lruPolicy) unindex(c *chunk) {
	if c.hidx != 0 {
		p.heaps[c.cls].remove(c)
	}
}

// heapLen is the evictable chunks indexed in both classes.
func (p *lruPolicy) heapLen() int { return p.heaps[0].Len() + p.heaps[1].Len() }

// remove is remove (policies/lru.py:222-225@3b3ffc97), after a failed store.
func (p *lruPolicy) remove(k Key) {
	if c := p.chunks.get(k); c != nil {
		if c.evictable {
			p.numEvictable--
			c.evictable = false
		}
		p.unindex(c)
	}
	p.chunks.del(k)
}

// clear is clear (policies/lru.py:263-270@3b3ffc97).
func (p *lruPolicy) clear() {
	p.chunks.reset()
	p.numEvictable, p.next = 0, 0
	p.heaps[0].reset()
	p.heaps[1].reset()
	clear(p.requestRanks)
}

// requestRank is _get_request_rank (policies/lru.py:167-172@3b3ffc97): the request's provisional rank, taken on its
// first access and kept until it finishes. A nil request (a test's insert with no context) takes
// the next rank.
func (p *lruPolicy) requestRank(a *reqAccess) int {
	if a == nil {
		p.next++
		return p.next
	}
	r, ok := p.requestRanks[a.id]
	if !ok {
		p.next++
		r = p.next
		p.requestRanks[a.id] = r
	}
	return r
}

// onRequestAccess is on_request_access (policies/lru.py:227-249@3b3ffc97): each key with a token position that is
// cached takes the request's shared rank at minus that position, unless it already ranks at or
// above it.
func (p *lruPolicy) onRequestAccess(keys []Key, a *reqAccess) {
	if a == nil {
		return
	}
	rr := p.requestRank(a)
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
		if c.hidx != 0 {
			p.heaps[c.cls].fix(c)
		}
	}
}

// onRequestFinished is on_request_finished (policies/lru.py:250-260@3b3ffc97): the request's provisional rank is
// dropped and its keys in head-to-tail order across groups (order_request_keys,
// cpu/policies/base.py:10-22@3b3ffc97) become most recent, the head last. The LRU policy ignores
// insertionOnly and reused (policies/lru.py:258, `del insertion_only_keys, reused_keys`); they are
// in the interface for ARC.
func (p *lruPolicy) onRequestFinished(groups [][]Key, insertionOnly, reused map[Key]bool, a *reqAccess) {
	_, _ = insertionOnly, reused
	if a != nil {
		delete(p.requestRanks, a.id)
	}
	var keys []Key
	for _, g := range groups {
		keys = append(keys, g...)
	}
	if a != nil {
		sortByPosition(keys, a.positions)
	}
	rev := make([]Key, len(keys))
	for i, k := range keys {
		rev[len(keys)-1-i] = k
	}
	p.updateRecency(rev)
}

// insert is insert (policies/lru.py:208-220@3b3ffc97): a key the request positions takes the request's shared
// rank at minus its position; any other the next rank.
func (p *lruPolicy) insert(k Key, c *chunk, a *reqAccess) {
	// A key already cached keeps its evictable flag, as the policy's flag was the key's, not the chunk's.
	if old := p.chunks.get(k); old != nil && old != c {
		c.evictable = old.evictable
		if old.evictable {
			p.numEvictable--
		}
		p.unindex(old)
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
		p.push(c)
	}
}

// setEvictable sets the chunk's evictable flag, keeping the count.
func (p *lruPolicy) setEvictable(c *chunk) {
	if !c.evictable {
		c.evictable = true
		p.numEvictable++
	}
}

// updateRecency is _update_recency (policies/lru.py:186-198@3b3ffc97): each present key, in order, gets the next
// rank. A chunk in the index is moved to its new place at once; when most of the index is touched
// it is rebuilt in one pass instead, which orders the same chunks the same way.
func (p *lruPolicy) updateRecency(keys []Key) {
	bulk := len(keys) >= max(64, p.heapLen()/4)
	for _, k := range keys {
		if c := p.chunks.get(k); c != nil {
			p.next++
			c.rank = rank{p.next, 0}
			if c.hidx != 0 && !bulk {
				p.heaps[c.cls].fix(c)
			}
		}
	}
	if bulk {
		p.heaps[0].init()
		p.heaps[1].init()
	}
}

// push is _push_evictable (policies/lru.py:179-184@3b3ffc97): the chunk is indexed at its current rank under its
// current retention class.
func (p *lruPolicy) push(c *chunk) {
	cls := unretained
	if c.retained() {
		cls = retainedCl
	}
	if c.hidx != 0 {
		if c.cls == cls {
			p.heaps[cls].fix(c)
			return
		}
		p.heaps[c.cls].remove(c)
	}
	c.cls = cls
	p.heaps[cls].push(c)
}

// eviction is one evicted chunk with its key.
type eviction struct {
	key   Key
	chunk *chunk
}

// evict is evict (policies/lru.py:273-298@3b3ffc97): the n evictable, unprotected chunks, unretained before retained
// and within a class of lowest (rank, key), least recent first, or nil (and nothing changed) if
// there are fewer. Protected chunks met on the way are put back.
func (p *lruPolicy) evict(n int, protected map[Key]bool) []eviction {
	if n <= 0 {
		return []eviction{}
	}
	var selected, deferred []*chunk
	for cls := range p.heaps {
		h := &p.heaps[cls]
		for h.Len() > 0 && len(selected) < n {
			c := h.pop()
			if protected[c.key] {
				deferred = append(deferred, c)
				continue
			}
			selected = append(selected, c)
		}
	}
	for _, c := range deferred {
		p.heaps[c.cls].push(c)
	}
	if len(selected) < n {
		for _, c := range selected {
			p.heaps[c.cls].push(c)
		}
		return nil
	}
	out := make([]eviction, n)
	for i, c := range selected {
		out[i] = eviction{c.key, c}
		c.evictable = false
		p.numEvictable--
		p.chunks.del(c.key)
	}
	return out
}

// onRetentionChanged is on_retention_changed (policies/lru.py:300-307@3b3ffc97): an evictable chunk moves to the
// index of its new retention class.
func (p *lruPolicy) onRetentionChanged(k Key, retained bool) {
	c := p.chunks.get(k)
	if c == nil || c.hidx == 0 {
		return
	}
	cls := unretained
	if retained {
		cls = retainedCl
	}
	if c.cls == cls {
		return
	}
	p.heaps[c.cls].remove(c)
	c.cls = cls
	p.heaps[cls].push(c)
}

// markEvictable is mark_evictable (policies/lru.py:309-314@3b3ffc97): a chunk whose store or last load completed.
func (p *lruPolicy) markEvictable(k Key) {
	c := p.chunks.get(k)
	if c == nil {
		return
	}
	p.setEvictable(c)
	p.push(c)
}

// markNonEvictable is mark_non_evictable (policies/lru.py:316-319@3b3ffc97): a load pins the chunk, which leaves the
// index.
func (p *lruPolicy) markNonEvictable(k Key) {
	if c := p.chunks.get(k); c != nil && c.evictable {
		c.evictable = false
		p.numEvictable--
		p.unindex(c)
	}
}

// inRankOrder lists the cached chunks, least recent first: a trace's view of the CPU tier.
func (p *lruPolicy) inRankOrder() []Key {
	out := make([]Key, 0, len(p.chunks.m))
	for k := range p.chunks.m {
		out = append(out, k)
	}
	// run_offloading.py lists chunks sorted by rank alone, so equal ranks follow the order the
	// chunks entered the cache in (a dict keeps insertion order), not the index's key order.
	sort.Slice(out, func(i, j int) bool {
		ci, cj := p.chunks.m[out[i]], p.chunks.m[out[j]]
		if ci.rank != cj.rank {
			return ci.rank.less(cj.rank)
		}
		return ci.born < cj.born
	})
	return out
}
