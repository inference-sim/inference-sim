// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/kv_offload/cpu/policies/arc.py (ARCCachePolicy) at vLLM
// v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408), and cpu/policies/base.py
// (CachePolicy, ChunkStatus, order_request_keys). Issue #2481.

package offloading

// ARC (Adaptive Replacement Cache) is vLLM's second in-tree CPU cache policy, selected by the
// OffloadingConnector's eviction_policy=arc (cpu/spec.py:238@3b3ffc97). It sits beside the LRU
// policy (cpu.go) behind the policy interface the cpuManager drives. Like vLLM's, it keeps four
// insertion-ordered lists:
//
//	T1  recent cache: chunks seen once (OrderedDict[Key]*chunk)
//	T2  frequent cache: chunks reused by a finished request (OrderedDict[Key]*chunk)
//	B1  ghost list of chunks recently evicted from T1 (OrderedDict[Key], presence only)
//	B2  ghost list of chunks recently evicted from T2
//
// and an adaptive float target for the T1 partition (target_t1_size). A B1 hit grows the target
// (recency matters more), a B2 hit shrinks it (frequency matters more). Reuse promotes T1->T2 only
// at request finish; a store is never a frequency hit. Eviction takes from T1 when its size is at
// or above the target, else from T2, giving the evicted chunk to the matching ghost list; a running
// request gives up its chunks tail first so a store batch never leaves a resident tail behind an
// evicted head. ARC does not override mark_evictable/mark_non_evictable/on_retention_changed: unlike
// LRU it keeps no separate evictable index, so evict() reads chunk.ref_cnt at eviction time. The
// manager still tracks numEvictable itself, as it does for LRU.
//
// Determinism (INV-6): every structure here is insertion-ordered (omap, ownerMap) or a sorted slice
// (runningT1Keys.entries); the only maps are membership/lookup indexes whose ranging never reaches
// output. Byte comparison of a Key matches Python's bytes comparison of an OffloadKey.

// omapNode is one entry of an omap, a node of its insertion-ordered doubly linked list.
type omapNode struct {
	key        Key
	c          *chunk // the chunk for T1/T2; nil for a ghost list (B1/B2), presence only
	prev, next *omapNode
}

// omap is an OrderedDict[Key]*chunk: a map for O(1) membership and a doubly linked list for
// insertion order, move-to-end, pop-front and ordered iteration, mirroring collections.OrderedDict
// as arc.py uses it (its t1/t2/b1/b2). The zero value is unusable; build with newOmap.
type omap struct {
	nodes      map[Key]*omapNode
	head, tail *omapNode
}

func newOmap() *omap { return &omap{nodes: map[Key]*omapNode{}} }

func (o *omap) len() int       { return len(o.nodes) }
func (o *omap) has(k Key) bool { _, ok := o.nodes[k]; return ok }
func (o *omap) get(k Key) *chunk {
	if n, ok := o.nodes[k]; ok {
		return n.c
	}
	return nil
}

// set is OrderedDict.__setitem__: a new key appends at the tail (most recent); an existing key
// updates its value and keeps its place.
func (o *omap) set(k Key, c *chunk) {
	if n, ok := o.nodes[k]; ok {
		n.c = c
		return
	}
	n := &omapNode{key: k, c: c, prev: o.tail}
	if o.tail != nil {
		o.tail.next = n
	} else {
		o.head = n
	}
	o.tail = n
	o.nodes[k] = n
}

func (o *omap) unlink(n *omapNode) {
	if n.prev != nil {
		n.prev.next = n.next
	} else {
		o.head = n.next
	}
	if n.next != nil {
		n.next.prev = n.prev
	} else {
		o.tail = n.prev
	}
	n.prev, n.next = nil, nil
}

// del is OrderedDict.pop(k, None): removes the key if present.
func (o *omap) del(k Key) {
	if n, ok := o.nodes[k]; ok {
		o.unlink(n)
		delete(o.nodes, k)
	}
}

// pop removes the key and returns its chunk; (nil, false) when absent.
func (o *omap) pop(k Key) (*chunk, bool) {
	n, ok := o.nodes[k]
	if !ok {
		return nil, false
	}
	o.unlink(n)
	delete(o.nodes, k)
	return n.c, true
}

// moveToEnd is OrderedDict.move_to_end(k): makes the key most recent.
func (o *omap) moveToEnd(k Key) {
	n, ok := o.nodes[k]
	if !ok || n == o.tail {
		return
	}
	o.unlink(n)
	n.prev = o.tail
	if o.tail != nil {
		o.tail.next = n
	} else {
		o.head = n
	}
	o.tail = n
	o.nodes[k] = n
}

// popFront is OrderedDict.popitem(last=False): drops the oldest (front) entry.
func (o *omap) popFront() {
	if o.head == nil {
		return
	}
	n := o.head
	o.unlink(n)
	delete(o.nodes, n.key)
}

func (o *omap) clear() {
	o.nodes = map[Key]*omapNode{}
	o.head, o.tail = nil, nil
}

// keys is an ordered snapshot of the keys, oldest first (iter(self.t1)).
func (o *omap) keys() []Key {
	out := make([]Key, 0, len(o.nodes))
	for n := o.head; n != nil; n = n.next {
		out = append(out, n.key)
	}
	return out
}

// ownerItem is one (req_id, position) of an ownerMap, in insertion order.
type ownerItem struct {
	req string
	pos int
}

// ownerMap is the inner dict of arc.py's _running[key]: req_id -> token position, insertion
// ordered (a Python dict), so first() is next(iter(owners)) and items() is iter(owners.items()).
type ownerMap struct {
	idx   map[string]int // req_id -> position
	order []string       // req_ids in insertion order
}

func newOwnerMap() *ownerMap { return &ownerMap{idx: map[string]int{}} }

func (m *ownerMap) len() int { return len(m.order) }

func (m *ownerMap) has(req string) bool { _, ok := m.idx[req]; return ok }

// set adds a new req at the tail or updates an existing req's position in place.
func (m *ownerMap) set(req string, pos int) {
	if _, ok := m.idx[req]; !ok {
		m.order = append(m.order, req)
	}
	m.idx[req] = pos
}

func (m *ownerMap) del(req string) {
	if _, ok := m.idx[req]; !ok {
		return
	}
	delete(m.idx, req)
	for i, r := range m.order {
		if r == req {
			m.order = append(m.order[:i], m.order[i+1:]...)
			break
		}
	}
}

func (m *ownerMap) first() string { return m.order[0] }

func (m *ownerMap) items() []ownerItem {
	out := make([]ownerItem, len(m.order))
	for i, r := range m.order {
		out[i] = ownerItem{r, m.idx[r]}
	}
	return out
}

// posKey is one (token position, key) entry of a running request's T1 chunks, compared as Python
// compares the tuple: position first, then key bytes.
type posKey struct {
	pos int
	key Key
}

func (a posKey) less(b posKey) bool {
	return a.pos < b.pos || (a.pos == b.pos && a.key < b.key)
}

// runningT1Keys is arc.py's _RunningT1Keys: a request's unfinished T1 chunks as an ascending
// (position, key) slice. id gives the object identity arc.py's evict() keys its per-request
// bookkeeping by (id(state)).
type runningT1Keys struct {
	id      int
	entries []posKey
}

// bisectLeftPosKey is bisect.bisect_left over an ascending posKey slice.
func bisectLeftPosKey(s []posKey, x posKey) int {
	lo, hi := 0, len(s)
	for lo < hi {
		mid := (lo + hi) / 2
		if s[mid].less(x) {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	return lo
}

// insortPosKey is bisect.insort over an ascending posKey slice.
func insortPosKey(s *[]posKey, x posKey) {
	i := bisectLeftPosKey(*s, x)
	*s = append(*s, posKey{})
	copy((*s)[i+1:], (*s)[i:])
	(*s)[i] = x
}

// arcPolicy is ARCCachePolicy (cpu/policies/arc.py:26-380@3b3ffc97).
type arcPolicy struct {
	capacity     int
	target       float64 // target_t1_size
	t1, t2       *omap
	b1, b2       *omap
	running      map[Key]*ownerMap
	runningByReq map[string]*runningT1Keys
	ep           uint64
	nextStateID  int
}

func newARC(capacity int) *arcPolicy {
	return &arcPolicy{
		capacity: capacity, t1: newOmap(), t2: newOmap(), b1: newOmap(), b2: newOmap(),
		running: map[Key]*ownerMap{}, runningByReq: map[string]*runningT1Keys{},
	}
}

func (p *arcPolicy) bump() { p.ep++ }

func (p *arcPolicy) epoch() uint64 { return p.ep }

// get is get (arc.py:111-113@3b3ffc97): T1 before T2.
func (p *arcPolicy) get(k Key) *chunk {
	if c := p.t1.get(k); c != nil {
		return c
	}
	return p.t2.get(k)
}

// getRunningKeys is _get_running_keys (arc.py:86-91@3b3ffc97).
func (p *arcPolicy) getRunningKeys(a *reqAccess) *runningT1Keys {
	st := p.runningByReq[a.id]
	if st == nil {
		p.nextStateID++
		st = &runningT1Keys{id: p.nextStateID}
		p.runningByReq[a.id] = st
	}
	return st
}

// trackRunning is _track_running (arc.py:93-109@3b3ffc97): record that a request holds a T1 chunk
// at a token position, keeping the request's chunks in ascending (position, key) order.
func (p *arcPolicy) trackRunning(k Key, a *reqAccess) {
	pos, ok := a.positionOf(k)
	if !ok {
		return
	}
	owners := p.running[k]
	if owners != nil && owners.has(a.id) {
		return
	}
	st := p.getRunningKeys(a)
	entry := posKey{pos, k}
	if n := len(st.entries); n > 0 && entry.less(st.entries[n-1]) {
		insortPosKey(&st.entries, entry)
	} else {
		st.entries = append(st.entries, entry)
	}
	if owners == nil {
		om := newOwnerMap()
		om.set(a.id, pos)
		p.running[k] = om
	} else {
		owners.set(a.id, pos)
	}
}

// releaseRunning is _release_running (arc.py:77-84@3b3ffc97): forget a chunk belongs to any
// running request.
func (p *arcPolicy) releaseRunning(k Key) {
	owners := p.running[k]
	if owners == nil {
		return
	}
	delete(p.running, k)
	for _, it := range owners.items() {
		st := p.runningByReq[it.req]
		i := bisectLeftPosKey(st.entries, posKey{it.pos, k})
		st.entries = append(st.entries[:i], st.entries[i+1:]...)
	}
}

// insert is insert (arc.py:115-122@3b3ffc97): a new chunk always enters T1 and leaves the ghost
// lists.
func (p *arcPolicy) insert(k Key, c *chunk, a *reqAccess) {
	c.key = k
	p.t1.set(k, c)
	p.b1.del(k)
	p.b2.del(k)
	if a != nil {
		p.trackRunning(k, a)
	}
	p.bump()
}

// onRequestAccess is on_request_access (arc.py:124-134@3b3ffc97): reused T1 prefixes age with the
// request's newly inserted suffixes; frequency promotion still waits for request finish.
func (p *arcPolicy) onRequestAccess(keys []Key, a *reqAccess) {
	if a == nil {
		return
	}
	for _, k := range keys {
		if !p.t1.has(k) {
			continue
		}
		p.trackRunning(k, a)
	}
}

// remove is remove (arc.py:136-140@3b3ffc97): clean up after a failed store.
func (p *arcPolicy) remove(k Key) {
	p.releaseRunning(k)
	if _, ok := p.t1.pop(k); !ok {
		p.t2.del(k)
	}
	p.bump()
}

// adaptToGhostHit is _adapt_to_ghost_hit (arc.py:142-153@3b3ffc97): a store miss that lands on a
// ghost list retunes the T1 target. A B1 hit grows it, a B2 hit shrinks it; the ghost entry becomes
// most recent.
func (p *arcPolicy) adaptToGhostHit(k Key) bool {
	if p.b1.has(k) {
		delta := float64(p.b2.len()) / float64(p.b1.len())
		if delta < 1 {
			delta = 1
		}
		p.target = p.target + delta
		if p.target > float64(p.capacity) {
			p.target = float64(p.capacity)
		}
		p.b1.moveToEnd(k)
		return true
	}
	if p.b2.has(k) {
		delta := float64(p.b1.len()) / float64(p.b2.len())
		if delta < 1 {
			delta = 1
		}
		p.target = p.target - delta
		if p.target < 0 {
			p.target = 0
		}
		p.b2.moveToEnd(k)
		return true
	}
	return false
}

// onStoreMiss is on_store_miss (arc.py:155-160@3b3ffc97): observe store misses tail to head before
// their cache entries are inserted, so ARC learns from B1/B2 before insert removes the ghost entry.
func (p *arcPolicy) onStoreMiss(keys []Key, a *reqAccess) {
	for i := len(keys) - 1; i >= 0; i-- {
		p.adaptToGhostHit(keys[i])
	}
}

// onRequestFinished is on_request_finished (arc.py:162-194@3b3ffc97): apply one request-scoped
// access in prefix order, head last. Insertion-only keys restore tail-to-head recency without a
// frequency promotion; a reused ready T1 chunk is promoted to T2 once; a reused T2 chunk becomes
// most recent.
func (p *arcPolicy) onRequestFinished(groups [][]Key, insertionOnly, reused map[Key]bool, a *reqAccess) {
	if a != nil {
		if st, ok := p.runningByReq[a.id]; ok {
			delete(p.runningByReq, a.id)
			for _, e := range st.entries {
				owners := p.running[e.key]
				owners.del(a.id)
				if owners.len() == 0 {
					delete(p.running, e.key)
				}
			}
		}
	}
	keys := orderRequestKeys(groups, a)
	for i := len(keys) - 1; i >= 0; i-- {
		k := keys[i]
		if insertionOnly[k] {
			if p.t1.has(k) {
				p.t1.moveToEnd(k)
			} else if p.t2.has(k) {
				p.t2.moveToEnd(k)
			}
			continue
		}
		if reused[k] && p.t1.has(k) {
			p.releaseRunning(k)
			c, _ := p.t1.pop(k)
			p.t2.set(k, c)
		} else if reused[k] && p.t2.has(k) {
			p.t2.moveToEnd(k)
		}
	}
	p.bump()
}

// clear is clear (arc.py:196-204@3b3ffc97).
func (p *arcPolicy) clear() {
	p.t1.clear()
	p.t2.clear()
	p.b1.clear()
	p.b2.clear()
	p.target = 0
	p.running = map[Key]*ownerMap{}
	p.runningByReq = map[string]*runningT1Keys{}
	p.bump()
}

// markEvictable, markNonEvictable, onRetentionChanged: ARC does not override these (base.py
// no-ops): it keeps no separate evictable index, reading chunk.ref_cnt at eviction time instead,
// and BLIS grants no retention leases. The manager tracks numEvictable itself, as for LRU.
func (p *arcPolicy) markEvictable(k Key)                     {}
func (p *arcPolicy) markNonEvictable(k Key)                  {}
func (p *arcPolicy) onRetentionChanged(k Key, retained bool) {}

// markReady marks a chunk's store complete (ChunkStatus.ref_cnt 0): the chunk, already in T1 or
// T2, becomes readable. Mirrors the LRU manager's chunkSet.stored.
func (p *arcPolicy) markReady(c *chunk) {
	c.refCnt = 0
	p.bump()
}

// inRankOrder lists the cached chunks for the connector's human-facing CPU() dump: T1 then T2, each
// oldest first. ARC has no single recency rank, and its own oracle (run_arc.py) compares T1/T2/B1/B2
// directly, so this order is not golden-verified; it is a reasonable least-recent-first view.
func (p *arcPolicy) inRankOrder() []Key {
	return append(p.t1.keys(), p.t2.keys()...)
}

// evict is evict (arc.py:206-380@3b3ffc97): select exactly n evictable (ref_cnt 0), unprotected
// chunks, atomically — nothing changes unless all n are found. Within a pass it takes from T1 while
// its (virtual) size is at or above the target, else from T2; a running request gives up its chunks
// tail first, draining any request sharing a chunk before the shared prefix. The first pass takes
// unretained chunks, the second (which BLIS never reaches, as it grants no retention leases)
// retained ones. Evicted T1 chunks go to B1, T2 chunks to B2; the ghost lists are then trimmed to
// the cache capacity.
func (p *arcPolicy) evict(n int, protected map[Key]bool) []eviction {
	if n <= 0 {
		return []eviction{}
	}
	e := &arcEvict{
		p: p, n: n, protected: protected,
		virtualT1: p.t1.len(), targetT1: int(p.target),
		t1keys: p.t1.keys(), t2keys: p.t2.keys(),
		selected:     map[Key]bool{},
		activeStates: map[int]bool{},
		cursors:      map[int]int{},
		ownerIters:   map[ownerIterKey]*ownerIterState{},
	}
	for _, retained := range []bool{false, true} {
		if retained {
			e.t1cur, e.t2cur = 0, 0
			e.draining = e.draining[:0]
			e.activeStates = map[int]bool{}
			e.cursors = map[int]int{}
			e.ownerIters = map[ownerIterKey]*ownerIterState{}
		}
		for len(e.candidates) < e.n {
			var (
				k      Key
				c      *chunk
				ok     bool
				fromT1 = e.virtualT1 >= e.targetT1
			)
			if fromT1 {
				k, c, ok = e.nextT1Candidate(retained)
			}
			if !ok {
				k, c, ok = e.nextCandidate(p.t2, e.t2keys, &e.t2cur, retained)
				fromT1 = false
			}
			if !ok {
				k, c, ok = e.nextT1Candidate(retained)
				fromT1 = true
			}
			if !ok {
				break
			}
			e.candidates = append(e.candidates, arcCand{k, c, fromT1})
			if fromT1 {
				e.virtualT1--
			}
		}
		if len(e.candidates) == e.n {
			break
		}
	}
	if len(e.candidates) < e.n {
		return nil
	}
	out := make([]eviction, 0, e.n)
	for _, cand := range e.candidates {
		if cand.fromT1 {
			p.releaseRunning(cand.key)
			p.t1.del(cand.key)
			p.b1.set(cand.key, nil)
		} else {
			p.t2.del(cand.key)
			p.b2.set(cand.key, nil)
		}
		out = append(out, eviction{cand.key, cand.c})
	}
	for _, ghost := range []*omap{p.b1, p.b2} {
		for i := ghost.len() - p.capacity; i > 0; i-- {
			ghost.popFront()
		}
	}
	p.bump()
	return out
}

// arcCand is one eviction candidate collected by evict(): the key, its chunk, and whether it came
// from T1 (so the apply step gives it to B1 and releases its running bookkeeping) or T2.
type arcCand struct {
	key    Key
	c      *chunk
	fromT1 bool
}

type ownerIterKey struct {
	stateID int
	idx     int
}

// ownerIterState is a suspended iterator over a shared T1 chunk's owners (arc.py's owner_iters
// entry): a snapshot of the owners' (req, position) items and a cursor into it, resumed when the
// drain returns to that chunk.
type ownerIterState struct {
	items []ownerItem
	cur   int
}

// drainEntry is one (request state, stop position) on arc.py evict()'s draining stack. stopPos nil
// is Python's None: no lower bound, drain the whole request.
type drainEntry struct {
	state   *runningT1Keys
	stopPos *int
}

// arcEvict holds the mutable state of one arcPolicy.evict() call: the candidates found so far and
// the atomic simulation of T1-size changes, the per-list scan cursors, and the tail-first draining
// stack with its guards (arc.py:214-326@3b3ffc97). No data structure is mutated until all n
// candidates exist.
type arcEvict struct {
	p         *arcPolicy
	n         int
	protected map[Key]bool

	candidates []arcCand
	virtualT1  int
	targetT1   int

	t1keys, t2keys []Key
	t1cur, t2cur   int
	selected       map[Key]bool

	draining     []drainEntry
	activeStates map[int]bool
	cursors      map[int]int
	ownerIters   map[ownerIterKey]*ownerIterState
}

// nextCandidate is next_candidate (arc.py:233-244@3b3ffc97): advance one list's scan cursor to the
// next evictable, unprotected, unselected chunk of the wanted retention class.
func (e *arcEvict) nextCandidate(m *omap, keys []Key, cur *int, retained bool) (Key, *chunk, bool) {
	for *cur < len(keys) {
		k := keys[*cur]
		*cur++
		c := m.get(k)
		if c.refCnt == 0 && !e.protected[k] && !e.selected[k] && c.retained() == retained {
			return k, c, true
		}
	}
	return "", nil, false
}

// pushDraining is push_draining (arc.py:246-257@3b3ffc97): begin draining a request tail first,
// unless it is already draining or has nothing above stopPos left to give.
func (e *arcEvict) pushDraining(state *runningT1Keys, stopPos *int) bool {
	if e.activeStates[state.id] {
		return false
	}
	idx, ok := e.cursors[state.id]
	if !ok {
		idx = len(state.entries)
	}
	if idx == 0 || (stopPos != nil && state.entries[idx-1].pos <= *stopPos) {
		return false
	}
	e.draining = append(e.draining, drainEntry{state, stopPos})
	e.activeStates[state.id] = true
	return true
}

// takeTail is take_tail (arc.py:259-305@3b3ffc97): return the next tail chunk of the request on top
// of the draining stack, recursing into any request that shares a chunk (draining its suffix before
// the shared prefix) via a suspended owner iterator.
func (e *arcEvict) takeTail(retained bool) (Key, *chunk, bool) {
	for len(e.draining) > 0 {
		top := e.draining[len(e.draining)-1]
		state, stopPos := top.state, top.stopPos
		idx, ok := e.cursors[state.id]
		if !ok {
			idx = len(state.entries)
		}
		pushed := false
		for idx > 0 {
			nextIdx := idx - 1
			entry := state.entries[nextIdx]
			if stopPos != nil && entry.pos <= *stopPos {
				break
			}
			if e.selected[entry.key] {
				idx = nextIdx
				continue
			}
			c := e.p.t1.get(entry.key)
			if c.refCnt == 0 && !e.protected[entry.key] && c.retained() == retained {
				owners := e.p.running[entry.key]
				if owners != nil && owners.len() > 1 {
					ek := ownerIterKey{state.id, nextIdx}
					oi := e.ownerIters[ek]
					if oi == nil {
						oi = &ownerIterState{items: owners.items()}
					}
					for oi.cur < len(oi.items) {
						it := oi.items[oi.cur]
						oi.cur++
						ownerState := e.p.runningByReq[it.req]
						if ownerState != state {
							op := it.pos
							if e.pushDraining(ownerState, &op) {
								e.ownerIters[ek] = oi
								pushed = true
								break
							}
						}
					}
					if pushed {
						e.cursors[state.id] = idx
						break
					}
					delete(e.ownerIters, ek)
				}
				e.cursors[state.id] = nextIdx
				e.selected[entry.key] = true
				return entry.key, c, true
			}
			idx = nextIdx
		}
		if !pushed {
			e.cursors[state.id] = idx
			e.draining = e.draining[:len(e.draining)-1]
			delete(e.activeStates, state.id)
		}
	}
	return "", nil, false
}

// nextT1Candidate is next_t1_candidate (arc.py:307-326@3b3ffc97): the next T1 chunk to evict,
// draining first; when the scan reaches the oldest T1 chunk of a running request, that request ages
// as that chunk but gives up its chunks tail first.
func (e *arcEvict) nextT1Candidate(retained bool) (Key, *chunk, bool) {
	if len(e.draining) > 0 {
		if k, c, ok := e.takeTail(retained); ok {
			return k, c, true
		}
	}
	k, c, ok := e.nextCandidate(e.p.t1, e.t1keys, &e.t1cur, retained)
	if !ok {
		return "", nil, false
	}
	owners := e.p.running[k]
	if owners == nil {
		return k, c, true
	}
	firstState := e.p.runningByReq[owners.first()]
	// The scan reached the oldest T1 chunk of a running request, so that request has it to give:
	// both the push and the drained candidate are invariants (arc.py:322, 324 assert them).
	if !e.pushDraining(firstState, nil) {
		panic("offloading: ARC evict could not drain a running request's oldest T1 chunk")
	}
	k, c, ok = e.takeTail(retained)
	if !ok {
		panic("offloading: ARC evict drained no candidate from a running request's T1 chunk")
	}
	return k, c, true
}

// orderRequestKeys is order_request_keys (cpu/policies/base.py:10-22@3b3ffc97): one head-to-tail
// order across all KV cache groups, sorted by token position when every key has one.
func orderRequestKeys(groups [][]Key, a *reqAccess) []Key {
	var keys []Key
	for _, g := range groups {
		keys = append(keys, g...)
	}
	if a != nil {
		sortByPosition(keys, a.positions)
	}
	return keys
}
