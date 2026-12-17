// SPDX-License-Identifier: Apache-2.0
// Behavioral contracts for the ARC cache policy (arc.go), the port of
// vllm/v1/kv_offload/cpu/policies/arc.py at 3b3ffc97. Expected states are derived by tracing that
// source (and cross-checked against the real ARCCachePolicy during development); the FID-5 interface
// oracle (fid5_test.go's TestThePortAnswersEveryOffloadInterfaceCallAsVLLMDoes, over the direct-arc-*
// traces of testdata/golden-fid5) proves the port against the real policy's own answers on CI.
package offloading

import (
	"fmt"
	"strings"
	"testing"
)

// ak builds a one-byte-hash OffloadKey in group 0, matching the oracle's key scheme.
func ak(h string) Key { return makeKey([]byte(h), 0) }

// akt renders a key back to its hash/group text, as the oracle dumps it.
func akt(k Key) string { return fmt.Sprintf("%s/%d", []byte(k)[:len(k)-4], k.group()) }

// dumpList renders an omap's keys in order.
func dumpList(o *omap) string {
	parts := make([]string, 0, o.len())
	for _, k := range o.keys() {
		parts = append(parts, akt(k))
	}
	return "[" + strings.Join(parts, " ") + "]"
}

// arcState is the comparable snapshot the oracle compares: the four lists in order and the target.
func arcState(p *arcPolicy) string {
	return fmt.Sprintf("t1=%s t2=%s b1=%s b2=%s target=%g",
		dumpList(p.t1), dumpList(p.t2), dumpList(p.b1), dumpList(p.b2), p.target)
}

// mkReq builds a request context assigning each key its 1-based position times 16, the stride the
// probes use (positions only need to be distinct and ascending to order a prefix).
func mkReq(id string, keys ...Key) *reqAccess {
	a := newReqAccess(id)
	for i, k := range keys {
		a.positions[k] = (i + 1) * 16
	}
	return a
}

// insertReady inserts a key for a request and marks its store complete (ref_cnt 0), the normal
// lifecycle of a stored chunk: prepare_store allocates it, complete_store makes it ready.
func insertReady(p *arcPolicy, a *reqAccess, k Key, id int) {
	c := &chunk{refCnt: -1, id: id}
	p.insert(k, c, a)
	p.markReady(c)
}

// TestARCInsertAndFinishRestoresRecencyHeadLast checks that insertion-only keys stay in T1 and that
// on_request_finished restores tail-to-head recency, the head ending most recent
// (arc.py:178-186@3b3ffc97). Traced expected: inserting a,b,c then finishing leaves T1 = [c b a].
func TestARCInsertAndFinishRestoresRecencyHeadLast(t *testing.T) {
	p := newARC(4)
	a := mkReq("r1", ak("a"), ak("b"), ak("c"))
	insertReady(p, a, ak("a"), 0)
	insertReady(p, a, ak("b"), 1)
	insertReady(p, a, ak("c"), 2)
	if got := arcState(p); got != "t1=[a/0 b/0 c/0] t2=[] b1=[] b2=[] target=0" {
		t.Fatalf("after inserts: %s", got)
	}
	groups := [][]Key{{ak("a"), ak("b"), ak("c")}}
	insertionOnly := map[Key]bool{ak("a"): true, ak("b"): true, ak("c"): true}
	p.onRequestFinished(groups, insertionOnly, nil, a)
	if got := arcState(p); got != "t1=[c/0 b/0 a/0] t2=[] b1=[] b2=[] target=0" {
		t.Fatalf("after finish (insertion-only): %s", got)
	}
}

// TestARCReusePromotesToT2 checks that ready chunks a finished request reused move from T1 to T2
// once (arc.py:188-194@3b3ffc97), while insertion-only chunks stay in T1.
func TestARCReusePromotesToT2(t *testing.T) {
	p := newARC(4)
	r1 := mkReq("r1", ak("a"), ak("b"), ak("c"))
	insertReady(p, r1, ak("a"), 0)
	insertReady(p, r1, ak("b"), 1)
	insertReady(p, r1, ak("c"), 2)
	p.onRequestFinished([][]Key{{ak("a"), ak("b"), ak("c")}},
		map[Key]bool{ak("a"): true, ak("b"): true, ak("c"): true}, nil, r1)

	r2 := mkReq("r2", ak("a"), ak("b"), ak("d"))
	p.onRequestAccess([]Key{ak("a"), ak("b")}, r2)
	insertReady(p, r2, ak("d"), 3)
	if got := arcState(p); got != "t1=[c/0 b/0 a/0 d/0] t2=[] b1=[] b2=[] target=0" {
		t.Fatalf("after r2 access+insert: %s", got)
	}
	p.onRequestFinished([][]Key{{ak("a"), ak("b"), ak("d")}},
		map[Key]bool{ak("d"): true}, map[Key]bool{ak("a"): true, ak("b"): true}, r2)
	if got := arcState(p); got != "t1=[c/0 d/0] t2=[b/0 a/0] b1=[] b2=[] target=0" {
		t.Fatalf("after r2 finish (reused a,b -> T2): %s", got)
	}
}

// TestARCEvictionSourceAndGhostHit chains the probe1 scenario end to end: evict from T1 while its
// size is at or above the target (sending evicted chunks to B1), then a store miss on a B1 ghost
// grows the target and makes that ghost most recent (arc.py:338-380, 142-160@3b3ffc97).
func TestARCEvictionSourceAndGhostHit(t *testing.T) {
	p := newARC(4)
	r1 := mkReq("r1", ak("a"), ak("b"), ak("c"))
	insertReady(p, r1, ak("a"), 0)
	insertReady(p, r1, ak("b"), 1)
	insertReady(p, r1, ak("c"), 2)
	p.onRequestFinished([][]Key{{ak("a"), ak("b"), ak("c")}},
		map[Key]bool{ak("a"): true, ak("b"): true, ak("c"): true}, nil, r1)
	r2 := mkReq("r2", ak("a"), ak("b"), ak("d"))
	p.onRequestAccess([]Key{ak("a"), ak("b")}, r2)
	insertReady(p, r2, ak("d"), 3)
	p.onRequestFinished([][]Key{{ak("a"), ak("b"), ak("d")}},
		map[Key]bool{ak("d"): true}, map[Key]bool{ak("a"): true, ak("b"): true}, r2)

	ev := p.evict(2, nil)
	if got := evKeys(ev); got != "c/0 d/0" {
		t.Fatalf("evict(2) = %s, want c/0 d/0", got)
	}
	if got := arcState(p); got != "t1=[] t2=[b/0 a/0] b1=[c/0 d/0] b2=[] target=0" {
		t.Fatalf("after evict 2: %s", got)
	}
	// A store miss on c (in B1) grows the target by max(1, |B2|/|B1|)=1 and moves c to B1's MRU end.
	r3 := mkReq("r3", ak("c"))
	p.onStoreMiss([]Key{ak("c")}, r3)
	if got := arcState(p); got != "t1=[] t2=[b/0 a/0] b1=[d/0 c/0] b2=[] target=1" {
		t.Fatalf("after store-miss(c in B1): %s", got)
	}
}

// TestARCEvictDrainsRunningTailFirst is probe CASE A: a running request gives up its T1 chunks tail
// first, so a store batch never leaves a resident tail behind an evicted head (arc.py:307-326@3b3ffc97).
func TestARCEvictDrainsRunningTailFirst(t *testing.T) {
	p := newARC(8)
	r1 := mkReq("r1", ak("a"), ak("b"), ak("c"), ak("d"))
	insertReady(p, r1, ak("a"), 0)
	insertReady(p, r1, ak("b"), 1)
	insertReady(p, r1, ak("c"), 2)
	insertReady(p, r1, ak("d"), 3)
	ev := p.evict(2, nil)
	if got := evKeys(ev); got != "d/0 c/0" {
		t.Fatalf("evict(2) = %s, want d/0 c/0 (tail first)", got)
	}
	if got := arcState(p); got != "t1=[a/0 b/0] t2=[] b1=[d/0 c/0] b2=[] target=0" {
		t.Fatalf("after evict: %s", got)
	}
}

// TestARCEvictSharedPrefixDrain is probe CASE B: two running requests share prefix a,b; r1 also
// holds c, r2 also holds e. Eviction drains each request's own suffix before the shared prefix:
// c (r1 tail), e (r2 tail), then the shared b (arc.py:259-326@3b3ffc97).
func TestARCEvictSharedPrefixDrain(t *testing.T) {
	p := newARC(8)
	r1 := mkReq("r1", ak("a"), ak("b"), ak("c"))
	insertReady(p, r1, ak("a"), 0)
	insertReady(p, r1, ak("b"), 1)
	insertReady(p, r1, ak("c"), 2)
	r2 := mkReq("r2", ak("a"), ak("b"), ak("e"))
	p.onRequestAccess([]Key{ak("a"), ak("b")}, r2)
	insertReady(p, r2, ak("e"), 4)
	ev := p.evict(3, nil)
	if got := evKeys(ev); got != "c/0 e/0 b/0" {
		t.Fatalf("evict(3) = %s, want c/0 e/0 b/0", got)
	}
	if got := arcState(p); got != "t1=[a/0] t2=[] b1=[c/0 e/0 b/0] b2=[] target=0" {
		t.Fatalf("after evict: %s", got)
	}
}

// TestARCEvictSkipsPinned is probe CASE C: a chunk with ref_cnt > 0 (a load in flight) is never
// evicted; the running drain still takes the free chunks tail first (arc.py:236-243, 273-278@3b3ffc97).
func TestARCEvictSkipsPinned(t *testing.T) {
	p := newARC(8)
	r1 := mkReq("r1", ak("a"), ak("b"), ak("c"))
	ca := &chunk{refCnt: -1, id: 0}
	p.insert(ak("a"), ca, r1)
	p.markReady(ca)
	ca.refCnt = 2 // pinned by two in-flight loads
	insertReady(p, r1, ak("b"), 1)
	insertReady(p, r1, ak("c"), 2)
	ev := p.evict(2, nil)
	if got := evKeys(ev); got != "c/0 b/0" {
		t.Fatalf("evict(2) = %s, want c/0 b/0 (a pinned)", got)
	}
	if got := arcState(p); got != "t1=[a/0] t2=[] b1=[c/0 b/0] b2=[] target=0" {
		t.Fatalf("after evict: %s", got)
	}
}

// TestARCEvictAtomicWhenInsufficient is probe CASE D: when fewer than n chunks are evictable, evict
// returns nil and changes nothing (arc.py:360-361@3b3ffc97).
func TestARCEvictAtomicWhenInsufficient(t *testing.T) {
	p := newARC(8)
	r1 := mkReq("r1", ak("a"), ak("b"))
	ca := &chunk{refCnt: -1, id: 0}
	p.insert(ak("a"), ca, r1)
	p.markReady(ca)
	ca.refCnt = 1 // pinned
	insertReady(p, r1, ak("b"), 1)
	before := arcState(p)
	if ev := p.evict(2, nil); ev != nil {
		t.Fatalf("evict(2) = %v, want nil (only one evictable)", ev)
	}
	if got := arcState(p); got != before {
		t.Fatalf("evict changed state: %s -> %s", before, got)
	}
}

// TestARCEvictProtectedSkipped checks a protected key is not evicted even when otherwise eligible.
func TestARCEvictProtectedSkipped(t *testing.T) {
	p := newARC(8)
	r1 := mkReq("r1", ak("a"), ak("b"), ak("c"))
	insertReady(p, r1, ak("a"), 0)
	insertReady(p, r1, ak("b"), 1)
	insertReady(p, r1, ak("c"), 2)
	// r1 is still running, so its T1 chunks drain tail first (c, b, a by position); c is protected
	// and skipped, so evict(2) takes b then a.
	ev := p.evict(2, map[Key]bool{ak("c"): true})
	if got := evKeys(ev); got != "b/0 a/0" {
		t.Fatalf("evict(2, protect c) = %s, want b/0 a/0", got)
	}
	if p.t1.has(ak("b")) || p.t1.has(ak("a")) {
		t.Fatalf("evicted keys still resident: %s", arcState(p))
	}
	if !p.t1.has(ak("c")) {
		t.Fatalf("protected c was evicted: %s", arcState(p))
	}
}

// TestARCGhostHitB2ShrinksTarget exercises the B2 branch of adaptive learning: a,b are promoted to
// T2 (reused by a finished request), three B1 ghost hits grow the target to 3, b is evicted from T2
// to the B2 ghost list, and a store miss on that B2 ghost shrinks the target by max(1, |B1|/|B2|)=2,
// from 3 to 1 (arc.py _adapt_to_ghost_hit B2 branch, 148-152@3b3ffc97).
func TestARCGhostHitB2ShrinksTarget(t *testing.T) {
	p := newARC(4)
	// a,b -> T2 via reuse by a finished request.
	r1 := mkReq("r1", ak("a"), ak("b"))
	insertReady(p, r1, ak("a"), 0)
	insertReady(p, r1, ak("b"), 1)
	p.onRequestFinished([][]Key{{ak("a"), ak("b")}}, map[Key]bool{ak("a"): true, ak("b"): true}, nil, r1)
	r2 := mkReq("r2", ak("a"), ak("b"))
	p.onRequestAccess([]Key{ak("a"), ak("b")}, r2)
	p.onRequestFinished([][]Key{{ak("a"), ak("b")}}, nil, map[Key]bool{ak("a"): true, ak("b"): true}, r2)
	// c,d fill T1 then evict to B1; three B1 ghost hits grow the target to 3.
	r3 := mkReq("r3", ak("c"), ak("d"))
	insertReady(p, r3, ak("c"), 2)
	insertReady(p, r3, ak("d"), 3)
	p.onRequestFinished([][]Key{{ak("c"), ak("d")}}, map[Key]bool{ak("c"): true, ak("d"): true}, nil, r3)
	if ev := p.evict(2, nil); evKeys(ev) != "d/0 c/0" {
		t.Fatalf("evict(2) = %s, want d/0 c/0", evKeys(ev))
	}
	for _, h := range []string{"c", "d", "c"} {
		p.onStoreMiss([]Key{ak(h)}, mkReq("miss"))
	}
	if p.target != 3 {
		t.Fatalf("after 3 B1 ghost hits target = %g, want 3", p.target)
	}
	// T1 is empty and target 3 > 0, so the next eviction comes from T2, filling B2.
	if ev := p.evict(1, nil); evKeys(ev) != "b/0" {
		t.Fatalf("evict(1) = %s, want b/0 (from T2)", evKeys(ev))
	}
	if !p.b2.has(ak("b")) {
		t.Fatalf("B2 not populated: %s", arcState(p))
	}
	// A store miss on the B2 ghost shrinks the target: delta = max(1, |B1|/|B2|) = max(1, 2/1) = 2.
	p.onStoreMiss([]Key{ak("b")}, mkReq("miss2"))
	if got := arcState(p); got != "t1=[] t2=[a/0] b1=[d/0 c/0] b2=[b/0] target=1" {
		t.Fatalf("after B2 ghost hit: %s", got)
	}
}

// TestARCRemoveCleansRunning checks remove drops a failed store from T1/T2 and its running
// bookkeeping (arc.py:136-140@3b3ffc97).
func TestARCRemoveCleansRunning(t *testing.T) {
	p := newARC(4)
	r1 := mkReq("r1", ak("a"), ak("b"))
	c := &chunk{refCnt: -1, id: 0}
	p.insert(ak("a"), c, r1)
	insertReady(p, r1, ak("b"), 1)
	p.remove(ak("a"))
	if p.t1.has(ak("a")) || p.running[ak("a")] != nil {
		t.Fatalf("remove left a behind: %s running[a]=%v", arcState(p), p.running[ak("a")])
	}
	// b's running entry must survive and a must be gone from r1's entries.
	st := p.runningByReq["r1"]
	for _, e := range st.entries {
		if e.key == ak("a") {
			t.Fatalf("r1 still lists a: %v", st.entries)
		}
	}
}

// TestARCGhostListsBoundedByCapacity checks evict trims each ghost list to the cache capacity
// (arc.py:375-378@3b3ffc97): with capacity 1, repeated eviction keeps B1 at one entry.
func TestARCGhostListsBoundedByCapacity(t *testing.T) {
	p := newARC(1)
	for i, h := range []string{"a", "b", "c"} {
		r := mkReq(fmt.Sprintf("r%d", i), ak(h))
		insertReady(p, r, ak(h), i)
		r.positions = map[Key]int{} // finish with no reuse so it leaves T1 on next evict
		p.onRequestFinished([][]Key{{ak(h)}}, map[Key]bool{ak(h): true}, nil, r)
		if ev := p.evict(1, nil); ev == nil {
			t.Fatalf("evict(%s) returned nil", h)
		}
		if p.b1.len() > p.capacity {
			t.Fatalf("B1 exceeded capacity %d: %s", p.capacity, dumpList(p.b1))
		}
	}
	if p.b1.len() != 1 {
		t.Fatalf("B1 len = %d, want 1 (bounded to capacity)", p.b1.len())
	}
}

// TestARCDeterministicIteration checks the ordered structures iterate identically across calls
// (INV-6): no map-range nondeterminism reaches the dump.
func TestARCDeterministicIteration(t *testing.T) {
	p := newARC(8)
	r := mkReq("r1", ak("a"), ak("b"), ak("c"), ak("d"))
	insertReady(p, r, ak("a"), 0)
	insertReady(p, r, ak("b"), 1)
	insertReady(p, r, ak("c"), 2)
	insertReady(p, r, ak("d"), 3)
	first := arcState(p)
	for i := 0; i < 50; i++ {
		if got := arcState(p); got != first {
			t.Fatalf("iteration %d differs: %s != %s", i, got, first)
		}
	}
}

func evKeys(ev []eviction) string {
	parts := make([]string, len(ev))
	for i, e := range ev {
		parts[i] = akt(e.key)
	}
	return strings.Join(parts, " ")
}
