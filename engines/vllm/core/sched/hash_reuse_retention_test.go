// Original to blis-vllm.

package sched

import (
	"math/rand"
	"runtime"
	"sync/atomic"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
)

func collected(done *atomic.Bool) bool {
	for i := 0; i < 60 && !done.Load(); i++ {
		runtime.GC()
		time.Sleep(10 * time.Millisecond)
	}
	return done.Load()
}

// rememberTracked stores a request of the given tokens and arranges for done to be set when the
// stored copy of its tokens is collected.
//
//go:noinline
func rememberTracked(p *prefixReuse, toks []int64, bs int, done *atomic.Bool) {
	p.remember(hashed(toks, kv.BlockKeys{}, bs, 0))
	e := &p.ring[len(p.ring)-1]
	runtime.SetFinalizer(&e.toks[0], func(*int64) { done.Store(true) })
}

// An entry the store drops, because its successor matched most of it or because the budget needed
// the room, must not stay reachable through a slot past the slice's length.
func TestDroppedEntriesAreReleased(t *testing.T) {
	const bs = 4
	rng := rand.New(rand.NewSource(1))
	a, b := randTokens(rng, 40*bs), randTokens(rng, 40*bs)
	p := prefixReuse{attempts: 1, wins: 1} // full mode
	var doneA, doneB atomic.Bool
	rememberTracked(&p, a, bs, &doneA)
	rememberTracked(&p, b, bs, &doneB)

	// the successor of a, then the successor of b, each replace their predecessor
	r := &Request{Prompt: append(append([]int64(nil), a...), randTokens(rng, 2*bs)...)}
	p.seed(r, bs, 0)
	if len(r.hashes) != 40 || len(p.ring) != 1 {
		t.Fatalf("the successor of a reused %d blocks and left %d entries, want 40 and 1", len(r.hashes), len(p.ring))
	}
	r2 := &Request{Prompt: append(append([]int64(nil), b...), randTokens(rng, 2*bs)...)}
	p.seed(r2, bs, 0)
	if len(p.ring) != 0 || p.bytes != 0 {
		t.Fatalf("%d entries and %d bytes left, want none", len(p.ring), p.bytes)
	}
	if !collected(&doneA) {
		t.Fatal("the first dropped entry's tokens are still reachable")
	}
	if !collected(&doneB) {
		t.Fatal("the last dropped entry's tokens are still reachable through a slot past the slice's length")
	}
	runtime.KeepAlive(&p) // the store stays live while the collector runs, as a scheduler's does
}

// An entry dropped for the budget is released as well (the oldest goes first).
func TestEntriesDroppedForTheBudgetAreReleased(t *testing.T) {
	const bs = 16
	rng := rand.New(rand.NewSource(2))
	p := prefixReuse{attempts: 1, wins: 1}
	var first atomic.Bool
	n := reuseBudgetBytes/tokenBytes/8 - 64 // an eighth of the budget in tokens: it takes about eight to fill it
	rememberTracked(&p, randTokens(rng, n), bs, &first)
	for i := 0; i < 12; i++ {
		p.remember(hashed(randTokens(rng, n), kv.BlockKeys{}, bs, 0))
	}
	if p.bytes > reuseBudgetBytes {
		t.Fatalf("the store holds %d bytes, over its budget", p.bytes)
	}
	if !collected(&first) {
		t.Fatal("the oldest entry, dropped for the budget, is still reachable")
	}
	runtime.KeepAlive(&p)
}
