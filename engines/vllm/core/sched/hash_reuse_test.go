// Original to blis-vllm.

package sched

import (
	"math/rand"
	"reflect"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
)

// hashed returns a request over tokens with its hashes computed as the scheduler computes them
// when no stored request is available.
func hashed(tokens []int64, keys kv.BlockKeys, blockSize, lookahead int) *Request {
	r := &Request{Prompt: tokens, Keys: keys}
	r.updateHashes(blockSize, lookahead)
	return r
}

// seeded returns the same request with its chain started from the store first.
func seeded(p *prefixReuse, tokens []int64, keys kv.BlockKeys, blockSize, lookahead int) *Request {
	r := &Request{Prompt: tokens, Keys: keys}
	p.seed(r, blockSize, lookahead)
	r.updateHashes(blockSize, lookahead)
	return r
}

func randTokens(rng *rand.Rand, n int) []int64 {
	out := make([]int64, n)
	for i := range out {
		out[i] = int64(rng.Intn(50000))
	}
	return out
}

// A request whose chain starts from a stored request has the hashes it would compute itself, for
// random request streams in which later prompts extend, truncate or edit earlier ones, with and
// without lookahead, under different keys, with the output of the stored request in the prefix.
func TestSeededChainEqualsOwnChain(t *testing.T) {
	salt := "s"
	seedA := "a"
	keySets := []kv.BlockKeys{{}, {CacheSalt: salt}, {Seed: &seedA}, {Extra: []kv.ExtraKey{{"lora", "x", "p"}}}}
	for trial := 0; trial < 60; trial++ {
		rng := rand.New(rand.NewSource(int64(trial)))
		blockSize := 2 + rng.Intn(7)
		lookahead := 0
		if rng.Intn(2) == 1 {
			lookahead = 1 + rng.Intn(3)
		}
		var p prefixReuse
		var history [][]int64
		reused := 0
		for i := 0; i < 40; i++ {
			var toks []int64
			if len(history) > 0 && rng.Intn(4) != 0 {
				prev := history[rng.Intn(len(history))]
				cut := rng.Intn(len(prev) + 1)
				toks = append(toks, prev[:cut]...)
				if rng.Intn(3) == 0 && len(toks) > 0 { // an edit inside the shared part
					toks[rng.Intn(len(toks))] ^= 1
				}
			}
			toks = append(toks, randTokens(rng, rng.Intn(40))...)
			keys := keySets[rng.Intn(len(keySets))]
			want := hashed(toks, keys, blockSize, lookahead)
			got := seeded(&p, toks, keys, blockSize, lookahead)
			if !reflect.DeepEqual(want.hashes, got.hashes) || !reflect.DeepEqual(want.root, got.root) {
				t.Fatalf("trial %d request %d: seeded chain differs from the request's own", trial, i)
			}
			// decode a few tokens, then finish
			out := randTokens(rng, rng.Intn(12))
			for _, o := range out {
				got.Output = append(got.Output, o)
				got.updateHashes(blockSize, lookahead)
			}
			own := &Request{Prompt: toks, Keys: keys, Output: append([]int64(nil), out...)}
			own.updateHashes(blockSize, lookahead)
			if !reflect.DeepEqual(own.hashes, got.hashes) {
				t.Fatalf("trial %d request %d: chain after decode differs", trial, i)
			}
			p.remember(got)
			history = append(history, append(append([]int64(nil), toks...), out...))
			reused += len(got.hashes)
		}
	}
}

// A stored request supplies exactly the blocks its tokens share with the new one: an edit in
// block k leaves blocks before k reused and block k recomputed; a different salt, seed or extra
// key reuses nothing; with lookahead L, a block whose lookahead tokens differ is not reused.
func TestReuseStopsAtTheFirstDifferingToken(t *testing.T) {
	const bs = 4
	rng := rand.New(rand.NewSource(7))
	base := randTokens(rng, 10*bs)
	var p prefixReuse
	p.remember(hashed(base, kv.BlockKeys{}, bs, 0))

	edit := append([]int64(nil), base...)
	edit[5*bs+1] ^= 1 // inside block 5
	r := &Request{Prompt: edit}
	p.seed(r, bs, 0)
	if len(r.hashes) != 5 {
		t.Fatalf("reused %d blocks, want 5 (blocks before the edit)", len(r.hashes))
	}

	salt := "x"
	r = &Request{Prompt: base, Keys: kv.BlockKeys{CacheSalt: salt}}
	p.seed(r, bs, 0)
	if len(r.hashes) != 0 {
		t.Fatalf("reused %d blocks under another cache salt", len(r.hashes))
	}
	s := "seed"
	r = &Request{Prompt: base, Keys: kv.BlockKeys{Seed: &s}}
	p.seed(r, bs, 0)
	if len(r.hashes) != 0 {
		t.Fatalf("reused %d blocks under another seed", len(r.hashes))
	}
	r = &Request{Prompt: base, Keys: kv.BlockKeys{Extra: []kv.ExtraKey{{"lora", "a", "b"}}}}
	p.seed(r, bs, 0)
	if len(r.hashes) != 0 {
		t.Fatalf("reused %d blocks under another extra key", len(r.hashes))
	}

	// lookahead 2: the stored chain was made without lookahead, so store one made with it
	var q prefixReuse
	q.remember(hashed(base, kv.BlockKeys{}, bs, 2))
	edit = append([]int64(nil), base...)
	edit[5*bs] ^= 1 // block 5's first token: block 4's hash covers the two tokens after it
	r = &Request{Prompt: edit}
	q.seed(r, bs, 2)
	if len(r.hashes) != 4 {
		t.Fatalf("with lookahead 2 reused %d blocks, want 4: block 4's hash covers the edited token", len(r.hashes))
	}
	edit = append([]int64(nil), base...)
	edit[5*bs+2] ^= 1 // one past block 4's lookahead
	r = &Request{Prompt: edit}
	q.seed(r, bs, 2)
	if len(r.hashes) != 5 {
		t.Fatalf("with lookahead 2 reused %d blocks, want 5", len(r.hashes))
	}
}

// The store never holds more than its budget, however many requests finish, and a request's
// successor replaces it rather than being kept beside it.
func TestReuseStoreIsBounded(t *testing.T) {
	const bs = 16
	rng := rand.New(rand.NewSource(3))
	p := prefixReuse{attempts: 1, wins: 1}                // full mode: the budget is what bounds it
	big := randTokens(rng, reuseBudgetBytes/tokenBytes/8) // an eighth of the budget in tokens alone
	for i := 0; i < 64; i++ {
		toks := append(randTokens(rng, 8), big...)
		toks[0] = int64(i)
		p.remember(hashed(toks, kv.BlockKeys{}, bs, 0))
		sum := 0
		for j := range p.ring {
			sum += p.ring[j].size()
		}
		if sum != p.bytes || p.bytes > reuseBudgetBytes {
			t.Fatalf("after %d requests the store accounts %d bytes (sum %d), budget %d", i+1, p.bytes, sum, reuseBudgetBytes)
		}
	}
	if len(p.ring) == 0 || len(p.ring) >= 64 {
		t.Fatalf("store holds %d requests, want a bounded non-empty number", len(p.ring))
	}

	var q prefixReuse
	turn := randTokens(rng, 40*bs)
	q.remember(hashed(turn, kv.BlockKeys{}, bs, 0))
	next := append(append([]int64(nil), turn...), randTokens(rng, 4*bs)...)
	r := &Request{Prompt: next}
	q.seed(r, bs, 0)
	if len(r.hashes) != 40 || len(q.ring) != 0 || q.bytes != 0 {
		t.Fatalf("successor reused %d blocks, left %d entries (%d bytes); want 40 blocks and the predecessor dropped", len(r.hashes), len(q.ring), q.bytes)
	}
}

// Appending to a request's own hashes after it was seeded must not change the stored request's
// hashes (the stored slice is shared up to its length only).
func TestSeededChainDoesNotWriteTheStoredChain(t *testing.T) {
	const bs = 4
	rng := rand.New(rand.NewSource(11))
	base := randTokens(rng, 6*bs)
	var p prefixReuse
	stored := hashed(base, kv.BlockKeys{}, bs, 0)
	want := append([]kv.BlockHash(nil), stored.hashes...)
	p.remember(stored)
	longer := append(append([]int64(nil), base[:3*bs]...), randTokens(rng, 5*bs)...)
	r := seeded(&p, longer, kv.BlockKeys{}, bs, 0)
	if len(r.hashes) != 8 {
		t.Fatalf("got %d hashes, want 8", len(r.hashes))
	}
	if !reflect.DeepEqual(stored.hashes, want) {
		t.Fatal("the stored request's hashes changed")
	}
}

// Requests that share no history are not worth storing: after the warm-up the store keeps one
// finished request in probeEvery, and a workload that starts to repeat itself is stored fully again.
func TestReuseStoresLessWhenNothingIsShared(t *testing.T) {
	const bs = 8
	rng := rand.New(rand.NewSource(5))
	var p prefixReuse
	stored := 0
	for i := 0; i < 1024; i++ {
		toks := randTokens(rng, 6*bs)
		r := seeded(&p, toks, kv.BlockKeys{}, bs, 0)
		before := len(p.ring)
		p.remember(r)
		if len(p.ring) > before {
			stored++
		}
	}
	if len(p.ring) > probeEntries {
		t.Fatalf("probing mode holds %d entries, want at most %d", len(p.ring), probeEntries)
	}
	if want := 1024/probeEvery + 1; stored > want {
		t.Fatalf("stored %d of 1024 unrelated requests, want at most %d", stored, want)
	}
	// sessions that extend their own history win, and the store is in use again
	history := randTokens(rng, 6*bs)
	wins := 0
	for i := 0; i < 400; i++ {
		history = append(history, randTokens(rng, 2*bs)...)
		r := &Request{Prompt: history}
		p.seed(r, bs, 0)
		if 2*len(r.hashes)*bs >= len(history) {
			wins++
		}
		r.updateHashes(bs, 0)
		p.remember(r)
	}
	if wins < 300 {
		t.Fatalf("a workload that extends its history took half its blocks from the store %d times of 400", wins)
	}
}
