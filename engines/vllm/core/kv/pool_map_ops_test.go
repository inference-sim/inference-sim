// Original to blis-vllm.

package kv

import (
	"bytes"
	"math/rand"
	"reflect"
	"testing"
)

// refCache is the prefix-cache map as the pool kept it before its operations were reduced to one
// lookup each: the cache keyed by the hash with its group, a block's hashes in the block, and the
// events of removals. The pool must give the same answers and leave the same map, block hashes and
// events after any sequence of inserts, evictions and lookups.
type refCache struct {
	cached map[string][]*Block
	events []Event
}

func (r *refCache) holds(h []byte, b *Block) bool {
	for _, x := range r.cached[string(h)] {
		if x == b {
			return true
		}
	}
	return false
}

func (r *refCache) insert(h []byte, b *Block, tokens int) {
	if bytes.Equal(b.Hash, h) || r.holds(h, b) {
		return
	}
	if b.Hash == nil {
		b.Hash, b.HashTokens = h, tokens
	} else {
		b.extra = append(b.extra, h)
	}
	r.cached[string(h)] = append(r.cached[string(h)], b)
}

func (r *refCache) evict(b *Block) bool {
	if b.Hash == nil {
		return false
	}
	for _, h := range append([][]byte{b.Hash}, b.extra...) {
		k := string(h)
		bs := r.cached[k]
		found := false
		for i, x := range bs {
			if x == b {
				bs = append(bs[:i], bs[i+1:]...)
				found = true
				break
			}
		}
		if len(bs) == 0 {
			delete(r.cached, k)
		} else {
			r.cached[k] = bs
		}
		if found {
			n := len(h) - 4
			r.events = append(r.events, Event{Removed: true, Hashes: []BlockHash{append(BlockHash(nil), h[:n]...)},
				Group: uint32(h[n])<<24 | uint32(h[n+1])<<16 | uint32(h[n+2])<<8 | uint32(h[n+3])})
		}
	}
	b.Hash, b.HashTokens, b.extra = nil, 0, nil
	return true
}

func (r *refCache) cachedIn(h BlockHash, g uint32) *Block {
	if bs := r.cached[string(WithGroup(h, g))]; len(bs) > 0 {
		return bs[0]
	}
	return nil
}

// indexOf names a block by its position so two pools of different blocks compare.
func indexOf(blocks []*Block, b *Block) int {
	for i, x := range blocks {
		if x == b {
			return i
		}
	}
	return -1
}

func TestPoolMapOperationsMatchTheReference(t *testing.T) {
	for seed := int64(1); seed <= 40; seed++ {
		rng := rand.New(rand.NewSource(seed))
		p := NewPool(40, true)
		p.EnableEvents()
		ref := &refCache{cached: map[string][]*Block{}}
		const n = 12
		pb, rb := make([]*Block, n), make([]*Block, n)
		for i := range pb {
			pb[i], rb[i] = &Block{ID: i}, &Block{ID: i}
		}
		// hashes of 32 bytes, several blocks sharing one, in up to three groups; a longer one too
		hash := func() []byte {
			h := make([]byte, 32)
			h[0] = byte(rng.Intn(6))
			if rng.Intn(15) == 0 {
				h = append(h, make([]byte, 40)...) // longer than the lookup's stack buffer
				h[33] = byte(rng.Intn(3))
			}
			return h
		}
		for step := 0; step < 3000; step++ {
			i := rng.Intn(n)
			switch rng.Intn(5) {
			case 0, 1, 2:
				h := WithGroup(hash(), uint32(rng.Intn(3)))
				tok := 16 * (1 + rng.Intn(9))
				p.insert(append([]byte(nil), h...), pb[i], tok)
				ref.insert(append([]byte(nil), h...), rb[i], tok)
			case 3:
				if got, want := p.evict(pb[i]), ref.evict(rb[i]); got != want {
					t.Fatalf("seed %d step %d: evict = %v, reference %v", seed, step, got, want)
				}
			default:
				h := hash()
				g := uint32(rng.Intn(3))
				if indexOf(pb, p.CachedIn(h, g)) != indexOf(rb, ref.cachedIn(h, g)) {
					t.Fatalf("seed %d step %d: CachedIn differs", seed, step)
				}
			}
			if len(p.cached) != len(ref.cached) {
				t.Fatalf("seed %d step %d: %d cached hashes, reference %d", seed, step, len(p.cached), len(ref.cached))
			}
			for k, bs := range ref.cached {
				var want, got []int
				for _, b := range bs {
					want = append(want, indexOf(rb, b))
				}
				for _, b := range p.cached[k] {
					got = append(got, indexOf(pb, b))
				}
				if !reflect.DeepEqual(want, got) {
					t.Fatalf("seed %d step %d: hash %x holds blocks %v, reference %v", seed, step, []byte(k), got, want)
				}
			}
			for j := range pb {
				if !bytes.Equal(pb[j].Hash, rb[j].Hash) || pb[j].HashTokens != rb[j].HashTokens || !reflect.DeepEqual(pb[j].extra, rb[j].extra) {
					t.Fatalf("seed %d step %d: block %d has hashes %x %v, reference %x %v", seed, step, j, pb[j].Hash, pb[j].extra, rb[j].Hash, rb[j].extra)
				}
			}
		}
		if got := p.TakeEvents(); !reflect.DeepEqual(got, ref.events) {
			t.Fatalf("seed %d: %d removal events, reference %d, or they differ", seed, len(got), len(ref.events))
		}
	}
}

// A lookup of a cached hash allocates nothing, for hashes that fit the lookup's stack buffer.
func TestCachedInDoesNotAllocate(t *testing.T) {
	p := NewPool(8, true)
	b := &Block{ID: 1}
	h := make([]byte, 32)
	h[0] = 7
	p.insert(WithGroup(h, 2), b, 16)
	if p.CachedIn(h, 2) != b {
		t.Fatal("cached block not found")
	}
	if n := testing.AllocsPerRun(100, func() { p.CachedIn(h, 2) }); n != 0 {
		t.Fatalf("CachedIn allocates %v times per lookup, want 0", n)
	}
}

// benchPool is a pool whose cache map holds 500,000 hashes, as in a replay with a large KV pool.
func benchPool(b *testing.B) (*Pool, [][]byte) {
	const n = 500000
	p := NewPool(n+1, true)
	hs := make([][]byte, n)
	blocks := p.New(n)
	for i := range hs {
		h := make([]byte, 32)
		h[0], h[1], h[2], h[3] = byte(i), byte(i>>8), byte(i>>16), byte(i>>24)
		hs[i] = h
		p.insert(WithGroup(h, 0), blocks[i], 16)
	}
	b.ResetTimer()
	return p, hs
}

func BenchmarkPoolCachedIn(b *testing.B) {
	p, hs := benchPool(b)
	for i := 0; i < b.N; i++ {
		p.CachedIn(hs[(i*7919)%len(hs)], 0)
	}
}

// BenchmarkPoolReplaceHash evicts a block and caches it under a new hash, as every new block of a
// replay does.
func BenchmarkPoolReplaceHash(b *testing.B) {
	p, hs := benchPool(b)
	blocks := make([]*Block, len(hs))
	for i, h := range hs {
		blocks[i] = p.CachedIn(h, 0)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		blk := blocks[(i*7919)%len(blocks)]
		p.evict(blk)
		h := make([]byte, 36)
		h[0], h[1], h[2], h[3] = byte(i), byte(i>>8), byte(i>>16), 0xEE
		p.insert(h, blk, 16)
	}
}
