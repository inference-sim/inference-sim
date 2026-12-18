// Original to blis-vllm.

package offloading

import (
	"math/rand"
	"testing"
)

// The tier benchmarks measure what the heap costs per step of a full tier: each step stores one
// chunk and evicts one, and every 100 steps a request finishes and touches 2,000 of the cached
// keys. BenchmarkTierChurnIndexed is the policy as it is; BenchmarkTierChurnLazy is vLLM's lazy
// heap, kept in lru_order_test.go as the reference the indexed heap is tested against.
const benchTier = 500000

func benchKey(i int) Key {
	h := make([]byte, 32)
	h[0], h[1], h[2], h[3] = byte(i), byte(i>>8), byte(i>>16), byte(i>>24)
	return makeKey(h, 0)
}

func BenchmarkTierChurnIndexed(b *testing.B) {
	p := newLRU()
	keys := make([]Key, 0, benchTier+b.N)
	for i := 0; i < benchTier; i++ {
		keys = append(keys, benchKey(i))
		p.insert(keys[i], &chunk{refCnt: 0, id: i}, nil)
	}
	rng := rand.New(rand.NewSource(1))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		p.evict(1, nil)
		k := benchKey(benchTier + i)
		keys = append(keys, k)
		p.insert(k, &chunk{refCnt: 0, id: benchTier + i}, nil)
		if i%100 == 0 {
			batch := make([]Key, 2000)
			for j := range batch {
				batch[j] = keys[rng.Intn(len(keys))]
			}
			p.updateRecency(batch)
		}
	}
}

func BenchmarkTierChurnLazy(b *testing.B) {
	p := newLazyLRU()
	a := newReqAccess(nextTestID())
	keys := make([]Key, 0, benchTier+b.N)
	for i := 0; i < benchTier; i++ {
		keys = append(keys, benchKey(i))
		p.insert(keys[i], &lazyChunk{refCnt: 0}, a)
	}
	rng := rand.New(rand.NewSource(1))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		p.evict(1, nil)
		k := benchKey(benchTier + i)
		keys = append(keys, k)
		p.insert(k, &lazyChunk{refCnt: 0}, a)
		if i%100 == 0 {
			batch := make([]Key, 2000)
			for j := range batch {
				batch[j] = keys[rng.Intn(len(keys))]
			}
			p.touch(batch)
		}
	}
}
