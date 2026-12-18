// Original to blis-vllm.

package offloading

import (
	"math/rand"
	"runtime"
	"testing"
)

func liveHeap() uint64 {
	runtime.GC()
	runtime.GC()
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	return m.HeapAlloc
}

// The tier-memory benchmarks run a long churn on a full tier (one chunk stored and one evicted a
// step, 2,000 cached keys touched every 100 steps, as BenchmarkTierChurn*) and report what the
// policy holds at the end: its heap entries per cached chunk, and the live heap it adds.
func BenchmarkTierMemoryIndexed(b *testing.B) {
	before := liveHeap()
	p := newLRU()
	func() { // the keys the churn draws on are dropped when it returns, so the live heap is the policy's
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
		b.StopTimer()
	}()
	b.ReportMetric(float64(p.heaps[0].Len())/float64(p.numEvictable), "entries/chunk")
	b.ReportMetric(float64(liveHeap()-before)/1e6, "MB-live")
	runtime.KeepAlive(p)
}

func BenchmarkTierMemoryLazy(b *testing.B) {
	before := liveHeap()
	p := newLazyLRU()
	a := newReqAccess(nextTestID())
	func() {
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
		b.StopTimer()
	}()
	b.ReportMetric(float64(len(p.items))/float64(p.numEvictable), "entries/chunk")
	b.ReportMetric(float64(p.peak)/float64(p.numEvictable), "peak-entries/chunk")
	b.ReportMetric(float64(p.pops)/float64(b.N), "pops/eviction")
	b.ReportMetric(float64(liveHeap()-before)/1e6, "MB-live")
	runtime.KeepAlive(p)
}
