// Original to blis-sglang.

package cache

import (
	"math/rand"
	"slices"
	"testing"
)

// The token allocator states a fresh pool as a run of slots and writes them out only when a free
// goes behind them. Whatever the order of allocations, frees, group frees and a sort-on-demand
// pool, it hands out the same slots in the same order as the free list written out in full.
func TestTokenAllocatorRunMatchesTheListWrittenOut(t *testing.T) {
	for _, needSort := range []bool{false, true} {
		for seed := int64(0); seed < 40; seed++ {
			rng := rand.New(rand.NewSource(seed))
			size := 1 + rng.Intn(200)
			a := NewTokenAllocator(size, nil, needSort)
			ref := make([]int64, size) // the original: the whole list, in order
			for i := range ref {
				ref[i] = int64(i + 1)
			}
			var refRelease []int64
			var held [][]int64
			for step := 0; step < 120; step++ {
				switch rng.Intn(3) {
				case 0, 1:
					n := rng.Intn(size/2 + 2)
					if needSort && n > len(ref) && len(refRelease) > 0 {
						ref = append(slices.Clone(ref), refRelease...)
						slices.Sort(ref)
						refRelease = nil
					}
					got, ok := a.Alloc(n)
					if want := n <= len(ref); ok != want {
						t.Fatalf("needSort=%v seed %d step %d: alloc %d ok=%v, want %v", needSort, seed, step, n, ok, want)
					}
					if ok {
						if !slices.Equal(got, ref[:n]) {
							t.Fatalf("needSort=%v seed %d step %d: alloc %d = %v, want %v", needSort, seed, step, n, got, ref[:n])
						}
						ref = ref[n:]
						held = append(held, got)
					}
				default:
					if len(held) == 0 {
						continue
					}
					i := rng.Intn(len(held))
					s := held[i]
					held = slices.Delete(held, i, i+1)
					a.Free(s)
					if needSort {
						refRelease = append(refRelease, s...)
					} else {
						ref = append(slices.Clone(ref), s...)
					}
				}
				if got, want := a.AvailableSize(), len(ref)+len(refRelease); got != want {
					t.Fatalf("needSort=%v seed %d step %d: available %d, want %d", needSort, seed, step, got, want)
				}
			}
		}
	}
}
