// Original to blis-vllm.

package kv

import (
	"math/rand"
	"reflect"
	"testing"
)

// A run whose prompt and output are stated apart (Output set) reports the same BlockStored and
// partial-entry events as the run with its tokens in one array, wherever the split falls: inside
// a block, on a block boundary, in the lookahead, before the first block or after the last.
func TestRunWithOutputStatedApartReportsTheSameEvents(t *testing.T) {
	for seed := int64(1); seed <= 60; seed++ {
		rng := rand.New(rand.NewSource(seed))
		blockSize := 2 + rng.Intn(5)
		nBlocks := 2 + rng.Intn(5)
		total := nBlocks*blockSize + rng.Intn(2*blockSize)
		tokens := make([]int64, total)
		for i := range tokens {
			tokens[i] = int64(rng.Intn(1000))
		}
		split := rng.Intn(total + 1)
		hashes := make([]BlockHash, nBlocks+1)
		for i := range hashes {
			hashes[i] = BlockHash{byte(i + 1)}
		}
		lookahead := rng.Intn(4)
		whole := StoredRun{Tokens: tokens, LoRA: "a", Keys: BlockKeys{}}
		parts := StoredRun{Tokens: tokens[:split], Output: tokens[split:], LoRA: "a", Keys: BlockKeys{}}

		events := func(run StoredRun) []Event {
			p := NewPool(2*nBlocks+4, true)
			p.EnableEvents()
			p.SetHashLookahead(lookahead)
			blocks := p.New(nBlocks)
			p.CacheFull(blocks, hashes, 0, nBlocks-1, run, blockSize)
			p.CacheFull(blocks, hashes, nBlocks-1, nBlocks, run, blockSize)
			pb := p.New(1)[0]
			p.CachePartialBlock(0, pb, hashes, blockSize*nBlocks, blockSize, run, false)
			return p.TakeEvents()
		}
		if a, b := events(whole), events(parts); !reflect.DeepEqual(a, b) {
			t.Fatalf("seed %d (block %d, %d tokens, split %d, lookahead %d): events differ\n whole %+v\n apart %+v", seed, blockSize, total, split, lookahead, a, b)
		}
		if want, got := whole.copyRange(1, total, nil), parts.copyRange(1, total, nil); !reflect.DeepEqual(want, got) {
			t.Fatalf("seed %d: copyRange differs", seed)
		}
	}
}
