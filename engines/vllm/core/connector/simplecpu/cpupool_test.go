// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

package simplecpu

import (
	"reflect"
	"testing"
)

func hashOf(b byte) []byte { return []byte{b} }

// ids returns the block ids of a slice, for comparison.
func ids(bs []*Block) []int {
	out := make([]int, len(bs))
	for i, b := range bs {
		out[i] = b.ID
	}
	return out
}

// TestBlockPoolNullAndFreeCount: block 0 is the null block and is never free
// (vllm/v1/core/block_pool.py BlockPool.__init__@3b3ffc97; get_num_free_blocks).
func TestBlockPoolNullAndFreeCount(t *testing.T) {
	p := NewBlockPool(4)
	if got := p.GetNumFreeBlocks(); got != 3 {
		t.Fatalf("free blocks = %d, want 3 (null reserved)", got)
	}
	if !p.Block(0).IsNull() {
		t.Fatalf("block 0 should be the null block")
	}
}

// TestGetNewBlocksPopsHeadLRU: get_new_blocks pops the free-queue head, the least-recently freed
// (BlockPool.get_new_blocks@3b3ffc97). A fresh pool hands out ids in order.
func TestGetNewBlocksPopsHeadLRU(t *testing.T) {
	p := NewBlockPool(4)
	got := p.GetNewBlocks(2)
	if !reflect.DeepEqual(ids(got), []int{1, 2}) {
		t.Fatalf("got ids %v, want [1 2]", ids(got))
	}
	if p.GetNumFreeBlocks() != 1 {
		t.Fatalf("free = %d, want 1", p.GetNumFreeBlocks())
	}
	for _, b := range got {
		if b.ref != 1 {
			t.Fatalf("block %d ref = %d, want 1", b.ID, b.ref)
		}
	}
}

// TestFreeBlocksAppendOrder exercises the POOL primitive only: free_blocks appends freed blocks to
// the queue tail in the iterable's order (BlockPool.free_blocks@3b3ffc97). The SCHEDULER's
// tail-first requeue (freeing a prefix reversed so its end is evicted first) is tested against the
// scheduler path in TestRequeueCPUPrefixTailFirst / TestLoadCleanupFreesTailFirst (simplecpu_test.go)
// — this test does not stand in for that, since it reverses the slice itself.
func TestFreeBlocksAppendOrder(t *testing.T) {
	p := NewBlockPool(5) // ids 1..4 free
	// Allocate three as a prefix [1,2,3].
	blocks := p.GetNewBlocks(3)
	// Requeue tail-first: free in reversed order [3,2,1]. Head of the free queue (next to be
	// reused/evicted) must then be block 3 (the prefix END), then 2, then 1.
	rev := []*Block{blocks[2], blocks[1], blocks[0]}
	p.FreeBlocks(rev, false)
	order := p.freeQueueIDs()
	// block 4 was never allocated and sits at the head (freed first at construction).
	if !reflect.DeepEqual(order, []int{4, 3, 2, 1}) {
		t.Fatalf("free-queue order = %v, want [4 3 2 1] (tail-first requeue)", order)
	}
}

// TestFreeEvictFirstPrependsHead: free_blocks(evict_first=True) returns blocks to the eviction end
// (head), so a lazy store's GPU blocks are evicted next (manager.py:1236-1239, evict_first=lazy).
func TestFreeEvictFirstPrependsHead(t *testing.T) {
	p := NewBlockPool(4)   // ids 1..3 free, order [1,2,3]
	b := p.GetNewBlocks(1) // takes 1; free [2,3]
	p.FreeBlocks(b, true)  // evict_first -> prepend head
	if order := p.freeQueueIDs(); !reflect.DeepEqual(order, []int{1, 2, 3}) {
		t.Fatalf("evict_first order = %v, want [1 2 3]", order)
	}
}

// TestTouchPinsFreeBlock: touch removes a free block from the eviction queue and bumps ref
// (BlockPool.touch@3b3ffc97). A touched block is no longer handed out by get_new_blocks.
func TestTouchPinsFreeBlock(t *testing.T) {
	p := NewBlockPool(4) // free [1,2,3]
	p.Touch([]*Block{p.Block(2)})
	if p.GetNumFreeBlocks() != 2 {
		t.Fatalf("free = %d, want 2 after touch", p.GetNumFreeBlocks())
	}
	if order := p.freeQueueIDs(); !reflect.DeepEqual(order, []int{1, 3}) {
		t.Fatalf("free order = %v, want [1 3]", order)
	}
	// get_new_blocks must skip the pinned block.
	got := p.GetNewBlocks(2)
	if !reflect.DeepEqual(ids(got), []int{1, 3}) {
		t.Fatalf("got %v, want [1 3] (pinned 2 skipped)", ids(got))
	}
}

// TestInsertAndEvictCachedBlock: a freed-but-cached block is a prefix-cache hit until get_new_blocks
// reuses its slot, which evicts its hash (_maybe_evict_cached_block@3b3ffc97).
func TestInsertAndEvictCachedBlock(t *testing.T) {
	p := NewBlockPool(3) // free [1,2]
	b := p.GetNewBlocks(1)[0]
	p.InsertBlockHash(hashOf('a'), b, 16)
	p.FreeBlocks([]*Block{b}, false) // ref->0, stays cached, free [2,1]
	if p.GetOneBlock(hashOf('a')) == nil {
		t.Fatalf("hash 'a' should still be a cache hit while freed")
	}
	// Drain both free blocks; reusing block 1 evicts hash 'a'.
	p.GetNewBlocks(2)
	if p.GetOneBlock(hashOf('a')) != nil {
		t.Fatalf("hash 'a' should be evicted once its block is reused")
	}
}

// TestFindLongestCacheHit: consecutive cached hashes, capped by max_hit_len, whole blocks only
// (cpu_coordinator.find_longest_cache_hit, manager.py:412-414@3b3ffc97).
func TestFindLongestCacheHit(t *testing.T) {
	p := NewBlockPool(6) // free 1..5
	// Cache three consecutive hashes a,b,c onto blocks 1,2,3.
	bs := p.GetNewBlocks(3)
	p.InsertBlockHash(hashOf('a'), bs[0], 16)
	p.InsertBlockHash(hashOf('b'), bs[1], 16)
	p.InsertBlockHash(hashOf('c'), bs[2], 16)

	t.Run("full consecutive hit", func(t *testing.T) {
		blks, hitLen, _ := p.FindLongestCacheHit([][]byte{hashOf('a'), hashOf('b'), hashOf('c')}, 1000, 16)
		if hitLen != 48 || len(blks) != 3 {
			t.Fatalf("hit = (%d blocks, len %d), want (3, 48)", len(blks), hitLen)
		}
	})
	t.Run("stops at first miss", func(t *testing.T) {
		blks, hitLen, _ := p.FindLongestCacheHit([][]byte{hashOf('a'), hashOf('z'), hashOf('c')}, 1000, 16)
		if hitLen != 16 || len(blks) != 1 {
			t.Fatalf("hit = (%d, %d), want (1, 16)", len(blks), hitLen)
		}
	})
	t.Run("capped by max_hit_len whole blocks", func(t *testing.T) {
		// max_hit_len 40 => floor to 2 whole blocks of 16 = 32.
		blks, hitLen, _ := p.FindLongestCacheHit([][]byte{hashOf('a'), hashOf('b'), hashOf('c')}, 40, 16)
		if hitLen != 32 || len(blks) != 2 {
			t.Fatalf("hit = (%d, %d), want (2, 32)", len(blks), hitLen)
		}
	})
}

// TestResetPrefixCache: refused while any block is pinned, clears the cache when idle
// (BlockPool.reset_prefix_cache@3b3ffc97).
func TestResetPrefixCache(t *testing.T) {
	p := NewBlockPool(3)
	b := p.GetNewBlocks(1)[0]
	p.InsertBlockHash(hashOf('a'), b, 16)
	if p.ResetPrefixCache() {
		t.Fatalf("reset should be refused while a block is pinned")
	}
	p.FreeBlocks([]*Block{b}, false)
	if !p.ResetPrefixCache() {
		t.Fatalf("reset should succeed once idle")
	}
	if p.GetOneBlock(hashOf('a')) != nil {
		t.Fatalf("cache should be empty after reset")
	}
}
