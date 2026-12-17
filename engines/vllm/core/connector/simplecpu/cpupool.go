// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/block_pool.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/v1/core/kv_cache_utils.py (FreeKVCacheBlockQueue, BlockHashToBlockMap) at the same
// commit. The SimpleCPUOffloadConnector reuses vLLM's own core
// BlockPool for its host (CPU/disk) cache (manager.py:226@3b3ffc97: cpu_block_pool =
// cpu_coordinator.block_pool), so the host cache is a whole-block LRU with a free-block queue, not
// the chunk-granular policy of core/connector/offloading.

package simplecpu

import "fmt"

// Block is one host (CPU/disk) KV block (vllm/v1/core/kv_cache_utils.py KVCacheBlock@3b3ffc97): its
// id, whether it is the null block, its pin/reference count, and, when cached, its primary block
// hash and the token count that hash covers (block_hash_num_tokens).
type Block struct {
	ID        int
	isNull    bool
	ref       int
	hash      []byte
	numTokens int
	// Intrusive free-queue linkage (FreeKVCacheBlockQueue@3b3ffc97): prev/next within the LRU
	// doubly-linked list; inFree is whether the block currently sits in the queue.
	prev, next *Block
	inFree     bool
}

// IsNull reports whether the block is the null block (KVCacheBlock.is_null@3b3ffc97).
func (b *Block) IsNull() bool { return b.isNull }

// Hash is the block's primary block hash, nil when the block is not cached.
func (b *Block) Hash() []byte { return b.hash }

// BlockPool is vLLM's core BlockPool sized for the host cache. Block 0 is the null block and is
// never in the free queue (BlockPool.__init__ reserves it); free blocks form an LRU queue whose
// head is the least-recently freed (the next get_new_blocks / eviction target).
type BlockPool struct {
	blocks     []*Block
	head, tail *Block // free queue: head = LRU, tail = MRU
	numFree    int
	// cached is cached_block_hash_to_block.get_one_block: one block per block hash. A freed-but-not-
	// reused block stays cached (a prefix-cache hit) until get_new_blocks reuses its slot.
	cached map[string]*Block
	// events, when non-nil, collects BlockStored / BlockRemoved deltas (take_events); nil keeps a
	// run that publishes none byte-identical (INV-6).
	events *[]Event
}

// Event is one host KV cache event in the contract's form (BlockStored / BlockRemoved@3b3ffc97),
// location-only: the block hashes touched and whether they were removed. Medium (cpu/storage) is
// stamped by the scheduler from kv_event_medium.
type Event struct {
	Hashes  [][]byte
	Removed bool
}

// NewBlockPool builds a pool of numBlocks blocks (including the null block 0), with blocks 1..n-1
// free in id order.
func NewBlockPool(numBlocks int) *BlockPool {
	if numBlocks < 1 {
		numBlocks = 1
	}
	p := &BlockPool{blocks: make([]*Block, numBlocks), cached: map[string]*Block{}}
	p.blocks[0] = &Block{ID: 0, isNull: true}
	for i := 1; i < numBlocks; i++ {
		b := &Block{ID: i}
		p.blocks[i] = b
		p.pushTail(b)
	}
	return p
}

// Block returns the block with the given id.
func (p *BlockPool) Block(id int) *Block { return p.blocks[id] }

// GetNumFreeBlocks is get_num_free_blocks(): the free-queue length (the null block excluded).
func (p *BlockPool) GetNumFreeBlocks() int { return p.numFree }

// NumBlocks is the pool's total block count including the null block.
func (p *BlockPool) NumBlocks() int { return len(p.blocks) }

// pushTail appends a block at the MRU end of the free queue.
func (p *BlockPool) pushTail(b *Block) {
	b.prev, b.next, b.inFree = p.tail, nil, true
	if p.tail != nil {
		p.tail.next = b
	} else {
		p.head = b
	}
	p.tail = b
	p.numFree++
}

// pushHead prepends a block at the LRU/eviction end of the free queue (appendleft, evict_first).
func (p *BlockPool) pushHead(b *Block) {
	b.prev, b.next, b.inFree = nil, p.head, true
	if p.head != nil {
		p.head.prev = b
	} else {
		p.tail = b
	}
	p.head = b
	p.numFree++
}

// unlink removes a block from the free queue wherever it sits.
func (p *BlockPool) unlink(b *Block) {
	if !b.inFree {
		return
	}
	if b.prev != nil {
		b.prev.next = b.next
	} else {
		p.head = b.next
	}
	if b.next != nil {
		b.next.prev = b.prev
	} else {
		p.tail = b.prev
	}
	b.prev, b.next, b.inFree = nil, nil, false
	p.numFree--
}

// popHead removes and returns the LRU free block, or nil when the queue is empty.
func (p *BlockPool) popHead() *Block {
	b := p.head
	if b == nil {
		return nil
	}
	p.unlink(b)
	return b
}

// Touch is BlockPool.touch(blocks)@3b3ffc97: each block whose ref count is 0 leaves the free queue;
// every block's ref count is then incremented. Pinning keeps a block from being handed out or
// evicted while a transfer reads or writes it.
func (p *BlockPool) Touch(blocks []*Block) {
	for _, b := range blocks {
		if b == nil || b.isNull {
			continue
		}
		if b.ref == 0 {
			p.unlink(b)
		}
		b.ref++
	}
}

// GetNewBlocks is BlockPool.get_new_blocks(n)@3b3ffc97: pops n blocks from the free-queue head,
// evicting any cached hash the reused slot still holds (_maybe_evict_cached_block), and pins each
// at ref count 1. It panics when fewer than n are free, matching vLLM's assertion; callers size
// their requests against GetNumFreeBlocks first.
func (p *BlockPool) GetNewBlocks(n int) []*Block {
	if n > p.numFree {
		panic("simplecpu: get_new_blocks requested more than are free")
	}
	out := make([]*Block, 0, n)
	var removed [][]byte
	for i := 0; i < n; i++ {
		b := p.popHead()
		if b.hash != nil {
			if p.cached[string(b.hash)] == b {
				delete(p.cached, string(b.hash))
				removed = append(removed, b.hash)
			}
			b.hash, b.numTokens = nil, 0
		}
		b.ref = 1
		out = append(out, b)
	}
	p.recordRemoved(removed)
	return out
}

// FreeBlocks is BlockPool.free_blocks(blocks, evict_first)@3b3ffc97: each block's ref count drops by
// one and, on reaching zero, the block returns to the free queue — at the MRU tail by default, or
// at the LRU/eviction head when evict_first (a lazy store's GPU blocks, returned to the eviction
// end). The iterable's order is the caller's: freeing a prefix reversed ("tail first") makes the
// end of the prefix the eviction target before its start.
func (p *BlockPool) FreeBlocks(blocks []*Block, evictFirst bool) {
	for _, b := range blocks {
		if b == nil || b.isNull {
			continue
		}
		if b.ref == 0 {
			// vLLM's BlockPool.free_blocks decrements unconditionally and assumes a positive ref
			// count (block_pool.py:804-845@3b3ffc97); a free of a block already at zero is a double
			// free in the caller. Fail loud, as the sibling kv.Pool does, rather than silently clamp.
			panic(fmt.Sprintf("simplecpu: freeing block %d at ref count 0 (a double free)", b.ID))
		}
		b.ref--
		if b.ref == 0 && !b.inFree {
			if evictFirst {
				p.pushHead(b)
			} else {
				p.pushTail(b)
			}
		}
	}
}

// InsertBlockHash is BlockPool._insert_block_hash(hash, block, num_tokens)@3b3ffc97: the block
// becomes the cached copy for the hash, recording the token count the hash covers.
func (p *BlockPool) InsertBlockHash(hash []byte, b *Block, numTokens int) {
	h := append([]byte(nil), hash...)
	b.hash, b.numTokens = h, numTokens
	p.cached[string(h)] = b
	p.recordStored([][]byte{h})
}

// GetOneBlock is cached_block_hash_to_block.get_one_block(hash)@3b3ffc97: the cached block for the
// hash, or nil.
func (p *BlockPool) GetOneBlock(hash []byte) *Block { return p.cached[string(hash)] }

// FindLongestCacheHit is the host coordinator's find_longest_cache_hit for one full-attention group
// (manager.py:412-414@3b3ffc97): the longest run of consecutive cached block hashes from the start
// of hashes, capped to whole blocks within maxHitLen tokens. It returns the hit blocks, the hit
// length in tokens, and num_uncached (0 for this single full-attention model; hybrid/sparse groups
// are oracle-gated). The caller pins the returned blocks.
//
// NOTE: multi-group (hybrid) and sparse-retention matching are not modelled here; the oracle drives
// vLLM's real KVCacheCoordinator for those (see oracle/run_simplecpu.py).
func (p *BlockPool) FindLongestCacheHit(hashes [][]byte, maxHitLen, blockSize int) (blocks []*Block, hitLen, numUncached int) {
	if blockSize <= 0 {
		return nil, 0, 0
	}
	maxBlocks := maxHitLen / blockSize
	for _, h := range hashes {
		if len(blocks) >= maxBlocks {
			break
		}
		b := p.cached[string(h)]
		if b == nil {
			break
		}
		blocks = append(blocks, b)
	}
	return blocks, len(blocks) * blockSize, 0
}

// ResetPrefixCache is BlockPool.reset_prefix_cache()@3b3ffc97: refused (false) while any block is
// pinned (ref > 0); otherwise the cache index is cleared and every block's hash dropped.
func (p *BlockPool) ResetPrefixCache() bool {
	for _, b := range p.blocks {
		if b.ref > 0 {
			return false
		}
	}
	for _, b := range p.blocks {
		b.hash, b.numTokens = nil, 0
	}
	p.cached = map[string]*Block{}
	return true
}

// FreeNode is one free-queue block as the lazy store walks it (free_block_queue.iter_blocks_after):
// its id, primary hash and null flag.
type FreeNode struct {
	ID     int
	Hash   []byte
	IsNull bool
}

// IterFreeBlocks lists the free queue head-to-tail (LRU first), as _prepare_lazy_store_specs walks
// it from the eviction end (manager.py:661@3b3ffc97, free_queue.iter_blocks_after(None)).
func (p *BlockPool) IterFreeBlocks() []FreeNode {
	out := make([]FreeNode, 0, p.numFree)
	for b := p.head; b != nil; b = b.next {
		out = append(out, FreeNode{ID: b.ID, Hash: b.hash, IsNull: b.isNull})
	}
	return out
}

// freeQueueIDs is a test helper: the free-queue block ids head-to-tail.
func (p *BlockPool) freeQueueIDs() []int {
	var out []int
	for b := p.head; b != nil; b = b.next {
		out = append(out, b.ID)
	}
	return out
}

// EnableEvents starts recording the host cache's KV events (idempotent).
func (p *BlockPool) EnableEvents() {
	if p.events == nil {
		p.events = &[]Event{}
	}
}

func (p *BlockPool) recordStored(hashes [][]byte) {
	if p.events != nil && len(hashes) > 0 {
		*p.events = append(*p.events, Event{Hashes: hashes})
	}
}

func (p *BlockPool) recordRemoved(hashes [][]byte) {
	if p.events != nil && len(hashes) > 0 {
		*p.events = append(*p.events, Event{Hashes: hashes, Removed: true})
	}
}

// TakeEvents drains the host cache's events since the last call (take_events); nil when off.
func (p *BlockPool) TakeEvents() []Event {
	if p.events == nil {
		return nil
	}
	out := *p.events
	*p.events = nil
	return out
}
