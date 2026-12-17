// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/block_pool.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/v1/core/kv_cache_utils.py (KVCacheBlock, FreeKVCacheBlockQueue).

package kv

import (
	"bytes"
	"fmt"
)

// Block is one KV block: vLLM's KVCacheBlock (kv_cache_utils.py:159-214@3b3ffc97). A block's ID
// is an allocator detail; what a block holds is its hash and reference count.
type Block struct {
	ID     int
	RefCnt int
	// Hash is set while the block is a full, cached prefix block, nil otherwise. It is the
	// block hash with its KV cache group ID appended as 4 big-endian bytes, as vLLM keys
	// its cache (make_block_hash_with_group_id, kv_cache_utils.py:58-68@3b3ffc97).
	Hash []byte
	// HashTokens is the prefix length Hash covers: a full block's end, or inside the block for a
	// partial entry (block_hash_num_tokens, kv_cache_utils.py:176-200@3b3ffc97). Valid while
	// Hash is set.
	HashTokens int
	// extra holds the further hash keys that also reach this block, which a partial entry adds
	// to a block that already has a primary hash (cached_block_hashes_by_block,
	// block_pool.py:151-153@3b3ffc97).
	extra [][]byte
	// Null marks the pool's reserved null block, which never holds KV.
	Null bool

	prev, next *Block
	// in is the free queue that holds the block, nil when it is in none.
	in *freeQueue
}

// Pool is vLLM's BlockPool (block_pool.py:107-953@3b3ffc97) for one KV cache group with prefix
// caching: a fixed set of blocks, a free queue ordered for eviction, and the map from a
// cached block's hash to the blocks that hold it.
type Pool struct {
	numBlocks int
	free      freeQueue
	cached    map[string][]*Block // hash -> blocks holding it, in insertion order
	caching   bool
	null      *Block
	// events, when non-nil, collects the KV cache events vLLM's BlockPool queues
	// (kv_event_queue, block_pool.py:168@3b3ffc97) until TakeEvents.
	events *[]Event
	// hashLookahead is the pool's num_hash_lookahead_tokens (SetHashLookahead).
	hashLookahead int
}

// Event is one KV cache event (vllm/distributed/kv_events.py:59-148@3b3ffc97), by content.
type Event struct {
	// Removed distinguishes BlockRemoved (true) from BlockStored.
	Removed bool
	// Hashes are the block hashes, without the group suffix.
	Hashes []BlockHash
	// Parent is BlockStored's parent_block_hash: the hash before the first stored block, nil
	// for a run starting at the prompt's first block.
	Parent BlockHash
	// Tokens are BlockStored's token_ids: the stored blocks' tokens.
	Tokens []int64
	// BlockSize is BlockStored's block_size.
	BlockSize int
	// LoRA is BlockStored's lora_name, "" for the base model.
	LoRA string
	// Group is the event's group_idx: the KV cache group whose blocks it reports.
	Group uint32
	// Lookahead is BlockStored's lookahead_token_ids (vLLM 3b3ffc97,
	// vllm/distributed/kv_events.py:59-101@3b3ffc97): for each stored block, the tokens after it
	// that its hash covers, all_token_ids[block_end : block_end + num_hash_lookahead_tokens]
	// (get_lookahead_token_ids, vllm/v1/core/block_pool.py:341-344@3b3ffc97), fewer where the request has not
	// reached them. It is nil when the pool hashes no lookahead. BlockStored's extra_keys, which
	// cover the block and its lookahead (generate_event_extra_keys, block_pool.py:331-339@3b3ffc97), are not reported:
	// the LoRA and cache-salt keys this port models do not depend on the window.
	Lookahead [][]int64
	// LoRAID is BlockStored's lora_id, the adapter's lora_int_id; 0 for the base model.
	LoRAID int
	// Extra are the extra keys that keyed each stored block's hash, one entry per hash: the
	// LoRA key on every block and the cache salt on the request's first block
	// (BlockKeys.ExtraFor). A nil entry is a block with none.
	Extra [][]ExtraKey
}

// EnableEvents makes the pool record KV cache events (enable_kv_cache_events). Turning them on
// again keeps the events not yet taken.
func (p *Pool) EnableEvents() {
	if p.events == nil {
		p.events = &[]Event{}
	}
}

// TakeEvents returns the events since the last call (take_events, block_pool.py:942-953@3b3ffc97).
func (p *Pool) TakeEvents() []Event {
	if p.events == nil {
		return nil
	}
	out := *p.events
	*p.events = nil
	return out
}

// NewPool builds a pool of numBlocks blocks. Block 0 becomes the null block, as vLLM pops
// the first free block for it (block_pool.py:164-165@3b3ffc97), so numBlocks-1 can hold KV.
func NewPool(numBlocks int, enableCaching bool) *Pool {
	if numBlocks < 1 {
		panic(fmt.Sprintf("kv: a pool needs at least one block, got %d", numBlocks))
	}
	p := &Pool{numBlocks: numBlocks, cached: map[string][]*Block{}, caching: enableCaching}
	p.free.init(numBlocks)
	p.null = p.free.popLeft()
	p.null.Null = true
	return p
}

// NumBlocks is the pool's total block count, including the null block.
func (p *Pool) NumBlocks() int { return p.numBlocks }

// NumFree is get_num_free_blocks (block_pool.py:910-917@3b3ffc97).
func (p *Pool) NumFree() int { return p.free.n }

// NumCached is how many blocks hold a cached prefix hash: what the published stores less the
// published removals hold (KV events).
func (p *Pool) NumCached() int {
	n := 0
	for _, bs := range p.cached {
		n += len(bs)
	}
	return n
}

// Usage is get_usage (block_pool.py:929-940@3b3ffc97): one minus the free share of the blocks that
// can hold KV, the null block excluded.
func (p *Pool) Usage() float64 {
	total := p.numBlocks - 1
	if total == 0 {
		return 0
	}
	return 1 - float64(p.free.n)/float64(total)
}

// Cached returns the first block caching hash in group 0, or nil (get_cached_block,
// block_pool.py:175-201@3b3ffc97, for one group).
func (p *Pool) Cached(h BlockHash) *Block { return p.CachedIn(h, 0) }

// CachedIn returns the first block caching hash in KV cache group g, or nil.
func (p *Pool) CachedIn(h BlockHash, g uint32) *Block {
	// The key is built in a stack buffer when it fits: a map lookup by string(bytes) copies
	// nothing, so a lookup allocates nothing (WithGroup would allocate the key every call).
	var buf [64]byte
	key := append(append(buf[:0], h...), byte(g>>24), byte(g>>16), byte(g>>8), byte(g))
	if bs := p.cached[string(key)]; len(bs) > 0 {
		return bs[0]
	}
	return nil
}

// New takes n blocks from the free queue's head, evicting any cached hash they still hold
// (get_new_blocks, block_pool.py:673-714@3b3ffc97). It panics if fewer than n are free: a caller
// checks first, as vLLM's does.
func (p *Pool) New(n int) []*Block {
	if n > p.free.n {
		panic(fmt.Sprintf("kv: cannot get %d free blocks from a pool with %d free", n, p.free.n))
	}
	out := make([]*Block, 0, n)
	for i := 0; i < n; i++ {
		b := p.free.popLeft()
		if p.caching {
			p.evict(b)
		}
		if b.RefCnt != 0 {
			panic(fmt.Sprintf("kv: free block %d has ref count %d", b.ID, b.RefCnt))
		}
		b.RefCnt++
		out = append(out, b)
	}
	return out
}

// Touch takes a reference on prefix-hit blocks, removing a free one from the free queue
// (touch, block_pool.py:780-798@3b3ffc97). The null block is skipped: its count is not
// maintained (block_pool.py:162-165, 790-791@3b3ffc97).
func (p *Pool) Touch(bs []*Block) {
	for _, b := range bs {
		if b.Null {
			continue
		}
		if b.RefCnt == 0 {
			p.free.remove(b)
		}
		b.RefCnt++
	}
}

// Free drops one reference from each block, in the order given, which is eviction
// priority: a block that becomes free without a cached hash goes to the free queue's head
// (evicted first), one with a hash to its tail (free_blocks, block_pool.py:804-845@3b3ffc97). Each
// block must hold a reference: vLLM's free_blocks assumes it and checks nothing, and freeing
// a free block (a double free in a caller) would leave a negative count and a block both free
// and queued, so it panics here, before any block changes, instead of corrupting the pool.
func (p *Pool) Free(ordered []*Block) { p.freeOrdered(ordered, false) }

// freeOrdered is free_blocks(ordered_blocks, evict_first) (block_pool.py:804-845@3b3ffc97): with
// evict_first, a freed cached block also goes to the front of the queue (evicted before other
// cached blocks), for a block another tier already holds — the lazy KV-offload store's returned
// GPU blocks (FreeEvictFirst). evict_first false is Free's own behaviour, unchanged.
func (p *Pool) freeOrdered(ordered []*Block, evictFirst bool) {
	// Check every block before changing any, so a refused call leaves the pool as it was: a
	// block listed more times than it holds references is refused as a whole.
	held := make(map[*Block]int, len(ordered))
	for _, b := range ordered {
		if b.Null {
			continue
		}
		held[b]++
		if held[b] > b.RefCnt {
			panic(fmt.Sprintf("kv: freeing block %d more times than its %d reference(s)", b.ID, b.RefCnt))
		}
	}
	var first, last []*Block
	for _, b := range ordered {
		if b.Null { // never pooled; its count is not maintained (block_pool.py:823-824@3b3ffc97)
			continue
		}
		b.RefCnt--
		if b.RefCnt == 0 {
			if b.Hash == nil || !p.caching || evictFirst {
				first = append(first, b)
			} else {
				last = append(last, b)
			}
		}
	}
	p.free.prependN(first)
	p.free.appendN(last)
}

// FreeEvictFirst is free_blocks(ordered, evict_first=True): the freed blocks go to the eviction
// end of the queue even when cached, because another tier already holds their contents. The KV
// offload connector's lazy store returns the GPU blocks it offloaded this way
// (vllm/v1/simple_kv_offload/manager.py:1133-1239@3b3ffc97).
func (p *Pool) FreeEvictFirst(ordered []*Block) { p.freeOrdered(ordered, true) }

// Deprioritize is deprioritize_blocks (block_pool.py:743-755@3b3ffc97): the free blocks among bs
// move, in order, ahead of the blocks freed with a cached hash, so they are evicted after the
// uncached free blocks but before the normally cached ones. A held block, or one not in the free
// queue, is left alone.
func (p *Pool) Deprioritize(bs []*Block) {
	var moved []*Block
	for _, b := range bs {
		if b.RefCnt == 0 && b.in == &p.free {
			p.free.remove(b)
			moved = append(moved, b)
		}
	}
	p.free.insertBeforeCached(moved)
}

// StoredRun is what a BlockStored event reports about the request whose blocks are cached.
type StoredRun struct {
	// Tokens are the request's tokens (prompt then output), at least through numFull blocks. When
	// Output is set they are the prompt only and the output follows them, so a caller states the
	// request's tokens without copying them.
	Tokens []int64
	// Output is the request's output tokens, which follow Tokens; nil when Tokens holds all of them.
	Output []int64
	// LoRA is the request's adapter name, "" for the base model.
	LoRA string
	// LoRAID is the adapter's lora_int_id, 0 for the base model.
	LoRAID int
	// Keys are the request's hash keys, whose extra keys a BlockStored event reports per block.
	Keys BlockKeys
	// NumPromptTokens is request.num_prompt_tokens, which a Mamba align group reads to place its
	// prefill checkpoint (_is_prefill_chunk and _select_prefill_checkpoint,
	// single_type_kv_cache_manager.py:2194-2250@3b3ffc97); no event reports it.
	NumPromptTokens int
	// SharedPrefixBoundary is request.shared_prefix_boundary, read by a Mamba align group.
	SharedPrefixBoundary int
}

// SetHashLookahead sets the pool's num_hash_lookahead_tokens, n >= 0: the tokens after each block
// its hash covers, which each BlockStored event then reports per block (Event.Lookahead). vLLM's
// BlockPool takes it from the Scheduler (vllm/v1/core/sched/scheduler.py:382-393@3b3ffc97).
func (p *Pool) SetHashLookahead(n int) {
	if n < 0 {
		panic(fmt.Sprintf("kv: a negative hash lookahead %d", n))
	}
	p.hashLookahead = n
}

// lookaheadAfter is get_lookahead_token_ids (block_pool.py:341-344@3b3ffc97): the run's tokens from
// end, at most hashLookahead of them.
func (p *Pool) lookaheadAfter(run StoredRun, end int) []int64 {
	if end >= run.numTokens() {
		return []int64{}
	}
	return run.copyRange(end, min(end+p.hashLookahead, run.numTokens()), []int64{})
}

// numTokens is how many tokens the run holds, prompt and output together.
func (r StoredRun) numTokens() int { return len(r.Tokens) + len(r.Output) }

// copyRange appends the run's tokens from from to to, as if Tokens and Output were one array, to dst.
func (r StoredRun) copyRange(from, to int, dst []int64) []int64 {
	if from < len(r.Tokens) {
		dst = append(dst, r.Tokens[from:min(to, len(r.Tokens))]...)
	}
	if to > len(r.Tokens) {
		dst = append(dst, r.Output[max(from, len(r.Tokens))-len(r.Tokens):to-len(r.Tokens)]...)
	}
	return dst
}

// CacheFull records blocks[numCached:numFull] as cached under their hashes in KV cache
// group 0 (cache_full_blocks, block_pool.py:203-329@3b3ffc97), and with events on, queues one
// BlockStored event for the run (block_pool.py:280-329@3b3ffc97).
func (p *Pool) CacheFull(blocks []*Block, hashes []BlockHash, numCached, numFull int, run StoredRun, blockSize int) {
	p.CacheFullIn(0, blocks, hashes, numCached, numFull, run, blockSize)
}

// CacheFullIn is CacheFull in KV cache group g. A null block (a sliding window's freed slot)
// is skipped, its hash neither cached nor reported (block_pool.py:252-257, 301-303@3b3ffc97).
func (p *Pool) CacheFullIn(g uint32, blocks []*Block, hashes []BlockHash, numCached, numFull int, run StoredRun, blockSize int) {
	p.CacheFullMaskedIn(g, blocks, hashes, numCached, numFull, run, blockSize, nil)
}

// CacheFullMaskedIn is CacheFullIn with cache_full_blocks' block_mask (block_pool.py:241-257@3b3ffc97):
// a block whose mask entry is false is skipped like a null one. A nil mask caches every block.
func (p *Pool) CacheFullMaskedIn(g uint32, blocks []*Block, hashes []BlockHash, numCached, numFull int, run StoredRun,
	blockSize int, mask []bool) {
	var stored []BlockHash
	var lookahead [][]int64
	if p.events != nil && p.hashLookahead > 0 {
		lookahead = [][]int64{}
	}
	for i := numCached; i < numFull; i++ {
		b := blocks[i]
		if b.Null || mask != nil && !mask[i-numCached] {
			continue
		}
		if b.Hash != nil {
			p.evict(b)
		}
		p.insert(WithGroup(hashes[i], g), b, (i+1)*blockSize)
		stored = append(stored, hashes[i])
		if lookahead != nil {
			lookahead = append(lookahead, p.lookaheadAfter(run, (i+1)*blockSize))
		}
	}
	if p.events != nil {
		var parent BlockHash
		if numCached > 0 {
			parent = hashes[numCached-1]
		}
		var extra [][]ExtraKey
		for i := numCached; i < numFull; i++ {
			if b := blocks[i]; b.Null || mask != nil && !mask[i-numCached] {
				continue
			}
			extra = append(extra, run.Keys.ExtraFor(i))
		}
		*p.events = append(*p.events, Event{Hashes: stored, Parent: parent,
			Tokens:    run.copyRange(numCached*blockSize, numFull*blockSize, nil),
			BlockSize: blockSize, LoRA: run.LoRA, LoRAID: run.LoRAID, Extra: extra, Group: g, Lookahead: lookahead})
	}
}

// WithGroup is make_block_hash_with_group_id (kv_cache_utils.py:58-68@3b3ffc97): the hash followed by
// the group ID in 4 big-endian bytes.
func WithGroup(h BlockHash, group uint32) []byte {
	return append(append(make([]byte, 0, len(h)+4), h...), byte(group>>24), byte(group>>16), byte(group>>8), byte(group))
}

// insert is _insert_block_hash (block_pool.py:633-653@3b3ffc97): the first hash a block
// takes is its primary one, with the prefix length it covers; a later one is an extra key to
// the same block.
func (p *Pool) insert(h []byte, b *Block, tokens int) {
	if bytes.Equal(b.Hash, h) {
		return
	}
	// One lookup serves the check that b does not hold h and the append; the entry is then stored
	// once. (Looking the key up for the check, again for the append and storing it were three
	// hashings of a key in a map of millions.)
	bs := p.cached[string(h)]
	for _, x := range bs {
		if x == b {
			return
		}
	}
	if b.Hash == nil {
		b.Hash, b.HashTokens = h, tokens
	} else {
		b.extra = append(b.extra, h)
	}
	p.cached[string(h)] = append(bs, b)
}

func (p *Pool) holds(h []byte, b *Block) bool {
	for _, x := range p.cached[string(h)] {
		if x == b {
			return true
		}
	}
	return false
}

// evict removes every hash that reaches b from the cache map and resets b's hash
// (_maybe_evict_cached_block, core/block_pool.py:757-778@3b3ffc97; _remove_cached_block_hashes, :549-573),
// queuing one BlockRemoved event per hash with events on (_emit_block_removed_events,
// :611-624). It reports whether b held a hash.
func (p *Pool) evict(b *Block) bool {
	if b.Hash == nil {
		return false
	}
	// The hashes that reach b are its primary one, then its extras; each is taken out of the map
	// by one lookup, and its key string is made only when the entry is stored back.
	for i := -1; i < len(b.extra); i++ {
		h := b.Hash
		if i >= 0 {
			h = b.extra[i]
		}
		bs := p.cached[string(h)]
		found := false
		for j, x := range bs {
			if x == b {
				bs = append(bs[:j], bs[j+1:]...)
				found = true
				break
			}
		}
		if len(bs) == 0 {
			delete(p.cached, string(h))
		} else {
			p.cached[string(h)] = bs
		}
		if found && p.events != nil {
			n := len(h) - 4
			*p.events = append(*p.events, Event{Removed: true, Hashes: []BlockHash{append(BlockHash(nil), h[:n]...)},
				Group: uint32(h[n])<<24 | uint32(h[n+1])<<16 | uint32(h[n+2])<<8 | uint32(h[n+3])})
		}
	}
	b.Hash, b.HashTokens, b.extra = nil, 0, nil
	return true
}

// MaybeEvictCached is _maybe_evict_cached_block (block_pool.py:757-778@3b3ffc97): it drops
// every cache entry that reaches b and reports whether there was one.
func (p *Pool) MaybeEvictCached(b *Block) bool { return p.evict(b) }

// IsBlockWritable is is_block_writable (block_pool.py:800-802@3b3ffc97): a sole owner may
// write a block that is not null and holds no cached hash.
func (p *Pool) IsBlockWritable(b *Block) bool { return !b.Null && b.RefCnt == 1 && b.Hash == nil }

// CachePartialBlock is cache_partial_block (block_pool.py:459-570@3b3ffc97) in KV cache group
// g: it makes block b reachable under the hash of the prefix that ends numTokens tokens in,
// without a new block. hashes are the request's block hashes at hashBlockSize, numTokens a
// positive multiple of it. An entry b already held for a shorter prefix is removed first. It
// returns the hash key (hash plus group), or nil for a null block. With events on, a BlockStored
// event reports the prefix's last hash block unless b already held the entry.
func (p *Pool) CachePartialBlock(g uint32, b *Block, hashes []BlockHash, numTokens, hashBlockSize int,
	run StoredRun) []byte {
	if b.Null {
		return nil
	}
	if numTokens%hashBlockSize != 0 || numTokens <= 0 || numTokens/hashBlockSize > len(hashes) {
		panic(fmt.Sprintf("kv: partial entry at %d tokens needs a positive multiple of the hash block size %d within %d hashes",
			numTokens, hashBlockSize, len(hashes)))
	}
	n := numTokens / hashBlockSize
	key := WithGroup(hashes[n-1], g)
	already := bytes.Equal(b.Hash, key) || p.holds(key, b)
	if !already && b.Hash != nil && b.HashTokens < n*hashBlockSize {
		p.evict(b)
	}
	p.insert(key, b, n*hashBlockSize)
	if p.events != nil && !already {
		var parent BlockHash
		if n > 1 {
			parent = hashes[n-2]
		}
		start := (n - 1) * hashBlockSize
		ev := Event{Hashes: []BlockHash{hashes[n-1]}, Parent: parent,
			Tokens:    run.copyRange(start, numTokens, nil),
			BlockSize: numTokens - start, LoRA: run.LoRA, LoRAID: run.LoRAID,
			Extra: [][]ExtraKey{run.Keys.ExtraFor(n - 1)}, Group: g}
		if p.hashLookahead > 0 {
			// cache_partial_block's one block (block_pool.py:561-567@3b3ffc97).
			ev.Lookahead = [][]int64{p.lookaheadAfter(run, numTokens)}
		}
		*p.events = append(*p.events, ev)
	}
	return key
}

// freeQueue is FreeKVCacheBlockQueue (kv_cache_utils.py:248-559@3b3ffc97): a doubly linked list of
// free blocks, LRU at the head, with O(1) removal from the middle. It starts ordered by
// block ID.
//
// vLLM builds every KVCacheBlock when the pool is made. A pool here holds millions of blocks
// (a large-memory GPU with a small KV footprint per token), a hundred bytes each, so a block
// is built when the queue first hands it out. The blocks never handed out are the virgin run:
// the IDs nextID to endID-1 in ascending order, stood for by the one sentinel virgin in the
// list. A virgin block is never held by a caller, so none is ever removed from the middle,
// prepended or appended; the run is only consumed from its low end, in the position the
// built blocks would have taken, and the order blocks leave the queue is vLLM's.
type freeQueue struct {
	head, tail, virgin Block // sentinels
	nextID, endID      int
	n                  int
	// cachedHead is _cached_head (kv_cache_utils.py:283-285@3b3ffc97): the first block still in
	// the queue that was put there by an append, nil when there is none.
	cachedHead *Block
	// byID indexes every block this queue has ever materialized, by id. vLLM keeps the full
	// self.blocks list (block_pool.py:147@3b3ffc97); this port materializes blocks lazily (the
	// virgin run), so the index fills as blocks are first handed out and is never pruned (a block
	// object is reused, not freed). It lets a caller resolve an allocated or cached block by id —
	// the KV-offload connector pins and frees GPU blocks by id (BlockByID).
	byID map[int]*Block
}

func (q *freeQueue) init(numBlocks int) {
	q.head.next, q.virgin.prev, q.virgin.next, q.tail.prev = &q.virgin, &q.head, &q.tail, &q.virgin
	q.nextID, q.endID, q.n = 0, numBlocks, numBlocks
	q.byID = map[int]*Block{}
}

func (q *freeQueue) pushBack(b *Block) {
	last := q.tail.prev
	last.next, b.prev, b.next, q.tail.prev = b, last, &q.tail, b
	b.in = q
	q.n++
	if q.cachedHead == nil {
		q.cachedHead = b
	}
}

func (q *freeQueue) popLeft() *Block {
	b := q.head.next
	if b == &q.virgin {
		b = &Block{ID: q.nextID}
		q.byID[b.ID] = b
		q.nextID++
		q.n--
		if q.nextID == q.endID {
			q.virgin.prev.next, q.virgin.next.prev = q.virgin.next, q.virgin.prev
			q.virgin.prev, q.virgin.next = nil, nil
		}
		return b
	}
	if b == &q.tail {
		panic("kv: no free blocks")
	}
	q.remove(b)
	return b
}

// remove unlinks b. It must be held by this queue, and its neighbours must link back to it,
// so a block in another queue or in none, or a queue whose links are corrupt, panics rather
// than splicing the wrong nodes or miscounting.
func (q *freeQueue) remove(b *Block) {
	if b.in != q || b.prev == nil || b.next == nil || b.prev.next != b || b.next.prev != b || q.n <= 0 {
		panic(fmt.Sprintf("kv: block %d is not in the free queue", b.ID))
	}
	if b == q.cachedHead {
		q.cachedHead = b.next
		if b.next == &q.tail {
			q.cachedHead = nil
		}
	}
	b.prev.next, b.next.prev = b.next, b.prev
	b.prev, b.next, b.in = nil, nil, nil
	q.n--
}

// prependN puts bs at the head, keeping their order (prepend_n).
func (q *freeQueue) prependN(bs []*Block) {
	for i := len(bs) - 1; i >= 0; i-- {
		b, first := bs[i], q.head.next
		q.head.next, b.prev, b.next, first.prev = b, &q.head, first, b
		b.in = q
		q.n++
	}
}

// insertBeforeCached is insert_before_cached (kv_cache_utils.py:503-521@3b3ffc97): bs go, in
// order, right before cachedHead, or at the tail when there is none.
func (q *freeQueue) insertBeforeCached(bs []*Block) {
	if len(bs) == 0 {
		return
	}
	target := q.cachedHead
	if target == nil {
		target = &q.tail
	}
	prev := target.prev
	for _, b := range bs {
		b.prev, prev.next = prev, b
		b.in = q
		prev = b
	}
	prev.next, target.prev = target, prev
	q.n += len(bs)
}

// appendN puts bs at the tail, keeping their order (append_n).
func (q *freeQueue) appendN(bs []*Block) {
	for _, b := range bs {
		q.pushBack(b)
	}
}
