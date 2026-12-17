// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/kv_cache_utils.py (FreeKVCacheBlockQueue.iter_blocks_after) at vLLM
// v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).

package kv

// FreeBlock is one free-queue block as a KV-offload connector's lazy store walks the GPU pool's
// free queue from its eviction end (SimpleCPUOffloadScheduler._prepare_lazy_store_specs,
// vllm/v1/simple_kv_offload/manager.py:637-683@3b3ffc97): its id, primary block hash (nil when the
// block holds no cached prefix) and null flag. The connector offloads the hashed, non-null free
// blocks nearest eviction.
type FreeBlock struct {
	ID   int
	Hash []byte
	Null bool
}

// BlockByID returns the block with this id, or nil if the pool has never handed it out (an
// unmaterialized virgin id). Every allocated, cached or freed block is resolvable; the KV-offload
// connector uses it to pin and free the GPU blocks named in a transfer by id.
func (p *Pool) BlockByID(id int) *Block {
	if id == 0 {
		return p.null
	}
	return p.free.byID[id]
}

// IterFree lists the free queue head to tail — least-recently-freed first, the eviction order a
// lazy KV-offload store walks (free_block_queue.iter_blocks_after(None)). The never-handed-out
// virgin run (this pool's lazy-materialization optimization, which vLLM does not have) is expanded
// to the fresh blocks vLLM would iterate there: each has no hash and is not null, so a connector
// that offloads only hashed blocks skips them, but they still count toward the blocks it has
// covered. The returned slice has exactly NumFree entries.
func (p *Pool) IterFree() []FreeBlock {
	out := make([]FreeBlock, 0, p.free.n)
	for b := p.free.head.next; b != &p.free.tail; b = b.next {
		if b == &p.free.virgin {
			for id := p.free.nextID; id < p.free.endID; id++ {
				out = append(out, FreeBlock{ID: id})
			}
			continue
		}
		out = append(out, FreeBlock{ID: b.ID, Hash: b.Hash, Null: b.Null})
	}
	return out
}
