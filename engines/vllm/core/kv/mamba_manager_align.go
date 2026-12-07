// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/single_type_kv_cache_manager.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/v1/kv_cache_interface.py (get_reusable_prefix_length,
// is_mamba_prefill_checkpoint_valid) and vllm/v1/core/kv_cache_coordinator.py (replay_boundaries).

package kv

import (
	"fmt"
)

// This file is the MambaManager with prefix caching (MambaManager.Params.enable_prefix_caching,
// which BLIS names mamba_cache_mode "align"; single_type_kv_cache_manager.py:1846-2825@3b3ffc97)
// for one KV cache group, with the parts of SingleTypeKVCacheManager it relies on (:179-870@3b3ffc97).
// It is pure bookkeeping over a Pool and the group's block table; the Manager calls it where
// vLLM's coordinator and KVCacheManager call the single-type manager:
//
//	vLLM                                        here
//	find_longest_cache_hit (classmethod)        mambaFindLongestHit
//	add_local_computed_blocks                   (*mambaAlign).addLocalComputedBlocks
//	get_num_blocks_to_allocate                  (*mambaAlign).numBlocksToAllocate
//	allocate_new_blocks                         (*mambaAlign).allocateNewBlocks
//	prepare_prefill_checkpoint                  (*mambaAlign).preparePrefillCheckpoint
//	take_pending_prefill_checkpoints            (*mambaAlign).takePendingPrefillCheckpoints
//	remove_skipped_blocks                       (*mambaAlign).removeSkippedBlocks
//	get_num_skipped_tokens                      (*mambaAlign).skippedTokens
//	cache_blocks                                (*mambaAlign).cacheBlocks
//	cache_blocks_on_free                        (*mambaAlign).cacheBlocksOnFree
//	new_step_starts                             (*mambaAlign).newStepStarts
//	pop_blocks_for_free / free                  (*mambaAlign).popBlocksForFree / free
//
// The block-slot invariant (:1849-1853@3b3ffc97): req_to_blocks[i] holds the state after exactly
// (i + 1) * block_size tokens; an interior prefill checkpoint goes to a detached block outside the
// table (prepare_prefill_checkpoint), which the scheduler releases once the step that writes it has
// run (Scheduler.schedule, scheduler.py:1840-1856@3b3ffc97).
//
// Defaults this port assumes, each the value vLLM 3b3ffc97 ships:
//   - The retention interval is the config's (RetentionInterval): nil is dense retention, 0
//     vLLM's default (only the prompt's replay boundaries keep a state, and a freed request's
//     latest decode state at a common block boundary, cache_blocks_on_free). A positive interval is
//     refused for a Mamba group (_validate_prefix_cache_retention_interval,
//     kv_cache_coordinator.py:29-67@3b3ffc97).
//   - enable_mamba_shared_prefix_checkpoint is false (kv_cache_manager.py:180-188@3b3ffc97), so the
//     junction branch of _cache_partial_tail_block never runs; request.shared_prefix_boundary
//     itself is still read where vLLM reads it.
//   - Boundary-state offloads (_pending_boundary_state_offloads) are collected only once a
//     connector asks for them (Manager.OfferBoundaryStates): they feed the connector and change
//     no block table. _producer_partial_tail_reqs and finalize_partial_tail_offload belong to the
//     partial-tail path, which is not ported (see the next paragraph).
//   - DCP = PCP = 1; a Mamba group beside DCP is refused (inference-sim#2799).
//
// Not ported, refused by name: fine-grained partial hash hits (the coordinator's
// enable_partial_hash_hits, kv_cache_coordinator.py:647-669@3b3ffc97, which lowers
// cache_hit_alignment_tokens to the hash block size and makes a Mamba hit end inside a
// block). They arise only when the Mamba block is larger than the hash block, that is with
// groups of different block sizes under TP or DCP. They need the copy-on-write path
// (_partial_hit_reqs, _apply_cow, move_block_hashes) and a fine-grained full-attention
// lookup in the Manager as well; newMambaAlign refuses a group whose block size is not the
// hash block size, and addLocalComputedBlocks refuses a hit that ends inside a block.

// mambaAlignConfig is what MambaManager.__init__ reads from its Params and the coordinator.
type mambaAlignConfig struct {
	// HashBlockSize is the block pool's hash_block_size.
	HashBlockSize int
	// SchedulerBlockSize is scheduler_block_size, which is also cache_hit_alignment_tokens when
	// partial hash hits are off (single_type_kv_cache_manager.py:213-216@3b3ffc97): hits land on it.
	SchedulerBlockSize int
	// NumSpeculativeBlocks is Params.num_speculative_blocks.
	NumSpeculativeBlocks int
	// NumPrefillCheckpointBlocks and PrefillCheckpointAlignment are the Params fields of the same
	// names; an alignment of 0 is None (is_mamba_prefill_checkpoint_valid,
	// kv_cache_interface.py:722-739@3b3ffc97).
	NumPrefillCheckpointBlocks int
	PrefillCheckpointAlignment int
	// HashLookahead is the block pool's num_hash_lookahead_tokens.
	HashLookahead int
	// RetentionInterval is prefix_cache_retention_interval: nil is dense, 0 keeps the semantic
	// boundaries' states only.
	RetentionInterval *int
}

// pendingCheckpoint is one _pending_prefill_checkpoints entry: the detached block that holds a
// prefill chunk's checkpoint, offset tokens into the chunk.
type pendingCheckpoint struct {
	offset int
	block  *Block
}

// tipKind is the value of one _tips entry (:1978-1981@3b3ffc97): a root tip (None), a tip whose
// fallback is the hash it extends (a BlockHash), or a hash already extended once (_FALLBACK_TIP).
type tipKind int

const (
	tipRoot tipKind = iota
	tipFallbackOf
	tipFallback
)

type tipEntry struct {
	kind tipKind
	prev string // the hash a tipFallbackOf entry falls back to
}

// reqTip is one _req_tip entry: the deepest cached boundary of a request, its token count and hash.
type reqTip struct {
	tokens int
	hash   string
}

// mambaAlign is a MambaManager with prefix caching.
type mambaAlign struct {
	pool *Pool
	g    *group
	cfg  mambaAlignConfig
	// blockSize is the manager's block_size.
	blockSize int
	// alignment is cache_hit_alignment_tokens.
	alignment int
	// hasCheckpointBlocks is has_prefill_checkpoint_blocks (:1953-1955@3b3ffc97).
	hasCheckpointBlocks bool
	// keepDecodeResume is keep_decode_resume_state: retention 0 caches the latest decode state
	// when the request is freed (:1957-1959@3b3ffc97).
	keepDecodeResume bool

	cachedThisStep map[string]bool // cached_blocks_this_step, by hash key
	// pendingCkpt and pendingOrder are _pending_prefill_checkpoints, a dict in insertion order.
	pendingCkpt  map[string]pendingCheckpoint
	pendingOrder []string
	// lastStateBlockIdx is the index of the block the previous step ran in.
	lastStateBlockIdx map[string]int
	numRetired        map[string]int
	decodeResume      map[string]int  // _decode_resume_blocks
	allocated         map[string]bool // _allocated_block_reqs
	midBlock          map[string]map[int]bool
	tips              map[string]tipEntry
	reqHit            map[string]string
	reqTips           map[string]reqTip
	// offer is whether a connector reads boundary-state hand-offs; pending are the ones not yet
	// taken (_pending_boundary_state_offloads).
	offer   bool
	pending []BoundaryOffload
}

// BoundaryOffload is one entry of KVCacheManager.take_boundary_state_offloads
// (kv_cache_manager.py:985-1009@3b3ffc97): the request's block that holds the Mamba state after
// Boundary tokens, in KV cache group Group.
type BoundaryOffload struct {
	Req      string
	Group    int
	Block    int
	Boundary int
}

// mambaReq is the part of a Request the manager reads when it caches blocks.
type mambaReq struct {
	ID string
	// Hashes are request.block_hashes, at the hash block size.
	Hashes []BlockHash
	// NumPromptTokens is request.num_prompt_tokens.
	NumPromptTokens int
	// Run carries request.all_token_ids and the adapter for BlockStored events.
	Run StoredRun
	// SharedPrefixBoundary is request.shared_prefix_boundary.
	SharedPrefixBoundary int
}

// mambaRetentionError is _validate_prefix_cache_retention_interval's refusal of a positive
// interval beside a Mamba group (kv_cache_coordinator.py:40-46@3b3ffc97).
func mambaRetentionError(r int) error {
	return fmt.Errorf("prefix_cache_retention_interval (%d) must be 0 or None for models with Mamba KV cache groups. "+
		"(vllm/v1/core/kv_cache_coordinator.py:40-46@3b3ffc97)", r)
}

// newMambaAlign is MambaManager.__init__ with prefix caching over group g's block table.
func newMambaAlign(pool *Pool, g *group, cfg mambaAlignConfig) (*mambaAlign, error) {
	if g.blockSize <= 0 || cfg.HashBlockSize <= 0 || cfg.SchedulerBlockSize <= 0 {
		return nil, fmt.Errorf("kv: mamba align needs positive block sizes, got group %d, hash %d, scheduler %d",
			g.blockSize, cfg.HashBlockSize, cfg.SchedulerBlockSize)
	}
	if g.blockSize > cfg.HashBlockSize {
		return nil, fmt.Errorf("kv: enable_partial_hash_hits is not modelled: the mamba block size %d exceeds the hash block size %d "+
			"(kv_cache_coordinator.py:647-669@3b3ffc97)", g.blockSize, cfg.HashBlockSize)
	}
	if g.blockSize != cfg.HashBlockSize || cfg.SchedulerBlockSize%g.blockSize != 0 {
		return nil, fmt.Errorf("kv: mamba block size %d must equal the hash block size %d and divide the scheduler block size %d",
			g.blockSize, cfg.HashBlockSize, cfg.SchedulerBlockSize)
	}
	if r := cfg.RetentionInterval; r != nil && *r != 0 {
		return nil, mambaRetentionError(*r)
	}
	if cfg.NumSpeculativeBlocks < 0 || cfg.NumPrefillCheckpointBlocks < 0 || cfg.PrefillCheckpointAlignment < 0 {
		return nil, fmt.Errorf("kv: mamba align counts must not be negative: %+v", cfg)
	}
	return &mambaAlign{
		pool: pool, g: g, cfg: cfg, blockSize: g.blockSize, alignment: cfg.SchedulerBlockSize,
		hasCheckpointBlocks: cfg.NumPrefillCheckpointBlocks > 0,
		keepDecodeResume:    cfg.RetentionInterval != nil && *cfg.RetentionInterval == 0,
		cachedThisStep:      map[string]bool{}, pendingCkpt: map[string]pendingCheckpoint{},
		lastStateBlockIdx: map[string]int{}, numRetired: map[string]int{}, decodeResume: map[string]int{},
		allocated: map[string]bool{}, midBlock: map[string]map[int]bool{},
		tips: map[string]tipEntry{}, reqHit: map[string]string{}, reqTips: map[string]reqTip{},
	}, nil
}

// reusablePrefixLength is get_reusable_prefix_length (kv_cache_interface.py:709-719@3b3ffc97):
// the prefix a later request can reuse, which leaves the last token for logits and the hash
// lookahead tokens for the hash, floored to alignment.
func reusablePrefixLength(numTokens, hashLookahead, alignment int) int {
	limit := max(0, numTokens-max(1, hashLookahead))
	return limit / alignment * alignment
}

// mambaPrefillCheckpointValid is is_mamba_prefill_checkpoint_valid
// (kv_cache_interface.py:722-739@3b3ffc97): whether a backend can export the checkpoint in the
// query [queryStart, queryEnd). An alignment of 0 is None.
func mambaPrefillCheckpointValid(queryStart, queryEnd, checkpointPosition, hashBlockSize, checkpointAlignment int) bool {
	if checkpointAlignment == 0 {
		return false
	}
	return queryStart%hashBlockSize == 0 &&
		queryStart+hashBlockSize <= checkpointPosition &&
		checkpointPosition < queryEnd &&
		(checkpointPosition-queryStart)%checkpointAlignment == 0
}

// mambaFindLongestHit is MambaManager.find_longest_cache_hit (:2007-2078@3b3ffc97) for the groups
// groupIDs, which one spec group looks up together. hashes are the request's block hashes
// (hash block size = the Mamba block size), maxLength the longest hit allowed, alignment the
// coordinator's cache_hit_alignment_tokens. It returns, per group, the blocks of the hit with
// null blocks in front of the one state block that ends the hit, and the hit length in
// tokens (0 and empty lists on a miss).
func mambaFindLongestHit(pool *Pool, hashes []BlockHash, maxLength int, groupIDs []uint32, blockSize,
	alignment int) ([][]*Block, int) {
	if alignment < blockSize {
		panic(fmt.Sprintf("kv: enable_partial_hash_hits is not modelled: alignment %d is below the mamba block size %d", alignment, blockSize))
	}
	computed := make([][]*Block, len(groupIDs))
	maxNumBlocks := min(maxLength/blockSize, len(hashes))
	// Search from right to left and stop at the first match.
	for i := maxNumBlocks - 1; i >= 0; i-- {
		cached := make([]*Block, 0, len(groupIDs))
		for _, gid := range groupIDs {
			b := pool.CachedIn(hashes[i], gid)
			if b == nil {
				cached = nil
				break
			}
			cached = append(cached, b)
		}
		if cached == nil {
			continue
		}
		if blockSize != alignment && (i+1)*blockSize%alignment != 0 {
			continue
		}
		for j := range computed {
			// The hit length logic later assumes hit_length = len(blocks) * block_size, so null
			// blocks fill the front.
			for k := 0; k < i; k++ {
				computed[j] = append(computed[j], pool.null)
			}
			computed[j] = append(computed[j], cached[j])
		}
		return computed, (i + 1) * blockSize
	}
	return computed, 0
}

// replayBoundaries is replay_boundaries (kv_cache_coordinator.py:70-89@3b3ffc97): the positions a
// later request replaying the prompt can resume at, a resend of the same prompt and an extension
// of it.
func replayBoundaries(numPrompt, hashLookahead int) []int {
	return []int{reusablePrefixLength(numPrompt, hashLookahead, 1), numPrompt}
}

// reachableBlockMask is MambaManager.reachable_block_mask (:2080-2123@3b3ffc97) for blocks
// [start, end): nil caches every block (dense retention); retention 0 keeps only the states
// ending on the reachable boundaries.
func reachableBlockMask(start, end, alignment, blockSize int, retention *int, reachable []int) []bool {
	if retention != nil && *retention != 0 {
		panic(mambaRetentionError(*retention))
	}
	if retention == nil || alignment == 0 {
		return nil
	}
	mask := make([]bool, end-start)
	for _, b := range reachable {
		aligned := b / alignment * alignment
		bb := aligned/blockSize - 1
		if start <= bb && bb < end {
			mask[bb-start] = true
		}
	}
	return mask
}

// skippedTokens is get_num_skipped_tokens (:2592-2597@3b3ffc97): a Mamba request keeps only the
// state of its last computed token.
func (a *mambaAlign) skippedTokens(numComputed int) int { return numComputed - 1 }

// running is request_id in num_cached_block.
func (a *mambaAlign) running(id string) bool {
	_, ok := a.g.numCached[id]
	return ok
}

// addLocalComputedBlocks is MambaManager.add_local_computed_blocks (:1985-2005@3b3ffc97) over the
// base class's (:383-440@3b3ffc97) for a first-time allocation: the hit's blocks below the last
// computed token are dropped and re-padded with nulls, the state block is touched and appended,
// and the hit's hash is remembered (_req_hit). Only a hit that ends on a block boundary is
// modelled (see the file comment).
func (a *mambaAlign) addLocalComputedBlocks(id string, newComputed []*Block, numLocalComputed, numExternal int) {
	if len(newComputed) > 0 && numLocalComputed%a.blockSize != 0 {
		panic(fmt.Sprintf("kv: enable_partial_hash_hits is not modelled: a local hit of %d tokens ends inside a %d-token mamba block",
			numLocalComputed, a.blockSize))
	}
	reqBlocks := a.g.reqBlocks[id]
	if len(reqBlocks) != 0 {
		panic("kv: add_local_computed_blocks needs a request without blocks")
	}
	skippedBlocks := a.skippedTokens(numLocalComputed+numExternal) / a.blockSize
	if a.skippedTokens(numLocalComputed+numExternal) < 0 {
		skippedBlocks = 0
	}
	if skippedBlocks > 0 {
		newComputed = newComputed[min(skippedBlocks, len(newComputed)):]
	}
	a.pool.Touch(newComputed)
	for i := 0; i < skippedBlocks; i++ {
		reqBlocks = append(reqBlocks, a.pool.null)
	}
	reqBlocks = append(reqBlocks, newComputed...)
	a.g.reqBlocks[id] = reqBlocks
	a.g.numCached[id] = len(reqBlocks)
	if n := len(newComputed); n > 0 && newComputed[n-1].Hash != nil {
		a.reqHit[id] = string(blockHashOf(newComputed[n-1]))
	}
}

// blockHashOf is get_block_hash (kv_cache_utils.py@3b3ffc97): a block's hash key without its KV
// cache group ID.
func blockHashOf(b *Block) []byte { return b.Hash[:len(b.Hash)-4] }

// allocateExternalComputedBlocks is SingleTypeKVCacheManager.allocate_external_computed_blocks
// (single_type_kv_cache_manager.py:442-491@3b3ffc97), which MambaManager does not override: a
// Mamba request keeps only the state of its last computed token (get_num_skipped_tokens), so the
// external tokens it must hold are the last one's, and the call takes the one real block that
// ends the table behind the nulls addLocalComputedBlocks laid down.
func (a *mambaAlign) allocateExternalComputedBlocks(id string, numLocal, numExternal int) {
	total := numLocal + numExternal
	if skipped := a.skippedTokens(total); skipped > 0 {
		numExternal = min(total-skipped, numExternal)
	}
	if numExternal <= 0 {
		return
	}
	req := a.g.reqBlocks[id]
	if need := cdiv(total, a.blockSize) - len(req); need > 0 {
		req = append(req, a.pool.New(need)...)
	}
	a.g.reqBlocks[id] = req
}

// isPrefillChunk is _is_prefill_chunk (:2194-2210@3b3ffc97): a multi-token prefill chunk, not a
// decode, a spec verify, or a one-token prompt tail padded with placeholder drafts. numPrompt < 0
// is None.
func isPrefillChunk(queryStart, queryEnd, prefillEnd, numPrompt int) bool {
	return queryEnd > queryStart+1 && (prefillEnd <= 0 || queryStart < prefillEnd) &&
		!(numPrompt >= 0 && queryStart+1 == numPrompt && numPrompt == prefillEnd)
}

// selectPrefillCheckpoint is _select_prefill_checkpoint (:2212-2250@3b3ffc97): the position whose
// state the chunk [queryStart, queryEnd) exports to a detached checkpoint block, 0 for none.
// numPrompt < 0 is None.
func (a *mambaAlign) selectPrefillCheckpoint(queryStart, queryEnd, prefillEnd, numPrompt int) int {
	if !a.hasCheckpointBlocks || !isPrefillChunk(queryStart, queryEnd, prefillEnd, numPrompt) {
		return 0
	}
	la := a.cfg.HashLookahead
	n := queryEnd
	if numPrompt >= 0 {
		n = numPrompt
	}
	candidates := []int{reusablePrefixLength(n, la, a.alignment)}
	if a.cfg.RetentionInterval == nil {
		candidates = append(candidates, reusablePrefixLength(queryEnd, la, a.blockSize))
	}
	best := 0
	for _, pos := range candidates {
		if mambaPrefillCheckpointValid(queryStart, queryEnd, pos, a.cfg.HashBlockSize, a.cfg.PrefillCheckpointAlignment) {
			best = max(best, pos)
		}
	}
	return best
}

// numBlocksToAllocate is get_num_blocks_to_allocate, prefix-caching branch
// (:2252-2334@3b3ffc97): the free blocks the call needs, counting the prefix-hit blocks that are
// free (a touch takes them off the free queue) and the detached checkpoint block the chunk
// exports. newComputed is this group's hit, totalComputed the computed tokens including external
// ones, numLocalComputed the local hit's, numTokensMain the main model's token count (draft slots
// are not allocated with prefix caching). numPrompt < 0 is None.
//
// A hit on a block another request cached in this same step cannot be used: the call returns
// one more than the pool holds, so the Manager sees no room and schedules the request next
// step.
func (a *mambaAlign) numBlocksToAllocate(id string, newComputed []*Block, totalComputed, numLocalComputed,
	numTokensMain, prefillEnd, numPrompt int) int {
	if n := len(newComputed); n > 0 && newComputed[n-1].Hash != nil && a.cachedThisStep[string(newComputed[n-1].Hash)] {
		return a.pool.NumBlocks() + 1
	}
	numTokens := numTokensMain
	required := cdiv(numTokens, a.blockSize) + a.cfg.NumSpeculativeBlocks
	allocated := a.allocated[id]
	tableNew := max(required-len(newComputed)-len(a.g.reqBlocks[id]), 0)
	if tableNew > 0 {
		tableCap := 1
		if !allocated {
			tableCap += a.cfg.NumSpeculativeBlocks
		}
		tableNew = min(tableNew, tableCap)
	}
	if len(newComputed) > 0 && numLocalComputed%a.blockSize != 0 {
		panic("kv: enable_partial_hash_hits is not modelled: a local hit ends inside a mamba block")
	}
	numNew := tableNew
	if a.selectPrefillCheckpoint(totalComputed, numTokens, prefillEnd, numPrompt) > 0 {
		numNew++
	}
	evictable := 0
	for _, b := range newComputed {
		if b.RefCnt == 0 && !b.Null {
			evictable++
		}
	}
	return numNew + evictable
}

// allocateNewBlocks is allocate_new_blocks, prefix-caching branch (:2336-2457@3b3ffc97). It
// extends the request's block table to cdiv(numTokensMain, block_size) + num_speculative_blocks
// entries: null blocks for the states no one needs, scratch blocks moved forward, and fresh blocks
// from the pool. It returns the blocks the worker's table gained, in table order: the nulls and
// the relocated scratch blocks included (returned_blocks = req_blocks[prev_block_len:]).
func (a *mambaAlign) allocateNewBlocks(id string, numTokensMain int) []*Block {
	req := a.g.reqBlocks[id]
	numSpec := a.cfg.NumSpeculativeBlocks
	numRequired := cdiv(numTokensMain, a.blockSize) + numSpec
	prev := len(req)
	blocksAllocated := a.allocated[id]
	tableNew := 0
	if numRequired > prev {
		if blocksAllocated {
			// The running state sits at the block before the speculative ones.
			a.lastStateBlockIdx[id] = prev - 1 - numSpec
		} else if prev > 0 {
			// A new request that hit the prefix cache keeps the hit state in its last block.
			a.lastStateBlockIdx[id] = prev - 1
		}
		numSkipped := numRequired - numSpec - 1
		for i := prev; i < numSkipped; i++ {
			req = append(req, a.pool.null)
		}
		if blocksAllocated {
			// Relocate the exclusively owned scratch blocks this step leaves behind.
			for idx := prev - numSpec; idx < prev; idx++ {
				if idx >= numSkipped {
					break
				}
				req = a.relocateSpeculativeBlock(req, idx)
			}
		}
		tableNew = numRequired - len(req)
	}
	a.g.reqBlocks[id] = req
	if tableNew == 0 {
		// numRequired may be below len(req) if blocks were over-allocated last round.
		a.allocated[id] = true
		return nil
	}
	maxNew := 1
	if !blocksAllocated {
		maxNew += numSpec
	}
	if tableNew < 0 || tableNew > maxNew {
		panic(fmt.Sprintf("kv: mamba align needs %d new blocks, at most %d expected", tableNew, maxNew))
	}
	newBlocks := a.pool.New(tableNew)
	returned := append([]*Block(nil), req[prev:]...)
	req = append(req, newBlocks...)
	a.g.reqBlocks[id] = req
	a.allocated[id] = true
	return append(returned, newBlocks...)
}

// relocateSpeculativeBlock is _relocate_speculative_block (:2536-2545@3b3ffc97): the block moves to
// the end of the table and a null block takes its place.
func (a *mambaAlign) relocateSpeculativeBlock(req []*Block, idx int) []*Block {
	b := req[idx]
	if !a.pool.IsBlockWritable(b) {
		panic("kv: speculative mamba blocks must be exclusively owned and unhashed before relocation")
	}
	req = append(req, b)
	req[idx] = a.pool.null
	return req
}

// preparePrefillCheckpoint is prepare_prefill_checkpoint (:2459-2515@3b3ffc97), which
// allocate_slots calls once the step's blocks are allocated (kv_cache_manager.py:682-692@3b3ffc97):
// a chunk that starts inside a block and crosses its end leaves that block holding a mid-block
// state, which caching skips; and a chunk that exports a checkpoint gets a detached block, keyed
// at the checkpoint, until the scheduler takes it.
func (a *mambaAlign) preparePrefillCheckpoint(r mambaReq, totalComputed, numTokensMain, prefillEnd int) {
	if !isPrefillChunk(totalComputed, numTokensMain, prefillEnd, r.NumPromptTokens) {
		return
	}
	if totalComputed%a.blockSize != 0 && numTokensMain > (totalComputed/a.blockSize+1)*a.blockSize {
		// The chunk reads the mid-block input state in startIdx and jumps past its block end, so
		// startIdx never holds a block-end state.
		startIdx := totalComputed / a.blockSize
		a.g.numCached[r.ID] = max(a.g.numCached[r.ID], startIdx+1)
		if a.midBlock[r.ID] == nil {
			a.midBlock[r.ID] = map[int]bool{}
		}
		a.midBlock[r.ID][startIdx] = true
	}
	pos := a.selectPrefillCheckpoint(totalComputed, numTokensMain, prefillEnd, r.NumPromptTokens)
	if pos == 0 {
		return
	}
	block := a.pool.New(1)[0]
	if a.pool.CachePartialBlock(a.g.id, block, r.Hashes, pos, a.cfg.HashBlockSize, r.Run) != nil {
		a.recordCachedBoundary(r.ID, block)
	}
	if _, ok := a.pendingCkpt[r.ID]; !ok {
		a.pendingOrder = append(a.pendingOrder, r.ID)
	}
	a.pendingCkpt[r.ID] = pendingCheckpoint{offset: pos - totalComputed, block: block}
}

// takePendingPrefillCheckpoints is take_pending_prefill_checkpoints (:2517-2523@3b3ffc97): this
// step's detached checkpoint blocks, in the order they were made, drained.
func (a *mambaAlign) takePendingPrefillCheckpoints() []*Block {
	var out []*Block
	for _, id := range a.pendingOrder {
		if c, ok := a.pendingCkpt[id]; ok {
			out = append(out, c.block)
		}
	}
	a.pendingCkpt, a.pendingOrder = map[string]pendingCheckpoint{}, nil
	return out
}

// removeBlocksInRange is _remove_blocks_in_range, prefix-caching branch (:2125-2150@3b3ffc97):
// free the live blocks in [first, last), tail first, behind null blocks, except the held decode
// resume state; blocks already retired are not revisited.
func (a *mambaAlign) removeBlocksInRange(id string, first, last int) {
	blocks := a.g.reqBlocks[id]
	first = max(first, a.numRetired[id])
	last = min(last, len(blocks))
	if first >= last {
		return
	}
	resume, hasResume := a.decodeResume[id]
	var freed []*Block
	for i := last - 1; i >= first; i-- {
		if (hasResume && i == resume) || blocks[i].Null {
			continue
		}
		freed = append(freed, blocks[i])
		blocks[i] = a.pool.null
	}
	if len(freed) > 0 {
		a.pool.Free(freed)
	}
	// Keep a held pin inside the range so it is retired once superseded.
	if hasResume && first <= resume && resume < last {
		a.numRetired[id] = resume
	} else {
		a.numRetired[id] = last
	}
}

// removeSkippedBlocks is remove_skipped_blocks (:2152-2192@3b3ffc97) with the base class's
// (:816-854@3b3ffc97): under retention 0 the latest common-boundary decode state is held, blocks
// below the last computed token are retired, and the state block of two steps ago is freed once
// the running state has moved past it. numPrompt < 0 is None.
func (a *mambaAlign) removeSkippedBlocks(id string, processedComputed, numPrompt int) {
	if a.keepDecodeResume && numPrompt >= 0 {
		blocks := a.g.reqBlocks[id]
		if idx, ok := a.decodeResumeBlockIdx(id, processedComputed, numPrompt); ok && idx < len(blocks) && !blocks[idx].Null {
			// Hold one common-boundary state; removeBlocksInRange retires the previous one and the
			// states in between.
			a.decodeResume[id] = idx
		}
	}
	if skipped := a.skippedTokens(processedComputed); skipped > 0 {
		numSkippedBlocks := min(skipped/a.blockSize, len(a.g.reqBlocks[id]))
		a.removeBlocksInRange(id, 0, numSkippedBlocks)
	}
	idx, ok := a.lastStateBlockIdx[id]
	resume, hasResume := a.decodeResume[id]
	if ok && !(hasResume && idx == resume) && idx < cdiv(processedComputed, a.blockSize)-1 {
		blocks := a.g.reqBlocks[id]
		if blocks[idx] != a.pool.null {
			a.pool.Free([]*Block{blocks[idx]})
			blocks[idx] = a.pool.null
		}
	}
}

// decodeResumeBlockIdx is _decode_resume_block_idx (:2642-2656@3b3ffc97): the index of the state
// block at the latest common boundary past the prompt, if there is one.
func (a *mambaAlign) decodeResumeBlockIdx(id string, processed, numPrompt int) (int, bool) {
	boundary := processed / a.cfg.SchedulerBlockSize * a.cfg.SchedulerBlockSize
	idx := boundary/a.blockSize - 1
	if idx < numPrompt/a.blockSize {
		return 0, false
	}
	blocks := a.g.reqBlocks[id]
	if idx < len(blocks) && blocks[idx].Null {
		return 0, false
	}
	if a.midBlock[id][idx] {
		return 0, false
	}
	return idx, true
}

// mambaFreeReq is the part of a Request cache_blocks_on_free reads.
type mambaFreeReq struct {
	mambaReq
	// Processed is max(0, num_computed_tokens - num_in_flight_tokens).
	Processed int
	// Finished is whether the request's status is FINISHED_STOPPED, FINISHED_LENGTH_CAPPED or
	// FINISHED_REPETITION.
	Finished bool
}

// cacheBlocksOnFree is cache_blocks_on_free (:2658-2688@3b3ffc97), which the coordinator calls
// for every group before it frees or pops a request's blocks (kv_cache_coordinator.py:384-413@3b3ffc97):
// under retention 0 the held latest decode-crossed boundary state is cached, and a finished
// request's superseded states are deprioritized.
func (a *mambaAlign) cacheBlocksOnFree(r mambaFreeReq) {
	if a.keepDecodeResume {
		blocks := a.g.reqBlocks[r.ID]
		idx, ok := a.decodeResumeBlockIdx(r.ID, r.Processed, r.NumPromptTokens)
		numHashed := len(r.Hashes) * a.cfg.HashBlockSize
		if ok && idx < len(blocks) && !blocks[idx].Null && blocks[idx].Hash == nil && numHashed >= (idx+1)*a.blockSize {
			a.pool.CacheFullMaskedIn(a.g.id, blocks, r.Hashes, idx, idx+1, r.Run, a.blockSize, nil)
			a.recordTip(r.ID, blocks[idx])
		}
	}
	a.deprioritizeSupersededState(r)
}

// recordTip is _record_tip (:2690-2698@3b3ffc97).
func (a *mambaAlign) recordTip(id string, b *Block) {
	if b.Hash == nil {
		return
	}
	prev, ok := a.reqTips[id]
	if !ok || b.HashTokens > prev.tokens {
		a.reqTips[id] = reqTip{tokens: b.HashTokens, hash: string(blockHashOf(b))}
	}
}

// deprioritizeSupersededState is _deprioritize_superseded_state (:2700-2751@3b3ffc97): it tracks
// the chains of Mamba tips, and when a finished request extends a tip a second time, the state it
// superseded moves ahead of the normally cached blocks in the eviction order.
func (a *mambaAlign) deprioritizeSupersededState(r mambaFreeReq) {
	hitHash, hasHit := a.reqHit[r.ID]
	delete(a.reqHit, r.ID)
	tip, hasTip := a.reqTips[r.ID]
	delete(a.reqTips, r.ID)
	if !r.Finished {
		return
	}
	pool := a.pool
	gid := a.g.id
	align := a.alignment
	jIdx := r.SharedPrefixBoundary/align*align/a.cfg.HashBlockSize - 1
	junction, hasJunction := "", false
	if 0 <= jIdx && jIdx < len(r.Hashes) {
		junction, hasJunction = string(r.Hashes[jIdx]), true
		delete(a.tips, junction)
	}
	if !hasTip || (hasHit && tip.hash == hitHash) || (hasJunction && tip.hash == junction) {
		return
	}
	tipHash := tip.hash
	prevEntry, hitTracked := a.tips[hitHash]
	switch {
	case !hasHit || !hitTracked:
		a.tips[tipHash] = tipEntry{kind: tipRoot}
	case prevEntry.kind == tipFallback:
		// Shared fork point: stop tracking so it stays in normal LRU.
		delete(a.tips, hitHash)
		a.tips[tipHash] = tipEntry{kind: tipRoot}
	default:
		a.tips[hitHash] = tipEntry{kind: tipFallback}
		a.tips[tipHash] = tipEntry{kind: tipFallbackOf, prev: hitHash}
		if prevEntry.kind == tipFallbackOf {
			// tips.pop(prev, None) is not None: the entry goes whatever it holds, and only one
			// that is not a root tip deprioritizes the stale state.
			v, tracked := a.tips[prevEntry.prev]
			delete(a.tips, prevEntry.prev)
			if tracked && v.kind != tipRoot {
				if stale := pool.CachedIn(BlockHash(prevEntry.prev), gid); stale != nil {
					pool.Deprioritize([]*Block{stale})
				}
			}
		}
	}
	if len(a.tips) > pool.NumBlocks() {
		for h := range a.tips {
			if pool.CachedIn(BlockHash(h), gid) == nil {
				delete(a.tips, h)
			}
		}
	}
}

// popBlocksForFree is pop_blocks_for_free (:2563-2590@3b3ffc97) with the base class's
// (:706-724@3b3ffc97): the request's bookkeeping is dropped, an un-drained detached checkpoint is
// rolled back, and its blocks are returned in allocation order, not yet freed.
func (a *mambaAlign) popBlocksForFree(id string) []*Block {
	delete(a.allocated, id)
	delete(a.lastStateBlockIdx, id)
	delete(a.numRetired, id)
	delete(a.decodeResume, id)
	delete(a.midBlock, id)
	delete(a.reqHit, id)
	delete(a.reqTips, id)
	// An offer holds committed bytes only until the end of the pass that made it, and this
	// request's blocks go back to the pool now.
	kept := a.pending[:0]
	for _, o := range a.pending {
		if o.Req != id {
			kept = append(kept, o)
		}
	}
	a.pending = kept
	// Roll back an un-drained detached checkpoint allocated earlier in this same step.
	if c, ok := a.pendingCkpt[id]; ok {
		delete(a.pendingCkpt, id)
		for i, o := range a.pendingOrder {
			if o == id {
				a.pendingOrder = append(a.pendingOrder[:i:i], a.pendingOrder[i+1:]...)
				break
			}
		}
		a.pool.MaybeEvictCached(c.block)
		a.pool.Free([]*Block{c.block})
	}
	blocks := trimNullHead(a.g.reqBlocks[id])
	delete(a.g.reqBlocks, id)
	delete(a.g.numCached, id)
	return blocks
}

// free is SingleTypeKVCacheManager.free (:726-734@3b3ffc97): the blocks go back tail first.
func (a *mambaAlign) free(id string) {
	blocks := a.popBlocksForFree(id)
	rev := make([]*Block, len(blocks))
	for i, b := range blocks {
		rev[len(blocks)-1-i] = b
	}
	a.pool.Free(rev)
}

// newStepStarts is new_step_starts (:2759-2765@3b3ffc97): the hashes cached in the last step become
// usable, and any detached checkpoint the scheduler did not take is freed.
func (a *mambaAlign) newStepStarts() {
	a.cachedThisStep = map[string]bool{}
	if len(a.pendingCkpt) > 0 {
		a.pool.Free(a.takePendingPrefillCheckpoints())
	}
}

// recordCachedBoundary is _record_cached_boundary (:2599-2605@3b3ffc97).
func (a *mambaAlign) recordCachedBoundary(id string, b *Block) {
	a.cachedThisStep[string(b.Hash)] = true
	a.recordTip(id, b)
	if a.offer {
		a.pending = append(a.pending, BoundaryOffload{Req: id, Group: int(a.g.id), Block: b.ID, Boundary: b.HashTokens})
	}
}

// cacheBlocks is MambaManager.cache_blocks (:2607-2640@3b3ffc97) with the base class's
// (:618-678@3b3ffc97): the full blocks up to numTokens are cached under the retention mask (null
// blocks skipped), the prompt's partial tail is keyed, and every boundary cached now is recorded
// as cached this step, so a request admitted in the same step does not hit it.
func (a *mambaAlign) cacheBlocks(r mambaReq, numTokens int) {
	before := a.g.numCached[r.ID]
	numFull := min(numTokens, len(r.Hashes)*a.cfg.HashBlockSize) / a.blockSize
	if before < numFull {
		reachable := replayBoundaries(r.NumPromptTokens, a.cfg.HashLookahead)
		if r.SharedPrefixBoundary != 0 {
			reachable = append(reachable, r.SharedPrefixBoundary)
		}
		mask := reachableBlockMask(before, numFull, a.alignment, a.blockSize, a.cfg.RetentionInterval, reachable)
		a.pool.CacheFullMaskedIn(a.g.id, a.g.reqBlocks[r.ID], r.Hashes, before, numFull, r.Run, a.blockSize, mask)
		a.g.numCached[r.ID] = numFull
	}
	after := a.g.numCached[r.ID]
	if key := a.cachePartialTailBlock(r, numTokens); key != nil {
		a.cachedThisStep[string(key)] = true
	}
	if after > before {
		blocks := a.g.reqBlocks[r.ID]
		for idx := before; idx < after; idx++ {
			b := blocks[idx]
			// Null blocks (skipped states) and blocks not cached this step carry no hash.
			if b.Null || b.Hash == nil {
				continue
			}
			a.recordCachedBoundary(r.ID, b)
		}
	}
}

// cachePartialTailBlock is _cache_partial_tail_block (:2767-2824@3b3ffc97) with the shared-prefix
// junction branch dropped (that setting is off) and the partial-hit bookkeeping dropped (a hash
// block equals the Mamba block, so a boundary never falls inside one). It returns the hash key
// it registered, or nil.
func (a *mambaAlign) cachePartialTailBlock(r mambaReq, numTokens int) []byte {
	hashBlockSize := a.cfg.HashBlockSize
	if numTokens <= 0 || numTokens%hashBlockSize != 0 {
		return nil
	}
	if numTokens != reusablePrefixLength(r.NumPromptTokens, a.cfg.HashLookahead, hashBlockSize) {
		return nil
	}
	blockIdx := cdiv(numTokens, a.blockSize) - 1
	blocks := a.g.reqBlocks[r.ID]
	if blockIdx >= len(blocks) {
		return nil
	}
	source := blocks[blockIdx]
	if source.Null {
		return nil
	}
	if source.Hash != nil && source.HashTokens == numTokens {
		// Already keyed here by a hit or an earlier step: re-caching would mark it cached this
		// step and defer every sibling that hits it.
		return nil
	}
	key := a.pool.CachePartialBlock(a.g.id, source, r.Hashes, numTokens, hashBlockSize, r.Run)
	if key != nil {
		a.recordTip(r.ID, source)
	}
	return key
}
