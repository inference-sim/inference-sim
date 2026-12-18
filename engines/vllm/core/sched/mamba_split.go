// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/sched/scheduler.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/v1/kv_cache_interface.py (get_reusable_prefix_length and
// is_mamba_prefill_checkpoint_valid, :709-739@3b3ffc97).

package sched

import "github.com/inference-sim/inference-sim/engines/vllm/core/kv"

// MambaSplitConfig is what Scheduler.__init__ reads to set up the Mamba block-aligned split
// (vllm/v1/core/sched/scheduler.py:461-499@3b3ffc97), as plain inputs.
type MambaSplitConfig struct {
	// Groups are the KV cache groups (kv_cache_config.kv_cache_groups); the Mamba ones have
	// Kind kv.Mamba and carry MambaCheckpointBlocks and MambaCheckpointAlignment.
	Groups []kv.Group
	// EnablePrefixCaching is cache_config.enable_prefix_caching, which with Mamba layers turns the
	// split on (need_mamba_block_aligned_split, :463-465@3b3ffc97; 9a4930a797 removed
	// mamba_cache_mode).
	EnablePrefixCaching bool
	// BlockSize is cache_config.block_size, the engine's block size.
	BlockSize int
	// SchedulerBlockSize is the Scheduler's self.block_size, which differs from BlockSize
	// only under context parallelism; 0 means BlockSize.
	SchedulerBlockSize int
	// HashBlockSize is hash_block_size.
	HashBlockSize int
	// MaxNumScheduledTokens is max_num_scheduled_tokens, the per-step token budget.
	MaxNumScheduledTokens int
	// LongPrefillTokenThreshold is scheduler_config.long_prefill_token_threshold as configured,
	// not the per-step threshold schedule() derives.
	LongPrefillTokenThreshold int
	// HashLookahead is num_hash_lookahead_tokens: the tokens past each block its hash covers,
	// which a reusable prefix must leave uncomputed (get_reusable_prefix_length,
	// vllm/v1/kv_cache_interface.py:709-719@3b3ffc97).
	HashLookahead int
	// PartialHashHits is kv_cache_manager.coordinator.enable_partial_hash_hits
	// (kv_cache_coordinator.py:647-655@3b3ffc97), which the KV manager decides.
	PartialHashHits bool
	// SharedPrefixCheckpoint is kv_cache_manager.mamba_shared_prefix_checkpoint
	// (kv_cache_manager.py:180-188@3b3ffc97): enable_mamba_shared_prefix_checkpoint. It is false
	// by default.
	SharedPrefixCheckpoint bool
}

// MambaSplit is the scheduler state behind _mamba_block_aligned_split
// (scheduler.py:461-499, 597-707@3b3ffc97).
type MambaSplit struct {
	cfg MambaSplitConfig
	// hasMamba is has_mamba_layers.
	hasMamba bool
	// need is need_mamba_block_aligned_split.
	need bool
	// alignment is mamba_prefill_checkpoint_alignment: the LCM of the Mamba groups' alignments,
	// 0 for None.
	alignment int
	// hasCheckpointBlocks is mamba_has_prefill_checkpoint_blocks.
	hasCheckpointBlocks bool
	// partialCacheHit is mamba_partial_cache_hit.
	partialCacheHit bool
	// sharedPrefix is mamba_shared_prefix_checkpoint.
	sharedPrefix bool
}

// NewMambaSplit derives the split's state from the KV groups (scheduler.py:461-499@3b3ffc97).
func NewMambaSplit(c MambaSplitConfig) *MambaSplit {
	if c.SchedulerBlockSize == 0 {
		c.SchedulerBlockSize = c.BlockSize
	}
	m := &MambaSplit{cfg: c, hasCheckpointBlocks: true}
	numMamba, numAligned, align := 0, 0, 1
	for _, g := range c.Groups {
		if g.Kind != kv.Mamba {
			continue
		}
		numMamba++
		if g.MambaCheckpointBlocks <= 0 {
			m.hasCheckpointBlocks = false
		}
		if g.MambaCheckpointAlignment > 0 {
			numAligned++
			align = align / gcd(align, g.MambaCheckpointAlignment) * g.MambaCheckpointAlignment
		}
	}
	m.hasMamba = numMamba > 0
	m.hasCheckpointBlocks = m.hasMamba && m.hasCheckpointBlocks
	if m.hasCheckpointBlocks && numAligned == numMamba {
		// lcm over every Mamba group's prefill_checkpoint_alignment, None if any is None.
		m.alignment = align
	}
	m.need = m.hasMamba && c.EnablePrefixCaching
	m.partialCacheHit = m.need && c.HashBlockSize < c.SchedulerBlockSize && c.PartialHashHits
	m.sharedPrefix = m.partialCacheHit && c.SharedPrefixCheckpoint
	return m
}

func gcd(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// Needed is need_mamba_block_aligned_split: whether schedule() calls Split.
func (m *MambaSplit) Needed() bool { return m != nil && m.need }

// PartialCacheHit is mamba_partial_cache_hit.
func (m *MambaSplit) PartialCacheHit() bool { return m.partialCacheHit }

// SharedPrefixCheckpoint is mamba_shared_prefix_checkpoint.
func (m *MambaSplit) SharedPrefixCheckpoint() bool { return m.sharedPrefix }

// MambaSplitRequest is the request state Split reads.
type MambaSplitRequest struct {
	NumComputed int // request.num_computed_tokens
	NumPrompt   int // request.num_prompt_tokens
	NumTokens   int // request.num_tokens, prompt plus output
	// SharedPrefixBoundary is request.shared_prefix_boundary, 0 when none.
	SharedPrefixBoundary int
}

// Split is _mamba_block_aligned_split (scheduler.py:597-707@3b3ffc97): it clips a prefill chunk
// of numNew tokens so that it ends where Mamba state must be cached, and returns the chunk's
// length. newLocal and external are num_new_local_computed_tokens and
// num_external_computed_tokens of a request being admitted, 0 for a running one.
func (m *MambaSplit) Split(r MambaSplitRequest, numNew, newLocal, external int) int {
	start := r.NumComputed + newLocal + external
	// Split only during prefill: num_tokens - 1 extends this to a resumed request replaying
	// its output tokens.
	prefillEnd := max(r.NumPrompt, r.NumTokens-1)
	if start >= prefillEnd {
		return numNew
	}

	blockSize := m.cfg.BlockSize
	ckptBlockSize := m.cfg.SchedulerBlockSize
	if m.partialCacheHit {
		ckptBlockSize = m.cfg.HashBlockSize
	}
	lastCachePosition := reusablePrefixLength(r.NumTokens, m.cfg.HashLookahead, blockSize)

	end := start + numNew
	promptCheckpoint := reusablePrefixLength(r.NumPrompt, m.cfg.HashLookahead, ckptBlockSize)
	checkpointPosition := lastCachePosition
	if promptCheckpoint > start {
		checkpointPosition = promptCheckpoint
	}
	useInternalCheckpoint := m.hasCheckpointBlocks && end >= prefillEnd &&
		mambaPrefillCheckpointValid(start, end, checkpointPosition, m.cfg.HashBlockSize, m.alignment)
	if useInternalCheckpoint {
		lastCachePosition = 0
	}
	// Chunk ends must be block aligned, except the prompt's last chunk. A block too wide for
	// one chunk advances sub-block and re-aligns at the next boundary.
	if end < prefillEnd {
		maxPrefillTokens := m.cfg.MaxNumScheduledTokens
		if t := m.cfg.LongPrefillTokenThreshold; t > 0 {
			maxPrefillTokens = min(maxPrefillTokens, t)
		}
		alignedEnd := end / blockSize * blockSize
		if alignedEnd > start || blockSize <= maxPrefillTokens {
			end = alignedEnd
		}
	}

	nextBlockBoundary := (start/blockSize + 1) * blockSize
	tailBoundary := 0
	if m.partialCacheHit && !useInternalCheckpoint {
		tailBoundary = promptCheckpoint
	}
	junction := r.SharedPrefixBoundary
	// Floored to the block grid: a sub-block junction's state is not separately cacheable, and a
	// chunk starting mid-block must still stop at the block boundary.
	blockFloored := junction / blockSize * blockSize
	junctionStop := blockFloored
	if m.sharedPrefix && junction <= r.NumPrompt {
		junctionStop = junction
	}

	var stops [4]int
	if start%blockSize != 0 && !useInternalCheckpoint {
		stops[0] = nextBlockBoundary
	}
	stops[1] = lastCachePosition
	if lastCachePosition < tailBoundary && tailBoundary < r.NumPrompt {
		stops[2] = tailBoundary
	}
	if start < junction && junction < end {
		stops[3] = junctionStop
	}
	// Stop at the earliest mandatory position strictly inside the chunk.
	for _, s := range stops {
		if start < s && s < end {
			end = min(end, s)
		}
	}
	return max(end-start, 0)
}

// reusablePrefixLength is get_reusable_prefix_length (vllm/v1/kv_cache_interface.py:709-719@3b3ffc97).
// Unexported and local to this file: core/kv carries the same function for the KV manager.
func reusablePrefixLength(numTokens, hashLookahead, alignment int) int {
	limit := max(0, numTokens-max(1, hashLookahead))
	return limit / alignment * alignment
}

// mambaPrefillCheckpointValid is is_mamba_prefill_checkpoint_valid
// (vllm/v1/kv_cache_interface.py:722-739@3b3ffc97): whether a backend can export the checkpoint
// in this query. alignment 0 stands for None. Unexported and local to this file.
func mambaPrefillCheckpointValid(queryStart, queryEnd, checkpointPosition, hashBlockSize, alignment int) bool {
	if alignment <= 0 {
		return false
	}
	return queryStart%hashBlockSize == 0 &&
		queryStart+hashBlockSize <= checkpointPosition &&
		checkpointPosition < queryEnd &&
		(checkpointPosition-queryStart)%alignment == 0
}
