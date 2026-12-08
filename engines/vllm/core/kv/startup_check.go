// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/kv_cache_utils.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408):
// the start-up memory check of get_kv_cache_configs (:2627-2646), _check_enough_kv_cache_memory
// (:1003-1040), _max_memory_usage_bytes_from_groups (:2337-2366) and
// _estimate_max_model_len_from_groups (:2369-2412); with each spec's max_memory_usage_bytes
// (vllm/v1/kv_cache_interface.py: FullAttentionSpec :602-607, SlidingWindowSpec :859-896,
// CircularBufferSpec :923-926, MambaSpec :1077-1092, UniformTypeKVCacheSpecs :1315-1319).

package kv

import (
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// RequestLimits are the scheduler settings one request's KV memory is bounded by at start-up.
type RequestLimits struct {
	// MaxModelLen is model_config.max_model_len.
	MaxModelLen int
	// MaxInFlightTokens is max_in_flight_tokens (vllm/config/vllm.py:668-677@3b3ffc97):
	// max_concurrent_batches x max_num_batched_tokens, what a sliding window holds beyond its
	// window while those tokens settle.
	MaxInFlightTokens int
	// ExtraRetained is a sliding window's extra_retained_tokens, num_prefill_lookahead_tokens - 1
	// (get_global_kv_cache_groups, kv_cache_planning.py:1551-1560@3b3ffc97).
	ExtraRetained int
	// DCP is decode_context_parallel_size; 0 and 1 are off. A DCP-sharded full-attention group's
	// request is max_model_len / DCP tokens a rank: SingleTypeKVCacheManager.max_allocated_blocks_per_request
	// divides the length by it before counting blocks (vllm/v1/core/single_type_kv_cache_manager.py:
	// 139-142@3b3ffc97), cdiv(cdiv(max_model_len, dcp), block_size) = cdiv(max_model_len,
	// block_size x dcp). Only full-attention groups are sharded (dcpSharded).
	DCP int
	// DenseRetention is prefix_cache_retention_interval None (vllm/config/cache.py:289@3b3ffc97);
	// false is its default 0. With 0 a Mamba group may hold a decode state (MambaDecodeHold).
	DenseRetention bool
	// AttnBlockSize is cache_config.block_size, the attention block size; 0 is the engine block
	// size MaxRequestBlocks is given.
	AttnBlockSize int
	// Hint is how the start-up messages tell the user to make room (MemoryHint); the zero value
	// is the hint without the extensible KV cache.
	Hint MemoryHint
}

// MemoryHint is what _more_kv_cache_memory_hint reads (vllm/v1/core/kv_cache_planning.py:
// 63-96@3b3ffc97).
type MemoryHint struct {
	// Extensible is cache_config.enable_extensible_kv_cache as it resolved.
	Extensible bool
	// Utilization is cache_config.resolved_gpu_memory_utilization.
	Utilization float64
	// AfterWarmup is after_warmup: the KV cache was sized after CUDA graph capture and warmup, as
	// the extensible KV cache's measured pool is (shrink_kv_cache_configs,
	// kv_cache_planning.py:1639-1646@3b3ffc97).
	AfterWarmup bool
}

// String is _more_kv_cache_memory_hint (vllm/v1/core/kv_cache_planning.py:63-96@3b3ffc97), word
// for word.
func (h MemoryHint) String() string {
	if !h.Extensible {
		return "Try increasing `gpu_memory_utilization` when initializing the engine " +
			"(this flag also controls CPU memory reservation on the CPU backend, despite its name)."
	}
	usedBy, graphs := "the model and its activations", ""
	if h.AfterWarmup {
		usedBy = "the model, its activations, CUDA graphs and warmup"
		graphs = " CUDA graphs take less with fewer or smaller capture sizes in the compilation config."
	}
	if h.Utilization < 1.0 {
		return fmt.Sprintf("The KV cache gets what is left after %s within `gpu_memory_utilization`=%s; "+
			"increase it (with the extensible KV cache it defaults to 1.0) or decrease `max_model_len` or "+
			"`max_num_seqs`.%s", usedBy, pyFloat(h.Utilization), graphs)
	}
	return fmt.Sprintf("The extensible KV cache already takes all device memory left after %s; decrease "+
		"`max_model_len` or `max_num_seqs`, or the model needs a device with more memory.%s", usedBy, graphs)
}

// conservingMemory is the documentation page vLLM's start-up messages end on
// (kv_cache_planning.py:110, 136@3b3ffc97).
const conservingMemory = "See https://docs.vllm.ai/en/latest/configuration/conserving_memory/ for more details."

// NoMemoryMessage is _check_enough_kv_cache_memory's refusal of a cache with no memory
// (vllm/v1/core/kv_cache_planning.py:106-112@3b3ffc97).
func NoMemoryMessage(h MemoryHint) string {
	return "No available memory for the cache blocks. " + h.String() + " " + conservingMemory
}

// FormatGiB is format_gib (vllm/utils/mem_utils.py:31-32@3b3ffc97): bytes in GiB rounded to two
// places, as Python prints the float.
func FormatGiB(b int64) string { return pyFloat(math.Round(float64(b)/(1<<30)*100) / 100) }

// TooSmallMessage is _check_enough_kv_cache_memory's refusal of a cache that cannot hold one
// request of max_model_len tokens (vllm/v1/core/kv_cache_planning.py:118-138@3b3ffc97); estimated
// is _estimate_max_model_len_from_groups' answer, 0 for none.
func TooSmallMessage(maxModelLen int, neededBytes, availableBytes int64, estimated int, h MemoryHint) string {
	estimatedMsg := ""
	if estimated > 0 {
		estimatedMsg = fmt.Sprintf("Based on the available memory, the estimated maximum model length is %d. ", estimated)
	}
	return fmt.Sprintf("To serve at least one request with the model's max seq len (%d), (%s GiB KV cache is "+
		"needed, which is larger than the available KV cache memory (%s GiB). %s%s Decreasing `max_model_len` "+
		"also reduces what is needed. %s", maxModelLen, FormatGiB(neededBytes), FormatGiB(availableBytes),
		estimatedMsg, h.String(), conservingMemory)
}

// MaxRequestBlocks is the pool blocks one request of limits.MaxModelLen tokens takes at most,
// over the layers' KV cache groups: _max_memory_usage_bytes_from_groups over the pool's bytes
// per block (kv_cache_planning.py:1085-1110@3b3ffc97). Every group claims its own blocks from the
// one pool, so a request's blocks are the sum over groups of what its spec holds, in pages:
//
//   - full attention (and MLA, and an indexer): every token, cdiv(max_model_len, block_size);
//   - a sliding window: its admission cap, cdiv(min(window - 1 + extra_retained +
//     max_in_flight_tokens, max_model_len), block_size) + 1 (max_admission_blocks_per_request);
//   - a circular buffer: its one ring block;
//   - a Mamba group: its states, 1 + num_speculative_blocks pages without prefix caching, 2 +
//     decode_hold + num_speculative_blocks + num_prefill_checkpoint_blocks with it
//     (MambaManager.max_allocated_blocks_per_request, single_type_kv_cache_manager.py:1884-1915@3b3ffc97).
//
// A group of several layers is UniformTypeKVCacheSpecs, the most pages any of its layers takes
// (max_memory_usage_pages); the layers of one group share its block size and kind, so that is
// the group's own count.
func MaxRequestBlocks(layers []Layer, o GroupOptions, blockSize int, limits RequestLimits) (int64, error) {
	groups, err := GroupLayers(layers, o.at(blockSize))
	if err != nil {
		return 0, err
	}
	var total int64
	for _, g := range groups {
		bs := g.BlockSize
		if bs == 0 {
			bs = blockSize
		}
		if bs <= 0 {
			return 0, fmt.Errorf("kv: a KV cache group of block size %d", bs)
		}
		l := limits
		if l.AttnBlockSize == 0 {
			l.AttnBlockSize = blockSize
		}
		total += int64(groupRequestPages(g, bs, l))
	}
	return total, nil
}

// groupRequestPages is one group's pages for one request at limits (the spec's
// max_memory_usage_bytes over its page_size_bytes).
func groupRequestPages(g Group, blockSize int, limits RequestLimits) int {
	switch g.Kind {
	case CircularBuffer:
		return 1
	case Mamba:
		if mambaMode(g.MambaCacheMode) == "align" {
			return 2 + MambaDecodeHold(blockSize, limits) + g.MambaSpeculativeBlocks + g.MambaCheckpointBlocks
		}
		return 1 + g.MambaSpeculativeBlocks
	case SlidingWindow, SlidingWindowMLA:
		return windowAdmissionBlocks(g, blockSize, limits.ExtraRetained, limits.MaxInFlightTokens, limits.MaxModelLen)
	default:
		if limits.DCP > 1 && g.dcpSharded() {
			return cdiv(cdiv(limits.MaxModelLen, limits.DCP), blockSize)
		}
		return cdiv(limits.MaxModelLen, blockSize)
	}
}

// MambaDecodeHold is MambaManager.max_allocated_blocks_per_request's decode_hold
// (vllm/v1/core/single_type_kv_cache_manager.py:1893-1914@3b3ffc97; 8e7295ed44): with prefix
// caching, sparse retention (interval 0) holds the decode state at the last boundary of the common
// block grid; when the attention block x DCP is coarser than the Mamba block of mambaBlockSize
// tokens, the held state lags the running one and takes a third block. 1 then, else 0.
func MambaDecodeHold(mambaBlockSize int, limits RequestLimits) int {
	attn := limits.AttnBlockSize
	if attn == 0 {
		attn = mambaBlockSize
	}
	if !limits.DenseRetention && attn*max(limits.DCP, 1) > mambaBlockSize {
		return 1
	}
	return 0
}

// MaxNumBlocksPerReq is MambaManager.max_num_blocks_per_req (single_type_kv_cache_manager.py:1926-1935@3b3ffc97)
// for a Mamba group of block size blockSize: the width of its block-table row. In align mode the
// row is position-indexed over the whole sequence, cdiv(maxLen, block size) + num_speculative_blocks,
// though only 2 + num_speculative_blocks states are resident; in none mode it is the pages the
// request holds, 1 + num_speculative_blocks.
func MaxNumBlocksPerReq(g Group, blockSize, maxLen int) (int, error) {
	if g.Kind != Mamba {
		return 0, fmt.Errorf("kv: max_num_blocks_per_req is a Mamba group's; this group is kind %d", g.Kind)
	}
	if mambaMode(g.MambaCacheMode) == "align" {
		if blockSize <= 0 {
			return 0, fmt.Errorf("kv: a Mamba group of block size %d", blockSize)
		}
		return cdiv(maxLen, blockSize) + g.MambaSpeculativeBlocks, nil
	}
	return 1 + g.MambaSpeculativeBlocks, nil
}

// EstimateMaxModelLen is _estimate_max_model_len_from_groups (kv_cache_planning.py:1113-1160@3b3ffc97):
// the longest max_model_len, at most limits.MaxModelLen, whose one request fits availBlocks pool
// blocks, by vLLM's binary search; 0 when one token does not fit.
func EstimateMaxModelLen(layers []Layer, o GroupOptions, blockSize int, limits RequestLimits, availBlocks int64) (int, error) {
	fits := func(n int) (bool, error) {
		l := limits
		l.MaxModelLen = n
		need, err := MaxRequestBlocks(layers, o, blockSize, l)
		return need <= availBlocks, err
	}
	ok, err := fits(1)
	if err != nil || !ok {
		return 0, err
	}
	left, right, result := 1, limits.MaxModelLen, 1
	for left <= right {
		mid := (left + right) / 2
		ok, err := fits(mid)
		if err != nil {
			return 0, err
		}
		if ok {
			result, left = mid, mid+1
		} else {
			right = mid - 1
		}
	}
	return result, nil
}

// CheckEnoughKVCacheMemory is vLLM's start-up check that a rank's KV cache holds one request of
// max_model_len tokens (get_kv_cache_configs, kv_cache_planning.py:1426-1447@3b3ffc97, calling
// _check_enough_kv_cache_memory, :99-138): the pool less the null block BlockPool holds back
// must take MaxRequestBlocks. In whole blocks of the pool, needed = bytes_per_block x blocks <=
// available - bytes_per_block is blocks <= num_blocks - 1, where num_blocks =
// available // bytes_per_block (get_kv_cache_configs, :1456-1461).
//
// numBlocks is the rank's pool. bytesPerBlock is the pool's bytes per block (PoolBytesPerBlock)
// when the caller knows the pool's bytes, which gives vLLM's message in GiB; 0 states the
// numbers in blocks.
func CheckEnoughKVCacheMemory(layers []Layer, o GroupOptions, blockSize int, limits RequestLimits,
	numBlocks, bytesPerBlock, availableBytes int64) error {
	usable := numBlocks - 1
	if usable <= 0 {
		return errors.New("kv: " + NoMemoryMessage(limits.Hint))
	}
	need, err := MaxRequestBlocks(layers, o, blockSize, limits)
	if err != nil {
		return err
	}
	if need <= usable {
		return nil
	}
	estimated, err := EstimateMaxModelLen(layers, o, blockSize, limits, usable)
	if err != nil {
		return err
	}
	if bytesPerBlock > 0 {
		// The available memory is the pool's less the null block (check_memory,
		// kv_cache_planning.py:1429-1436@3b3ffc97).
		return errors.New("kv: " + TooSmallMessage(limits.MaxModelLen, need*bytesPerBlock, availableBytes-bytesPerBlock,
			estimated, limits.Hint))
	}
	// Without the pool's bytes the numbers are blocks; the rest of the message is vLLM's.
	estimatedMsg := ""
	if estimated > 0 {
		estimatedMsg = fmt.Sprintf("Based on the available memory, the estimated maximum model length is %d. ", estimated)
	}
	return fmt.Errorf("kv: To serve at least one request with the model's max seq len (%d), %d KV cache blocks are "+
		"needed, which is more than the %d blocks the pool holds beside the null block. %s%s Decreasing "+
		"`max_model_len` also reduces what is needed. %s", limits.MaxModelLen, need, usable, estimatedMsg,
		limits.Hint, conservingMemory)
}

// pyFloat is a float as Python's repr prints it for these figures: shortest digits, and ".0" on a
// whole number (format_gib returns round(x, 2), vllm/utils/mem_utils.py:31-32@3b3ffc97).
func pyFloat(f float64) string {
	s := strconv.FormatFloat(f, 'f', -1, 64)
	if !strings.Contains(s, ".") {
		s += ".0"
	}
	return s
}
