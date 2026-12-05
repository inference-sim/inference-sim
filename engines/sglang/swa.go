// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/model_executor/pool_configurator.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/environ.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package blissglang

// SWAEvictionInterval is SGLANG_SWA_EVICTION_INTERVAL's default (environ.py:820@c4af57ff): the
// scheduler releases a request's window slots once the tokens behind its window outnumber this
// interval (ScheduleBatch.maybe_evict_swa, managers/schedule_batch.py:3616@c4af57ff).
const SWAEvictionInterval = 128

// SWAPagesPerRequest is the pages a running request holds in a sliding-window cache, from the worst case
// SGLang sizes the DeepSeek-V4 pool for (compute_swa_request_cap, model_executor/pool_configurator.py:1068-1103@c4af57ff):
//
//	per request = window + eviction_interval x draft + page          (trailing tokens)
//	            + decode_alloc                                       (a page; with speculation get_decode_reach)
//
// draft is speculative_num_draft_tokens, 1 without speculation. Without speculation decode_alloc is one
// page. With it, decode_alloc is get_decode_reach(page) = get_decode_reserve() + page - 1
// (mem_cache/allocation_sizing.py:60-96@c4af57ff), and get_decode_reserve() is twice one step's write,
// 2 x max(num_steps x topk, num_draft_tokens), so writeLen = max(num_steps x topk, num_draft_tokens)
// and 0 means no speculation. The result is rounded up to whole pages: the engine pages the window
// with its own page size (the SWA pool is a paged allocator), whatever block the graph's cache
// states. A window of no tokens holds none.
func SWAPagesPerRequest(window, page, draft, writeLen int) int {
	if window <= 0 || page < 1 {
		return 0
	}
	decodeAlloc := page
	if writeLen > 0 {
		decodeAlloc = 2*writeLen + page - 1
	}
	tokens := window + SWAEvictionInterval*max(draft, 1) + page + decodeAlloc
	return (tokens + page - 1) / page
}
