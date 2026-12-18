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
//	__________[padding][eviction_interval x draft tokens][window]  and one decode allocation of a page
//
// that is window + eviction_interval x draft + page + page tokens, rounded up to whole pages. The
// engine pages the window with its own page size (the SWA pool is a paged allocator), whatever
// block the graph's cache states. draft is the tokens a step puts in flight (1, or the verify width
// under speculation); a window of no tokens holds none.
func SWAPagesPerRequest(window, page, draft int) int {
	if window <= 0 || page < 1 {
		return 0
	}
	tokens := window + SWAEvictionInterval*max(draft, 1) + 2*page
	return (tokens + page - 1) / page
}
