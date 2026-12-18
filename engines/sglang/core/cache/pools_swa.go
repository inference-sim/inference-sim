// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/model_executor/pool_configurator.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/mem_cache/kv_cache_configurator.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package cache

import "fmt"

// HybridSWA is what sizes the pools of a hybrid sliding-window model, which SGLang splits between a
// full pool and an SWA pool (HybridSWAPoolConfigurator, model_executor/pool_configurator.py:783-1063@c4af57ff).
// The configurator without a fused entry or unified memory, neither of which the engine takes. A drafter's
// layers are in the full pool through the full cell the split starts from, at the drafter's own per-token
// size where SGLang charges each draft layer at the target's (:857-889, _full_cell_bytes :917).
type HybridSWA struct {
	// SWACellBytes is _swa_cell_bytes: the bytes one token takes across the SWA layers on a rank.
	SWACellBytes int64
	// Ratio is swa_full_tokens_ratio resolved: the SWA pool's tokens per full pool token.
	Ratio float64
	// Window is the KV cache configurator's sliding_window_size, the floor the SWA pool must clear.
	Window int
	// RequestCap is compute_swa_request_cap (:1066-1103) when SWARequestCapPoolConfigurator applies
	// (is_applicable, :1124-1138, chosen first by create_memory_pool_configurator, :1902-1905); zero when
	// the ratio sizes the SWA pool.
	RequestCap int
}

// SWARequestCapInput is what compute_swa_request_cap reads: the SWA slots a request holds live, worst
// case, and the prefill chunks or the decode node's extra slots beside them.
type SWARequestCapInput struct {
	PageSize, Window, AttnDPSize, MaxRunningRequests int
	// EvictionInterval is SGLANG_SWA_EVICTION_INTERVAL; DraftTokens is speculative_num_draft_tokens,
	// zero without speculation; DecodeReserve is get_decode_reserve() under speculation.
	EvictionInterval, DraftTokens, DecodeReserve int
	// Decode is a decode node, with DecodeExtraSlots its disaggregation_decode_extra_slots; otherwise
	// ChunkedPrefillSize chunks are in flight, one with DisableOverlap and two without.
	Decode           bool
	DecodeExtraSlots int
	DisableOverlap   bool
	ChunkedPrefill   int
}

// SWARequestCapOf is the request cap that sizes the SWA pool where SWARequestCapPoolConfigurator applies
// (is_applicable, pool_configurator.py:1124-1138@c4af57ff): max_running_requests set, the radix cache
// disabled, and chunked prefill on or a decode node. Zero otherwise, where the ratio sizes the SWA pool.
// The input's MaxRunningRequests is taken from maxRunningRequests.
func SWARequestCapOf(maxRunningRequests *int, disableRadixCache bool, in SWARequestCapInput) int {
	if maxRunningRequests == nil || !disableRadixCache || (!in.Decode && in.ChunkedPrefill <= 0) || in.Window <= 0 {
		return 0
	}
	in.MaxRunningRequests = *maxRunningRequests
	return SWARequestCap(in)
}

// SWARequestCap is compute_swa_request_cap (pool_configurator.py:1066-1103@c4af57ff):
//
//	__________[padding][eviction_interval][window]  and one decode allocation
//
// per running request, plus the chunks in flight (or a decode node's extra slots).
func SWARequestCap(in SWARequestCapInput) int {
	draft := max(in.DraftTokens, 1)
	trailing := in.Window + max(1, in.EvictionInterval)*draft + in.PageSize
	decodeAlloc := in.PageSize
	if in.DraftTokens > 0 {
		// get_decode_reach (mem_cache/allocation_sizing.py:94-96@c4af57ff).
		decodeAlloc = in.DecodeReserve + in.PageSize - 1
	}
	perRequest := trailing + decodeAlloc
	reqs := max(1, in.MaxRunningRequests/max(in.AttnDPSize, 1))
	if in.Decode {
		return perRequest*reqs + (in.Window+in.PageSize)*in.DecodeExtraSlots
	}
	chunks := 2
	if in.DisableOverlap {
		chunks = 1
	}
	return perRequest*reqs + chunks*in.ChunkedPrefill + in.PageSize
}

// HybridSWATokenCapacity is config_from_budget (mem_cache/kv_cache_configurator.py:3525-3562@c4af57ff) for a
// hybrid SWA model: the full pool's tokens (max_total_num_tokens) and the SWA pool's. With the ratio the
// budget buys full_cell + ratio x swa_cell per full token (_recompute_cell_size and calculate_pool_sizes,
// pool_configurator.py:928-946, 1051-1060) and the SWA pool is ratio x the full tokens (_solve_pool_sizes,
// :1003-1035); with a request cap the SWA pool is the cap and the full pool the rest (:1139-1176). Either is
// capped by --max-total-tokens (_apply_token_constraints, kv_cache_configurator.py:3410-3437) and re-sized
// from the cap (calculate_pool_sizes_from_max_tokens).
func HybridSWATokenCapacity(budgetBytes, fullCellBytes int64, s HybridSWA, pageSize int, maxTotalTokens *int) (full, swa int, err error) {
	if pageSize < 1 || fullCellBytes <= 0 || s.SWACellBytes <= 0 {
		return 0, 0, fmt.Errorf("hybrid SWA pools: page size %d, full cell %d bytes, SWA cell %d bytes", pageSize, fullCellBytes, s.SWACellBytes)
	}
	align := func(x int) int { return x / pageSize * pageSize }
	if s.RequestCap > 0 {
		swa = (s.RequestCap + pageSize - 1) / pageSize * pageSize
		fixed := int64(swa) * s.SWACellBytes
		full = align(int((budgetBytes - fixed) / fullCellBytes))
		if full <= 0 {
			return 0, 0, fmt.Errorf("SWA pool cap (%d tokens, %.2f GiB) leaves no room for the full KV pool within the available %.2f GiB. "+
				"Reduce --max-running-requests, lower SGLANG_SWA_EVICTION_INTERVAL, or increase --mem-fraction-static",
				swa, float64(fixed)/(1<<30), float64(budgetBytes)/(1<<30))
		}
		if maxTotalTokens != nil && *maxTotalTokens < full {
			full, swa = align(*maxTotalTokens), min(swa, *maxTotalTokens)
		}
		return full, swa, nil
	}
	solve := func(tokens int) (int, int, error) {
		full, swa := align(tokens), align(int(float64(align(tokens))*s.Ratio))
		// validate_swa_pool_size (:253-271).
		if s.Window > 0 && s.Window+pageSize >= swa {
			return 0, 0, fmt.Errorf("SWA pool (%d tokens) cannot hold even one request: the prefill admission floor is "+
				"sliding_window_size (%d) + page_size (%d). Increase --swa-full-tokens-ratio or the total KV budget", swa, s.Window, pageSize)
		}
		return full, swa, nil
	}
	cell := float64(fullCellBytes) + s.Ratio*float64(s.SWACellBytes)
	if full, swa, err = solve(int(pyFloorDiv(float64(budgetBytes), cell))); err != nil {
		return 0, 0, err
	}
	if maxTotalTokens != nil && *maxTotalTokens < full {
		return solve(*maxTotalTokens)
	}
	return full, swa, nil
}
