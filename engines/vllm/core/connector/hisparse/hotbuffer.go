// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/single_type_kv_cache_manager.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/v1/hisparse/coordinator.py (HiSparseHotManager over _HiSparseAuxiliaryManager,
// update_residency, try_preallocate_hot).

package hisparse

import "fmt"

// HotBuffer is the shared-HMA hot-buffer accounting of HiSparseHotManager
// (vllm/v1/core/single_type_kv_cache_manager.py:3106@3b3ffc97): it "allocates a request's hot
// buffer once it must read from host" (vLLM HiSparse design). A hot buffer is leased from the
// shared GPU pool the hybrid memory allocator owns, NOT a separate allocation, so a lease counts
// against the same free-block pool the resident KV uses.
//
// The trigger is HiSparseCoordinator.update_residency (vllm/v1/hisparse/coordinator.py:525-551,
// 538-540@3b3ffc97): a request that cannot yet read from host keeps its pages pinned and returns
// early WHILE gpu_pool.get_num_free_blocks() >= transition_watermark (and it does not fill its
// admission window); once the free-block count drops strictly below the watermark it calls
// require_hot. So the watermark comparison is strict: a request reads from host when free <
// transition_watermark. The watermark itself is max(hot_cost, num_blocks//10), hot_cost the
// sum of each hot manager's blocks_per_request (coordinator.py:162-163@3b3ffc97): "Requests start
// reading from host once the shared pool runs this low, so admissions find evictable pages rather
// than pinned ones." The admission-window branch (_fills_admission_window) is not modelled here.
type HotBuffer struct {
	// pool is the shared HMA block budget: both resident KV and hot-buffer leases draw it down.
	// gpu_pool.get_num_free_blocks() is pool less the resident use the caller reports and the
	// hot-buffer blocks leased here.
	pool int
	// watermark is transition_watermark in blocks.
	watermark int
	// leases counts the hot-buffer blocks each request holds.
	leases map[string]int
	// held is the total leased blocks, for accounting against the shared pool.
	held int
}

// NewHotBuffer is a hot-buffer model over a shared pool of poolBlocks GPU blocks with the given
// transition watermark. It panics on a negative pool or watermark, a caller error.
func NewHotBuffer(poolBlocks, watermark int) *HotBuffer {
	if poolBlocks < 0 || watermark < 0 {
		panic(fmt.Sprintf("hisparse: hot buffer pool %d watermark %d", poolBlocks, watermark))
	}
	return &HotBuffer{pool: poolBlocks, watermark: watermark, leases: map[string]int{}}
}

// Free is the shared pool's current free-block count (gpu_pool.get_num_free_blocks): the pool less
// the resident use the caller reports and the hot-buffer blocks leased here.
func (h *HotBuffer) Free(residentUse int) int { return h.pool - residentUse - h.held }

// MustReadFromHost reports whether a request must read from host this step: the free-block count,
// after the resident use the caller reports, is strictly below the transition watermark
// (coordinator.py:538-540@3b3ffc97, which returns early WITHOUT asking for a hot buffer while free
// >= watermark). At exactly the watermark the context still fits on GPU and no hot buffer is
// leased.
func (h *HotBuffer) MustReadFromHost(residentUse int) bool {
	return h.Free(residentUse) < h.watermark
}

// Lease preallocates a request's hot region of `upfront` blocks against the shared pool,
// ALL-OR-NOTHING, mirroring HiSparseCoordinator.try_preallocate_hot
// (vllm/v1/hisparse/coordinator.py:502-522@3b3ffc97). The region is admitted only when both gates
// pass, and on refusal nothing is leased (vLLM preallocates the FULL region on success, :519-520,
// or block_pool.get_new_blocks raises on shortfall):
//
//   - it is non-empty and fits the free blocks the caller reports: upfront > 0 and upfront <=
//     available, the `not upfront or upfront > available` guard (:516). `available` is the shared
//     pool's free blocks for the region, Free(residentUse) less any blocks the overall allocation
//     needs up front.
//   - the clean resident blocks the allocation can release immediately cover the allocation's
//     shortfall: reclaimable >= shortfall (:518, get_num_reclaimable_blocks). `shortfall` is the
//     overall allocation's block shortfall the caller computes (0 when the step fits without
//     reclaim); a running request's additional, not-yet-required hot groups add their missing
//     blocks to it (:513-515).
//
// On admission the FULL region is leased and ok is true; the lease accumulates, so a running
// request charging a further hot group adds to what it already holds. Both gates must pass, as in
// the pin, so neither a region that does not fit nor one whose shortfall reclaim cannot fund is
// ever partly granted.
func (h *HotBuffer) Lease(reqID string, upfront, available, reclaimable, shortfall int) (ok bool) {
	if upfront <= 0 || upfront > available {
		return false
	}
	if reclaimable < shortfall {
		return false
	}
	// Never overdraw the shared pool itself: the hot-buffer blocks held, plus this region, must fit
	// the pool (gpu_pool.get_num_free_blocks() is pool - residentUse - held and is never negative).
	// `available` is the caller's free-block count; this self-protects against a stale or wrong one,
	// restoring the invariant the deleted TestHotBufferLeaseNeverUnderflows asserted.
	if h.held+upfront > h.pool {
		return false
	}
	h.leases[reqID] += upfront
	h.held += upfront
	return true
}

// Release returns a request's hot-buffer blocks to the shared pool: on finish, or once its reads
// complete. A request with no lease releases nothing.
func (h *HotBuffer) Release(reqID string) {
	n := h.leases[reqID]
	if n == 0 {
		return
	}
	h.held -= n
	delete(h.leases, reqID)
}

// Leased is the blocks a request currently holds.
func (h *HotBuffer) Leased(reqID string) int { return h.leases[reqID] }

// Leases is a copy of the per-request hot-buffer leases, for the trajectory snapshot. Requests with
// no lease are omitted, as vLLM's hot managers hold no entry for them.
func (h *HotBuffer) Leases() map[string]int {
	out := make(map[string]int, len(h.leases))
	for r, n := range h.leases {
		if n > 0 {
			out[r] = n
		}
	}
	return out
}

// Held is the total hot-buffer blocks leased against the shared pool.
func (h *HotBuffer) Held() int { return h.held }
