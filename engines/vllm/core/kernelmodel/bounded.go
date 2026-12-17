// Original to blis-vllm.

package kernelmodel

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	latencykernel "github.com/inference-sim/inference-sim/substrate/kernel"
)

// How many pages a request holds in a window ring is vLLM's KV manager rule
// (SlidingWindowManager.max_admission_blocks,
// vllm/v1/core/single_type_kv_cache_manager.py:1101-1127@3b3ffc97), so it is decided here and
// not in the cost model (X3, SUB-6). The kernel lists the rings a request holds and prices the
// pages stated for them.

// WindowRings is what the kernel reports of the rings a request holds.
type WindowRings interface {
	WindowShapes() []latencykernel.WindowShape
	SequenceBoundedBytesPages(pages []int) int64
	RetainedTokens() int
	MaxModelLen() int
}

// BoundedState is a kernel's per-sequence bounded state under the engine's rule for the pages a
// request holds in a window ring.
type BoundedState struct {
	K WindowRings
	// Pages is enginefacts.EngineRules.WindowPagesPerRequest of the release.
	Pages func(c model.Cache, engineBlock, inFlight, extraRetained, maxModelLen int) int
}

// boundedState is the model's.
func (m *Model) boundedState() (BoundedState, error) {
	r, ok := m.k.(WindowRings)
	if !ok {
		return BoundedState{}, fmt.Errorf("kernelmodel: the kernel (%T) does not list its window rings", m.k)
	}
	return BoundedState{K: r, Pages: m.windowPages}, nil
}

// pagesFor is the pages each ring holds for a request with inFlight tokens in flight that has seen
// tokens context tokens; a request that has seen none holds no page.
func (b BoundedState) pagesFor(inFlight, tokens int) []int {
	shapes := b.K.WindowShapes()
	pages := make([]int, len(shapes))
	if tokens < 0 {
		return pages
	}
	for i, w := range shapes {
		pages[i] = b.Pages(w.Cache, w.EngineBlock, inFlight, b.K.RetainedTokens(), tokens)
	}
	return pages
}

// Bytes is the per-sequence bytes of a request's bounded state with inFlightTokens scheduled but
// not yet settled: each window ring at cdiv(window - 1 + extra_retained + inFlightTokens, block) + 1
// pages in whole pool blocks, the state caches and the recurrent state as the kernel's
// SequenceFixedBytes holds them. At 1 + num_spec_tokens it is SequenceFixedBytes, the steady decode
// hold, wherever the drafter retains no extra tokens (all but multi-module MTP); at the engine's
// max_in_flight_tokens it is the kernel's SequenceAdmissionBytes.
func (b BoundedState) Bytes(inFlightTokens int) int64 {
	return b.K.SequenceBoundedBytesPages(b.pagesFor(max(inFlightTokens, 0), b.K.MaxModelLen()))
}

// BytesAt is Bytes for a request that has computed only computedTokens: a window ring holds no
// page for a token it has not seen, so each ring pages min(computedTokens + inFlightTokens,
// window - 1 + extra_retained + inFlightTokens) tokens, plus the page for a window that does not
// start on a page edge. That is the hold vLLM's allocate_slots reaches after
// remove_skipped_blocks: blocks wholly before the window's trailing edge are freed
// (get_num_skipped_tokens, SlidingWindowManager,
// vllm/v1/core/single_type_kv_cache_manager.py:1311-1343@3b3ffc97, applied by remove_skipped_blocks,
// single_type_kv_cache_manager.py:816-855@3b3ffc97), and new ones are allocated only for the tokens
// scheduled (get_num_blocks_to_allocate, single_type_kv_cache_manager.py:287-381@3b3ffc97). Past the window it equals Bytes.
//
// KNOWN over-charge: a ring that has not yet outgrown its window starts on a page edge, so its
// trailing page is charged though vLLM holds none, at most one page a ring.
func (b BoundedState) BytesAt(computedTokens, inFlightTokens int) int64 {
	inFlight := max(inFlightTokens, 0)
	seen := max(computedTokens, 0) + inFlight
	if maxLen := b.K.MaxModelLen(); maxLen > 0 {
		seen = min(seen, maxLen)
	}
	if seen == 0 {
		seen = -1
	}
	return b.K.SequenceBoundedBytesPages(b.pagesFor(inFlight, seen))
}
