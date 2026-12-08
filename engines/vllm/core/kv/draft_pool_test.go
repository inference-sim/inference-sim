// Original to blis-vllm. The laws are vLLM's own --draft-kv-pool tests
// (tests/v1/core/test_kv_cache_planning.py:2469-2590@6cec31a2, build pr-72024); the numbers are
// _private_pool_num_blocks (vllm/v1/core/kv_cache_planning.py:647-694@6cec31a2) worked by hand on
// the inputs each case states.

package kv

import "testing"

// The drafter pool holds one tail per running request, the tails of in-flight chunks, one
// admission's cap headroom, capped at every request at its cap; on top, async loads at their cap,
// the cached fraction of the running tails, and the null block.
func TestDraftPoolNumBlocks(t *testing.T) {
	// An 8-token window, 1 draft, 2 steps in flight, 4-token blocks: a tail is
	// cdiv(8 + 1*2, 4) + 1 = 4 blocks and the cap (100 in-flight tokens) 3 tails, 12 blocks.
	g := DraftPoolGroup{Group: Group{Kind: SlidingWindow, Window: 8,
		DFlash: DFlashParams{On: true, NumSpeculativeTokens: 1, MaxInFlightSteps: 2}}, BlockSize: 4}
	base := DraftPool{MaxNumSeqs: 8, MaxConcurrentBatches: 2, MaxNumBatchedTokens: 256,
		MaxInFlightTokens: 100, MaxModelLen: 1000, CacheFraction: 4}
	with := func(f func(*DraftPool)) DraftPool { p := base; f(&p); return p }
	for _, c := range []struct {
		name   string
		pool   DraftPool
		groups []DraftPoolGroup
		want   int
	}{
		// in_flight 2*(64+16) = 160; running min(32+160+8, 96) = 96; cached ceil(32*4) = 128.
		{"every request at its cap binds", base, []DraftPoolGroup{g}, 1 + 96 + 128},
		// in_flight 2*(64+128) = 384; running min(256+384+8, 768) = 648 < every cap, 768
		// (test_draft_kv_pool_is_sized_for_in_flight_tails_not_every_cap).
		{"in-flight tails bind", with(func(p *DraftPool) { p.MaxNumSeqs = 64; p.CacheFraction = 0 }),
			[]DraftPoolGroup{g}, 1 + 648},
		// One request: 1 + cap + ceil(tail * fraction)
		// (test_draft_kv_pool_never_exceeds_every_request_at_its_cap).
		{"one request", with(func(p *DraftPool) { p.MaxNumSeqs = 1 }), []DraftPoolGroup{g}, 1 + 12 + 16},
		// Four async loads at their cap (test_draft_kv_pool_places_the_drafter_after_the_shared_pool).
		{"async loads at their cap", with(func(p *DraftPool) { p.MaxNumInflightKVLoads = 4 }),
			[]DraftPoolGroup{g}, 1 + 96 + 4*12 + 128},
		// ceil(32 * 0.3) = ceil(9.6) = 10.
		{"a fractional cache share rounds up", with(func(p *DraftPool) { p.CacheFraction = 0.3 }),
			[]DraftPoolGroup{g}, 1 + 96 + 10},
		// Each group adds its blocks; the null block is counted once.
		{"two groups", base, []DraftPoolGroup{g, g}, 1 + 2*(96+128)},
		// max_model_len 6 caps the request at cdiv(6, 4) + 1 = 3 blocks, below a tail: the tail is
		// the cap, min(tail_blocks, cap).
		{"a cap below one tail", with(func(p *DraftPool) { p.MaxModelLen = 6 }), []DraftPoolGroup{g},
			1 + 24 + 96},
	} {
		if got := c.pool.NumBlocks(c.groups); got != c.want {
			t.Errorf("%s: NumBlocks = %d, want %d", c.name, got, c.want)
		}
	}
}

// A tail is the window plus the drafts each in-flight step may still reject, the extra retained
// and lookahead tokens, plus a block for a window that does not start on a block boundary
// (DFlashSlidingWindowManager.tail_blocks, vllm/v1/core/single_type_kv_cache_manager.py:1406-1421@6cec31a2;
// test_draft_kv_pool_tail_is_the_window_plus_in_flight_drafts), and the admission cap is at most
// one tail per in-flight step plus the processed prefix's.
func TestDFlashTailBlocks(t *testing.T) {
	g := Group{Kind: SlidingWindow, Window: 64, DFlash: DFlashParams{On: true, NumSpeculativeTokens: 3,
		MaxInFlightSteps: 2, NumLookaheadTokens: 3}}
	// cdiv(64 + 3*2 + 2 + 3, 16) + 1 = cdiv(75, 16) + 1 = 6.
	if got := dflashTailBlocks(g, 16, 2); got != 6 {
		t.Errorf("tail = %d, want 6", got)
	}
	if c := windowAdmissionBlocks(g, 16, 2, 1<<20, 1<<20); c > (g.DFlash.MaxInFlightSteps+1)*dflashTailBlocks(g, 16, 2) {
		t.Errorf("cap %d exceeds one tail per in-flight step plus the processed one", c)
	}
}

// Only DFlashSlidingWindowManager groups sit in the drafter pool (the assert of
// kv_cache_planning.py:684@6cec31a2).
func TestDraftPoolRefusesAnotherManager(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Error("a plain sliding window in the drafter pool did not panic")
		}
	}()
	DraftPool{MaxNumSeqs: 1, MaxConcurrentBatches: 1, MaxNumBatchedTokens: 16, MaxModelLen: 64}.
		NumBlocks([]DraftPoolGroup{{Group: Group{Kind: SlidingWindow, Window: 8}, BlockSize: 4}})
}

// The drafter's window moves to pool 1 after the target's groups; a model without one, or with
// only drafter windows, is refused with vLLM's message (_pop_draft_kv_pool_layers).
func TestPlaceDraftPool(t *testing.T) {
	d := Group{Kind: SlidingWindow, Window: 32, DFlash: DFlashParams{On: true, NumSpeculativeTokens: 8, MaxInFlightSteps: 1}}
	full, swa := Group{Kind: FullAttention}, Group{Kind: SlidingWindow, Window: 8}
	got, err := PlaceDraftPool([]Group{full, d, swa})
	if err != nil || len(got) != 3 || got[0] != full || got[1] != swa || got[2].PoolID != DraftPoolID || !got[2].DFlash.On {
		t.Fatalf("PlaceDraftPool = %+v, %v; want full, window, then the drafter in pool 1", got, err)
	}
	if _, err := PlaceDraftPool([]Group{full, swa}); err == nil {
		t.Error("no drafter window: want the refusal")
	}
	if _, err := PlaceDraftPool([]Group{d}); err == nil {
		t.Error("drafter windows alone: want the refusal")
	}
}

// Each pool admits on its own free blocks: a drafter pool too small for the request refuses the
// allocation though the shared pool has room (_free_block_deficits, kv_cache_manager.py:599-605,
// 642-657@6cec31a2), and the usage is the fuller pool's (:240-249@6cec31a2).
func TestDraftPoolDeficitRefusesTheAllocation(t *testing.T) {
	d := Group{Kind: SlidingWindow, Window: 8, PoolID: DraftPoolID, DFlash: DFlashParams{On: true, NumSpeculativeTokens: 1, MaxInFlightSteps: 1}}
	groups := []Group{{Kind: FullAttention}, d}
	mk := func(draftBlocks int) *Manager {
		return NewManagerWith(100, 4, 256, true, 0, Options{Groups: groups, MaxInFlightTokens: 64, DraftPoolBlocks: draftBlocks})
	}
	// 16 prompt tokens: 4 full-attention blocks; the window backs 4 blocks (tail cdiv(8+1, 4)+1).
	if m := mk(3); m.Allocate("r", Alloc{New: 16, NumTokens: 16}) {
		t.Error("a 3-block drafter pool (2 usable) admitted a request needing more")
	}
	m := mk(50)
	if !m.Allocate("r", Alloc{New: 16, NumTokens: 16}) {
		t.Fatal("a 50-block drafter pool refused the request")
	}
	if len(m.GroupBlocks(1, "r")) == 0 || m.pools[1].NumFree() == 49 {
		t.Fatalf("the drafter's blocks did not come from its pool: table %v, free %d", m.GroupBlocks(1, "r"), m.pools[1].NumFree())
	}
	if m.Pool.NumFree() != 99-4 {
		t.Errorf("shared pool free %d, want 95: only the target's blocks", m.Pool.NumFree())
	}
	if want := max(m.Pool.Usage(), m.pools[1].Usage()); m.Usage() != want || m.Usage() == m.Pool.Usage() {
		t.Errorf("usage %v, want the fuller pool's %v", m.Usage(), want)
	}
}
