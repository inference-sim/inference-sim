// Original to blis-vllm. The cases and their numbers are vLLM's own DFlashSlidingWindowManager
// tests (tests/v1/core/test_single_type_kv_cache_manager.py:324-620@3b3ffc97), driven here through
// the Manager the scheduler calls: an 8-token window, 4-token blocks, 2 drafts and one step in
// flight unless a case states others, so a 10-token tail.

package kv

import (
	"slices"
	"testing"
)

// dflashManager is a manager whose one KV cache group is a DSpark or DFlash drafter's window.
func dflashManager(numBlocks int, caching bool, p DFlashParams) *Manager {
	p.On = true
	return NewManagerWith(numBlocks, 4, 1000, caching, 0, Options{MaxInFlightTokens: 100,
		Groups: []Group{{Kind: SlidingWindow, Window: 8, DFlash: p}}})
}

// resident is the indexes of the request's non-null blocks in group g.
func resident(m *Manager, g int, id string) []int {
	var out []int
	for i, b := range m.GroupBlocks(g, id) {
		if !b.Null {
			out = append(out, i)
		}
	}
	return out
}

// Each chunk backs only its trailing tail, and freeing reaches the tails that later chunks' null
// runs sit above (test_dflash_window_backs_only_each_chunks_tail): two 40-token chunks with a
// lookahead slot back blocks 7-10 and 17-20; 80 processed tokens keep the window from token 73;
// admission subtracts the three held blocks from the eight-block cap (one tail per in-flight step
// plus the processed prefix's, two of four blocks); a 40-token chunk more adds four blocks above
// another null run. A plain sliding window would back every block of each chunk.
func TestDFlashWindowBacksOnlyEachChunksTail(t *testing.T) {
	m := dflashManager(32, false, DFlashParams{NumSpeculativeTokens: 2, MaxInFlightSteps: 1})
	free := m.Pool.NumFree()
	// The second chunk is allocated with the first still in flight, so nothing is freed before it.
	for _, c := range []struct{ computed, inFlight int }{{0, 0}, {40, 40}} {
		before := m.Pool.NumFree()
		if !m.Allocate("r", Alloc{Computed: c.computed, New: 40, Lookahead: 1, InFlight: c.inFlight, NumTokens: c.computed + 40}) {
			t.Fatalf("chunk at %d: allocation refused", c.computed)
		}
		if got := before - m.Pool.NumFree(); got != 4 {
			t.Errorf("chunk at %d: %d blocks allocated, want 4 (the tail only)", c.computed, got)
		}
	}
	if got, want := resident(m, 0, "r"), []int{7, 8, 9, 10, 17, 18, 19, 20}; !slices.Equal(got, want) {
		t.Fatalf("resident blocks %v, want %v", got, want)
	}
	if got := free - m.Pool.NumFree(); got != 8 {
		t.Errorf("%d blocks held, want 8", got)
	}
	m.RemoveSkipped("r", 80, -1)
	if got, want := resident(m, 0, "r"), []int{18, 19, 20}; !slices.Equal(got, want) {
		t.Errorf("after 80 processed tokens resident %v, want %v", got, want)
	}
	if got := free - m.Pool.NumFree(); got != 3 {
		t.Errorf("after 80 processed tokens %d blocks held, want 3", got)
	}
	if got := m.RemainingBlocks("r", 81, 80); got != 5 {
		t.Errorf("reservation for 81 tokens %d, want 5 (cap 8 less 3 held)", got)
	}
	if !m.Allocate("r", Alloc{Computed: 80, New: 40, Lookahead: 1, InFlight: 40, NumTokens: 120}) {
		t.Fatal("third chunk: allocation refused")
	}
	if got := free - m.Pool.NumFree(); got != 7 {
		t.Errorf("after the third chunk %d blocks held, want 7", got)
	}
	if got := m.RemainingBlocks("r", 121, 120); got != 1 {
		t.Errorf("reservation for 121 tokens %d, want 1", got)
	}
	// Freeing returns every backed block, the null runs between the tails included in the scan.
	m.Free("r")
	if got := m.Pool.NumFree(); got != free {
		t.Errorf("after free %d blocks free, want %d", got, free)
	}
}

// An allocation's target tokens count the drafts of every step in flight; if all are rejected the
// next draft step reads the window below the accepted tokens, which must still be backed
// (test_dflash_window_tail_covers_reads_after_rejected_drafts), for every alignment of the tail.
func TestDFlashWindowTailCoversReadsAfterRejectedDrafts(t *testing.T) {
	for _, steps := range []int{1, 2} {
		const k = 3
		m := dflashManager(128, false, DFlashParams{NumSpeculativeTokens: k, MaxInFlightSteps: steps})
		for target := 40; target < 48; target++ {
			id := string(rune('a' + target - 40))
			if !m.Allocate(id, Alloc{New: target, NumTokens: target}) {
				t.Fatalf("steps %d, %d tokens: allocation refused", steps, target)
			}
			bs := m.GroupBlocks(0, id)
			firstRead := target - k*steps - 8 + 1
			if !bs[0].Null {
				t.Errorf("steps %d, %d tokens: block 0 backed, want null", steps, target)
			}
			for i := firstRead / 4; i < len(bs); i++ {
				if bs[i].Null {
					t.Errorf("steps %d, %d tokens: block %d null, but a draft after rejections reads from token %d",
						steps, target, i, firstRead)
				}
			}
		}
	}
}

// The admission cap counts the processed prefix's window and one tail per in-flight step, below the
// plain window bound for many in-flight tokens, and is the plain bound for few
// (test_dflash_window_admission_cap_counts_in_flight_tails).
func TestDFlashWindowAdmissionCapCountsInFlightTails(t *testing.T) {
	g := Group{Kind: SlidingWindow, Window: 8, DFlash: DFlashParams{On: true, NumSpeculativeTokens: 1, MaxInFlightSteps: 2}}
	if got := windowAdmissionBlocks(g, 4, 0, 100, 1000); got != 12 {
		t.Errorf("100 in-flight tokens: cap %d, want 12", got)
	}
	if got := windowAdmissionBlocks(g, 4, 0, 4, 1000); got != 4 {
		t.Errorf("4 in-flight tokens: cap %d, want 4", got)
	}
	plain := Group{Kind: SlidingWindow, Window: 8}
	if got := windowAdmissionBlocks(plain, 4, 0, 100, 1000); got != 28 {
		t.Errorf("plain window, 100 in-flight tokens: cap %d, want 28", got)
	}
}

// A short request never holds more drafter blocks than its tokens span, so admission reserves the
// lesser of that span and the cap (test_dflash_window_admission_reserves_at_most_the_request_span).
func TestDFlashWindowAdmissionReservesAtMostTheRequestSpan(t *testing.T) {
	m := dflashManager(64, false, DFlashParams{NumSpeculativeTokens: 1, MaxInFlightSteps: 2}) // cap 12
	for _, c := range []struct{ tokens, want int }{{5, 2}, {200, 12}} {
		if got := m.RemainingBlocks("r", c.tokens, 0); got != c.want {
			t.Errorf("%d tokens: reservation %d, want %d", c.tokens, got, c.want)
		}
	}
}

// Each allocation also backs the drafts' lookahead slots past its target tokens, so the cap counts
// them: the most blocks a request holds exceeds the cap without lookahead and stays within the cap
// (test_dflash_window_admission_cap_covers_lookahead_slots).
func TestDFlashWindowAdmissionCapCoversLookaheadSlots(t *testing.T) {
	for _, c := range []struct {
		k, lookahead int
		chunks       []int
	}{
		{2, 3, slices.Repeat([]int{5}, 20)},
		{3, 3, append([]int{2}, slices.Repeat([]int{40}, 8)...)},
	} {
		p := DFlashParams{NumSpeculativeTokens: c.k, MaxInFlightSteps: 1, NumLookaheadTokens: c.lookahead}
		m := dflashManager(64, false, p)
		target, maxHeld := 0, 0
		for _, chunk := range c.chunks {
			if !m.Allocate("r", Alloc{Computed: target, New: chunk, Lookahead: c.lookahead, NumTokens: target + chunk}) {
				t.Fatalf("k %d: allocation at %d refused", c.k, target)
			}
			target += chunk
			maxHeld = max(maxHeld, len(resident(m, 0, "r")))
		}
		g := Group{Kind: SlidingWindow, Window: 8, DFlash: DFlashParams{On: true, NumSpeculativeTokens: c.k, MaxInFlightSteps: 1, NumLookaheadTokens: c.lookahead}}
		capped := windowAdmissionBlocks(g, 4, 0, slices.Max(c.chunks), 1000)
		g.DFlash.NumLookaheadTokens = 0
		without := windowAdmissionBlocks(g, 4, 0, slices.Max(c.chunks), 1000)
		if without >= maxHeld || maxHeld > capped {
			t.Errorf("k %d: held at most %d blocks, want above %d (the cap without lookahead) and at most %d", c.k, maxHeld, without, capped)
		}
	}
}

// A prefix hit at h for a request of L tokens needs cached drafter blocks only in
// [L - window + 1, h): the first draft of a 41-token request reads tokens 34..40, so the hit needs
// blocks from 8 on, not the tail's 7 (test_dflash_window_hit_needs_only_the_window_before_request_end).
func TestDFlashWindowHitNeedsOnlyTheWindowBeforeRequestEnd(t *testing.T) {
	for _, c := range []struct {
		cached         []int
		maxLen, blocks int
	}{
		{[]int{8, 9}, 40, 10},
		{[]int{8}, 40, 9},
		{[]int{7, 9}, 40, 8},
		{nil, 24, 6},
	} {
		m := dflashManager(32, true, DFlashParams{NumSpeculativeTokens: 2, MaxInFlightSteps: 1})
		hs := testHashes(10)
		blocks := m.Pool.New(10)
		m.Pool.CacheFull(blocks, hs, 0, 10, StoredRun{Tokens: make([]int64, 40)}, 4)
		m.Pool.Free(blocks)
		for i, b := range blocks {
			if !slices.Contains(c.cached, i) {
				m.Pool.evict(b)
			}
		}
		hit, n := m.dflashHit(hs, c.maxLen, 41, specGroup{spec: m.groups[0].spec, ids: []int{0}})
		if n != c.blocks*4 {
			t.Errorf("cached %v, max %d: hit %d tokens, want %d", c.cached, c.maxLen, n, c.blocks*4)
			continue
		}
		for i, b := range hit[0] {
			if want := i >= 8; !b.Null != want {
				t.Errorf("cached %v: block %d backed %v, want %v", c.cached, i, !b.Null, want)
			}
		}
	}
}

// get_computed_blocks passes the request's length to the lookup (kv_cache_manager.py:353-355,
// kv_cache_coordinator.py:574@3b3ffc97), so a lone DFlash group's hit for a 39-token request
// (reach 7) needs blocks from (39 - 7) / 4 = 8 on, not from (38 - 7) / 4 = 7.
func TestDFlashLoneGroupHitReadsTheRequestLength(t *testing.T) {
	m := dflashManager(32, true, DFlashParams{NumSpeculativeTokens: 2, MaxInFlightSteps: 1})
	hs := testHashes(10)
	blocks := m.Pool.New(10)
	m.Pool.CacheFull(blocks, hs, 0, 10, StoredRun{Tokens: make([]int64, 40)}, 4)
	m.Pool.Free(blocks)
	for i, b := range blocks {
		if i < 8 {
			m.Pool.evict(b)
		}
	}
	if _, n, _ := m.ComputedBlocksWithBoundary(hs, 39); n != 36 {
		t.Fatalf("blocks 8-9 cached, 39 tokens: hit %d tokens, want 36", n)
	}
}

// Dense retention caches every tail a chunk backs, and a replay of the prompt hits up to its last
// block (test_dflash_window_sparse_retention_caches_only_what_a_replay_reads, retention None):
// chunks of 20 and 20 tokens cache blocks 2-4 and 7-9, and a 40-token request hits 36 tokens.
func TestDFlashWindowDenseRetentionCachesEveryTail(t *testing.T) {
	m := dflashManager(32, true, DFlashParams{NumSpeculativeTokens: 2, MaxInFlightSteps: 1})
	hs := testHashes(10)
	for _, start := range []int{0, 20} {
		if !m.Allocate("r", Alloc{Computed: start, New: 20, Hashes: hs, NumTokens: start + 20}) {
			t.Fatalf("chunk at %d refused", start)
		}
	}
	var cached []int
	for i, h := range hs {
		if m.Pool.CachedIn(h, 0) != nil {
			cached = append(cached, i)
		}
	}
	if want := []int{2, 3, 4, 7, 8, 9}; !slices.Equal(cached, want) {
		t.Errorf("cached blocks %v, want %v", cached, want)
	}
	m.Free("r")
	if _, n := m.ComputedBlocks(hs, 40); n != 36 {
		t.Errorf("hit %d tokens, want 36", n)
	}
}

// A KV-connector load has no drafts in flight, so it holds the window's blocks as a plain sliding
// window does (test_dflash_window_load_holds_only_the_window).
func TestDFlashWindowLoadHoldsOnlyTheWindow(t *testing.T) {
	for _, ext := range []int{40, 41, 43} {
		held := func(g Group) []int {
			m := NewManagerWith(32, 4, 1000, false, 0, Options{MaxInFlightTokens: 100, Groups: []Group{g}})
			if !m.Allocate("r", Alloc{External: ext, NumTokens: ext}) {
				t.Fatalf("%d external tokens: refused", ext)
			}
			return resident(m, 0, "r")
		}
		d := held(Group{Kind: SlidingWindow, Window: 8, DFlash: DFlashParams{On: true, NumSpeculativeTokens: 2, MaxInFlightSteps: 1}})
		p := held(Group{Kind: SlidingWindow, Window: 8})
		if !slices.Equal(d, p) || d[0] != (ext-8+1)/4 {
			t.Errorf("%d external tokens: DFlash holds %v, plain %v, want equal from block %d", ext, d, p, (ext-8+1)/4)
		}
	}
}

// A chunk past a KV-connector load leaves the loaded blocks below its tail null, and the predictor
// counts exactly the blocks it backs (test_dflash_window_chunk_after_load_backs_only_its_tail).
func TestDFlashWindowChunkAfterLoadBacksOnlyItsTail(t *testing.T) {
	for _, c := range []struct {
		target   int
		resident []int
	}{
		{40, []int{8, 9}},
		{45, []int{8, 9, 10, 11}},
		{52, []int{10, 11, 12}},
		{80, []int{17, 18, 19}},
	} {
		m := dflashManager(32, false, DFlashParams{NumSpeculativeTokens: 2, MaxInFlightSteps: 1})
		free := m.Pool.NumFree()
		const ext = 40
		want := m.toAllocateMain("r", c.target, c.target, make([][]*Block, 1), ext, 0, false, 0, -1)
		if !m.Allocate("r", Alloc{External: ext, New: c.target - ext, NumTokens: c.target}) {
			t.Fatalf("%d tokens: refused", c.target)
		}
		if got := resident(m, 0, "r"); !slices.Equal(got, c.resident) {
			t.Errorf("%d tokens: resident %v, want %v", c.target, got, c.resident)
		}
		if got := free - m.Pool.NumFree(); got != want {
			t.Errorf("%d tokens: %d blocks allocated, the predictor said %d", c.target, got, want)
		}
	}
}

// A drafter that projects its context K/V puts its sliding-window layers under
// DFlashSlidingWindowManager (attention.py:731-745@3b3ffc97): a group of their own, apart from a
// target window of the same size, while the target's windows and every other drafter's keep
// SlidingWindowManager.
func TestADSparkDraftersWindowIsDFlashsManager(t *testing.T) {
	layers := []Layer{
		{Spec: LayerFull, KVHeads: 1, HeadSize: 1},
		{Spec: LayerSlidingWindow, Window: 8, KVHeads: 1, HeadSize: 1},
		{Spec: LayerSlidingWindow, Window: 8, KVHeads: 1, HeadSize: 1, Draft: true},
	}
	p := DFlashParams{On: true, NumSpeculativeTokens: 8, MaxInFlightSteps: 2, NumLookaheadTokens: 8}
	groups, err := GroupLayers(layers, GroupOptions{DFlash: p, BlockSize: 4})
	if err != nil {
		t.Fatal(err)
	}
	var dflash, plain int
	for _, g := range groups {
		if g.Kind == SlidingWindow && g.DFlash.On {
			dflash++
			if g.DFlash != p {
				t.Errorf("DFlash group params %+v, want %+v", g.DFlash, p)
			}
		} else if g.Kind == SlidingWindow {
			plain++
		}
	}
	if dflash != 1 || plain != 1 {
		t.Errorf("groups %+v: want one DFlash window (the drafter's) and one plain (the target's)", groups)
	}
	groups, err = GroupLayers(layers, GroupOptions{BlockSize: 4})
	if err != nil {
		t.Fatal(err)
	}
	for _, g := range groups {
		if g.DFlash.On {
			t.Errorf("without a context-projecting drafter group %+v is DFlash's", g)
		}
	}
}

// Beside the target's full attention the coordinator asks the drafter's window for a hit with
// num_request_tokens = max_cache_hit_length + 1 (kv_cache_coordinator.py:737-738@3b3ffc97): a
// 41-token request whose drafter window caches only block 8 hits 36 tokens, the full-attention
// group cut to them. SlidingWindowManager would need two contiguous window blocks and hit nothing.
func TestTheHybridCoordinatorAsksTheDFlashWindowForTheRequestsEnd(t *testing.T) {
	m := NewManagerWith(64, 4, 1000, true, 0, Options{MaxInFlightTokens: 100, Groups: []Group{
		{Kind: FullAttention},
		{Kind: SlidingWindow, Window: 8, DFlash: DFlashParams{On: true, NumSpeculativeTokens: 2, MaxInFlightSteps: 1}}}})
	hs := testHashes(10)
	for g := uint32(0); g < 2; g++ {
		blocks := m.Pool.New(10)
		m.Pool.CacheFullMaskedIn(g, blocks, hs, 0, 10, StoredRun{Tokens: make([]int64, 40)}, 4, nil)
		m.Pool.Free(blocks)
		if g == 1 {
			for i, b := range blocks {
				if i != 8 {
					m.Pool.evict(b)
				}
			}
		}
	}
	hit, n := m.ComputedBlocks(hs, 41)
	if n != 36 {
		t.Fatalf("hit %d tokens, want 36", n)
	}
	if len(hit[0]) != 9 || len(hit[1]) != 9 || hit[1][8].Null || !hit[1][7].Null {
		t.Errorf("hit blocks: full %d, window %d (block 8 backed %v, block 7 null %v); want 9 each, only block 8 backed",
			len(hit[0]), len(hit[1]), !hit[1][8].Null, hit[1][7].Null)
	}
}

// A bucket of only a drafter's sliding-window layers does not size the groups
// (_get_kv_cache_groups_uniform_page_size, vllm/v1/core/kv_cache_planning.py:378-391@3b3ffc97;
// 4092096fef): 4 full-attention, 12 window and 1 DSpark draft-window layers are groups of 4, one
// full, three window and one draft group, not 17 groups of one layer.
func TestADraftOnlyWindowBucketDoesNotSizeTheGroups(t *testing.T) {
	var layers []Layer
	for range 4 {
		layers = append(layers, Layer{Spec: LayerFull, KVHeads: 1, HeadSize: 1})
		for range 3 {
			layers = append(layers, Layer{Spec: LayerSlidingWindow, Window: 8, KVHeads: 1, HeadSize: 1})
		}
	}
	layers = append(layers, Layer{Spec: LayerSlidingWindow, Window: 8, KVHeads: 1, HeadSize: 1, Draft: true})
	groups, members, err := groupLayers(layers, GroupOptions{BlockSize: 4,
		DFlash: DFlashParams{On: true, NumSpeculativeTokens: 2, MaxInFlightSteps: 1}})
	if err != nil {
		t.Fatal(err)
	}
	if len(groups) != 5 {
		t.Fatalf("%d groups %v, want 5", len(groups), groups)
	}
	if last := groups[4]; !last.DFlash.On || len(members[4]) != 1 {
		t.Errorf("last group %+v with %d layers, want the drafter's window alone", last, len(members[4]))
	}
}
