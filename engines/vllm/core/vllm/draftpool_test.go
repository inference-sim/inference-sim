// Original to blis-vllm.

package vllm

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
)

// Under build pr-72024 with draft_kv_pool, the drafter's DSpark window runs in its own pool, after
// the target's groups, sized by _private_pool_num_blocks, and the shared pool is planned in the
// memory that pool leaves, over the bytes a block of the target's groups alone
// (get_kv_cache_configs, vllm/v1/core/kv_cache_planning.py:1584-1590, 169-200@6cec31a2).
func TestDraftKVPoolPlansTheSharedPoolInTheMemoryLeft(t *testing.T) {
	const layers = "kv_layers:\n" +
		"- {count: 2, spec: full, num_kv_heads: 1, head_size: 64}\n" +
		"- {count: 1, spec: sliding_window, sliding_window: 512, num_kv_heads: 1, head_size: 64}\n" +
		"- {count: 1, spec: sliding_window, sliding_window: 2048, num_kv_heads: 1, head_size: 64, draft: true}\n"
	// One block of the four layers: 16 tokens x 2 (K, V) x 64 x 2 bytes each = 4096 bytes a layer.
	const avail = int64(64 << 20)
	base := layers + "block_size: 16\nasync_scheduling: false\nmax_num_seqs: 8\nmax_num_batched_tokens: 256\nmax_model_len: 4096\n" +
		"speculative_config: {method: dspark, num_speculative_tokens: 4}\nkv_available_bytes: 67108864\nkv_page_bytes: 16384\n" +
		"num_gpu_blocks: 1000\n"
	cfg, err := decodeConfig(block(t, base+"vllm_build: pr-72024\ndraft_kv_pool: true\n"))
	if err != nil {
		t.Fatal(err)
	}
	s, err := resolve(cfg)
	if err != nil {
		t.Fatal(err)
	}
	g := s.sched.KVGroups
	last := g[len(g)-1]
	if last.PoolID != kv.DraftPoolID || !last.DFlash.On || last.Window != 2048 {
		t.Fatalf("groups %+v: want the drafter's 2048 window last, in pool 1", g)
	}
	for _, x := range g[:len(g)-1] {
		if x.PoolID != 0 {
			t.Fatalf("a target group in pool %d", x.PoolID)
		}
	}
	// The drafter pool's size from the resolved scheduler, as vLLM computes it.
	want := kv.DraftPool{MaxNumSeqs: 8, MaxConcurrentBatches: 1, MaxNumBatchedTokens: 256, MaxInFlightTokens: 256,
		MaxModelLen: 4096, CacheFraction: 4}.NumBlocks([]kv.DraftPoolGroup{{Group: last, BlockSize: 16,
		ExtraRetained: max(0, s.sched.Spec.PrefillLookahead-1)}})
	if s.sched.DraftPoolBlocks != want {
		t.Errorf("drafter pool %d blocks, want %d", s.sched.DraftPoolBlocks, want)
	}
	// The drafter's group is one 4096-byte layer a block; the target's groups (two full, one
	// window) take a block of 4096 bytes per layer of the widest group, kv.PoolBytesPerBlock.
	sharedPer, err := kv.PoolBytesPerBlock([]kv.Layer{{Spec: kv.LayerFull, KVHeads: 1, HeadSize: 64, ElemBytes: 2},
		{Spec: kv.LayerFull, KVHeads: 1, HeadSize: 64, ElemBytes: 2},
		{Spec: kv.LayerSlidingWindow, Window: 512, KVHeads: 1, HeadSize: 64, ElemBytes: 2}}, kv.GroupOptions{}, 16)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := s.sched.NumBlocks, int((avail-4096*int64(want))/sharedPer); got != want {
		t.Errorf("shared pool %d blocks, want (%d - 4096 x %d) / %d = %d", got, avail, s.sched.DraftPoolBlocks, sharedPer, want)
	}

	// The same block without the flag is the pin's plan: one pool of the stated num_gpu_blocks.
	cfg, err = decodeConfig(block(t, base+"vllm_build: pr-72024\n"))
	if err != nil {
		t.Fatal(err)
	}
	if s, err = resolve(cfg); err != nil || s.sched.DraftPoolBlocks != 0 || s.sched.NumBlocks != 1000 {
		t.Fatalf("without draft_kv_pool: %v, pool %d, blocks %d", err, s.sched.DraftPoolBlocks, s.sched.NumBlocks)
	}
}

// kv_available_bytes without kv_page_bytes beside --draft-kv-pool is a caller's error: planning the
// drafter pool on top of a pool sized from every layer's memory would count it twice, so it is
// refused rather than run.
func TestDraftKVPoolRefusesMemoryWithoutItsPage(t *testing.T) {
	const layers = "kv_layers:\n" +
		"- {count: 1, spec: full, num_kv_heads: 1, head_size: 64}\n" +
		"- {count: 1, spec: sliding_window, sliding_window: 2048, num_kv_heads: 1, head_size: 64, draft: true}\n"
	cfg, err := decodeConfig(block(t, layers+"block_size: 16\nnum_gpu_blocks: 1000\nkv_available_bytes: 67108864\n"+
		"speculative_config: {method: dspark, num_speculative_tokens: 4}\nvllm_build: pr-72024\ndraft_kv_pool: true\n"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := resolve(cfg); err == nil || !strings.Contains(err.Error(), "counted twice") {
		t.Fatalf("resolve = %v, want the double count refused", err)
	}
}

// Under --draft-kv-pool the router's KV usage is vLLM's: the fullest block pool's
// (KVCacheManager.usage, vllm/v1/core/kv_cache_manager.py:240-249@6cec31a2). A request whose
// drafter window fills more of the small drafter pool than of the shared pool reports the
// drafter pool's fraction through Snapshot, in the shared pool's blocks.
func TestDraftKVPoolSnapshotReportsTheFullestPool(t *testing.T) {
	e := mustEngine(t, "kv_layers:\n"+
		"- {count: 2, spec: full, num_kv_heads: 1, head_size: 64}\n"+
		"- {count: 1, spec: sliding_window, sliding_window: 2048, num_kv_heads: 1, head_size: 64, draft: true}\n"+
		"speculative_config: {method: dspark, num_speculative_tokens: 4}\nnum_gpu_blocks: 4000\n"+
		"vllm_build: pr-72024\ndraft_kv_pool: true\n")
	if e.s.KV.NumPools() != 2 {
		t.Fatalf("%d block pools, want the shared and the drafter's", e.s.KV.NumPools())
	}
	if err := e.Add(req("a", 64, 4), 0); err != nil {
		t.Fatal(err)
	}
	if b, err := e.Schedule(0); err != nil || b.Empty() {
		t.Fatalf("schedule: %v %v", b, err)
	}
	shared := e.s.KV.Pool
	if e.s.KV.FullestPool() == shared {
		t.Fatalf("shared pool usage %v is the fullest, %v overall: the case needs the drafter pool fuller",
			shared.Usage(), e.s.KV.Usage())
	}
	s := e.Snapshot()
	if s.KVBlocksTotal != int64(shared.NumBlocks()-1) {
		t.Errorf("KVBlocksTotal %d, want the shared pool's %d", s.KVBlocksTotal, shared.NumBlocks()-1)
	}
	got, want := float64(s.KVBlocksUsed)/float64(s.KVBlocksTotal), e.s.KV.Usage()
	if got < want || got > want+1/float64(s.KVBlocksTotal) {
		t.Errorf("Snapshot usage %d/%d = %v, want the fullest pool's %v (shared %v)",
			s.KVBlocksUsed, s.KVBlocksTotal, got, want, shared.Usage())
	}
}
