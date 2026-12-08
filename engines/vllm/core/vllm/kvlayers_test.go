// Original to blis-vllm.

package vllm

import (
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
)

// An engine block's kv_layers become the scheduler's KV cache groups, as vLLM groups them:
// gpt-oss-120b's alternating window and full layers are two groups, window first, and with the
// hybrid manager disabled one full-attention group; a spec name it does not know is refused.
func TestKVLayersAreTheSchedulersGroups(t *testing.T) {
	const gptOSS = "kv_layers:\n" +
		"- {count: 1, spec: sliding_window, sliding_window: 128, num_kv_heads: 1, head_size: 64}\n" +
		"- {count: 1, spec: full, num_kv_heads: 1, head_size: 64}\n" +
		"- {count: 1, spec: sliding_window, sliding_window: 128, num_kv_heads: 1, head_size: 64}\n" +
		"- {count: 1, spec: full, num_kv_heads: 1, head_size: 64}\n"
	for _, c := range []struct {
		extra string
		want  []kv.Group
	}{
		{gptOSS, []kv.Group{{Kind: kv.SlidingWindow, Window: 128}, {Kind: kv.FullAttention}}},
		{gptOSS + "disable_hybrid_kv_cache_manager: true\n", []kv.Group{{Kind: kv.FullAttention}}},
		{"", nil},
	} {
		cfg, err := decodeConfig(block(t, c.extra))
		if err != nil {
			t.Fatal(err)
		}
		s, err := resolve(cfg)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(s.sched.KVGroups, c.want) {
			t.Errorf("%q: groups %v, want %v", c.extra, s.sched.KVGroups, c.want)
		}
	}
	cfg, err := decodeConfig(block(t, "kv_layers:\n- {count: 2, spec: ssm, num_kv_heads: 1, head_size: 1}\n"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := resolve(cfg); err == nil || !strings.Contains(err.Error(), `unknown KV layer spec "ssm"`) {
		t.Errorf("an unknown spec: %v, want it refused by name", err)
	}
}

// The pool's block count is the memory over the widest KV cache group's bytes per block, the
// layers' element size taken from the memory model's bytes for one block of every layer: at an
// fp8 cache (one byte an element), gpt-oss-120b's two groups of 18 hold available / (18 pages),
// one group of all 36 (the hybrid manager off) available / (36 pages).
func TestKVPoolBlocksAreTheMemoryOverTheWidestGroup(t *testing.T) {
	runs := []KVLayerRun{}
	for range 18 {
		runs = append(runs, KVLayerRun{Count: 1, Spec: "sliding_window", SlidingWindow: 128, NumKVHeads: 8, HeadSize: 64},
			KVLayerRun{Count: 1, Spec: "full", NumKVHeads: 8, HeadSize: 64})
	}
	const page = 16 * 2 * 8 * 64 // one layer's page at 16 tokens, an fp8 cache
	const available = 1_000_000_007
	for _, c := range []struct {
		disableHybrid bool
		want          int64
	}{{false, available / (18 * page)}, {true, available / (36 * page)}} {
		got, err := KVPoolBlocks(runs, c.disableHybrid, 16, 36*page, available)
		if err != nil || got != c.want {
			t.Errorf("disable_hybrid %t: KVPoolBlocks = %d (%v), want %d", c.disableHybrid, got, err, c.want)
		}
	}
	// A memory model whose block is not a whole number of bytes an element is refused.
	if _, err := KVPoolBlocks(runs, false, 16, 36*page+1, available); err == nil {
		t.Error("KVPoolBlocks sized a pool from a fractional element size")
	}
}

// A layer that states its element size keeps it, and the others share what the memory model's
// block leaves: MiniMax-M3's indexer keys at bf16, their own dtype, beside attention KV at fp8
// (vllm/models/minimax_m3/nvidia/model.py:959-963@3b3ffc97). Its 60 attention layers of two
// heads and 57 one-head indexer layers at 16 tokens are one uniform-type group of two page sizes,
// whose pool vLLM sizes at 72893 blocks from 52846898709 bytes (oracle/scenarios/
// dashboard-minimax-m3-fp8-kv-probe.json): 60 x 16 x 2x2x128 x 1 + 57 x 16 x 128 x 2 = 724992
// bytes a block. Taking the indexer at the attention dtype instead, as one element size for every
// layer, would refuse the memory model's block or size another pool.
func TestKVPoolBlocksKeepAStatedElementSize(t *testing.T) {
	runs := []KVLayerRun{
		{Count: 60, Spec: "full", NumKVHeads: 2, HeadSize: 128},
		{Count: 57, Spec: "indexer", NumKVHeads: 1, HeadSize: 128, ElemBytes: 2},
	}
	const perBlock = 60*16*2*2*128*1 + 57*16*128*2
	got, err := KVPoolBlocks(runs, false, 16, perBlock, 52846898709)
	if err != nil || got != 72893 {
		t.Errorf("KVPoolBlocks = %d (%v), want vLLM's 72893", got, err)
	}
	// The remainder after the stated layers must be whole bytes an element for the others.
	if _, err := KVPoolBlocks(runs, false, 16, perBlock+1, 52846898709); err == nil {
		t.Error("KVPoolBlocks sized a pool from a fractional element size")
	}
}

// The drafter's groups are the ones holding a layer marked draft (KVCacheSpec.is_draft), tagged
// when the method drops the EAGLE block (vllm/v1/core/kv_cache_planning.py:1650-1656@4ba787ec).
// Here two DeepSeek V4 windows and a compressed cache, packed as two window groups beside the
// compressed one. v0.32.0 flagged the group of the model's last layer for MTP and DSpark alike
// (_uses_trailing_mtp_layers, vllm/v1/core/kv_cache_utils.py:1997-2013@5df63a72). v0.33.0 flags
// the group of the marked layer, which need not be last; flags none for DSpark, which drops no
// block; and flags none when no layer is marked, so the coordinator then flags every group
// (kv_cache_coordinator.py:129-135).
func TestTheTrailingDrafterGroupIsFlagged(t *testing.T) {
	const deepseek = "kv_layers:\n" +
		"- {count: 1, spec: sliding_window_mla, sliding_window: 128, num_kv_heads: 1, head_size: 512, block_size: 64, state_bytes: 584, alignment: 576}\n" +
		"- {count: 1, spec: mla, num_kv_heads: 1, head_size: 512, block_size: 256, tokens_per_state: 128, state_bytes: 584, alignment: 576}\n" +
		"- {count: 1, spec: sliding_window_mla, sliding_window: 128, num_kv_heads: 1, head_size: 512, block_size: 64, state_bytes: 584, alignment: 576%s}\n"
	const mtp = "speculative_config: {method: mtp, num_speculative_tokens: 1}\nmtp_nextn_predict_layers: 1\n"
	for _, c := range []struct {
		name, mark, extra string
		eagle             []bool
	}{
		{"mtp, the last layer marked draft", ", draft: true", mtp, []bool{false, true, false}},
		{"mtp, no layer marked", "", mtp, []bool{false, false, false}},
		{"dspark", ", draft: true", "speculative_config: {method: dspark, num_speculative_tokens: 2}\n", []bool{false, false, false}},
		{"no drafter", "", "", []bool{false, false, false}},
	} {
		t.Run(c.name, func(t *testing.T) {
			cfg, err := decodeConfig(block(t, fmt.Sprintf(deepseek, c.mark)+"block_size: 256\n"+c.extra))
			if err != nil {
				t.Fatal(err)
			}
			s, err := resolve(cfg)
			if err != nil {
				t.Fatal(err)
			}
			if len(s.sched.KVGroups) != len(c.eagle) {
				t.Fatalf("groups %v, want %d", s.sched.KVGroups, len(c.eagle))
			}
			for i, g := range s.sched.KVGroups {
				if g.Eagle != c.eagle[i] {
					t.Errorf("group %d (%v) Eagle %t, want %t", i, g, g.Eagle, c.eagle[i])
				}
			}
		})
	}
}

// Muse-Spark-Open-816B-A42B's pool, per pipeline stage, is vLLM's own count. The figures are
// get_kv_cache_configs' num_blocks at v0.32.0 (vllm/v1/core/kv_cache_utils.py:2530-2660
// @5df63a72), printed from the pinned source for 28.5 GiB a rank, block 16, two KV heads of 64
// a rank (16 at tp 8), bf16: the 62 layers of layer_types (16 full, 46 sliding at 2048) on one
// rank, each half of them on a pp 2 stage, and the five sliding-window DSpark draft layers
// after them on the last stage. Each worker's pool comes from its own layers; the engine keeps
// the smallest.
func TestMuseSparkPoolPerStageIsVLLMs(t *testing.T) {
	full := []bool{false, true, false, false}
	layers := func(lo, hi, draft int) []KVLayerRun {
		var runs []KVLayerRun
		add := func(spec string, window int) {
			if l := len(runs) - 1; l >= 0 && runs[l].Spec == spec && runs[l].SlidingWindow == window {
				runs[l].Count++
				return
			}
			runs = append(runs, KVLayerRun{Count: 1, Spec: spec, SlidingWindow: window, NumKVHeads: 2, HeadSize: 64})
		}
		for i := lo; i < hi; i++ {
			if full[i%4] {
				add("full", 0)
			} else {
				add("sliding_window", 2048)
			}
		}
		for range draft {
			add("sliding_window", 2048)
		}
		return runs
	}
	const mem = int64(28.5 * (1 << 30))
	perBlock := func(n int) int64 { return int64(16 * 2 * 64 * 2 * 2 * n) }
	for _, c := range []struct {
		what          string
		lo, hi, draft int
		want          int64
	}{
		{"pp 1", 0, 62, 0, 233472},
		{"pp 2, stage 0", 0, 31, 0, 466944},
		{"pp 2, stage 1", 31, 62, 0, 466944},
		{"pp 1 with the drafter", 0, 62, 5, 233472},
		{"pp 2, stage 1 with the drafter", 31, 62, 5, 466944},
	} {
		got, err := KVPoolBlocks(layers(c.lo, c.hi, c.draft), false, 16, perBlock(c.hi-c.lo+c.draft), mem)
		if err != nil || got != c.want {
			t.Errorf("%s: %d blocks (%v), vLLM sizes %d", c.what, got, err, c.want)
		}
	}
}

// A pipeline stage's pool is sized over the model's KV cache groups projected onto its layers,
// not over groups formed from its own layers alone, and a stage of full attention only is sized
// too (_project_kv_cache_groups_to_worker, vllm/v1/core/kv_cache_planning.py:1298-1333@3b3ffc97).
// 20 full then 30 sliding-window layers group as one full group of 20 and two window groups of
// 15; at pp 2 stage 0 holds 20 full + 5 window layers and pages max(20, 3, 2) = 20 layers a
// block, stage 1 the other 25 window layers and pages max(0, 12, 13) = 13.
func TestAStagePoolIsTheGlobalGroupsProjected(t *testing.T) {
	const avail = 81920 * 1000
	run := func(n int, spec string) KVLayerRun {
		r := KVLayerRun{Count: n, Spec: spec, NumKVHeads: 1, HeadSize: 64, ElemBytes: 2}
		if spec == "sliding_window" {
			r.SlidingWindow = 2048
		}
		return r
	}
	runs := []KVLayerRun{run(20, "full"), run(30, "sliding_window")}
	const page = 2 * 64 * 16 * 2
	for _, c := range []struct {
		what   string
		stages [][2]int
		avail  []int64
		want   int64
	}{
		{"pp 2", [][2]int{{0, 25}, {25, 50}}, []int64{avail, avail}, min(avail/(20*page), avail/(13*page))},
		// The binding stage is the one with less memory for its pages: stage 1 at a third.
		{"pp 2, stage 1 with less memory", [][2]int{{0, 25}, {25, 50}}, []int64{avail, avail / 3},
			min(avail/(20*page), avail/3/(13*page))},
		// A stage of full attention alone is a worker too.
		{"full-attention stage", [][2]int{{0, 10}, {10, 50}}, []int64{avail / 4, avail},
			min(avail/4/(10*page), avail/(max(10, 15, 15)*page))},
	} {
		got, _, err := KVStagePoolBlocks(runs, c.stages, false, 16, 0, c.avail)
		if err != nil || got != c.want {
			t.Errorf("%s: %d blocks (%v), vLLM sizes %d", c.what, got, err, c.want)
		}
	}
}

// Layers of unequal pages are unified against the engine's block size when the engine is configured (config.go resolves the
// KV groups): Gemma 4 31B's sixty layers, five sliding windows then one full attention layer ten times, are five groups of
// ten sliding windows at the engine's block size and one group of ten full layers at twice it. Before, the block size was not
// passed and the engine refused: "KV layers of unequal page sizes ... which are not modelled".
func TestUnequalPagesAreUnifiedAgainstTheEnginesBlockSize(t *testing.T) {
	var layers string
	for i := 0; i < 10; i++ {
		layers += "- {count: 5, spec: sliding_window, sliding_window: 1024, num_kv_heads: 16, head_size: 256}\n" +
			"- {count: 1, spec: full, num_kv_heads: 4, head_size: 512}\n"
	}
	cfg, err := decodeConfig(block(t, "num_gpu_blocks: 100000\nkv_layers:\n"+layers))
	if err != nil {
		t.Fatal(err)
	}
	s, err := resolve(cfg)
	if err != nil {
		t.Fatal(err)
	}
	groups := s.sched.KVGroups
	if len(groups) != 6 {
		t.Fatalf("%d groups, want 6: %v", len(groups), groups)
	}
	for _, g := range groups {
		switch g.Kind {
		case kv.FullAttention:
			if g.BlockSize != 2*s.sched.BlockSize {
				t.Errorf("the full-attention group's block size is %d, want twice the engine's %d", g.BlockSize, s.sched.BlockSize)
			}
		case kv.SlidingWindow:
			if g.BlockSize != 0 {
				t.Errorf("a sliding group states block size %d, want the engine's", g.BlockSize)
			}
		}
	}
}

// A pipeline rank's page sizes the model's block of every layer with the layers that state their
// dtype at their own width: MiniMax-M3's indexer caches state theirs, and a rank holding more of
// them than its share of the other layers must not count them at the cache dtype. The model's
// page then derives the rank's own page back, and the pool sizes each stage.
func TestTheModelPageCountsStatedLayersAtTheirOwnWidth(t *testing.T) {
	runs := []KVLayerRun{
		{Count: 3, Spec: "full", NumKVHeads: 2, HeadSize: 128},
		{Count: 3, Spec: "indexer", NumKVHeads: 1, HeadSize: 132, ElemBytes: 1},
		{Count: 5, Spec: "full", NumKVHeads: 2, HeadSize: 128},
	}
	const block, elem = 16, 2
	// One block of a layer at one byte an element, as deriveElemBytes counts it.
	full, idx := int64(block*2*2*128), int64(block*132)
	stages := [][2]int{{0, 6}, {6, 11}}
	page := func(fulls, indexers int64) int64 { return fulls*full*elem + indexers*idx }
	want := page(8, 3)
	for s, kernel := range []int64{page(3, 3), page(5, 0)} {
		got, err := KVModelPageBytes(runs, stages[s], block, kernel)
		if err != nil || got != want {
			t.Errorf("stage %d's page %d: the model's page is %d (%v), want %d", s, kernel, got, err, want)
		}
	}
	per, err := KVStagePoolBytesPerBlock(runs, stages, false, block, want)
	if err != nil {
		t.Fatal(err)
	}
	if per[0] <= 0 || per[1] <= 0 {
		t.Errorf("stage pools %v: each stage holds KV layers", per)
	}
	if !StatesElemBytes(runs) || StatesElemBytes(runs[:1]) {
		t.Error("StatesElemBytes: the indexer runs state their element size, the full runs do not")
	}
	if _, err := KVModelPageBytes(runs, stages[0], block, page(3, 3)+1); err == nil {
		t.Error("a stage page that is no whole number of bytes an element was accepted")
	}
}
