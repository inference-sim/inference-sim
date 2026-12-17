// Original to blis-vllm.

package kv

import (
	"strings"
	"testing"
)

// A sliding window below the scheduler block size caches only the blocks a hit at an aligned
// boundary can reach: each 256-token segment's last cdiv(window - 1, block) blocks. Each row is
// vLLM's SlidingWindowManager.reachable_block_mask (single_type_kv_cache_manager.py:
// 1239-1309@3b3ffc97) worked from its code over two segments at alignment 256 with dense
// retention; "" is its None, every block.
func TestReachableWindowBlocksAreVLLMs(t *testing.T) {
	for _, c := range []struct {
		blockSize, window int
		want              string
	}{
		{64, 128, strings.Repeat(".", 2) + strings.Repeat("1", 2) + strings.Repeat(".", 2) + strings.Repeat("1", 2)},
		{8, 128, strings.Repeat(".", 16) + strings.Repeat("1", 16) + strings.Repeat(".", 16) + strings.Repeat("1", 16)},
		{4, 8, strings.Repeat(".", 62) + strings.Repeat("1", 2) + strings.Repeat(".", 62) + strings.Repeat("1", 2)},
		{32, 128, strings.Repeat(".", 4) + strings.Repeat("1", 4) + strings.Repeat(".", 4) + strings.Repeat("1", 4)},
		{256, 128, ""},
	} {
		m := NewManagerWith(100, 256, 4096, true, 0, Options{Groups: []Group{
			{Kind: FullAttention, BlockSize: 256},
			{Kind: SlidingWindowMLA, Window: c.window, BlockSize: c.blockSize}}})
		mask := m.reachableWindowBlocks(m.groups[1], 0, 2*256/c.blockSize)
		got := ""
		for _, keep := range mask {
			if keep {
				got += "1"
			} else {
				got += "."
			}
		}
		if got != c.want {
			t.Errorf("block %d window %d: mask %q, want %q", c.blockSize, c.window, got, c.want)
		}
	}
}
