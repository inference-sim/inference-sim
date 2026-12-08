// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/kv_cache_interface.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).

package kv

import "testing"

// The Mamba manager's prompt checkpoint leaves the block pool's hash lookahead uncomputed
// (get_reusable_prefix_length, vllm/v1/kv_cache_interface.py:709-719@3b3ffc97, read with
// block_pool.num_hash_lookahead_tokens in _select_prefill_checkpoint,
// single_type_kv_cache_manager.py:2225-2232@3b3ffc97). Before vLLM 7fb48d1567 the checkpoint left
// one token whatever the lookahead, so 98 tokens at block 16 checkpointed at 96; 7fb48d1567 added
// get_reusable_prefix_length and removed EAGLE block dropping.
func TestMambaCheckpointLeavesTheHashLookahead(t *testing.T) {
	for _, c := range []struct{ n, hbs, lookahead, want int }{
		{98, 16, 3, 80}, // (98 - 3) // 16 * 16
		{98, 16, 1, 96},
		{98, 16, 0, 96},
		{99, 16, 3, 96},
	} {
		if got := reusablePrefixLength(c.n, c.lookahead, c.hbs); got != c.want {
			t.Errorf("position(%d, %d, lookahead %d) = %d, want %d", c.n, c.hbs, c.lookahead, got, c.want)
		}
	}
}
