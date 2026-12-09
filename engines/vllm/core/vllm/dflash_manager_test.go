// Original to blis-vllm.

package vllm

import (
	"fmt"
	"testing"
)

// A DSpark or DFlash drafter projects its context K/V from the target's hidden states, so vLLM puts the
// drafter's sliding-window layers under DFlashSlidingWindowManager with num_speculative_tokens,
// max_concurrent_batches and num_lookahead_tokens (Attention.get_kv_cache_config,
// vllm/model_executor/layers/attention/attention.py:731-745@3b3ffc97; projects_context_kv,
// spec_decode/dflash/config.py:23@3b3ffc97, inherited by dspark/config.py:30@3b3ffc97). The target's window, and the
// window of a drafter that does not project (MTP), keep SlidingWindowManager.
func TestADSparkDraftersSlidingWindowTakesDFlashsManager(t *testing.T) {
	const layers = "kv_layers:\n" +
		"- {count: 1, spec: full, num_kv_heads: 1, head_size: 64}\n" +
		"- {count: 1, spec: sliding_window, sliding_window: 512, num_kv_heads: 1, head_size: 64}\n" +
		"- {count: 1, spec: sliding_window, sliding_window: 2048, num_kv_heads: 1, head_size: 64, draft: true}\n"
	for _, c := range []struct {
		name, extra string
		dflash      bool
		steps       int
	}{
		{"dspark, async", "async_scheduling: true\nspeculative_config: {method: dspark, num_speculative_tokens: 4}\n", true, 2},
		{"dflash, async", "async_scheduling: true\nspeculative_config: {method: dflash, num_speculative_tokens: 4}\n", true, 2},
		{"dflash, sync", "async_scheduling: false\nspeculative_config: {method: dflash, num_speculative_tokens: 4}\n", true, 1},
		{"dspark, sync", "async_scheduling: false\nspeculative_config: {method: dspark, num_speculative_tokens: 4}\n", true, 1},
		{"mtp", "speculative_config: {method: mtp, num_speculative_tokens: 1}\nmtp_nextn_predict_layers: 1\n", false, 0},
	} {
		t.Run(c.name, func(t *testing.T) {
			cfg, err := decodeConfig(block(t, layers+"block_size: 16\nnum_gpu_blocks: 2000\n"+c.extra))
			if err != nil {
				t.Fatal(err)
			}
			s, err := resolve(cfg)
			if err != nil {
				t.Fatal(err)
			}
			got := map[int]bool{}
			for _, g := range s.sched.KVGroups {
				if g.DFlash.On {
					got[g.Window] = true
					if g.DFlash.NumSpeculativeTokens != 4 || g.DFlash.MaxInFlightSteps != c.steps ||
						g.DFlash.NumLookaheadTokens != s.sched.Spec.Lookahead {
						t.Errorf("DFlash params %+v, want K 4, %d in-flight steps, lookahead %d", g.DFlash, c.steps, s.sched.Spec.Lookahead)
					}
				}
			}
			if want := fmt.Sprint(map[int]bool{2048: true}); c.dflash && fmt.Sprint(got) != want {
				t.Errorf("DFlash windows %v, want the drafter's 2048 only", got)
			}
			if !c.dflash && len(got) != 0 {
				t.Errorf("DFlash windows %v, want none", got)
			}
		})
	}
}
