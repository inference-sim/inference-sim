// Original to blis-vllm.

package sched

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
)

// A synchronous Mamba model with prefix caching publishes the checkpoint a running request's
// output finalizes right after that output (update_from_output,
// vllm/v1/core/sched/scheduler.py:2717-2734@3b3ffc97; vLLM commit 750cad1973, vLLM PR 55688), so
// a request that stops on it leaves the block cached. This is vLLM's
// test_mamba_decode_checkpoint_publication, case (sync, finished, no drafts)
// (tests/v1/core/test_scheduler.py@3b3ffc97): a 15-token prompt, block 16, max_tokens 2; the
// decode computes the 16th token and the request finishes on its output.
func TestSyncMambaPublishesTheCheckpointItsLastOutputFinalizes(t *testing.T) {
	s, err := New(Config{MaxNumSeqs: 4, MaxNumBatchedTokens: 64, BlockSize: 16, NumBlocks: 40, MaxModelLen: 128,
		EnablePrefixCaching: true, KVGroups: []kv.Group{mambaGroup("align", 0, 0)}})
	if err != nil {
		t.Fatal(err)
	}
	prompt := make([]int64, 15)
	for i := range prompt {
		prompt[i] = int64(100 + i)
	}
	if err := s.Add(&Request{ID: "a", Prompt: prompt, MaxTokens: 2, EOS: eosToken}); err != nil {
		t.Fatal(err)
	}
	s.Update(s.Schedule(), map[string][]int64{"a": {1}})
	if fin := s.Update(s.Schedule(), map[string][]int64{"a": {2}}); len(fin) != 1 {
		t.Fatalf("a finished %v, want it stopped at max_tokens 2", fin)
	}
	probe := append(append([]int64{}, prompt...), 1, 2)
	if err := s.Add(&Request{ID: "probe", Prompt: probe, MaxTokens: 1, EOS: eosToken}); err != nil {
		t.Fatal(err)
	}
	if got := s.Schedule().PrefixHit["probe"]; got != 16 {
		t.Errorf("probe's prefix hit after a stopped: %d tokens, want 16 (a's first block)", got)
	}
}
