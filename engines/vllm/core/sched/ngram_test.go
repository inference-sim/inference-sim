// Original to blis-vllm.

package sched

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
)

// n-gram speculation drafts from the prompt on the CPU and is not an EAGLE-family method
// (SpeculativeConfig.use_eagle is false for it, vllm/config/speculative.py:1944-1948@5df63a72), so
// the scheduler keeps the last cached block that EAGLE drops, reserves no KV lookahead and no
// prefill lookahead, and adds no draft slots (vllm/config/vllm.py:625-665@5df63a72;
// speculative.py:1895-1926). The tier-2 scenarios spec-ngram and spec-ngram-prefix-hit show the
// same against vLLM's own Scheduler; this checks the numbers they rest on, beside the EAGLE
// family's, so a method table that sorted ngram with the EAGLE methods fails here.
func TestNgramResolvesNoLookaheadAndKeepsTheLastBlock(t *testing.T) {
	got := ResolveSpec(SpecOptions{Method: "ngram", NumTokens: 3})
	if want := (Spec{NumTokens: 3}); got != want {
		t.Errorf("ngram K=3: %+v, want %+v", got, want)
	}
	for _, m := range []string{"ngram_gpu", "suffix"} {
		if g := ResolveSpec(SpecOptions{Method: m, NumTokens: 3}); g.HashLookahead != 0 || g.Lookahead != 0 || g.PrefillLookahead != 0 {
			t.Errorf("%s resolves like an EAGLE-family method: %+v", m, g)
		}
	}
	e := ResolveSpec(SpecOptions{Method: "eagle3", NumTokens: 3})
	if e.HashLookahead != 1 || e.Lookahead != 3 || e.PrefillLookahead != 1 {
		t.Errorf("eagle3 K=3: %+v; the pair above would pass for a table with no EAGLE rule", e)
	}
}

// parallel_drafting true is refused for a method whose speculator does not draft in parallel,
// with vLLM's message (SpeculativeConfig.__post_init__, vllm/config/speculative.py:2026-2029@3b3ffc97);
// false or unset passes, as does a DFlash-family method, whose speculator sets parallel_drafting.
func TestParallelDraftingIsRefusedWhereTheSpeculatorDoesNotDraftInParallel(t *testing.T) {
	for _, m := range []string{"draft_model", "eagle3", "eagle", "mtp", "ngram"} {
		err := CheckParallelDrafting(SpecOptions{Method: m, NumTokens: 3, ParallelDrafting: true})
		if want := "parallel_drafting is not supported by method '" + m + "'."; err == nil || err.Error() != want {
			t.Errorf("%s with parallel_drafting: %v, want %q", m, err, want)
		}
		if err := CheckParallelDrafting(SpecOptions{Method: m, NumTokens: 3}); err != nil {
			t.Errorf("%s without parallel_drafting: %v, want nil", m, err)
		}
	}
	for _, m := range []string{"dflash", "dspark", "dfly"} {
		if err := CheckParallelDrafting(SpecOptions{Method: m, NumTokens: 3, ParallelDrafting: true}); err != nil {
			t.Errorf("%s with parallel_drafting: %v, want nil", m, err)
		}
	}
}

// A positive prefix_cache_retention_interval beside a Mamba group is refused with vLLM's message
// (kv_cache_coordinator.py:40-46@3b3ffc97, a5777563e9); 0 and None build.
func TestPositiveRetentionBesideMambaIsRefused(t *testing.T) {
	groups := []kv.Group{{Kind: kv.FullAttention}, {Kind: kv.Mamba, MambaCacheMode: "align"}}
	base := Config{MaxNumSeqs: 2, MaxNumBatchedTokens: 32, BlockSize: 8, NumBlocks: 50, MaxModelLen: 128,
		EnablePrefixCaching: true, KVGroups: groups}
	r := 8
	cfg := base
	cfg.RetentionInterval = &r
	_, err := New(cfg)
	if want := "prefix_cache_retention_interval (8) must be 0 or None for models with Mamba KV cache groups."; err == nil ||
		!strings.Contains(err.Error(), want) {
		t.Fatalf("New with retention 8 beside Mamba: %v, want %q", err, want)
	}
	zero := 0
	for _, ri := range []*int{nil, &zero} {
		cfg := base
		cfg.RetentionInterval = ri
		if _, err := New(cfg); err != nil {
			t.Errorf("retention %v: %v", ri, err)
		}
	}
}
