// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/sched/scheduler.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).

package sched

import (
	"fmt"
	"testing"
)

// A Mamba align prompt whose block hashes cover the drafter's lookahead stops its chunk where
// the checkpoint leaves those tokens uncomputed: get_reusable_prefix_length leaves
// max(1, num_hash_lookahead_tokens) tokens (vllm/v1/kv_cache_interface.py:709-719@3b3ffc97).
func TestMambaSplitLeavesTheHashLookaheadUncomputed(t *testing.T) {
	for _, c := range []struct {
		name      string
		lookahead int
		want      int
	}{
		// 98 tokens, block 16: (98 - 3) // 16 * 16 = 80. Leaving one token would give 96.
		{"multi-module MTP, lookahead 3", 3, 80},
		// A lookahead of 1 leaves one token, as no lookahead does.
		{"EAGLE, lookahead 1", 1, 96},
		{"no lookahead", 0, 96},
	} {
		t.Run(c.name, func(t *testing.T) {
			cfg := mambaCfg()
			cfg.MaxNumScheduledTokens = 512
			cfg.HashLookahead = c.lookahead
			m := NewMambaSplit(cfg)
			if got := m.Split(MambaSplitRequest{NumPrompt: 98, NumTokens: 98}, 98, 0, 0); got != c.want {
				t.Fatalf("Split of a 98-token prompt with hash lookahead %d = %d, want %d", c.lookahead, got, c.want)
			}
		})
	}
}

// DFlash and DSpark lower max_num_active_seqs to max_num_batched_tokens // num_lookahead_tokens,
// so every running request's draft pass fits in the batch (VllmConfig._set_max_num_scheduled_tokens,
// vllm/config/vllm.py:2565-2585@3b3ffc97; max_num_draft_seqs,
// vllm/v1/worker/gpu/spec_decode/dflash/config.py:113-116@3b3ffc97). DSpark K=3 has a lookahead of
// 3; a budget of 12 runs at most 4 requests, though 8 one-token prompts fit in it.
func TestDSparkCapsActiveRequestsAtItsDraftPass(t *testing.T) {
	for _, c := range []struct {
		method string
		want   int
	}{
		{"dspark", 4},
		{"dflash", 3}, // DFlash's lookahead is K+1 = 4: 12 // 4
		{"eagle3", 8}, // no draft query pass: no cap
	} {
		t.Run(c.method, func(t *testing.T) {
			s, err := New(Config{MaxNumSeqs: 8, MaxNumBatchedTokens: 12, BlockSize: 4, NumBlocks: 64,
				MaxModelLen: 64, Spec: ResolveSpec(SpecOptions{Method: c.method, NumTokens: 3})})
			if err != nil {
				t.Fatal(err)
			}
			for i := range 8 {
				id := string(rune('a' + i))
				if err := s.Add(&Request{ID: id, Prompt: []int64{int64(10 + i)}, MaxTokens: 4, EOS: eosToken}); err != nil {
					t.Fatal(err)
				}
			}
			if got := len(s.Schedule().Scheduled); got != c.want {
				t.Fatalf("%s K=3, max_num_batched_tokens 12: first step ran %d requests, want %d", c.method, got, c.want)
			}
		})
	}
}

// The budget must exceed num_lookahead_tokens (vllm/config/vllm.py:2557-2563@3b3ffc97). EAGLE-3
// with K=3 takes no draft slots but writes 3 lookahead slots, so a budget of 3 is refused.
func TestABudgetNoLargerThanTheLookaheadIsRefused(t *testing.T) {
	cfg := Config{MaxNumSeqs: 4, MaxNumBatchedTokens: 3, BlockSize: 4, NumBlocks: 16, MaxModelLen: 32,
		Spec: ResolveSpec(SpecOptions{Method: "eagle3", NumTokens: 3})}
	if _, err := New(cfg); err == nil {
		t.Fatal("eagle3 K=3 with max_num_batched_tokens 3 started; vLLM 3b3ffc97 refuses it")
	}
	cfg.MaxNumBatchedTokens = 4
	if _, err := New(cfg); err != nil {
		t.Fatalf("eagle3 K=3 with max_num_batched_tokens 4: %v, want it to start", err)
	}
}

// skip_drafts (Scheduler._drafts_unused, vllm/v1/core/sched/scheduler.py:547-588, 787-789,
// 1043-1045, 1702-1704 and 1892@3b3ffc97): a drafter with its own forward pass proposes nothing
// after a step in which no scheduled request can use the drafts. A non-final prefill chunk
// samples nothing; a step that samples a request's last output token ends it.
func TestSkipDraftsWhenNoScheduledRequestCanUseThem(t *testing.T) {
	newSched := func(t *testing.T, method string, v2 bool) *Scheduler {
		t.Helper()
		s, err := New(Config{MaxNumSeqs: 4, MaxNumBatchedTokens: 8, BlockSize: 4, NumBlocks: 64,
			MaxModelLen: 64, EnableChunkedPrefill: true, UseV2ModelRunner: v2, Spec: ResolveSpec(SpecOptions{Method: method, NumTokens: 2})})
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	prompt := func(n int) []int64 {
		p := make([]int64, n)
		for i := range p {
			p[i] = int64(100 + i)
		}
		return p
	}

	t.Run("a non-final chunk, then the final one", func(t *testing.T) {
		s := newSched(t, "eagle3", true)
		if err := s.Add(&Request{ID: "a", Prompt: prompt(12), MaxTokens: 4, EOS: eosToken}); err != nil {
			t.Fatal(err)
		}
		if out := s.Schedule(); out.Scheduled["a"] != 8 || !out.SkipDrafts {
			t.Fatalf("step 1 scheduled %v with skip_drafts %t; want a's first 8-token chunk, drafts skipped",
				out.Scheduled, out.SkipDrafts)
		}
		if out := s.Schedule(); out.Scheduled["a"] != 4 || out.SkipDrafts {
			t.Fatalf("step 2 scheduled %v with skip_drafts %t; want a's final 4 tokens, which sample, so drafts kept",
				out.Scheduled, out.SkipDrafts)
		}
	})
	t.Run("a request whose one output token this step samples", func(t *testing.T) {
		s := newSched(t, "eagle3", true)
		if err := s.Add(&Request{ID: "a", Prompt: prompt(4), MaxTokens: 1, EOS: eosToken}); err != nil {
			t.Fatal(err)
		}
		if out := s.Schedule(); !out.SkipDrafts {
			t.Fatal("max_tokens 1: the prefill samples the last token, yet skip_drafts is false")
		}
	})
	t.Run("one request that can use them keeps them for the step", func(t *testing.T) {
		s := newSched(t, "eagle3", true)
		for id, mt := range map[string]int{"a": 1, "b": 4} {
			if err := s.Add(&Request{ID: id, Prompt: prompt(4), MaxTokens: mt, EOS: eosToken}); err != nil {
				t.Fatal(err)
			}
		}
		if out := s.Schedule(); len(out.Scheduled) != 2 || out.SkipDrafts {
			t.Fatalf("scheduled %v with skip_drafts %t; want both, drafts kept for b", out.Scheduled, out.SkipDrafts)
		}
	})
	// can_skip_drafts is num_lookahead_tokens > 0 (:367-370@3b3ffc97), whatever the runner flag:
	// vLLM has only the V2 runner.
	for _, c := range []struct {
		name, method string
		v2           bool
		skips        bool
	}{
		{"eagle3 with the runner flag off", "eagle3", false, true},
		{"a drafter without its own pass (ngram)", "ngram", true, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			s := newSched(t, c.method, c.v2)
			if err := s.Add(&Request{ID: "a", Prompt: prompt(12), MaxTokens: 4, EOS: eosToken}); err != nil {
				t.Fatal(err)
			}
			if out := s.Schedule(); out.SkipDrafts != c.skips {
				t.Fatalf("%s: skip_drafts %t on a non-final chunk, want %t", c.name, out.SkipDrafts, c.skips)
			}
		})
	}
}

// _drafts_unused and _needs_no_more_steps count every in-flight step that samples, one output
// token each even if every draft is rejected (_min_in_flight_output_tokens,
// vllm/v1/core/sched/scheduler.py:590-595@3b3ffc97; num_output_placeholder_steps,
// async_scheduler.py:48@3b3ffc97). A 4-token prompt with max_tokens 3 is scheduled three times
// with no output back: after the prefill and one decode are in flight, the third step samples
// the last token, so its drafts go unused. Counting one in-flight step would keep them.
func TestDraftsUnusedCountsEveryInFlightStep(t *testing.T) {
	s, err := New(Config{MaxNumSeqs: 4, MaxNumBatchedTokens: 64, BlockSize: 4, NumBlocks: 64,
		MaxModelLen: 64, Async: true, MaxConcurrentBatches: 3, UseV2ModelRunner: true,
		Spec: ResolveSpec(SpecOptions{Method: "eagle3", NumTokens: 2})})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Add(&Request{ID: "a", Prompt: []int64{1, 2, 3, 4}, MaxTokens: 3, EOS: eosToken}); err != nil {
		t.Fatal(err)
	}
	want := []bool{false, false, true}
	for step, skip := range want {
		out := s.Schedule()
		if out.Scheduled["a"] == 0 {
			t.Fatalf("step %d did not schedule a: %v", step+1, out.Scheduled)
		}
		if out.SkipDrafts != skip {
			t.Fatalf("step %d: skip_drafts %t, want %t (in-flight steps %d)", step+1, out.SkipDrafts, skip,
				s.requests["a"].placeholderSteps)
		}
	}
}

// parallel_drafting changes no number the scheduler reads: vLLM refuses it true for a method that
// does not draft in parallel and otherwise ignores it (vllm/config/speculative.py:2026-2035@3b3ffc97),
// and max_num_new_slots_for_drafting is 1 for the draft model and 0 for every other speculator
// (speculator_config.py:166-169, standalone_ar/config.py:24-27@3b3ffc97).
func TestParallelDraftingChangesNoResolvedNumber(t *testing.T) {
	for _, m := range []string{"eagle", "eagle3", "mtp", "draft_model", "dflash", "dspark", "ngram"} {
		base := ResolveSpec(SpecOptions{Method: m, NumTokens: 3, NextnPredictLayers: 1})
		if got := ResolveSpec(SpecOptions{Method: m, NumTokens: 3, NextnPredictLayers: 1, ParallelDrafting: true}); got != base {
			t.Errorf("%s K=3: parallel_drafting gives %+v, without it %+v", m, got, base)
		}
		want := 0
		if m == "draft_model" {
			want = 1
		}
		if base.DraftSlots != want {
			t.Errorf("%s K=3: %d draft slots, want %d", m, base.DraftSlots, want)
		}
	}
}

// DFlash and DSpark reserve num_query_tokens, K plus a bonus query unless the drafter samples from
// the anchor (dflash/config.py:104-111@3b3ffc97). sample_from_anchor defaults to false for DFlash
// (dflash/config.py:72-102@3b3ffc97) and to true for DSpark (dspark/config.py:200-205@3b3ffc97);
// anchor-first DFlash is vLLM commit e2052f5c7a (vLLM PR 68827).
func TestSampleFromAnchorDropsTheBonusQuery(t *testing.T) {
	yes, no := true, false
	for _, c := range []struct {
		method string
		anchor *bool
		want   int
	}{
		{"dflash", nil, 4}, {"dflash", &no, 4}, {"dflash", &yes, 3},
		{"dspark", nil, 3}, {"dspark", &yes, 3}, {"dspark", &no, 4},
	} {
		if got := ResolveSpec(SpecOptions{Method: c.method, NumTokens: 3, SampleFromAnchor: c.anchor}).Lookahead; got != c.want {
			stated := "unset"
			if c.anchor != nil {
				stated = fmt.Sprint(*c.anchor)
			}
			t.Errorf("%s K=3, sample_from_anchor %s: lookahead %d, want %d", c.method, stated, got, c.want)
		}
	}
}
