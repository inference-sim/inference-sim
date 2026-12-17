package vllm

import (
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/enginetest"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// The factory builds an MTP drafter once the engine block states the drafter checkpoint's
// num_nextn_predict_layers (mtp_nextn_predict_layers), which sets the prefill lookahead vLLM
// reserves: num_speculative_tokens for multi-module MTP (more than one layer and K above
// one), else one (VllmConfig.num_prefill_lookahead_tokens, vllm/config/vllm.py:733-748;
// multi_module_mtp/config.py:15-20@3b3ffc97; use_multi_module_mtp, vllm/config/speculative.py:2132-2146
// @3b3ffc97). Without it the
// lookahead is not knowable, and the block is refused naming the field.
func TestFactoryBuildsMTPWithItsStatedLookahead(t *testing.T) {
	for _, c := range []struct {
		name, extra   string
		wantLookahead int
	}{
		{"one nextn layer", "speculative_config: {method: mtp, num_speculative_tokens: 2}\nmtp_nextn_predict_layers: 1\n", 1},
		{"three nextn layers", "speculative_config: {method: mtp, num_speculative_tokens: 2}\nmtp_nextn_predict_layers: 3\n", 2},
		{"three nextn layers, K 1", "speculative_config: {method: mtp, num_speculative_tokens: 1}\nmtp_nextn_predict_layers: 3\n", 1},
	} {
		st, err := resolve(mustConfig(t, c.extra))
		if err != nil {
			t.Fatalf("%s: refused: %v", c.name, err)
		}
		if got := st.sched.Spec.PrefillLookahead; got != c.wantLookahead {
			t.Errorf("%s: prefill lookahead %d, want %d", c.name, got, c.wantLookahead)
		}
	}
	_, err := build(t, "speculative_config: {method: mtp, num_speculative_tokens: 2}\n")()
	if err == nil || !strings.Contains(err.Error(), "mtp_nextn_predict_layers") {
		t.Errorf("MTP without its layer count: err %v, want a refusal naming mtp_nextn_predict_layers", err)
	}
}

// With async scheduling, vLLM's default, an MTP or DSpark drafter runs through the batch queue
// (max_concurrent_batches 2) and the AsyncScheduler's placeholder drafts, which tier 3 diff-tests
// against vLLM's own EngineCore (core/engine/testdata/golden/t3-async-mtp*.json, t3-async-dspark.json).
func TestFactoryBuildsAsyncDrafters(t *testing.T) {
	for _, extra := range []string{
		"async_scheduling: true\nspeculative_config: {method: mtp, num_speculative_tokens: 2}\nmtp_nextn_predict_layers: 1\n",
		"async_scheduling: true\nspeculative_config: {method: dspark, num_speculative_tokens: 2}\n",
	} {
		e, err := build(t, extra)()
		if err != nil {
			t.Fatalf("%q: refused: %v", extra, err)
		}
		if got := e.InFlightLimit(); got != 2 {
			t.Errorf("%q: InFlightLimit %d, want 2 (async scheduling's batch queue)", extra, got)
		}
		// Every request finishes, every contract law holds, and decodes verify drafts.
		tr := enginetest.TestEngine(t, build(t, extra), arrivals(req("a", 40, 12), req("b", 33, 9), req("c", 20, 7)),
			enginetest.Options{Accepted: func(_ engine.Batch, s engine.Scheduled) int { return s.Drafts / 2 }})
		drafts := 0
		for _, st := range tr.Steps {
			for _, s := range st.Batch.Reqs {
				drafts += s.Drafts
			}
		}
		if drafts == 0 || len(tr.Finished) != 3 {
			t.Errorf("%q: %d drafts verified and %d of 3 requests finished", extra, drafts, len(tr.Finished))
		}
	}
}

func mustConfig(t *testing.T, extra string) Config {
	t.Helper()
	c, err := decodeConfig(block(t, extra))
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// Under async scheduling EngineCore.post_step proposes no drafts (vllm/v1/engine/core.py:765-772@3b3ffc97
// @3b3ffc97): when a batch completes, a decoding request's next drafts stay the AsyncScheduler's
// -1 placeholders, set when the next batch was scheduled, which the worker fills itself.
func TestAsyncCompleteKeepsThePlaceholderDrafts(t *testing.T) {
	e, err := build(t, "async_scheduling: true\nspeculative_config: {method: mtp, num_speculative_tokens: 2}\nmtp_nextn_predict_layers: 1\n")()
	if err != nil {
		t.Fatal(err)
	}
	r := req("a", 20, 8)
	if err := e.Add(r, 0); err != nil {
		t.Fatal(err)
	}
	first, err := e.Schedule(0)
	if err != nil {
		t.Fatal(err)
	}
	second, err := e.Schedule(0)
	if err != nil || len(second.Reqs) != 1 || second.Reqs[0].Drafts != 2 {
		t.Fatalf("second batch %+v (%v), want a's decode verifying 2 placeholders", second, err)
	}
	if _, err := e.Complete(first.ID, engine.Outcome{}, 1); err != nil {
		t.Fatal(err)
	}
	if got := e.(*Engine).s.Request("a").SpecTokens; !slices.Equal(got, []int64{-1, -1}) {
		t.Errorf("after the prefill completed, a's next drafts are %v, want the placeholders [-1 -1]", got)
	}
}

// A stated parallel_drafting true is refused, with vLLM's own message, for a method whose speculator
// does not draft in parallel (SpeculativeConfig.__post_init__, vllm/config/speculative.py:2026-2029
// @3b3ffc97), before the factory's own refusals for the method. Any other stated parallel_drafting
// stays an unknown key (not modelled, #2487; at the pin it has no effect).
func TestParallelDraftingIsRefusedAsVLLMRefusesIt(t *testing.T) {
	for _, c := range []struct{ extra, want string }{
		{"speculative_config: {method: eagle3, num_speculative_tokens: 3, parallel_drafting: true}\n",
			"parallel_drafting is not supported by method 'eagle3'."},
		{"speculative_config: {method: draft_model, num_speculative_tokens: 3, parallel_drafting: true}\n",
			"parallel_drafting is not supported by method 'draft_model'."},
		{"speculative_config: {method: dspark, num_speculative_tokens: 3, parallel_drafting: true}\n",
			"parallel_drafting"},
		{"speculative_config: {method: eagle3, num_speculative_tokens: 3, parallel_drafting: false}\n",
			"parallel_drafting"},
	} {
		_, err := decodeConfig(block(t, c.extra))
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%q: err %v, want a refusal containing %q", c.extra, err, c.want)
		}
		if err != nil && strings.Contains(c.extra, "dspark") && strings.Contains(err.Error(), "is not supported by method") {
			t.Errorf("%q: dspark drafts in parallel; vLLM does not refuse it: %v", c.extra, err)
		}
	}
}
