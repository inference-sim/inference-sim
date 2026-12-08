// Original to blis-vllm.

package nixl

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// The decoder loads the tokens the prefiller reports it computed (remote_num_tokens) when the two
// sides' cuts disagree, capped at its own cut; a Mamba decoder handed a state past its cut loads
// nothing and recomputes the prompt (_get_remote_prefill_token_count,
// vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py:502-552@3b3ffc97). The sides
// disagree when the pools draft differently: a multi-module MTP drafter's lookahead sets one side's
// backoff and not the other's.
func TestTheDecoderLoadsWhatThePrefillerComputed(t *testing.T) {
	const n = 100
	attn := []Group{{BlockSize: 16}}
	mamba := []Group{{BlockSize: 16}, {BlockSize: 16, SSM: true}}
	for _, c := range []struct {
		name    string
		backoff int
		groups  []Group
		remote  int
		want    int
		async   bool
	}{
		{"not stated: this decoder's own cut", 2, attn, 0, n - 2, true},
		{"the sides agree", 2, attn, n - 2, n - 2, true},
		{"a prefiller that cut more: its count wins", 0, attn, n - 3, n - 3, true},
		{"a prefiller that cut less: capped at this cut", 2, attn, n - 1, n - 2, true},
		{"a Mamba prefiller that cut more: its count wins", 1, mamba, n - 3, n - 3, true},
		{"a Mamba state past this cut: recompute the prompt", 2, mamba, n - 1, 0, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			cfg := Default()
			cfg.PrefillBackoff, cfg.Groups = c.backoff, c.groups
			s := New(cfg)
			r := &sched.Request{ID: "d", Prompt: make([]int64, n),
				Transfer: &sched.TransferParams{DoRemotePrefill: true, HasRemote: true, RemoteBlocks: 7,
					RemoteNumTokens: c.remote}}
			got, async := s.MatchedTokens(r, 0)
			if got != c.want || async != c.async {
				t.Errorf("matched %d (async %v), want %d (async %v)", got, async, c.want, c.async)
			}
		})
	}
}

// The prefiller reports, with the blocks it holds for the read, the tokens it computed
// (remote_num_tokens = request.num_computed_tokens, pull_scheduler.py:279@3b3ffc97), and forgets
// them once the read is done.
func TestThePrefillerReportsTheTokensItComputed(t *testing.T) {
	s := New(Default())
	r := &sched.Request{ID: "p", Prompt: make([]int64, 40), NumComputed: 39, Status: sched.FinishedLength,
		Transfer: &sched.TransferParams{DoRemoteDecode: true}}
	if !s.FinishedAllGroups(r, [][]int{{1, 2, 3}}) {
		t.Fatal("the prefill's blocks were not held for the read")
	}
	if n, ok := s.SentTokens("p"); !ok || n != 39 {
		t.Fatalf("SentTokens = %d, %v; want 39, true", n, ok)
	}
	s.AfterOutput(sched.TransferOutcome{FinishedSending: []string{"p"}})
	if _, ok := s.SentTokens("p"); ok {
		t.Error("the count outlived the read")
	}
}
