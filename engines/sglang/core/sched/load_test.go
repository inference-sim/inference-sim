// Original to blis-sglang.

package sched

import "testing"

// A request in the middle of a chunked prefill counts once in its rank's load: the chunk already
// allocated is in the pool's used tokens and only the rest of its prompt is added.
func TestLoadCountsAChunkedPromptOnce(t *testing.T) {
	cfg := baseConfig(t)
	chunk := 4
	cfg.ChunkedPrefillSize = &chunk
	s, err := build(cfg, 13)
	if err != nil {
		t.Fatal(err)
	}
	prompt := make([]int64, 10)
	for i := range prompt {
		prompt[i] = int64(i + 1)
	}
	if err := s.Enqueue(Arrival{RID: "a", Prompt: prompt, MaxNewTokens: 2}); err != nil {
		t.Fatal(err)
	}
	if l, err := s.Launch(); err != nil || l == nil {
		t.Fatalf("no pass: %v", err)
	}
	if s.chunkedReq == nil {
		t.Fatal("the prompt was not chunked")
	}
	if reqs, toks := s.Load(); reqs != 0 || toks != 10 {
		t.Errorf("after the first chunk: load (%d, %d), want (0, 10): a chunked request is in no queue (num_running_reqs, num_waiting_reqs) and its prompt is counted once", reqs, toks)
	}
}
