// Original to blis-vllm.

package nixl

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// The prefiller's truncation cuts the request's block hashes to the blocks its remaining tokens
// fill (_truncate_request_for_prefill, base_scheduler.py:554-589@3b3ffc97; truncate_block_hashes,
// vllm/v1/request.py:312-320@3b3ffc97). A 16-token prompt at hash block 4 has 4 hashes; a backoff
// of 1 leaves 15 tokens and 3 hashes, and the dropped hash, over the cut token, never names a
// block. A prompt cut inside a block it did not fill keeps all its hashes.
func TestTruncationCutsTheBlockHashes(t *testing.T) {
	for _, c := range []struct {
		name            string
		prompt, backoff int
		want            int
	}{
		{"cut into the last full block", 16, 1, 3},
		{"cut inside the partial tail", 18, 1, 4},
		{"no backoff", 16, 0, 4},
	} {
		t.Run(c.name, func(t *testing.T) {
			s, err := sched.New(sched.Config{KVTransfer: true, MaxNumSeqs: 4, MaxNumBatchedTokens: 64, BlockSize: 4,
				NumBlocks: 40, MaxModelLen: 128, EnableChunkedPrefill: true, Policy: sched.FCFS,
				EnablePrefixCaching: true, ReserveFullSequence: true, KVGroups: kv.ResolveGroups(nil, false)})
			if err != nil {
				t.Fatal(err)
			}
			cfg := Default()
			cfg.PrefillBackoff, cfg.HashBlockSize = c.backoff, s.KV.HashBlockSize()
			if err := s.SetConnector(New(cfg), sched.ConnectorConfig{Producer: true}); err != nil {
				t.Fatal(err)
			}
			prompt := make([]int64, c.prompt)
			for i := range prompt {
				prompt[i] = int64(100 + i)
			}
			r := &sched.Request{ID: "p", Prompt: prompt, MaxTokens: 8, EOS: -1,
				Transfer: &sched.TransferParams{DoRemoteDecode: true}}
			if err := s.Add(r); err != nil {
				t.Fatal(err)
			}
			if got := len(r.BlockHashes()); got != c.want {
				t.Fatalf("%d prompt tokens, backoff %d: %d block hashes after truncation, want %d",
					c.prompt, c.backoff, got, c.want)
			}
			if want := kv.BlockHashes(r.Prompt, 4, r.Keys); len(want) == c.want {
				for i := range want {
					if string(want[i]) != string(r.BlockHashes()[i]) {
						t.Errorf("hash %d is not the hash of the truncated prompt's block", i)
					}
				}
			}
		})
	}
}
