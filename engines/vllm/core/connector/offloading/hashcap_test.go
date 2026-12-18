// Original to blis-vllm.

package offloading

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// num_offloadable_tokens caps the tokens at the hashed tokens (offloading/state.py:430-438@3b3ffc97):
// only hashed tokens can be keyed, and with a drafter's hash lookahead the hashes lag the tokens.
// The law: the offloadable tokens never pass len(block_hashes) * tokens_per_hash, at any step.
func TestOffloadableTokensNeverPassTheHashedTokens(t *testing.T) {
	for _, lookahead := range []int{0, 1, 3} {
		for _, n := range []int{20, 32, 47} {
			layers := []kv.Group{{Kind: kv.FullAttention}}
			s, err := sched.New(sched.Config{MaxNumSeqs: 4, MaxNumBatchedTokens: 512, BlockSize: protoBlock, NumBlocks: 64,
				MaxModelLen: 1024, EnableChunkedPrefill: true, EnablePrefixCaching: true, ReserveFullSequence: true,
				KVGroups: kv.ResolveGroups(layers, false), MaxConcurrentBatches: 1, KVTransfer: true,
				Spec: sched.Spec{HashLookahead: lookahead}})
			if err != nil {
				t.Fatal(err)
			}
			conn, err := New(Config{Groups: []Group{{BlockSize: protoBlock}}, TokensPerHash: s.KV.HashBlockSize(),
				NumChunks: 64, OffloadPromptOnly: true, PrefixCaching: true, Workers: 1})
			if err != nil {
				t.Fatal(err)
			}
			if err := s.SetConnector(conn, sched.ConnectorConfig{Consumer: true, Producer: true}); err != nil {
				t.Fatal(err)
			}
			if err := s.Add(&sched.Request{ID: "a", Prompt: prompt(n, 1), MaxTokens: 4, EOS: -1}); err != nil {
				t.Fatal(err)
			}
			r := s.Request("a")
			w := newWorker()
			for i := 0; i < 6 && r != nil && !r.IsFinished(); i++ {
				hashed := len(r.BlockHashes()) * s.KV.HashBlockSize()
				for _, computed := range []int{r.NumComputed, r.NumTokens(), r.NumPromptTokens()} {
					if got := conn.offloadable(r, computed); got > hashed {
						t.Fatalf("lookahead %d prompt %d step %d: offloadable(%d) = %d past the %d hashed tokens",
							lookahead, n, i, computed, got, hashed)
					}
				}
				stepOnce(t, s, w, i)
			}
		}
	}
}
