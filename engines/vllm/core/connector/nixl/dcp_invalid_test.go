package nixl

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// With decode context parallelism a full-attention block spans BlockSize x DCP tokens, and vLLM's
// scheduler recovers from a failed KV load by that scheduler block size
// (_update_requests_with_invalid_blocks, vllm/v1/core/sched/scheduler.py:4177-4203@3b3ffc97:
// self.block_size, which resolve_kv_cache_block_sizes sets to cache_config.block_size x dcp for a
// single group, kv_cache_utils.py:882-903@3b3ffc97). A NIXL decoder whose pull reports one block invalid
// must therefore resume computing at the first span of the invalid block, a multiple of the
// scaled block size, with every earlier block still counted as loaded. Stepped by the unscaled
// engine block size, the recovery marks the wrong block and cuts the computed tokens off any
// block boundary.
func TestAFailedNIXLLoadUnderDCPTruncatesAtTheScaledBlock(t *testing.T) {
	const (
		blockSize = 4
		dcp       = 4
		span      = blockSize * dcp
		prompt    = 64
	)
	for badIdx := 1; badIdx <= 2; badIdx++ {
		s, err := sched.New(sched.Config{KVTransfer: true, MaxNumSeqs: 4, MaxNumBatchedTokens: 128, BlockSize: blockSize, DCP: dcp,
			NumBlocks: 400, MaxModelLen: 256, EnableChunkedPrefill: true, Policy: sched.FCFS, EnablePrefixCaching: true,
			ReserveFullSequence: true})
		if err != nil {
			t.Fatal(err)
		}
		if got := s.KV.BlockSize(); got != span {
			t.Fatalf("setup: the scheduler block spans %d tokens, want %d", got, span)
		}
		cfg := Default()
		cfg.PrefillBackoff = Backoff(sched.Spec{}, false, false)
		cfg.HashBlockSize, cfg.HashLookahead = s.KV.HashBlockSize(), s.HashLookahead()
		cfg.Groups = []Group{{BlockSize: s.KV.GroupBlockSize(0)}}
		conn := New(cfg)
		if err := s.SetConnector(conn, sched.ConnectorConfig{Consumer: true}); err != nil {
			t.Fatal(err)
		}
		r := &sched.Request{ID: "d", Prompt: promptOf(prompt), MaxTokens: 4, EOS: eosToken,
			Transfer: &sched.TransferParams{DoRemotePrefill: true, HasRemote: true, RemoteBlocks: 1}}
		if err := s.Add(r); err != nil {
			t.Fatal(err)
		}
		admit := s.Schedule()
		conn.BuildMeta()
		if got := s.WaitingForRemoteKV(); len(got) != 1 || got[0] != "d" {
			t.Fatalf("setup: waiting for remote KV %v, want [d]", got)
		}
		blocks := s.KV.Blocks("d")
		if len(blocks) <= badIdx {
			t.Fatalf("setup: %d blocks, need more than %d", len(blocks), badIdx)
		}
		before := r.NumComputed
		s.UpdateWith(admit, nil, sched.TransferOutcome{FinishedRecving: []string{"d"}, InvalidBlocks: []int{blocks[badIdx].ID}})
		if want := badIdx * span; r.NumComputed != want {
			t.Errorf("block %d of %d invalid (%d tokens loaded before): the request resumes at token %d, want %d (the start of that block, a multiple of the %d-token scheduler block)",
				badIdx, len(blocks), before, r.NumComputed, want, span)
		}
	}
}
