// Original to blis-vllm.

package sched

import "testing"

type unorderedConnector struct {
	hmaConnector
	unordered bool
}

func (u *unorderedConnector) HasUnorderedLoads() bool { return u.unordered }

// With several batches in flight the scheduler defers freeing blocks for a connector that
// receives KV or loads it unordered (defer_block_free, vllm/v1/core/sched/scheduler.py:208-216@3b3ffc97;
// has_unordered_loads, vLLM commit eebc0751f7, vLLM PR 69905): a NIXL producer with
// bidirectional_kv_xfer defers as a consumer does. One batch in flight never defers.
func TestUnorderedLoadsDeferBlockFreeLikeAConsumer(t *testing.T) {
	for _, c := range []struct {
		name      string
		batches   int
		conf      ConnectorConfig
		unordered bool
		want      bool
	}{
		{"consumer", 2, ConnectorConfig{Consumer: true}, false, true},
		{"producer", 2, ConnectorConfig{Producer: true}, false, false},
		{"producer with unordered loads", 2, ConnectorConfig{Producer: true}, true, true},
		{"producer with unordered loads, one batch", 1, ConnectorConfig{Producer: true}, true, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			s, err := New(Config{MaxNumSeqs: 4, MaxNumBatchedTokens: 64, BlockSize: 4, NumBlocks: 40, MaxModelLen: 128,
				Async: c.batches > 1, MaxConcurrentBatches: c.batches})
			if err != nil {
				t.Fatal(err)
			}
			conn := &unorderedConnector{hmaConnector: hmaConnector{caps: Capabilities{ConcurrentBatches: true}}, unordered: c.unordered}
			if err := s.SetConnector(conn, c.conf); err != nil {
				t.Fatal(err)
			}
			if s.deferBlockFree != c.want {
				t.Errorf("defer_block_free %t, want %t", s.deferBlockFree, c.want)
			}
		})
	}
}
