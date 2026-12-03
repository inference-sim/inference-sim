// Original to blis-sglang.

package sched

import (
	"fmt"
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/core/disagg"
)

// BenchmarkIdleBootstrapQueue is gate 7: a prefill iteration with 10,000 requests in the bootstrap
// queue whose senders cannot change (the decode node's destination is far in the future) costs what
// an iteration with none costs, not 10,000 polls.
func BenchmarkIdleBootstrapQueue(b *testing.B) {
	for _, n := range []int{0, 10000} {
		b.Run(fmt.Sprintf("idle=%d", n), func(b *testing.B) {
			delays := map[int64]disagg.Delays{}
			arr := make([]Arrival, n)
			for i := range arr {
				room := int64(1000 + i)
				delays[room] = disagg.Delays{Connect: 1 << 30, Dest: 1 << 30, Transfer: 1}
				arr[i] = Arrival{RID: fmt.Sprintf("r%d", i), Prompt: []int64{1, 2, 3, 4}, MaxNewTokens: 1, IgnoreEOS: true, BootstrapRoom: &room}
			}
			t := &testing.T{}
			cfg := pdBase("prefill")
			cfg.MaxTotalNumTokens, cfg.MaxReqLen, cfg.MaxReqInputLen = 1<<20, 1<<20-1, 1<<20-8
			s := newNode(t, cfg, disagg.NewFabric(delays).Prefill())
			if err := s.AdvancePrefill(arr, 0); err != nil {
				b.Fatal(err)
			}
			if err := s.AdvancePrefill(nil, 1); err != nil {
				b.Fatal(err)
			}
			if got := s.pd.pf.bootstrap.Len(); got != n {
				b.Fatalf("bootstrap queue holds %d, want %d", got, n)
			}
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := s.AdvancePrefill(nil, 2+i); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
