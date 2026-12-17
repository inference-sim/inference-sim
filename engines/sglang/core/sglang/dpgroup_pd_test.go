// Original to blis-sglang.

package sglang

import (
	"fmt"
	"testing"
)

// pdGroup is an attention-DP group of dp ranks, each a P/D node of the given mode, over the pair test's
// scheduler settings; the prefill node follows the bootstrap room, as SGLang resolves it.
func pdGroup(t *testing.T, mode string, dp, page, tokens, rows, extra int) *DPGroup {
	t.Helper()
	e := pdEngine(t, mode, page, tokens, rows, extra)
	method := BalanceRoundRobin
	if mode == "prefill" {
		method = BalanceFollowBootstrapRoom
	}
	g, err := NewDP(e.cfg, dp, method, flat{}, emptyList())
	if err != nil {
		t.Fatal(err)
	}
	g.SetKVBytesPerToken(kvToken)
	return g
}

// A P/D pair whose nodes run DP attention serves every request: the prefill node's controller sends a
// leg to rank bootstrap_room mod dp (follow_bootstrap_room, data_parallel_controller.py:890-899@c4af57ff),
// the decode node's receiver reaches that rank (decode.py:1191-1210), the decode node spreads its legs
// round-robin, and each rank's KV moves in whole pages from the rank that prefilled it.
func TestAPDPairWithDPAttentionServesEveryRequest(t *testing.T) {
	bothLoops(t, func(t *testing.T) {
		const page = 16
		pre := pdGroup(t, "prefill", 2, page, 4096, 8, 0)
		dec := pdGroup(t, "decode", 2, page, 4096, 4, 4)
		p := newPair(t, pre, dec)
		prompts := []int{10, 150, 33, 97, 64, 5, 41}
		prefillRank, decodeRank := map[int]int{}, map[int]int{}
		for i, n := range prompts {
			at := int64(i) * 300
			p.send(at, fmt.Sprintf("r%d", i), n, 6, roomOf(i))
			p.at(at, kStep, func() {
				k, ok := pre.RankOf(fmt.Sprintf("r%d/p", i))
				d, dok := dec.RankOf(fmt.Sprintf("r%d/d", i))
				if !ok || !dok {
					t.Fatalf("r%d is on no rank right after it arrived", i)
				}
				prefillRank[i], decodeRank[i] = k, d
			})
		}
		p.run()
		for i := range prompts {
			if prefillRank[i] != roomOf(i)%2 {
				t.Errorf("r%d (room %d) prefilled on rank %d, want room mod 2", i, roomOf(i), prefillRank[i])
			}
			if decodeRank[i] != i%2 {
				t.Errorf("r%d decoded on rank %d, want %d (round robin)", i, decodeRank[i], i%2)
			}
		}
		pn, dn := p.nodes["p:1"], p.nodes["d:1"]
		for i, plen := range prompts {
			id := fmt.Sprintf("r%d", i)
			pf, df := pn.fates[id+"/p"], dn.fates[id+"/d"]
			if len(pf) != 1 || len(df) != 1 || df[0].OutputTokens != 6 {
				t.Fatalf("%s: fates %+v on the prefill node, %+v on the decode node, want one each and 6 tokens", id, pf, df)
			}
			var pages int
			for _, w := range p.writes {
				if w.rid == id+"/p" {
					pages += w.pages
				}
			}
			if want := (plen + page - 1) / page; pages != want {
				t.Errorf("%s: %d pages moved, want %d", id, pages, want)
			}
		}
		if s := pre.Snapshot(); s.Waiting != 0 || s.Running != 0 {
			t.Errorf("the prefill node did not drain: %+v", s)
		}
		if s := dec.Snapshot(); s.Waiting != 0 || s.Running != 0 {
			t.Errorf("the decode node did not drain: %+v", s)
		}
	})
}
