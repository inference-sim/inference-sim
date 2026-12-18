package vllm

import (
	"encoding/binary"
	"hash/fnv"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// A data-parallel group's cache replay routes each request to the rank the group's own load
// balancer picks and finds there the prefix that rank's cache holds: multi-turn sessions served one
// request at a time by the group's step loop and by the replay (at the same times) land on the same
// ranks and find the same hits, though a session's turns move between ranks.
func TestDPCacheReplayRoutesAndHitsAsTheGroupDoes(t *testing.T) {
	g := group(t, "")
	rp, err := g.PrefixReplay()
	if err != nil {
		t.Fatal(err)
	}
	type session struct{ tokens []int32 }
	sessions := make([]*session, 5)
	for i := range sessions {
		sessions[i] = &session{}
		for k := 0; k < 9; k++ {
			sessions[i].tokens = append(sessions[i].tokens, int32(100*i+k+1))
		}
	}
	now := engine.Time(0)
	hits, moved := 0, 0
	lastRank := map[int]int{}
	for turn := 0; turn < 4; turn++ {
		for i, s := range sessions {
			if turn > 0 && i == turn%len(sessions) {
				continue // a session that sits a turn out shifts the balancer's rotation for the rest
			}
			id := string(rune('a'+i)) + string(rune('0'+turn))
			r := engine.Request{ID: id, Prompt: append([]int32(nil), s.tokens...), Output: []int32{int32(5000 + 10*i + turn), int32(6000 + 10*i + turn)}}
			cached, rank, end := serve(t, g, r, addAt(g, now), now)
			rp.At(int64(now))
			seq := append(append([]int32(nil), r.Prompt...), r.Output...)
			hit, err := rp.Admit(id, blockKeys32(seq, rp.HashBlockTokens()), len(r.Prompt))
			if err != nil {
				t.Fatal(err)
			}
			if rp.rankOf[id] != rank {
				t.Errorf("%s: the replay routed to rank %d, the group to %d", id, rp.rankOf[id], rank)
			}
			if hit != cached {
				t.Errorf("%s (prompt %d): the replay found a hit of %d tokens, the group's rank %d", id, len(r.Prompt), hit, cached)
			}
			// The last sampled token is never computed: its KV is not written.
			if err := rp.Finish(id, len(seq)-1); err != nil {
				t.Fatal(err)
			}
			if hit > 0 {
				hits++
			}
			if p, ok := lastRank[i]; ok && p != rank {
				moved++
			}
			lastRank[i] = rank
			// The next turn: this prompt, the output and a new message.
			s.tokens = append(append(s.tokens, r.Output...), int32(7000+10*i+turn), int32(7500+10*i+turn), int32(7700+10*i+turn))
			now = end + 1000
		}
	}
	if hits == 0 || moved == 0 {
		t.Fatalf("the sessions found %d hits and moved rank %d times: the test exercises neither", hits, moved)
	}
}

// addAt adds a request at now through the group's internal balancer.
func addAt(g *DPGroup, now engine.Time) func(engine.Request) error {
	return func(r engine.Request) error { return g.Add(r, now) }
}

// blockKeys32 is a key per whole block of tokens, equal exactly when the blocks' tokens are (up to a
// 64-bit hash).
func blockKeys32(tokens []int32, block int) []int64 {
	var keys []int64
	var b [4]byte
	for end := block; end <= len(tokens); end += block {
		h := fnv.New64a()
		for _, x := range tokens[end-block : end] {
			binary.LittleEndian.PutUint32(b[:], uint32(x))
			h.Write(b[:])
		}
		keys = append(keys, int64(h.Sum64()))
	}
	return keys
}
