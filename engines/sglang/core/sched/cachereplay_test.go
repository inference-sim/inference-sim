package sched

import (
	"fmt"
	"testing"
)

// The cache replay finds, for every request, the prefix the scheduler's own step loop finds when the
// requests come one at a time (no batch to share): multi-turn sessions on a hybrid model's tree
// (recurrent states, their checkpoint grid and track interval, the tree's eviction under a small
// pool), each turn's prompt its stream's last prompt, the output the model gave and a new message,
// with prefills longer than the chunk and outputs that cross the track grid.
func TestCacheReplayFindsThePrefixTheSchedulersStepLoopFinds(t *testing.T) {
	var tr trace
	readJSON(t, MambaGoldenDir+"/hybrid-prefix-reuse.trace.json", &tr)
	cfg := tr.Config
	chunk := 512
	cfg.ChunkedPrefillSize = &chunk
	const sampled = 7
	loop, err := buildHybrid(cfg, sampled)
	if err != nil {
		t.Fatal(err)
	}
	s2, err := buildHybrid(cfg, sampled)
	if err != nil {
		t.Fatal(err)
	}
	grid := lcm(lcm(cfg.Mamba.TreeSlotInterval, cfg.PageSize), cfg.Mamba.TrackInterval)
	replay, err := NewCacheReplay(s2, 1, grid, false)
	if err != nil {
		t.Fatal(err)
	}
	tok := func(stream, turn, i int) int64 { return int64(1000 + (stream*7919+turn*104729+i*31)%200000) }
	prompts := map[int][]int64{}
	hits, misses := 0, 0
	n := 0
	for turn := 0; turn < 6; turn++ {
		for stream := 0; stream < 3; stream++ {
			n++
			id := fmt.Sprintf("r%d", n)
			p := prompts[stream]
			if p == nil {
				// a system prompt the streams share, then the stream's first message
				for i := 0; i < 300; i++ {
					p = append(p, tok(9, 0, i))
				}
			}
			for i := 0; i < 150+97*stream+41*turn; i++ {
				p = append(p, tok(stream, turn, i))
			}
			out := 40 + 233*((stream+turn)%3)
			if len(p)+out >= cfg.MaxReqInputLen {
				// past the context the engine aborts the request: the session ends
				continue
			}
			script := make([]int64, out)
			for i := range script {
				script[i] = tok(stream+5, turn, i)
			}
			want := stepUntilDone(t, loop, Arrival{RID: id, Prompt: p, MaxNewTokens: out, IgnoreEOS: true, Script: script})
			got, err := replay.Admit(id, append([]int64(nil), p...), len(p), out)
			if err != nil {
				t.Fatal(err)
			}
			if err := replay.Finish(id, append(append([]int64(nil), p...), script...), len(p)+out); err != nil {
				t.Fatal(err)
			}
			if got != want {
				t.Errorf("%s (stream %d, turn %d, prompt %d): the replay finds %d cached tokens, the step loop %d", id, stream, turn, len(p), got, want)
			}
			if want > 0 {
				hits++
			} else {
				misses++
			}
			// the next turn carries the output the model gave
			prompts[stream] = append(append([]int64(nil), p...), script...)
		}
	}
	if hits < 3 || misses < 1 {
		t.Fatalf("%d hits and %d misses: the sessions do not exercise the cache", hits, misses)
	}
}

// stepUntilDone runs the scheduler's step loop on one request until it finishes, and returns the
// prefix its first extend found.
func stepUntilDone(t *testing.T, s *Scheduler, a Arrival) int {
	t.Helper()
	prefix := -1
	arrivals := []Arrival{a}
	for step := 0; step < 100000; step++ {
		rec, err := s.Step(arrivals)
		if err != nil {
			t.Fatal(err)
		}
		arrivals = nil
		for _, f := range rec.Forwards {
			for i, rid := range f.RIDs {
				if rid == a.RID && prefix < 0 && i < len(f.ExtendPrefixLen) {
					prefix = f.ExtendPrefixLen[i]
				}
			}
		}
		for _, id := range rec.Finished {
			if id == a.RID {
				return prefix
			}
		}
	}
	t.Fatalf("%s never finished", a.RID)
	return 0
}
