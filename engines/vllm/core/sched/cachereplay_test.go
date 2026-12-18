package sched

import (
	"fmt"
	"hash/fnv"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
)

// The cache replay finds, for every request, the prefix hit the scheduler's own step loop finds when
// the requests come one at a time: multi-turn sessions on deepseek-v4.1-flash's KV layers (sliding
// windows with bounded replay, compressed MLA groups, circular buffers) in a small pool, each turn's
// prompt its stream's last prompt, the output the model gave and a new message, with prefills longer
// than the step's token budget.
func TestCacheReplayFindsThePrefixHitTheSchedulersStepLoopFinds(t *testing.T) {
	var sc scenario
	readJSON(t, "../../oracle/scenarios/swa/swa-stated-true-v2.json", &sc)
	c := sc.Config
	for i := range c.KVLayers {
		if c.KVLayers[i].Spec == "sliding_window_mla" {
			c.KVLayers[i].BoundedReplay = true
		}
	}
	cfg := Config{RetentionInterval: retentionInterval(t, c.KVLayers, c.CacheConfig.PrefixCacheRetentionInterval),
		MaxNumSeqs: c.MaxNumSeqs, MaxNumBatchedTokens: c.MaxNumBatchedTokens, BlockSize: c.BlockSize,
		NumBlocks: c.NumBlocks, MaxModelLen: c.MaxModelLen, EnableChunkedPrefill: true, Policy: FCFS,
		EnablePrefixCaching: true, ReserveFullSequence: true, Watermark: c.Watermark,
		KVGroups: kvGroups(t, c.KVGroups, c.KVLayers, kv.GroupOptions{DisableHybrid: c.DisableHybridKVCacheManager, BlockSize: c.BlockSize})}
	loop, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	replay, err := NewCacheReplay(cfg)
	if err != nil {
		t.Fatal(err)
	}
	tok := func(stream, turn, i int) int64 { return int64(1000 + (stream*7919+turn*104729+i*31)%200000) }
	prompts := map[int][]int64{}
	hits, misses, n := 0, 0, 0
	for turn := 0; turn < 6; turn++ {
		for stream := 0; stream < 3; stream++ {
			p := prompts[stream]
			if p == nil {
				for i := 0; i < 150; i++ {
					p = append(p, tok(9, 0, i))
				}
			}
			for i := 0; i < 60+37*stream+11*turn; i++ {
				p = append(p, tok(stream, turn, i))
			}
			out := 10 + 70*((stream+turn)%3)
			if len(p)+out >= cfg.MaxModelLen {
				continue
			}
			output := make([]int64, out)
			for i := range output {
				output[i] = tok(stream+5, turn, i)
			}
			n++
			id := fmt.Sprintf("r%d", n)
			want := stepUntilDone(t, loop, &Request{ID: id, Prompt: p, MaxTokens: out, EOS: -1}, output)
			seq := append(append([]int64(nil), p...), output...)
			got, err := replay.Admit(id, blockKeys(seq, replay.HashBlockTokens(), replay.Lookahead()), len(p))
			if err != nil {
				t.Fatal(err)
			}
			if err := replay.Finish(id, len(seq)-1); err != nil { // the last sampled token is never computed
				t.Fatal(err)
			}
			if got != want {
				t.Errorf("%s (stream %d, turn %d, prompt %d): the replay finds a hit of %d tokens, the step loop %d", id, stream, turn, len(p), got, want)
			}
			if want > 0 {
				hits++
			} else {
				misses++
			}
			prompts[stream] = seq
		}
	}
	if hits < 3 || misses < 1 {
		t.Fatalf("%d hits and %d misses: the sessions do not exercise the cache", hits, misses)
	}
}

// blockKeys is a key per whole block of tokens (and the lookahead tokens after it).
func blockKeys(tokens []int64, block, lookahead int) []int64 {
	var keys []int64
	for i := 0; (i+1)*block+lookahead <= len(tokens); i++ {
		h := fnv.New64a()
		for _, x := range tokens[i*block : (i+1)*block+lookahead] {
			_, _ = fmt.Fprint(h, x, ",")
		}
		keys = append(keys, int64(h.Sum64()>>1))
	}
	return keys
}

// stepUntilDone runs the step loop on one request until it finishes, sampling output, and returns
// the tokens of its prompt and output it never computed: the prefix its admission took from the
// cache, less the window a bounded replay recomputes.
func stepUntilDone(t *testing.T, s *Scheduler, r *Request, output []int64) int {
	t.Helper()
	if err := s.Add(r); err != nil {
		t.Fatal(err)
	}
	scheduled, sampledN := 0, 0
	for step := 0; step < 100000; step++ {
		out := s.Schedule()
		scheduled += out.Scheduled[r.ID]
		sampled := map[string][]int64{}
		for id := range out.Scheduled {
			if q := s.Request(id); q != nil && !q.IsPrefillChunk && sampledN < len(output) {
				sampled[id] = []int64{output[sampledN]}
				sampledN++
			}
		}
		for _, f := range s.Update(out, sampled) {
			if f.ID == r.ID {
				// Every token but the last sampled one was computed or taken from the cache.
				return len(r.Prompt) + sampledN - 1 - scheduled
			}
		}
	}
	t.Fatalf("%s never finished", r.ID)
	return 0
}
