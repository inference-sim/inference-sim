package sched

import (
	"encoding/binary"
	"hash/fnv"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
)

// The cache replay, given the cache calls vLLM 3b3ffc97's own scheduler made (the oracle's golden
// traces: which request each step admitted and how many tokens it scheduled for every request, and
// which requests finished), finds for every request the prefix hit vLLM's KV cache manager found.
// It runs on every oracle scenario with prefix caching on whose trace has no preemption, speculative
// decoding, adapter or abort (the replay prices none of them); vLLM's hit is the trace's prefix_hit
// where it records one, else the prompt and output tokens the request had less the tokens it was
// scheduled.
func TestCacheReplayHitsAreVLLMsOnTheOraclesTraces(t *testing.T) {
	scenarios, err := filepath.Glob("../../oracle/scenarios/*.json")
	if err != nil || len(scenarios) == 0 {
		t.Fatalf("no oracle scenarios found (%v)", err)
	}
	ran, hits := 0, 0
	for _, path := range scenarios {
		name := strings.TrimSuffix(filepath.Base(path), ".json")
		var sc scenario
		readJSON(t, path, &sc)
		golden := filepath.Join("testdata", "golden", name+".json")
		c := sc.Config
		if !testgz.Exists(golden) || !c.EnablePrefixCaching || c.ExpectGroupsError || c.Speculative != nil || c.KVEvents ||
			c.CacheConfig.PrefixMatchUnit != 0 || c.Parallel.DecodeContextParallelSize > 1 {
			continue
		}
		skip := false
		for _, r := range sc.Requests {
			skip = skip || r.LoRA != "" || r.AbortStep != nil
		}
		var want trace
		readJSON(t, golden, &want)
		for _, st := range want.Steps {
			skip = skip || len(st.Preempted) > 0
		}
		if skip || len(want.Steps) == 0 {
			continue
		}
		t.Run(name, func(t *testing.T) {
			n := replayGolden(t, sc, want)
			ran++
			hits += n
		})
	}
	if ran < 5 || hits == 0 {
		t.Fatalf("the replay ran on %d traces with %d prefix hits: too few to say it finds vLLM's hits", ran, hits)
	}
}

// replayGolden drives a replay through a golden trace's cache calls and compares each request's hit;
// it returns how many requests found a hit.
func replayGolden(t *testing.T, sc scenario, want trace) int {
	t.Helper()
	cr, err := NewCacheReplay(scenarioConfig(t, sc))
	if err != nil {
		t.Skipf("no replay for this configuration: %v", err)
	}
	type req struct {
		prompt, output    []int64
		arrival, priority int
	}
	reqs := map[string]req{}
	var order []string
	for _, r := range sc.Requests {
		reqs[r.ID] = req{prompt: r.Prompt, output: r.Output, arrival: r.ArrivalStep, priority: r.Priority}
		order = append(order, r.ID)
	}
	sort.SliceStable(order, func(i, j int) bool {
		a, b := reqs[order[i]], reqs[order[j]]
		if sc.Config.SchedulingPolicy == "priority" && a.priority != b.priority {
			// The priority policy's waiting queue: the lowest priority value first.
			return a.priority < b.priority
		}
		if a.arrival != b.arrival {
			return a.arrival < b.arrival
		}
		return order[i] < order[j]
	})
	rank := map[string]int{}
	for i, id := range order {
		rank[id] = i
	}
	computed, scheduled, hit := map[string]int{}, map[string]int{}, map[string]int{}
	admitted := map[string]bool{}
	seq := map[string]int{} // the order of admission, which is the running queue's
	for _, st := range want.Steps {
		ids := make([]string, 0, len(st.Scheduled))
		for id := range st.Scheduled {
			ids = append(ids, id)
		}
		// Running requests first, then the waiting ones in the policy's order, as schedule() takes them.
		sort.Slice(ids, func(i, j int) bool {
			if admitted[ids[i]] != admitted[ids[j]] {
				return admitted[ids[i]]
			}
			return rank[ids[i]] < rank[ids[j]]
		})
		for _, id := range ids {
			n := st.Scheduled[id]
			r := reqs[id]
			scheduled[id] += n
			if !admitted[id] {
				keys := tokenBlockKeys(append(append([]int64(nil), r.prompt...), r.output...), cr.HashBlockTokens(), cr.Lookahead())
				h, err := cr.AdmitScheduled(id, keys, len(r.prompt), n)
				if err != nil {
					t.Fatalf("step %d: %s: %v", st.Step, id, err)
				}
				admitted[id], hit[id], computed[id] = true, h, h+n
				seq[id] = len(seq)
				continue
			}
			computed[id] += n
			if err := cr.Decode(id, computed[id]); err != nil {
				t.Fatalf("step %d: %s: %v", st.Step, id, err)
			}
		}
		for id, h := range st.PrefixHit {
			if hit[id] != h {
				t.Errorf("step %d: %s: the replay found a hit of %d tokens, vLLM %d", st.Step, id, hit[id], h)
			}
		}
		// The finished requests free their blocks in the running queue's order (update_from_output
		// walks the scheduled requests in it), which orders the free queue's eviction.
		fin := append([]string(nil), st.Finished...)
		sort.Slice(fin, func(i, j int) bool { return seq[fin[i]] < seq[fin[j]] })
		for _, id := range fin {
			if err := cr.Finish(id, computed[id]); err != nil {
				t.Fatalf("step %d: finish %s: %v", st.Step, id, err)
			}
		}
		if got := cr.s.KV.Pool.NumFree(); got != st.FreeBlocks {
			t.Errorf("step %d: the replay's pool has %d free blocks, vLLM's %d", st.Step, got, st.FreeBlocks)
		}
	}
	found := 0
	for id, f := range want.Finished {
		if !admitted[id] {
			continue
		}
		// Every token but the last sampled one was computed: what was scheduled, and the hit.
		if vllm := len(reqs[id].prompt) + f.OutputTokens - 1 - scheduled[id]; vllm != hit[id] {
			t.Errorf("%s: the replay found a hit of %d tokens, vLLM %d", id, hit[id], vllm)
		}
		if hit[id] > 0 {
			found++
		}
	}
	return found
}

// tokenBlockKeys is a key per whole hash block of tokens, naming the block's tokens and the
// lookahead tokens after it: two keys are equal exactly when those tokens are (up to a 64-bit hash).
func tokenBlockKeys(tokens []int64, block, lookahead int) []int64 {
	var keys []int64
	var b [8]byte
	for end := block; end+lookahead <= len(tokens); end += block {
		h := fnv.New64a()
		for _, x := range tokens[end-block : end+lookahead] {
			binary.LittleEndian.PutUint64(b[:], uint64(x))
			h.Write(b[:])
		}
		keys = append(keys, int64(h.Sum64()))
	}
	return keys
}
