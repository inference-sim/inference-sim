// Original to blis-vllm.

package offloading

import (
	"slices"
	"sort"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// _update_req_states skips a full table's local prefix when it collects write candidates. The core
// can shorten the hit after the lookup, so the prefix is min(num_locally_computed_tokens,
// num_computed_tokens), except under a bounded replay (replay_start set), which moves the execution
// start without dropping the full-attention prefix (offloading/scheduler.py:1463-1481@3b3ffc97).
func TestAReplayedHitKeepsItsWholeLocalPrefixOutOfTheWriteCandidates(t *testing.T) {
	for _, c := range []struct {
		replayStart int
		want        []int
	}{
		{0, []int{2, 3, 4}}, // the core shortened the hit to 16 tokens: one prefix block
		{16, []int{3, 4}},   // a replay from token 16: the 32-token local hit's two blocks stay
	} {
		conn, err := New(Config{Groups: []Group{{BlockSize: 16}}, TokensPerHash: 16, NumChunks: 8, Workers: 1})
		if err != nil {
			t.Fatal(err)
		}
		r := &sched.Request{ID: "a", Prompt: prompt(64, 1), MaxTokens: 1, EOS: -1}
		conn.OnNewRequest(r)
		conn.reqs["a"].localHit = 32
		r.NumComputed, r.ReplayStart = 16, c.replayStart
		conn.updateReqStates(sched.StepOutput{Reqs: []sched.StepRequest{{ID: "a", NewBlocks: [][]int{{1, 2, 3, 4}}, Full: true}}},
			map[string]bool{"a": true})
		var got []int
		for b := range conn.allocated {
			got = append(got, b)
		}
		sort.Ints(got)
		if !slices.Equal(got, c.want) {
			t.Errorf("replay_start %d: write candidates %v, want %v", c.replayStart, got, c.want)
		}
	}
}
