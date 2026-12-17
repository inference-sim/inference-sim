// Original to blis-sglang.

package sglang

import (
	"fmt"
	"testing"
)

// specPrompts are the prompts of the speculating pair.
var specPrompts = []int{10, 150, 33, 97}

// pdSpecEngine is the engine of e's configuration drafting steps tokens a step at top-k 1 (none at 0).
func pdSpecEngine(t *testing.T, e *Engine, steps int) *Engine {
	t.Helper()
	cfg := e.cfg
	if steps > 0 {
		cfg.SpecNumSteps, cfg.SpecNumDraftTokens = steps, steps+1
	}
	n, err := New(cfg, flat{}, emptyList())
	if err != nil {
		t.Fatal(err)
	}
	n.SetKVBytesPerToken(kvToken)
	return n
}

// A P/D pair may speculate (EAGLE/MTP at top-k 1). The prefill node sends its KV with the drafter's rows
// (prefill.py:380-449@c4af57ff) and the decode node seeds the first draft from the transferred metadata
// (process_prebuilt and build_disagg_draft_input, decode_schedule_batch_mixin.py:125-175), so every decode
// pass is a verify that commits the accepted drafts and one token: of a 9-token answer, the 8 the decode
// node makes take 3 passes at 3 a verify (the last capped) where they take 8 without speculation. It was
// refused by name.
func TestAPDPairSpeculatesOnTheDecodeNode(t *testing.T) {
	bothLoops(t, func(t *testing.T) {
		run := func(steps int) map[string]int {
			pre := pdEngine(t, "prefill", 16, 4096, 8, 0)
			dec := pdEngine(t, "decode", 16, 4096, 4, 4)
			p := newPair(t, pdSpecEngine(t, pre, steps), pdSpecEngine(t, dec, steps))
			p.accept = 2
			for i, n := range specPrompts {
				p.send(int64(i)*400, fmt.Sprintf("r%d", i), n, 9, roomOf(i))
			}
			p.run()
			for i := range specPrompts {
				id := fmt.Sprintf("r%d", i)
				if df := p.nodes["d:1"].fates[id+"/d"]; len(df) != 1 || df[0].OutputTokens != 9 {
					t.Fatalf("%s at %d steps: decode fates %+v, want one with 9 tokens", id, steps, df)
				}
			}
			return p.passes
		}
		base, spec := run(0), run(2)
		for i := range specPrompts {
			k := fmt.Sprintf("d:1 r%d/d", i)
			if want := base[k] - 8 + 3; spec[k] != want {
				t.Errorf("r%d ran %d decode passes under speculation, want %d (%d without it, less 8 single-token passes, plus 3 verifies)", i, spec[k], want, base[k])
			}
		}
	})
}
