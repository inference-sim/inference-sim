// Original to blis-sglang.

package sglang

import (
	"fmt"
	"reflect"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

	"github.com/inference-sim/inference-sim/engines/sglang/core/sched"
)

// pdNode is pdEngine's node with the page size and the chunk the test states.
func pdNode(t *testing.T, mode string, page int) *Engine { return pdEngine(t, mode, page, 4096, 8, 4) }

// colocatedOf is the engine of the node's own scheduler arguments with no disaggregation.
func colocatedOf(t *testing.T, mode string, page int) *Engine {
	t.Helper()
	chunk := 64
	a := SchedArgs{PageSize: page, SchedulePolicy: "fcfs", MaxPrefillTokens: 16384, ChunkedPrefillSize: &chunk,
		DisableRadixCache: mode == "decode", DisableOverlapSchedule: !pdOverlap, ScheduleConservativeness: 1}
	cfg, err := SchedConfig(a, Runtime{MaxTotalNumTokens: 4096, ReqPoolSize: 8, MaxRunningRequests: 8, ContextLen: 4096,
		EOSTokenIDs: []int64{100}, VocabSize: 1000}, DefaultEnv())
	if err != nil {
		t.Fatal(err)
	}
	e, err := New(cfg, flat{}, emptyList())
	if err != nil {
		t.Fatal(err)
	}
	return e
}

// closedShapes runs colocated requests through e one pass at a time and returns each pass's requests.
func closedShapes(t *testing.T, e engine.Engine) [][]engine.Scheduled {
	t.Helper()
	for i, n := range []int{20, 150, 33, 97, 64, 5, 200} {
		pr := make([]int32, n)
		for j := range pr {
			pr[j] = int32(200 + (i*13+j)%700)
		}
		r := engine.Request{ID: fmt.Sprintf("r%d", i), Prompt: pr, Output: outputOf(7, 300), MaxOutputTokens: 7,
			Tags: map[string]string{"ignore_eos": "true"}}
		if err := e.Add(r, 0); err != nil {
			t.Fatal(err)
		}
	}
	var out [][]engine.Scheduled
	now := engine.Time(0)
	for step := 0; step < 3000; step++ {
		b, err := e.Schedule(now)
		if err != nil {
			t.Fatal(err)
		}
		if b.Empty() {
			if len(out) > 0 {
				return out
			}
			now += 1000
			continue
		}
		out = append(out, append([]engine.Scheduled(nil), b.Reqs...))
		now += e.StepTime(b)
		if _, err := e.Complete(b.ID, engine.Outcome{}, now); err != nil {
			t.Fatal(err)
		}
	}
	t.Fatal("no progress")
	return nil
}

// The unpaired twin of a prefill or a decode node schedules a closed load as a colocated engine of the
// node's own scheduler arguments does, and carries the optional interfaces of one.
func TestUnpairedTwinSchedulesAsAColocatedEngine(t *testing.T) {
	bothLoops(t, func(t *testing.T) {
		for _, mode := range []string{"prefill", "decode"} {
			for _, page := range []int{1, 16} {
				for _, priced := range []bool{false, true} {
					t.Run(fmt.Sprintf("%s page%d priced=%v", mode, page, priced), func(t *testing.T) {
						node := pdNode(t, mode, page)
						if _, err := node.StubTwin(); err == nil {
							t.Fatal("the node's own twin is refused today: the pair twin is the way to ask")
						}
						twin, err := node.UnpairedTwin(priced)
						if err != nil {
							t.Fatal(err)
						}
						colo := colocatedOf(t, mode, page)
						if got, want := closedShapes(t, twin), closedShapes(t, colo); !reflect.DeepEqual(got, want) {
							t.Fatalf("the twin's schedule differs from the colocated engine's:\n twin %v\n colo %v", got, want)
						}
						if _, err := twin.(engine.StubTwin).StubTwin(); err != nil {
							t.Fatalf("the twin's own stub twin: %v", err)
						}
						if _, err := twin.(engine.PricedTwin).PricedTwin(); err != nil {
							t.Fatalf("the twin's own priced twin: %v", err)
						}
						if twin.(engine.PrefixCaching).PrefixCaching() != colo.PrefixCaching() {
							t.Fatal("the twin's prefix caching differs from the colocated engine's")
						}
						if _, ok := twin.(engine.Peered); !ok {
							t.Fatal("the twin lacks the interfaces the colocated engine has") // the same type
						}
						if twin.(*Engine).PeerAddr() != "" {
							t.Fatal("the twin has a peer")
						}
					})
				}
			}
		}
	})
}

// A prefill node's handoff moves for n prompt tokens are the writes a real pair reports for a request of n
// tokens, field by field, and each is priced by the node's PeerWriteBytes as the real write is; a decode node
// starts none.
func TestHandoffMovesAreTheWritesAPairStarts(t *testing.T) {
	self, peer := plan.Endpoint{Node: 3, Rack: 1}, plan.Endpoint{Node: 5, Rack: 2}
	bothLoops(t, func(t *testing.T) {
		for _, page := range []int{1, 16} {
			for _, n := range []int{1, 15, 64, 65, 150, 1000} {
				t.Run(fmt.Sprintf("page%d/n%d", page, n), func(t *testing.T) {
					node := pdNode(t, "prefill", page)
					node.SetKVBytesPerToken(kvToken)
					if err := node.PlaceAt(self); err != nil {
						t.Fatal(err)
					}
					got, err := node.HandoffMoves(n, self, peer)
					if err != nil {
						t.Fatal(err)
					}
					pre, dec := pdNode(t, "prefill", page), pdNode(t, "decode", page)
					p := newPair(t, pre, dec)
					if err := pre.PlaceAt(self); err != nil {
						t.Fatal(err)
					}
					if err := pre.PlacePeer("d:1", peer); err != nil {
						t.Fatal(err)
					}
					p.send(0, "r", n, 4, 7)
					p.run()
					want := p.started
					if len(want) == 0 || len(got) != len(want) {
						t.Fatalf("got %d moves, a run starts %d", len(got), len(want))
					}
					for i := range got {
						g, w := got[i], want[i]
						if err := g.Validate(); err != nil {
							t.Fatal(err)
						}
						if g.Kind != w.Kind || g.Tokens != w.Tokens || g.Blocks != w.Blocks || g.Tier != w.Tier || g.Move != w.Move {
							t.Errorf("move %d: %+v, a run starts %+v", i, g, w)
						}
						gb, ok := node.PeerWriteBytes(g)
						if wb := p.writes[i].bytes; !ok || gb != wb {
							t.Errorf("move %d prices %d bytes (%v), the run's write %d", i, gb, ok, wb)
						}
					}
				})
			}
		}
	})
	if got, err := pdNode(t, "decode", 16).HandoffMoves(100, self, peer); err != nil || len(got) != 0 {
		t.Fatalf("a decode node starts none, got %v, %v", got, err)
	}
}

// A node that holds an offload tier its twin could not drop is refused by name.
func TestUnpairedTwinRefusesAnOffloadTier(t *testing.T) {
	node := pdNode(t, "decode", 16)
	node.cfg.PD = &sched.PDConfig{DisaggregationMode: "decode", DecodeOffload: true}
	if _, err := node.UnpairedTwin(false); err == nil {
		t.Fatal("a decode node with an offload tier has a twin")
	}
}

// An engine built with disable_radix_cache keeps no prompt of a finished request, so it states that prefix caching is off; the
// default engine keeps them and states it on. The estimate reads this statement to decide whether repeated prompts hit a cache,
// so a disabled cache that stated caching on would be priced cache hits the engine never has.
func TestAnEngineWithTheRadixCacheDisabledStatesNoPrefixCaching(t *testing.T) {
	if !colocatedOf(t, "prefill", 16).PrefixCaching() {
		t.Error("the default engine keeps finished prompts in its radix cache, yet states prefix caching off")
	}
	if colocatedOf(t, "decode", 16).PrefixCaching() { // colocatedOf disables the radix cache for "decode"
		t.Error("an engine built with disable_radix_cache keeps no prompt, yet states prefix caching on")
	}
}
