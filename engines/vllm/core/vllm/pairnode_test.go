package vllm

import (
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// shapes runs a closed set of colocated requests through e, one batch at a time, and returns each batch's
// requests and tokens: the schedule the engine makes.
func shapes(t *testing.T, e engine.Engine) [][]engine.Scheduled {
	t.Helper()
	for i, n := range []int{20, 150, 33, 97, 64, 5, 200} {
		if err := e.Add(req(fmt.Sprintf("r%d", i), n, 7), 0); err != nil {
			t.Fatal(err)
		}
	}
	var out [][]engine.Scheduled
	now := engine.Time(0)
	for step := 0; step < 2000; step++ {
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

// The unpaired twin of a node of a pair schedules a closed load as a colocated engine of the node's own
// settings does, and carries every optional interface the colocated engine does, so its own twins work.
func TestUnpairedTwinSchedulesAsAColocatedEngine(t *testing.T) {
	for _, c := range []struct{ name, extra string }{
		{"producer", producer}, {"consumer", consumer},
		{"consumer with a batch queue", consumer + "async_scheduling: true\n"},
	} {
		for _, priced := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s priced=%v", c.name, priced), func(t *testing.T) {
				node := mustEngine(t, c.extra)
				if _, err := node.StubTwin(); err == nil {
					t.Fatalf("the node's own twin is refused today: the pair twin is the way to ask")
				}
				twin, err := node.UnpairedTwin(priced)
				if err != nil {
					t.Fatal(err)
				}
				colo := mustEngine(t, strings.ReplaceAll(strings.ReplaceAll(c.extra, producer, ""), consumer, ""))
				if got, want := shapes(t, twin), shapes(t, colo); !reflect.DeepEqual(got, want) {
					t.Fatalf("the twin's schedule differs from the colocated engine's:\n twin %v\n colo %v", got, want)
				}
				if _, ok := twin.(engine.StubTwin); !ok {
					t.Fatal("the twin is no StubTwin")
				}
				if _, ok := twin.(engine.PricedTwin); !ok {
					t.Fatal("the twin is no PricedTwin")
				}
				if _, err := twin.(engine.StubTwin).StubTwin(); err != nil {
					t.Fatalf("the twin's own stub twin: %v", err)
				}
				if _, err := twin.(engine.PricedTwin).PricedTwin(); err != nil {
					t.Fatalf("the twin's own priced twin: %v", err)
				}
				if _, ok := twin.(engine.Planned); !ok {
					t.Fatal("the twin is not Planned")
				}
				if twin.(engine.PrefixCaching).PrefixCaching() != colo.PrefixCaching() {
					t.Fatal("the twin's prefix caching differs from the colocated engine's")
				}
			})
		}
	}
}

// A node with a KV offload tier has a schedule the twin cannot reproduce without the tier, and is refused
// by name.
func TestUnpairedTwinRefusesAnOffloadTier(t *testing.T) {
	node := mustEngine(t, multiBlock(nixlFirst))
	if _, err := node.UnpairedTwin(false); err == nil || !strings.Contains(err.Error(), "offload") {
		t.Fatalf("got %v, want a refusal naming the offload tier", err)
	}
}

// A decode node's handoff moves for n prompt tokens are the transfers a real run of the node reports for a
// request of n tokens, field by field; a prefill node starts none.
func TestHandoffMovesAreTheTransfersARunStarts(t *testing.T) {
	self := plan.Endpoint{}
	for _, n := range []int{1, 15, 16, 17, 80, 100, 300} {
		t.Run(fmt.Sprint(n), func(t *testing.T) {
			node := mustEngine(t, consumer)
			got, err := node.HandoffMoves(n, self, *peer)
			if err != nil {
				t.Fatal(err)
			}
			real := mustEngine(t, consumer)
			r := req("a", n, 3)
			r.RemotePrefill, r.Peer = true, peer
			if err := real.Add(r, 0); err != nil {
				t.Fatal(err)
			}
			_, want, _ := runOne(t, real, 500)
			if len(want) != 1 || len(got) != len(want) {
				t.Fatalf("got %d transfers, a run starts %d", len(got), len(want))
			}
			for i := range got {
				g, w := got[i], want[i]
				if err := g.Validate(); err != nil {
					t.Fatal(err)
				}
				if g.Kind != w.Kind || g.Tokens != w.Tokens || g.Blocks != w.Blocks || g.Tier != w.Tier || g.Move != w.Move {
					t.Errorf("handoff move %+v, a run starts %+v", g, w)
				}
			}
			if got[0].Move.From != *peer || got[0].Move.To != self || got[0].Move.Kind != plan.TransferPeer {
				t.Errorf("move %+v, want a peer move from the peer to self", got[0].Move)
			}
		})
	}
	prefill := mustEngine(t, producer)
	if got, err := prefill.HandoffMoves(80, self, *peer); err != nil || len(got) != 0 {
		t.Fatalf("a prefill node starts none, got %v, %v", got, err)
	}
	both := mustEngine(t, "kv_transfer: {connector: NixlConnector, kv_role: kv_both}\n")
	if _, err := both.HandoffMoves(80, self, *peer); err == nil {
		t.Fatal("a kv_both node cannot say which side it is")
	}
}

// A data-parallel decode group is a node of a pair too: its twin has no connector on any rank and schedules
// as a colocated group does, and its handoff moves are a rank's own.
func TestDataParallelNodeIsAPairNode(t *testing.T) {
	extra := consumer + dpPool(2, 1, 2)
	node, err := build(t, extra)()
	if err != nil {
		t.Fatal(err)
	}
	g := node.(*DPGroup)
	if _, err := g.StubTwin(); err == nil {
		t.Fatal("the group's own twin is refused today")
	}
	twin, err := g.UnpairedTwin(false)
	if err != nil {
		t.Fatal(err)
	}
	colo, err := build(t, dpPool(2, 1, 2))()
	if err != nil {
		t.Fatal(err)
	}
	if got, want := shapes(t, twin), shapes(t, colo); !reflect.DeepEqual(got, want) {
		t.Fatalf("the group twin's schedule differs from a colocated group's")
	}
	if _, err := twin.(engine.StubTwin).StubTwin(); err != nil {
		t.Fatal(err)
	}
	got, err := g.HandoffMoves(90, plan.Endpoint{}, *peer)
	if err != nil {
		t.Fatal(err)
	}
	real, err := build(t, extra)()
	if err != nil {
		t.Fatal(err)
	}
	if err := real.Add(pullOf("a", 90, 3, peer.Node), 0); err != nil {
		t.Fatal(err)
	}
	b, err := real.Schedule(0)
	if err != nil {
		t.Fatal(err)
	}
	if len(b.TransfersStarted) != 1 || len(got) != 1 {
		t.Fatalf("got %v, a run starts %v", got, b.TransfersStarted)
	}
	g0, w := got[0], b.TransfersStarted[0]
	if g0.Kind != w.Kind || g0.Tokens != w.Tokens || g0.Blocks != w.Blocks || g0.Move.Tokens != w.Move.Tokens || g0.Move.From != w.Move.From {
		t.Errorf("group handoff move %+v, a run starts %+v", g0, w)
	}
}
