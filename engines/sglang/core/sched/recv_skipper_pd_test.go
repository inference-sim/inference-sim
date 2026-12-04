// Original to blis-sglang.

package sched

import (
	"fmt"
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/core/disagg"
)

// The recv skipper (--scheduler-recv-interval above 1, scheduler_components/recv_skipper.py@c4af57ff) sits in the
// request receiver every loop calls first (scheduler.py:2384, request_receiver.py:114-116): the normal and the overlap
// loops of a colocated node, and the four loops of the prefill and decode nodes. A decode node whose last batch is a
// decode adds 1 a round, so a request that reaches it during a decode stretch is not seen until the N-th round; a
// prefill node's last batch is an extend (1000) or none, so it polls at once and holds nothing.

// decodeMetaRound is the round the decode node of a pair publishes the destination of request "b", which reaches
// both nodes at round 10 while "a" decodes there.
func decodeMetaRound(t *testing.T, interval int, overlap bool) (metaRound int, queuedOnArrival bool) {
	t.Helper()
	g := newRig(t, nil, func(_ string, c *Config) {
		c.EnableOverlap = overlap
		c.SchedulerRecvInterval = interval
	})
	a, b := arrival("a", 1, 10, 200, 1000), arrival("b", 2, 10, 20, 1001)
	pa := map[int][]Arrival{0: {a}, 10: {b}}
	da := map[int][]Arrival{0: {a}, 10: {b}}
	metaRound = -1
	for round := 0; round < 40 && metaRound < 0; round++ {
		_, dr := g.step(pa[round], da[round])
		if round >= 10 {
			for _, m := range dr.Metadata {
				if m.RID == "b" {
					metaRound = round
				}
			}
			if round == 10 {
				for _, q := range dr.After.PD.PreallocQueue {
					queuedOnArrival = queuedOnArrival || q == "b"
				}
			}
		}
	}
	if metaRound < 0 {
		t.Fatalf("the decode node never published request b's destination (interval %d, overlap %v)", interval, overlap)
	}
	return metaRound, queuedOnArrival
}

func TestRecvIntervalHoldsADecodeNodesArrivalUnderBothLoops(t *testing.T) {
	const n = 4
	for _, overlap := range []bool{false, true} {
		t.Run(fmt.Sprintf("overlap=%v", overlap), func(t *testing.T) {
			now, queuedAtOnce := decodeMetaRound(t, 1, overlap)
			held, queuedEarly := decodeMetaRound(t, n, overlap)
			if !queuedAtOnce {
				t.Errorf("without the skipper request b is not in the preallocation queue in the round it arrives")
			}
			if held <= now || held > now+n-1 {
				t.Errorf("destination published in round %d with interval %d, round %d with interval 1: want a delay of 1 to %d rounds", held, n, now, n-1)
			}
			if queuedEarly {
				t.Errorf("request b was in the decode node's preallocation queue in the round it arrived, before the poll let it in")
			}
		})
	}
}

// A prefill node polls at once whatever the interval: its last batch is an extend, or none.
func TestRecvIntervalHoldsNothingOnAPrefillNode(t *testing.T) {
	for _, overlap := range []bool{false, true} {
		t.Run(fmt.Sprintf("overlap=%v", overlap), func(t *testing.T) {
			round := func(interval int) int {
				g := newRig(t, nil, func(_ string, c *Config) {
					c.EnableOverlap = overlap
					c.SchedulerRecvInterval = interval
				})
				a := arrival("a", 1, 10, 3, 1000)
				g.run(8, g.both(a), g.both(a))
				return forwardAt(g.pr, Extend)[0]
			}
			if got, want := round(30), round(1); got != want {
				t.Errorf("the prefill forward ran in round %d with interval 30 and round %d with interval 1", got, want)
			}
		})
	}
}

// The colocated overlap loop holds an arrival during a decode stretch for the interval, as the plain loop does.
func TestRecvIntervalHoldsAnArrivalUnderTheColocatedOverlapLoop(t *testing.T) {
	modes := func(interval int, overlap bool) []Mode {
		cfg := baseConfig(t)
		cfg.EnableOverlap = overlap
		cfg.MaxTotalNumTokens, cfg.MaxReqLen, cfg.MaxReqInputLen = 8192, 4000, 3900
		cfg.SchedulerRecvInterval = interval
		s, err := build(cfg, 13)
		if err != nil {
			t.Fatal(err)
		}
		var out []Mode
		for i := 0; i < 8; i++ {
			var arr []Arrival
			switch i {
			case 0:
				arr = []Arrival{{RID: "a", Prompt: []int64{1, 2, 3, 4}, MaxNewTokens: 100, IgnoreEOS: true}}
			case 3:
				arr = []Arrival{{RID: "b", Prompt: []int64{5, 6, 7, 8}, MaxNewTokens: 100, IgnoreEOS: true}}
			}
			rec := mustStep(t, s, arr...)
			if len(rec.Forwards) == 0 {
				out = append(out, "-")
				continue
			}
			out = append(out, rec.Forwards[0].Mode)
		}
		return out
	}
	extendAt := func(ms []Mode, after int) int {
		for i := after; i < len(ms); i++ {
			if ms[i] == Extend {
				return i
			}
		}
		return -1
	}
	free, held := modes(1, true), modes(5, true)
	if got, want := extendAt(free, 1), 3; got != want {
		t.Fatalf("without the skipper b extends at step %d, want %d: %v", got, want, free)
	}
	if got := extendAt(held, 1); got <= 3 {
		t.Errorf("with interval 5 under the overlap loop b extends at step %d, want after step 3: %v", got, held)
	}
	if got, want := extendAt(held, 1), extendAt(modes(5, false), 1); got != want {
		t.Errorf("b extends at step %d under the overlap loop and %d under the plain loop with the same interval", got, want)
	}
}

// SGLang's disaggregation loops are busy loops: a decode node with a request waiting for its transfer and no batch
// to run iterates again at once, and each such iteration adds the recv skipper's weight for no batch (1), so a new
// request is received within N iterations, microseconds, not N scheduling rounds. The node does not hold it for the
// interval (recv_skipper.py:50-61 at c4af57ff: handle counts every iteration, with a batch or without).
func TestRecvIntervalDoesNotHoldAnArrivalOnADecodeNodeWithNothingToRun(t *testing.T) {
	for _, overlap := range []bool{false, true} {
		t.Run(fmt.Sprintf("overlap=%v", overlap), func(t *testing.T) {
			metaRound := func(interval int) int {
				// a's transfer takes 30 rounds, so the decode node has a queued request and no batch for all of them.
				g := newRig(t, map[int64]disagg.Delays{1000: {Connect: 1, Dest: 1, Transfer: 30}}, func(_ string, c *Config) {
					c.EnableOverlap = overlap
					c.SchedulerRecvInterval = interval
				})
				a, b := arrival("a", 1, 10, 5, 1000), arrival("b", 2, 10, 5, 1001)
				pa := map[int][]Arrival{0: {a}, 4: {b}}
				da := map[int][]Arrival{0: {a}, 4: {b}}
				for round := 0; round < 12; round++ {
					_, dr := g.step(pa[round], da[round])
					for _, m := range dr.Metadata {
						if m.RID == "b" {
							return round
						}
					}
				}
				t.Fatalf("the decode node never published b's destination (interval %d)", interval)
				return -1
			}
			if got, want := metaRound(50), metaRound(1); got > want+1 {
				t.Errorf("b's destination was published in round %d with interval 50 and round %d with interval 1: a node with nothing to run must not hold it for the interval", got, want)
			}
		})
	}
}
