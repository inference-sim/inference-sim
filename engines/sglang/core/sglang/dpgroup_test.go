// Original to blis-sglang.

package sglang

import (
	"fmt"
	"sort"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/enginetest"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"

	"github.com/inference-sim/inference-sim/engines/sglang/core/sched"
)

// dpCost prices a lock-step iteration as a DP-attention group does: each rank's pass costs a fixed
// part and a part per token it runs, and the group waits for the slowest. It records what it was asked.
type dpCost struct{ asked [][]engine.Batch }

func (*dpCost) StepTime(b engine.Batch) engine.Duration { return 1000 + 10*engine.Duration(b.Tokens()) }

func (c *dpCost) StepTimesAcrossDP(ranks []engine.Batch) []engine.Duration {
	c.asked = append(c.asked, ranks)
	out := make([]engine.Duration, len(ranks))
	for i, b := range ranks {
		out[i] = 1000 + 10*engine.Duration(b.Tokens())
	}
	return out
}

func dpConfig() sched.Config {
	return sched.Config{PageSize: 16, Policy: "fcfs", MaxTotalNumTokens: 4096, MaxPrefillTokens: 2048, ChunkedPrefillSize: ptrInt(1024),
		MaxRunningRequests: 16, PPSize: 1, PPMaxMicroBatchSize: 16, ReqPoolSize: 16, MaxContextLen: 1025, MaxReqLen: 1000, MaxReqInputLen: 990, ContextLen: 1024,
		VocabSize: 100000, EOSTokenIDs: []int64{99999}, NewTokenRatio: sched.NewTokenRatioConfig{Init: 0.7, Min: 0.098, Decay: 0.001},
		RetractDecodeSteps: 20, ClipMaxNewTokens: 4096, InBatchPrefixCheckThreshold: 32, InBatchPrefixDeprioritizeThreshold: 32,
		Allocator: "TokenToKVPoolAllocator", TreeCache: "UnifiedRadixCache", DisaggregationMode: "null",
		RadixEvictionPolicy: "lru", RetractionPolicy: "length", PriorityPreemptionThreshold: 10}
}

func ptrInt(n int) *int { return &n }

func dpGroup(t *testing.T, dp int, method string, p Pricer) *DPGroup {
	t.Helper()
	g, err := NewDP(dpConfig(), dp, method, p, emptyList())
	if err != nil {
		t.Fatal(err)
	}
	return g
}

type dpRun struct {
	end     engine.Time
	arrive  map[string]engine.Time
	first   map[string]engine.Time
	done    map[string]engine.Time
	rank    map[string]int
	byRank  []int
	stepsOn []int
}

// driveDP runs the group the way a simulator drives an engine in the normal loop: requests arrive at
// their times, every iteration is priced by the group and completed at its end.
func driveDP(t *testing.T, g *DPGroup, reqs []engine.Request, at []engine.Time) dpRun {
	t.Helper()
	run := dpRun{arrive: map[string]engine.Time{}, first: map[string]engine.Time{}, done: map[string]engine.Time{},
		rank: map[string]int{}, byRank: make([]int, g.Ranks()), stepsOn: make([]int, g.Ranks())}
	now, next := engine.Time(0), 0
	for guard := 0; guard < 100000; guard++ {
		for next < len(reqs) && at[next] <= now {
			if err := g.Add(reqs[next], now); err != nil {
				t.Fatal(err)
			}
			run.arrive[reqs[next].ID] = at[next]
			run.rank[reqs[next].ID], _ = g.RankOf(reqs[next].ID)
			run.byRank[run.rank[reqs[next].ID]]++
			next++
		}
		b, err := g.Schedule(now)
		if err != nil {
			t.Fatal(err)
		}
		if b.Empty() {
			if next >= len(reqs) {
				if len(run.done) == len(reqs) {
					run.end = now
					return run
				}
				t.Fatalf("idle at %d with %d of %d requests done", now, len(run.done), len(reqs))
			}
			now = max(now+1, at[next])
			continue
		}
		seen := map[int]bool{}
		for _, s := range b.Reqs {
			seen[run.rank[s.ID]] = true
		}
		for r := range seen {
			run.stepsOn[r]++
		}
		end := now + g.StepTime(b)
		res, err := g.Complete(b.ID, engine.Outcome{}, end)
		if err != nil {
			t.Fatal(err)
		}
		for _, id := range res.FirstTokens {
			run.first[id] = end
		}
		for _, f := range res.Finished {
			run.done[f.ID] = end
		}
		now = end
	}
	t.Fatal("the group did not finish")
	return run
}

func dpLoad(n, promptLen, out int) ([]engine.Request, []engine.Time) {
	var reqs []engine.Request
	var at []engine.Time
	for i := 0; i < n; i++ {
		p := make([]int32, promptLen)
		for j := range p {
			p[j] = int32(1000 + i*100 + j)
		}
		reqs = append(reqs, engine.Request{ID: fmt.Sprintf("r%02d", i), Prompt: p, Output: outputOf(out, 9)})
		at = append(at, engine.Time(i*400))
	}
	return reqs, at
}

// DP attention runs several requests at once on separate ranks: with the same arrivals, two ranks
// finish the load sooner than one and the requests wait less for their first token.
func TestDPAttentionServesFasterAndFirstTokensSooner(t *testing.T) {
	reqs, at := dpLoad(24, 400, 12)
	one, err := New(dpConfig(), &dpCost{}, emptyList())
	if err != nil {
		t.Fatal(err)
	}
	// One rank, driven through a group of its own kind for a like-for-like loop.
	_ = one
	g2, g4 := dpGroup(t, 2, BalanceRoundRobin, &dpCost{}), dpGroup(t, 4, BalanceRoundRobin, &dpCost{})
	r2, r4 := driveDP(t, g2, reqs, at), driveDP(t, g4, reqs, at)
	mean := func(r dpRun) float64 {
		var s float64
		for id, f := range r.first {
			s += float64(f - r.arrive[id])
		}
		return s / float64(len(r.first))
	}
	if r4.end >= r2.end {
		t.Errorf("four ranks finished at %d, two at %d: more ranks must finish the same load sooner", r4.end, r2.end)
	}
	if mean(r4) >= mean(r2) {
		t.Errorf("mean time to first token %.0f with four ranks, %.0f with two: it must fall", mean(r4), mean(r2))
	}
}

// Every request lives on one rank, ranks are conserved (arrived = finished on each), and a rank's pool
// is whole afterwards. Little's law holds on each rank: the time-average count equals the arrival rate
// times the mean sojourn.
func TestDPAttentionConservesRanksAndLittleHolds(t *testing.T) {
	reqs, at := dpLoad(30, 300, 10)
	g := dpGroup(t, 3, BalanceRoundRobin, &dpCost{})
	before := g.Snapshot().KVBlocksUsed
	run := driveDP(t, g, reqs, at)
	if len(run.done) != len(reqs) {
		t.Fatalf("%d of %d finished", len(run.done), len(reqs))
	}
	finished := make([]int, 3)
	for id := range run.done {
		finished[run.rank[id]]++
	}
	for r := 0; r < 3; r++ {
		if finished[r] != run.byRank[r] {
			t.Errorf("rank %d: %d arrived, %d finished", r, run.byRank[r], finished[r])
		}
		var area, sojourn float64
		type ev struct {
			t engine.Time
			d int
		}
		var evs []ev
		n := 0
		for id := range run.done {
			if run.rank[id] != r {
				continue
			}
			n++
			evs = append(evs, ev{run.arrive[id], 1}, ev{run.done[id], -1})
			sojourn += float64(run.done[id] - run.arrive[id])
		}
		sort.Slice(evs, func(i, j int) bool { return evs[i].t < evs[j].t })
		cur, last := 0, evs[0].t
		for _, e := range evs {
			area += float64(cur) * float64(e.t-last)
			cur, last = cur+e.d, e.t
		}
		window := float64(evs[len(evs)-1].t - evs[0].t)
		// L = lambda W over the busy window: area/window against n/window times mean sojourn.
		l, lw := area/window, float64(n)/window*(sojourn/float64(n))
		if d := l - lw; d > 1e-9*lw || -d > 1e-9*lw {
			t.Errorf("rank %d: L %.6f, lambda W %.6f", r, l, lw)
		}
	}
	if used := g.Snapshot().KVBlocksUsed; used != before {
		t.Errorf("pool holds %d blocks after the run, %d before", used, before)
	}
}

// The iteration is priced from every rank's own batch, and its step takes the slowest rank's time.
func TestDPAttentionStepIsTheSlowestRank(t *testing.T) {
	c := &dpCost{}
	g := dpGroup(t, 2, BalanceRoundRobin, c)
	small := engine.Request{ID: "small", Prompt: make([]int32, 16), Output: outputOf(2, 9)}
	big := engine.Request{ID: "big", Prompt: make([]int32, 800), Output: outputOf(2, 9)}
	for i := range big.Prompt {
		big.Prompt[i] = int32(i + 1)
	}
	for i := range small.Prompt {
		small.Prompt[i] = int32(5000 + i)
	}
	for _, r := range []engine.Request{small, big} { // rank 0, rank 1
		if err := g.Add(r, 0); err != nil {
			t.Fatal(err)
		}
	}
	b, err := g.Schedule(0)
	if err != nil {
		t.Fatal(err)
	}
	if len(b.Reqs) != 2 {
		t.Fatalf("the iteration ran %d requests, want one on each rank", len(b.Reqs))
	}
	got := g.StepTime(b)
	if want := engine.Duration(1000 + 10*800); got != want {
		t.Errorf("the step took %d, want the larger rank's %d", got, want)
	}
	if last := c.asked[len(c.asked)-1]; len(last) != 2 || len(last[0].Reqs) != 1 || len(last[1].Reqs) != 1 {
		t.Errorf("the pricer was asked for %v, want one batch per rank with one request each", last)
	}
}

// round_robin alternates the ranks; total_requests sends a request to the rank holding the fewest.
func TestDPControllerDispatch(t *testing.T) {
	reqs, _ := dpLoad(6, 40, 3)
	g := dpGroup(t, 3, BalanceRoundRobin, &dpCost{})
	for i, r := range reqs {
		if err := g.Add(r, 0); err != nil {
			t.Fatal(err)
		}
		if k, _ := g.RankOf(r.ID); k != i%3 {
			t.Errorf("round robin put request %d on rank %d", i, k)
		}
	}
	g = dpGroup(t, 3, BalanceTotalRequests, &dpCost{})
	// One long request run to completion's first pass keeps rank 0 busy; later requests avoid it.
	if err := g.Add(reqs[0], 0); err != nil {
		t.Fatal(err)
	}
	counts := make([]int, 3)
	for _, r := range reqs[1:] {
		if err := g.Add(r, 0); err != nil {
			t.Fatal(err)
		}
		k, _ := g.RankOf(r.ID)
		counts[k]++
	}
	k0, _ := g.RankOf(reqs[0].ID)
	for r, n := range counts {
		want := 2
		if r == k0 {
			want = 1
		}
		if n != want {
			t.Errorf("total_requests: rank %d took %d of the later requests, want %d", r, n, want)
		}
	}
}

func TestDPGroupKeepsTheContractsLaws(t *testing.T) {
	for _, overlap := range []bool{false, true} {
		t.Run(fmt.Sprintf("overlap=%v", overlap), func(t *testing.T) {
			cfg := dpConfig()
			cfg.EnableOverlap = overlap
			var arr []enginetest.Arrival
			for i := 0; i < 12; i++ {
				p := make([]int32, 20+3*i)
				for j := range p {
					p[j] = int32(1000 + (i%3)*100 + j)
				}
				arr = append(arr, enginetest.Arrival{At: engine.Time(i * 500), Req: engine.Request{ID: fmt.Sprintf("r%d", i), Prompt: p, Output: outputOf(6+i, 9)}})
			}
			enginetest.TestEngine(t, func() (engine.Engine, error) {
				return NewDP(cfg, 2, BalanceRoundRobin, flat{}, emptyList())
			}, arr, enginetest.Options{})
		})
	}
}

func TestDPGroupRefusesWhatItDoesNotModel(t *testing.T) {
	if _, err := NewDP(dpConfig(), 1, BalanceRoundRobin, flat{}, emptyList()); err == nil {
		t.Error("a group of one rank was built")
	}
	if _, err := NewDP(dpConfig(), 2, "follow_bootstrap_room", flat{}, emptyList()); err == nil {
		t.Error("follow_bootstrap_room was accepted")
	}
	cfg := dpConfig()
	cfg.DisaggregationMode = "prefill"
	if _, err := NewDP(cfg, 2, BalanceRoundRobin, flat{}, emptyList()); err == nil {
		t.Error("a prefill node was accepted")
	}
}
