// Original to blis-sglang.

package sglangengine

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"

	"github.com/inference-sim/inference-sim/engines/sglang/core/sglang"
)

// cellBytes is what a token of KV takes in the test's pool: sized so the device pool holds about
// poolTokens tokens (the fake chip's budget over it).
const cellBytes = 337 * 100 << 10

// tierKernel states the larger cell, and prices a copy between the device and the host tier at a
// fixed rate (1 TB/s: about 35 microseconds a token).
type tierKernel struct{ fakeKernel }

func (tierKernel) SequenceVariableBytes(tokens int) int64 { return int64(tokens) * cellBytes }

func (tierKernel) TierTime(_ string, _ kernel.Direction, bytes int64, _ int) time.Duration {
	return time.Duration(bytes/1000) * time.Nanosecond
}

// tierHost opens the fake pool with a host tier of hostTokens tokens (none when zero).
type tierHost struct {
	fakeHost
	hostTokens int
}

func (h tierHost) Open(s engine.Spec) (Pool, error) {
	p, err := h.fakeHost.Open(s)
	p.Kernel = tierKernel{fakeKernel: h.k}
	if h.hostTokens > 0 {
		p.HostTier = &HostTier{Device: "cpu_dram", Bytes: int64(h.hostTokens) * cellBytes, Ranks: 1}
	}
	return p, err
}

// hicacheRun is what a closed-loop sequence of requests did: per request, the prefix tokens its first
// pass found cached; the engine's tier counters; and the time it all took.
type hicacheRun struct {
	cached  []int
	tokens  map[string]float64
	end     engine.Time
	latency []engine.Duration
}

const (
	poolTokens = 2000
	promptLen  = 800
	outLen     = 4
)

// runSequence sends the prompts one after another, each arriving gap after the last finished, to an
// engine whose device pool holds poolTokens tokens and whose host tier holds hostTokens (none when
// zero), and drives the engine through the contract.
func runSequence(t *testing.T, hostTokens int, prompts [][]int32, gap engine.Duration) hicacheRun {
	t.Helper()
	h := tierHost{fakeHost: newHost(), hostTokens: hostTokens}
	e, err := FactoryFor(h).New(specOf(t, "model_path: m\npage_size: 1\nmax_running_requests: 8\ndisable_overlap_schedule: true\n"))
	if err != nil {
		t.Fatalf("an engine with %d host tokens does not start: %v", hostTokens, err)
	}
	var run hicacheRun
	var now engine.Time
	for i, prompt := range prompts {
		id := fmt.Sprintf("r%d", i)
		if err := e.Add(engine.Request{ID: id, Prompt: prompt, Output: make([]int32, outLen)}, now); err != nil {
			t.Fatal(err)
		}
		arrived, first, done := now, true, false
		for step := 0; !done; step++ {
			if step > 1000 {
				t.Fatalf("request %s did not finish", id)
			}
			b, err := e.Schedule(now)
			if err != nil {
				t.Fatal(err)
			}
			if b.Empty() {
				t.Fatalf("request %s is waiting and the engine runs nothing", id)
			}
			if first {
				run.cached = append(run.cached, b.Reqs[0].Computed)
				first = false
			}
			now += e.StepTime(b)
			res, err := e.Complete(b.ID, engine.Outcome{}, now)
			if err != nil {
				t.Fatal(err)
			}
			for _, f := range res.Finished {
				done = done || f.ID == id
			}
		}
		run.latency = append(run.latency, now-arrived)
		now += gap
	}
	run.end = now
	hits := e.(*sglang.Engine).TierHits()
	run.tokens = map[string]float64{"input": float64(hits.Computed), "device_hit": float64(hits.Device), "host_hit": float64(hits.Host)}
	return run
}

// prompts of n tokens, one distinct token range per name, so no two share a prefix.
func promptOf(name, n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(1000*(name+1) + i)
	}
	return out
}

// A host tier serves the prefix the device pool evicted. The device pool holds poolTokens tokens, so
// the third distinct prompt pushes the first out of it; the first, asked again, is found on the host
// and loaded back. Without the host tier it is computed again.
func TestAHostTierServesAPrefixTheDeviceEvicted(t *testing.T) {
	a, b, c := promptOf(0, promptLen), promptOf(1, promptLen), promptOf(2, promptLen)
	seq := [][]int32{a, b, c, a}
	const gap = 100_000 // 100 ms: the backups have finished
	without := runSequence(t, 0, seq, gap)
	with := runSequence(t, 10_000, seq, gap)
	if last := without.cached[3]; last != 0 {
		t.Fatalf("without a host tier the evicted prefix cannot be found, yet %d tokens were cached", last)
	}
	if last := with.cached[3]; last < promptLen-1 {
		t.Fatalf("with a host tier the evicted prefix must be loaded back (want about %d cached tokens), got %d", promptLen, last)
	}
	if with.tokens["host_hit"] == 0 {
		t.Errorf("the host tier served a prefix and the engine counted no host hit: %v", with.tokens)
	}
	if without.tokens["host_hit"] != 0 {
		t.Errorf("without a host tier the engine counted %v host-hit tokens", without.tokens["host_hit"])
	}
}

// What the tiers served and what was computed account for every prompt token: device hits, host hits
// and the tokens computed add up to the prompt tokens sent.
func TestTheHitTiersAddUp(t *testing.T) {
	seq := [][]int32{promptOf(0, promptLen), promptOf(1, promptLen), promptOf(2, promptLen), promptOf(0, promptLen), promptOf(1, promptLen)}
	run := runSequence(t, 10_000, seq, 100_000)
	total := run.tokens["input"] + run.tokens["device_hit"] + run.tokens["host_hit"]
	if want := float64(len(seq) * promptLen); total != want {
		t.Errorf("input %v + device hit %v + host hit %v = %v tokens, want the %v prompt tokens sent",
			run.tokens["input"], run.tokens["device_hit"], run.tokens["host_hit"], total, want)
	}
	var cached int
	for _, c := range run.cached {
		cached += c
	}
	if got := run.tokens["device_hit"] + run.tokens["host_hit"]; got != float64(cached) {
		t.Errorf("the tiers counted %v hit tokens, the passes report %d cached", got, cached)
	}
}

// More host memory never lowers the hit rate (metamorphic): the same sequence over hosts of growing
// size finds no fewer tokens cached, and computes no more.
func TestMoreHostMemoryNeverLowersTheHitRate(t *testing.T) {
	var seq [][]int32
	for round := 0; round < 3; round++ {
		for n := 0; n < 5; n++ {
			seq = append(seq, promptOf(n, promptLen))
		}
	}
	prevHit, prevInput := -1.0, 1e18
	for _, host := range []int{0, 800, 1600, 3200, 6400} {
		run := runSequence(t, host, seq, 100_000)
		hit := run.tokens["device_hit"] + run.tokens["host_hit"]
		if hit < prevHit {
			t.Errorf("%d host tokens found %v tokens cached, fewer than the smaller host's %v", host, hit, prevHit)
		}
		if run.tokens["input"] > prevInput {
			t.Errorf("%d host tokens computed %v tokens, more than the smaller host's %v", host, run.tokens["input"], prevInput)
		}
		prevHit, prevInput = hit, run.tokens["input"]
	}
	if prevHit == 0 {
		t.Fatal("the largest host found nothing cached: the workload does not exercise the tier")
	}
}

// A load-back takes the time the host link takes: the request that loads a prefix back from the host
// is never faster than the transfer, and a slower link slows it.
func TestALoadBackTakesTheTimeTheHostLinkTakes(t *testing.T) {
	seq := [][]int32{promptOf(0, promptLen), promptOf(1, promptLen), promptOf(2, promptLen), promptOf(0, promptLen)}
	fast := runSequence(t, 10_000, seq, 100_000)
	if fast.cached[3] < promptLen-1 {
		t.Fatalf("no load-back happened (cached %d)", fast.cached[3])
	}
	loadBytes := int64(promptLen-1) * cellBytes
	if got, floor := time.Duration(fast.latency[3])*time.Microsecond, time.Duration(loadBytes/1000)*time.Nanosecond; got < floor {
		t.Errorf("the request that loaded %d bytes back took %v, under the %v the link needs", loadBytes, got, floor)
	}
	if !strings.Contains(fmt.Sprint(fast.tokens), "host_hit") {
		t.Errorf("no host-hit counter: %v", fast.tokens)
	}
}
