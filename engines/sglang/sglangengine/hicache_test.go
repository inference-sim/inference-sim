// Original to blis-sglang.

package sglangengine

import (
	"fmt"
	"reflect"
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

// linkKernel prices a copy by direction: link gives the time a copy of bytes takes toward or from
// the tier, so a test can tell the load-back's rate from the backup's.
type linkKernel struct {
	tierKernel
	link func(dir kernel.Direction, bytes int64) time.Duration
}

func (k linkKernel) TierTime(_ string, dir kernel.Direction, bytes int64, _ int) time.Duration {
	return k.link(dir, bytes)
}

// tierHost opens the fake pool with a host tier of hostTokens tokens (none when zero), over ranks
// ranks (one when zero), and with the link's prices when link is set.
type tierHost struct {
	fakeHost
	hostTokens int
	ranks      int
	link       func(dir kernel.Direction, bytes int64) time.Duration
}

func (h tierHost) Open(s engine.Spec) (Pool, error) {
	p, err := h.fakeHost.Open(s)
	p.Kernel = tierKernel{fakeKernel: h.k}
	if h.link != nil {
		p.Kernel = linkKernel{tierKernel: tierKernel{fakeKernel: h.k}, link: h.link}
	}
	if h.hostTokens > 0 {
		p.HostTier = &HostTier{Device: "cpu_dram", Bytes: int64(h.hostTokens) * cellBytes, Ranks: max(h.ranks, 1)}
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
	// hostUsed and hostSize are the host pool's slots in use after each request, and its slots.
	hostUsed []int
	hostSize int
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
	return runSequenceOn(t, tierHost{fakeHost: newHost(), hostTokens: hostTokens}, prompts, gap)
}

// runSequenceOn is runSequence over a host the test built.
func runSequenceOn(t *testing.T, h tierHost, prompts [][]int32, gap engine.Duration) hicacheRun {
	t.Helper()
	hostTokens := h.hostTokens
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
		if used, size, ok := e.(*sglang.Engine).HostUse(); ok {
			run.hostUsed, run.hostSize = append(run.hostUsed, used), size
		}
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

// The host pool is the tier's bytes over the ranks that share them, in tokens of a rank's KV: with
// one rank it holds what the bytes hold, with two it holds half of that.
func TestTheHostPoolIsTheTierBytesOverTheRanks(t *testing.T) {
	seq := [][]int32{promptOf(0, promptLen)}
	for _, tc := range []struct{ tokens, ranks, want int }{{4000, 1, 4000}, {4000, 2, 2000}, {4000, 4, 1000}} {
		run := runSequenceOn(t, tierHost{fakeHost: newHost(), hostTokens: tc.tokens, ranks: tc.ranks}, seq, 100_000)
		if run.hostSize != tc.want {
			t.Errorf("a tier of %d tokens over %d ranks gave a host pool of %d tokens, want %d", tc.tokens, tc.ranks, run.hostSize, tc.want)
		}
	}
}

// A bounded host pool never holds more than its size (property): over a workload that cycles many
// prefixes through a host far smaller than their total, the slots in use stay within the pool, and
// the pool does fill, so the bound is reached.
func TestABoundedHostPoolNeverExceedsItsSize(t *testing.T) {
	var seq [][]int32
	for round := 0; round < 4; round++ {
		for n := 0; n < 7; n++ {
			seq = append(seq, promptOf(n, promptLen))
		}
	}
	const host = 1200
	run := runSequence(t, host, seq, 100_000)
	peak := 0
	for i, used := range run.hostUsed {
		if used < 0 || used > run.hostSize {
			t.Fatalf("after request %d the host pool holds %d of %d slots", i, used, run.hostSize)
		}
		peak = max(peak, used)
	}
	if peak < run.hostSize/2 {
		t.Errorf("the host pool peaked at %d of %d slots: the workload does not press the bound", peak, run.hostSize)
	}
}

// A load-back is priced at the host-to-device rate, for the bytes it moves (a slow link from the
// tier makes the request that loads back take at least that long, and no longer than that plus
// what the same request takes over a fast link). Backups are priced the other way and do not
// delay it.
func TestALoadBackIsPricedAtTheHostToDeviceRateForTheBytesItMoves(t *testing.T) {
	seq := [][]int32{promptOf(0, promptLen), promptOf(1, promptLen), promptOf(2, promptLen), promptOf(0, promptLen)}
	const gap = 100_000
	fast := runSequence(t, 10_000, seq, gap)
	if fast.cached[3] < promptLen-1 {
		t.Fatalf("no load-back happened (cached %d)", fast.cached[3])
	}
	const slowdown = 100
	slowLoad := tierHost{fakeHost: newHost(), hostTokens: 10_000, link: func(dir kernel.Direction, bytes int64) time.Duration {
		if dir == kernel.DirectionFromTier {
			return time.Duration(bytes/1000*slowdown) * time.Nanosecond
		}
		return time.Duration(bytes/1000) * time.Nanosecond
	}}
	slow := runSequenceOn(t, slowLoad, seq, gap)
	if slow.cached[3] != fast.cached[3] {
		t.Fatalf("a slow link from the tier changed what the tier served: %d cached, want %d", slow.cached[3], fast.cached[3])
	}
	loadUs := engine.Duration(int64(slow.cached[3]) * cellBytes / 1000 * slowdown / 1000)
	if got := slow.latency[3]; got < loadUs {
		t.Errorf("the request that loaded %d tokens back took %d us over a link that needs %d us for them", slow.cached[3], got, loadUs)
	}
	if got := slow.latency[3]; got > loadUs+fast.latency[3] {
		t.Errorf("the request took %d us, more than the load's %d us plus the %d us it takes over a fast link", got, loadUs, fast.latency[3])
	}
	// The same slow rate toward the tier leaves the load-back at the fast rate.
	slowBackup := tierHost{fakeHost: newHost(), hostTokens: 10_000, link: func(dir kernel.Direction, bytes int64) time.Duration {
		if dir == kernel.DirectionToTier {
			return time.Duration(bytes/1000*slowdown) * time.Nanosecond
		}
		return time.Duration(bytes/1000) * time.Nanosecond
	}}
	wb := runSequenceOn(t, slowBackup, seq, 10_000_000)
	if wb.cached[3] < promptLen-1 {
		t.Fatalf("with the backups given time, no load-back happened (cached %d)", wb.cached[3])
	}
	if got := wb.latency[3]; got > loadUs/2 {
		t.Errorf("a slow backup link slowed the load-back: %d us, the slow load-back is %d us", got, loadUs)
	}
}

// A host hit never costs more than a miss, over a link that copies a prefix faster than the engine
// computes it (property; SGLang loads back whatever the host holds, so over a slower link a hit can
// cost more): the request the host tier serves finishes no later than the same request computed
// again without a tier.
func TestAHostHitNeverCostsMoreThanAMiss(t *testing.T) {
	a, b, c := promptOf(0, promptLen), promptOf(1, promptLen), promptOf(2, promptLen)
	seq := [][]int32{a, b, c, a}
	miss := runSequence(t, 0, seq, 100_000)
	fastLink := tierHost{fakeHost: newHost(), hostTokens: 10_000, link: func(_ kernel.Direction, bytes int64) time.Duration {
		return time.Duration(bytes/10_000) * time.Nanosecond
	}}
	hit := runSequenceOn(t, fastLink, seq, 100_000)
	if hit.cached[3] < promptLen-1 || miss.cached[3] != 0 {
		t.Fatalf("setup: the hit run cached %d, the miss run %d", hit.cached[3], miss.cached[3])
	}
	if hit.latency[3] > miss.latency[3] {
		t.Errorf("a host hit took %d us, more than the %d us of computing the prompt again", hit.latency[3], miss.latency[3])
	}
}

// A host tier changes nothing while no prefix is reused (metamorphic): over prompts that share no
// prefix, a run with the tier and a run without it start the same passes, take the same time and
// serve the same tokens, to the microsecond.
func TestAHostTierChangesNothingWhileNoPrefixIsReused(t *testing.T) {
	var seq [][]int32
	for n := 0; n < 6; n++ {
		seq = append(seq, promptOf(n, promptLen))
	}
	without := runSequence(t, 0, seq, 100_000)
	with := runSequence(t, 10_000, seq, 100_000)
	if !reflect.DeepEqual(without.latency, with.latency) || without.end != with.end || !reflect.DeepEqual(without.cached, with.cached) {
		t.Errorf("with a tier: latency %v end %d cached %v; without: latency %v end %d cached %v",
			with.latency, with.end, with.cached, without.latency, without.end, without.cached)
	}
	if with.tokens["host_hit"] != 0 || with.tokens["input"] != without.tokens["input"] {
		t.Errorf("with a tier: %v; without: %v", with.tokens, without.tokens)
	}
}
