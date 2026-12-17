package cluster

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"math"
	"sort"
	"testing"

	cengine "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"

	sim "github.com/inference-sim/inference-sim/sim"
)

// A handoff whose decode instance has no free KV waits in the decode engine's queue, as vLLM's
// waiting queue does, rather than being dropped: with 3 decode blocks and four 2-block prompts,
// every request completes, none is dropped, some handoff starts after its prefill finished, and
// the waiters' pulls start in the order their prefills finished (FCFS).
func TestPDDecodeKVWait_FullDecodeKVWaitsRatherThanDrops(t *testing.T) {
	config := newTestDisaggDeploymentConfig(3, 2, 1)
	editEngine(&config, func(c *simConfig) { c.KVCacheConfig = cengine.NewKVCacheConfig(3, 16, 0, 0, 0, 0) })
	config.PDPrefillKVHold = true
	cs := runHold(t, config, newShortRequests(4)...)
	if cs.droppedAtDecodeKV != 0 {
		t.Fatalf("%d handoffs dropped; a prompt the decode KV can hold must wait", cs.droppedAtDecodeKV)
	}
	if l := newClusterLedger(cs); l.accounted() != 4 || cs.AggregatedMetrics().CompletedRequests != 4 {
		t.Fatalf("want all 4 completed; ledger %s", l)
	}
	if cs.PrefillKVHeld() != 0 || cs.transfersInitiated != cs.transfersCompleted {
		t.Fatalf("after the run: %d held, initiated %d completed %d",
			cs.PrefillKVHeld(), cs.transfersInitiated, cs.transfersCompleted)
	}
	ps := cs.ParentRequests()
	sort.Slice(ps, func(i, j int) bool {
		if ps[i].PrefillCompleteTime != ps[j].PrefillCompleteTime {
			return ps[i].PrefillCompleteTime < ps[j].PrefillCompleteTime
		}
		return ps[i].ID < ps[j].ID
	})
	waited := false
	for i, p := range ps {
		waited = waited || p.TransferStartTime > p.PrefillCompleteTime
		if i > 0 && p.TransferStartTime < ps[i-1].TransferStartTime {
			t.Errorf("%s's pull started at %d, before %s's at %d though its prefill finished later (FCFS)",
				p.ID, p.TransferStartTime, ps[i-1].ID, ps[i-1].TransferStartTime)
		}
	}
	if !waited {
		t.Fatal("fixture: no handoff waited for decode KV")
	}
}

// A decode instance that is unroutable when the prefill finishes never received the request,
// so it sends no abort notice and no heartbeat: the prefill side frees its KV only when the
// lease that began at prefill completion runs out (nixl/base_worker.py:2629-2658@3b3ffc97).
func TestPDDecodeKVWait_DecodeThatNeverHadTheRequestLeavesTheLease(t *testing.T) {
	const lease = 3_000_000
	run := func(horizon int64) *ClusterSimulator {
		cfg := holdConfig(true, 1000)
		cfg.PDKVLeaseUs = lease
		cfg.Horizon = horizon
		cs := newTestCluster(cfg, NewSliceRequestSource([]*sim.Request{holdTestRequest("r", 1, 0, 160, 4)}), nil)
		cs.scheduleTestEvent(&pdVanishAt{time: 1, inst: cs.Instances()[1].ID()})
		mustRun(t, cs)
		return cs
	}
	full := run(math.MaxInt64)
	p := full.ParentRequests()[0]
	if p.DecodeSubReq != nil || p.TransferStartTime == 0 || p.TransferCompleteTime != 0 {
		t.Fatalf("fixture: the handoff must be dropped at transfer start")
	}
	expiry := p.PrefillCompleteTime + lease
	if before := run(expiry - 1); usedBlocks(before.Instances()[0]) != 10 {
		t.Errorf("before the lease runs out the prefill KV must stay held: %d blocks used", usedBlocks(before.Instances()[0]))
	}
	if after := run(expiry); usedBlocks(after.Instances()[0]) != 0 || after.PrefillKVHeld() != 0 {
		t.Errorf("at prefill end + lease the prefill KV must be freed: %d blocks used", usedBlocks(after.Instances()[0]))
	}
}

// A waiter whose decode instance vanishes (terminates) while it waits is dropped; the decode
// engine had the request and heartbeated, so its prefill KV is freed at lease expiry, and every
// request is still accounted for (INV-1, INV-PD-3). A decode pod that drains instead keeps its
// waiters and serves them (#2826 H3a, TestPDDrain_UnderLoad).
func TestPDDecodeKVWait_VanishedDecodeDropsItsWaiters(t *testing.T) {
	config := holdConfig(true, 1000)
	// 40 decode blocks: "long" reserves 10 and grows to 35 over its 400-token decode, so the
	// waiter's 31-block prompt never fits beside it.
	blocks := int64(40)
	editDecode(&config, func(c *simConfig) { c.TotalKVBlocks = blocks })
	long := holdTestRequest("long", 1, 0, 160, 400)
	waiter := holdTestRequest("waiter", 2, 1000, 496, 4)
	run := func(horizon int64) *ClusterSimulator {
		cfg := config
		cfg.Horizon = horizon
		cs := newTestCluster(cfg, NewSliceRequestSource([]*sim.Request{long, waiter}), nil)
		cs.scheduleTestEvent(&pdVanishAt{time: 300_000, inst: cs.Instances()[1].ID()})
		mustRun(t, cs)
		return cs
	}
	cs := run(math.MaxInt64)
	ps := parentsByID(cs)
	if w := ps["waiter"]; w.DecodeSubReq != nil || cs.droppedAtDecodeKV != 1 || w.PrefillCompleteTime >= 300_000 {
		t.Fatalf("fixture: the waiter must finish prefill before the decode vanishes and be dropped while waiting (dropped %d)", cs.droppedAtDecodeKV)
	}
	// Dropped while it still waited, never admitted: no pull ran, so the drop is at the tick the
	// vanished engine next looked at its waiters, with no transfer between start and end. One
	// that admitted it anyway would start a pull and drop it only on landing.
	if w := ps["waiter"]; w.TransferStartTime != w.CompletionTime || w.TransferCompleteTime != 0 {
		t.Errorf("the waiter was dropped at %d after a pull from %d to %d; a vanished decode instance must drop its waiters without admitting them",
			w.CompletionTime, w.TransferStartTime, w.TransferCompleteTime)
	}
	// The decode engine had the request, so the lease, renewed until the drop, holds the
	// waiter's prefill KV past it: still held one tick after the drop.
	if after := run(ps["waiter"].CompletionTime + 1); usedBlocks(after.Instances()[0]) != 31 {
		t.Errorf("one tick after the waiter was dropped its 31 prefill blocks must still be held (lease), used %d",
			usedBlocks(after.Instances()[0]))
	}
	if l := newClusterLedger(cs); l.accounted() != 2 {
		t.Fatalf("INV-1: accounted %d of 2 [%s]", l.accounted(), l)
	}
	if cs.transfersInitiated != cs.transfersCompleted || cs.PrefillKVHeld() != 0 {
		t.Fatalf("initiated %d completed %d, held %d", cs.transfersInitiated, cs.transfersCompleted,
			cs.PrefillKVHeld())
	}
}

// The decode engine's queue is FCFS with head-of-line blocking, as vLLM's waiting queue stops at
// the first request it cannot allocate: a small handoff that would fit does not start ahead of
// an earlier, larger one that does not.
func TestPDDecodeKVWait_HeadOfLineBlocks(t *testing.T) {
	config := holdConfig(false, 1000)
	blocks := int64(40)
	editDecode(&config, func(c *simConfig) { c.TotalKVBlocks = blocks })
	long := holdTestRequest("long", 1, 0, 160, 400)      // 10 blocks, grows to 35
	big := holdTestRequest("big", 2, 1000, 496, 4)       // 31 blocks: waits for long
	small := holdTestRequest("small", 3, 200_000, 32, 4) // 2 blocks: would fit beside long
	ps := parentsByID(runHold(t, config, long, big, small))
	if ps["small"].PrefillCompleteTime >= ps["big"].TransferStartTime {
		t.Fatalf("fixture: small must finish prefill while big still waits")
	}
	if ps["small"].TransferStartTime < ps["big"].TransferStartTime {
		t.Errorf("small's pull started at %d, ahead of the earlier waiter big's at %d (FCFS head-of-line)",
			ps["small"].TransferStartTime, ps["big"].TransferStartTime)
	}
}

// The cluster starts exactly the handoffs the decode engine admits, and moves the KV the engine
// says each pull must move (cengine.EngineCore.AdmitRemoteKV). While long's decode holds the decode
// pool, a and b queue behind it; when long finishes, both fit at once, so the engine admits
// both at that one schedule and both pulls start at the same tick, each priced for its whole
// prompt. A cluster that started fewer than the engine admitted would leave b for a later
// schedule; a dropped pulled count would price a shorter pull.
func TestPDDecodeKVWait_StartsEveryHandoffTheEngineAdmits(t *testing.T) {
	skipRetiredEngine(t, "decode-pool admission order differs")
	config := holdConfig(false, 1000)
	setPDPrice(&config, func(tokens int64, _, _ plan.Endpoint) int64 { return 1 + tokens })
	blocks := int64(40)
	editDecode(&config, func(c *simConfig) { c.TotalKVBlocks = blocks })
	long := holdTestRequest("long", 1, 0, 160, 400) // 10 blocks, grows to 35 while it decodes
	a := holdTestRequest("a", 2, 100_000, 96, 4)    // 6 blocks: does not fit beside long's 35
	b := holdTestRequest("b", 3, 100_000, 96, 4)
	ps := parentsByID(runHold(t, config, long, a, b))
	pa, pb := ps["a"], ps["b"]
	if pa.TransferStartTime <= pa.PrefillCompleteTime || pb.TransferStartTime <= pb.PrefillCompleteTime {
		t.Fatalf("fixture: a and b must both wait for decode KV (a %d after %d, b %d after %d)",
			pa.TransferStartTime, pa.PrefillCompleteTime, pb.TransferStartTime, pb.PrefillCompleteTime)
	}
	if pa.TransferStartTime != pb.TransferStartTime {
		t.Errorf("a's pull started at %d and b's at %d; both fit once long freed its blocks, so both start together",
			pa.TransferStartTime, pb.TransferStartTime)
	}
	for _, p := range []*ParentRequest{pa, pb} {
		if p.PulledKVBlocks != 6 || p.TransferAloneTicks != 1+6*16 {
			t.Errorf("%s pulled %d blocks priced at %d ticks, want its whole 6-block prompt at %d",
				p.ID, p.PulledKVBlocks, p.TransferAloneTicks, 1+6*16)
		}
	}
}

// pdEvictAt is a test event that asks the gateway host to evict a request.
type pdEvictAt struct {
	time int64
	req  *sim.Request
	took *bool
}

func (e *pdEvictAt) Timestamp() int64 { return e.time }
func (e *pdEvictAt) Priority() int    { return 5 }
func (e *pdEvictAt) Execute(cs *ClusterSimulator) {
	*e.took = cs.Evict(e.req)
}

// A handoff waiting for decode KV is a state of the request machine with an eviction edge
// (SIM-8, #2005): the gateway evicts it at once, not after the older decode work frees capacity.
// "long" holds the decode pool; "waiter" has finished its prefill and waits. Evicting the waiter
// takes, ends it once as gateway-evicted, frees its prefill KV, leaves no waiter or transfer
// behind, and the run neither admits nor completes it later.
func TestPDDecodeKVWait_EvictionEdge(t *testing.T) {
	config := holdConfig(true, 1000)
	editDecode(&config, func(c *simConfig) { c.TotalKVBlocks = 40 })
	long := holdTestRequest("long", 1, 0, 160, 400)
	waiter := holdTestRequest("waiter", 2, 1000, 496, 4)
	gw := &fakeGateway{disaggregate: true}
	cs := newTestCluster(config, NewSliceRequestSource([]*sim.Request{long, waiter}), nil)
	cs.SetGateway(gw)
	var took bool
	waiting := -1
	cs.scheduleTestEvent(&pdEvictAt{time: 300_000, req: waiter, took: &took})
	cs.scheduleTestEvent(&pdProbeAt{time: 299_999, f: func(cs *ClusterSimulator) { waiting = len(cs.remotePulls) }})
	mustRun(t, cs)
	if waiting != 1 {
		t.Fatalf("fixture: %d handoffs waiting for decode KV at 299999 µs, want 1", waiting)
	}
	if !took {
		t.Fatal("Evict returned false for a request waiting for decode KV")
	}
	if gw.done["waiter"] != DoneEvicted || gw.done["long"] != DoneCompleted {
		t.Errorf("outcomes waiter=%v long=%v, want evicted and completed", gw.done["waiter"], gw.done["long"])
	}
	if cs.GatewayEvicted() != 1 || cs.droppedAtDecodeKV != 0 {
		t.Errorf("gateway evicted %d, dropped at decode KV %d; want 1 and 0", cs.GatewayEvicted(), cs.droppedAtDecodeKV)
	}
	w := parentsByID(cs)["waiter"]
	if w.TransferStartTime != 0 || w.DecodeSubReq != nil || w.DecodeWaiting != nil || len(cs.remotePulls) != 0 {
		t.Errorf("waiter left state behind: transfer start %d, decode %v, waiting %v, pulls %d",
			w.TransferStartTime, w.DecodeSubReq, w.DecodeWaiting, len(cs.remotePulls))
	}
	if cs.PrefillKVHeld() != 0 || usedBlocks(cs.Instances()[0]) != 0 || usedBlocks(cs.Instances()[1]) != 0 {
		t.Errorf("KV leaked: held %d, prefill used %d, decode used %d", cs.PrefillKVHeld(),
			usedBlocks(cs.Instances()[0]), usedBlocks(cs.Instances()[1]))
	}
	if cs.transfersInitiated != cs.transfersCompleted {
		t.Errorf("INV-PD-3: %d initiated, %d completed", cs.transfersInitiated, cs.transfersCompleted)
	}
	if l := newClusterLedger(cs); l.accounted() != 2 || l.completedRequests != 1 {
		t.Errorf("INV-1: %s", l)
	}
}

// pdProbeAt runs f at a tick.
type pdProbeAt struct {
	time int64
	f    func(*ClusterSimulator)
}

func (e *pdProbeAt) Timestamp() int64             { return e.time }
func (e *pdProbeAt) Priority() int                { return 5 }
func (e *pdProbeAt) Execute(cs *ClusterSimulator) { e.f(cs) }

// The pull's block count is the engine's (engine.Transfer.Blocks), not the host's arithmetic: the
// same run as StartsEveryHandoffTheEngineAdmits, with a host-wide block size that is not the
// engines' (64 tokens against their 16), still records the 6 blocks each engine states for a
// 96-token prompt. A host that computed ceil(tokens / BlockSizeTokens) would record 2.
func TestPDDecodeKVWait_PulledBlocksAreTheEnginesNotTheHostWideArithmetic(t *testing.T) {
	config := holdConfig(false, 1000)
	setPDPrice(&config, func(tokens int64, _, _ plan.Endpoint) int64 { return 1 + tokens })
	config.BlockSizeTokens = 64
	editDecode(&config, func(c *simConfig) { c.TotalKVBlocks = 40 })
	a := holdTestRequest("a", 2, 100_000, 96, 4)
	ps := parentsByID(runHold(t, config, a))
	if got := ps["a"].PulledKVBlocks; got != 6 {
		t.Errorf("a's pull recorded %d blocks with a host-wide block size of 64, want the engine's 6", got)
	}
}
