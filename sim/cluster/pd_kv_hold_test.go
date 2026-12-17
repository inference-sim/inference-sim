package cluster

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"math"
	"reflect"
	"testing"

	"pgregory.net/rapid"

	sim "github.com/inference-sim/inference-sim/sim"
)

// INV-PD-7 (#1934 point 3): a NIXL prefill engine keeps a finished request's KV blocks until
// the decode side has pulled them (nixl/pull_scheduler.py:253-272@3b3ffc97). These tests pin
// when the hold begins and ends, that it costs prefill KV capacity, and that it never leaks.

// holdTestRequest is a request whose prompt is unique to id, so two of them share no prefix
// block and every block they allocate is their own.
func holdTestRequest(id string, seed int, arrival int64, inputLen, outputLen int) *sim.Request {
	in := make([]sim.TokenID, inputLen)
	for i := range in {
		in[i] = sim.TokenID(seed*100_003 + i + 1)
	}
	return &sim.Request{
		ID: id, InputTokens: in, OutputTokens: make([]sim.TokenID, outputLen),
		MaxOutputLen: outputLen, ArrivalTime: arrival, State: sim.StateQueued,
	}
}

// holdConfig is a 1P1D cluster whose every handoff takes transfer ticks.
func holdConfig(hold bool, transfer int64) DeploymentConfig {
	cfg := newTestDisaggDeploymentConfig(2, 1, 1)
	cfg.PDPrefillKVHold = hold
	setPDPrice(&cfg, func(int64, plan.Endpoint, plan.Endpoint) int64 { return transfer })
	return cfg
}

func usedBlocks(inst *InstanceSimulator) int64 { return inst.TotalKVBlocks() - inst.FreeKVBlocks() }

func runHold(t interface {
	Helper()
	Fatalf(string, ...any)
}, cfg DeploymentConfig, reqs ...*sim.Request) *ClusterSimulator {
	t.Helper()
	cs := newTestCluster(cfg, NewSliceRequestSource(reqs), nil)
	mustRun(t, cs)
	return cs
}

// Between the prefill finishing and the pull completing, the prefill instance still holds the
// request's ten blocks; without the hold it holds none. Once the pull is done, nothing is held.
func TestPrefillKVHold_HeldFromPrefillEndUntilThePullCompletes(t *testing.T) {
	const transfer = 1_000_000
	full := runHold(t, holdConfig(true, transfer), holdTestRequest("r", 1, 0, 160, 4))
	p := full.ParentRequests()[0]
	if p.TransferCompleteTime-p.TransferStartTime != transfer {
		t.Fatalf("transfer took %d ticks, want %d", p.TransferCompleteTime-p.TransferStartTime, transfer)
	}
	if got := full.PrefillKVHoldPeakTokens(); got != 160 {
		t.Errorf("peak held = %d tokens, want the request's 160", got)
	}
	if got := usedBlocks(full.Instances()[0]); got != 0 || full.PrefillKVHeld() != 0 {
		t.Errorf("after the pull the prefill instance uses %d blocks and holds %d requests, want 0 and 0",
			got, full.PrefillKVHeld())
	}

	mid := p.TransferStartTime + transfer/2
	for _, tc := range []struct {
		hold bool
		want int64
	}{{true, 10}, {false, 0}} {
		cfg := holdConfig(tc.hold, transfer)
		cfg.Horizon = mid
		cs := runHold(t, cfg, holdTestRequest("r", 1, 0, 160, 4))
		if got := usedBlocks(cs.Instances()[0]); got != tc.want {
			t.Errorf("hold=%v: mid-pull the prefill instance uses %d blocks, want %d", tc.hold, got, tc.want)
		}
		if tc.hold && cs.HeldPrefillKVTokens(string(cs.Instances()[0].ID())) != 160 {
			t.Errorf("hold=%v: mid-pull %d tokens are held, want 160", tc.hold,
				cs.HeldPrefillKVTokens(string(cs.Instances()[0].ID())))
		}
	}
}

// The hold costs prefill capacity: with room for one request's blocks and a slow pull, a
// second prefill cannot finish until the first pull has completed and freed them. Without the
// hold the second prefill finishes long before.
func TestPrefillKVHold_HeldBlocksGateTheNextPrefill(t *testing.T) {
	const transfer = 1_000_000
	for _, hold := range []bool{true, false} {
		cfg := holdConfig(hold, transfer)
		blocks := int64(15) // one 10-block request fits, two do not
		editPrefill(&cfg, func(c *simConfig) { c.TotalKVBlocks = blocks })
		cs := runHold(t, cfg, holdTestRequest("a", 1, 0, 160, 4), holdTestRequest("b", 2, 1, 160, 4))
		byID := map[string]*ParentRequest{}
		for _, p := range cs.ParentRequests() {
			byID[p.ID] = p
		}
		a, b := byID["a"], byID["b"]
		if a == nil || b == nil || a.TransferCompleteTime == 0 || b.TransferCompleteTime == 0 {
			t.Fatalf("hold=%v: both requests must complete their handoff", hold)
		}
		gated := b.PrefillCompleteTime >= a.TransferCompleteTime
		if gated != hold {
			t.Errorf("hold=%v: b's prefill ended at %d, a's pull at %d; gated=%v, want %v",
				hold, b.PrefillCompleteTime, a.TransferCompleteTime, gated, hold)
		}
	}
}

// A decode side that cannot take the request aborts it before pulling, which notifies the
// prefill side to free at once (pull_scheduler.py:224-237@3b3ffc97): nothing waits for the lease.
func TestPrefillKVHold_DropAtTransferStartFreesAtOnce(t *testing.T) {
	cfg := holdConfig(true, 1000)
	tiny := int64(2)
	editDecode(&cfg, func(c *simConfig) { c.TotalKVBlocks = tiny })
	full := runHold(t, cfg, holdTestRequest("r", 1, 0, 160, 4))
	p := full.ParentRequests()[0]
	if p.DecodeSubReq != nil || p.TransferStartTime == 0 {
		t.Fatalf("the decode reservation must fail at transfer start (DecodeSubReq=%v)", p.DecodeSubReq)
	}
	cfg.Horizon = p.TransferStartTime + 1
	cs := runHold(t, cfg, holdTestRequest("r", 1, 0, 160, 4))
	if got := usedBlocks(cs.Instances()[0]); got != 0 || cs.PrefillKVHeld() != 0 {
		t.Errorf("one tick after the drop the prefill instance uses %d blocks and holds %d, want 0 and 0",
			got, cs.PrefillKVHeld())
	}
}

// pdVanishAt is a test event that makes an instance vanish: it terminates at once, outside any
// drain policy, and leaves the routable set. A Draining decode pod still takes the handoffs routed
// to it (#2826 H3a), so a decode side that goes away is modelled as Terminated. It serves four
// tests in two files: the two lease tests below and two in pd_decode_kv_wait_test.go.
type pdVanishAt struct {
	time int64
	inst InstanceID
}

func (e *pdVanishAt) Timestamp() int64 { return e.time }
func (e *pdVanishAt) Priority() int    { return 5 }
func (e *pdVanishAt) Execute(cs *ClusterSimulator) {
	cs.instanceByID(e.inst).TransitionTo(sim.InstanceStateTerminated)
}

// A decode side that vanishes mid-pull sends neither a completion notice nor more heartbeats,
// so the prefill side frees only at lease expiry: the later of prefill end + lease and the
// vanish time + 2/3 lease (nixl/base_worker.py:599-603, 2629-2676@3b3ffc97).
func TestPrefillKVHold_VanishedDecodeFreesAtLeaseExpiry(t *testing.T) {
	const lease = 3_000_000
	// A short pull vanishes before the decode side's heartbeats outlast the first deadline; a
	// long one after, so each case pins one term of the expiry.
	for _, transfer := range []int64{600_000, 3_000_000} {
		run := func(horizon int64) *ClusterSimulator {
			cfg := holdConfig(true, transfer)
			cfg.PDKVLeaseUs = lease
			cfg.Horizon = horizon
			cs := newTestCluster(cfg, NewSliceRequestSource([]*sim.Request{holdTestRequest("r", 1, 0, 160, 4)}), nil)
			cs.scheduleTestEvent(&pdVanishAt{time: 500_000, inst: cs.Instances()[1].ID()})
			mustRun(t, cs)
			return cs
		}
		full := run(math.MaxInt64)
		p := full.ParentRequests()[0]
		if p.TransferCompleteTime == 0 || p.DecodeSubReq != nil || p.TransferStartTime >= 500_000 {
			t.Fatalf("transfer %d: the decode instance must vanish mid-pull (late drop); got start=%d complete=%d decode=%v",
				transfer, p.TransferStartTime, p.TransferCompleteTime, p.DecodeSubReq)
		}
		expiry := max(p.PrefillCompleteTime+lease, p.TransferCompleteTime+lease*2/3)
		if before := run(expiry - 1); usedBlocks(before.Instances()[0]) != 10 {
			t.Errorf("transfer %d: one tick before lease expiry %d the prefill instance uses %d blocks, want the 10 held",
				transfer, expiry, usedBlocks(before.Instances()[0]))
		}
		if after := run(expiry); usedBlocks(after.Instances()[0]) != 0 || after.PrefillKVHeld() != 0 {
			t.Errorf("transfer %d: at lease expiry the prefill instance uses %d blocks, want 0", transfer, usedBlocks(after.Instances()[0]))
		}
	}
}

// A decode instance that stopped being routable before the handoff began never received the
// request, so it sends neither an abort nor a heartbeat: the prefill side's blocks are held, and
// freed exactly when the first lease from the prefill's completion runs out
// (nixl/base_worker.py:2629-2658@3b3ffc97), neither at once nor later.
//
// Using the vanished-decode rule (NIXLExpiryAfterVanish) at this drop instead would be an
// equivalent mutant, not a missed one: the transfer-start event runs at the prefill's completion
// (detectPrefillCompletions), so its expiry, max(end+lease, end+2/3 lease), is end+lease.
func TestPrefillKVHold_UnroutableDecodeAtStartWaitsOutTheFirstLease(t *testing.T) {
	const lease = 3_000_000
	run := func(horizon int64) *ClusterSimulator {
		cfg := holdConfig(true, 1000)
		cfg.PDKVLeaseUs = lease
		cfg.Horizon = horizon
		cs := newTestCluster(cfg, NewSliceRequestSource([]*sim.Request{holdTestRequest("r", 1, 0, 160, 4)}), nil)
		// The decode instance drains after routing (at arrival) and before the prefill ends.
		cs.scheduleTestEvent(&pdVanishAt{time: 1, inst: cs.Instances()[1].ID()})
		mustRun(t, cs)
		return cs
	}
	full := run(math.MaxInt64)
	p := full.ParentRequests()[0]
	if p.DecodeSubReq != nil || p.TransferStartTime == 0 || p.TransferStartTime != p.PrefillCompleteTime {
		t.Fatalf("the request must be dropped at transfer start (decode=%v start=%d prefill end=%d)",
			p.DecodeSubReq, p.TransferStartTime, p.PrefillCompleteTime)
	}
	first := p.PrefillCompleteTime + lease
	if before := run(first - 1); usedBlocks(before.Instances()[0]) != 10 || before.PrefillKVHeld() != 1 {
		t.Errorf("one tick before the first lease expiry %d the prefill instance uses %d blocks and holds %d, want the 10 held",
			first, usedBlocks(before.Instances()[0]), before.PrefillKVHeld())
	}
	if at := run(first); usedBlocks(at.Instances()[0]) != 0 || at.PrefillKVHeld() != 0 {
		t.Errorf("at the first lease expiry %d the prefill instance uses %d blocks and holds %d, want 0 and 0",
			first, usedBlocks(at.Instances()[0]), at.PrefillKVHeld())
	}
}

// pdHandoffDropAt is a test event that ends a held handoff without a pull, with the given
// outcome, as the cluster's drop paths do (releasePrefillOnDrop). heldAfter records how many
// holds remain the moment the call returns.
type pdHandoffDropAt struct {
	time      int64
	parent    string
	outcome   NIXLOutcome
	heldAfter *int
}

func (e *pdHandoffDropAt) Timestamp() int64 { return e.time }
func (e *pdHandoffDropAt) Priority() int    { return 5 }
func (e *pdHandoffDropAt) Execute(cs *ClusterSimulator) {
	cs.releasePrefillOnDrop(cs.parentRequests[e.parent], e.outcome, e.time)
	*e.heldAfter = cs.PrefillKVHeld()
}

// The host applies the connector's release rule for each way a handoff can end without a pull
// (code review S8 of #2033). The drop here comes well after the prefill completed, the one case
// in which the rules' expiries differ: a decode side that never received the request leaves
// the first lease, prefill end + lease (nixl/base_worker.py:2629-2658@3b3ffc97); one that had it and
// vanished at the drop holds until drop + 2/3 lease, the extension its last heartbeat granted
// (base_worker.py:599-603, 2664-2676@3b3ffc97); one that rejected it frees at once
// (pull_scheduler.py:224-237@3b3ffc97). The cluster's own drops at transfer start run at the prefill's
// completion, where the first two coincide (TestPrefillKVHold_UnroutableDecodeAtStartWaitsOutTheFirstLease).
func TestPrefillKVHold_DropReleasesAsTheConnectorRuleSays(t *testing.T) {
	const (
		lease    = 3_000_000
		transfer = 4_000_000 // the pull is still running at the drop
		dropLag  = 2_000_000 // the drop comes this long after the prefill completed
	)
	// prefillEnd is when the request's prefill completes, from an undisturbed run.
	var prefillEnd int64
	{
		cfg := holdConfig(true, transfer)
		cfg.PDKVLeaseUs = lease
		p := runHold(t, cfg, holdTestRequest("r", 1, 0, 160, 4)).ParentRequests()[0]
		prefillEnd = p.PrefillCompleteTime
		if prefillEnd == 0 || p.TransferCompleteTime <= prefillEnd+dropLag {
			t.Fatalf("the pull must outlast the drop: prefill end %d, pull complete %d", prefillEnd, p.TransferCompleteTime)
		}
	}
	drop := prefillEnd + dropLag
	// run returns the cluster stopped at horizon, and the holds left the moment the drop's
	// release call returned (-1 if the drop had not run by horizon).
	run := func(outcome NIXLOutcome, horizon int64) (*ClusterSimulator, int) {
		cfg := holdConfig(true, transfer)
		cfg.PDKVLeaseUs = lease
		cfg.Horizon = horizon
		cs := newTestCluster(cfg, NewSliceRequestSource([]*sim.Request{holdTestRequest("r", 1, 0, 160, 4)}), nil)
		heldAfter := -1
		cs.scheduleTestEvent(&pdHandoffDropAt{time: drop, parent: "r", outcome: outcome, heldAfter: &heldAfter})
		mustRun(t, cs)
		return cs, heldAfter
	}
	held := func(cs *ClusterSimulator, _ int) bool { return cs.PrefillKVHeld() == 1 }
	for _, tc := range []struct {
		name    string
		outcome NIXLOutcome
		frees   int64
	}{
		{"never received: the first lease", NIXLDecodeNeverReceived, prefillEnd + lease},
		{"vanished: the renewed lease", NIXLDecodeVanished, drop + lease*2/3},
		{"rejected: at once", NIXLDecodeRejected, drop},
	} {
		if !held(run(tc.outcome, drop-1)) {
			t.Fatalf("%s: the prefill KV must still be held just before the drop at %d", tc.name, drop)
		}
		// "At once" is within the drop itself, not at a lease event later in the same tick.
		if _, after := run(tc.outcome, drop); (after == 0) != (tc.frees == drop) {
			t.Errorf("%s: %d holds left as the drop returned, want them freed in the call iff the rule frees at once",
				tc.name, after)
		}
		if tc.frees > drop && !held(run(tc.outcome, tc.frees-1)) {
			t.Errorf("%s: freed before %d", tc.name, tc.frees)
		}
		if held(run(tc.outcome, tc.frees)) {
			t.Errorf("%s: still held at %d", tc.name, tc.frees)
		}
	}
}

// Regression for #2788 (SIM-7): a decode engine schedules an idle wake for a future tick W (its
// NextWake reports only wakes strictly after the current instant). When the next handoff's pull
// starts at exactly W — its KVTransferStartedEvent runs AddRemote at W, a cluster event that
// precedes the instance's own wake event at that tick (BC-4) — AddRemote on a busy engine used to
// re-arm the wake, read NextWake(W)=false (W is no longer > W), and cancel the still-due wake. The
// engine was then never stepped, so its queued decodes never finished and later handoffs' pulls
// never started: the run drained before its horizon with requests held and no event to move them.
//
// This is the smallest arrival pattern (from the rapid seed that first caught it) that lands a
// handoff's pull on a decode engine's own pending wake: three requests arrive together and two
// more land their prefills on a shared tick, so a 1P1D cluster serialises their handoffs onto the
// single decode engine until one collides with its idle wake. It is deterministic on purpose — it
// pins the collision, not a rapid seed. Both hold settings must complete cleanly; before the fix
// the hold=true leg (and the hold=false leg alike, the bug being in the shared wake path) stalled.
func TestPrefillKVHold_PullOnDecodeWakeDoesNotStall(t *testing.T) {
	// a@0, b@0, d@0, f@3115, c@3116, e@3116 — the arrivals the seed drew (arrival = i*gap_i).
	arrivals := []int64{0, 0, 3116, 0, 3116, 3115}
	reqs := func() []*sim.Request {
		out := make([]*sim.Request, len(arrivals))
		for i := range out {
			r := holdTestRequest(string(rune('a'+i)), i, arrivals[i], 64+16*(i%4), 1+i%5)
			copy(r.InputTokens[:32], make([]sim.TokenID, 32)) // a shared head, as the property test uses
			out[i] = r
		}
		return out
	}
	clone := func(in []*sim.Request) []*sim.Request {
		out := make([]*sim.Request, len(in))
		for i, r := range in {
			c := *r
			out[i] = &c
		}
		return out
	}
	base := reqs()
	on := runHold(t, holdConfig(true, 15), clone(base)...).AggregatedMetrics()
	off := runHold(t, holdConfig(false, 15), clone(base)...).AggregatedMetrics()
	// runHold already fails the test on a SIM-7 stall (mustRun); assert the metamorphic property
	// too, so the test still bites if the run completes but the hold changes an outcome. Same
	// fields as TestPrefillKVHold_AmpleCapacityChangesNoLatency, the property test this pins.
	if a, b := on.CompletedRequests, off.CompletedRequests; a != len(arrivals) || b != len(arrivals) {
		t.Fatalf("completed: hold=%d free=%d, want %d each", a, b, len(arrivals))
	}
	for _, m := range []struct {
		name   string
		on, of any
	}{{"TTFT", on.RequestTTFTs, off.RequestTTFTs}, {"E2E", on.RequestE2Es, off.RequestE2Es},
		{"ITL", on.AllITLs.Flatten(), off.AllITLs.Flatten()}} {
		if !reflect.DeepEqual(m.on, m.of) {
			t.Errorf("%s differs with ample capacity:\nhold %v\nfree %v", m.name, m.on, m.of)
		}
	}
}

// Metamorphic: when the prefill pool's KV never runs short, holding blocks changes nothing a
// client sees. The hold only removes capacity; it does not move a step or a prefix hit, since a
// released block keeps its hash on the free list just as a held one keeps it in use.
func TestPrefillKVHold_AmpleCapacityChangesNoLatency(t *testing.T) {
	rapid.Check(t, func(rt *rapid.T) {
		n := rapid.IntRange(1, 10).Draw(rt, "n")
		transfer := rapid.Int64Range(1, 200_000).Draw(rt, "transfer")
		reqs := func() []*sim.Request {
			out := make([]*sim.Request, n)
			for i := range out {
				// A shared head makes some prefix hits non-trivial.
				r := holdTestRequest(string(rune('a'+i)), i, int64(i)*rapid.Int64Range(0, 50_000).Draw(rt, "gap"), 64+16*(i%4), 1+i%5)
				copy(r.InputTokens[:32], make([]sim.TokenID, 32))
				out[i] = r
			}
			return out
		}()
		clone := func() []*sim.Request {
			out := make([]*sim.Request, n)
			for i, r := range reqs {
				c := *r
				out[i] = &c
			}
			return out
		}
		on := runHold(rt, holdConfig(true, transfer), clone()...).AggregatedMetrics()
		off := runHold(rt, holdConfig(false, transfer), clone()...).AggregatedMetrics()
		for _, m := range []struct {
			name   string
			on, of any
		}{{"TTFT", on.RequestTTFTs, off.RequestTTFTs}, {"E2E", on.RequestE2Es, off.RequestE2Es},
			{"ITL", on.AllITLs.Flatten(), off.AllITLs.Flatten()}, {"completed", on.CompletedRequests, off.CompletedRequests}} {
			if !reflect.DeepEqual(m.on, m.of) {
				rt.Fatalf("%s differs with ample capacity:\nhold %v\nfree %v", m.name, m.on, m.of)
			}
		}
	})
}

// Property: under any load and any prefill capacity, the held KV is a subset of what the
// prefill instance has allocated (equal to it once nothing else is queued or running there),
// never exceeds its capacity, and is all released by the end of an unbounded run, leaving
// every request conserved (INV-1) and no prefill block in use (INV-4).
func TestPrefillKVHold_NeverLeaksAndNeverExceedsCapacity(t *testing.T) {
	rapid.Check(t, func(rt *rapid.T) {
		n := rapid.IntRange(1, 12).Draw(rt, "n")
		cfg := holdConfig(true, rapid.Int64Range(1, 400_000).Draw(rt, "transfer"))
		blocks := rapid.Int64Range(13, 60).Draw(rt, "prefillBlocks")
		editPrefill(&cfg, func(c *simConfig) { c.TotalKVBlocks = blocks })
		reqs := make([]*sim.Request, n)
		var at int64
		for i := range reqs {
			at += rapid.Int64Range(0, 100_000).Draw(rt, "gap")
			reqs[i] = holdTestRequest(string(rune('a'+i)), i%3, at, rapid.IntRange(1, 200).Draw(rt, "in"), rapid.IntRange(1, 6).Draw(rt, "out"))
		}
		clone := func() []*sim.Request {
			out := make([]*sim.Request, n)
			for i, r := range reqs {
				c := *r
				out[i] = &c
			}
			return out
		}
		capTokens := blocks * cfg.BlockSizeTokens

		cut := cfg
		cut.Horizon = rapid.Int64Range(1, at+2_000_000).Draw(rt, "horizon")
		cs := runHold(rt, cut, clone()...)
		pre := cs.Instances()[0]
		held := cs.HeldPrefillKVTokens(string(pre.ID()))
		used := usedBlocks(pre) * cfg.BlockSizeTokens
		if held > used || used > capTokens {
			rt.Fatalf("at horizon %d: held %d tokens, allocated %d, capacity %d", cut.Horizon, held, used, capTokens)
		}
		if pre.QueueDepth() == 0 && pre.BatchSize() == 0 && held != used {
			rt.Fatalf("idle prefill instance allocates %d tokens but holds %d for pulls", used, held)
		}

		full := runHold(rt, cfg, clone()...)
		if full.PrefillKVHeld() != 0 || usedBlocks(full.Instances()[0]) != 0 {
			rt.Fatalf("after the run %d holds remain and the prefill instance uses %d blocks",
				full.PrefillKVHeld(), usedBlocks(full.Instances()[0]))
		}
		// A served request held its prefill KV for its pull; a run the engine refused whole (a
		// prompt longer than the engine's maximum model length, which 13 blocks cap at 192
		// tokens) holds nothing (TestPrefillKVHold_ARefusedRunHoldsNothing).
		served := full.AggregatedMetrics().CompletedRequests > 0
		if peak := full.PrefillKVHoldPeakTokens(); peak > capTokens || (served && peak <= 0) {
			rt.Fatalf("peak held %d tokens, capacity %d (served: %v)", peak, capTokens, served)
		}
		if l := newClusterLedger(full); l.accounted() != n {
			rt.Fatalf("INV-1: injected %d != accounted %d [%s]", n, l.accounted(), l)
		}
	})
}

// The premise of the property's served branch: a prompt longer than the prefill engine's maximum
// model length (192 tokens at 13 blocks) is refused whole, so the run serves nothing and the
// prefill KV hold never holds a token.
func TestPrefillKVHold_ARefusedRunHoldsNothing(t *testing.T) {
	cfg := holdConfig(true, 1)
	editPrefill(&cfg, func(c *simConfig) { c.TotalKVBlocks = 13 })
	cs := runHold(t, cfg, holdTestRequest("a", 0, 0, 200, 1))
	if got := cs.AggregatedMetrics().CompletedRequests; got != 0 {
		t.Fatalf("completed %d, want the over-long prompt refused", got)
	}
	if peak := cs.PrefillKVHoldPeakTokens(); peak != 0 {
		t.Errorf("peak held %d tokens, want 0", peak)
	}
	if l := newClusterLedger(cs); l.accounted() != 1 {
		t.Errorf("INV-1: injected 1 != accounted %d [%s]", l.accounted(), l)
	}
}
