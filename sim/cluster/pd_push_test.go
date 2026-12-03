package cluster

import (
	"fmt"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
)

func pushRequests(n, prompt, output int) []*sim.Request {
	rs := make([]*sim.Request, n)
	for i := range rs {
		rs[i] = &sim.Request{ID: fmt.Sprintf("request_%d", i), ArrivalTime: int64(i) * 1000,
			InputTokens: make([]sim.TokenID, prompt), OutputTokens: make([]sim.TokenID, output),
			MaxOutputLen: output, State: sim.StateQueued}
	}
	return rs
}

func runPush(t *testing.T, f *pushFixture, rs []*sim.Request) *ClusterSimulator {
	t.Helper()
	cs := newTestCluster(f.cfg, NewSliceRequestSource(rs), nil)
	mustRun(t, cs)
	return cs
}

// Both engines of a pair are handed their request at the instant the gateway dispatches it, the
// prefill leg as a remote-decode request, the decode leg as a remote-prefill request naming the
// prefill engine, and both carry the same room.
func TestPush_BothLegsReachTheirEnginesAtDispatchWithTheSameRoom(t *testing.T) {
	f := newPushFixture(1, 1, 1000, 1000)
	cs := runPush(t, f, pushRequests(1, 64, 4))
	p, d := f.engines[0], f.engines[1]
	pr, dr := p.reqSeen["request_0_prefill"], d.reqSeen["request_0_decode"]
	if !pr.RemoteDecode || !dr.RemotePrefill || dr.Peer == nil {
		t.Fatalf("legs not tagged: prefill %+v decode %+v", pr, dr)
	}
	if pr.Tags["bootstrap_room"] == "" || pr.Tags["bootstrap_room"] != dr.Tags["bootstrap_room"] {
		t.Fatalf("rooms differ: %q vs %q", pr.Tags["bootstrap_room"], dr.Tags["bootstrap_room"])
	}
	if dr.Tags["bootstrap_host"] != p.PeerAddr() {
		t.Fatalf("decode names host %q, prefill is at %q", dr.Tags["bootstrap_host"], p.PeerAddr())
	}
	if p.addedAt["request_0_prefill"] != d.addedAt["request_0_decode"] {
		t.Fatalf("legs reached their engines at %d and %d, want the same instant",
			p.addedAt["request_0_prefill"], d.addedAt["request_0_decode"])
	}
	par := cs.parentRequests["request_0"]
	if !par.Push || par.DecodeEnqueueTime != par.PrefillEnqueueTime {
		t.Fatalf("parent %+v", par)
	}
}

// The decode engine runs only after the transfer: the client's first token is the decode
// engine's and comes after the last WRITE landed; the parent has one fate and the transfer
// counters pair (INV-PD-1, INV-PD-3, INV-1).
func TestPush_ClientFirstTokenIsTheDecodeEnginesAfterTheTransfer(t *testing.T) {
	f := newPushFixture(1, 1, 1000, 1000)
	cs := runPush(t, f, pushRequests(3, 64, 4))
	m := cs.AggregatedMetrics()
	if m.CompletedRequests != 3 || m.DroppedUnservable != 0 || m.TimedOutRequests != 0 {
		t.Fatalf("completed %d dropped %d timed out %d, want 3 0 0", m.CompletedRequests, m.DroppedUnservable, m.TimedOutRequests)
	}
	if cs.transfersInitiated != 3 || cs.transfersCompleted != 3 {
		t.Fatalf("INV-PD-3: %d initiated, %d completed", cs.transfersInitiated, cs.transfersCompleted)
	}
	for id, par := range cs.parentRequests {
		first := par.ArrivalTime + int64(m.RequestTTFTs[id])
		if par.TransferCompleteTime <= par.TransferStartTime || first <= par.TransferCompleteTime {
			t.Errorf("%s: transfer %d..%d, client first token at %d: the decode ran before the KV landed",
				id, par.TransferStartTime, par.TransferCompleteTime, first)
		}
		if par.TransferCompleteTime > par.PrefillCompleteTime || par.PushWrites != 2 {
			t.Errorf("%s: transfer completed at %d after the prefill leg ended at %d, writes %d",
				id, par.TransferCompleteTime, par.PrefillCompleteTime, par.PushWrites)
		}
		if m.RequestTTFTs[id] <= 0 || m.RequestE2Es[id] < m.RequestTTFTs[id] {
			t.Errorf("%s: ttft %v e2e %v", id, m.RequestTTFTs[id], m.RequestE2Es[id])
		}
	}
	if m.TotalOutputTokens != 12 {
		t.Errorf("output tokens %d, want 12 (the decode leg's)", m.TotalOutputTokens)
	}
	pd := cs.PDMetrics()
	if pd.PushHandoffs != 3 || pd.PushWrites != 6 || pd.Transfers != 3 {
		t.Errorf("pd metrics %+v", pd)
	}
	for _, e := range f.engines {
		if e.live() != 0 {
			t.Errorf("an engine still holds %d request(s)", e.live())
		}
	}
}

// The handshake, DONE and WRITEs travel the peer network and the link arbiter: four messages a
// request (ROUTE, ROUTE_REPLY, METADATA, DONE), each delayed by the stated latency, and the WRITEs
// are admitted to the arbiter.
func TestPush_HandshakeTravelsThePeerNetworkAndWritesTheLinkArbiter(t *testing.T) {
	f := newPushFixture(1, 1, 1000, 1000)
	cs := runPush(t, f, pushRequests(2, 64, 3))
	st := cs.PeerStats()
	if st.Sent != 8 || st.Delivered != 8 || st.Dropped != 0 {
		t.Fatalf("peer messages %+v, want 8 sent and delivered", st)
	}
	if cs.tierCopies != 4 {
		t.Fatalf("%d WRITEs entered the link arbiter, want 4", cs.tierCopies)
	}
	// The prefill forward cannot start before ROUTE, ROUTE_REPLY and METADATA took three latencies.
	par := cs.parentRequests["request_0"]
	if par.TransferStartTime < par.PrefillEnqueueTime+3*f.cfg.PeerMessageLatency {
		t.Fatalf("first WRITE at %d, enqueued at %d: handshake of 3 messages at latency %d not waited for",
			par.TransferStartTime, par.PrefillEnqueueTime, f.cfg.PeerMessageLatency)
	}
}

// A decode engine that can never take the prompt ends the request with one fate, and the prefill
// leg, already on its engine, is taken off it: nothing leaks (SIM-7).
func TestPush_ADecodeRefusalEndsOneFateAndAbortsThePrefillLeg(t *testing.T) {
	f := newPushFixture(1, 1, 1000, 32)
	cs := runPush(t, f, pushRequests(2, 64, 3))
	m := cs.AggregatedMetrics()
	if m.CompletedRequests != 0 || m.DroppedUnservable != 2 {
		t.Fatalf("completed %d dropped %d, want 0 and 2", m.CompletedRequests, m.DroppedUnservable)
	}
	if f.engines[0].live() != 0 || f.engines[1].live() != 0 {
		t.Fatalf("legs left on engines: prefill %d decode %d", f.engines[0].live(), f.engines[1].live())
	}
	if cs.transfersInitiated != cs.transfersCompleted {
		t.Fatalf("INV-PD-3: %d initiated, %d completed", cs.transfersInitiated, cs.transfersCompleted)
	}
}

// A prefill engine that refuses the prompt ends the request, and the decode leg, waiting on its
// engine, is taken off it.
func TestPush_APrefillRefusalEndsOneFateAndAbortsTheDecodeLeg(t *testing.T) {
	f := newPushFixture(1, 1, 32, 1000)
	cs := runPush(t, f, pushRequests(2, 64, 3))
	m := cs.AggregatedMetrics()
	if m.CompletedRequests != 0 || m.DroppedUnservable != 2 {
		t.Fatalf("completed %d dropped %d, want 0 and 2", m.CompletedRequests, m.DroppedUnservable)
	}
	if f.engines[0].live() != 0 || f.engines[1].live() != 0 {
		t.Fatalf("legs left on engines: prefill %d decode %d", f.engines[0].live(), f.engines[1].live())
	}
}

// A client deadline that passes while the pair is on its engines ends the request once, as a
// timeout, whichever leg's engine notices first.
func TestPush_ADeadlineEndsTheRequestOnceAndClearsBothEngines(t *testing.T) {
	f := newPushFixture(1, 1, 1000, 1000)
	rs := pushRequests(2, 64, 3)
	for _, r := range rs {
		r.Deadline = r.ArrivalTime + 300 // before the handshake and transfer are over
	}
	cs := runPush(t, f, rs)
	m := cs.AggregatedMetrics()
	if m.TimedOutRequests != 2 || m.CompletedRequests != 0 {
		t.Fatalf("timed out %d completed %d, want 2 and 0", m.TimedOutRequests, m.CompletedRequests)
	}
	if f.engines[0].live() != 0 || f.engines[1].live() != 0 {
		t.Fatalf("legs left on engines: prefill %d decode %d", f.engines[0].live(), f.engines[1].live())
	}
	if cs.transfersInitiated != cs.transfersCompleted {
		t.Fatalf("INV-PD-3: %d initiated, %d completed", cs.transfersInitiated, cs.transfersCompleted)
	}
}

// A run cut by its horizon while the pair is on two engines counts the request once: the instances
// each hold a leg, and the cluster's INV-1 and fate ledger count one request (Run checks they agree).
func TestPush_AHorizonThatCatchesAPairOnTwoEnginesCountsItOnce(t *testing.T) {
	for _, horizon := range []int64{100, 250} { // in the handshake; in the transfer (see the timeline: WRITEs 160..360)
		f := newPushFixture(1, 1, 1000, 1000)
		f.cfg.Horizon = horizon
		editEngine(&f.cfg, func(c *simConfig) { c.Horizon = horizon })
		cs := newTestCluster(f.cfg, NewSliceRequestSource(pushRequests(1, 64, 50)), nil)
		mustRun(t, cs)
		m := cs.AggregatedMetrics()
		if m.StillQueued+m.StillRunning != 1 || m.CompletedRequests != 0 {
			t.Fatalf("horizon %d: still queued %d running %d completed %d, want one request held",
				horizon, m.StillQueued, m.StillRunning, m.CompletedRequests)
		}
		if f.engines[0].live() != 1 || f.engines[1].live() != 1 {
			t.Fatalf("horizon %d: the pair is not on both engines (%d, %d): the test does not test",
				horizon, f.engines[0].live(), f.engines[1].live())
		}
	}
}

// A deployment that asks for the push model but whose engines are not peered engines is refused
// by name, never run as a pull.
func TestPush_MixedKindPairIsRefusedByName(t *testing.T) {
	cfg := newTestDisaggDeploymentConfig(2, 1, 1)
	cfg.PDPush = true
	cs := newTestCluster(cfg, NewSliceRequestSource(pushRequests(1, 64, 3)), nil)
	err := cs.Run()
	if err == nil || !strings.Contains(err.Error(), "mixed-kind P/D is refused") {
		t.Fatalf("Run error %v, want the named mixed-kind refusal", err)
	}
}

// The room is a function of the request id: the same in every run, different for different requests.
func TestPush_RoomIsDerivedFromTheRequestID(t *testing.T) {
	rooms := func() map[string]int64 {
		f := newPushFixture(1, 1, 1000, 1000)
		cs := runPush(t, f, pushRequests(5, 64, 2))
		out := map[string]int64{}
		for id, p := range cs.parentRequests {
			out[id] = p.Room
		}
		return out
	}
	a, b := rooms(), rooms()
	seen := map[int64]bool{}
	for id, r := range a {
		if r != b[id] || r <= 0 || seen[r] {
			t.Fatalf("room of %s: %d then %d (seen %v)", id, r, b[id], seen[r])
		}
		seen[r] = true
	}
}
