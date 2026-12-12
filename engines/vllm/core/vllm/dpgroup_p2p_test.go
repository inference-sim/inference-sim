package vllm

import (
	"fmt"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/enginetest"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"

	kvtier "github.com/inference-sim/inference-sim/engines/vllm/core/connector/tiering"
)

// reportsEveryWrite fails t at any instant a rank's p2p tier holds a WRITE the group has not reported:
// a WRITE a rank's poll round starts is reported by the schedule that ran the round, as Engine.Schedule
// reports its tier's, whether or not any rank ran a batch in it.
func reportsEveryWrite(t *testing.T, w *p2pWorld, g *DPGroup) func() {
	return func() {
		for r, rank := range g.ranks {
			ts := rank.e.off.tiers
			for i, b := range ts.tiers {
				if _, peer := b.host.(peerHost); !peer {
					continue
				}
				for _, j := range b.host.Jobs() {
					if !ts.started[tierJob{tier: i, id: j.ID}] {
						t.Fatalf("at %d µs rank %d's tier holds WRITE job %d, which the group has not reported", w.now, r, j.ID)
					}
				}
			}
		}
	}
}

// p2pGroup is a dp-2 group under external balancing whose ranks each run a CPU tier and a p2p tier on
// the base port, placed at prefillerAt.
func p2pGroup(t *testing.T, port int) *DPGroup {
	t.Helper()
	eng, err := build(t, "data_parallel_size: 2\ndata_parallel_external_lb: true\n"+p2pTier(port, ""))()
	if err != nil {
		t.Fatal(err)
	}
	g, ok := eng.(*DPGroup)
	if !ok {
		t.Fatalf("built %T, want a *DPGroup", eng)
	}
	if err := g.PlaceAt(prefillerAt); err != nil {
		t.Fatal(err)
	}
	return g
}

// Each rank of a data-parallel group binds its own side channel, the base port plus its index, as
// vLLM binds each replica's (p2p/manager.py:361-362@3b3ffc97); the group answers at every rank's
// address, rank 0's first, and SetPeerAddr moves them together (inference-sim#2926).
func TestADPGroupAnswersAtEachRanksPort(t *testing.T) {
	g := p2pGroup(t, 5720)
	addrs := func() []string {
		var out []string
		for _, a := range g.PeerAddrs() {
			out = append(out, a.Addr)
		}
		return out
	}
	if got := strings.Join(addrs(), " "); got != "localhost:5720 localhost:5721" || g.PeerAddr() != "localhost:5720" {
		t.Fatalf("the group answers at %q (PeerAddr %q), want localhost:5720 and localhost:5721", got, g.PeerAddr())
	}
	if err := g.SetPeerAddr("node-3:6000"); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(addrs(), " "); got != "node-3:6000 node-3:6001" {
		t.Errorf("after SetPeerAddr the group answers at %q, want node-3:6000 and node-3:6001", got)
	}
	if err := g.SetPeerAddr("node-3:65535"); err == nil {
		t.Error("SetPeerAddr took a base port that leaves rank 1 no port")
	}
}

// A P/D decoder loads its prompt from rank 1 of a data-parallel prefiller (inference-sim#2926). The
// prefill runs on rank 1, whose p2p tier parks its stores; the decoder fetches from rank 1's address,
// the base port plus 1, as the simulator names it (PeerAddrOf). The group delivers the decoder's
// messages to rank 1, runs rank 1's poll rounds, answers from rank 1's address and reports each chunk
// as a WRITE that rank 1 prices. Before, the group ran no rank's round, answered at no address and
// stated no WRITE's bytes, so the decoder's fetch was never served.
func TestADPGroupRankServesAP2PFetchAtItsOwnAddress(t *testing.T) {
	g := p2pGroup(t, 5720)
	d := p2pEngine(t, 5731, decoderAt)
	w := newP2PWorld(t, g, d)
	w.each = reportsEveryWrite(t, w, g)
	w.placeAll(prefillerAt, decoderAt)
	if err := g.AddToEndpoint(1, kvParams(req("p1", 96, 1), `{"remote_decoder":{"kv_request_id":"kv1"}}`), 0); err != nil {
		t.Fatal(err)
	}
	w.add(0, 1, kvParams(req("d1", 100, 2), `{"remote_prefiller":{"remote_host":"localhost","remote_port":5721,"kv_request_id":"kv1"}}`))
	w.run(10_000_000)

	if _, ok := w.nodes[1].finished["d1"]; !ok {
		t.Fatal("the decoder's request did not finish")
	}
	// The prefill has finished; the group still names the rank that holds its KV, once.
	if got := g.PeerAddrOf("p1"); got != "localhost:5721" {
		t.Errorf("PeerAddrOf(p1) after its prefill = %q, want rank 1's localhost:5721", got)
	}
	if got := g.PeerAddrOf("p1"); got != "" {
		t.Errorf("PeerAddrOf(p1) asked again = %q, want \"\": the group forgets it once asked", got)
	}
	if got := w.nodes[1].first["d1"]; got != 4 {
		t.Errorf("the decoder's first step computed %d tokens of d1, want the 4 past the prompt it loaded", got)
	}
	answered := false
	for _, m := range w.sent {
		if m.To == "localhost:5731" {
			if m.From != "localhost:5721" {
				t.Errorf("the decoder was sent a message from %q, want only rank 1's localhost:5721", m.From)
			}
			answered = true
		}
	}
	if !answered {
		t.Error("no rank of the group sent the decoder a message")
	}
	moved, bytes := 0, int64(0)
	for _, s := range w.writes() {
		if !s.ok {
			t.Fatalf("the group stated no bytes for its WRITE %+v", s.tr)
		}
		if s.tr.Request != "kv1" || s.tr.Move.To != decoderAt {
			t.Errorf("WRITE %+v, want one for kv1 to the decoder's endpoint", s.tr)
		}
		moved += s.tr.Tokens
		bytes += s.bytes
	}
	if moved != 96 || bytes != 96/16*4096 {
		t.Errorf("the WRITEs moved %d tokens and %d bytes, want the prompt's 96 and 6 chunks of 4096", moved, bytes)
	}
}

// The group keeps the laws of engine.Peered and engine.PeerAddressed (enginetest.CheckPeered) for a
// script that reaches both of its ranks.
func TestADPGroupKeepsThePeerLaws(t *testing.T) {
	const from = "localhost:5741"
	connect := encodeP2PMsg(kvtier.P2PMsg{Type: "connect", PeerID: from, AgentMetadata: []byte("agent"), BlockLen: 4096,
		NumBlocks: 200})
	var script []enginetest.PeerStep
	for i, to := range []string{"localhost:5720", "localhost:5721"} {
		script = append(script, enginetest.PeerStep{At: engine.Time(10 * (i + 1)), Msg: engine.PeerMessage{From: from, To: to,
			Seq: uint64(i + 1), Bytes: int64(len(connect)), Payload: connect}})
	}
	if err := enginetest.CheckPeered(func() (engine.Engine, error) { return p2pGroup(t, 5720), nil }, script); err != nil {
		t.Fatal(err)
	}
}

// The ranks of one group are peers of one another (inference-sim#2926): a request on rank 0 fetches a
// prompt that a request on rank 1 left in rank 1's CPU tier, from rank 1's address, and each chunk
// crosses as a WRITE from rank 1 to rank 0, which rank 1 can address because the group told each rank
// where the others sit. As between two engines, the request that opens the session MISSes and the
// next one fetches (TestAP2PConsumerFetchesAPromptFromTheProducersCPUTier).
func TestTheRanksOfADPGroupFetchFromOneAnother(t *testing.T) {
	g := p2pGroup(t, 5720)
	w := newP2PWorld(t, g)
	w.each = reportsEveryWrite(t, w, g)
	fromRank1 := func(id string) string {
		return `{"remote_kv_source":{"remote_host":"localhost","remote_port":5721,"kv_request_id":"` + id + `"}}`
	}
	w.addTo(0, 0, 1, req("a1", 96, 2))
	w.addTo(400_000, 0, 0, kvParams(req("w01", 48, 1), fromRank1("kvw")))
	w.addTo(3_000_000, 0, 0, kvParams(req("b1", 100, 2), fromRank1("kvs")))
	w.run(10_000_000)

	if _, ok := w.nodes[0].finished["b1"]; !ok {
		t.Fatal("rank 0's request did not finish")
	}
	if got := w.nodes[0].first["b1"]; got != 4 {
		t.Errorf("rank 0's first step computed %d tokens of b1, want the 4 past the prompt rank 1 holds", got)
	}
	moved := 0
	for _, s := range w.writes() {
		if s.tr.Request != "kvs" || s.tr.Move.To != prefillerAt {
			t.Errorf("WRITE %+v, want one for kvs to rank 0's endpoint", s.tr)
		}
		moved += s.tr.Tokens
	}
	if moved != 96 {
		t.Errorf("rank 1 wrote %d tokens, want a1's 96", moved)
	}
}

// The group asks for each rank's poll rounds as an engine asks for its tier's
// (TestTheEngineAsksForPollWakesOnlyWhileTheTierHasWork). An idle group asks for none. With a 0.5 ms
// poll interval, after a forward pass the round that fell due during it is due one interval after the
// step's end, as Engine.Complete arms it: not at once, and before the group's own 1 ms idle poll. With
// a 50 µs interval, a group whose rank 1 waits on a prefiller wakes for the round due 50 µs after its
// schedule, before its dummy batch ends at 100 µs.
func TestADPGroupWakesForItsRanksPollRounds(t *testing.T) {
	g := p2pGroupPolled(t, "0.0005")
	if at, ok := g.NextWake(0); ok {
		t.Fatalf("an idle group wakes at %d", at)
	}
	if err := g.AddToEndpoint(1, kvParams(req("d1", 100, 2), fromPrefiller("kv1")), 100); err != nil {
		t.Fatal(err)
	}
	if err := g.AddToEndpoint(0, req("a1", 96, 2), 100); err != nil {
		t.Fatal(err)
	}
	b, err := g.Schedule(100)
	if err != nil {
		t.Fatal(err)
	}
	if b.Empty() {
		t.Fatal("rank 0's request ran no forward pass")
	}
	end := engine.Time(5000)
	if _, err := g.Complete(b.ID, engine.Outcome{}, end); err != nil {
		t.Fatal(err)
	}
	if at, ok := g.NextWake(end); !ok || at != end+500 {
		t.Errorf("after a step ending at %d the group wakes at %d (%v), want %d: one poll interval after the step", end, at, ok, end+500)
	}
	g2 := p2pGroupPolled(t, "0.00005")
	if err := g2.AddToEndpoint(1, kvParams(req("d1", 100, 2), fromPrefiller("kv1")), 100); err != nil {
		t.Fatal(err)
	}
	if _, err := g2.Schedule(100); err != nil {
		t.Fatal(err)
	}
	if at, ok := g2.NextWake(100); !ok || at != 150 {
		t.Errorf("a group whose rank waits on a prefiller wakes at %d (%v), want 150: the round due 50 µs later", at, ok)
	}
}

// p2pGroupPolled is p2pGroup with the tiers' poll interval.
func p2pGroupPolled(t *testing.T, interval string) *DPGroup {
	t.Helper()
	eng, err := build(t, "data_parallel_size: 2\ndata_parallel_external_lb: true\n"+
		strings.Replace(p2pTier(5720, ""), "bytes_per_block", "tier_poll_interval_s: "+interval+", bytes_per_block", 1))()
	if err != nil {
		t.Fatal(err)
	}
	g := eng.(*DPGroup)
	if err := g.PlaceAt(prefillerAt); err != nil {
		t.Fatal(err)
	}
	return g
}

// Each rank's secondary tiers read the instant of every Schedule and Complete, as an engine's do
// (Engine.Schedule, Engine.Complete): the tiering manager times its jobs and deferred releases by that
// clock. Before, a group passed it neither, so a rank's tiers kept the instant of its last Add or
// TransferDone (Engine.TransferDone ticks them; Engine.Add does not).
func TestADPGroupsRanksTiersTakeEachSchedulesAndCompletesInstant(t *testing.T) {
	g := p2pGroup(t, 5720)
	if err := g.AddToEndpoint(0, req("a1", 96, 2), 100); err != nil {
		t.Fatal(err)
	}
	clocks := func() []engine.Time {
		var out []engine.Time
		for _, r := range g.ranks {
			out = append(out, r.e.off.tiers.now)
		}
		return out
	}
	b, err := g.Schedule(300)
	if err != nil {
		t.Fatal(err)
	}
	if got := clocks(); got[0] != 300 || got[1] != 300 {
		t.Errorf("after Schedule(300) the ranks' tier clocks are %v, want 300 each", got)
	}
	if _, err := g.Complete(b.ID, engine.Outcome{}, 900); err != nil {
		t.Fatal(err)
	}
	if got := clocks(); got[0] != 900 || got[1] != 900 {
		t.Errorf("after Complete at 900 the ranks' tier clocks are %v, want 900 each", got)
	}
}

// The ranks learn where the others sit whenever the group moves or is re-addressed, in either order, as
// a host does both before the first Schedule: placed on node 1 and given new ports, rank 1 still fetches
// for rank 0 at rank 0's new address and writes to rank 0's new endpoint. Without the placement after
// SetPeerAddr, rank 1 did not know rank 0's new address and refused the WRITE; without the one after
// SetPlacement, it wrote to rank 0's old endpoint.
func TestTheRanksOfADPGroupLearnWhereTheOthersAreAfterAMoveAndANewAddress(t *testing.T) {
	for _, moveFirst := range []bool{false, true} {
		t.Run(fmt.Sprintf("moved first=%t", moveFirst), func(t *testing.T) {
			eng, err := build(t, "data_parallel_size: 2\ndata_parallel_external_lb: true\n"+p2pTier(5720, ""))()
			if err != nil {
				t.Fatal(err)
			}
			g := eng.(*DPGroup)
			move := func() {
				if err := g.PlaceAt(decoderAt); err != nil {
					t.Fatal(err)
				}
			}
			readdress := func() {
				if err := g.SetPeerAddr("localhost:5760"); err != nil {
					t.Fatal(err)
				}
			}
			if moveFirst {
				move()
				readdress()
			} else {
				readdress()
				move()
			}
			w := newP2PWorld(t, g)
			fromRank1 := func(id string) string {
				return `{"remote_kv_source":{"remote_host":"localhost","remote_port":5761,"kv_request_id":"` + id + `"}}`
			}
			w.addTo(0, 0, 1, req("a1", 96, 2))
			w.addTo(400_000, 0, 0, kvParams(req("w01", 48, 1), fromRank1("kvw")))
			w.addTo(3_000_000, 0, 0, kvParams(req("b1", 100, 2), fromRank1("kvs")))
			w.run(10_000_000)
			if got := w.nodes[0].first["b1"]; got != 4 {
				t.Errorf("rank 0's first step computed %d tokens of b1, want the 4 past the prompt rank 1 holds", got)
			}
			if len(w.writes()) == 0 {
				t.Fatal("rank 1 wrote nothing to rank 0")
			}
			for _, s := range w.writes() {
				if s.tr.Move.To != decoderAt {
					t.Errorf("WRITE ends at %+v, want rank 0's endpoint after the move, %+v", s.tr.Move.To, decoderAt)
				}
			}
		})
	}
}
