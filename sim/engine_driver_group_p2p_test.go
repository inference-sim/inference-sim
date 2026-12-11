// Original to this repository: inference-sim#2926. A vLLM data-parallel group whose ranks each run a
// CPU tier beside a p2p secondary tier. vLLM gives every DP replica its own p2p tier and side
// channel (vllm/v1/kv_offload/tiering/p2p/manager.py:285-287, 361-362@3b3ffc97), and each rank's tier-poll
// thread runs its rounds. The group must run each rank's rounds as Engine.Schedule runs its one tier's;
// before, it ran none, the ranks' tiers kept work that never advanced, and the group polled for ever.

package sim

import (
	"fmt"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm/dprankview"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"
)

// p2pDPGroup builds a dp-rank vLLM group, external or internal, whose every rank runs a CPU tier and a
// p2p tier on the base port 5710, at a fixed step price.
func p2pDPGroup(t *testing.T, dp int, external, async bool) *vllm.DPGroup {
	t.Helper()
	src := fmt.Sprintf("block_size: 16\nmax_num_seqs: 8\nmax_num_batched_tokens: 256\nmax_model_len: 160\n"+
		"num_gpu_blocks: 12\nasync_scheduling: %t\npipeline_parallel_size: 1\n"+
		"enable_prefix_caching: true\ndata_parallel_size: %d\ndata_parallel_external_lb: %t\n"+
		"placement: {hardware: H100, tensor: 1, ranks_per_node: 8, nodes: 1}\n"+
		"kv_offload: {connector: OffloadingConnector, spec: TieringOffloadingSpec, cpu_bytes: 819200, bytes_per_block: 4096, "+
		"secondary_tiers: [{type: p2p, port: 5710}]}\n", async, dp, external)
	var n yaml.Node
	if err := yaml.Unmarshal([]byte(src), &n); err != nil {
		t.Fatal(err)
	}
	f := vllm.Factory{Pricer: func(engine.Spec) (vllm.Pricer, error) { return vllm.FixedPricer(100), nil }}
	eng, err := f.New(engine.Spec{Kind: vllm.Kind, UpstreamVersion: vllm.Version, Config: *n.Content[0]})
	if err != nil {
		t.Fatalf("building the dp=%d group with a p2p tier: %v", dp, err)
	}
	g, ok := eng.(*vllm.DPGroup)
	if !ok {
		t.Fatalf("built %T, want a *DPGroup", eng)
	}
	return g
}

// p2pDPRequests are n distinct prompts, one every 3 ms.
func p2pDPRequests(n int) []*Request {
	var reqs []*Request
	for i := range n {
		in := make([]TokenID, 0, 97)
		for k := 0; k < 96; k++ {
			in = append(in, TokenID(100000*(i+1)+k))
		}
		r := &Request{ID: fmt.Sprintf("r%d", i), InputTokens: in, OutputTokens: tokens(3), ArrivalTime: int64(i) * 3000}
		r.MaxOutputLen = len(r.OutputTokens)
		reqs = append(reqs, r)
	}
	return reqs
}

// TestDPGroup_P2PTierDrains pins inference-sim#2926: a dp-2 vLLM group with a p2p tier under async
// scheduling serves every request and then stops asking to be stepped, under internal balancing (one
// driver over the group) and external balancing (a driver per rank, rank 0's leading). Before the fix
// the group ran no rank's p2p round, every request completed, and the group polled idle for ever:
// the progress watchdog (SIM-7, set low here) failed the run.
func TestDPGroup_P2PTierDrains(t *testing.T) {
	for _, external := range []bool{false, true} {
		t.Run(fmt.Sprintf("external=%t", external), func(t *testing.T) {
			const dp = 2
			g := p2pDPGroup(t, dp, external, true)
			cfg := EngineDriverConfig{Horizon: 1 << 60, StallSteps: 10_000, Environment: tierEnv(100)}
			var drivers []*EngineDriver
			if external {
				for _, v := range dprankview.NewEndpointViews(g) {
					drivers = append(drivers, NewEngineDriver(v, cfg))
				}
				for k := range drivers {
					drivers[k].JoinGroup(drivers[0], k)
				}
			} else {
				drivers = []*EngineDriver{NewEngineDriver(g, cfg)}
			}
			reqs := p2pDPRequests(10)
			for i, r := range reqs {
				drivers[i%len(drivers)].InjectArrivalAt(r, r.ArrivalTime)
			}
			pumpGroup(drivers, 1_000_000)
			for k, d := range drivers {
				if err := d.StallErr(); err != nil {
					t.Fatalf("driver %d: %v", k, err)
				}
				if d.HasPendingEvents() {
					t.Errorf("driver %d still has events at %d µs: the group did not stop asking to be stepped", k, d.PeekNextEventTime())
				}
			}
			for _, r := range reqs {
				if r.State != StateCompleted {
					t.Errorf("request %s ended %q, not completed", r.ID, r.State)
				}
			}
		})
	}
}

// writeLog records what a group's engines were told of a peer WRITE.
type writeLog struct{ done []bool }

// writingView is a rank view of an external group whose rank's p2p tier states the bytes of WRITE
// 2001 and records its end. As the leader's view, its first lockstep step that runs a request also
// starts WRITE 2001 for request "b", which rank 1 holds.
type writingView struct {
	engine.Engine
	leads   bool
	started bool
	log     *writeLog
}

func (v *writingView) StepDue(now engine.Time) bool {
	return v.Engine.(interface{ StepDue(engine.Time) bool }).StepDue(now)
}
func (v *writingView) LockstepSteps() (int, int) {
	return v.Engine.(interface{ LockstepSteps() (int, int) }).LockstepSteps()
}
func (v *writingView) LastActive() []bool {
	return v.Engine.(interface{ LastActive() []bool }).LastActive()
}

func (v *writingView) Schedule(now engine.Time) (engine.Batch, error) {
	b, err := v.Engine.Schedule(now)
	if err != nil || b.Empty() || !v.leads || v.started {
		return b, err
	}
	v.started = true
	b.TransfersStarted = append(b.TransfersStarted, engine.Transfer{ID: 2001, Request: "b", Kind: engine.TransferStore,
		Tokens: 16, Blocks: 1, Move: plan.Transfer{Tokens: units.Tokens(16), Kind: plan.TransferPeer}})
	return b, nil
}

func (v *writingView) PeerWriteBytes(t engine.Transfer) (int64, bool) {
	return writeBytes, t.ID == 2001
}

// Plan implements engine.Planned, for the WRITE's pricing.
func (v *writingView) Plan() plan.PoolPlan { return tierPlan() }

func (v *writingView) TransferDone(id engine.TransferID, ok bool, now engine.Time) error {
	if id == 2001 {
		v.log.done = append(v.log.done, ok)
		return nil
	}
	return v.Engine.TransferDone(id, ok, now)
}

// A peer WRITE an external group's step starts for a request rank 1 holds is started on rank 1's
// driver, so when the request ends first (an eviction here) rank 1's abandon path ends it: the engine
// hears the WRITE failed, once, and its later landing is not reported (inference-sim#2926, and the
// review note on #2925). On the leader's driver, where every group transfer that is not a pull
// started, rank 1's eviction did not see it and the landing was reported as a success.
func TestDPGroup_APeerWriteForARanksRequestStartsOnThatRanksDriver(t *testing.T) {
	const dp = 2
	g := externalDPGroupEngine(t, dp)
	log := &writeLog{}
	var drivers []*EngineDriver
	priced := map[int]bool{}
	for k, v := range dprankview.NewEndpointViews(g) {
		d := NewEngineDriver(&writingView{Engine: v, leads: k == 0, log: log}, EngineDriverConfig{Horizon: 1 << 60, Environment: peerEnv(50)})
		rank := k
		d.OnPeerWritePriced = func(engine.TransferID, string, kernel.TransferDemand, int64) { priced[rank] = true }
		drivers = append(drivers, d)
	}
	for k := range drivers {
		drivers[k].JoinGroup(drivers[0], k)
	}
	a := &Request{ID: "a", InputTokens: tokens(20), OutputTokens: tokens(40)}
	b := &Request{ID: "b", InputTokens: tokens(20), OutputTokens: tokens(40)}
	a.MaxOutputLen, b.MaxOutputLen = len(a.OutputTokens), len(b.OutputTokens)
	drivers[0].InjectArrival(a)
	drivers[1].InjectArrival(b)
	for range 10_000 {
		if priced[0] || priced[1] {
			break
		}
		pumpGroup(drivers, 1)
	}
	if !priced[1] || priced[0] {
		t.Fatalf("the WRITE for rank 1's request was priced on drivers %v, want rank 1's alone", priced)
	}
	if !drivers[1].Evict(b, drivers[1].Clock) {
		t.Fatal("rank 1's driver did not hold b")
	}
	drivers[1].PeerWriteLanded(2001, drivers[1].Clock+50)
	if len(log.done) != 1 || log.done[0] {
		t.Errorf("the engine heard the WRITE end %v, want once, failed, when its request was evicted", log.done)
	}
}

// chattyView is a rank view of an external group whose rank answers at addr. As the leader's view,
// its second lockstep step that runs a request queues a message on the member's rank (to "far:1"), as
// a rank's p2p round in a step the leader runs would.
type chattyView struct {
	engine.Engine
	addr   string
	member *chattyView
	out    []engine.PeerMessage
	steps  int
}

func (v *chattyView) StepDue(now engine.Time) bool {
	return v.Engine.(interface{ StepDue(engine.Time) bool }).StepDue(now)
}
func (v *chattyView) LockstepSteps() (int, int) {
	return v.Engine.(interface{ LockstepSteps() (int, int) }).LockstepSteps()
}
func (v *chattyView) LastActive() []bool {
	return v.Engine.(interface{ LastActive() []bool }).LastActive()
}
func (v *chattyView) PeerAddr() string                              { return v.addr }
func (v *chattyView) Deliver(engine.PeerMessage, engine.Time) error { return nil }
func (v *chattyView) Outbox() []engine.PeerMessage {
	o := v.out
	v.out = nil
	return o
}

func (v *chattyView) Schedule(now engine.Time) (engine.Batch, error) {
	b, err := v.Engine.Schedule(now)
	if err != nil || b.Empty() || v.member == nil {
		return b, err
	}
	if v.steps++; v.steps == 2 {
		v.member.out = append(v.member.out, engine.PeerMessage{From: v.member.addr, To: "far:1", Seq: 1, Bytes: 8})
	}
	return b, nil
}

// A message a group step queues on a member's rank is sent at that step's instant, through the
// member's driver, as every driver sends its engine's after each call (inference-sim#2926). The step
// here is the leader's second, which its own step-end event runs at 100 µs, with no event of the
// member's then. Before, the message waited in the member rank's outbox until the member's driver
// ran an event of its own, here none.
func TestDPGroup_AMembersPeerMessageLeavesAtTheGroupStepThatQueuedIt(t *testing.T) {
	g := externalDPGroupEngine(t, 2)
	views := dprankview.NewEndpointViews(g)
	member := &chattyView{Engine: views[1], addr: "rank:1"}
	leader := &chattyView{Engine: views[0], addr: "rank:0", member: member}
	routers := []*recordingRouter{{}, {}}
	var drivers []*EngineDriver
	for k, e := range []engine.Engine{leader, member} {
		d := NewEngineDriver(e, EngineDriverConfig{Horizon: 1 << 60})
		d.SetPeerRouter(routers[k])
		drivers = append(drivers, d)
	}
	for k := range drivers {
		drivers[k].JoinGroup(drivers[0], k)
	}
	a := &Request{ID: "a", InputTokens: tokens(8), OutputTokens: tokens(4)}
	a.MaxOutputLen = len(a.OutputTokens)
	drivers[0].InjectArrivalAt(a, 0)
	pumpGroup(drivers, 1000)
	if len(routers[1].sent) != 1 || routers[1].sent[0].m.From != "rank:1" {
		t.Fatalf("the member's driver sent %+v, want the one message its rank queued", routers[1].sent)
	}
	if at := routers[1].sent[0].now; at != 100 {
		t.Errorf("the member rank's message left at %d, want 100, the leader's step that queued it", at)
	}
}
