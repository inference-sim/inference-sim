package cluster

import (
	"fmt"
	"strconv"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/enginetest"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

	"github.com/inference-sim/inference-sim/sim"
)

// talker is a FIFO that is engine.Peered: its first batch that runs a request queues one message
// to the next engine's address and one to an address nobody has, each carrying the tick it was sent
// at, and it records the ticks messages reach it and the places it was told peers sit.
type talker struct {
	*enginetest.FIFO
	addr, next string
	started    bool
	seq        uint64
	outbox     []engine.PeerMessage
	arrivals   *[]arrival
	placed     map[string]plan.Endpoint
}

type arrival struct {
	to, from string
	sentAt   int64
	at       engine.Time
}

func (e *talker) Schedule(now engine.Time) (engine.Batch, error) {
	b, err := e.FIFO.Schedule(now)
	if err != nil || b.Empty() || e.started {
		return b, err
	}
	e.started = true
	for _, to := range []string{e.next, "ghost:9"} {
		e.seq++
		e.outbox = append(e.outbox, engine.PeerMessage{From: e.addr, To: to, Seq: e.seq, Bytes: 8,
			Payload: []byte(strconv.FormatInt(int64(now), 10))})
	}
	return b, nil
}

func (e *talker) PeerAddr() string { return e.addr }
func (e *talker) Outbox() []engine.PeerMessage {
	o := e.outbox
	e.outbox = nil
	return o
}
func (e *talker) Deliver(m engine.PeerMessage, now engine.Time) error {
	sent, _ := strconv.ParseInt(string(m.Payload), 10, 64)
	*e.arrivals = append(*e.arrivals, arrival{to: e.addr, from: m.From, sentAt: sent, at: now})
	return nil
}
func (e *talker) PlacePeer(addr string, at plan.Endpoint) error {
	e.placed[addr] = at
	return nil
}

func runTalkers(t *testing.T, latency int64) (*ClusterSimulator, []arrival, []*talker) {
	t.Helper()
	var arrivals []arrival
	var engines []*talker
	cfg := newTestDeploymentConfig(2)
	cfg.PeerMessageLatency = latency
	cfg.PeerEndpoint = func(id InstanceID) plan.Endpoint { return plan.Endpoint{Node: len(string(id)) % 3} }
	cfg.NewEngine = func(index int, _ sim.InstanceConfig) (*sim.EngineDriver, error) {
		fifo, err := enginetest.NewFIFO(enginetest.FIFOConfig{MaxRunning: 1, TokenBudget: 64, InFlight: 1, StepBaseUs: 10})
		if err != nil {
			return nil, err
		}
		eng := &talker{FIFO: fifo, addr: fmt.Sprintf("host%d:7000", index), next: fmt.Sprintf("host%d:7000", 1-index),
			arrivals: &arrivals, placed: map[string]plan.Endpoint{}}
		engines = append(engines, eng)
		return sim.NewEngineDriver(eng, sim.EngineDriverConfig{Horizon: 1 << 40}), nil
	}
	var reqs []*sim.Request
	for i := 0; i < 4; i++ {
		reqs = append(reqs, &sim.Request{ID: string(rune('a' + i)), ArrivalTime: int64(i), InputTokens: make([]sim.TokenID, 16),
			OutputTokens: make([]sim.TokenID, 1), State: sim.StateQueued})
	}
	cs := newTestCluster(cfg, NewSliceRequestSource(reqs), nil)
	mustRun(t, cs)
	return cs, arrivals, engines
}

// A peer message arrives after the stated latency, the message to an address nobody has is dropped
// and counted without being delivered, and every message sent is either delivered or dropped.
func TestPeerMessagesArriveAfterTheStatedLatencyAndUnknownAddressesAreDropped(t *testing.T) {
	cs, arrivals, engines := runTalkers(t, 250)
	if len(arrivals) == 0 {
		t.Fatal("no peer message was delivered")
	}
	for _, a := range arrivals {
		if int64(a.at) != a.sentAt+250 {
			t.Errorf("message %s -> %s sent at %d arrived at %d, want %d", a.from, a.to, a.sentAt, a.at, a.sentAt+250)
		}
	}
	ps := cs.PeerStats()
	sent, delivered, dropped := ps.Sent, ps.Delivered, ps.Dropped
	started := 0
	for _, e := range engines {
		if e.started {
			started++
		}
	}
	if sent != 2*started || delivered != len(arrivals) || dropped != started || sent != delivered+dropped {
		t.Errorf("sent %d, delivered %d, dropped %d for %d talking engines and %d arrivals", sent, delivered, dropped, started, len(arrivals))
	}
}

// Every engine is told where every other engine sits, before it runs, in the pool numbering the
// cluster's PeerEndpoint gives.
func TestPeersArePlacedBothWaysBeforeTheRun(t *testing.T) {
	_, _, engines := runTalkers(t, 0)
	if len(engines) != 2 {
		t.Fatalf("%d engines built, want 2", len(engines))
	}
	for i, e := range engines {
		other := engines[1-i].addr
		if _, ok := e.placed[other]; !ok {
			t.Errorf("engine %s was not told where %s sits (placed %v)", e.addr, other, e.placed)
		}
		if _, ok := e.placed[e.addr]; ok {
			t.Errorf("engine %s was told where it sits itself", e.addr)
		}
	}
}

// addressed is a talker that takes an address (SetPeerAddr), as the vLLM engine's engine does.
type addressed struct {
	*talker
	scheduled bool
	setAfter  *bool
}

// Schedule runs the FIFO without the talker's messages: this engine only takes an address.
func (e *addressed) Schedule(now engine.Time) (engine.Batch, error) {
	e.scheduled = true
	return e.FIFO.Schedule(now)
}

func (e *addressed) SetPeerAddr(a string) error {
	if e.scheduled {
		*e.setAfter = true
	}
	e.addr = a
	return nil
}

// Every Peered instance is given "<its node's hostname>:<port + index on the node>" before any
// Schedule: two instances of one node get distinct addresses, an instance of another node starts its
// ports again, and each engine places its peers by the addresses the peers now have.
func TestPeerAddressesAreTheNodeHostnameAndAPortPerInstanceOnTheNode(t *testing.T) {
	var engines []*addressed
	late := false
	cfg := newTestDeploymentConfig(3)
	cfg.PeerEndpoint = func(id InstanceID) plan.Endpoint { return plan.Endpoint{} }
	cfg.ScenarioEndpointTopology = StaticEndpointTopology(map[InstanceID]EndpointTopology{
		"instance_0": {Hostname: "blis-node-3", NodeCount: 1}, "instance_1": {Hostname: "blis-node-3", NodeCount: 1},
		"instance_2": {Hostname: "blis-node-5", NodeCount: 1}})
	cfg.NewEngine = func(index int, _ sim.InstanceConfig) (*sim.EngineDriver, error) {
		fifo, err := enginetest.NewFIFO(enginetest.FIFOConfig{MaxRunning: 1, TokenBudget: 64, InFlight: 1, StepBaseUs: 10})
		if err != nil {
			return nil, err
		}
		eng := &addressed{talker: &talker{FIFO: fifo, addr: "stated:5710", arrivals: new([]arrival),
			placed: map[string]plan.Endpoint{}}, setAfter: &late}
		engines = append(engines, eng)
		return sim.NewEngineDriver(eng, sim.EngineDriverConfig{Horizon: 1 << 40}), nil
	}
	reqs := []*sim.Request{{ID: "a", InputTokens: make([]sim.TokenID, 16), OutputTokens: make([]sim.TokenID, 1), State: sim.StateQueued}}
	mustRun(t, newTestCluster(cfg, NewSliceRequestSource(reqs), nil))
	want := []string{"blis-node-3:5710", "blis-node-3:5711", "blis-node-5:5710"}
	for i, e := range engines {
		if e.addr != want[i] {
			t.Errorf("instance_%d has the address %q, want %q", i, e.addr, want[i])
		}
		for j, other := range engines {
			if _, ok := e.placed[other.addr]; ok == (i == j) {
				t.Errorf("instance_%d placed %q = %t; it must place every other instance by its new address and not itself (placed %v)",
					i, other.addr, ok, e.placed)
			}
			_ = j
		}
	}
	if late {
		t.Error("an address was set after the engine's first Schedule")
	}
}

// Two instances with no single hostname (each spans more than one node, so EndpointTopology.Hostname
// is "", as a TP16 pool on 8-GPU nodes has) and the identical stated address, as one sweep-level
// offload: block gives every pool, still get distinct addresses: the port counts up on the stated
// host instead of panicking on the collision (inference-sim/inference-sim#2688).
func TestPeerAddressesWithNoHostnameDisambiguateOnTheStatedHost(t *testing.T) {
	var engines []*addressed
	cfg := newTestDeploymentConfig(2)
	cfg.PeerEndpoint = func(id InstanceID) plan.Endpoint { return plan.Endpoint{} }
	cfg.ScenarioEndpointTopology = StaticEndpointTopology(map[InstanceID]EndpointTopology{
		"instance_0": {NodeCount: 2}, "instance_1": {NodeCount: 2}})
	cfg.NewEngine = func(index int, _ sim.InstanceConfig) (*sim.EngineDriver, error) {
		fifo, err := enginetest.NewFIFO(enginetest.FIFOConfig{MaxRunning: 1, TokenBudget: 64, InFlight: 1, StepBaseUs: 10})
		if err != nil {
			return nil, err
		}
		eng := &addressed{talker: &talker{FIFO: fifo, addr: "localhost:5710", arrivals: new([]arrival),
			placed: map[string]plan.Endpoint{}}, setAfter: new(bool)}
		engines = append(engines, eng)
		return sim.NewEngineDriver(eng, sim.EngineDriverConfig{Horizon: 1 << 40}), nil
	}
	reqs := []*sim.Request{{ID: "a", InputTokens: make([]sim.TokenID, 16), OutputTokens: make([]sim.TokenID, 1), State: sim.StateQueued}}
	mustRun(t, newTestCluster(cfg, NewSliceRequestSource(reqs), nil))
	want := []string{"localhost:5710", "localhost:5711"}
	for i, e := range engines {
		if e.addr != want[i] {
			t.Errorf("instance_%d has the address %q, want %q", i, e.addr, want[i])
		}
	}
	if engines[0].addr == engines[1].addr {
		t.Fatalf("both hostless instances have the same address %q", engines[0].addr)
	}
}

// grouped is an engine that answers at one address for each of its two ranks (engine.PeerAddressed),
// as a data-parallel group whose ranks each bind a side channel does (inference-sim#2926): a host's
// SetPeerAddr gives rank i the port plus i, and rank 1 states its own endpoint. Its first batch that
// runs a request sends one message from rank 1's address to the next engine.
type grouped struct {
	*addressed
	ranks    []string
	rank1At  plan.Endpoint
	servedBy map[string]int
}

func (e *grouped) SetPeerAddr(a string) error {
	host, port, _ := strings.Cut(a, ":")
	n, _ := strconv.Atoi(port)
	e.ranks = []string{a, fmt.Sprintf("%s:%d", host, n+1)}
	return e.addressed.SetPeerAddr(a)
}

func (e *grouped) PeerAddrs() []engine.PeerAddress {
	at := e.rank1At
	return []engine.PeerAddress{{Addr: e.ranks[0]}, {Addr: e.ranks[1], At: &at}}
}

func (e *grouped) PeerAddrOf(id string) string {
	if r, ok := e.servedBy[id]; ok {
		return e.ranks[r]
	}
	return ""
}

func (e *grouped) Schedule(now engine.Time) (engine.Batch, error) {
	b, err := e.addressed.Schedule(now)
	if err != nil || b.Empty() || e.started {
		return b, err
	}
	e.started = true
	e.seq++
	e.outbox = append(e.outbox, engine.PeerMessage{From: e.ranks[1], To: e.next, Seq: e.seq, Bytes: 8,
		Payload: []byte(strconv.FormatInt(int64(now), 10))})
	return b, nil
}

func (e *grouped) Deliver(m engine.PeerMessage, now engine.Time) error {
	if m.To != e.ranks[0] && m.To != e.ranks[1] {
		return fmt.Errorf("grouped: %q is none of my addresses", m.To)
	}
	*e.arrivals = append(*e.arrivals, arrival{to: m.To, from: m.From, at: now})
	return nil
}

// chatty is an addressed engine that talks: its first batch that runs a request sends one message
// to the next engine and one to an address nobody has, as a talker's does.
type chatty struct{ *addressed }

func (e *chatty) Schedule(now engine.Time) (engine.Batch, error) { return e.talker.Schedule(now) }

// An instance that answers at several addresses, one per rank, takes a port for each on its node; it
// is reachable at each, every other instance places each at the endpoint its rank states (or the
// instance's own), and a P/D p2p decode names the address of the rank that computed the prefill
// (inference-sim#2926). The next instance on the node takes the port after the group's last.
func TestAnInstanceWithAnAddressPerRankTakesAPortForEachAndIsReachedAtEach(t *testing.T) {
	var arrivals []arrival
	var group *grouped
	var plain *addressed
	cfg := newTestDeploymentConfig(2)
	cfg.PeerEndpoint = func(id InstanceID) plan.Endpoint { return plan.Endpoint{Node: 2} }
	cfg.ScenarioEndpointTopology = StaticEndpointTopology(map[InstanceID]EndpointTopology{
		"instance_0": {Hostname: "blis-node-3", NodeCount: 1}, "instance_1": {Hostname: "blis-node-3", NodeCount: 1}})
	cfg.NewEngine = func(index int, _ sim.InstanceConfig) (*sim.EngineDriver, error) {
		fifo, err := enginetest.NewFIFO(enginetest.FIFOConfig{MaxRunning: 1, TokenBudget: 64, InFlight: 1, StepBaseUs: 10})
		if err != nil {
			return nil, err
		}
		a := &addressed{talker: &talker{FIFO: fifo, addr: "stated:5710", arrivals: &arrivals, placed: map[string]plan.Endpoint{}},
			setAfter: new(bool)}
		if index == 0 {
			group = &grouped{addressed: a, ranks: []string{"stated:5710", "stated:5711"}, rank1At: plan.Endpoint{Node: 4},
				servedBy: map[string]int{"p1": 1}}
			group.next = "blis-node-3:5712"
			return sim.NewEngineDriver(group, sim.EngineDriverConfig{Horizon: 1 << 40}), nil
		}
		plain = a
		a.next = "blis-node-3:5711"
		return sim.NewEngineDriver(&chatty{addressed: a}, sim.EngineDriverConfig{Horizon: 1 << 40}), nil
	}
	var reqs []*sim.Request
	for i := range 4 {
		reqs = append(reqs, &sim.Request{ID: string(rune('a' + i)), ArrivalTime: int64(i), InputTokens: make([]sim.TokenID, 16),
			OutputTokens: make([]sim.TokenID, 1), State: sim.StateQueued})
	}
	cs := newTestCluster(cfg, NewSliceRequestSource(reqs), nil)
	mustRun(t, cs)

	if got := strings.Join(group.ranks, " "); got != "blis-node-3:5710 blis-node-3:5711" {
		t.Errorf("the group's ranks answer at %q, want blis-node-3:5710 and blis-node-3:5711", got)
	}
	if plain.addr != "blis-node-3:5712" {
		t.Errorf("the next instance on the node has the address %q, want blis-node-3:5712, after the group's two ports", plain.addr)
	}
	if at, ok := plain.placed["blis-node-3:5710"]; !ok || at != (plan.Endpoint{Node: 2}) {
		t.Errorf("rank 0 of the group is placed at %+v (%v), want the instance's own endpoint", at, ok)
	}
	if at, ok := plain.placed["blis-node-3:5711"]; !ok || at != (plan.Endpoint{Node: 4}) {
		t.Errorf("rank 1 of the group is placed at %+v (%v), want the endpoint it states, node 4", at, ok)
	}
	if _, ok := group.placed["blis-node-3:5712"]; !ok {
		t.Errorf("the group was not told where the other instance sits (placed %v)", group.placed)
	}
	if !group.started {
		t.Fatal("the group ran no request, so it sent no message")
	}
	reached := map[string]string{}
	for _, a := range arrivals {
		reached[a.from] = a.to
	}
	if reached["blis-node-3:5711"] != "blis-node-3:5712" {
		t.Errorf("rank 1's message was delivered as %v, want from blis-node-3:5711 to the other instance", reached)
	}
	if reached["blis-node-3:5712"] != "blis-node-3:5711" {
		t.Errorf("the other instance's message to rank 1 was delivered as %v, want it to reach the group at blis-node-3:5711", reached)
	}
	// A P/D p2p decode of the prefill rank 1 ran fetches from rank 1's address.
	parent := &ParentRequest{ID: "parent", PrefillInstanceID: "instance_0", DecodeInstanceID: "instance_1",
		PrefillSubReq: &sim.Request{ID: "p1"}}
	params, ok := cs.p2pDecodeParams(parent)
	if !ok || !strings.Contains(params, `"remote_port":5711`) || !strings.Contains(params, `"remote_host":"blis-node-3"`) {
		t.Errorf("the decode's kv_transfer_params %s (%v), want remote_prefiller at blis-node-3:5711, rank 1's", params, ok)
	}
	parent.PrefillSubReq = &sim.Request{ID: "unknown"}
	if params, _ := cs.p2pDecodeParams(parent); !strings.Contains(params, `"remote_port":5710`) {
		t.Errorf("for a prefill the group does not place, the params %s name the instance's PeerAddr", params)
	}
}

// The ranks of an external data-parallel group are instances of their own, each stating the base port
// plus its rank, as vLLM binds a replica's side channel (inference-sim#2926). Two such groups of two
// ranks on one node keep their stated ports when free and take the next free ones when not: the first
// group binds 5710 and 5711, the second 5712 and 5713. Before, the node's count of ports taken was
// added to each rank's own offset, so the second group's rank 0 took 5712 and its rank 1 collided.
func TestTheRanksOfTwoExternalGroupsOnANodeTakeDistinctPorts(t *testing.T) {
	var engines []*addressed
	cfg := newTestDeploymentConfig(4)
	cfg.PeerEndpoint = func(id InstanceID) plan.Endpoint { return plan.Endpoint{} }
	top := map[InstanceID]EndpointTopology{}
	for i := range 4 {
		top[InstanceID(fmt.Sprintf("instance_%d", i))] = EndpointTopology{Hostname: "blis-node-0", NodeCount: 1}
	}
	cfg.ScenarioEndpointTopology = StaticEndpointTopology(top)
	cfg.NewEngine = func(index int, _ sim.InstanceConfig) (*sim.EngineDriver, error) {
		fifo, err := enginetest.NewFIFO(enginetest.FIFOConfig{MaxRunning: 1, TokenBudget: 64, InFlight: 1, StepBaseUs: 10})
		if err != nil {
			return nil, err
		}
		eng := &addressed{talker: &talker{FIFO: fifo, addr: fmt.Sprintf("localhost:%d", 5710+index%2), arrivals: new([]arrival),
			placed: map[string]plan.Endpoint{}}, setAfter: new(bool)}
		engines = append(engines, eng)
		return sim.NewEngineDriver(eng, sim.EngineDriverConfig{Horizon: 1 << 40}), nil
	}
	reqs := []*sim.Request{{ID: "a", InputTokens: make([]sim.TokenID, 16), OutputTokens: make([]sim.TokenID, 1), State: sim.StateQueued}}
	mustRun(t, newTestCluster(cfg, NewSliceRequestSource(reqs), nil))
	for i, want := range []string{"blis-node-0:5710", "blis-node-0:5711", "blis-node-0:5712", "blis-node-0:5713"} {
		if engines[i].addr != want {
			t.Errorf("instance_%d has the address %q, want %q", i, engines[i].addr, want)
		}
	}
}
