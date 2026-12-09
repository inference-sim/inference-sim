package cluster

import (
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// The peer network carries the messages engines of one run send each other (engine.Peered): vLLM's
// p2p secondary tier talks over ZMQ between instances. The simulator picks the delivery time: a
// message sent at t arrives at t + PeerMessageLatency, a named substitution
// (peer_message_delivery_latency) until something measures the ZMQ round trip. Messages of one
// sender-receiver pair arrive in the order sent, because one latency serves every pair, and the
// messages that arrive at one instant are delivered in (From, Seq) order. A message to a stopped
// engine or an unknown address is dropped, never delivered, and counted (peer_messages_dropped).

// peerNetwork is the cluster's state for peer messages.
type peerNetwork struct {
	latency int64
	byAddr  map[string]*InstanceSimulator
	// due are the messages not yet delivered, by arrival tick; wake is set for the ticks that have
	// an event queued.
	due  map[int64][]engine.PeerMessage
	wake map[int64]bool

	// nextPort is the next port free on each node's hostname, for the ports (assignPeerAddr).
	nextPort map[string]int

	sent, delivered, dropped int
}

// SendPeer implements sim.PeerRouter for the engines of the cluster.
func (cs *ClusterSimulator) sendPeer(m engine.PeerMessage, now int64) {
	pn := cs.peers
	pn.sent++
	at := now + pn.latency
	pn.due[at] = append(pn.due[at], m)
	if !pn.wake[at] {
		pn.wake[at] = true
		cs.schedule(&PeerDeliverEvent{time: at}, &cs.kvConnectorSender)
	}
}

type peerRouterFunc func(m engine.PeerMessage, now int64)

func (f peerRouterFunc) SendPeer(m engine.PeerMessage, now int64) { f(m, now) }

// registerPeer makes inst's engine reachable at every peer address it answers at (PeerAddr, or each
// of an engine.PeerAddressed engine's PeerAddrs, such as a data-parallel group's ranks), tells it
// where every earlier peer sits and every earlier peer where it sits (engine.PeerPlaced), and
// installs the router. An instance whose engine is not Peered is ignored.
func (cs *ClusterSimulator) registerPeer(inst *InstanceSimulator) {
	if inst.drv == nil || inst.drv.PeerAddr() == "" {
		return
	}
	if cs.peers == nil {
		cs.peers = &peerNetwork{latency: cs.config.PeerMessageLatency, byAddr: map[string]*InstanceSimulator{},
			due: map[int64][]engine.PeerMessage{}, wake: map[int64]bool{}, nextPort: map[string]int{}}
	}
	cs.assignPeerAddr(inst)
	addrs := inst.drv.PeerAddrs()
	for _, a := range addrs {
		if prev, dup := cs.peers.byAddr[a.Addr]; dup {
			panic(fmt.Sprintf("ClusterSimulator: instances %s and %s both have the peer address %q", prev.id, inst.id, a.Addr))
		}
	}
	inst.drv.SetPeerRouter(peerRouterFunc(func(m engine.PeerMessage, now int64) { cs.sendPeer(m, now) }))
	if cs.config.PeerEndpoint != nil {
		for _, other := range cs.peerInstances() {
			cs.placePeer(other, inst)
			cs.placePeer(inst, other)
		}
	}
	for _, a := range addrs {
		cs.peers.byAddr[a.Addr] = inst
	}
}

// assignPeerAddr gives inst's engine the address "<host>:<port>": the hostname the router is told
// for the instance (EndpointTopology.Hostname) when it has one, and the port the engine's own
// address states, or the next port free against that key when an earlier instance took it. Instances
// that state one port therefore take it and the ports after it, in the order they register, and an
// engine that answers at several addresses (a data-parallel group, its ranks at the port plus their
// index) takes a port for each. A rank of an external data-parallel group, its own instance, states
// the base port plus its rank already, and keeps it when it is free (inference-sim#2926). An instance
// with no single hostname (none stated, or one spanning nodes, endpoint_topology.go) has no
// router-told host to key the ports on, so it keys on its own stated host instead: still
// disambiguating two such instances that state the identical literal port, as a deployment- or
// sweep-level offload: block applied to every pool does. It runs before the instance
// is placed with its peers, and so before any engine places a peer by address, and before the
// engine's first Schedule. A engine that takes no address (no SetPeerAddr) keeps the one it states.
//
// Named substitution (inference-sim/inference-sim#2439): this stands for the per-node VLLM_P2P_SIDE_CHANNEL_HOST a
// deployment sets, and for the distinct side-channel port each engine of one node is given.
func (cs *ClusterSimulator) assignPeerAddr(inst *InstanceSimulator) {
	stated := inst.drv.PeerAddr()
	i := strings.LastIndex(stated, ":")
	port, err := strconv.Atoi(stated[i+1:])
	if i < 0 || err != nil {
		panic(fmt.Sprintf("ClusterSimulator: instance %s states the peer address %q, which is not host:port", inst.id, stated))
	}
	host, key := inst.endpointTopology.Hostname, inst.endpointTopology.Hostname
	if host == "" {
		host = stated[:i]
		key = "stated:" + host
	}
	port = max(port, cs.peers.nextPort[key])
	addr := fmt.Sprintf("%s:%d", host, port)
	taken, err := inst.drv.SetPeerAddr(addr)
	if err != nil {
		panic(fmt.Sprintf("ClusterSimulator: instance %s refused the peer address %q: %v", inst.id, addr, err))
	}
	if taken {
		cs.peers.nextPort[key] = port + len(inst.drv.PeerAddrs())
	}
}

// placePeer tells at's engine where each of peer's addresses sits: the address's own endpoint when its
// engine states one (engine.PeerAddress.At, a rank's), else peer's, in the numbering of peer's pool.
func (cs *ClusterSimulator) placePeer(at, peer *InstanceSimulator) {
	ep := cs.config.PeerEndpoint(peer.id)
	for _, a := range peer.drv.PeerAddrs() {
		where := ep
		if a.At != nil {
			where = *a.At
		}
		if err := at.drv.PlacePeer(a.Addr, where); err != nil {
			panic(fmt.Sprintf("ClusterSimulator: placing peer %s (%s) for %s: %v", peer.id, a.Addr, at.id, err))
		}
	}
}

// peerInstances are the registered peers, each once, in the order of their first address.
func (cs *ClusterSimulator) peerInstances() []*InstanceSimulator {
	addrs := make([]string, 0, len(cs.peers.byAddr))
	for a := range cs.peers.byAddr {
		addrs = append(addrs, a)
	}
	sort.Strings(addrs)
	out := make([]*InstanceSimulator, 0, len(addrs))
	seen := map[*InstanceSimulator]bool{}
	for _, a := range addrs {
		if inst := cs.peers.byAddr[a]; !seen[inst] {
			seen[inst] = true
			out = append(out, inst)
		}
	}
	return out
}

// PeerDeliverEvent delivers the peer messages that arrive at its tick, in (From, Seq) order.
// Class 6, the KV connector's: it runs before every instance event of the tick, so an engine
// steps with the message already delivered.
type PeerDeliverEvent struct{ time int64 }

func (e *PeerDeliverEvent) Timestamp() int64 { return e.time }
func (e *PeerDeliverEvent) Priority() int    { return 6 }

// Execute delivers the batch.
func (e *PeerDeliverEvent) Execute(cs *ClusterSimulator) {
	pn := cs.peers
	batch := pn.due[e.time]
	delete(pn.due, e.time)
	delete(pn.wake, e.time)
	sort.SliceStable(batch, func(i, j int) bool {
		if batch[i].From != batch[j].From {
			return batch[i].From < batch[j].From
		}
		return batch[i].Seq < batch[j].Seq
	})
	for _, m := range batch {
		to, ok := pn.byAddr[m.To]
		if !ok || to.State == sim.InstanceStateTerminated {
			pn.dropped++
			continue
		}
		pn.delivered++
		to.drv.DeliverPeer(m, e.time)
	}
}

// PeerStats are the peer network's counts and its stated latency: messages sent, delivered and
// dropped (peer_messages_dropped), and the delivery latency in ticks (peer_message_delivery_latency).
// All zero when no engine of the run is Peered.
type PeerStats struct {
	Sent, Delivered, Dropped int
	LatencyTicks             int64
}

// PeerStats reports the peer network's counts.
func (cs *ClusterSimulator) PeerStats() PeerStats {
	if cs.peers == nil {
		return PeerStats{}
	}
	return PeerStats{Sent: cs.peers.sent, Delivered: cs.peers.delivered, Dropped: cs.peers.dropped, LatencyTicks: cs.peers.latency}
}

// recordP2PWrite notes that a WRITE for the handoff of request (the parent's id, the kv_request_id)
// started at start, landed at land, and would have taken alone on the fabric. A WRITE of no
// disaggregated parent (a colocated peer's) is not a handoff and is not recorded.
func (cs *ClusterSimulator) recordP2PWrite(request string, start, land, alone int64) {
	p := cs.parentRequests[request]
	if p == nil {
		return
	}
	if p.P2PWrites == 0 || start < p.P2PWriteStart {
		p.P2PWriteStart = start
	}
	p.P2PWriteLand = max(p.P2PWriteLand, land)
	p.P2PWriteDurationTicks += land - start
	p.P2PWriteQueueDelayTicks += max(0, land-start-alone)
	p.P2PWrites++
}

// p2pHandoff reports whether parent's P/D handoff goes through vLLM's p2p KV tier: both its prefill
// and its decode instance are peered (an engine with a p2p tier and an address). Their addresses are
// returned. A handoff whose instances are not both peered goes through the P/D connector's pull.
//
// The gateway keeps its order, prefill first and the decode at the prefill's end, as it does for every
// connector. vLLM leaves when to send each sub-request to the orchestrator (docs/features/
// kv_offloading_usage.md, "Orchestration-Layer Protocol", vllm-project/vllm@3b3ffc97): the prefill
// side keeps its stored blocks for the decoder's fetch, so the decode may start at its end.
func (cs *ClusterSimulator) p2pHandoff(parent *ParentRequest) (prefill, decode string, ok bool) {
	p := cs.instanceByID(parent.PrefillInstanceID)
	d := cs.instanceByID(parent.DecodeInstanceID)
	if p == nil || d == nil || p.drv == nil || d.drv == nil {
		return "", "", false
	}
	prefill, decode = p.drv.PeerAddr(), d.drv.PeerAddr()
	return prefill, decode, prefill != "" && decode != ""
}

// p2pTransferID is the kv_request_id the orchestrator allocates for parent's handoff: the parent
// request's id, unique in a run.
func p2pTransferID(parent *ParentRequest) string { return parent.ID }

// p2pPrefillParams are the prefill sub-request's kv_transfer_params for a p2p handoff: keep the
// computed KV for the remote decoder (remote_decoder{kv_request_id}).
func (cs *ClusterSimulator) p2pPrefillParams(parent *ParentRequest) (string, bool) {
	if _, _, ok := cs.p2pHandoff(parent); !ok {
		return "", false
	}
	b, _ := json.Marshal(map[string]any{"remote_decoder": map[string]any{"kv_request_id": p2pTransferID(parent)}})
	return string(b), true
}

// p2pDecodeParams are the decode sub-request's kv_transfer_params for a p2p handoff: pull the KV from
// the prefill instance at its address (remote_prefiller{kv_request_id, remote_host, remote_port}).
func (cs *ClusterSimulator) p2pDecodeParams(parent *ParentRequest) (string, bool) {
	prefill, _, ok := cs.p2pHandoff(parent)
	if !ok {
		return "", false
	}
	// An instance that answers at several addresses names the one whose rank computed the prefill,
	// whose tier keeps its KV for the fetch (engine.PeerAddressed.PeerAddrOf).
	if p := cs.instanceByID(parent.PrefillInstanceID); p != nil && p.drv != nil && parent.PrefillSubReq != nil {
		if at := p.drv.PeerAddrOf(parent.PrefillSubReq.ID); at != "" {
			prefill = at
		}
	}
	host, portText, found := strings.Cut(prefill, ":")
	port, err := strconv.Atoi(portText)
	if !found || err != nil {
		panic(fmt.Sprintf("ClusterSimulator: prefill instance %s has the peer address %q, which is not host:port",
			parent.PrefillInstanceID, prefill))
	}
	b, _ := json.Marshal(map[string]any{"remote_prefiller": map[string]any{"kv_request_id": p2pTransferID(parent),
		"remote_host": host, "remote_port": port}})
	return string(b), true
}
