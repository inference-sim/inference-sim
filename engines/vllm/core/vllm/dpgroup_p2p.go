// Original to blis-vllm: inference-sim#2926.

package vllm

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// The p2p secondary tier of a data-parallel group. vLLM gives every DP replica its own p2p tier and
// its own side channel, bound at the base port plus the replica's data-parallel index
// (vllm/v1/kv_offload/tiering/p2p/manager.py:285-287, 361-362@3b3ffc97): rank i of the group answers at
// host:base+i. The group is one engine under internal balancing, so it answers at every rank's
// address (engine.PeerAddressed): a message reaches the rank it names, every rank's messages leave
// through the group's outbox, a WRITE is priced by the rank that started it, and the ranks know where
// the others sit. Under external balancing each rank is its own instance, and its view
// (dprankview) answers at its rank's address alone, through the Rank* methods.

// offsetPeerPorts binds rank i at the base port plus i, from the address the engine block states for
// every rank (newDPGroup). A group whose ranks run no p2p tier is left as built.
func (g *DPGroup) offsetPeerPorts() error {
	if g.PeerAddr() == "" {
		return nil
	}
	return g.SetPeerAddr(g.PeerAddr())
}

// SetPeerAddr gives the group the address its peers reach rank 0 at, host:port, and rank i
// host:port+i, as vLLM binds each replica's side channel. A simulator reads it by type-asserting
// interface{ SetPeerAddr(string) error }, as for Engine.SetPeerAddr, and takes the ports the group
// answers at from PeerAddrs.
func (g *DPGroup) SetPeerAddr(addr string) error {
	if g.PeerAddr() == "" {
		return fmt.Errorf("vllm: the group's ranks have no p2p tier to give an address")
	}
	host, port, ok := strings.Cut(addr, ":")
	n, err := strconv.Atoi(port)
	if !ok || host == "" || err != nil || n < 1 || n+len(g.ranks)-1 > 65535 {
		return fmt.Errorf("vllm: peer address %q is not host:port with a port that leaves room for the group's %d "+
			"rank ports in 1-65535 (rank i binds the port plus i, p2p/manager.py:361-362@3b3ffc97)", addr, len(g.ranks))
	}
	for i, r := range g.ranks {
		if err := r.e.SetPeerAddr(host + ":" + strconv.Itoa(n+i)); err != nil {
			return fmt.Errorf("vllm: rank %d: %w", i, err)
		}
	}
	return g.placeRanks()
}

// placeRanks tells each rank's p2p tier where every other rank of the group sits: its own endpoint,
// in the pool's numbering. It runs after the ranks are addressed and after they are placed.
func (g *DPGroup) placeRanks() error {
	for i, r := range g.ranks {
		if r.e.off.peer() == nil {
			continue
		}
		for j, o := range g.ranks {
			if i == j {
				continue
			}
			if err := r.e.PlacePeer(o.e.PeerAddr(), o.e.at); err != nil {
				return fmt.Errorf("vllm: placing rank %d for rank %d: %w", j, i, err)
			}
		}
	}
	return nil
}

// PeerAddr implements engine.Peered: rank 0's address; "" when the ranks run no p2p tier.
func (g *DPGroup) PeerAddr() string { return g.ranks[0].e.PeerAddr() }

// PeerAddrs implements engine.PeerAddressed: every rank's address, in rank order, each at its rank's
// endpoint. Nil when the ranks run no p2p tier.
func (g *DPGroup) PeerAddrs() []engine.PeerAddress {
	if g.PeerAddr() == "" {
		return nil
	}
	out := make([]engine.PeerAddress, len(g.ranks))
	for i, r := range g.ranks {
		at := r.e.at
		out[i] = engine.PeerAddress{Addr: r.e.PeerAddr(), At: &at}
	}
	return out
}

// PeerAddrOf implements engine.PeerAddressed: the address of the rank that computed request id, whose
// tier holds its KV for a peer's fetch. A request the group routed is remembered from its routing until
// this is asked, once, by the simulator naming the rank in the peer's remote_prefiller; "" for one
// it does not know.
func (g *DPGroup) PeerAddrOf(id string) string {
	r, ok := g.servedBy[id]
	if !ok {
		if r, ok = g.rankOf[id]; !ok {
			return ""
		}
	}
	delete(g.servedBy, id)
	return g.ranks[r].e.PeerAddr()
}

// Outbox implements engine.Peered: every rank's messages since the last call, rank 0's first.
func (g *DPGroup) Outbox() []engine.PeerMessage {
	var out []engine.PeerMessage
	for _, r := range g.ranks {
		out = append(out, r.e.Outbox()...)
	}
	return out
}

// Deliver implements engine.Peered: the message reaches the rank whose address it names.
func (g *DPGroup) Deliver(m engine.PeerMessage, now engine.Time) error {
	if g.PeerAddr() == "" {
		return fmt.Errorf("vllm: peer message %d from %q: the group's ranks have no p2p tier", m.Seq, m.From)
	}
	for _, r := range g.ranks {
		if r.e.PeerAddr() == m.To {
			return r.e.Deliver(m, now)
		}
	}
	return fmt.Errorf("vllm: peer message %d is addressed to %q, which no rank of the group answers at", m.Seq, m.To)
}

// PlacePeer implements engine.PeerPlaced: every rank learns where the peer at addr sits.
func (g *DPGroup) PlacePeer(addr string, at plan.Endpoint) error {
	for i, r := range g.ranks {
		if err := r.e.PlacePeer(addr, at); err != nil {
			return fmt.Errorf("vllm: rank %d: %w", i, err)
		}
	}
	return nil
}

// PeerWriteBytes is the bytes a rank's WRITE to a peer moves (Engine.PeerWriteBytes), asked of the rank
// whose transfer ID it is (TransferDone's routing). False for a transfer that is not a rank's WRITE.
func (g *DPGroup) PeerWriteBytes(t engine.Transfer) (int64, bool) {
	if t.ID == 0 {
		return 0, false
	}
	return g.ranks[int((t.ID-1)%engine.TransferID(len(g.ranks)))].e.PeerWriteBytes(t)
}

// RankPeerAddr is rank's address, for its external-balancing view; "" with no p2p tier.
func (g *DPGroup) RankPeerAddr(rank int) string { return g.ranks[rank].e.PeerAddr() }

// RankOutbox is rank's messages since the last call, for its external-balancing view.
func (g *DPGroup) RankOutbox(rank int) []engine.PeerMessage { return g.ranks[rank].e.Outbox() }

// RankDeliver hands rank's tier a message addressed to it, for its external-balancing view.
func (g *DPGroup) RankDeliver(rank int, m engine.PeerMessage, now engine.Time) error {
	return g.ranks[rank].e.Deliver(m, now)
}

// RankPlacePeer tells rank's tier where the peer at addr sits, for its external-balancing view.
func (g *DPGroup) RankPlacePeer(rank int, addr string, at plan.Endpoint) error {
	return g.ranks[rank].e.PlacePeer(addr, at)
}

// RankSetPeerAddr gives rank alone its address, for its external-balancing view, whose instance the
// simulator addresses on its own; the other ranks then learn where it is.
func (g *DPGroup) RankSetPeerAddr(rank int, addr string) error {
	if err := g.ranks[rank].e.SetPeerAddr(addr); err != nil {
		return err
	}
	return g.placeRanks()
}

var (
	_ engine.Peered        = (*DPGroup)(nil)
	_ engine.PeerPlaced    = (*DPGroup)(nil)
	_ engine.PeerAddressed = (*DPGroup)(nil)
)
