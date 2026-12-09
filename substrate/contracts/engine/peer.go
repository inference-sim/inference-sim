package engine

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// Peered is implemented by an engine that exchanges control messages with peer engines, such
// as vLLM's p2p KV tier, whose sessions talk over a side channel between instances. It is
// optional. A simulator that does not look for it runs no peer, and an engine whose
// configuration needs one refuses that configuration when the simulator cannot carry it.
//
// The engine names a peer only by the address its configuration gives it. The simulator maps
// each address to the instance whose PeerAddr it is, and so to that instance's node. A message
// carries no time: the simulator decides when it arrives, so the engine still reads no clock.
// Delivery stays deterministic: the simulator never reorders the messages from one sender to
// one receiver, and orders arrivals at one instant by (From, Seq).
type Peered interface {
	// PeerAddr is the address peers reach this engine at, such as vLLM's "host:port". It is
	// fixed at construction; "" means the engine takes no peer messages.
	PeerAddr() string
	// Outbox returns the messages the engine has sent since the last Outbox, in the engine's
	// send order, and forgets them. The simulator drains it after every call that can change
	// engine state (Add, Schedule, Complete, TransferDone, Finish, Deliver and a wake firing),
	// so a reply made inside Deliver is not lost.
	Outbox() []PeerMessage
	// Deliver hands the engine a message that reached it at now. Its instant never decreases,
	// as for TransferDone, and a Schedule may follow at the same instant. A message whose To is
	// not one of this engine's addresses (PeerAddr, or each of a PeerAddressed engine's PeerAddrs)
	// is an error, as an unknown transfer is for TransferDone. The
	// simulator drops a message to an engine that has stopped, or to an address no engine
	// holds, without calling Deliver, and counts it.
	Deliver(m PeerMessage, now Time) error
}

// PeerPlaced is implemented by a Peered engine whose transfers end at a peer, such as a p2p
// KV tier's WRITEs. An engine states every transfer's endpoints itself (Transfer.Move), and it
// knows a peer only by address. Before the engine's first Schedule the simulator therefore calls
// PlacePeer for every other Peered engine, with that engine's PeerAddr and where it sits, in the
// numbering of the peer's own pool, as Request.Peer is (placement.go). The call may repeat for an
// address, as when the simulator adds an engine later, and the last endpoint wins. A stopped
// engine is not un-placed: the simulator drops its messages before delivery. An endpoint with a
// negative coordinate is an error. An engine given a transfer to a peer it was never told about
// refuses it with an error, because a default endpoint would misprice the move silently.
type PeerPlaced interface {
	PlacePeer(addr string, at plan.Endpoint) error
}

// PeerAddressed is implemented by a Peered engine that answers at more than one address, such as a
// data-parallel group whose ranks each bind a side channel of their own. It is optional; an engine
// that is not PeerAddressed answers at PeerAddr alone.
//
// PeerAddrs lists every address the engine answers at, PeerAddr's first, each with where it sits.
// Deliver takes a message addressed to any of them, and Outbox's messages may come from any of them.
// The simulator maps every address to the engine's instance, and places each address for the other
// PeerPlaced engines at the address's endpoint. The engine places its own addresses for one another.
type PeerAddressed interface {
	PeerAddrs() []PeerAddress
	// PeerAddrOf is the address that serves request id's KV to a peer: the one bound by the rank
	// that computed it. "" means the engine knows no such request, and the simulator names PeerAddr.
	PeerAddrOf(id string) string
}

// PeerAddress is one address a PeerAddressed engine answers at.
type PeerAddress struct {
	Addr string
	// At is where the address sits, in the numbering of the engine's own pool, as Handoff.At is: the
	// node and rack of the rank that binds it. Nil means the instance's own endpoint.
	At *plan.Endpoint
}

// PeerMessage is one control message from one engine to another.
type PeerMessage struct {
	// From and To are PeerAddrs.
	From, To string
	// Seq is the sender's send sequence: 1 for its first message, one more for each after. The
	// sender is the From address, so a PeerAddressed engine numbers each of its addresses'
	// messages on their own.
	Seq uint64
	// Bytes is the message's size on the wire, which a simulator may price; at least 1.
	Bytes int64
	// Payload is the engine's own encoding, opaque to the simulator.
	Payload []byte
}

// Validate reports a message no simulator can deliver: one without a sender, a receiver, a
// sequence number or a size, or one an engine sends to itself.
func (m PeerMessage) Validate() error {
	switch {
	case m.From == "" || m.To == "":
		return fmt.Errorf("engine: peer message %d names no sender or no receiver (from %q, to %q)", m.Seq, m.From, m.To)
	case m.From == m.To:
		return fmt.Errorf("engine: peer message %d from %q is addressed to its sender", m.Seq, m.From)
	case m.Seq == 0:
		return fmt.Errorf("engine: peer message from %q to %q has no sequence number", m.From, m.To)
	case m.Bytes < 1:
		return fmt.Errorf("engine: peer message %d from %q has %d bytes; a message has at least one", m.Seq, m.From, m.Bytes)
	}
	return nil
}
