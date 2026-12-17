package enginetest

import (
	"errors"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// echo is a FIFO engine that answers each peer message with one message back to its sender.
// Its fault, if set, breaks one law of engine.Peered.
type echo struct {
	*FIFO
	addr   string
	seq    uint64
	out    []engine.PeerMessage
	fault  string
	random *int
}

func (e *echo) PeerAddr() string { return e.addr }

// placed is an echo engine that takes peer placements; its fault, if set, breaks the law.
type placed struct {
	*echo
	peers map[string]plan.Endpoint
}

func (p *placed) PlacePeer(addr string, at plan.Endpoint) error {
	if (at.Node < 0 || at.Rack < 0) && p.fault != "places-negative" {
		return errors.New("placed: negative endpoint")
	}
	p.peers[addr] = at
	return nil
}

func (e *echo) Outbox() []engine.PeerMessage {
	out := e.out
	if e.fault != "keeps" {
		e.out = nil
	}
	return out
}

func (e *echo) Deliver(m engine.PeerMessage, _ engine.Time) error {
	if m.To != e.addr && e.fault != "accepts-any" {
		return errors.New("echo: not my address")
	}
	if m.To != e.addr {
		return nil
	}
	e.seq++
	reply := engine.PeerMessage{From: e.addr, To: m.From, Seq: e.seq, Bytes: m.Bytes, Payload: m.Payload}
	switch e.fault {
	case "skips-seq":
		reply.Seq++
	case "wrong-from":
		reply.From = "elsewhere:1"
	case "nondeterministic":
		*e.random++
		reply.Bytes += int64(*e.random)
	}
	e.out = append(e.out, reply)
	return nil
}

func newEcho(fault string) func() (engine.Engine, error) {
	n := 0
	return func() (engine.Engine, error) {
		f, err := NewFIFO(fifoCfg())
		if err != nil {
			return nil, err
		}
		return &echo{FIFO: f, addr: "a:1", fault: fault, random: &n}, nil
	}
}

var peerScript = []PeerStep{
	{At: 10, Msg: engine.PeerMessage{From: "b:2", To: "a:1", Seq: 1, Bytes: 32, Payload: []byte("connect")}},
	{At: 20, Msg: engine.PeerMessage{From: "b:2", To: "a:1", Seq: 2, Bytes: 48, Payload: []byte("fetch")}},
}

func TestAPeerEngineThatKeepsTheLawsPasses(t *testing.T) {
	if err := CheckPeered(newEcho(""), peerScript); err != nil {
		t.Fatal(err)
	}
}

// Each broken law is caught, naming what broke.
func TestAPeerEngineThatBreaksALawIsCaught(t *testing.T) {
	for fault, want := range map[string]string{
		"keeps":            "drained again",
		"skips-seq":        "Seq 2, want 1",
		"wrong-from":       `from "elsewhere:1"`,
		"accepts-any":      "accepted a message addressed to",
		"nondeterministic": "different messages",
	} {
		t.Run(fault, func(t *testing.T) {
			err := CheckPeered(newEcho(fault), peerScript)
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("CheckPeered = %v, want an error naming %q", err, want)
			}
		})
	}
}

func TestAnEngineThatIsNotPeeredIsCaught(t *testing.T) {
	err := CheckPeered(newFIFO(fifoCfg()), peerScript)
	if err == nil || !strings.Contains(err.Error(), "not an engine.Peered") {
		t.Fatalf("CheckPeered on a FIFO = %v, want it refused as not Peered", err)
	}
}

func newPlaced(fault string) func() (engine.Engine, error) {
	inner := newEcho(fault)
	return func() (engine.Engine, error) {
		e, err := inner()
		if err != nil {
			return nil, err
		}
		return &placed{echo: e.(*echo), peers: map[string]plan.Endpoint{}}, nil
	}
}

func TestAPlacedPeerEngineThatKeepsTheLawsPasses(t *testing.T) {
	if err := CheckPeered(newPlaced(""), peerScript); err != nil {
		t.Fatal(err)
	}
}

func TestAPlacedPeerEngineThatAcceptsANegativeEndpointIsCaught(t *testing.T) {
	err := CheckPeered(newPlaced("places-negative"), peerScript)
	if err == nil || !strings.Contains(err.Error(), "negative node") {
		t.Fatalf("CheckPeered = %v, want an error naming the negative node", err)
	}
}

// ranked is a PeerAddressed engine of two ranks, each an echo at its own address: a message reaches
// the rank it names, and each rank answers from its own address with its own Seq. Its fault, if set,
// breaks a law of PeerAddressed.
type ranked struct {
	*FIFO
	ranks []*echo
	fault string
}

func (r *ranked) PeerAddr() string { return r.ranks[0].addr }

func (r *ranked) PeerAddrs() []engine.PeerAddress {
	out := []engine.PeerAddress{}
	for _, e := range r.ranks {
		out = append(out, engine.PeerAddress{Addr: e.addr})
	}
	switch r.fault {
	case "first-not-peer-addr":
		out[0], out[1] = out[1], out[0]
	case "repeats":
		out[1] = out[0]
	}
	return out
}

func (r *ranked) PeerAddrOf(string) string { return "" }

func (r *ranked) Outbox() []engine.PeerMessage {
	var out []engine.PeerMessage
	for _, e := range r.ranks {
		out = append(out, e.Outbox()...)
	}
	return out
}

func (r *ranked) Deliver(m engine.PeerMessage, now engine.Time) error {
	for _, e := range r.ranks {
		if e.addr == m.To {
			return e.Deliver(m, now)
		}
	}
	return errors.New("ranked: no rank answers at that address")
}

func newRanked(fault string) func() (engine.Engine, error) {
	n := 0
	return func() (engine.Engine, error) {
		f, err := NewFIFO(fifoCfg())
		if err != nil {
			return nil, err
		}
		return &ranked{FIFO: f, fault: fault, ranks: []*echo{{FIFO: f, addr: "a:1", random: &n}, {FIFO: f, addr: "a:2", random: &n}}}, nil
	}
}

// A script that reaches both ranks of a PeerAddressed engine: each rank's Seq starts at 1.
var rankedScript = []PeerStep{
	{At: 10, Msg: engine.PeerMessage{From: "b:2", To: "a:1", Seq: 1, Bytes: 32, Payload: []byte("connect")}},
	{At: 20, Msg: engine.PeerMessage{From: "b:2", To: "a:2", Seq: 2, Bytes: 48, Payload: []byte("connect")}},
	{At: 30, Msg: engine.PeerMessage{From: "b:2", To: "a:2", Seq: 3, Bytes: 48, Payload: []byte("fetch")}},
}

func TestAPeerEngineWithSeveralAddressesThatKeepsTheLawsPasses(t *testing.T) {
	if err := CheckPeered(newRanked(""), rankedScript); err != nil {
		t.Fatal(err)
	}
}

func TestAPeerEngineWithSeveralAddressesThatBreaksALawIsCaught(t *testing.T) {
	for fault, want := range map[string]string{
		"first-not-peer-addr": "does not list PeerAddr",
		"repeats":             "repeated address",
	} {
		t.Run(fault, func(t *testing.T) {
			err := CheckPeered(newRanked(fault), rankedScript)
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("CheckPeered = %v, want an error naming %q", err, want)
			}
		})
	}
}
