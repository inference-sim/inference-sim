package sim

import (
	"errors"
	"fmt"
	"slices"
	"strconv"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// P/D legs of a push-model pair (SGLang's disaggregation). The pull model above (AddRemote,
// LandRemote) hands the decode engine its request when the prefill has finished. In SGLang the
// decode request exists in its engine from the instant the router sends it: the prefill and decode
// requests of one client request reach their engines together (llm-d's sidecar sends the prefill
// request without waiting for its answer and the decode request at once), each carrying the
// bootstrap host, port and a per-request room. The engines then talk through the peer network:
// the decode side registers with the prefill side, the prefill side writes the KV, and its DONE
// ends the wait (engine.Peered; the messages and WRITEs are the engines' own).
//
// A leg is an ordinary request to the driver: it queues behind the host's front end, is added to
// its engine, emits and finishes through the engine's results. What a leg adds is how the engine
// is told what it is (RemoteDecode or RemotePrefill, the peer, the tags) and that the host may
// abort it from outside (AbortLeg), as it must when the other leg of the pair ends the client
// request.

// Tag names an engine reads from a push-model leg (engine.Request.Tags).
const (
	// TagBootstrapRoom is the per-request room both legs of a pair carry, a decimal int64.
	TagBootstrapRoom = "bootstrap_room"
	// TagBootstrapHost is the prefill engine's peer address ("host:port"), on the decode leg.
	TagBootstrapHost = "bootstrap_host"
)

// pushLeg is what the host told the driver about a request that is one leg of a push-model pair,
// kept from its injection until the engine is handed the request.
type pushLeg struct {
	prefill bool
	room    int64
	host    string        // decode leg: the prefill engine's peer address
	peer    plan.Endpoint // decode leg: where the prefill engine sits, in the prefill pool's numbering
	aborted bool          // the host ended the request before the engine was handed it
}

// takeLeg removes and returns the leg registered for id, nil when there is none.
func (d *EngineDriver) takeLeg(id string) *pushLeg {
	l := d.legs[id]
	if l != nil {
		delete(d.legs, id)
	}
	return l
}

// legAborted reports whether id is a leg the host aborted before the engine got it.
func (d *EngineDriver) legAborted(id string) bool {
	l := d.legs[id]
	return l != nil && l.aborted
}

func (l *pushLeg) isDecode() bool { return l != nil && !l.prefill }

// apply tells the engine what the leg is.
func (l *pushLeg) apply(er *engine.Request) {
	if l == nil {
		return
	}
	if er.Tags == nil {
		er.Tags = map[string]string{}
	}
	er.Tags[TagBootstrapRoom] = strconv.FormatInt(l.room, 10)
	if l.prefill {
		er.RemoteDecode = true
		return
	}
	er.RemotePrefill = true
	peer := l.peer
	er.Peer = &peer
	er.Tags[TagBootstrapHost] = l.host
}

// PushCapable is nil when the driver's engine can be one side of a push-model pair: it has a peer
// address, is told where its peers sit and states the plan that prices its WRITEs. Otherwise it is
// the named reason.
func (d *EngineDriver) PushCapable() error {
	p, ok := d.eng.(engine.Peered)
	if !ok || p.PeerAddr() == "" {
		return errors.New("the engine takes no peer messages (engine.Peered with an address)")
	}
	if _, ok := d.eng.(engine.PeerPlaced); !ok {
		return errors.New("the engine is not told where its peers sit (engine.PeerPlaced)")
	}
	if _, ok := d.eng.(engine.Planned); !ok {
		return errors.New("the engine states no plan (engine.Planned), so its WRITEs cannot be priced")
	}
	return nil
}

// InjectPrefillLeg sends the prefill leg of a push-model pair to this engine at at, through the
// same front end every request passes. The engine gets it as a RemoteDecode request tagged with
// the pair's room.
func (d *EngineDriver) InjectPrefillLeg(req *Request, room int64, at int64) {
	d.addLeg(req, &pushLeg{prefill: true, room: room}, at)
}

// InjectDecodeLeg sends the decode leg of a push-model pair to this engine at at. The engine gets
// it as a RemotePrefill request whose peer is the prefill engine at host (its peer address),
// sitting at peer in the prefill pool's numbering, tagged with the pair's room.
func (d *EngineDriver) InjectDecodeLeg(req *Request, host string, peer plan.Endpoint, room int64, at int64) {
	d.addLeg(req, &pushLeg{room: room, host: host, peer: peer}, at)
}

func (d *EngineDriver) addLeg(req *Request, l *pushLeg, at int64) {
	if d.legs == nil {
		d.legs = map[string]*pushLeg{}
	}
	if d.legs[req.ID] != nil {
		panic(fmt.Sprintf("engine driver: %s is already a leg of a push-model pair", req.ID))
	}
	d.legs[req.ID] = l
	d.InjectArrivalAt(req, at)
}

// AbortLeg ends a leg at now because the other leg ended the client request (or the client went
// away): a leg still in the host's front end is never handed to the engine, one the engine holds
// is finished (Finish, abort) and leaves the books without a completion, and the WRITEs it still
// has in flight are reported over. It reports whether it removed anything: false for a leg that
// already ended.
func (d *EngineDriver) AbortLeg(req *Request, now int64) bool {
	if l := d.legs[req.ID]; l != nil {
		l.aborted = true
		return true
	}
	return d.Evict(req, now)
}

// abandonWrites tells the engine the WRITEs of request id are over, failed, for a request the
// host ended (timeout, eviction, abort); their landing in the host's link arbiter, which still
// carries the bytes, is then not reported to it.
func (d *EngineDriver) abandonWrites(id string, now int64) {
	if len(d.peerWrites) == 0 {
		return
	}
	var ids []engine.TransferID
	for tid, r := range d.peerWrites {
		if r == id {
			ids = append(ids, tid)
		}
	}
	slices.Sort(ids) // a map's order is not the run's (INV-6)
	for _, tid := range ids {
		d.peerWrites[tid] = ""
		// An engine that forgot the transfer with the request no longer knows it, which is not an error.
		if err := d.eng.TransferDone(tid, false, now); err != nil && !errors.Is(err, engine.ErrUnknownTransfer) {
			panic(fmt.Sprintf("engine driver: TransferDone(%d, failed) of an aborted WRITE of %s: %v", tid, id, err))
		}
	}
}
