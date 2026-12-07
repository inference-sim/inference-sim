// Original to blis-sglang.

package sglang

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"

	"github.com/inference-sim/inference-sim/engines/sglang/core/disagg"
	"github.com/inference-sim/inference-sim/engines/sglang/core/sched"
)

// A prefill or decode node (disaggregation_mode) serves one leg of a request pair. The scenario's
// router sends both legs when it dispatches the request, as llm-d's sidecar does: the prefill leg
// to the prefill node (engine.Request.RemoteDecode, Tags["bootstrap_room"]) and the decode leg to
// the decode node (RemotePrefill, Peer, Tags["bootstrap_room"] and Tags["bootstrap_host"], the
// prefill node's PeerAddr). Each node's scheduler is SGLang's own (sched.StepPrefill/StepDecode
// replayed against the oracle); the engine drives them through the contract and carries what
// leaves the node over engine.Peered: control messages in the outbox, and the KV of each
// send_kv_chunk as a WRITE (engine.Transfer of a peer move) that the host prices and reports landed.
// The node's backend is disagg.PeerBackend.

// Tag names of the legs of a P/D request.
const (
	// TagBootstrapRoom is the room both legs name (bootstrap_room), a positive integer.
	TagBootstrapRoom = "bootstrap_room"
	// TagBootstrapHost is the prefill node's PeerAddr, carried by the decode leg (bootstrap_host and
	// disaggregation_bootstrap_port of the request).
	TagBootstrapHost = "bootstrap_host"
)

// peerNode is the peer machinery of a P/D node.
type peerNode struct {
	mode string
	be   *disagg.PeerBackend
	addr string
	seq  uint64
	out  []engine.PeerMessage
	// at is where the node sits and placed where its peers sit, in the numbering of the pool each is
	// in (engine.PeerPlaced); nodes and fabric are the pool's, which the plan states.
	at     plan.Endpoint
	placed map[string]plan.Endpoint
	nodes  int
	fabric string
	// kvToken is the KV bytes of one token on this node's rank, which the bytes of a WRITE come from.
	kvToken int64

	nextTransfer engine.TransferID
	// queued are the writes the backend made and no batch has started yet; writes are those started
	// and not yet landed, by transfer.
	queued []disagg.Write
	writes map[engine.TransferID]disagg.Write
	// rooms are the rooms of the live requests, by room, to refuse a room used twice.
	rooms map[int64]string
}

// newPeerNode makes the peer machinery of a node over its transfer backend: Mooncake's transfer
// queues (disagg.NewMooncakeBackend) or NIXL's writes, which start at once.
func newPeerNode(mode, transfer string) *peerNode {
	be := disagg.NewPeerBackend("")
	if transfer == "mooncake" {
		be = disagg.NewMooncakeBackend("", disagg.MooncakeQueues)
	}
	return &peerNode{mode: mode, be: be, placed: map[string]plan.Endpoint{},
		writes: map[engine.TransferID]disagg.Write{}, rooms: map[int64]string{}}
}

// pdLeg is a request's part in the pair, resolved at Add.
type pdLeg struct {
	e    *Engine
	room int64
	host string
}

func (l *pdLeg) expect() {
	if l.host != "" {
		l.e.pd.be.ExpectPrefill(l.room, l.host)
	}
}
func (l *pdLeg) done() { l.e.pd.be.ForgetPrefill(l.room) }

// checkLeg says which leg of a pair a request is and whether this node serves it. A node of mode
// prefill serves only the prefill leg, a node of mode decode only the decode leg, and a colocated
// engine only requests that are neither: SGLang's decode node cannot serve a request alone (it
// waits for KV a prefill node sends), and its prefill node never decodes. nil with no error is a
// colocated request.
func (e *Engine) checkLeg(r engine.Request) (*pdLeg, error) {
	mode := e.cfg.DisaggregationMode
	if mode == "" {
		mode = "null"
	}
	switch {
	case r.RemoteDecode && r.RemotePrefill:
		return nil, fmt.Errorf("sglang: request %s is both the prefill leg and the decode leg of a pair", r.ID)
	case r.RemoteDecode && mode != "prefill":
		return nil, fmt.Errorf("sglang: request %s is the prefill leg of a P/D pair, and this engine runs disaggregation_mode %q: only a prefill node serves it", r.ID, mode)
	case r.RemotePrefill && mode != "decode":
		return nil, fmt.Errorf("sglang: request %s is the decode leg of a P/D pair, and this engine runs disaggregation_mode %q: only a decode node serves it", r.ID, mode)
	case !r.RemoteDecode && !r.RemotePrefill:
		if mode != "null" {
			return nil, fmt.Errorf("sglang: request %s is not one leg of a P/D pair, and this engine runs disaggregation_mode %q: a %s node cannot serve a request alone", r.ID, mode, mode)
		}
		return nil, nil
	}
	if e.pd.addr == "" {
		return nil, fmt.Errorf("sglang: request %s: this %s node has no peer address, so its peer cannot reach it (SetPeerAddr)", r.ID, mode)
	}
	room, err := strconv.ParseInt(r.Tags[TagBootstrapRoom], 10, 64)
	if err != nil || room <= 0 {
		return nil, fmt.Errorf("sglang: request %s: a P/D leg carries Tags[%q], a positive integer; got %q", r.ID, TagBootstrapRoom, r.Tags[TagBootstrapRoom])
	}
	if other, used := e.pd.rooms[room]; used {
		return nil, fmt.Errorf("sglang: request %s: bootstrap room %d is already used by request %s", r.ID, room, other)
	}
	leg := &pdLeg{e: e, room: room}
	if mode == "decode" {
		if leg.host = r.Tags[TagBootstrapHost]; leg.host == "" {
			return nil, fmt.Errorf("sglang: request %s: the decode leg carries Tags[%q], the prefill node's address", r.ID, TagBootstrapHost)
		}
		if leg.host == e.pd.addr {
			return nil, fmt.Errorf("sglang: request %s: the decode leg names this node (%s) as its prefill node", r.ID, leg.host)
		}
	}
	e.pd.rooms[room] = r.ID
	return leg, nil
}

// forget drops what a P/D node keeps of a request that is done.
func (e *Engine) forget(id string) {
	delete(e.scripts, id)
	for room, rid := range e.pd.rooms {
		if rid == id {
			delete(e.pd.rooms, room)
			break
		}
	}
}

// collect moves what the backend queued into the engine's outbox and its write list.
func (e *Engine) collect() {
	if e.pd == nil {
		return
	}
	for _, m := range e.pd.be.TakeMessages() {
		e.pd.seq++
		e.pd.out = append(e.pd.out, engine.PeerMessage{From: e.pd.addr, To: m.To, Seq: e.pd.seq, Bytes: max(m.Bytes, 1), Payload: m.Payload})
	}
	e.pd.queued = append(e.pd.queued, e.pd.be.TakeWrites()...)
}

// schedulePD is Schedule of a P/D node: the iteration of its loop up to the forward pass. The
// requests it finished, the KV writes the sends since the last call started, and the pass.
func (e *Engine) schedulePD() (engine.Batch, error) {
	step, err := e.sc.LaunchPD()
	if err != nil {
		return engine.Batch{}, err
	}
	reports, _ := e.sc.TakeReports()
	e.col.Observe(reports)
	e.pendingEv = append(e.pendingEv, kvEvents(reports)...)
	var b engine.Batch
	for _, id := range e.sc.TakeAborted() {
		b.Finished = append(b.Finished, e.finishedPD(sched.FinishedReq{ID: id, Reason: "abort"}))
	}
	for _, f := range step.Finished {
		b.Finished = append(b.Finished, e.finishedPD(f))
	}
	e.collect()
	for _, w := range e.pd.queued {
		t, err := e.writeTransfer(w)
		if err != nil {
			return engine.Batch{}, err
		}
		b.TransfersStarted = append(b.TransfersStarted, t)
	}
	e.pd.queued = nil
	if step.Launched != nil {
		e.nextBatch++
		b.ID = e.nextBatch
		b.Reqs = e.scheduled(step.Launched.Forward)
		e.inFlight = append(e.inFlight, &flight{id: b.ID, l: step.Launched, step: step})
	}
	return b, nil
}

// writeTransfer is the WRITE of one send_kv_chunk: a store whose move goes from this node to the
// decode node that sent its destination.
func (e *Engine) writeTransfer(w disagg.Write) (engine.Transfer, error) {
	to, ok := e.pd.placed[w.To]
	if !ok {
		return engine.Transfer{}, fmt.Errorf("sglang: the KV of room %d goes to %q, which the host never placed (engine.PeerPlaced): its endpoint would be a guess", w.Room, w.To)
	}
	rid := e.pd.rooms[w.Room]
	e.pd.nextTransfer++
	id := e.pd.nextTransfer
	e.pd.writes[id] = w
	return engine.Transfer{ID: id, Request: rid, Kind: engine.TransferStore, Tokens: w.Tokens, Blocks: w.Pages,
		Move: plan.Transfer{Tokens: units.Tokens(w.Tokens), From: e.pd.at, To: to, Kind: plan.TransferPeer}}, nil
}

// PeerWriteBytes is the bytes of a WRITE: the pages of the chunk, whole pages as the transport moves
// them, at the KV bytes of one page on this node's rank (engine.PeerWritePricer asks it). It answers for
// the writes of a run, and for the handoff moves this node states (HandoffMoves) by their own pages.
func (e *Engine) PeerWriteBytes(t engine.Transfer) (int64, bool) {
	if e.pd == nil || e.pd.kvToken <= 0 {
		return 0, false
	}
	pages := t.Blocks
	if t.ID < handoffIDBase {
		w, ok := e.pd.writes[t.ID]
		if !ok {
			return 0, false
		}
		pages = w.Pages
	} else if t.Kind != engine.TransferStore || t.Move.Kind != plan.TransferPeer || t.Move.From != e.pd.at {
		// A handoff move (HandoffMoves) is a write of this node to its peer, by its own pages.
		return 0, false
	}
	return int64(pages) * int64(e.cfg.PageSize) * e.pd.kvToken, true
}

// SetKVBytesPerToken states the KV bytes one token holds on this node's rank, which a WRITE's bytes
// are priced from.
func (e *Engine) SetKVBytesPerToken(n int64) {
	if e.pd != nil {
		e.pd.kvToken = n
	}
}

// completePD is Complete of a P/D node: the rest of the iteration, once the pass has ended.
func (e *Engine) completePD(f *flight, accepted map[string]int) (engine.Result, error) {
	c, err := e.sc.CompletePD(f.step, accepted)
	if err != nil {
		return engine.Result{}, err
	}
	e.inFlight = e.inFlight[1:]
	reports, _ := e.sc.TakeReports()
	e.col.Observe(reports)
	res := engine.Result{KVEvents: append(e.pendingEv, kvEvents(reports)...)}
	e.pendingEv = nil
	if e.pd.mode == "decode" {
		res.Emitted, res.FirstTokens = c.Emitted, c.FirstTokens
	} else {
		// A prefill node's token is the first of the request, and the decode node sends it to the
		// client: nothing is emitted here.
		res.Emitted = map[string]int{}
	}
	for _, fin := range c.Finished {
		res.Finished = append(res.Finished, e.finishedPD(fin))
	}
	e.collect()
	return res, nil
}

// finishedPD is a request a P/D node finished, as the contract reports it. A prefill leg ends when
// its KV has landed (SGLang's FINISH_LENGTH of the one token), with no output of the client's; a
// leg that SGLang aborted, or a decode request it dropped before any token, is an error finish: the
// request is unservable.
func (e *Engine) finishedPD(f sched.FinishedReq) engine.Finished {
	sc := e.scripts[f.ID]
	e.forget(f.ID)
	switch {
	case f.Reason == "abort" && (e.pd.mode == "prefill" || f.Output == 0):
		return engine.Finished{ID: f.ID, Reason: engine.FinishError}
	case f.Reason == "abort":
		return engine.Finished{ID: f.ID, Reason: engine.FinishAbort, OutputTokens: f.Output}
	case e.pd.mode == "prefill":
		return engine.Finished{ID: f.ID, Reason: engine.FinishLength}
	}
	reason := engine.FinishLength
	if (f.ScriptEnded || f.Reason == "matched_token") && sc != nil && !sc.budgetEnds {
		reason = engine.FinishStop
	}
	return engine.Finished{ID: f.ID, Reason: reason, OutputTokens: f.Output}
}

// transferDonePD reports that a WRITE landed, or failed. A failed WRITE fails its sender, and the
// scheduler takes the failure path of SGLang's transfer queue.
func (e *Engine) transferDonePD(id engine.TransferID, ok bool) error {
	w, known := e.pd.writes[id]
	if !known {
		return fmt.Errorf("%w: sglang: transfer %d is not a WRITE of this node", engine.ErrUnknownTransfer, id)
	}
	delete(e.pd.writes, id)
	if err := e.pd.be.WriteLanded(w.ID, ok); err != nil {
		return err
	}
	e.collect()
	return nil
}

// finishPD ends a request the host ended. One still in a queue fails its sender or receiver and is
// reported finished by the next Schedule; the host dropped it already, so the report is ignored.
func (e *Engine) finishPD(id string) {
	if e.sc.FinishPD(id) {
		e.forget(id)
	}
	e.collect()
}

// PeerAddr implements engine.Peered: the address the node's peer reaches it at; "" for a colocated
// engine, which takes no peer, and for a node the host has not given one (SetPeerAddr).
func (e *Engine) PeerAddr() string {
	if e.pd == nil {
		return ""
	}
	return e.pd.addr
}

// SetPeerAddr gives a P/D node the address its peer reaches it at: host:port with a port in 1-65535.
// Every instance of a pool is built from one engine block, so each would state the same address
// unless the host assigns its own, before the engine's first Schedule.
func (e *Engine) SetPeerAddr(addr string) error {
	if e.pd == nil {
		return fmt.Errorf("sglang: a colocated engine (disaggregation_mode %q) takes no peer address", e.cfg.DisaggregationMode)
	}
	host, port, ok := strings.Cut(addr, ":")
	n, err := strconv.Atoi(port)
	if !ok || host == "" || err != nil || n < 1 || n > 65535 {
		return fmt.Errorf("sglang: peer address %q is not host:port with a port in 1-65535", addr)
	}
	e.pd.addr = addr
	e.pd.be.SetSelf(addr)
	return nil
}

// Outbox implements engine.Peered.
func (e *Engine) Outbox() []engine.PeerMessage {
	if e.pd == nil {
		return nil
	}
	e.collect()
	out := e.pd.out
	e.pd.out = nil
	return out
}

// Deliver implements engine.Peered: a message from the peer reaches the node's backend, which
// answers a handshake at once and otherwise changes what the next poll reads.
func (e *Engine) Deliver(m engine.PeerMessage, now engine.Time) error {
	e.clock(now)
	if e.pd == nil {
		return fmt.Errorf("sglang: peer message %d from %q: a colocated engine takes no peer message", m.Seq, m.From)
	}
	if m.To != e.pd.addr {
		return fmt.Errorf("sglang: peer message %d is addressed to %q, not this node's %q", m.Seq, m.To, e.pd.addr)
	}
	if err := m.Validate(); err != nil {
		return err
	}
	if err := e.pd.be.Handle(m.From, m.Payload); err != nil {
		return fmt.Errorf("sglang: peer message %d from %q: %w", m.Seq, m.From, err)
	}
	e.collect()
	return nil
}

// PlacePeer implements engine.PeerPlaced: where the node at addr sits, in its own pool's numbering.
func (e *Engine) PlacePeer(addr string, at plan.Endpoint) error {
	if addr == "" {
		return fmt.Errorf("sglang: PlacePeer: no address")
	}
	if at.Node < 0 || at.Rack < 0 {
		return fmt.Errorf("sglang: PlacePeer %s: endpoint node %d rack %d is negative", addr, at.Node, at.Rack)
	}
	if e.pd != nil {
		e.pd.placed[addr] = at
	}
	return nil
}

// PlaceAt implements engine.Placeable: where the instance runs, in its pool's numbering, the end its
// WRITEs leave from. A node beyond the nodes the pool states (SetPoolPlacement) is refused.
func (e *Engine) PlaceAt(at plan.Endpoint) error {
	if at.Node < 0 || at.Rack < 0 {
		return fmt.Errorf("sglang: PlaceAt: endpoint node %d rack %d is negative", at.Node, at.Rack)
	}
	if e.pd == nil {
		return nil
	}
	if e.pd.nodes > 0 && at.Node >= e.pd.nodes {
		return fmt.Errorf("sglang: PlaceAt: node %d of a pool of %d node(s)", at.Node, e.pd.nodes)
	}
	e.pd.at = at
	return nil
}

// SetPoolPlacement states the nodes of the pool the instance belongs to and the network between
// them, which the plan of its transfers names (plan.Layout.Nodes, plan.PoolPlan.Fabric). A pool of
// more than one node names its fabric.
func (e *Engine) SetPoolPlacement(nodes int, fabric string) error {
	if nodes < 0 || (nodes > 1 && fabric == "") {
		return fmt.Errorf("sglang: a pool of %d node(s) with fabric %q: a pool across nodes names its network", nodes, fabric)
	}
	if e.pd != nil {
		e.pd.nodes, e.pd.fabric = nodes, fabric
	}
	return nil
}

var (
	_ engine.Peered     = (*Engine)(nil)
	_ engine.PeerPlaced = (*Engine)(nil)
	_ engine.Placeable  = (*Engine)(nil)
)
