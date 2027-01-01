// Original to blis-sglang.

package disagg

import (
	"encoding/json"
	"fmt"
)

// PeerBackend is the transfer backend of an engine in a run: the Sender and Receiver the P/D
// schedulers call, over control messages and KV writes that the host carries between the two
// engines. It stands for SGLang's NIXL transfer path (disaggregation/nixl/conn.py@c4af57ff), and
// replaces the scenario backend (Fabric), whose delays are rounds. The backend reads no clock:
// the host decides when a message arrives and when a write lands, and the backend answers a poll
// from what has been delivered. Every change of a poll's answer is an event (Handle, WriteLanded,
// an abort), so NextChange is Never and a queue polls a request only after its event.
//
// The exchange of one room, which both nodes learn from the request that carries the room and
// the prefill node's address:
//
//	decode  -> prefill  ROUTE      the receiver's init: stands for GET /route on the bootstrap server
//	prefill -> decode   ROUTE_REPLY  the receiver polls Bootstrapping until it is delivered
//	decode  -> prefill  METADATA   the destination pages and the metadata row (send_metadata)
//	prefill -> decode   WRITEs     one per send_kv_chunk with pages (Write); the host prices them
//	prefill -> decode   DONE       after the last chunk's writes have landed: the metadata row
//
// A sender sends only after METADATA was delivered, because the scheduler sends only a request that
// has left the bootstrap queue (finalize_bootstrap, prefill.py:539-554@c4af57ff). METADATA that
// reaches a prefill node before its request is kept for the sender, as the bootstrap server keeps
// transfer_infos by room (nixl/conn.py:1016-1035@c4af57ff).
type PeerBackend struct {
	self  string
	bufs  *MetadataBuffers
	rooms map[int64]*peerRoom
	hosts map[int64]string

	out         []Message
	writes      []Write
	nextWrite   uint64
	writeSender map[uint64]*peerSender

	// name is the backend's name; queues are a Mooncake node's transfer queues (NewMooncakeBackend),
	// none for NIXL, whose writes start at once; writeQueue is the queue of each write started.
	name       string
	queues     []mooncakeQueue
	writeQueue map[uint64]int
}

// Message is one control message the backend wants delivered to the node at To. Bytes is its size
// on the wire; the host prices it.
type Message struct {
	To      string
	Bytes   int64
	Payload []byte
}

// Write is one KV write to the decode node at To: the pages one send_kv_chunk moves. ID is the
// backend's number for it, which the host gives back as WriteLanded.
type Write struct {
	ID     uint64
	Room   int64
	To     string
	Pages  int
	Tokens int
}

type peerRoom struct {
	sender   *peerSender
	receiver *peerReceiver
	meta     *peerMeta
}

type peerMeta struct {
	from   string
	pages  int
	prefix int
	aux    int
}

// wire is the payload of a message.
type wire struct {
	Kind   string `json:"k"`
	Room   int64  `json:"r"`
	Pages  int    `json:"p,omitempty"`
	Prefix int    `json:"x,omitempty"`
	Aux    int    `json:"a,omitempty"`
	Output int64  `json:"o,omitempty"`
	Cached int    `json:"c,omitempty"`
}

const (
	kindRoute      = "route"
	kindRouteReply = "route_reply"
	kindMetadata   = "metadata"
	kindDone       = "done"
)

// pageIndexBytes is the size of one page index in a METADATA message (an int64).
const pageIndexBytes = 8

// NewPeerBackend makes the backend of the node at self (its PeerAddr).
func NewPeerBackend(self string) *PeerBackend {
	return &PeerBackend{
		self:        self,
		rooms:       map[int64]*peerRoom{},
		hosts:       map[int64]string{},
		writeSender: map[uint64]*peerSender{},
	}
}

// SetSelf changes the address the node answers at, before it has sent a message.
func (b *PeerBackend) SetSelf(addr string) { b.self = addr }

func (b *PeerBackend) Name() string {
	if b.name != "" {
		return b.name
	}
	return "nixl"
}
func (b *PeerBackend) SetNow(int)                        {}
func (b *PeerBackend) AttachMetadata(m *MetadataBuffers) { b.bufs = m }

// ExpectPrefill tells the backend where a decode request's prefill node is (bootstrap_host:port),
// before the scheduler makes its receiver.
func (b *PeerBackend) ExpectPrefill(room int64, addr string) { b.hosts[room] = addr }

// ForgetPrefill drops an address no receiver took, as when the scheduler refused the request.
func (b *PeerBackend) ForgetPrefill(room int64) { delete(b.hosts, room) }

func (b *PeerBackend) room(id int64) *peerRoom {
	r := b.rooms[id]
	if r == nil {
		r = &peerRoom{}
		b.rooms[id] = r
	}
	return r
}

func (b *PeerBackend) forget(id int64) {
	if r := b.rooms[id]; r != nil && r.sender == nil && r.receiver == nil {
		delete(b.rooms, id)
	}
}

func (b *PeerBackend) send(to string, w wire, extra int64) {
	p, err := json.Marshal(w)
	if err != nil {
		panic(err)
	}
	b.out = append(b.out, Message{To: to, Bytes: int64(len(p)) + extra, Payload: p})
}

// TakeMessages returns, once, the messages queued since the last call, in send order.
func (b *PeerBackend) TakeMessages() []Message {
	out := b.out
	b.out = nil
	return out
}

// TakeWrites returns, once, the writes queued since the last call, in send order.
func (b *PeerBackend) TakeWrites() []Write {
	ready := b.writes[:0]
	// A cancellation or a failed earlier chunk can overtake a WRITE here.
	// Retiring it can start the next Mooncake chunk on the same worker.
	for i := 0; i < len(b.writes); i++ {
		w := b.writes[i]
		if s := b.writeSender[w.ID]; s != nil && s.active() {
			ready = append(ready, w)
			continue
		}
		b.retireWrite(w.ID)
		b.writeLandedQueued(w.ID)
	}
	b.writes = nil
	return ready
}

// Handle processes a message delivered from the node at from.
func (b *PeerBackend) Handle(from string, payload []byte) error {
	var w wire
	if err := json.Unmarshal(payload, &w); err != nil {
		return fmt.Errorf("disagg: a peer message from %q is not one of the backend's: %w", from, err)
	}
	switch w.Kind {
	case kindRoute:
		// The bootstrap server answers whether or not the request has reached this node.
		b.send(from, wire{Kind: kindRouteReply, Room: w.Room}, 0)
	case kindRouteReply:
		if r := b.rooms[w.Room]; r != nil && r.receiver != nil {
			r.receiver.booted = true
			r.receiver.wakeUp()
		}
	case kindMetadata:
		r := b.room(w.Room)
		r.meta = &peerMeta{from: from, pages: w.Pages, prefix: w.Prefix, aux: w.Aux}
		if r.sender != nil {
			r.sender.wakeUp()
		}
	case kindDone:
		r := b.rooms[w.Room]
		if r == nil || r.receiver == nil || r.receiver.concluded != nil {
			return nil
		}
		if b.bufs == nil || r.receiver.aux < 0 {
			return fmt.Errorf("disagg: DONE for room %d before the receiver sent its metadata", w.Room)
		}
		// The metadata row travels with the last write (conn.py:277-287@c4af57ff).
		b.bufs.Set(r.receiver.aux, MetadataRow{OutputID: w.Output, CachedTokens: w.Cached, Room: w.Room})
		r.receiver.done = true
		r.receiver.wakeUp()
	default:
		return fmt.Errorf("disagg: a peer message from %q has kind %q", from, w.Kind)
	}
	return nil
}

func (b *PeerBackend) retireWrite(id uint64) *peerSender {
	s := b.writeSender[id]
	if s != nil {
		delete(b.writeSender, id)
		s.pending--
	}
	return s
}

// WriteLanded reports that write id reached the decode node, or failed to.
func (b *PeerBackend) WriteLanded(id uint64, ok bool) error {
	s := b.retireWrite(id)
	if s == nil {
		return fmt.Errorf("disagg: no write %d is in flight", id)
	}
	if s.active() {
		if !ok {
			f := Failed
			s.concluded = &f
			s.wakeUp()
		} else {
			s.finishIfDone()
		}
	}
	if b.queues != nil {
		b.writeLandedQueued(id)
	}
	return nil
}

// Pending is the writes in flight.
func (b *PeerBackend) Pending() int { return len(b.writeSender) }

// NewSender makes the prefill end of a room.
func (b *PeerBackend) NewSender(room int64) Sender {
	r := b.room(room)
	s := &peerSender{b: b, id: room, r: r, aux: -1}
	r.sender = s
	return s
}

// NewReceiver makes the decode end of a room. The prefill node's address was given to
// ExpectPrefill.
func (b *PeerBackend) NewReceiver(room int64) Receiver {
	host, ok := b.hosts[room]
	if !ok {
		panic(fmt.Sprintf("disagg: room %d has no prefill address (ExpectPrefill)", room))
	}
	delete(b.hosts, room)
	r := b.room(room)
	c := &peerReceiver{b: b, id: room, r: r, host: host, aux: -1}
	r.receiver = c
	return c
}

type peerSender struct {
	b         *PeerBackend
	id        int64
	r         *peerRoom
	aux       int
	lastSent  bool
	finished  bool
	pending   int
	concluded *KVPoll
	wake      func()
}

func (s *peerSender) wakeUp() {
	if s.wake != nil {
		s.wake()
	}
}

func (s *peerSender) Init(numPages, auxIndex int) { s.aux = auxIndex }

// A room number can be reused while the old sender still has a WRITE in flight.
func (s *peerSender) active() bool { return s.r.sender == s && s.concluded == nil }

// Send writes one segment's pages to the decode node; the last segment also carries the metadata
// row, which leaves in DONE when every write has landed.
func (s *peerSender) Send(pages []int64, numKVTokens int, seg Segment) {
	// Failed or cleared rooms cannot enqueue another chunk
	// (python/sglang/srt/disaggregation/nixl/conn.py:3570-3575@c4af57ff,
	// python/sglang/srt/disaggregation/mooncake/conn.py:3789-3802@c4af57ff).
	if !s.active() {
		return
	}
	m := s.r.meta
	if m == nil {
		panic(fmt.Sprintf("disagg: a send for room %d before the decode node's METADATA was delivered", s.id))
	}
	if s.b.queues != nil {
		// Mooncake: the chunk waits on its transfer queue (mooncake.go).
		c := mooncakeChunk{sender: s, last: seg.Last}
		if len(pages) > 0 {
			s.b.nextWrite++
			id := s.b.nextWrite
			c.write = &Write{ID: id, Room: s.id, To: m.from, Pages: len(pages), Tokens: numKVTokens}
			s.b.writeSender[id] = s
			s.pending++
		}
		s.b.enqueue(s.b.shardOf(m.from), c)
		return
	}
	if len(pages) > 0 {
		s.b.nextWrite++
		id := s.b.nextWrite
		s.b.writes = append(s.b.writes, Write{ID: id, Room: s.id, To: m.from, Pages: len(pages), Tokens: numKVTokens})
		s.b.writeSender[id] = s
		s.pending++
	}
	if seg.Last {
		s.lastSent = true
		s.finishIfDone()
	}
}

// finishIfDone concludes the sender when the last segment was sent and every write has landed: the
// decode node is told with the metadata row, and the poll reads Success.
func (s *peerSender) finishIfDone() {
	if !s.lastSent || s.pending > 0 || s.finished || s.concluded != nil {
		return
	}
	s.finished = true
	row := s.b.bufs.Get(s.aux)
	s.b.send(s.r.meta.from, wire{Kind: kindDone, Room: s.id, Output: row.OutputID, Cached: row.CachedTokens}, 0)
	s.wakeUp()
}

func (s *peerSender) ShouldSendKVChunk(numPages int, lastChunk bool) bool {
	return numPages > 0 || lastChunk
}
func (s *peerSender) MarkPrefillComplete() {}
func (s *peerSender) PopDecodePrefixLen() int {
	if s.r.meta == nil {
		return 0
	}
	return s.r.meta.prefix
}

func (s *peerSender) Poll() KVPoll {
	switch {
	case s.concluded != nil:
		return *s.concluded
	case s.r.meta == nil:
		return Bootstrapping
	case !s.lastSent:
		return WaitingForInput
	case !s.finished:
		return Transferring
	}
	return Success
}

func (s *peerSender) NextChange() int { return Never }

func (s *peerSender) Abort() {
	f := Failed
	s.concluded = &f
	s.wakeUp()
}

func (s *peerSender) Clear() {
	s.wake = nil
	s.r.sender = nil
	s.b.forget(s.id)
}

func (s *peerSender) FailureException() error {
	return fmt.Errorf("KV sender failed (room %d)", s.id)
}
func (s *peerSender) Wake(fn func()) { s.wake = fn }

type peerReceiver struct {
	b         *PeerBackend
	id        int64
	r         *peerRoom
	host      string
	aux       int
	booted    bool
	sent      bool
	done      bool
	concluded *KVPoll
	wake      func()
}

func (c *peerReceiver) wakeUp() {
	if c.wake != nil {
		c.wake()
	}
}

// Init is the handshake: the receiver asks the prefill node's bootstrap server for its route.
func (c *peerReceiver) Init(prefillDPRank int) {
	c.b.send(c.host, wire{Kind: kindRoute, Room: c.id}, 0)
}

// SendMetadata tells the prefill node the pages it writes and the row that carries the first token.
func (c *peerReceiver) SendMetadata(pages []int64, auxIndex int, decodePrefixLen int) {
	c.aux, c.sent = auxIndex, true
	c.b.send(c.host, wire{Kind: kindMetadata, Room: c.id, Pages: len(pages), Prefix: decodePrefixLen, Aux: auxIndex},
		int64(len(pages))*pageIndexBytes)
}

func (c *peerReceiver) Poll() KVPoll {
	switch {
	case c.concluded != nil:
		return *c.concluded
	case !c.booted:
		return Bootstrapping
	case !c.sent:
		return WaitingForInput
	case !c.done:
		return Transferring
	}
	return Success
}

func (c *peerReceiver) NextChange() int { return Never }

func (c *peerReceiver) Abort() {
	f := Failed
	c.concluded = &f
	c.wakeUp()
}

func (c *peerReceiver) Clear() {
	c.r.receiver = nil
	c.b.forget(c.id)
}

func (c *peerReceiver) FailureException() error {
	return fmt.Errorf("KV receiver failed (room %d)", c.id)
}
func (c *peerReceiver) Wake(fn func()) { c.wake = fn }

// MetadataPayload is the payload of the METADATA message a decode node sends its prefill node for room:
// the pages it will receive, the prefix it already holds and its metadata row. A host that answers for a
// decode node without running one (the PairNode handoff) states the message through it, so the wire
// format stays here.
func MetadataPayload(room int64, pages, prefix, aux int) []byte {
	p, err := json.Marshal(wire{Kind: kindMetadata, Room: room, Pages: pages, Prefix: prefix, Aux: aux})
	if err != nil {
		panic(err)
	}
	return p
}

// RoomOfPayload is the room a message of the backend names, which a node of several attention-DP ranks
// routes the message by: each rank has its own backend, and the room is what the bootstrap server and
// the decode node's transfer infos are keyed on.
func RoomOfPayload(payload []byte) (int64, error) {
	var w wire
	if err := json.Unmarshal(payload, &w); err != nil {
		return 0, fmt.Errorf("disagg: a peer message is not one of the backend's: %w", err)
	}
	return w.Room, nil
}
