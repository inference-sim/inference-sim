// Original to blis-sglang.

package disagg

import "fmt"

// Delays are a room's transport delays, in rounds (CONTRACT.md, "Scenario backend"): the rounds
// between the receiver's creation and its handshake being done, between the decode node's
// destination and the prefill node's knowing it, and between the last KV segment's send and the
// transfer being done.
type Delays struct{ Connect, Dest, Transfer int }

// DefaultDelays are what a room with no delays of its own gets, as oracle/run_pd.py gives them.
var DefaultDelays = Delays{1, 1, 1}

// Fabric is the scenario backend: the one object both nodes' backends share. It stands for the
// transport only. Nothing it does decides what a scheduler does: it answers a poll from the
// rounds in which the two ends called it, as oracle/run_pd.py's scenario backend does.
// An event emitted in round r with delay d is visible from the start of round r+d.
type Fabric struct {
	delays          map[int64]Delays
	rooms           map[int64]*room
	prefill, decode *Side
}

type room struct {
	// metadataRound is the round of the receiver's send_metadata, lastSendRound the round of the
	// sender's last segment; -1 until it happens.
	metadataRound, lastSendRound int
	recvAux                      int
	sender                       *scenarioSender
	receiver                     *scenarioReceiver
}

// NewFabric makes a fabric whose rooms take the delays given, and DefaultDelays otherwise.
func NewFabric(delays map[int64]Delays) *Fabric {
	f := &Fabric{delays: delays, rooms: map[int64]*room{}}
	f.prefill = &Side{f: f, name: "prefill"}
	f.decode = &Side{f: f, name: "decode"}
	return f
}

// Prefill and Decode are the two nodes' backends.
func (f *Fabric) Prefill() *Side { return f.prefill }
func (f *Fabric) Decode() *Side  { return f.decode }

func (f *Fabric) delay(room int64) Delays {
	if d, ok := f.delays[room]; ok {
		return d
	}
	return DefaultDelays
}

func (f *Fabric) room(id int64) *room {
	r := f.rooms[id]
	if r == nil {
		r = &room{metadataRound: -1, lastSendRound: -1, recvAux: -1}
		f.rooms[id] = r
	}
	return r
}

// Side is one node's backend over a Fabric.
type Side struct {
	f    *Fabric
	name string
	now  int
	bufs *MetadataBuffers
}

func (s *Side) Name() string                      { return "scenario" }
func (s *Side) SetNow(round int)                  { s.now = round }
func (s *Side) AttachMetadata(b *MetadataBuffers) { s.bufs = b }

// NewSender makes the prefill end of a room.
func (s *Side) NewSender(room int64) Sender {
	if s != s.f.prefill {
		panic("disagg: the decode backend makes receivers, not senders")
	}
	r := s.f.room(room)
	snd := &scenarioSender{side: s, id: room, r: r, aux: -1}
	r.sender = snd
	return snd
}

// NewReceiver makes the decode end of a room; its creation round starts the connect delay.
func (s *Side) NewReceiver(room int64) Receiver {
	if s != s.f.decode {
		panic("disagg: the prefill backend makes senders, not receivers")
	}
	r := s.f.room(room)
	rc := &scenarioReceiver{side: s, id: room, r: r, created: s.now}
	r.receiver = rc
	return rc
}

func wakeBoth(r *room) {
	if r.sender != nil && r.sender.wake != nil {
		r.sender.wake()
	}
	if r.receiver != nil && r.receiver.wake != nil {
		r.receiver.wake()
	}
}

type scenarioSender struct {
	side      *Side
	id        int64
	r         *room
	numPages  int
	aux       int
	concluded *KVPoll
	wake      func()
}

func (s *scenarioSender) Init(numPages, auxIndex int) { s.numPages, s.aux = numPages, auxIndex }

// Send records the round of the last segment, and moves the metadata row with it.
func (s *scenarioSender) Send(pages []int64, numKVTokens int, seg Segment) {
	if !seg.Last {
		return
	}
	s.r.lastSendRound = s.side.now
	if dst := s.side.f.decode.bufs; dst != nil && s.side.bufs != nil && s.aux >= 0 && s.r.recvAux >= 0 {
		dst.Set(s.r.recvAux, s.side.bufs.Get(s.aux))
	}
	wakeBoth(s.r)
}

// ShouldSendKVChunk is oracle/run_pd.py's override of conn.py:222-223: a segment with no pages
// still goes when it is the last, because it carries the metadata row.
func (s *scenarioSender) ShouldSendKVChunk(numPages int, lastChunk bool) bool {
	return numPages > 0 || lastChunk
}
func (s *scenarioSender) MarkPrefillComplete()    {}
func (s *scenarioSender) PopDecodePrefixLen() int { return 0 }

func (s *scenarioSender) Poll() KVPoll {
	if s.concluded != nil {
		return *s.concluded
	}
	d, now := s.side.f.delay(s.id), s.side.now
	switch {
	case s.r.metadataRound < 0 || now < s.r.metadataRound+d.Dest:
		return Bootstrapping
	case s.r.lastSendRound < 0:
		return WaitingForInput
	case now < s.r.lastSendRound+d.Transfer:
		return Transferring
	}
	return Success
}

func (s *scenarioSender) NextChange() int {
	if s.concluded != nil {
		return Never
	}
	d, now := s.side.f.delay(s.id), s.side.now
	switch {
	case s.r.metadataRound < 0:
		return Never
	case now < s.r.metadataRound+d.Dest:
		return s.r.metadataRound + d.Dest
	case s.r.lastSendRound < 0:
		return Never
	case now < s.r.lastSendRound+d.Transfer:
		return s.r.lastSendRound + d.Transfer
	}
	return Never
}

func (s *scenarioSender) Abort() {
	f := Failed
	s.concluded = &f
	if s.wake != nil {
		s.wake()
	}
}
func (s *scenarioSender) Clear() {}
func (s *scenarioSender) FailureException() error {
	return fmt.Errorf("scenario KV sender failed (room %d)", s.id)
}
func (s *scenarioSender) Wake(fn func()) { s.wake = fn }

type scenarioReceiver struct {
	side      *Side
	id        int64
	r         *room
	created   int
	booted    bool
	concluded *KVPoll
	wake      func()
}

// Init is the handshake: the delay gates the poll, not the call.
func (c *scenarioReceiver) Init(prefillDPRank int) {
	c.booted = true
	if c.wake != nil {
		c.wake()
	}
}

// SendMetadata records the round of the destination, and which row the first token lands in.
func (c *scenarioReceiver) SendMetadata(pages []int64, auxIndex int, decodePrefixLen int) {
	c.r.metadataRound = c.side.now
	c.r.recvAux = auxIndex
	wakeBoth(c.r)
}

func (c *scenarioReceiver) Poll() KVPoll {
	if c.concluded != nil {
		return *c.concluded
	}
	d, now := c.side.f.delay(c.id), c.side.now
	switch {
	case !c.booted || now < c.created+d.Connect:
		return Bootstrapping
	case c.r.metadataRound < 0:
		return WaitingForInput
	case c.r.lastSendRound < 0 || now < c.r.lastSendRound+d.Transfer:
		return Transferring
	}
	return Success
}

func (c *scenarioReceiver) NextChange() int {
	if c.concluded != nil {
		return Never
	}
	d, now := c.side.f.delay(c.id), c.side.now
	switch {
	case !c.booted:
		return Never
	case now < c.created+d.Connect:
		return c.created + d.Connect
	case c.r.metadataRound < 0:
		return Never
	case c.r.lastSendRound < 0:
		return Never
	case now < c.r.lastSendRound+d.Transfer:
		return c.r.lastSendRound + d.Transfer
	}
	return Never
}

func (c *scenarioReceiver) Abort() {
	f := Failed
	c.concluded = &f
	if c.wake != nil {
		c.wake()
	}
}
func (c *scenarioReceiver) Clear() {}
func (c *scenarioReceiver) FailureException() error {
	return fmt.Errorf("scenario KV receiver failed (room %d)", c.id)
}
func (c *scenarioReceiver) Wake(fn func()) { c.wake = fn }
