// Original to blis-sglang.

package disagg

import (
	"encoding/json"
	"slices"
	"testing"
)

// pdPair is a prefill backend at p:1 with its senders, and the payloads it sent each decode address.
type pdPair struct {
	t  *testing.T
	b  *PeerBackend
	s  map[int64]Sender
	md *MetadataBuffers
}

func newPair(t *testing.T, b *PeerBackend) *pdPair {
	b.SetSelf("p:1")
	md := NewMetadataBuffers(8)
	b.AttachMetadata(md)
	return &pdPair{t: t, b: b, s: map[int64]Sender{}, md: md}
}

// open makes room's sender and delivers the decode node's METADATA from decode.
func (p *pdPair) open(room int64, decode string, aux int) {
	s := p.b.NewSender(room)
	s.Init(4, aux)
	p.s[room] = s
	if err := p.b.Handle(decode, MetadataPayload(room, 4, 0, aux)); err != nil {
		p.t.Fatal(err)
	}
}

// writes is the rooms and page counts of the writes the backend started since the last call.
func (p *pdPair) writes() (out [][2]int64, ids []uint64) {
	for _, w := range p.b.TakeWrites() {
		out = append(out, [2]int64{w.Room, int64(w.Pages)})
		ids = append(ids, w.ID)
	}
	return out, ids
}

// dones is the rooms whose DONE the backend sent since the last call.
func (p *pdPair) dones() (rooms []int64) {
	for _, m := range p.b.TakeMessages() {
		var w wire
		if err := json.Unmarshal(m.Payload, &w); err != nil {
			p.t.Fatal(err)
		}
		if w.Kind == kindDone {
			rooms = append(rooms, w.Room)
		}
	}
	return rooms
}

func (p *pdPair) land(id uint64) {
	if err := p.b.WriteLanded(id, true); err != nil {
		p.t.Fatal(err)
	}
}

// TestMooncakeQueueMovesOneChunkAtATime replays transfer_worker (mooncake/conn.py:3134-3572@c4af57ff)
// over two rooms that go to one decode node, so to one queue: room 1 sends two chunks, room 2 one.
// The worker takes the chunks in the order the scheduler queued them and moves each only after the
// one before it landed; a room concludes (its DONE leaves) as its last chunk ends. Under NIXL every
// write starts when it is sent.
func TestMooncakeQueueMovesOneChunkAtATime(t *testing.T) {
	m := newPair(t, NewMooncakeBackend("", MooncakeQueues))
	m.open(1, "d:8", 0)
	m.open(2, "d:8", 1)
	m.dones()
	m.s[1].Send(make([]int64, 2), 2*64, Segment{Start: 0, End: 128})
	m.s[1].Send(make([]int64, 1), 64, Segment{Start: 128, End: 192, Last: true})
	m.s[2].Send(make([]int64, 3), 3*64, Segment{Start: 0, End: 192, Last: true})

	w, ids := m.writes()
	if !slices.Equal(w, [][2]int64{{1, 2}}) {
		t.Fatalf("first writes %v, want only room 1's first chunk", w)
	}
	if got := m.s[1].Poll(); got != WaitingForInput {
		t.Fatalf("room 1 polls %v before its chunks moved, want WaitingForInput", got)
	}
	m.land(ids[0])
	w, ids = m.writes()
	if !slices.Equal(w, [][2]int64{{1, 1}}) || len(m.dones()) != 0 {
		t.Fatalf("after room 1's first chunk: writes %v, want room 1's last chunk and no DONE", w)
	}
	m.land(ids[0])
	if d := m.dones(); !slices.Equal(d, []int64{1}) {
		t.Fatalf("DONE %v after room 1's last chunk, want [1]", d)
	}
	if got := m.s[1].Poll(); got != Success {
		t.Fatalf("room 1 polls %v after it concluded, want Success", got)
	}
	w, ids = m.writes()
	if !slices.Equal(w, [][2]int64{{2, 3}}) {
		t.Fatalf("writes %v after room 1 concluded, want room 2's chunk", w)
	}
	m.land(ids[0])
	if d := m.dones(); !slices.Equal(d, []int64{2}) {
		t.Fatalf("DONE %v, want [2]", d)
	}

	n := newPair(t, NewPeerBackend(""))
	n.open(1, "d:8", 0)
	n.open(2, "d:8", 1)
	n.s[1].Send(make([]int64, 2), 2*64, Segment{Start: 0, End: 128})
	n.s[1].Send(make([]int64, 1), 64, Segment{Start: 128, End: 192, Last: true})
	n.s[2].Send(make([]int64, 3), 3*64, Segment{Start: 0, End: 192, Last: true})
	if w, _ := n.writes(); len(w) != 3 {
		t.Fatalf("NIXL started %v, want all three writes at once", w)
	}
}

// TestMooncakeQueuesAreShardedByDecodeSession: add_transfer_request (:3804-3809) puts a room on the
// queue its decode sessions' ports pick, so rooms bound for two decode nodes on different queues move
// side by side, and an empty last chunk (should_send_kv_chunk sends it, common/conn.py:2545) waits
// behind the chunk queued before it on its own queue.
func TestMooncakeQueuesAreShardedByDecodeSession(t *testing.T) {
	m := newPair(t, NewMooncakeBackend("", MooncakeQueues))
	m.open(1, "d:8", 0) // queue 0
	m.open(2, "e:9", 1) // queue 1
	m.open(3, "d:8", 2) // queue 0
	m.dones()
	m.s[1].Send(make([]int64, 2), 128, Segment{End: 128, Last: true})
	m.s[2].Send(make([]int64, 2), 128, Segment{End: 128, Last: true})
	m.s[3].Send(nil, 0, Segment{Last: true})
	w, ids := m.writes()
	if !slices.Equal(w, [][2]int64{{1, 2}, {2, 2}}) {
		t.Fatalf("writes %v, want rooms 1 and 2 at once (two queues)", w)
	}
	if d := m.dones(); len(d) != 0 {
		t.Fatalf("DONE %v before any write landed: room 3's empty last chunk is queued behind room 1", d)
	}
	m.land(ids[1])
	if d := m.dones(); !slices.Equal(d, []int64{2}) {
		t.Fatalf("DONE %v, want [2]", d)
	}
	m.land(ids[0])
	if d := m.dones(); !slices.Equal(d, []int64{1, 3}) {
		t.Fatalf("DONE %v, want room 1 then room 3", d)
	}
}

// TestMooncakeSkipsTheChunksOfAFailedRoom: the worker drops a chunk whose room already failed
// (:3189-3207) and goes on to the next room's.
func TestMooncakeSkipsTheChunksOfAFailedRoom(t *testing.T) {
	m := newPair(t, NewMooncakeBackend("", MooncakeQueues))
	m.open(1, "d:8", 0)
	m.open(2, "d:8", 1)
	m.s[1].Send(make([]int64, 1), 64, Segment{End: 64})
	m.s[1].Send(make([]int64, 1), 64, Segment{Start: 64, End: 128, Last: true})
	m.s[2].Send(make([]int64, 1), 64, Segment{End: 64, Last: true})
	_, ids := m.writes()
	if err := m.b.WriteLanded(ids[0], false); err != nil {
		t.Fatal(err)
	}
	if got := m.s[1].Poll(); got != Failed {
		t.Fatalf("room 1 polls %v after its write failed, want Failed", got)
	}
	w, _ := m.writes()
	if !slices.Equal(w, [][2]int64{{2, 1}}) {
		t.Fatalf("writes %v after room 1 failed, want room 2's chunk (room 1's last skipped)", w)
	}
	if m.b.Pending() != 1 {
		t.Fatalf("pending %d, want 1 (room 2's write)", m.b.Pending())
	}
}

// A cancelled prefill can leave a WRITE with the host and another chunk
// on the worker. Neither belongs to a new sender using the same room.
func TestMooncakeAbortBeforeRoomReuse(t *testing.T) {
	m := newPair(t, NewMooncakeBackend("", MooncakeQueues))
	for room := int64(1); room <= 3; room++ {
		m.open(room, "d:8", int(room)-1)
		m.s[room].Send([]int64{room}, 64, Segment{End: 64, Last: true})
	}
	_, ids := m.writes()
	for _, room := range []int64{1, 2} {
		m.s[room].Abort()
		m.s[room].Clear()
		m.s[room] = m.b.NewSender(room)
	}
	if err := m.b.WriteLanded(ids[0], false); err != nil {
		t.Fatal(err)
	}
	if got := m.s[1].Poll(); got != Bootstrapping {
		t.Errorf("new sender polls %v before METADATA", got)
	}
	w, ids := m.writes()
	if !slices.Equal(w, [][2]int64{{3, 1}}) {
		t.Fatalf("writes after cancellation %v, want only room 3", w)
	}
	m.land(ids[0])
	if got := m.dones(); !slices.Equal(got, []int64{3}) || m.b.Pending() != 0 {
		t.Fatalf("DONE %v, pending %d", got, m.b.Pending())
	}
}

func TestNIXLNoWritesAfterFailure(t *testing.T) {
	m := newPair(t, NewPeerBackend(""))
	m.open(1, "d:8", 0)
	m.s[1].Send([]int64{1}, 64, Segment{End: 64})
	_, ids := m.writes()
	if err := m.b.WriteLanded(ids[0], false); err != nil {
		t.Fatal(err)
	}
	m.s[1].Send([]int64{2}, 64, Segment{Start: 64, End: 128, Last: true})
	if w, _ := m.writes(); len(w) != 0 || m.b.Pending() != 0 {
		t.Fatalf("failed sender started writes %v, pending %d", w, m.b.Pending())
	}
}
