// Original to blis-sglang.

package disagg

import (
	"slices"
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/core/cache"
)

func TestKVPollValues(t *testing.T) {
	if Failed != 0 || Bootstrapping != 1 || WaitingForInput != 2 || Transferring != 3 || Success != 4 {
		t.Fatal("KVPoll values differ from conn.py:123-128")
	}
}

// Rows are taken from the front of the metadata queue and returned to the back.
func TestMetadataAllocatorIsFIFO(t *testing.T) {
	a := NewReqToMetadataIdxAllocator(3)
	x, _ := a.Alloc()
	y, _ := a.Alloc()
	if x != 0 || y != 1 || a.AvailableSize() != 1 {
		t.Fatalf("took %d,%d with %d left, want 0,1 and 1", x, y, a.AvailableSize())
	}
	a.Free(x)
	if got := a.FreeRows(); !slices.Equal(got, []int{2, 0}) {
		t.Fatalf("free rows %v, want [2 0]", got)
	}
	a.Alloc()
	a.Alloc()
	if _, ok := a.Alloc(); ok {
		t.Fatal("an empty allocator gave a row")
	}
}

func TestMetadataGateHoldsSuccessUntilTheRowIsWritten(t *testing.T) {
	if got := MetadataGate(Success, MetadataRow{}); got != Transferring {
		t.Errorf("Success with no row: %v, want Transferring", got)
	}
	if got := MetadataGate(Success, MetadataRow{Room: 9}); got != Success {
		t.Errorf("Success with a row: %v, want Success", got)
	}
	if got := MetadataGate(Transferring, MetadataRow{}); got != Transferring {
		t.Errorf("Transferring: %v", got)
	}
}

func TestClearSlotZeroesOnlyTheRoom(t *testing.T) {
	b := NewMetadataBuffers(2)
	b.Set(1, MetadataRow{OutputID: 5, CachedTokens: 3, Room: 9})
	b.ClearSlot(1)
	if got := b.Get(1); got.Room != 0 || got.OutputID != 5 {
		t.Fatalf("row %+v after clear, want room 0 and the token kept", got)
	}
}

// The decode node's rows come from the front of the free list and return to the back, the opposite
// of the ordinary pool's.
func TestDecodePoolTakesFromTheFront(t *testing.T) {
	p := NewDecodeRequestPool(2, 100, 1)
	var rs [3]cache.Req
	for i := range rs {
		if _, ok := p.Alloc([]*cache.Req{&rs[i]}); !ok {
			t.Fatalf("alloc %d failed", i)
		}
	}
	if *rs[0].KV.ReqPoolIdx != 1 || *rs[1].KV.ReqPoolIdx != 2 || *rs[2].KV.ReqPoolIdx != 3 {
		t.Fatalf("rows %d %d %d, want 1 2 3", *rs[0].KV.ReqPoolIdx, *rs[1].KV.ReqPoolIdx, *rs[2].KV.ReqPoolIdx)
	}
	var extra cache.Req
	if _, ok := p.Alloc([]*cache.Req{&extra}); ok {
		t.Fatal("a fourth row from a pool of 2+1")
	}
	p.Free(&rs[1])
	p.Free(&rs[0])
	if got := p.FreeRows(); !slices.Equal(got, []int{2, 1}) {
		t.Fatalf("free rows %v, want [2 1]", got)
	}
	var n cache.Req
	p.Alloc([]*cache.Req{&n})
	if *n.KV.ReqPoolIdx != 2 {
		t.Fatalf("next row %d, want 2 (the first freed)", *n.KV.ReqPoolIdx)
	}
}

func TestDecodePoolSizeExcludesPreAlloc(t *testing.T) {
	p := NewDecodeRequestPool(8, 100, 4)
	if p.Size() != 8 || p.AvailableSize() != 12 {
		t.Fatalf("size %d available %d, want 8 and 12", p.Size(), p.AvailableSize())
	}
}

// The scenario backend's rules, in rounds (CONTRACT.md): a receiver is Bootstrapping until its
// connect delay has passed, WaitingForInput until it sent its destination, Transferring until the
// last segment's delay has passed; a sender is Bootstrapping until the destination's delay has
// passed, WaitingForInput until its last send, Transferring, then Success.
func TestScenarioPollRules(t *testing.T) {
	f := NewFabric(map[int64]Delays{1: {Connect: 2, Dest: 3, Transfer: 4}})
	pb, db := NewMetadataBuffers(2), NewMetadataBuffers(2)
	f.Prefill().AttachMetadata(pb)
	f.Decode().AttachMetadata(db)
	set := func(r int) { f.Prefill().SetNow(r); f.Decode().SetNow(r) }
	set(0)
	snd, rcv := f.Prefill().NewSender(1), f.Decode().NewReceiver(1)
	rcv.Init(0)
	snd.Init(5, 1)
	pb.Set(1, MetadataRow{OutputID: 42, Room: 1})
	check := func(round int, wantS, wantR KVPoll) {
		t.Helper()
		set(round)
		if s, r := snd.Poll(), rcv.Poll(); s != wantS || r != wantR {
			t.Errorf("round %d: sender %v receiver %v, want %v and %v", round, s, r, wantS, wantR)
		}
	}
	check(0, Bootstrapping, Bootstrapping)
	check(1, Bootstrapping, Bootstrapping)
	check(2, Bootstrapping, WaitingForInput)
	set(2)
	rcv.SendMetadata([]int64{1, 2}, 0, 0)
	check(2, Bootstrapping, Transferring)
	check(4, Bootstrapping, Transferring)
	check(5, WaitingForInput, Transferring)
	set(6)
	snd.Send([]int64{1, 2}, 8, Segment{Start: 0, End: 8, Last: true})
	check(6, Transferring, Transferring)
	check(9, Transferring, Transferring)
	check(10, Success, Success)
	if got := db.Get(0); got.OutputID != 42 || got.Room != 1 {
		t.Errorf("decode metadata row %+v, want the prefill row moved with the last send", got)
	}
}

// A send that is not the last moves no metadata and does not start the transfer.
func TestScenarioNonLastSendDoesNotStartTheTransfer(t *testing.T) {
	f := NewFabric(nil)
	snd := f.Prefill().NewSender(1)
	rcv := f.Decode().NewReceiver(1)
	rcv.Init(0)
	f.Prefill().SetNow(0)
	f.Decode().SetNow(0)
	rcv.SendMetadata(nil, 0, 0)
	f.Prefill().SetNow(1)
	f.Decode().SetNow(1)
	snd.Send([]int64{1}, 4, Segment{Start: 0, End: 4})
	f.Prefill().SetNow(9)
	if got := snd.Poll(); got != WaitingForInput {
		t.Fatalf("sender after a non-last send: %v, want WaitingForInput", got)
	}
}

func TestScenarioAbortFailsOwnEnd(t *testing.T) {
	f := NewFabric(nil)
	snd, rcv := f.Prefill().NewSender(1), f.Decode().NewReceiver(1)
	snd.Abort()
	if snd.Poll() != Failed || rcv.Poll() == Failed {
		t.Fatal("an abort fails the aborting end only")
	}
	if snd.NextChange() != Never {
		t.Fatal("a failed sender has no next change")
	}
}

// An event wakes both ends of the room; a delay is reported as the round it runs out.
func TestScenarioWakesAndSchedules(t *testing.T) {
	f := NewFabric(map[int64]Delays{1: {Connect: 2, Dest: 3, Transfer: 4}})
	snd, rcv := f.Prefill().NewSender(1), f.Decode().NewReceiver(1)
	var sw, rw int
	snd.Wake(func() { sw++ })
	rcv.Wake(func() { rw++ })
	rcv.Init(0)
	if rw != 1 {
		t.Errorf("receiver wakes %d after init, want 1", rw)
	}
	if got := rcv.NextChange(); got != 2 {
		t.Errorf("receiver next change %d, want the connect delay 2", got)
	}
	f.Decode().SetNow(2)
	rcv.SendMetadata(nil, 0, 0)
	if sw != 1 || rw != 2 {
		t.Errorf("wakes sender %d receiver %d after the destination, want 1 and 2", sw, rw)
	}
	if got := snd.NextChange(); got != 5 {
		t.Errorf("sender next change %d, want destination round 2 + 3", got)
	}
}

func TestWatchTakesDirtyAndDueInOrder(t *testing.T) {
	w := NewWatch()
	w.Dirty(5)
	w.Dirty(2)
	w.At(9, 4)
	w.At(3, 4)
	w.At(7, 6)
	if got := w.Take(3); !slices.Equal(got, []int{2, 5}) {
		t.Fatalf("take at 3: %v, want [2 5]", got)
	}
	if got := w.Take(4); !slices.Equal(got, []int{3, 9}) {
		t.Fatalf("take at 4: %v, want [3 9]", got)
	}
	if got := w.Take(5); len(got) != 0 {
		t.Fatalf("take at 5: %v, want none", got)
	}
	w.Dirty(7)
	if got := w.Take(6); !slices.Equal(got, []int{7}) {
		t.Fatalf("a request both dirty and due is named once: %v", got)
	}
}

func TestWatchRearm(t *testing.T) {
	w := NewWatch()
	w.Rearm(1, 5, Never)
	w.Rearm(2, 5, Unknown)
	w.Rearm(3, 5, 5)
	w.Rearm(4, 5, 8)
	if got := w.Take(5); !slices.Equal(got, []int{2, 3}) {
		t.Fatalf("take at 5: %v, want the unknown and the already-due", got)
	}
	if got := w.Take(8); !slices.Equal(got, []int{4}) {
		t.Fatalf("take at 8: %v, want [4]", got)
	}
}

func TestScenarioSendsAnEmptyLastSegment(t *testing.T) {
	snd := NewFabric(nil).Prefill().NewSender(1)
	if !snd.ShouldSendKVChunk(0, true) || snd.ShouldSendKVChunk(0, false) || !snd.ShouldSendKVChunk(3, false) {
		t.Fatal("a segment with pages goes; one without goes only as the last")
	}
}

func TestDecodePoolWriteBounds(t *testing.T) {
	p := NewDecodeRequestPool(2, 10, 1)
	ok := func(row, start, n int) { t.Helper(); p.Write(row, start, make([]int64, n)) }
	ok(0, 0, 10)
	ok(3, 0, 10)
	ok(1, 9, 1)
	for _, tc := range [][3]int{{-1, 0, 1}, {4, 0, 1}, {1, -1, 1}, {1, 9, 2}, {1, 0, 11}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("write row %d start %d len %d did not panic", tc[0], tc[1], tc[2])
				}
			}()
			p.Write(tc[0], tc[1], make([]int64, tc[2]))
		}()
	}
}

func TestDecodePoolReusedRowMustHoldKV(t *testing.T) {
	p := NewDecodeRequestPool(2, 10, 0)
	var r cache.Req
	p.Alloc([]*cache.Req{&r})
	defer func() {
		if recover() == nil {
			t.Fatal("a reused row with no allocated KV did not panic")
		}
	}()
	p.Alloc([]*cache.Req{&r})
}

func TestDecodePoolKeepsARowItHolds(t *testing.T) {
	p := NewDecodeRequestPool(2, 10, 0)
	var r cache.Req
	p.Alloc([]*cache.Req{&r})
	r.KV.KVAllocatedLen = 4
	rows, ok := p.Alloc([]*cache.Req{&r})
	if !ok || rows[0] != 1 || p.AvailableSize() != 1 {
		t.Fatalf("rows %v ok %v free %d, want the held row and one free", rows, ok, p.AvailableSize())
	}
}
