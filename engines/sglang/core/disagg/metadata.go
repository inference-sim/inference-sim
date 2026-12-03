// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/disaggregation/utils.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package disagg

import "slices"

// ReqToMetadataIdxAllocator is ReqToMetadataIdxAllocator (disaggregation/utils.py:620-640@c4af57ff):
// a queue of free metadata rows, taken from the front and returned to the back.
type ReqToMetadataIdxAllocator struct {
	size int
	free []int
	head int
}

// NewReqToMetadataIdxAllocator is __init__ (utils.py:623-628): rows 0..size-1 are free, in order.
func NewReqToMetadataIdxAllocator(size int) *ReqToMetadataIdxAllocator {
	a := &ReqToMetadataIdxAllocator{size: size, free: make([]int, size)}
	for i := range a.free {
		a.free[i] = i
	}
	return a
}

func (a *ReqToMetadataIdxAllocator) Size() int { return a.size }

// AvailableSize is utils.py:630-631.
func (a *ReqToMetadataIdxAllocator) AvailableSize() int { return len(a.free) - a.head }

// Alloc is utils.py:633-637: the row at the front of the queue, or false when none is free.
func (a *ReqToMetadataIdxAllocator) Alloc() (int, bool) {
	if a.AvailableSize() == 0 {
		return 0, false
	}
	i := a.free[a.head]
	a.head++
	if a.head > 64 && a.head*2 > len(a.free) {
		a.free = slices.Clone(a.free[a.head:])
		a.head = 0
	}
	return i, true
}

// Free is utils.py:639-640: the row joins the back of the queue.
func (a *ReqToMetadataIdxAllocator) Free(i int) { a.free = append(a.free, i) }

// FreeRows lists the free rows in the order they will be taken.
func (a *ReqToMetadataIdxAllocator) FreeRows() []int { return slices.Clone(a.free[a.head:]) }

// MetadataRow is the part of a MetadataBuffers row that decides anything: the first output token,
// the cached-token count the prefill reports, and the bootstrap room the decode node validates
// (MetadataBuffers.set_buf, utils.py:917-1000@c4af57ff). A room of 0 means "not yet written".
type MetadataRow struct {
	OutputID     int64
	CachedTokens int
	Room         int64
}

// MetadataBuffers is MetadataBuffers (utils.py:647-1000@c4af57ff) without the logprob, mask and
// hidden-state columns, which the first port does not carry.
type MetadataBuffers struct {
	rows []MetadataRow
}

func NewMetadataBuffers(size int) *MetadataBuffers {
	return &MetadataBuffers{rows: make([]MetadataRow, size)}
}

func (m *MetadataBuffers) Size() int { return len(m.rows) }

// Set writes row i (set_buf, utils.py:917-1000).
func (m *MetadataBuffers) Set(i int, row MetadataRow) { m.rows[i] = row }

// Get reads row i (get_buf).
func (m *MetadataBuffers) Get(i int) MetadataRow { return m.rows[i] }

// ClearSlot is clear_slot (utils.py:788-793@c4af57ff): the room goes back to 0, so that the next
// owner sees "not yet written"; the other columns keep the previous owner's values. The decode
// transfer queue calls it as a request leaves (decode.py:3857@c4af57ff).
func (m *MetadataBuffers) ClearSlot(i int) { m.rows[i].Room = 0 }

// MetadataGate is _apply_metadata_gate (utils.py:347-361@c4af57ff): a receiver that reports
// Success while its row's room is still 0 has not had its metadata land, and polls as
// Transferring.
func MetadataGate(poll KVPoll, row MetadataRow) KVPoll {
	if poll == Success && row.Room == 0 {
		return Transferring
	}
	return poll
}
