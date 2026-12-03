// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/disaggregation/base/conn.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package disagg

import "math"

// Never is the NextChange of a sender or receiver whose poll can change only when the backend
// reports an event (Wake), and Unknown is the NextChange of one that gives no schedule: its queue
// polls it at every iteration, as SGLang does.
const (
	Never   = math.MaxInt
	Unknown = -1
)

// Segment is the range of the request's row one send covers, as _send_kv_chunk cuts it
// (prefill.py:1980-2080@c4af57ff). A real transport derives the same from the pages it is given;
// the scenario backend's records name it.
type Segment struct {
	Start, End int
	Last       bool
}

// Sender is BaseKVSender (disaggregation/base/conn.py:183-251@c4af57ff) as the prefill scheduler
// calls it, plus the two methods a queue needs to poll only the requests whose state can have
// changed (Wake and NextChange). The scheduler is single-threaded: a backend that is not calls
// Wake from the scheduler's own goroutine or not at all.
type Sender interface {
	// Init is init(num_kv_indices, aux_index) (conn.py:192-197): the pages the request will send
	// and the metadata buffer row that carries its first output token.
	Init(numPages, auxIndex int)
	// Send is send(kv_indices, state_indices, num_kv_tokens) (conn.py:199-211) for one segment.
	Send(pages []int64, numKVTokens int, seg Segment)
	// ShouldSendKVChunk is conn.py:222-223: the base class sends only a chunk with pages.
	ShouldSendKVChunk(numPages int, lastChunk bool) bool
	// MarkPrefillComplete is conn.py:213-215, for the prefill_complete policy.
	MarkPrefillComplete()
	// PopDecodePrefixLen is conn.py:217-218: the prefix the decode node already holds.
	PopDecodePrefixLen() int
	Poll() KVPoll
	Abort()
	Clear()
	FailureException() error
	// Wake registers the function the backend calls when an event that can change Poll happens.
	Wake(fn func())
	// NextChange is the earliest round at which Poll can return another value than it did at
	// the last poll, assuming no further event: a round, Never or Unknown.
	NextChange() int
}

// Receiver is BaseKVReceiver (conn.py:254-317@c4af57ff) as the decode scheduler calls it.
type Receiver interface {
	// Init is init(prefill_dp_rank) (conn.py:268-275): the handshake with the prefill node.
	Init(prefillDPRank int)
	// SendMetadata is send_metadata(kv_indices, aux_index, state_indices, decode_prefix_len)
	// (conn.py:277-287): the destination pages and the row that will carry the first output token.
	SendMetadata(pages []int64, auxIndex int, decodePrefixLen int)
	Poll() KVPoll
	Abort()
	Clear()
	FailureException() error
	Wake(fn func())
	NextChange() int
}

// Backend makes the senders and receivers of one node. SetNow tells it the round the node's
// scheduler is in, which the scenario backend's delays count; a transport on a real network
// ignores it.
type Backend interface {
	Name() string
	NewSender(room int64) Sender
	NewReceiver(room int64) Receiver
	SetNow(round int)
	// AttachMetadata gives the backend the node's metadata buffers: the transport moves the
	// prefill node's row to the decode node's with the last KV segment.
	AttachMetadata(b *MetadataBuffers)
}
