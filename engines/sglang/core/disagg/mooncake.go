// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/disaggregation/mooncake/conn.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package disagg

import (
	"fmt"
	"strconv"
	"strings"
)

// MooncakeQueues is SGLANG_DISAGGREGATION_QUEUE_SIZE's default (environ.py:842@c4af57ff): the number of
// transfer queues of a Mooncake prefill node, each served by one transfer_worker thread.
const MooncakeQueues = 4

// NewMooncakeBackend makes the Mooncake backend of the node at self. Its handshake, metadata and
// status messages are the peer backend's: both backends are CommonKVManager's
// (common/conn.py@c4af57ff; MooncakeKVReceiver and MooncakeKVBootstrapServer add nothing,
// mooncake/conn.py:4054-4059). What differs is when a chunk's KV moves. add_transfer_request
// (mooncake/conn.py:3772-3829) puts each chunk on one of queues FIFO queues, chosen by the sum of the
// decode sessions' ports modulo the queue count, and transfer_worker (:3134-3572) takes one chunk at a
// time from its queue, moves it with a synchronous batch transfer and waits for it to end before the
// next chunk, of the same request or another one. The last chunk then writes the metadata row
// (send_aux) and concludes the room, which tells the decode node (conclude_transfer,
// common/conn.py:1117). So the writes of one queue never overlap, and a room's DONE leaves only when
// its last chunk reaches the head of its queue, after every chunk queued before it.
//
// The mooncake transfer engine that moves the bytes is not SGLang's code: it is priced as a peer
// write over the pool's fabric, as every peer write is (named substitution
// "mooncake-transfer-engine"). The session port the shard sum reads is the transfer engine's RPC
// port, which the engine assigns at start-up and no record states; the decode node's peer port
// stands for it (named substitution "mooncake-session-port").
func NewMooncakeBackend(self string, queues int) *PeerBackend {
	if queues < 1 {
		panic(fmt.Sprintf("disagg: a Mooncake backend has at least one transfer queue, got %d", queues))
	}
	b := NewPeerBackend(self)
	b.name = "mooncake"
	b.queues = make([]mooncakeQueue, queues)
	b.writeQueue = map[uint64]int{}
	return b
}

// mooncakeQueue is one transfer queue and whether its worker is moving a chunk.
type mooncakeQueue struct {
	chunks []mooncakeChunk
	busy   bool
}

// mooncakeChunk is a TransferKVChunk: a write of pages, or none, and whether it is the room's last.
type mooncakeChunk struct {
	room  int64
	write *Write
	last  bool
}

// shardOf is add_transfer_request's queue: the decode session's port modulo the queue count
// (mooncake/conn.py:3804-3809).
func (b *PeerBackend) shardOf(decode string) int {
	_, p, _ := strings.Cut(decode, ":")
	n, err := strconv.Atoi(p)
	if err != nil || n < 0 {
		n = 0
	}
	return n % len(b.queues)
}

// enqueue puts a chunk on its queue and starts the worker if it is idle.
func (b *PeerBackend) enqueue(q int, c mooncakeChunk) {
	b.queues[q].chunks = append(b.queues[q].chunks, c)
	b.runQueue(q)
}

// runQueue is transfer_worker's loop: while the queue's worker is idle, it takes the next chunk. A
// chunk of a room that failed or was cleared is skipped (:3189-3207); a chunk with pages starts its
// write and holds the worker until the write lands; a last chunk then concludes its room.
func (b *PeerBackend) runQueue(q int) {
	mq := &b.queues[q]
	for !mq.busy && len(mq.chunks) > 0 {
		c := mq.chunks[0]
		r := b.rooms[c.room]
		if r == nil || r.sender == nil || r.sender.concluded != nil {
			mq.chunks = mq.chunks[1:]
			if c.write != nil {
				if r != nil && r.sender != nil {
					r.sender.pending--
				}
				delete(b.writeRoom, c.write.ID)
			}
			continue
		}
		if c.write != nil {
			b.writes = append(b.writes, *c.write)
			b.writeQueue[c.write.ID] = q
			mq.busy = true
			// The chunk stays at the head until its write lands (writeLandedQueued).
			return
		}
		mq.chunks = mq.chunks[1:]
		if c.last {
			r.sender.lastSent = true
			r.sender.finishIfDone()
		}
	}
}

// writeLandedQueued ends the chunk at the head of the write's queue: the room concludes if this
// was its last chunk, and the worker takes the next one.
func (b *PeerBackend) writeLandedQueued(id uint64) {
	q, ok := b.writeQueue[id]
	if !ok {
		return
	}
	delete(b.writeQueue, id)
	mq := &b.queues[q]
	c := mq.chunks[0]
	mq.chunks = mq.chunks[1:]
	mq.busy = false
	if c.last {
		if r := b.rooms[c.room]; r != nil && r.sender != nil {
			r.sender.lastSent = true
			r.sender.finishIfDone()
		}
	}
	b.runQueue(q)
}
