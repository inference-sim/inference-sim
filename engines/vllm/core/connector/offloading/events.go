// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/kv_offload/base.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Medium and OffloadingEvent are base.py; the published medium strings (MEDIUM_CPU, MEDIUM_STORAGE)
// are vllm/distributed/kv_events.py.

package offloading

// Medium is the cache medium an offload event names (Medium, kv_offload/base.py:57-61@3b3ffc97).
// vLLM publishes it as the event's medium string (_MEDIUM_TO_EVENT_STR, offloading/events.py:367@3b3ffc97),
// which the llm-d router keys a block's tier by (DeviceTier, lowercased).
type Medium string

const (
	// MediumCPU is Medium.CPU, published as "CPU" (MEDIUM_CPU).
	MediumCPU Medium = "CPU"
	// MediumStorage is Medium.STORAGE, published as "STORAGE" (MEDIUM_STORAGE).
	MediumStorage Medium = "STORAGE"
)

// Event is one OffloadingEvent (kv_offload/base.py:232-245@3b3ffc97): the keys stored to
// (Removed false) or removed from (Removed true) a medium. The connector drains these beside the
// GPU block pool's events so a router indexes every tier the engine holds, not the device cache
// alone. Locality is published by vLLM but the llm-d router does not key by it, so it is not kept.
type Event struct {
	Keys    []Key
	Medium  Medium
	Removed bool
}

// HashBytes is the block hash the key carries, without the group suffix (make_offload_key's hash
// argument, kv_offload/base.py:39-41@3b3ffc97). Its last 8 bytes are the 64-bit value a router
// keys the block by, as the GPU block pool's events are keyed (maybe_convert_block_hash).
func (k Key) HashBytes() []byte { return []byte(k)[:len(k)-4] }
