// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/distributed/kv_transfer/kv_connector/v1/hisparse/connector.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/distributed/kv_transfer/kv_connector/v1/hisparse/stats.py and
// vllm/v1/hisparse/coordinator.py (pending_spills).

package hisparse

import (
	"fmt"
	"sort"
)

// Dir is a page transfer's direction, SparseKVPageTransfer.restore
// (vllm/v1/hisparse/types.py:11-18@3b3ffc97): restore defaults to false, so the zero value is a
// write-back (a "spill", resident -> host).
type Dir int

const (
	// WriteBackDir spills a resident page to the host pool (device -> host): SparseKVPageTransfer
	// with restore=False, the default (types.py:18@3b3ffc97).
	WriteBackDir Dir = iota
	// RestoreDir copies a host page back into resident rows (host -> device):
	// SparseKVPageTransfer with restore=True. It contributes to vllm:hisparse_host_to_device_bytes
	// (stats.py:112-118@3b3ffc97).
	RestoreDir
)

func (d Dir) String() string {
	if d == RestoreDir {
		return "restore"
	}
	return "write-back"
}

// Job is one page transfer in flight, a SparseKVPageTransfer / _PendingSpill
// (types.py:11-18, coordinator.py:76-86@3b3ffc97): its direction, the one host page
// (host_block_id) and the resident blocks (resident_block_ids) it moves, and the request it
// serves. The worker side (HiSparseConnectorWorker) moves the bytes and the latency kernel prices
// them (inference-sim/inference-sim#2554); this records only that the transfer is pending and
// reports its completion.
type Job struct {
	ID    int
	Dir   Dir
	ReqID string
	// Pages is len(resident_block_ids): the resident GPU blocks the one host page spans.
	Pages  int
	HostID int // host_block_id
}

// Transfers is the coordinator's page-transfer state machine: the pending_spills in flight
// (coordinator.py:183@3b3ffc97), counted by vllm:hisparse_pending_page_transfers, which the
// connector reports as len(coordinator.pending_spills) (connector.py:119-121@3b3ffc97) and whose
// doc is "page transfers (write-backs and restores) not yet completed" (stats.py:140-144@3b3ffc97)
// — so both directions count. It keeps the engine stepping while any transfer is pending.
//
// Simplifications vs the pin: vLLM's has_pending_work is
// bool(spills_to_send or pending_spills or _retained_copies) (coordinator.py:975-976@3b3ffc97),
// also true for planned-but-unsent spills and for host copies the worker has not acked; this
// models the pending_spills term. vLLM completes a spill when its per-worker completed count
// reaches its enqueued count across every worker (update_spills, coordinator.py:978-993@3b3ffc97);
// Complete here is one acknowledgement, the single-worker case.
type Transfers struct {
	inflight map[int]Job
	next     int
}

// NewTransfers is an empty page-transfer state machine.
func NewTransfers() *Transfers { return &Transfers{inflight: map[int]Job{}} }

// Start records a page transfer in flight and returns its job id. Pages must be positive, a caller
// error otherwise.
func (t *Transfers) Start(dir Dir, reqID string, pages, hostID int) int {
	if pages <= 0 {
		panic(fmt.Sprintf("hisparse: %s transfer of %d pages", dir, pages))
	}
	id := t.next
	t.next++
	t.inflight[id] = Job{ID: id, Dir: dir, ReqID: reqID, Pages: pages, HostID: hostID}
	return id
}

// Complete removes a finished job, returning it. ok is false when the id is unknown or already
// completed, so a doubled completion is a no-op rather than a panic (the worker may report a job
// at most once, but a defensive caller is not punished).
func (t *Transfers) Complete(id int) (Job, bool) {
	j, ok := t.inflight[id]
	if !ok {
		return Job{}, false
	}
	delete(t.inflight, id)
	return j, true
}

// Pending is vllm:hisparse_pending_page_transfers: the jobs in flight.
func (t *Transfers) Pending() int { return len(t.inflight) }

// Inflight is the jobs currently in flight, in ascending job-id order (the order
// coordinator.pending_spills is read for the trajectory snapshot).
func (t *Transfers) Inflight() []Job {
	ids := make([]int, 0, len(t.inflight))
	for id := range t.inflight {
		ids = append(ids, id)
	}
	sort.Ints(ids)
	out := make([]Job, len(ids))
	for i, id := range ids {
		out[i] = t.inflight[id]
	}
	return out
}

// HasPendingPushWork is HiSparseConnector.has_pending_push_work, which returns
// coordinator.has_pending_work() (connector.py:290-293@3b3ffc97): true while any transfer is in
// flight, so the engine keeps stepping to collect completions (the pending_spills term of
// has_pending_work, coordinator.py:975-976@3b3ffc97).
func (t *Transfers) HasPendingPushWork() bool { return len(t.inflight) > 0 }

// HostToDeviceBytes is the bytes a completed restore moved, for vllm:hisparse_host_to_device_bytes:
// a write-back contributes none. bytesPerPage is the HiSparse hot-spec stride.
func (j Job) HostToDeviceBytes(bytesPerPage int64) int64 {
	if j.Dir != RestoreDir {
		return 0
	}
	return int64(j.Pages) * bytesPerPage
}
