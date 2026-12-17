// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/hisparse/coordinator.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// The HiSparseCoordinator: the "plain scheduler component" that owns host allocation, device
// leases, the per-page residency state machine and the page-transfer state machine.

package hisparse

import "fmt"

// pageRef names one page of one request, the (request_id, page_idx) key the coordinator's
// request states and _owners map use (coordinator.py:184,191@3b3ffc97).
type pageRef struct {
	req string
	idx int
}

// Coordinator is the scheduler side of HiSparse, the HiSparseCoordinator
// (vllm/v1/hisparse/coordinator.py@3b3ffc97) as a page-count/page-state model over the four
// building blocks of this package: the per-replica HostPool it spills cold pages to, the shared-HMA
// HotBuffer requests lease from once they read from host, the per-page Residency state machine, and
// the Transfers in flight. It owns which pages are GPU-resident, host-synced or cold, drives the
// write-back-before-release discipline, and threads the two fidelity gaps #3116 deferred —
// all-or-nothing reclaim-funded hot admission (HotBuffer.Lease) and the copies-map revive window
// (Page.Revive) — through the per-step residency policy.
//
// It does NOT model the worker/kernel side: top-K resolve, the GPU LRU and the byte movement stay
// inside the attention invocation, and the latency kernel prices them
// (inference-sim/inference-sim#2554). This moves page counts and page state, not time; the engine
// steps while HasPendingWork reports a transfer still in flight.
type Coordinator struct {
	host      *HostPool
	hot       *HotBuffer
	transfers *Transfers

	// pages is every page the coordinator tracks, by (request, page) — the request states' pages
	// (coordinator.py:184@3b3ffc97) flattened to one map keyed per page.
	pages map[pageRef]*Page
	// jobPage maps an in-flight transfer's id to the page it moves, so a completion can advance
	// that page's residency (the _PendingSpill.page link, coordinator.py:81@3b3ffc97).
	jobPage map[int]pageRef
	// reads records the requests that have been granted a hot region and so may drop resident
	// pages to host (_can_read_from_host, coordinator.py:376-380@3b3ffc97).
	reads map[string]bool

	bytesPerPage int64
	// h2dBytes accumulates vllm:hisparse_host_to_device_bytes: a completed restore's bytes
	// (stats.py:112-118@3b3ffc97); a write-back contributes none.
	h2dBytes int64
	// plannedStep is the transfer job ids started since the last Snapshot — the transfers "planned
	// this step", the command build_offload_command drains (coordinator.py:956-962@3b3ffc97).
	plannedStep []int
}

// NewCoordinator builds a HiSparse coordinator over a host pool of hostPoolGiB gibibytes (each page
// bytesPerPage bytes), and a shared GPU pool of poolBlocks blocks with the given transition
// watermark (max(hot_cost, num_blocks//10), coordinator.py:162-163@3b3ffc97).
func NewCoordinator(hostPoolGiB float64, bytesPerPage int64, poolBlocks, watermark int) *Coordinator {
	return newCoordinator(NewHostPool(hostPoolGiB, bytesPerPage), bytesPerPage, poolBlocks, watermark)
}

// NewCoordinatorBlocks builds a coordinator whose host pool holds exactly hostBlocks pages, as
// HiSparse sizes it from hisparse_host_num_blocks. Used by the direct-interface oracle, which fixes
// the host capacity rather than deriving it from a byte budget.
func NewCoordinatorBlocks(hostBlocks int, bytesPerPage int64, poolBlocks, watermark int) *Coordinator {
	return newCoordinator(NewHostPoolBlocks(hostBlocks), bytesPerPage, poolBlocks, watermark)
}

func newCoordinator(host *HostPool, bytesPerPage int64, poolBlocks, watermark int) *Coordinator {
	return &Coordinator{
		host:         host,
		hot:          NewHotBuffer(poolBlocks, watermark),
		transfers:    NewTransfers(),
		pages:        map[pageRef]*Page{},
		jobPage:      map[int]pageRef{},
		reads:        map[string]bool{},
		bytesPerPage: bytesPerPage,
	}
}

// HostUsage is vllm:hisparse_host_cache_usage_perc (the host BlockPool's get_usage,
// coordinator.py get_host_block_pool -> block_pool.get_usage).
func (c *Coordinator) HostUsage() float64 { return c.host.Usage() }

// PendingTransfers is vllm:hisparse_pending_page_transfers: the transfers in flight.
func (c *Coordinator) PendingTransfers() int { return c.transfers.Pending() }

// HostToDeviceBytes is vllm:hisparse_host_to_device_bytes: the bytes completed restores have moved.
func (c *Coordinator) HostToDeviceBytes() int64 { return c.h2dBytes }

// HotHeld is the hot-buffer blocks leased against the shared GPU pool.
func (c *Coordinator) HotHeld() int { return c.hot.Held() }

// ReadsFromHost reports whether a request has a hot region and so may drop resident pages to host.
func (c *Coordinator) ReadsFromHost(req string) bool { return c.reads[req] }

// HasPendingWork keeps the engine stepping while a page transfer is in flight
// (HiSparseConnector.has_pending_push_work -> coordinator.has_pending_work, the pending_spills
// term, coordinator.py:975-976@3b3ffc97).
func (c *Coordinator) HasPendingWork() bool { return c.transfers.HasPendingPushWork() }

// page fetches a tracked page, or nil.
func (c *Coordinator) page(req string, idx int) *Page { return c.pages[pageRef{req, idx}] }

// SealPage records a freshly written, sealed GPU-copy page of a request: a dirty page with no
// durable host copy yet, the state a just-computed resident page starts in. A page already tracked
// is left as it is (a page is sealed once).
func (c *Coordinator) SealPage(req string, idx int) {
	k := pageRef{req, idx}
	if c.pages[k] == nil {
		c.pages[k] = NewPage()
	}
}

// PlanWriteBack eagerly writes a sealed, dirty GPU-copy page back to host, the eager materialization
// of plan_prefix_materialization/_plan_page_transfers (coordinator.py:568-592,771-827@3b3ffc97): it
// reserves a host page and records a write-back transfer, returning its job id. ok is false when the
// page is not a dirty GPU copy (nothing to write back), or the host pool holds no free or
// reclaimable page.
func (c *Coordinator) PlanWriteBack(req string, idx int) (jobID int, ok bool) {
	p := c.page(req, idx)
	if p == nil || !p.NeedsWriteBack() {
		return 0, false
	}
	hostID, ok := c.host.Allocate()
	if !ok {
		return 0, false
	}
	p.StartWriteBack(hostID)
	id := c.transfers.Start(WriteBackDir, req, 1, hostID)
	c.jobPage[id] = pageRef{req, idx}
	c.plannedStep = append(c.plannedStep, id)
	return id, true
}

// Read brings a request's page back to GPU use for a selection or prefix hit. It takes the zero-cost
// path whenever it can — a HostSynced page whose block is still held, or a Cold page still in the
// copies-map revive window (Page.Revive) — returning transferred=false and no job. Otherwise the
// page is Cold with its copy gone, and a restore is planned: the host page is pinned, a restore
// transfer recorded, and transferred=true with its job id. It panics on an untracked or still-
// resident page (a GPU copy or in-flight transfer needs no read), a caller error.
func (c *Coordinator) Read(req string, idx int) (jobID int, transferred bool) {
	p := c.page(req, idx)
	if p == nil {
		panic(fmt.Sprintf("hisparse: read of untracked page %s/%d", req, idx))
	}
	// Zero-cost: a still-held GPU copy, or a released copy the pool has not yet reused. A revived
	// page keeps its durable host copy (no pin or unpin needed) — nothing to transfer.
	if p.Revive() {
		return 0, false
	}
	if p.State() != Cold {
		panic(fmt.Sprintf("hisparse: read of a %s page %s/%d needs no transfer", p.State(), req, idx))
	}
	// The copy is gone: restore from the durable host page.
	c.host.Pin(p.HostID())
	p.StartRestore()
	id := c.transfers.Start(RestoreDir, req, 1, p.HostID())
	c.jobPage[id] = pageRef{req, idx}
	c.plannedStep = append(c.plannedStep, id)
	return id, true
}

// CompleteTransfer applies a worker's completion of one page transfer. A write-back marks the host
// page synced and the page host-synced (its device block may now be freed); a restore unpins the
// host page, returns the page to a GPU copy, and adds its bytes to host_to_device_bytes. ok is false
// for an unknown or already-completed job, so a doubled completion is a no-op.
func (c *Coordinator) CompleteTransfer(jobID int) (ok bool) {
	job, ok := c.transfers.Complete(jobID)
	if !ok {
		return false
	}
	k := c.jobPage[jobID]
	delete(c.jobPage, jobID)
	p := c.pages[k]
	if p == nil {
		return true
	}
	switch job.Dir {
	case WriteBackDir:
		p.FinishWriteBack()
		c.host.Sync(p.HostID())
	case RestoreDir:
		p.FinishRestore()
		c.host.Unpin(p.HostID())
		c.h2dBytes += job.HostToDeviceBytes(c.bytesPerPage)
	}
	return true
}

// TryPreallocateHot admits a request's full hot region, all-or-nothing and reclaim-funded, the model
// of HiSparseCoordinator.try_preallocate_hot (coordinator.py:502-522@3b3ffc97). On success the
// request is marked as reading from host, so UpdateResidency may drop its clean resident pages.
// upfront is the region's blocks; available the free blocks for it; reclaimable the clean resident
// blocks the allocation can release immediately; shortfall the overall allocation's block shortfall.
func (c *Coordinator) TryPreallocateHot(req string, upfront, available, reclaimable, shortfall int) (ok bool) {
	if !c.hot.Lease(req, upfront, available, reclaimable, shortfall) {
		return false
	}
	c.reads[req] = true
	return true
}

// UpdateResidency runs the per-step residency policy for a scheduled request (update_residency,
// coordinator.py:525-547@3b3ffc97). A request that reads from host releases the device block of each
// of its clean, host-synced pages to the shared pool (the page goes Cold, its copy still revivable),
// and returns the number of blocks released. A request that cannot yet read from host keeps its
// pages pinned, releasing nothing. residentUse is the shared pool's current resident draw; the
// strict watermark comparison (MustReadFromHost) decides nothing here beyond the engine's own gate —
// a request reads from host once it holds a hot region (reads[req]).
func (c *Coordinator) UpdateResidency(req string, pageIdxs []int) (released int) {
	if !c.reads[req] {
		return 0
	}
	for _, idx := range pageIdxs {
		p := c.page(req, idx)
		if p == nil || p.State() != HostSynced {
			continue
		}
		p.ReleaseDevice()
		released++
	}
	return released
}

// ReuseBlock closes a Cold page's copies-map revive window: the shared pool reused the block that
// held its GPU copy (_on_block_reused, coordinator.py:456-459@3b3ffc97), so a later Read must
// restore it from host rather than revive it.
func (c *Coordinator) ReuseBlock(req string, idx int) {
	if p := c.page(req, idx); p != nil {
		p.ReuseBlock()
	}
}

// TransferView is one transfer in a Snapshot: [id, dir, host_block_id, req, page], matching the
// direct-interface oracle's row (drive_hisparse.py). host_block_id is 1-based (block 0 is the null
// block), as vLLM's host BlockPool numbers it.
type TransferView struct {
	ID     int
	Dir    string
	HostID int
	Req    string
	Page   int
}

// Snapshot is the per-step observable state the direct-interface oracle compares against the real
// HiSparseCoordinator: host-pool usage, the in-flight transfers, the transfers planned since the
// last Snapshot, cumulative host-to-device bytes, per-request hot-buffer leases, and the derived
// per-page residency (the Go Residency enum imaged onto the oracle's state names). Reading a
// Snapshot drains the planned-this-step list, so each Snapshot reports exactly the transfers planned
// in the op since the previous one.
type Snapshot struct {
	HostUsage float64
	Pending   []TransferView
	Planned   []TransferView
	H2DBytes  int64
	HotLeases map[string]int
	Residency map[string]map[int]string
}

// jobOf returns the in-flight job with the given id (zero Job if absent).
func (c *Coordinator) jobOf(id int) Job {
	for _, j := range c.transfers.Inflight() {
		if j.ID == id {
			return j
		}
	}
	return Job{}
}

// residencyState images a page's Go Residency onto the oracle's per-page state name. A GPU copy with
// no host backing (gpu_only) is omitted by the caller, as vLLM omits a page not in valid/pinned/
// pending.
func residencyState(p *Page) string {
	switch p.State() {
	case WriteBack:
		return "pending_writeback"
	case Restore:
		return "pending_restore"
	case HostSynced:
		return "host_synced_resident"
	case Cold:
		// A released page whose GPU copy still survives in the copies map revives with no transfer;
		// once the pool reuses its block (ReuseBlock), a read must restore it.
		if p.Revivable() {
			return "cold_revivable"
		}
		return "cold_reused"
	default:
		return "gpu_only"
	}
}

// Snapshot captures the comparison surface and drains the planned-this-step list.
func (c *Coordinator) Snapshot() Snapshot {
	pending := make([]TransferView, 0, c.transfers.Pending())
	for _, j := range c.transfers.Inflight() {
		ref := c.jobPage[j.ID]
		pending = append(pending, TransferView{ID: j.ID, Dir: j.Dir.String(), HostID: j.HostID, Req: ref.req, Page: ref.idx})
	}
	planned := make([]TransferView, 0, len(c.plannedStep))
	for _, id := range c.plannedStep {
		ref := c.jobPage[id]
		planned = append(planned, TransferView{ID: id, Dir: c.jobOf(id).Dir.String(), HostID: c.jobOf(id).HostID, Req: ref.req, Page: ref.idx})
	}
	c.plannedStep = nil
	residency := map[string]map[int]string{}
	for ref, p := range c.pages {
		if p.State() == GPUCopy {
			continue // vLLM omits a gpu-only page (not in valid/pinned/pending)
		}
		if residency[ref.req] == nil {
			residency[ref.req] = map[int]string{}
		}
		residency[ref.req][ref.idx] = residencyState(p)
	}
	return Snapshot{
		HostUsage: c.host.Usage(),
		Pending:   pending,
		Planned:   planned,
		H2DBytes:  c.h2dBytes,
		HotLeases: c.hot.Leases(),
		Residency: residency,
	}
}

// Finish drops a request: its hot-buffer lease returns to the shared pool, its reads flag clears,
// and its pages stop being tracked. A page's host backing is reclaimed by the host pool's own
// eviction, not here, so a published host prefix outlives the request that wrote it.
func (c *Coordinator) Finish(req string) {
	c.hot.Release(req)
	delete(c.reads, req)
	// Cancel the request's in-flight transfers: a finished request's blocks drop to ref_cnt 0, so no
	// worker completion will (or should) arrive for them. Clearing the job links first stops a later
	// CompleteTransfer from finding a now-untracked page and orphaning its host block.
	for id, ref := range c.jobPage {
		if ref.req == req {
			c.transfers.Complete(id)
			delete(c.jobPage, id)
		}
	}
	for k, p := range c.pages {
		if k.req == req {
			// The request no longer references its host page — whether the write-back completed, is
			// still in flight, or a restore pinned it — so the slot returns to the pool (ref_cnt 0).
			// ForceFree, not Release, because a not-yet-synced write-back target is never evictable
			// and would otherwise leak (the bug the review caught).
			if p.HostID() >= 0 {
				c.host.ForceFree(p.HostID())
			}
			delete(c.pages, k)
		}
	}
}
