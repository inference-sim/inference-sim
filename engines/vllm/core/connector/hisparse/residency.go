// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/hisparse/coordinator.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// The HiSparseCoordinator residency: _plan_page_transfers, _complete_host_writes, the copies map.

package hisparse

import "fmt"

// Residency is a page's residency state as the HiSparseCoordinator owns it (vLLM frames the states
// implicitly, through pending_spills, the published copies map and the host manager's blocks,
// rather than as one enum; this makes them explicit). The coordinator plans spills and restores in
// _plan_page_transfers (vllm/v1/hisparse/coordinator.py:771-831@3b3ffc97) and frees a page's device
// block only once its spill completes, in _complete_host_writes (:1012-1051@3b3ffc97) — so a
// device block is never released before its host copy is durable (write-back-before-release). A
// cold page the request reads again is restored from host (restore=True, :724-770).
//
// SIMPLIFICATION (scaffold): vLLM also keeps a released-but-not-yet-reused GPU copy revivable
// through the published copies map (coordinator.py:187-188@3b3ffc97: "Lets a host prefix hit come
// back GPU-resident"; adopted at :278-284, recorded at :361, popped at :366), so a page whose
// device block is unpinned can come back with NO transfer until the pool actually reuses that
// block. This model does NOT represent that window: once ReleaseDevice makes a page Cold it must
// Restore (Revive reports ok only while still device-resident), a conservative over-restore vs the
// pin. The copies-map revival must be added when HiSparseCoordinator is wired in (#2610).
type Residency int

const (
	// GPUCopy is a page present on GPU whose authoritative copy is the device block. A newly
	// written sealed page is a GPU copy until it is spilled.
	GPUCopy Residency = iota
	// WriteBack is a GPU copy whose spill to the host pool is in flight (a _PendingSpill with
	// restore=False). Its device block may not be freed yet (write-back-before-release).
	WriteBack
	// HostSynced is a page whose spill (or host import) has completed: the host copy is durable,
	// the device block may be freed, and the page is publishable as a host prefix
	// (_publish_host_blocks_if_ready, coordinator.py:621-647@3b3ffc97).
	HostSynced
	// Cold is a host-synced page whose device block has been freed: it lives only in the host pool
	// until the request reads it again.
	Cold
	// Restore is a cold page whose restore (host page -> resident rows) is in flight, a
	// _PendingSpill with restore=True (coordinator.py:724-770@3b3ffc97).
	Restore
)

func (r Residency) String() string {
	switch r {
	case GPUCopy:
		return "gpu-copy"
	case WriteBack:
		return "write-back"
	case HostSynced:
		return "host-synced"
	case Cold:
		return "cold"
	case Restore:
		return "restore"
	}
	return fmt.Sprintf("residency(%d)", int(r))
}

// Page is one page's residency state in the coordinator. The zero Page is a fresh GPU copy with no
// host backing.
type Page struct {
	state  Residency
	hostID int  // the host page (host_block_id) backing this page once a spill starts; -1 for none.
	dirty  bool // the resident page has content not yet durable on host (needs a spill before free).
}

// NewPage is a freshly written GPU-copy page with no durable host copy yet.
func NewPage() *Page { return &Page{state: GPUCopy, hostID: -1, dirty: true} }

// State is the page's current residency.
func (p *Page) State() Residency { return p.state }

// HostID is the host page backing this page, or -1 when none is assigned.
func (p *Page) HostID() int { return p.hostID }

// StartWriteBack begins a write-back of a GPU copy into host page hostID. It panics unless the page
// is a GPU copy, a caller error: only a GPU copy is written back.
func (p *Page) StartWriteBack(hostID int) {
	if p.state != GPUCopy {
		panic(fmt.Sprintf("hisparse: write-back of a %s page", p.state))
	}
	p.state = WriteBack
	p.hostID = hostID
}

// FinishWriteBack completes the in-flight write-back: the page is host-synced and no longer dirty.
// It panics unless a write-back is in flight.
func (p *Page) FinishWriteBack() {
	if p.state != WriteBack {
		panic(fmt.Sprintf("hisparse: finish write-back of a %s page", p.state))
	}
	p.state = HostSynced
	p.dirty = false
}

// ReleaseDevice releases a host-synced page's device block: the page becomes cold. It panics unless
// the page is host-synced — write-back-before-release forbids releasing a GPU copy or an in-flight
// write-back.
func (p *Page) ReleaseDevice() {
	if p.state != HostSynced {
		panic(fmt.Sprintf("hisparse: release of a %s device block (write-back-before-release)", p.state))
	}
	p.state = Cold
}

// Revive reclaims a host-synced page's still-present GPU copy without a transfer: while the device
// block is still held (HostSynced) the page returns to GPU use. Reported ok only from HostSynced; a
// Cold page must Restore here. NOTE (scaffold simplification): the pin also revives a released
// (unpinned) page via the copies map until its block is reused (see the Residency doc and #2610);
// that window is not modelled here, so Cold always restores.
func (p *Page) Revive() (ok bool) {
	if p.state != HostSynced {
		return false
	}
	p.state = GPUCopy
	return true
}

// StartRestore begins a restore of a cold page from its host row into a hot physical row. It panics
// unless the page is cold and has a host backing.
func (p *Page) StartRestore() {
	if p.state != Cold {
		panic(fmt.Sprintf("hisparse: restore of a %s page", p.state))
	}
	if p.hostID < 0 {
		panic("hisparse: restore of a cold page with no host backing")
	}
	p.state = Restore
}

// FinishRestore completes a restore: the page is a GPU copy again, backed by its host page (clean,
// so it need not be written back before its next release). It panics unless a restore is in flight.
func (p *Page) FinishRestore() {
	if p.state != Restore {
		panic(fmt.Sprintf("hisparse: finish restore of a %s page", p.state))
	}
	p.state = GPUCopy
	p.dirty = false
}

// Touch marks a GPU copy as having content not yet durable on host, so a later release must spill
// it first. A page restored from a durable host copy (FinishRestore) is clean until touched. It
// panics unless the page is a GPU copy.
func (p *Page) Touch() {
	if p.state != GPUCopy {
		panic(fmt.Sprintf("hisparse: touch of a %s page", p.state))
	}
	p.dirty = true
}

// NeedsWriteBack reports whether freeing this page's device block requires a spill first: a GPU
// copy whose content is not yet durable on host does; a clean restored page, already backed by a
// durable host copy, does not (coordinator.py:528-540 releases clean sealed pages;
// _complete_host_writes:1012-1051@3b3ffc97 frees a spilled page's blocks only on completion).
func (p *Page) NeedsWriteBack() bool { return p.state == GPUCopy && p.dirty }
