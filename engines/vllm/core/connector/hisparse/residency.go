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
// The released-but-not-yet-reused GPU copy is revivable through the published copies map
// (coordinator.py:187-188@3b3ffc97: "Lets a host prefix hit come back GPU-resident"; adopted at
// :278-284, recorded at :361, dropped at :366 and on reuse at :456-459). A page whose device block
// is unpinned (Cold) keeps its GPU copy readable until the pool actually reuses that block, so a
// prefix hit on it comes back GPU-resident with NO transfer. ReuseBlock closes that window
// (_on_block_reused -> _drop_copy), after which a Cold page must Restore. This is tracked by the
// `revivable` flag below, set on ReleaseDevice and cleared on ReuseBlock, Revive or restart.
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
	// revivable records that this page's just-released GPU copy is still indexed in the published
	// copies map (coordinator.py:361@3b3ffc97) and so can come back GPU-resident with no transfer,
	// until the pool reuses its block. It is set when ReleaseDevice makes the page Cold, and cleared
	// by ReuseBlock (the pool reused the block, _on_block_reused -> _drop_copy :456-459) or once the
	// copy is adopted back (Revive). A page that is not yet Cold is never revivable this way.
	revivable bool
}

// NewPage is a freshly written GPU-copy page with no durable host copy yet.
func NewPage() *Page { return &Page{state: GPUCopy, hostID: -1, dirty: true} }

// Revivable reports whether a Cold page's released GPU copy is still indexed in the copies map, so
// a prefix hit on it comes back GPU-resident with no transfer (coordinator.py:278-284@3b3ffc97).
func (p *Page) Revivable() bool { return p.state == Cold && p.revivable }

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

// ReleaseDevice releases a host-synced page's device block: the page becomes cold, and its just-
// released GPU copy stays revivable (indexed in the copies map) until the pool reuses the block. It
// panics unless the page is host-synced — write-back-before-release forbids releasing a GPU copy or
// an in-flight write-back.
func (p *Page) ReleaseDevice() {
	if p.state != HostSynced {
		panic(fmt.Sprintf("hisparse: release of a %s device block (write-back-before-release)", p.state))
	}
	p.state = Cold
	// The released block's contents are still the host page's, so its GPU copy is indexed in the
	// copies map and readable until the block is reused (coordinator.py:361,456-459@3b3ffc97).
	p.revivable = true
}

// Revive brings a page back to resident use with NO transfer, the copies-map hit path
// (coordinator.py:278-284@3b3ffc97). Two windows qualify: a HostSynced page (already resident with a
// durable host copy — a no-op), and a Cold page whose released block the pool has not yet reused
// (Revivable), which comes back resident by adopting its surviving GPU copy. In both the page is
// left HOST-SYNCED (resident, clean, backed by the durable host copy) — vLLM adds an adopted page to
// pinned_clean and keeps it in valid_pages (coordinator.py:290-298@3b3ffc97), so it is
// host-synced-resident and can be released again by a later update_residency, and owes no write-back
// (NeedsWriteBack is false). A Cold page whose block has been reused (ReuseBlock) is not revivable
// and must Restore; ok is false there.
func (p *Page) Revive() (ok bool) {
	switch {
	case p.state == HostSynced:
		return true // already resident with a durable host copy
	case p.state == Cold && p.revivable:
		p.state = HostSynced
		p.dirty = false
		p.revivable = false
		return true
	default:
		return false
	}
}

// ReuseBlock closes a Cold page's copies-map window: the pool has reused the block that held its
// GPU copy (_on_block_reused -> _drop_copy, coordinator.py:456-459@3b3ffc97), so the page can no
// longer Revive and a later read must Restore from host. It is a no-op on a page that is not a
// revivable Cold page, so a doubled reuse signal cannot corrupt the state.
func (p *Page) ReuseBlock() {
	if p.state == Cold {
		p.revivable = false
	}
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
	p.revivable = false
}

// FinishRestore completes a restore: the page is resident again, backed by its durable host page,
// so it is host-synced (clean — it need not be written back before its next release — and
// re-releasable by a later update_residency, as vLLM keeps a restored page in pinned_clean +
// valid_pages). It panics unless a restore is in flight.
func (p *Page) FinishRestore() {
	if p.state != Restore {
		panic(fmt.Sprintf("hisparse: finish restore of a %s page", p.state))
	}
	p.state = HostSynced
	p.dirty = false
}

// Touch records new content written into a resident page, so its host copy is now stale and a
// later release must spill it first: the page becomes a dirty GPU copy. A revived or restored page
// (HostSynced, clean, backed by a durable host copy) is clean until touched; touching it makes it
// dirty again. It panics on a page that is not resident (a write-back/restore in flight, or cold).
func (p *Page) Touch() {
	if p.state != GPUCopy && p.state != HostSynced {
		panic(fmt.Sprintf("hisparse: touch of a %s page", p.state))
	}
	p.state = GPUCopy
	p.dirty = true
}

// NeedsWriteBack reports whether freeing this page's device block requires a spill first: a GPU
// copy whose content is not yet durable on host does; a clean restored page, already backed by a
// durable host copy, does not (coordinator.py:528-540 releases clean sealed pages;
// _complete_host_writes:1012-1051@3b3ffc97 frees a spilled page's blocks only on completion).
func (p *Page) NeedsWriteBack() bool { return p.state == GPUCopy && p.dirty }
