// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

package hisparse

import "testing"

// newTestCoordinator is a coordinator with a host pool big enough for the test's pages and a shared
// GPU pool that never forces the watermark; the tests drive residency through the reads flag.
func newTestCoordinator() *Coordinator {
	// bytesPerPage 1 MiB, host pool 1 GiB -> 1024 pages; GPU pool 1000 blocks, watermark 100.
	return NewCoordinator(1.0, 1<<20, 1000, 100)
}

// The happy lifecycle: a sealed page is written back, becomes host-synced, its device block is
// released under a host-reading request (Cold), and — still inside the copies-map window — a read
// brings it back GPU-resident with NO transfer. This is the end-to-end exercise of the Page.Revive
// fidelity gap through the coordinator.
func TestCoordinatorReviveWindowNoTransfer(t *testing.T) {
	c := newTestCoordinator()
	c.SealPage("r", 0)

	jobID, ok := c.PlanWriteBack("r", 0)
	if !ok {
		t.Fatal("write-back of a sealed dirty page was refused")
	}
	if !c.HasPendingWork() || c.PendingTransfers() != 1 {
		t.Fatalf("pending=%d hasWork=%v, want 1 and true while the write-back is in flight", c.PendingTransfers(), c.HasPendingWork())
	}
	if !c.CompleteTransfer(jobID) {
		t.Fatal("completing the write-back failed")
	}
	if c.HasPendingWork() || c.PendingTransfers() != 0 {
		t.Fatalf("pending=%d hasWork=%v after completion, want 0 and false", c.PendingTransfers(), c.HasPendingWork())
	}
	if p := c.page("r", 0); p.State() != HostSynced {
		t.Fatalf("after write-back the page is %s, want host-synced", p.State())
	}

	// A request reading from host releases the clean page's device block.
	c.reads["r"] = true
	if released := c.UpdateResidency("r", []int{0}); released != 1 {
		t.Fatalf("UpdateResidency released %d blocks, want 1", released)
	}
	if p := c.page("r", 0); p.State() != Cold || !p.Revivable() {
		t.Fatalf("after release the page is %s revivable=%v, want cold and revivable", p.State(), p.Revivable())
	}

	// Still in the window: the read is zero-cost.
	if jobID, transferred := c.Read("r", 0); transferred || jobID != 0 {
		t.Fatalf("read in the revive window transferred=%v job=%d, want false and 0 (no transfer)", transferred, jobID)
	}
	if c.PendingTransfers() != 0 || c.HostToDeviceBytes() != 0 {
		t.Fatalf("a revive moved bytes: pending=%d h2d=%d, want 0 and 0", c.PendingTransfers(), c.HostToDeviceBytes())
	}
	// A revived page is resident again and backed by its durable host copy: host-synced-resident,
	// clean (no write-back owed), and re-releasable by a later UpdateResidency.
	if p := c.page("r", 0); p.State() != HostSynced || p.NeedsWriteBack() {
		t.Fatalf("after revive the page is %s needsWB=%v, want host-synced and clean", p.State(), p.NeedsWriteBack())
	}
	if released := c.UpdateResidency("r", []int{0}); released != 1 {
		t.Fatalf("a revived host-synced page is not re-releasable: UpdateResidency released %d, want 1", released)
	}
}

// Once the pool reuses the released block, the window is closed, so the read must restore from host:
// a restore transfer, and its bytes land in host_to_device_bytes. The over-restore the scaffold
// always took is now taken only when the copy is genuinely gone.
func TestCoordinatorReadAfterReuseRestores(t *testing.T) {
	c := newTestCoordinator()
	c.SealPage("r", 0)
	jobID, _ := c.PlanWriteBack("r", 0)
	c.CompleteTransfer(jobID)
	c.reads["r"] = true
	c.UpdateResidency("r", []int{0})

	// The pool reuses the block that held the GPU copy.
	c.ReuseBlock("r", 0)
	if c.page("r", 0).Revivable() {
		t.Fatal("the page is still revivable after its block was reused")
	}

	restoreID, transferred := c.Read("r", 0)
	if !transferred {
		t.Fatal("read of a reused cold page took the zero-cost path; a restore was required")
	}
	if c.PendingTransfers() != 1 {
		t.Fatalf("pending=%d, want 1 restore in flight", c.PendingTransfers())
	}
	if !c.CompleteTransfer(restoreID) {
		t.Fatal("completing the restore failed")
	}
	if got, want := c.HostToDeviceBytes(), int64(1<<20); got != want {
		t.Fatalf("host_to_device_bytes=%d, want %d (one page restored)", got, want)
	}
	// A restored page is resident again, backed by the durable host copy: host-synced-resident and
	// re-releasable, as vLLM keeps it in pinned_clean + valid_pages.
	if p := c.page("r", 0); p.State() != HostSynced {
		t.Fatalf("after restore the page is %s, want host-synced", p.State())
	}
	if released := c.UpdateResidency("r", []int{0}); released != 1 {
		t.Fatalf("a restored host-synced page is not re-releasable: UpdateResidency released %d, want 1", released)
	}
}

// Finishing a request with a write-back in flight does not leak its host page (mtoslalibu review:
// before the fix, Finish released only synced pages, then CompleteTransfer found the page gone and
// never freed the host block). The in-flight transfer is cancelled and the host page returns to the
// pool (ref_cnt 0 on finish).
func TestCoordinatorFinishDoesNotLeakInflightHostPage(t *testing.T) {
	c := newTestCoordinator()
	c.SealPage("r", 0)
	job, ok := c.PlanWriteBack("r", 0) // write-back in flight, host page allocated, not yet synced
	if !ok {
		t.Fatal("planning the write-back failed")
	}
	if c.HostUsage() == 0 {
		t.Fatal("an in-flight write-back's host page reads as 0 usage")
	}
	c.Finish("r")
	if c.HostUsage() != 0 {
		t.Fatalf("after Finish, host usage %v, want 0 (the in-flight page must not leak)", c.HostUsage())
	}
	if c.PendingTransfers() != 0 {
		t.Fatalf("Finish left %d transfers in flight, want 0 (they must be cancelled)", c.PendingTransfers())
	}
	// A late completion for the cancelled transfer is a harmless no-op (the page is gone).
	if c.CompleteTransfer(job) {
		t.Fatal("a cancelled transfer's completion was accepted; it should be unknown")
	}
	if c.HostUsage() != 0 {
		t.Fatalf("a late completion re-leaked the host page: usage %v, want 0", c.HostUsage())
	}
}

// Hot admission is the gate on reading from host: an all-or-nothing, reclaim-funded region
// (try_preallocate_hot) must be admitted before UpdateResidency will drop any resident page. A
// refused region leaves the request unable to read from host, so its clean pages stay pinned.
func TestCoordinatorHotAdmissionGatesResidency(t *testing.T) {
	c := newTestCoordinator()
	c.SealPage("r", 0)
	id, _ := c.PlanWriteBack("r", 0)
	c.CompleteTransfer(id)

	// A region that does not fit the free blocks is refused: the request cannot read from host.
	if c.TryPreallocateHot("r", 8, 4 /*available*/, 0, 0) {
		t.Fatal("an 8-block region was admitted into 4 free blocks")
	}
	if c.ReadsFromHost("r") {
		t.Fatal("request reads from host after a refused hot region")
	}
	if released := c.UpdateResidency("r", []int{0}); released != 0 {
		t.Fatalf("UpdateResidency released %d without a hot region, want 0", released)
	}

	// A region that fits is admitted, and now residency may drop the clean page.
	if !c.TryPreallocateHot("r", 4, 4, 0, 0) {
		t.Fatal("a 4-block region that fits 4 free blocks was refused")
	}
	if !c.ReadsFromHost("r") || c.HotHeld() != 4 {
		t.Fatalf("after admission reads=%v held=%d, want true and 4", c.ReadsFromHost("r"), c.HotHeld())
	}
	if released := c.UpdateResidency("r", []int{0}); released != 1 {
		t.Fatalf("UpdateResidency released %d with a hot region, want 1", released)
	}
}

// Finishing a request returns its hot lease to the shared pool and stops tracking its pages.
func TestCoordinatorFinishReleasesHot(t *testing.T) {
	c := newTestCoordinator()
	c.SealPage("r", 0)
	c.TryPreallocateHot("r", 5, 100, 0, 0)
	if c.HotHeld() != 5 {
		t.Fatalf("held %d after admission, want 5", c.HotHeld())
	}
	c.Finish("r")
	if c.HotHeld() != 0 || c.ReadsFromHost("r") || c.page("r", 0) != nil {
		t.Fatalf("after finish held=%d reads=%v page=%v, want 0 false nil", c.HotHeld(), c.ReadsFromHost("r"), c.page("r", 0))
	}
}

// Write-back-before-release holds through the coordinator: a page with no durable host copy is not
// released by UpdateResidency even when the request reads from host (only HostSynced pages release).
func TestCoordinatorResidencyReleasesOnlyHostSynced(t *testing.T) {
	c := newTestCoordinator()
	c.SealPage("r", 0) // a dirty GPU copy, never written back
	c.reads["r"] = true
	if released := c.UpdateResidency("r", []int{0}); released != 0 {
		t.Fatalf("released %d of a not-yet-synced page, want 0 (write-back-before-release)", released)
	}
	if p := c.page("r", 0); p.State() != GPUCopy {
		t.Fatalf("page is %s, want gpu-copy (untouched)", p.State())
	}
}
