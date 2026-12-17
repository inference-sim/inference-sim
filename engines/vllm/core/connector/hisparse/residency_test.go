// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

package hisparse

import "testing"

// The happy path: a freshly written GPU copy is written back, released to cold, selected,
// restored, and back to a GPU copy.
func TestResidencyFullCycle(t *testing.T) {
	p := NewPage()
	if p.State() != GPUCopy {
		t.Fatalf("fresh page is %s, want gpu-copy", p.State())
	}
	p.StartWriteBack(7)
	if p.State() != WriteBack || p.HostID() != 7 {
		t.Fatalf("after start write-back: %s host=%d, want write-back and 7", p.State(), p.HostID())
	}
	p.FinishWriteBack()
	if p.State() != HostSynced {
		t.Fatalf("after finish write-back: %s, want host-synced", p.State())
	}
	p.ReleaseDevice()
	if p.State() != Cold {
		t.Fatalf("after release: %s, want cold", p.State())
	}
	p.StartRestore()
	if p.State() != Restore {
		t.Fatalf("after start restore: %s, want restore", p.State())
	}
	p.FinishRestore()
	if p.State() != HostSynced || p.NeedsWriteBack() {
		t.Fatalf("after finish restore: %s needsWB=%v, want host-synced and false (clean, resident)", p.State(), p.NeedsWriteBack())
	}
}

// Write-back-before-release: a device block may not be released while the page is a GPU copy or
// its write-back is still in flight.
func TestResidencyReleaseRequiresHostSync(t *testing.T) {
	for _, c := range []struct {
		name  string
		setup func(*Page)
	}{
		{"gpu copy", func(p *Page) {}},
		{"write-back in flight", func(p *Page) { p.StartWriteBack(1) }},
	} {
		t.Run(c.name, func(t *testing.T) {
			p := NewPage()
			c.setup(p)
			defer func() {
				if recover() == nil {
					t.Fatalf("release of a %s page did not panic", p.State())
				}
			}()
			p.ReleaseDevice()
		})
	}
}

// A dirty GPU copy needs a write-back before release; a clean restored page does not.
func TestResidencyNeedsWriteBack(t *testing.T) {
	p := NewPage()
	if !p.NeedsWriteBack() {
		t.Fatal("a freshly written GPU copy is clean, want dirty")
	}
	p.StartWriteBack(1)
	p.FinishWriteBack()
	p.ReleaseDevice()
	p.StartRestore()
	p.FinishRestore()
	if p.NeedsWriteBack() {
		t.Fatal("a clean restored page needs a write-back")
	}
	p.Touch()
	if !p.NeedsWriteBack() {
		t.Fatal("a touched GPU copy does not need a write-back")
	}
}

// Revive of a host-synced page is a no-op: it is already resident with a durable host copy.
func TestResidencyRevive(t *testing.T) {
	p := NewPage()
	p.StartWriteBack(2)
	p.FinishWriteBack()
	if ok := p.Revive(); !ok || p.State() != HostSynced {
		t.Fatalf("revive of a host-synced page ok=%v state=%s, want true and host-synced", ok, p.State())
	}
}

// A Cold page's just-released GPU copy stays revivable (indexed in the copies map) until the pool
// reuses its block, so a prefix hit comes back resident (host-synced) with no transfer and no
// write-back owed (coordinator.py:278-298,361@3b3ffc97). The window closes on ReuseBlock, after
// which the page must Restore.
func TestResidencyColdReviveWindow(t *testing.T) {
	cold := func() *Page {
		p := NewPage()
		p.StartWriteBack(2)
		p.FinishWriteBack()
		p.ReleaseDevice()
		return p
	}

	// Still within the window: revive is a zero-cost, clean return to resident use (host-synced).
	p := cold()
	if !p.Revivable() {
		t.Fatal("a freshly released cold page is not revivable; the copies-map window is closed")
	}
	if ok := p.Revive(); !ok || p.State() != HostSynced || p.NeedsWriteBack() {
		t.Fatalf("cold revive ok=%v state=%s needsWB=%v, want true host-synced and clean", ok, p.State(), p.NeedsWriteBack())
	}

	// After the pool reuses the block, the copy is gone: no revive, a restore is required.
	q := cold()
	q.ReuseBlock()
	if q.Revivable() {
		t.Fatal("a cold page whose block was reused is still revivable; the window did not close")
	}
	if ok := q.Revive(); ok {
		t.Fatalf("revive of a reused cold page ok=%v, want false (must restore)", ok)
	}
	q.StartRestore()
	if q.State() != Restore {
		t.Fatalf("after start restore: %s, want restore", q.State())
	}
}

// A restore is only legal from cold with a host backing.
func TestResidencyRestoreOnlyFromCold(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("restore of a gpu-copy page did not panic")
		}
	}()
	NewPage().StartRestore()
}
