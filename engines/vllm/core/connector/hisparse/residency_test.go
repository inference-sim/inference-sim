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
	if p.State() != GPUCopy || p.NeedsWriteBack() {
		t.Fatalf("after finish restore: %s needsWB=%v, want gpu-copy and false (clean)", p.State(), p.NeedsWriteBack())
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

// Revive reclaims a host-synced page's still-present GPU copy without a transfer; a cold page
// cannot revive (its device block is gone).
func TestResidencyRevive(t *testing.T) {
	p := NewPage()
	p.StartWriteBack(2)
	p.FinishWriteBack()
	if ok := p.Revive(); !ok || p.State() != GPUCopy {
		t.Fatalf("revive of a host-synced page ok=%v state=%s, want true and gpu-copy", ok, p.State())
	}
	// Drive it cold and confirm revive now fails.
	p.StartWriteBack(2)
	p.FinishWriteBack()
	p.ReleaseDevice()
	if ok := p.Revive(); ok {
		t.Fatalf("revive of a cold page ok=%v, want false", ok)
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
