// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

package hisparse

import "testing"

// A request reads from host only strictly below the transition watermark; at or above it the
// context fits on GPU and no hot buffer is needed (coordinator.py:538-540@3b3ffc97).
func TestHotBufferWatermarkTrigger(t *testing.T) {
	h := NewHotBuffer(100, 10) // 100-block pool, watermark 10 free
	for _, c := range []struct {
		name        string
		residentUse int
		want        bool
	}{
		{"plenty free", 50, false},  // 50 free > 10
		{"at watermark", 90, false}, // 10 free == 10: returns early, no hot buffer
		{"below watermark", 91, true},
		{"pool exhausted", 100, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := h.MustReadFromHost(c.residentUse); got != c.want {
				t.Errorf("MustReadFromHost(%d)=%v, want %v (free=%d)", c.residentUse, got, c.want, h.Free(c.residentUse))
			}
		})
	}
}

// A lease draws the shared pool down and returns to it on release: a hot buffer is not a separate
// allocation.
func TestHotBufferLeaseIsSharedPool(t *testing.T) {
	h := NewHotBuffer(100, 10)
	if h.Lease("r1", 8) != 8 {
		t.Fatal("full lease not granted from an empty pool")
	}
	if h.Held() != 8 || h.Leased("r1") != 8 {
		t.Fatalf("held %d leased %d, want 8 and 8", h.Held(), h.Leased("r1"))
	}
	// With 20 blocks resident, free is 100-20-8 = 72.
	if got := h.Free(20); got != 72 {
		t.Errorf("free %d, want 72", got)
	}
	h.Release("r1")
	if h.Held() != 0 || h.Leased("r1") != 0 {
		t.Fatalf("after release held %d leased %d, want 0 and 0", h.Held(), h.Leased("r1"))
	}
}

// A lease never overdraws the shared pool: a request gets what is left.
func TestHotBufferLeaseBounded(t *testing.T) {
	h := NewHotBuffer(10, 0)
	if got := h.Lease("r1", 6); got != 6 {
		t.Fatalf("lease %d, want 6", got)
	}
	if got := h.Lease("r2", 8); got != 4 { // only 4 left
		t.Fatalf("overdraw lease %d, want 4", got)
	}
	if h.Held() != 10 {
		t.Fatalf("held %d, want the whole 10-block pool", h.Held())
	}
	if got := h.Lease("r3", 1); got != 0 {
		t.Fatalf("lease from an exhausted pool %d, want 0", got)
	}
}

// A request's leases accumulate, and releasing one request leaves the others.
func TestHotBufferLeaseAccumulatesPerRequest(t *testing.T) {
	h := NewHotBuffer(100, 0)
	h.Lease("r1", 3)
	h.Lease("r1", 2)
	h.Lease("r2", 5)
	if h.Leased("r1") != 5 || h.Leased("r2") != 5 || h.Held() != 10 {
		t.Fatalf("r1=%d r2=%d held=%d, want 5 5 10", h.Leased("r1"), h.Leased("r2"), h.Held())
	}
	h.Release("r1")
	if h.Leased("r1") != 0 || h.Leased("r2") != 5 || h.Held() != 5 {
		t.Fatalf("after releasing r1: r1=%d r2=%d held=%d, want 0 5 5", h.Leased("r1"), h.Leased("r2"), h.Held())
	}
}
