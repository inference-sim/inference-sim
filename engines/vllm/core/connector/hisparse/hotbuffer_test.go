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

// An admitted hot region draws the shared pool down and returns to it on release: a hot buffer is
// not a separate allocation. A region that fits the free blocks, with no shortfall to fund, is
// admitted whole (reclaimable and shortfall both zero).
func TestHotBufferLeaseIsSharedPool(t *testing.T) {
	h := NewHotBuffer(100, 10)
	if !h.Lease("r1", 8, 100, 0, 0) {
		t.Fatal("an 8-block region that fits 100 free blocks was refused")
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

// Admission is all-or-nothing and reclaim-funded, the two gates of try_preallocate_hot
// (coordinator.py:502-522@3b3ffc97): a region is admitted whole only when it both fits the free
// blocks and its shortfall is covered by reclaimable clean resident blocks; otherwise nothing is
// leased.
func TestHotBufferLeaseAllOrNothing(t *testing.T) {
	for _, c := range []struct {
		name                                   string
		upfront, available, reclaimable, short int
		wantOK                                 bool
		wantHeld                               int
	}{
		{"empty region refused", 0, 100, 100, 0, false, 0},
		{"fits, no shortfall", 8, 10, 0, 0, true, 8},
		{"does not fit the free blocks", 11, 10, 100, 0, false, 0},
		{"exactly fills the free blocks", 10, 10, 0, 0, true, 10},
		{"shortfall funded by reclaim", 4, 10, 6, 6, true, 4},
		{"shortfall exceeds reclaim", 4, 10, 5, 6, false, 0},
		{"shortfall exactly met", 4, 10, 6, 6, true, 4},
	} {
		t.Run(c.name, func(t *testing.T) {
			h := NewHotBuffer(100, 0)
			if got := h.Lease("r", c.upfront, c.available, c.reclaimable, c.short); got != c.wantOK {
				t.Fatalf("Lease=%v, want %v", got, c.wantOK)
			}
			if h.Held() != c.wantHeld {
				t.Fatalf("held %d, want %d (nothing is partly granted)", h.Held(), c.wantHeld)
			}
		})
	}
}

// A lease never overdraws the shared pool itself, even when the caller passes an `available` that
// does not account for what is already held (restores mtoslalibu review issue #3 under the
// all-or-nothing API): held is bounded by the pool, so Free never goes negative. Probe from the
// review: NewHotBuffer(10, 0), Lease("r", 5, 5, 0, 0) three times — the third must be refused.
func TestHotBufferLeaseNeverOverdrawsPool(t *testing.T) {
	h := NewHotBuffer(10, 0)
	got := []bool{
		h.Lease("r", 5, 5, 0, 0),
		h.Lease("r", 5, 5, 0, 0),
		h.Lease("r", 5, 5, 0, 0),
	}
	if got[0] != true || got[1] != true || got[2] != false {
		t.Fatalf("admissions %v, want [true true false] (the third overdraws the 10-block pool)", got)
	}
	if h.Held() != 10 {
		t.Fatalf("held %d, want 10 (the whole pool, never more)", h.Held())
	}
	if h.Free(0) < 0 {
		t.Fatalf("Free(0)=%d underflowed the shared pool", h.Free(0))
	}
}

// A refused region leaves the shared pool untouched: no partial grant can push Free negative.
func TestHotBufferRefusedLeaseLeavesPoolIntact(t *testing.T) {
	h := NewHotBuffer(10, 0)
	// 8 blocks resident leave 2 free; a 5-block region does not fit and cannot be funded.
	if h.Lease("r", 5, h.Free(8), 0, 0) {
		t.Fatal("a 5-block region was admitted into 2 free blocks")
	}
	if h.Held() != 0 {
		t.Fatalf("held %d after a refused region, want 0", h.Held())
	}
	if got := h.Free(8); got != 2 {
		t.Fatalf("Free(8)=%d, want 2 (the pool is untouched)", got)
	}
}

// A request's admitted regions accumulate — a running request charging a further hot group adds to
// what it holds — and releasing one request leaves the others.
func TestHotBufferLeaseAccumulatesPerRequest(t *testing.T) {
	h := NewHotBuffer(100, 0)
	if !h.Lease("r1", 3, 100, 0, 0) || !h.Lease("r1", 2, 100, 0, 0) || !h.Lease("r2", 5, 100, 0, 0) {
		t.Fatal("a region that fits was refused")
	}
	if h.Leased("r1") != 5 || h.Leased("r2") != 5 || h.Held() != 10 {
		t.Fatalf("r1=%d r2=%d held=%d, want 5 5 10", h.Leased("r1"), h.Leased("r2"), h.Held())
	}
	h.Release("r1")
	if h.Leased("r1") != 0 || h.Leased("r2") != 5 || h.Held() != 5 {
		t.Fatalf("after releasing r1: r1=%d r2=%d held=%d, want 0 5 5", h.Leased("r1"), h.Leased("r2"), h.Held())
	}
}
