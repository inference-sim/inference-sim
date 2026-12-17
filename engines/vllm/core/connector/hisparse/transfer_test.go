// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

package hisparse

import "testing"

// Pending counts the jobs in flight and keeps the engine stepping; a completion drops the count
// and returns the job.
func TestTransfersStartCompletePending(t *testing.T) {
	tr := NewTransfers()
	if tr.HasPendingPushWork() {
		t.Fatal("an empty state machine has pending push work")
	}
	a := tr.Start(RestoreDir, "r1", 2, 5)
	b := tr.Start(WriteBackDir, "r1", 1, 6)
	if tr.Pending() != 2 || !tr.HasPendingPushWork() {
		t.Fatalf("pending %d push=%v, want 2 and true", tr.Pending(), tr.HasPendingPushWork())
	}
	if a == b {
		t.Fatal("two jobs share an id")
	}
	j, ok := tr.Complete(a)
	if !ok || j.Dir != RestoreDir || j.ReqID != "r1" || j.Pages != 2 {
		t.Fatalf("completed job %+v ok=%v, want the restore of 2 pages", j, ok)
	}
	if tr.Pending() != 1 {
		t.Fatalf("pending %d after one completion, want 1", tr.Pending())
	}
	if _, ok := tr.Complete(a); ok {
		t.Fatal("a doubled completion succeeded")
	}
	tr.Complete(b)
	if tr.Pending() != 0 || tr.HasPendingPushWork() {
		t.Fatalf("pending %d push=%v after all complete, want 0 and false", tr.Pending(), tr.HasPendingPushWork())
	}
}

// Only a restore moves host-to-device bytes; a write-back moves none.
func TestTransfersHostToDeviceBytes(t *testing.T) {
	const bpp = 1 << 16
	restore := Job{Dir: RestoreDir, Pages: 3}
	if got := restore.HostToDeviceBytes(bpp); got != 3*bpp {
		t.Errorf("restore bytes %d, want %d", got, 3*bpp)
	}
	wb := Job{Dir: WriteBackDir, Pages: 3}
	if got := wb.HostToDeviceBytes(bpp); got != 0 {
		t.Errorf("write-back host-to-device bytes %d, want 0", got)
	}
}

func TestTransfersStartZeroPagesPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("a zero-page transfer did not panic")
		}
	}()
	NewTransfers().Start(RestoreDir, "r1", 0, 1)
}
