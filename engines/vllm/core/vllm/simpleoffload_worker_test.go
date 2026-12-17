// Original to blis-vllm.

package vllm

import (
	"errors"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/simplecpu"
	"github.com/inference-sim/inference-sim/engines/vllm/core/placement"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// These exercise the SimpleCPUOffloadConnector worker side (simpleoffloadworker.go) directly, the
// way offload_test.go exercises *offload's: a run/replay e2e (cmd) cannot catch a wrong Move.Tier or
// a miscomputed token count, because both legs price with the same code, so their parity holds while
// the number is wrong. These assert the move each step issues, and the store/load/flush completion
// feedback, at the worker's own interface.

const workerBlockSize = 16

// drive one step's metadata through the worker.
func workerStep(o *simpleOffload, batch int, m simplecpu.Meta) []engine.Transfer {
	return o.started(batch, m)
}

// TestSimpleOffloadWorkerPricesTheMovePerBackend checks that a load reads from the tier and a store
// writes to it, each at the backend's catalog device, sized blocks x block_size. The device is the
// table axis so a mutation that prices either backend at the wrong tier is caught.
func TestSimpleOffloadWorkerPricesTheMovePerBackend(t *testing.T) {
	for _, c := range []struct {
		name          string
		device, label string
	}{
		{"cpu backend", placement.CPUDRAM, "cpu"},
		{"disk backend", "nvme_gen4_local", "storage"},
	} {
		t.Run(c.name, func(t *testing.T) {
			o := newSimpleOffload(workerBlockSize, 1, plan.Endpoint{}, c.device, c.label)
			out := workerStep(o, 1, simplecpu.Meta{
				LoadEvent: 10, LoadGPU: []int{1, 2, 3}, LoadEventToReqs: map[int][]string{10: {"reqA"}},
				StoreEvent: 20, StoreGPU: []int{4, 5},
			})
			if len(out) != 2 {
				t.Fatalf("started returned %d transfers, want a load and a store: %+v", len(out), out)
			}
			load, store := out[0], out[1]
			if load.Kind != engine.TransferLoad || store.Kind != engine.TransferStore {
				t.Fatalf("want [load, store] in that order, got [%s, %s]", load.Kind, store.Kind)
			}
			// A load reads from the tier; a store writes to it. A flipped direction fails Validate.
			if load.Move.Kind != plan.TransferFromTier {
				t.Errorf("load Move.Kind %q, want from_tier", load.Move.Kind)
			}
			if store.Move.Kind != plan.TransferToTier {
				t.Errorf("store Move.Kind %q, want to_tier", store.Move.Kind)
			}
			for _, tr := range out {
				if tr.Move.Tier != c.device {
					t.Errorf("transfer %d Move.Tier %q, want the backend device %q", tr.ID, tr.Move.Tier, c.device)
				}
				if tr.Tier != c.label {
					t.Errorf("transfer %d Tier label %q, want %q", tr.ID, tr.Tier, c.label)
				}
				if err := tr.Validate(); err != nil {
					t.Errorf("transfer %d does not describe a consistent move: %v", tr.ID, err)
				}
			}
			// Tokens are blocks x block_size, and the report and the Move agree. A load of 3 blocks is
			// 48 tokens, a store of 2 is 32.
			if load.Tokens != 3*workerBlockSize || int(load.Move.Tokens) != load.Tokens {
				t.Errorf("load tokens %d (Move %d), want %d", load.Tokens, load.Move.Tokens, 3*workerBlockSize)
			}
			if store.Tokens != 2*workerBlockSize || int(store.Move.Tokens) != store.Tokens {
				t.Errorf("store tokens %d (Move %d), want %d", store.Tokens, store.Move.Tokens, 2*workerBlockSize)
			}
		})
	}
}

// TestSimpleOffloadWorkerReportsCompletions checks that a store reports its world_size count at once
// and a load reports its requests in finished_recving, both only after the transfer is done.
func TestSimpleOffloadWorkerReportsCompletions(t *testing.T) {
	const world = 2
	o := newSimpleOffload(workerBlockSize, world, plan.Endpoint{}, placement.CPUDRAM, "cpu")
	out := workerStep(o, 1, simplecpu.Meta{
		LoadEvent: 10, LoadGPU: []int{1}, LoadEventToReqs: map[int][]string{10: {"reqA"}},
		StoreEvent: 20, StoreGPU: []int{2},
	})
	loadID, storeID := out[0].ID, out[1].ID

	// Nothing is reported before the transfers finish.
	if w, recv := o.take(1); w != nil || len(recv) != 0 {
		t.Fatalf("take before any done reported worker=%v recv=%v, want nothing", w, recv)
	}
	if err := o.done(storeID, true); err != nil {
		t.Fatalf("done(store): %v", err)
	}
	if err := o.done(loadID, true); err != nil {
		t.Fatalf("done(load): %v", err)
	}
	w, recv := o.take(2)
	if got := w[20]; got != world {
		t.Errorf("store event 20 completed at count %d, want world_size %d", got, world)
	}
	if len(recv) != 1 || recv[0] != "reqA" {
		t.Errorf("finished_recving %v, want [reqA]", recv)
	}
	// The outcome is drained: a second take reports nothing.
	if w, recv := o.take(3); w != nil || len(recv) != 0 {
		t.Errorf("second take reported worker=%v recv=%v, want nothing", w, recv)
	}
}

// TestSimpleOffloadWorkerRefusesFailuresAndUnknowns checks that a failed transfer is refused as not
// modelled and an unknown id is ErrUnknownTransfer -- neither is swallowed.
func TestSimpleOffloadWorkerRefusesFailuresAndUnknowns(t *testing.T) {
	o := newSimpleOffload(workerBlockSize, 1, plan.Endpoint{}, placement.CPUDRAM, "cpu")
	out := workerStep(o, 1, simplecpu.Meta{StoreEvent: 20, StoreGPU: []int{1}})
	id := out[0].ID
	if err := o.done(id, false); err == nil {
		t.Error("done(failed) returned nil, want a not-modelled error")
	}
	if err := o.done(9999, true); !errors.Is(err, engine.ErrUnknownTransfer) {
		t.Errorf("done(unknown) = %v, want ErrUnknownTransfer", err)
	}
}

// TestSimpleOffloadWorkerFlushDrainsInFlightAndLaterDoneIsNoOp checks the preemption path: a
// NeedFlush step drains the transfers in flight with its own applied output, and the real
// TransferDone that lands later changes nothing (the early set).
func TestSimpleOffloadWorkerFlushDrainsInFlightAndLaterDoneIsNoOp(t *testing.T) {
	const world = 2
	o := newSimpleOffload(workerBlockSize, world, plan.Endpoint{}, placement.CPUDRAM, "cpu")
	store := workerStep(o, 1, simplecpu.Meta{StoreEvent: 20, StoreGPU: []int{1}})
	storeID := store[0].ID

	// A preemption step: no load/store of its own, but it flushes the in-flight store.
	if out := workerStep(o, 2, simplecpu.Meta{LoadEvent: simplecpu.InvalidJob, StoreEvent: simplecpu.InvalidJob, NeedFlush: true}); len(out) != 0 {
		t.Fatalf("a flush step issued %d transfers, want none: %+v", len(out), out)
	}
	w, _ := o.take(2)
	if w[20] != world {
		t.Fatalf("flush did not drain the in-flight store (event 20 at count %d, want %d); the flush was vacuous", w[20], world)
	}
	// The store's real TransferDone now lands: it is a no-op, not an error and not a second completion.
	if err := o.done(storeID, true); err != nil {
		t.Errorf("late done of a flushed store = %v, want nil (no-op)", err)
	}
	if w, recv := o.take(3); w != nil || len(recv) != 0 {
		t.Errorf("the flushed store completed twice: take reported worker=%v recv=%v", w, recv)
	}
}
