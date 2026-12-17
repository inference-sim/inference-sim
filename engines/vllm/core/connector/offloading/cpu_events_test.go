// Original to blis-vllm.

package offloading

import (
	"reflect"
	"testing"
)

// The CPU tier publishes a BlockStored when a store completes and a BlockRemoved when a chunk is
// evicted, both medium CPU, but only once events are enabled (the global enable_kv_cache_events).
// This is what reaches the router so it indexes the CPU tier, not the GPU cache alone (#3085).

func cpuKey(b byte) Key { return makeKey([]byte{0, 0, 0, 0, 0, 0, 0, b}, 0) }

// TestCPUEvents_OffByDefault: with events never enabled, a store and an eviction record nothing, so
// a run that publishes no KV events stays byte-identical (INV-6).
func TestCPUEvents_OffByDefault(t *testing.T) {
	m := newCPUManager(1)
	a := newReqAccess("r")
	k1, k2 := cpuKey(1), cpuKey(2)
	if _, ok := m.prepareStore([]Key{k1}, a, false); !ok {
		t.Fatal("prepareStore k1")
	}
	m.completeStore([]Key{k1}, true)
	if _, ok := m.prepareStore([]Key{k2}, a, false); !ok { // evicts k1
		t.Fatal("prepareStore k2")
	}
	if ev := m.takeEvents(); ev != nil {
		t.Fatalf("events off, got %v", ev)
	}
}

// TestCPUEvents_StoreThenEvict: a completed store is one BlockStored, and the eviction that makes
// room for the next store is one BlockRemoved, each medium CPU, in that order.
func TestCPUEvents_StoreThenEvict(t *testing.T) {
	m := newCPUManager(1) // one chunk: the second store evicts the first
	m.enableEvents()
	a := newReqAccess("r")
	k1, k2 := cpuKey(1), cpuKey(2)

	if _, ok := m.prepareStore([]Key{k1}, a, false); !ok {
		t.Fatal("prepareStore k1")
	}
	// Preparing a store records nothing until it completes.
	if ev := m.takeEvents(); len(ev) != 0 {
		t.Fatalf("prepareStore alone recorded %v", ev)
	}
	m.completeStore([]Key{k1}, true)
	if got, want := m.takeEvents(), []Event{{Keys: []Key{k1}, Medium: MediumCPU}}; !reflect.DeepEqual(got, want) {
		t.Fatalf("after store: got %v, want %v", got, want)
	}

	// The next store evicts k1 (ready and unpinned), which is one BlockRemoved; k2's own store is
	// announced only when it completes.
	if _, ok := m.prepareStore([]Key{k2}, a, false); !ok {
		t.Fatal("prepareStore k2")
	}
	if got, want := m.takeEvents(), []Event{{Keys: []Key{k1}, Medium: MediumCPU, Removed: true}}; !reflect.DeepEqual(got, want) {
		t.Fatalf("after eviction: got %v, want %v", got, want)
	}
	m.completeStore([]Key{k2}, true)
	if got, want := m.takeEvents(), []Event{{Keys: []Key{k2}, Medium: MediumCPU}}; !reflect.DeepEqual(got, want) {
		t.Fatalf("after second store: got %v, want %v", got, want)
	}
}

// TestCPUEvents_FailedStoreRecordsNothing: a store the engine never completes successfully is not
// announced (the engine does not model a failed offload transfer; a key that never stored was never
// announced, so no removal is owed either).
func TestCPUEvents_FailedStoreRecordsNothing(t *testing.T) {
	m := newCPUManager(2)
	m.enableEvents()
	a := newReqAccess("r")
	k1 := cpuKey(1)
	if _, ok := m.prepareStore([]Key{k1}, a, false); !ok {
		t.Fatal("prepareStore")
	}
	m.completeStore([]Key{k1}, false)
	if ev := m.takeEvents(); len(ev) != 0 {
		t.Fatalf("failed store recorded %v", ev)
	}
}

// TestCPUKey_HashAndGroup: a key round-trips to the block hash and group a published event carries.
func TestCPUKey_HashAndGroup(t *testing.T) {
	hash := []byte{1, 2, 3, 4, 5, 6, 7, 8}
	k := makeKey(hash, 3)
	if got := k.Group(); got != 3 {
		t.Errorf("Group() = %d, want 3", got)
	}
	if got := k.HashBytes(); !reflect.DeepEqual(got, hash) {
		t.Errorf("HashBytes() = %v, want %v", got, hash)
	}
}
