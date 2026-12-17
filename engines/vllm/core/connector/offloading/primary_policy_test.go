// SPDX-License-Identifier: Apache-2.0
// Regression contracts for CPUPrimary reaching the cache through the active policy (p.m.pol), not
// the LRU-only p.m.lru field. newCPUManagerPolicy(_, "arc") leaves p.m.lru nil (cpu.go:289-293),
// so IsEvictable (cpu/manager.py:244-248@3b3ffc97) and DeferWriteRelease
// (tiering/manager.py:314-344@3b3ffc97) must dispatch through pol.get/pol.remove, which vLLM does
// (self._policy.get / self._policy.remove). The tiering manager holds the CPU tier as
// &CPUPrimary{m: cpu} (offloading.go:400), so this reproduces that path for both policies.
package offloading

import "testing"

// TestCPUPrimaryEvictionHooksReachActivePolicy drives IsEvictable, DeferWriteRelease and
// ReleaseDeferredWrite on a CPU tier built with each eviction policy, including "arc" whose manager
// has a nil p.m.lru. Before the fix the ARC case nil-derefs on p.m.lru; both policies must now give
// the same answers (ARC works everywhere LRU does).
func TestCPUPrimaryEvictionHooksReachActivePolicy(t *testing.T) {
	for _, policyName := range []string{"lru", "arc"} {
		t.Run(policyName, func(t *testing.T) {
			// The exact tiering construction: a policy-selected manager wrapped as a primary tier.
			cpu := newCPUManagerPolicy(8, policyName)
			if policyName == "arc" && cpu.lru != nil {
				t.Fatalf("arc manager unexpectedly has a non-nil lru field")
			}
			p := &CPUPrimary{m: cpu}

			// Store two keys to ready state (prepare_store then complete_store).
			ready := NewAccess("r-ready")
			kReady, kReady2 := ak("a"), ak("b")
			ready.SetPosition(kReady, 16)
			ready.SetPosition(kReady2, 32)
			p.OnNewRequest(ready)
			if _, ok := p.PrepareStore([]Key{kReady, kReady2}, ready, false); !ok {
				t.Fatalf("%s: PrepareStore(ready) failed", policyName)
			}
			p.CompleteStore([]Key{kReady, kReady2}, true)

			// A ready, unpinned chunk is evictable; an absent key is not. Pre-fix: nil deref on arc.
			if !p.IsEvictable(kReady) {
				t.Fatalf("%s: IsEvictable(ready) = false, want true", policyName)
			}
			if p.IsEvictable(ak("absent")) {
				t.Fatalf("%s: IsEvictable(absent) = true, want false", policyName)
			}

			// A pending write (prepared, not completed) is not yet evictable (ref_cnt -1) but must
			// not panic reaching the policy.
			pend := NewAccess("r-pend")
			kPend := ak("c")
			pend.SetPosition(kPend, 16)
			p.OnNewRequest(pend)
			if _, ok := p.PrepareStore([]Key{kPend}, pend, false); !ok {
				t.Fatalf("%s: PrepareStore(pending) failed", policyName)
			}
			if p.IsEvictable(kPend) {
				t.Fatalf("%s: IsEvictable(pending) = true, want false (ref_cnt -1)", policyName)
			}
			if found, _ := p.Lookup(kPend); !found {
				t.Fatalf("%s: pending key not found before defer", policyName)
			}

			// DeferWriteRelease fails the pending write via the policy: the key leaves the cache and
			// its chunk is held deferred (out of the free pool) until ReleaseDeferredWrite. Pre-fix:
			// nil deref on arc.
			ids := p.DeferWriteRelease([]Key{kPend})
			if len(ids) != 1 {
				t.Fatalf("%s: DeferWriteRelease returned %d ids, want 1", policyName, len(ids))
			}
			if found, _ := p.Lookup(kPend); found {
				t.Fatalf("%s: pending key still cached after DeferWriteRelease", policyName)
			}
			if p.NumDeferredRelease() != 1 {
				t.Fatalf("%s: NumDeferredRelease = %d, want 1", policyName, p.NumDeferredRelease())
			}
			// The already-stored keys are untouched by the defer.
			if !p.IsEvictable(kReady) {
				t.Fatalf("%s: IsEvictable(ready) = false after defer, want true", policyName)
			}

			// Releasing the deferred write returns the chunk to the free pool.
			p.ReleaseDeferredWrite(ids)
			if p.NumDeferredRelease() != 0 {
				t.Fatalf("%s: NumDeferredRelease = %d after release, want 0", policyName, p.NumDeferredRelease())
			}
		})
	}
}
