// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/kv_offload/tiering/manager.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// CPUPrimaryTierOffloadingManager: the CPU tier's OffloadingManager methods, and the read/write
// aliases the tiering manager calls them by.

package offloading

import "fmt"

// CPUPrimary is the CPU tier as a primary tier under TieringOffloadingManager
// (CPUPrimaryTierOffloadingManager, vllm/v1/kv_offload/tiering/manager.py@3b3ffc97): the same
// CPUOffloadingManager and LRU policy this package's scheduler uses, exported for
// core/connector/tiering. Each method is the cpuManager method it names; nothing here decides.
type CPUPrimary struct {
	m    *cpuManager
	info map[string]any
}

// NewCPUPrimary is a CPU tier of numChunks chunks.
func NewCPUPrimary(numChunks int) *CPUPrimary { return &CPUPrimary{m: newCPUManager(numChunks)} }

// Access is one request's ReqContext as the CPU tier and the connector read it: its id and its
// keys' token positions; the caller keeps one per request. The CPU tier keeps the request's
// access state by its id (2b43e59e83 #70021).
type Access struct {
	a      *reqAccess
	state  any
	params map[string]any
}

// NewAccess is the ReqContext of the request id.
func NewAccess(id string) *Access { return &Access{a: newReqAccess(id)} }

// SetPosition is ReqContext.set_offload_key_position.
func (a *Access) SetPosition(k Key, end int) { a.a.positions[k] = end }

// MakeKey is make_offload_key (vllm/v1/kv_offload/base.py@3b3ffc97).
func MakeKey(hash []byte, group int) Key { return makeKey(hash, group) }

// NumChunks is the tier's capacity.
func (p *CPUPrimary) NumChunks() int { return p.m.numChunks }

// NumAvailable is get_num_available_chunks: free plus idle cached chunks.
func (p *CPUPrimary) NumAvailable() int { return p.m.numAvailable() }

// Lookup is lookup: found, and whether the chunk is ready (HIT) or its store in flight
// (HIT_PENDING).
func (p *CPUPrimary) Lookup(k Key) (found, ready bool) {
	switch p.m.lookup(k) {
	case hit:
		return true, true
	case hitPending:
		return true, false
	}
	return false, false
}

// CommitHits is commit_hits (cpu/manager.py:268-278@3b3ffc97): every key present, the host's.
func (p *CPUPrimary) CommitHits(keys []Key) (source string, ok bool) { return p.m.commitHits(keys) }

// PrepareLoad is prepare_load.
func (p *CPUPrimary) PrepareLoad(keys []Key, a *Access) []int {
	return p.m.prepareLoad(keys, a.a, true)
}

// PrepareRead is prepare_read: _prepare_load with record_access False (cpu/manager.py:287-309@3b3ffc97),
// which pins the chunks as prepare_load does and records no access or demand.
func (p *CPUPrimary) PrepareRead(keys []Key) []int { return p.m.prepareLoad(keys, nil, false) }

// OnDemand is on_demand (cpu/manager.py:228-237@3b3ffc97): a consumer demanded the keys.
func (p *CPUPrimary) OnDemand(keys []Key) { p.m.onDemand(keys) }

// CompleteLoad is complete_load, and complete_read.
func (p *CPUPrimary) CompleteLoad(keys []Key) { p.m.completeLoad(keys) }

// PrepareStore is prepare_store, and prepare_write; allowPartial is prepare_store's own call,
// which may store part of the offer and return the rest as keys to retry (e72fc9ae50 #66719).
func (p *CPUPrimary) PrepareStore(keys []Key, a *Access, allowPartial bool) (StoreOutput, bool) {
	o, ok := p.m.prepareStore(keys, a.a, allowPartial)
	return StoreOutput{Stored: o.stored, ChunkIDs: o.chunkIDs, Evicted: o.evicted, Retry: o.retry}, ok
}

// CompleteStore is complete_store, and complete_write.
func (p *CPUPrimary) CompleteStore(keys []Key, success bool) { p.m.completeStore(keys, success) }

// OnRequestFinished is on_request_finished.
func (p *CPUPrimary) OnRequestFinished(a *Access) { p.m.requestFinished(a.a) }

// ResetCache is reset_cache; no tier may still hold a deferred release
// (CPUPrimaryTierOffloadingManager.reset_cache, tiering/manager.py:362-367@3b3ffc97).
func (p *CPUPrimary) ResetCache() {
	if len(p.m.deferred) > 0 {
		panic("offloading: reset_cache with deferred-release chunks: a tier may still write to them")
	}
	p.m.resetCache()
}

// ReqID is the request's id (ReqContext.req_id).
func (a *Access) ReqID() string { return a.a.id }

// State is the per-request value a composing manager keeps with the request (the connector's
// scratch space on ReqContext), nil until set.
func (a *Access) State() any { return a.state }

// SetState sets State.
func (a *Access) SetState(v any) { a.state = v }

// Params is the request's kv_transfer_params (Request.kv_transfer_params), nil for none.
func (a *Access) Params() map[string]any { return a.params }

// newAccess is a request's access state, for the request id.
func newAccess(id string) *Access { return NewAccess(id) }

// CPUStats are the CPU tier's get_stats values (cpu/manager.py:664-712@3b3ffc97): its cache usage,
// the shares of it in writes and reads, the resident and retained shares, the chunk counts of the
// prepare_store calls since the last Stats, and the chunk eviction and demand counts.
type CPUStats struct {
	Usage, Write, Read, Resident, Retained float64
	Allocations                            []int
	// EvictionsUsed and EvictionsUnused are vllm:kv_offload_cpu_chunk_evictions by ever_used;
	// Lifetime, IdleBeforeEvict and FirstDemand are the observations of the chunk lifetime,
	// idle-before-evict and time-to-first-demand histograms.
	EvictionsUsed, EvictionsUnused         int
	Lifetime, IdleBeforeEvict, FirstDemand int
}

// Stats is get_stats; the allocation sizes and chunk counts start again.
func (p *CPUPrimary) Stats() CPUStats { return exportStats(p.m.stats()) }

func exportStats(st cpuStats) CPUStats {
	return CPUStats{Usage: st.usage, Write: st.write, Read: st.read, Resident: st.resident, Retained: st.retained,
		Allocations: st.allocations, EvictionsUsed: st.chunks.evictionsUsed, EvictionsUnused: st.chunks.evictionsUnused,
		Lifetime: st.chunks.lifetime, IdleBeforeEvict: st.chunks.idleBeforeEvict, FirstDemand: st.chunks.toFirst}
}

// SetConfigInfo states the tier's config_info series (ConfigInfo), which the spec's sizes give.
func (p *CPUPrimary) SetConfigInfo(info map[string]any) { p.info = info }

// ConfigInfo is config_info's one series: nil until SetConfigInfo.
func (p *CPUPrimary) ConfigInfo() map[string]any { return p.info }

// OnNewRequest is on_new_request (cpu/manager.py:252-257@3b3ffc97): the request's access state
// starts. No request carries a retention lease (cpuManager), so the lease hook changes nothing.
func (p *CPUPrimary) OnNewRequest(a *Access) { p.m.onNewRequest(a.a) }

// IsEvictable is is_evictable (cpu/manager.py:244-248@3b3ffc97) for a cached key: no reader pins its
// chunk. It reads the active policy (self._policy.get), so it holds for ARC as it does for LRU; the
// concrete p.m.lru is nil under ARC.
func (p *CPUPrimary) IsEvictable(k Key) bool {
	c := p.m.pol.get(k)
	return c != nil && c.refCnt == 0
}

// DeferWriteRelease is defer_write_release (tiering/manager.py:317-349@3b3ffc97): each key's pending
// write fails as complete_write(False) fails it, but its chunk stays write-pending and out of the free
// pool until ReleaseDeferredWrite. It returns the chunk ids.
func (p *CPUPrimary) DeferWriteRelease(keys []Key) []int {
	ids := make([]int, 0, len(keys))
	for _, k := range keys {
		c := p.m.pol.get(k)
		if c == nil || c.ready() {
			panic(fmt.Sprintf("offloading: defer_write_release: key %x is not a pending write", []byte(k)))
		}
		p.m.pol.remove(k)
		p.m.deferred[c.id] = true
		ids = append(ids, c.id)
	}
	return ids
}

// ReleaseDeferredWrite is release_deferred_write (tiering/manager.py:351-356@3b3ffc97): the chunks go
// back to the free pool.
func (p *CPUPrimary) ReleaseDeferredWrite(ids []int) {
	for _, id := range ids {
		if !p.m.deferred[id] {
			panic(fmt.Sprintf("offloading: chunk %d has no deferred release", id))
		}
		delete(p.m.deferred, id)
		p.m.writePending--
		p.m.freeList = append(p.m.freeList, id)
	}
}

// NumDeferredRelease is num_deferred_release_chunks.
func (p *CPUPrimary) NumDeferredRelease() int { return len(p.m.deferred) }
