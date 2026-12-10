// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/sched/scheduler.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/distributed/kv_transfer/kv_connector/v1/base.py (the scheduler-side hooks a
// connector implements) and vllm/v1/outputs.py (KVConnectorOutput).

package sched

import (
	"sort"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
)

// Connector is the scheduler side of a KV connector (KVConnectorBase_V1's scheduler-role
// methods, vllm/distributed/kv_transfer/kv_connector/v1/base.py@3b3ffc97), called at exactly
// the points vLLM's Scheduler calls them. The worker side, which moves the bytes, is not
// modelled: its outcomes arrive in Update's TransferOutcome, as a KVConnectorOutput.
type Connector interface {
	// OnNewRequest is on_new_request, from add_request (sched/scheduler.py:3384-3386@3b3ffc97).
	OnNewRequest(r *Request)
	// MatchedTokens is get_num_new_matched_tokens (sched/scheduler.py:1217-1225@3b3ffc97): the tokens the
	// connector can supply beyond the block-aligned local hit, and whether they load
	// asynchronously, between steps.
	MatchedTokens(r *Request, localComputed int) (tokens int, async bool)
	// AfterAlloc is update_state_after_alloc (sched/scheduler.py:1611-1615@3b3ffc97): the request's blocks
	// after admission, and how many external tokens they hold.
	AfterAlloc(r *Request, blocks AllocatedBlocks, external int)
	// Finished is request_finished (sched/scheduler.py:3890-3904@3b3ffc97, through _connector_finished):
	// whether the request's blocks must outlive it until a transfer releases them.
	Finished(r *Request, computedBlockIDs []int) (delayFree bool)
	// AfterOutput is update_connector_output (sched/scheduler.py:4105-4106@3b3ffc97).
	AfterOutput(o TransferOutcome)
}

// SupportsHMA is a connector that supports the hybrid memory allocator (SupportsHMA,
// vllm/distributed/kv_transfer/kv_connector/v1/base.py:102-127@3b3ffc97): the scheduler hands it
// the finished request's block ids of every KV cache group (request_finished_all_groups,
// sched/scheduler.py:3895-3906@3b3ffc97), so it may run beside several KV cache groups. A connector without
// it is called with group 0's ids through Finished, and only with one group (sched/scheduler.py:3895-3903@3b3ffc97).
type SupportsHMA interface {
	// FinishedAllGroups is request_finished_all_groups: blockIDs are the request's block ids
	// covering its computed tokens, one list per KV cache group in group order
	// (get_block_ids_for_computed_tokens, vllm/v1/core/kv_cache_manager.py:812-829@3b3ffc97), a
	// sliding window's freed slots as the null block's id; a Mamba group's are not clipped.
	FinishedAllGroups(r *Request, blockIDs [][]int) (delayFree bool)
}

// TransferParams are a request's kv_transfer_params (Request.kv_transfer_params) as the
// scheduler and the NIXL connector read and update them: what a P/D proxy hands each side
// (vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py@3b3ffc97).
type TransferParams struct {
	// DoRemotePrefill is do_remote_prefill: this engine decodes, and pulls the prompt's KV
	// from a remote prefiller. The connector clears it once the pull is planned.
	DoRemotePrefill bool
	// DoRemoteDecode is do_remote_decode: this engine prefills, and a remote decoder reads
	// the KV after the request finishes.
	DoRemoteDecode bool
	// RemoteBlocks is len(remote_block_ids).
	RemoteBlocks int
	// HasRemote is whether remote_engine_id, remote_request_id, remote_host and remote_port
	// are all present.
	HasRemote bool
	// RemoteNumTokens is remote_num_tokens (a bidirectional pull back to the prefiller).
	RemoteNumTokens int
	// RemoteBlocksProcessed is _remote_blocks_processed.
	RemoteBlocksProcessed bool
	// PSideTruncated is _p_side_truncated: the prefiller has dropped the prompt's trailing
	// prefill-backoff tokens (nixl/base_scheduler.py:554-584@3b3ffc97).
	PSideTruncated bool
}

// GroupLoader is a connector that states which KV cache groups its load for a request restores
// (get_loaded_kv_cache_group_ids, vllm/distributed/kv_transfer/kv_connector/v1/base.py:597-607@3b3ffc97
// @3b3ffc97), called after MatchedTokens returned a positive count. all is every group's index. A
// connector that does not state it restores the prefix-cacheable groups, which no bounded-replay
// group is.
type GroupLoader interface {
	LoadedGroups(r *Request, all []int) []int
}

// Capabilities are the configurations beside which a connector's scheduler side is modelled
// and diff-tested against vLLM; SetConnector refuses the rest (connectorCapabilityIssue).
type Capabilities struct {
	// HybridGroups: several KV cache groups (full attention and sliding windows); the
	// connector must also be SupportsHMA.
	HybridGroups bool
	// Drafters: speculative decoding.
	Drafters bool
	// ConcurrentBatches: async scheduling or max_concurrent_batches > 1.
	ConcurrentBatches bool
	// PackedGroups: the KV cache groups of DeepSeek V4's packed layouts: sliding windows with
	// bounded replay, rings, and groups of their own block size; the connector must also be a
	// GroupLoader.
	PackedGroups bool
	// MambaGroups: Mamba (SSM) groups; the connector must also be a GroupLoader.
	MambaGroups bool
}

// ConnectorCapabilities is a connector that states its Capabilities; one that does not is
// modelled for one full-attention group, synchronous scheduling and no drafter.
type ConnectorCapabilities interface {
	ConnectorModels() Capabilities
}

// AllocatedBlocks is what update_state_after_alloc sees of a request's blocks
// (kv_cache_manager.get_blocks, scheduler.py:1610-1615@3b3ffc97; the deferred load beside it is
// HiSparse's, defer_async_loads, :217-222@3b3ffc97, which this scheduler does not run).
type AllocatedBlocks struct {
	// IDs and Hashed are group 0's blocks: each block's id, and whether it is prefix-cached
	// (has a hash) and not the null block.
	IDs    []int
	Hashed []bool
	// Groups are the block ids of every KV cache group, in group order: KVCacheBlocks.
	// get_block_ids() (vllm/v1/core/kv_cache_manager.py:82-108@3b3ffc97). A sliding window's
	// freed slot is the null block's id, 0.
	Groups [][]int
	// Unhashed are the ids of each group's blocks that hold no prefix-cache hash and are not the
	// null block: the blocks a load fills (KVCacheBlocks.get_unhashed_block_ids_all_groups,
	// vllm/v1/core/kv_cache_manager.py:118-126@3b3ffc97).
	Unhashed [][]int
}

// TransferOutcome is the worker side's report for one step (KVConnectorOutput,
// vllm/v1/outputs.py:245-268@3b3ffc97; its M-RoPE deltas are multimodal, none here).
type TransferOutcome struct {
	// FinishedRecving are requests whose asynchronous KV load completed.
	FinishedRecving []string
	// FinishedSending are finished requests whose KV the remote side has read.
	FinishedSending []string
	// FailedRecving are requests whose load failed as a whole.
	FailedRecving []string
	// InvalidBlocks are block IDs whose externally computed KV failed to load.
	InvalidBlocks []int
	// WorkerMeta is kv_connector_worker_meta (vllm/v1/outputs.py:252@3b3ffc97): what the worker
	// side reports to the connector's scheduler side (update_connector_output), nil for none.
	WorkerMeta any
}

func (o TransferOutcome) empty() bool {
	return len(o.FinishedRecving) == 0 && len(o.FinishedSending) == 0 && len(o.FailedRecving) == 0 &&
		len(o.InvalidBlocks) == 0 && o.WorkerMeta == nil
}

// FetchStage is a request's KV-fetch stage (KV_FETCH_STAGES, vllm/v1/metrics/stats.py:212-219).
type FetchStage int

const (
	fetchNone FetchStage = iota
	FetchWaitingToStart
	FetchInProgress
	FetchCompletedWaiting
)

// ConnectorConfig is the scheduler's slice of KVTransferConfig.
type ConnectorConfig struct {
	// RecomputeLoadFailures is kv_load_failure_policy == "recompute"
	// (vllm/config/kv_transfer.py:117@3b3ffc97; sched/scheduler.py:206-207@3b3ffc97).
	RecomputeLoadFailures bool
	// Consumer and Producer are is_kv_consumer and is_kv_producer
	// (vllm/config/kv_transfer.py:151-157@3b3ffc97): kv_consumer, kv_producer, or both for kv_both;
	// for a MultiConnector, any child's role.
	Consumer, Producer bool
}

// UnorderedLoads is a connector that states has_unordered_loads beyond its consumer role
// (vllm/distributed/kv_transfer/kv_connector/v1/base.py:239-247@3b3ffc97): it may load KV into
// blocks without ordering the writes after the steps in flight, so with several batches in flight
// the scheduler defers freeing blocks (scheduler.py:208-216@3b3ffc97). The base class's default
// is the consumer role, which the scheduler checks itself (ConnectorConfig.Consumer).
type UnorderedLoads interface {
	HasUnorderedLoads() bool
}

// KVDelivery is a connector that states requires_kv_delivery
// (vllm/distributed/kv_transfer/kv_connector/v1/base.py:227-237@3b3ffc97); one that does not has
// the base class's default, the producer role (ConnectorConfig.Producer).
type KVDelivery interface {
	RequiresKVDelivery() bool
}

// deferredFree is one deferred_frees entry (sched/scheduler.py:505-507@3b3ffc97): blocks a step still in flight
// may write, returned to the pool once processedSeq reaches fence.
type deferredFree struct {
	fence  int
	blocks []*kv.Block
}

// canFreeBlocks is _request_blocks_can_be_freed (sched/scheduler.py:3546-3551@3b3ffc97): with defer_block_free,
// a request's blocks are freed at once only when no step that scheduled it is still in flight.
func (s *Scheduler) canFreeBlocks(r *Request) bool {
	return !s.deferBlockFree || r.lastSchedSeq <= s.processedSeq
}

// freeRequestBlocks is _free_request_blocks (sched/scheduler.py:3553-3562@3b3ffc97): the request's blocks go
// back to the pool, or, while a step in flight may still write them, wait in deferred_frees.
func (s *Scheduler) freeRequestBlocks(r *Request) {
	if s.canFreeBlocks(r) {
		s.KV.FreeRequest(r.ID, s.freeInfo(r))
		return
	}
	if blocks := s.KV.PopBlocksRequest(r.ID, s.freeInfo(r)); len(blocks) > 0 {
		s.deferredFrees = append(s.deferredFrees, deferredFree{fence: s.schedSeq, blocks: blocks})
	}
}

// freeInfo is what freeing r's blocks reads of it (cache_blocks_on_free,
// single_type_kv_cache_manager.py:2658-2688@3b3ffc97).
func (s *Scheduler) freeInfo(r *Request) kv.FreeInfo {
	return kv.FreeInfo{NumComputed: r.NumComputed, InFlight: r.numInFlight, Hashes: r.hashes,
		Finished: r.Status == FinishedStopped || r.Status == FinishedLength, Run: s.run(r)}
}

// freeRetained is _free_cow_retained_blocks (scheduler.py:3564-3574@3b3ffc97): blocks a step
// holds for its own execution (the detached Mamba prefill checkpoints) go back to the pool, or,
// while that step may still be in flight, wait in deferred_frees behind fence.
func (s *Scheduler) freeRetained(blocks []*kv.Block, fence int) {
	if !s.deferBlockFree || fence <= s.processedSeq {
		s.KV.Pool.Free(blocks)
		return
	}
	rev := make([]*kv.Block, len(blocks))
	for i, b := range blocks {
		rev[len(blocks)-1-i] = b
	}
	s.deferredFrees = append(s.deferredFrees, deferredFree{fence: fence, blocks: rev})
}

// drainDeferredFrees is _drain_deferred_frees (sched/scheduler.py:3576-3588@3b3ffc97): the deferred blocks whose
// fence step has completed, oldest first, stopping at the first that has not, each entry freed in
// reverse so its tail blocks are evicted first.
func (s *Scheduler) drainDeferredFrees() {
	for len(s.deferredFrees) > 0 && s.deferredFrees[0].fence <= s.processedSeq {
		bs := s.deferredFrees[0].blocks
		s.deferredFrees = s.deferredFrees[1:]
		rev := make([]*kv.Block, len(bs))
		for i, b := range bs {
			rev[len(bs)-1-i] = b
		}
		s.KV.Pool.Free(rev)
	}
}

// setFetchStage is _set_kv_fetch_stage (sched/scheduler.py:3931-3939@3b3ffc97).
func (s *Scheduler) setFetchStage(r *Request, st FetchStage) {
	if prev := r.fetchStage; prev != fetchNone {
		s.fetchCounts[prev]--
	}
	r.fetchStage = st
	if st != fetchNone {
		s.fetchCounts[st]++
	}
}

// FetchCounts are the requests at each KV-fetch stage (num_kv_fetch_reqs_by_stage):
// waiting to start, in progress, completed and waiting.
func (s *Scheduler) FetchCounts() [3]int {
	return [3]int{s.fetchCounts[FetchWaitingToStart], s.fetchCounts[FetchInProgress], s.fetchCounts[FetchCompletedWaiting]}
}

// WaitingForRemoteKV lists the requests waiting for an asynchronous KV load, in queue order.
func (s *Scheduler) WaitingForRemoteKV() []string {
	var out []string
	for _, r := range s.holding.items {
		if r.Status == WaitingForRemoteKVs {
			out = append(out, r.ID)
		}
	}
	return out
}

// RecvLanded lists the requests whose load has landed and that are not yet promoted
// (finished_recving_kv_req_ids).
func (s *Scheduler) RecvLanded() []string { return sortedSet(s.recvDone) }

// Holding lists the waiting requests that hold KV blocks (kv_holding_waiting), in order.
func (s *Scheduler) Holding() []string {
	out := make([]string, 0, len(s.holding.items))
	for _, r := range s.holding.items {
		out = append(out, r.ID)
	}
	return out
}

// DelayFreed lists the finished requests whose blocks the connector still holds.
func (s *Scheduler) DelayFreed() []string {
	var out []string
	for id, r := range s.requests {
		if r.Status >= FinishedStopped {
			out = append(out, id)
		}
	}
	sort.Strings(out)
	return out
}

// NumRequests is len(self.requests): live requests plus finished ones a connector holds.
func (s *Scheduler) NumRequests() int { return len(s.requests) }

// holdsKVBlocks is _holds_kv_blocks (sched/scheduler.py:3061-3072@3b3ffc97).
func holdsKVBlocks(r *Request) bool {
	return r.NumComputed > 0 || r.Status == WaitingForRemoteKVs
}

// updateWaitingForRemoteKV is _update_waiting_for_remote_kv (sched/scheduler.py:3991-4041@3b3ffc97): the load has
// landed (or failed), so the loaded blocks are cached, and a bounded-replay window that the load
// did not carry, or a failed load may have lost, is recomputed over the hit's last
// prefix_replay_tokens. Otherwise a hit of the whole prompt recomputes its last token, so the next
// can be sampled.
func (s *Scheduler) updateWaitingForRemoteKV(r *Request) {
	loadFailed := s.recvFailed[r.ID]
	if loadFailed {
		if r.NumComputed > 0 {
			s.KV.CacheBlocks(r.ID, r.hashes, r.NumComputed, s.run(r))
		} else {
			s.KV.Free(r.ID)
		}
		delete(s.recvFailed, r.ID)
	} else {
		s.KV.CacheBlocks(r.ID, r.hashes, r.NumComputed, s.run(r))
	}
	if replayed := s.markPrefixReplay(r, r.NumComputed, !loadFailed && s.loadRestoresReplayWindow(r)); replayed > 0 {
		r.NumComputed -= replayed
	} else if r.NumComputed == r.NumTokens() {
		r.NumComputed = r.NumTokens() - 1
	}
	delete(s.recvDone, r.ID)
}

// handleBlockedWaiting is _handle_blocked_waiting_request (sched/scheduler.py:4056-4093@3b3ffc97) for
// WAITING_FOR_REMOTE_KVS: whether the request can be scheduled this step.
func (s *Scheduler) handleBlockedWaiting(r *Request) bool {
	if r.Status != WaitingForRemoteKVs {
		return true
	}
	if !s.recvDone[r.ID] {
		return false
	}
	s.updateWaitingForRemoteKV(r)
	if r.NumPreemptions > 0 {
		r.Status = Preempted
	} else {
		r.Status = Waiting
	}
	return true
}

// freeRequest is _free_request (sched/scheduler.py:3496-3529@3b3ffc97) for a request that finished: the
// connector decides whether its blocks outlive it.
func (s *Scheduler) freeRequest(r *Request, delayFree bool) {
	delete(s.inflight, r)
	s.setFetchStage(r, fetchNone)
	s.finishedPending++
	s.noteFinished(r)
	s.reuse.remember(r)
	if s.connector != nil && s.connectorFinished(r) {
		delayFree = true
	}
	if !delayFree {
		s.freeBlocks(r)
	}
}

// connectorFinished is _connector_finished (vllm/v1/core/sched/scheduler.py:3852-3910@3b3ffc97):
// each sliding window first frees the blocks wholly below its window, on the processed-token
// basis, then the connector sees the block ids covering the computed tokens, per group
// (get_block_ids_for_computed_tokens, vllm/v1/core/kv_cache_manager.py:812-829@3b3ffc97). A group
// that is not attention, a Mamba group here, is handed whole. A SupportsHMA connector gets every
// group's (request_finished_all_groups); any other runs only beside one group (SetConnector) and
// gets group 0's. The M-RoPE delta vLLM adds to kv_transfer_params there is multimodal; none here.
func (s *Scheduler) connectorFinished(r *Request) bool {
	s.KV.RemoveSkipped(r.ID, max(0, r.NumComputed-r.numInFlight), len(r.Prompt))
	ids := make([][]int, s.KV.NumGroups())
	for g := range ids {
		blocks := s.KV.GroupBlocks(g, r.ID)
		n := min(cdiv(r.NumComputed, s.KV.GroupBlockSize(g)), len(blocks))
		if s.KV.GroupKind(g) == kv.Mamba {
			n = len(blocks)
		}
		ids[g] = make([]int, n)
		for i := 0; i < n; i++ {
			ids[g][i] = blocks[i].ID
		}
	}
	if h, ok := s.connector.(SupportsHMA); ok {
		return h.FinishedAllGroups(r, ids)
	}
	return s.connector.Finished(r, ids[0])
}

// freeBlocks is _free_blocks (sched/scheduler.py:3531-3534@3b3ffc97).
func (s *Scheduler) freeBlocks(r *Request) {
	s.freeRequestBlocks(r)
	r.gone = true
	delete(s.requests, r.ID)
}

// failedLoads is update_from_output's handling of failed KV loads, before the requests are
// visited (sched/scheduler.py:2588-2601@3b3ffc97): it returns the requests the main loop must skip, and,
// under kv_load_failure_policy "fail", those finished as errors after it (sched/scheduler.py:2894-2915@3b3ffc97).
func (s *Scheduler) failedLoads(o TransferOutcome, scheduled map[string]int) (skip map[string]bool, fail []string) {
	skip = map[string]bool{}
	if len(o.FailedRecving) > 0 {
		for _, id := range s.handleFailedRecving(o.FailedRecving) {
			skip[id] = true
		}
	}
	if len(o.InvalidBlocks) > 0 {
		for _, id := range s.handleInvalidBlocks(o.InvalidBlocks, scheduled) {
			skip[id] = true
		}
	}
	if !s.conf.RecomputeLoadFailures {
		for id := range skip {
			fail = append(fail, id)
		}
		sort.Strings(fail)
	}
	return skip, fail
}

// handleFailedRecving is _handle_failed_recving (sched/scheduler.py:4230-4244@3b3ffc97).
func (s *Scheduler) handleFailedRecving(ids []string) []string {
	var affected []string
	for _, id := range sortedUnique(ids) {
		r := s.requests[id]
		if r != nil && r.Status == WaitingForRemoteKVs {
			affected = append(affected, id)
			if s.conf.RecomputeLoadFailures {
				r.NumComputed = 0
				s.recvFailed[id] = true
			}
		}
	}
	if s.conf.RecomputeLoadFailures {
		return nil
	}
	return affected
}

// handleInvalidBlocks is _handle_invalid_blocks (sched/scheduler.py:4246-4325@3b3ffc97) for one KV cache
// group: async loads first (not yet cached), then the running requests (sync loads).
func (s *Scheduler) handleInvalidBlocks(invalid []int, scheduled map[string]int) []string {
	bad := map[int]bool{}
	for _, b := range invalid {
		bad[b] = true
	}
	var async []*Request
	for _, r := range s.holding.items {
		if r.Status == WaitingForRemoteKVs {
			async = append(async, r)
		}
	}
	asyncFailed, n1 := s.markInvalid(async, bad, scheduled)
	syncFailed, n2 := s.markInvalid(s.running, bad, scheduled)
	if n1+n2 == 0 {
		return nil
	}
	if !s.conf.RecomputeLoadFailures {
		return append(asyncFailed, syncFailed...)
	}
	for _, id := range asyncFailed {
		s.recvFailed[id] = true
	}
	return syncFailed
}

// markInvalid is _update_requests_with_invalid_blocks (sched/scheduler.py:4125-4228@3b3ffc97): each
// request's computed tokens are cut at its first invalid block, which only the first request
// holding it recomputes.
func (s *Scheduler) markInvalid(rs []*Request, bad map[int]bool, scheduled map[string]int) ([]string, int) {
	var affected []string
	marked := map[int]bool{}
	for _, r := range rs {
		isAffected, markedOne := false, false
		computed := r.NumComputed - scheduled[r.ID]
		blocks := s.KV.Blocks(r.ID)
		// The scheduler's block size, which a DCP-sharded group scales by dcp (self.block_size,
		// scheduler.py:4177-4203@3b3ffc97; kv_cache_utils.py:882-903@3b3ffc97): the blocks indexed are the
		// manager's, so the span a block covers is its.
		bs := s.KV.BlockSize()
		for idx := 0; idx < cdiv(computed, bs) && idx < len(blocks); idx++ {
			id := blocks[idx].ID
			if !bad[id] {
				continue
			}
			isAffected = true
			if marked[id] {
				continue
			}
			marked[id] = true
			if markedOne {
				continue
			}
			markedOne = true
			r.NumComputed = idx * bs
		}
		if isAffected {
			if !markedOne {
				r.NumComputed = computed
			}
			affected = append(affected, r.ID)
		}
	}
	return affected, len(affected)
}

// transfersFinished is _update_from_kv_xfer_finished (sched/scheduler.py:4095-4123@3b3ffc97).
func (s *Scheduler) transfersFinished(o TransferOutcome) {
	if s.connector != nil {
		s.connector.AfterOutput(o)
	}
	for _, id := range o.FinishedRecving {
		r := s.requests[id]
		if r == nil {
			continue
		}
		if r.Status == WaitingForRemoteKVs {
			s.recvDone[id] = true
			s.setFetchStage(r, FetchCompletedWaiting)
		} else {
			s.freeBlocks(r)
		}
	}
	for _, id := range o.FinishedSending {
		if r := s.requests[id]; r != nil {
			s.freeBlocks(r)
		}
	}
}

// finishRequests is finish_requests (sched/scheduler.py:3426-3494@3b3ffc97) for the error path of a load
// failure under kv_load_failure_policy "fail". The ids are a set (sched/scheduler.py:3444-3445@3b3ffc97): a repeated id
// finishes its request once. Counted twice, the second copy would see the first's finished
// status and free blocks an in-flight load still writes.
func (s *Scheduler) finishRequests(ids []string, status Status) []*Request {
	var done []*Request
	seen := make(map[string]bool, len(ids))
	for _, id := range ids {
		if seen[id] {
			continue
		}
		seen[id] = true
		r := s.requests[id]
		if r == nil || r.Status >= FinishedStopped {
			continue
		}
		done = append(done, r)
		if r.Status == Running {
			s.removeRunning(r)
		} else {
			s.waiting.remove(r)
			s.holding.remove(r)
			delete(s.deferred, r.ID)
		}
	}
	for _, r := range done {
		delayFree := false
		if r.Status == WaitingForRemoteKVs {
			delayFree = !s.recvDone[r.ID]
			delete(s.recvDone, r.ID)
			delete(s.recvFailed, r.ID)
		}
		r.Status = status
		s.freeRequest(r, delayFree)
	}
	return done
}

// Abort is finish_requests(ids, FINISHED_ABORTED) (sched/scheduler.py:3426-3494@3b3ffc97), as EngineCore
// applies a client's aborts (vllm/v1/engine/core.py:609-614@3b3ffc97).
func (s *Scheduler) Abort(ids []string) {
	s.finishRequests(ids, FinishedAborted)
}

func (s *Scheduler) removeRunning(r *Request) {
	if i := indexOf(s.running, r); i >= 0 {
		s.running = append(s.running[:i], s.running[i+1:]...)
	}
}

func sortedSet(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func sortedUnique(in []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, s := range in {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	sort.Strings(out)
	return out
}
