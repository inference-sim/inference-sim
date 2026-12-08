// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/sched/scheduler.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/v1/core/sched/output.py (SchedulerOutput, CachedRequestData),
// vllm/distributed/kv_transfer/kv_connector/utils.py (yield_req_data) and
// vllm/distributed/kv_transfer/kv_connector/v1/base.py (build_connector_meta,
// has_pending_push_work).

package sched

import (
	"sort"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
)

// The hooks a connector that plans its own transfers each step uses: vLLM's Scheduler hands it
// the step's SchedulerOutput in build_connector_meta (scheduler.py:1896-1901, 1943-1946), keeps the engine
// stepping while it reports pending work (has_pending_push_work, :3660-3677), lets it defer a
// request whose hit it cannot size yet (get_num_new_matched_tokens returning None, :1221-1234),
// and hands it the worker's report (KVConnectorOutput.kv_connector_worker_meta,
// vllm/v1/outputs.py:252). A connector implements whichever it needs; NIXL needs none.

// MetaBuilder is a connector whose build_connector_meta reads the step's scheduler output.
type MetaBuilder interface {
	// BuildMeta is build_connector_meta (scheduler.py:1896-1901), called after the step is
	// scheduled and before _update_after_schedule advances the requests' computed tokens. Its
	// result is the step's Output.KVConnectorMetadata.
	BuildMeta(step StepOutput) any
}

// PushWork is a connector whose has_pending_push_work keeps the engine stepping
// (scheduler.py:3660-3677): HasRequests is true while it reports work.
type PushWork interface {
	HasPendingPushWork() bool
}

// Deferrer is a connector whose get_num_new_matched_tokens may return None: the connector cannot
// size the hit yet, and the scheduler skips the request this step (scheduler.py:1221-1234).
type Deferrer interface {
	// MatchedTokensOrDefer is MatchedTokens with defer: true is None.
	MatchedTokensOrDefer(r *Request, localComputed int) (tokens int, async, deferred bool)
}

// StepOutput is the part of a step's SchedulerOutput a connector reads (vllm/v1/core/sched/
// output.py:245-367@3b3ffc97).
type StepOutput struct {
	// Scheduled is num_scheduled_tokens; Order its insertion order (Output.Order).
	Scheduled map[string]int
	Order     []string
	// Preempted is preempted_req_ids.
	Preempted []string
	// Finished is finished_req_ids: the requests finished since the last step, in request-id
	// order. vLLM's is a set of strings, whose iteration order depends on the process's hash
	// seed; the oracle fixes it to sorted order (oracle/mocks.json, "finished_req_ids iteration
	// order"), and this matches it.
	Finished []string
	// Reqs are the scheduled requests as yield_req_data yields them
	// (vllm/distributed/kv_transfer/kv_connector/utils.py:395-412): scheduled_new_reqs, resumed requests among them, then
	// scheduled_cached_reqs (running).
	Reqs []StepRequest
	// BoundaryStates is kv_connector_block_state.boundary_state_offloads (scheduler.py:1820-1838):
	// the Mamba boundary-state blocks the KV cache manager hands off this step, by request in
	// dict order. nil when no connector asked for them.
	BoundaryStates []kv.BoundaryRequest
	// Checkpoints are the block ids of mamba_prefill_checkpoints (scheduler.py:1843-1856, 1889@3b3ffc97):
	// the detached Mamba prefill checkpoint blocks this step writes, which no request's block table holds.
	Checkpoints []int
}

// BoundaryStateReader is a connector that stores the Mamba boundary states the KV cache manager
// hands off each step (StepOutput.BoundaryStates); SetConnector turns the offers on for it.
type BoundaryStateReader interface {
	ReadsBoundaryStates() bool
}

// StepRequest is one request of yield_req_data: its new block ids per KV cache group (nil when
// none, get_block_ids(allow_none=True), kv_cache_manager.py:82-107). The V2 model runner, the pin's
// only one, sends a resumed request in scheduled_new_reqs; there are no resumed_req_ids.
type StepRequest struct {
	ID        string
	NewBlocks [][]int
	// Full is yield_req_data's is_full_table (kv_connector/utils.py:395-412@3b3ffc97): the request is
	// in scheduled_new_reqs, new or resumed, and NewBlocks is its whole block table.
	Full bool
}

// BlockHashes is the request's block_hashes (Request.block_hashes), its full blocks' hashes at the
// hash block size. The slice is the request's own.
func (r *Request) BlockHashes() []kv.BlockHash { return r.hashes }

// TruncateBlockHashes is Request.truncate_block_hashes (vllm/v1/request.py:312-320@3b3ffc97): after
// its tokens are cut, the request keeps the hashes of the blocks its remaining tokens still fill,
// less the lookahead each hash covers.
func (r *Request) TruncateBlockHashes(hashBlockSize, lookahead int) {
	if n := max(0, r.NumTokens()-lookahead) / hashBlockSize; n < len(r.hashes) {
		r.hashes = r.hashes[:n]
	}
}

// NumPromptTokens is num_prompt_tokens.
func (r *Request) NumPromptTokens() int { return len(r.Prompt) }

// IsFinished is is_finished().
func (r *Request) IsFinished() bool { return r.Status >= FinishedStopped }

// matchedTokens is get_num_new_matched_tokens (scheduler.py:1214-1234) for any connector: deferred
// is the connector's None.
func (s *Scheduler) matchedTokens(r *Request, local int) (tokens int, async, deferred bool) {
	if d, ok := s.connector.(Deferrer); ok {
		return d.MatchedTokensOrDefer(r, local)
	}
	tokens, async = s.connector.MatchedTokens(r, local)
	return tokens, async, false
}

// hasPushWork is the connector side of has_requests (scheduler.py:3671).
func (s *Scheduler) hasPushWork() bool {
	p, ok := s.connector.(PushWork)
	return ok && p.HasPendingPushWork()
}

// noteTable records a running request's block table lengths before this step allocates for it,
// so the step's new block ids are the blocks appended after them (allocate_slots' new blocks,
// kv_cache_manager.py:670-704).
func (s *Scheduler) noteTable(r *Request) {
	if _, ok := s.connector.(MetaBuilder); !ok {
		return
	}
	if s.tableLens == nil {
		s.tableLens = map[string][]int{}
	}
	n := make([]int, s.KV.NumGroups())
	for g := range n {
		n[g] = len(s.KV.GroupBlocks(g, r.ID))
	}
	s.tableLens[r.ID] = n
}

// noteFinished records a finished request for the next step's finished_req_ids
// (scheduler.py:3520).
func (s *Scheduler) noteFinished(r *Request) {
	if _, ok := s.connector.(MetaBuilder); ok {
		s.finishedIDs = append(s.finishedIDs, r.ID)
	}
}

// buildConnectorMeta is the connector part of schedule() (scheduler.py:1820-1901): the step's
// SchedulerOutput as yield_req_data reads it, handed to build_connector_meta.
func (s *Scheduler) buildConnectorMeta(out *Output, running, admitted []*Request, checkpoints []int) {
	mb, ok := s.connector.(MetaBuilder)
	if !ok {
		return
	}
	step := StepOutput{Scheduled: out.Scheduled, Order: out.Order, Preempted: out.Preempted}
	step.BoundaryStates = s.KV.TakeBoundaryStateOffloads()
	step.Checkpoints = checkpoints
	step.Finished = append([]string(nil), s.finishedIDs...)
	sort.Strings(step.Finished)
	s.finishedIDs = nil
	full := func(r *Request) [][]int {
		ids := make([][]int, s.KV.NumGroups())
		for g := range ids {
			for _, b := range s.KV.GroupBlocks(g, r.ID) {
				ids[g] = append(ids[g], b.ID)
			}
			if ids[g] == nil {
				ids[g] = []int{}
			}
		}
		return ids
	}
	// scheduled_new_reqs: requests admitted from WAITING, resumed ones among them: the V2 model
	// runner, the pin's only one, sends a resumed request whole (:1682-1689).
	for _, r := range admitted {
		step.Reqs = append(step.Reqs, StepRequest{ID: r.ID, NewBlocks: full(r), Full: true})
	}
	// scheduled_cached_reqs: running requests with the blocks this step appended
	// (_make_cached_request_data, :2113-2166); a resumed request is in scheduled_new_reqs above.
	for _, r := range running {
		lens := s.tableLens[r.ID]
		ids := make([][]int, s.KV.NumGroups())
		any := false
		for g := range ids {
			bs := s.KV.GroupBlocks(g, r.ID)
			from := 0
			if g < len(lens) {
				from = lens[g]
			}
			ids[g] = []int{}
			for _, b := range bs[min(from, len(bs)):] {
				ids[g] = append(ids[g], b.ID)
				any = true
			}
		}
		if !any {
			ids = nil
		}
		step.Reqs = append(step.Reqs, StepRequest{ID: r.ID, NewBlocks: ids})
	}
	s.tableLens = nil
	out.KVConnectorMetadata = mb.BuildMeta(step)
}

// SetSharedPrefixBoundary raises request.shared_prefix_boundary (scheduler.py, a connector's
// _maybe_register_shared_prefix_junction): it never lowers a boundary already set.
func (r *Request) SetSharedPrefixBoundary(b int) {
	if b > r.sharedPrefixBoundary {
		r.sharedPrefixBoundary = b
	}
}

// RetentionInterval is the configured prefix_cache_retention_interval (nil is dense retention).
func (s *Scheduler) RetentionInterval() *int { return s.cfg.RetentionInterval }
