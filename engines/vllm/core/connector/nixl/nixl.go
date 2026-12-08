// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py
// (NixlBaseConnectorScheduler) and nixl/connector.py (the scheduler-role dispatch).

// Package nixl is the scheduler side of vLLM's NIXL connector in its pull mode
// (NixlConnector = NixlPullConnector, vllm/distributed/kv_transfer/kv_connector/factory.py:
// 183-195@3b3ffc97): what the engine decides about a P/D request. On the decoder
// (kv_consumer) a request with do_remote_prefill waits in WAITING_FOR_REMOTE_KVS while its
// prompt's KV is pulled; on the prefiller (kv_producer) a request with do_remote_decode keeps
// its blocks after it finishes until the decoder has read them. The worker side, which moves
// the bytes, is the transport: its outcomes reach the scheduler as a sched.TransferOutcome.
//
// The NIXL worker's notifications, lease timers and heartbeats run on the worker; the
// scheduler's decisions depend only on the outcome they report, which is the input here.
package nixl

import (
	"fmt"

	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// Config is the connector's slice of KVTransferConfig.kv_connector_extra_config.
type Config struct {
	// RecomputeThreshold is kv_recompute_threshold (base_scheduler.py:174-179@3b3ffc97, default 64):
	// a bidirectional pull of fewer remote tokens is skipped and recomputed.
	RecomputeThreshold int
	// Bidirectional is bidirectional_kv_xfer (base_scheduler.py:192-196@3b3ffc97, default false).
	Bidirectional bool
	// PrefillBackoff is _prefill_backoff (base_scheduler.py:459-474@3b3ffc97): trailing prompt
	// tokens the prefiller does not compute and the decoder recomputes. It is
	// max(1 if the model has mamba layers or a replay window else 0,
	// num_prefill_lookahead_tokens - 1); 0 for a full-attention model without a
	// multi-module MTP drafter. Backoff derives it.
	PrefillBackoff int
	// HashBlockSize and HashLookahead are the KV cache's hash_block_size and
	// num_hash_lookahead_tokens, which a truncated prompt's block hashes are cut by
	// (truncateForPrefill). HashBlockSize must be set when PrefillBackoff is above 0.
	HashBlockSize, HashLookahead int
	// Groups are the KV cache groups the connector moves, in group order, as block clipping reads
	// them (blocks_per_sw, base_scheduler.py:152-163@3b3ffc97). Empty is one full-attention group.
	Groups []Group
}

// Group is what NIXL's block clipping reads of one KV cache group: a sliding window's size, in
// tokens, and the group's block size. Window is 0 for every group that is not a sliding window.
// SSM marks a Mamba group, whose SpecBlocks trailing scratch blocks the exchange drops
// (MambaManager.Params.num_speculative_blocks, base_scheduler.py:165-172@3b3ffc97).
type Group struct {
	Window, BlockSize int
	SSM               bool
	SpecBlocks        int
}

// Default is the defaults kv_connector_extra_config leaves (base_scheduler.py:174-196@3b3ffc97).
func Default() Config { return Config{RecomputeThreshold: 64} }

// Backoff is _prefill_backoff (base_scheduler.py:459-474@3b3ffc97): max(1 if the model has Mamba layers or
// a bounded-replay group else 0, num_reprefillable_tokens), num_reprefillable_tokens being
// max(0, num_prefill_lookahead_tokens - 1) (vllm/config/vllm.py:750-755@3b3ffc97). A multi-module
// MTP drafter's lookahead window stays off the prefiller, which would otherwise embed unverified
// drafts in the MTP layers' KV (base_scheduler.py:471-474@3b3ffc97); DeepSeek V4.1's bounded-replay
// window is not replayed after a P/D load, so it is laid out for the one token the decoder
// recomputes. A Mamba model's decoder derives h(N) from h(N-1), so the prefiller stops one token
// short (base_scheduler.py:459-474@3b3ffc97).
func Backoff(spec sched.Spec, hasMamba, boundedReplay bool) int {
	floor := 0
	if hasMamba || boundedReplay {
		floor = 1
	}
	return max(floor, spec.PrefillLookahead-1)
}

// blocksPerWindow is blocks_per_sw for group g (base_scheduler.py:152-163@3b3ffc97): the blocks of a
// sliding window the exchange keeps, cdiv(window, block size) + 1, the one block conservatively
// covering a window that is not aligned to blocks; 0 for a group that is not a sliding window.
func (c Config) blocksPerWindow(g int) int {
	if g >= len(c.Groups) || c.Groups[g].Window == 0 {
		return 0
	}
	return (c.Groups[g].Window+c.Groups[g].BlockSize-1)/c.Groups[g].BlockSize + 1
}

// ClipBlocks is get_exchange_clipped_blocks (base_scheduler.py:319-362@3b3ffc97) for a hybrid layout: every
// full-attention group's blocks, the last blocksPerWindow blocks of each sliding window (the
// manager allocates a block for the whole sequence and frees the out-of-window ones only after the
// request_finished hook), and a Mamba group's one state-bearing block (clip_ssm_state_blocks,
// kv_connector/utils.py:94-101@3b3ffc97). With neither it is the identity.
func (c Config) ClipBlocks(ids [][]int) [][]int {
	out := make([][]int, len(ids))
	for g, blocks := range ids {
		if n := c.blocksPerWindow(g); n > 0 && len(blocks) > n {
			blocks = blocks[len(blocks)-n:]
		} else if g < len(c.Groups) && c.Groups[g].SSM {
			blocks = clipSSMStateBlocks(blocks, c.Groups[g].SpecBlocks)
		}
		out[g] = blocks
	}
	return out
}

// clipSSMStateBlocks is clip_ssm_state_blocks: drop the speculative scratch slots, at least the
// running-state slot staying, and keep only that slot.
func clipSSMStateBlocks(blocks []int, numSpecBlocks int) []int {
	if len(blocks) == 0 {
		return blocks
	}
	if scratch := min(numSpecBlocks, len(blocks)-1); scratch > 0 {
		blocks = blocks[:len(blocks)-scratch]
	}
	return blocks[len(blocks)-1:]
}

// WorkerLayout is what NixlBaseConnectorWorker.__init__ reads to refuse a pipeline-parallel layout
// (vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:628-657, 834-875@3b3ffc97).
type WorkerLayout struct {
	// PP is pipeline_parallel_size.
	PP int
	// HMARequired is _is_hma_required: some transfer group's manager is not the FullAttentionManager
	// and disable_hybrid_kv_cache_manager is off (:633-639).
	HMARequired bool
	// MLA is model_config.use_mla; CSALinear is _is_csa_linear, a group under the
	// CircularBufferManager (:654-657).
	MLA, CSALinear bool
	// Mamba is _has_mamba, some layer a MambaSpec; MambaOnlyStage is a stage whose layers are all
	// MambaSpec (:650-652, 860-866).
	Mamba, MambaOnlyStage bool
	// Push is the NixlPushConnector worker (_supports_pp_hma True, push_worker.py:89@3b3ffc97; the
	// pull worker's is False, base_worker.py:213@3b3ffc97).
	Push bool
	// KVConsumer is kv_role kv_consumer.
	KVConsumer bool
}

// CheckPipelineParallel refuses what vLLM's NIXL worker refuses at start-up for pipeline_parallel_size
// > 1 (NixlBaseConnectorWorker.__init__, base_worker.py:837-875@3b3ffc97): the pull worker takes a
// hybrid (HMA) layout unless it has MLA or CSA-linear caches (ea0e80845d #65336), and never a
// Mamba hybrid; a push stage of Mamba layers alone has no kernel blocks; a push decoder
// (kv_consumer) is refused, a pull decoder is not. The scheduler side never sees PP, so these are
// the only parallel refusals.
func CheckPipelineParallel(l WorkerLayout) error {
	if l.PP <= 1 {
		return nil
	}
	const at = "vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py"
	if l.HMARequired && !l.Push && (l.MLA || l.CSALinear) {
		return fmt.Errorf("nixl: NixlConnector (pull) supports pipeline_parallel_size %d with a hybrid KV cache layout "+
			"(HMA) only for attention KV without MLA or CSA-linear caches; vLLM's worker refuses it (%s:839-848@3b3ffc97)",
			l.PP, at)
	}
	if l.Mamba && !l.Push {
		return fmt.Errorf("nixl: NixlConnector (pull) does not support pipeline_parallel_size %d with a Mamba/SSM hybrid "+
			"KV cache layout; vLLM's worker refuses it (%s:849-854@3b3ffc97)", l.PP, at)
	}
	if l.Mamba && l.MambaOnlyStage {
		return fmt.Errorf("nixl: NixlPushConnector requires every pipeline stage of a Mamba/SSM hybrid to hold an "+
			"attention layer (%s:857-864@3b3ffc97)", at)
	}
	if l.Push && l.KVConsumer {
		return fmt.Errorf("nixl: a NixlPushConnector decoder (kv_consumer) does not support pipeline_parallel_size %d; "+
			"vLLM's worker refuses it (%s:865-873@3b3ffc97)", l.PP, at)
	}
	return nil
}

// CheckWorker is the refusal for a caller that cannot state the layout's MLA, CSA-linear or Mamba
// caches: under PP it refuses every hybrid (HMA) layout and every decoder, as vLLM's pull worker
// did before ea0e80845d (#65336). That is a superset of the pin's refusals (CheckPipelineParallel),
// so no layout vLLM refuses is accepted; a caller that knows the caches calls CheckPipelineParallel.
func CheckWorker(pp int, hmaRequired, kvConsumer bool) error {
	if pp <= 1 {
		return nil
	}
	if hmaRequired {
		return fmt.Errorf("nixl: NixlConnector (pull) with pipeline_parallel_size %d and a hybrid KV cache layout (HMA) "+
			"is refused unless its MLA, CSA-linear and Mamba caches are stated (CheckPipelineParallel; vLLM refuses MLA "+
			"and CSA-linear, vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:839-854@3b3ffc97)", pp)
	}
	if kvConsumer {
		return fmt.Errorf("nixl: a NIXL decoder (kv_consumer) with pipeline_parallel_size %d is refused unless the "+
			"connector's transfer mode is stated (CheckPipelineParallel; vLLM refuses a push decoder, "+
			"vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:865-873@3b3ffc97)", pp)
	}
	return nil
}

// Scheduler is NixlPullConnectorScheduler for one engine.
type Scheduler struct {
	cfg Config
	// recv are the requests whose pull the next metadata asks the worker to start
	// (_reqs_need_recv); send are the finished requests whose blocks wait to be read
	// (_reqs_need_send); notProcessed are requests aborted on the prefiller
	// (_reqs_not_processed). The scheduler's decisions read none of them; they are kept
	// so a test can see what the worker would be told.
	recv         map[string]bool
	send         map[string]bool
	inBatch      map[string]bool
	notProcessed map[string]bool
	// pull is each request's blocks the worker is asked to read, per KV cache group: the
	// unhashed blocks the decoder allocated for the load, clipped (update_state_after_alloc,
	// pull_scheduler.py:151-157@3b3ffc97).
	pull map[string][]int
	// sent is each finished prefill's blocks it advertises to the decoder, per KV cache group,
	// clipped (request_finished, pull_scheduler.py:273-277@3b3ffc97).
	sent map[string][]int
	// sentTokens is each such prefill's remote_num_tokens, the tokens it computed
	// (request.num_computed_tokens, pull_scheduler.py:279@3b3ffc97).
	sentTokens map[string]int
}

// New builds the connector's scheduler side.
func New(cfg Config) *Scheduler {
	return &Scheduler{cfg: cfg, recv: map[string]bool{}, send: map[string]bool{}, inBatch: map[string]bool{},
		notProcessed: map[string]bool{}, pull: map[string][]int{}, sent: map[string][]int{},
		sentTokens: map[string]int{}}
}

// hasMamba is _has_mamba: a KV cache group holds a Mamba state.
func (c Config) hasMamba() bool {
	for _, g := range c.Groups {
		if g.SSM {
			return true
		}
	}
	return false
}

// remoteTokenCount is _get_remote_prefill_token_count (base_scheduler.py:502-552@3b3ffc97) with
// mamba_checkpoint_backoff off, so the cut this decoder expects is the prompt less the backoff
// (_num_prefill_backoff_tokens, :479-492@3b3ffc97). remote is remote_num_tokens, the tokens the
// prefiller computed (request_finished, pull_scheduler.py:279@3b3ffc97), 0 when not stated: it
// wins when the sides disagree (a prefiller with another drafter, so another backoff), capped at
// this decoder's own cut; a recurrent state past that cut cannot be rewound, so a Mamba decoder
// then loads nothing and recomputes the prompt. No request here skips reading external KV.
func (s *Scheduler) remoteTokenCount(promptTokens, remote int) int {
	maxTokens := promptTokens
	if b := s.cfg.PrefillBackoff; b > 0 && promptTokens > b {
		maxTokens = promptTokens - b
	}
	expected := maxTokens
	if remote == 0 || remote == expected {
		return expected
	}
	if remote <= maxTokens || !s.cfg.hasMamba() {
		return min(remote, maxTokens)
	}
	return 0
}

// OnNewRequest is on_new_request (base_scheduler.py:261-306@3b3ffc97): a remote-decode request has its
// prompt truncated by the backoff (_truncate_request_for_prefill, :554-589@3b3ffc97); heartbeats
// are worker-side bookkeeping.
func (s *Scheduler) OnNewRequest(r *sched.Request) {
	if p := r.Transfer; p != nil && p.DoRemoteDecode {
		s.truncateForPrefill(r)
	}
}

// truncateForPrefill is _truncate_request_for_prefill
// (vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py:554-589@3b3ffc97): the
// prefiller drops the trailing backoff prompt tokens, which the decoder recomputes, and samples
// one token, once per request. The block hashes computed when the request was built
// (Request.__init__, vllm/v1/request.py:245-250@3b3ffc97) are cut to the blocks the remaining
// tokens fill (truncate_block_hashes; vLLM commit 75be138428, vLLM PR 64096).
// _num_prefill_backoff_tokens is the backoff itself: a prompt no longer than it is not cut
// (:479-492@3b3ffc97), and mamba_checkpoint_backoff, off by default, is not modelled. No request
// here skips reading external KV (prompt logprobs), the other case vLLM does not cut.
func (s *Scheduler) truncateForPrefill(r *sched.Request) {
	b := s.cfg.PrefillBackoff
	if b == 0 || r.Transfer.PSideTruncated || len(r.Prompt) <= b {
		return
	}
	if s.cfg.HashBlockSize <= 0 {
		panic("nixl: Config.HashBlockSize is not set beside a prefill backoff")
	}
	r.Prompt = r.Prompt[:len(r.Prompt)-b]
	r.MaxTokens = 1
	r.TruncateBlockHashes(s.cfg.HashBlockSize, s.cfg.HashLookahead)
	r.Transfer.PSideTruncated = true
}

// ConnectorModels implements sched.ConnectorCapabilities: what this model of NIXL's scheduler
// side is diff-tested beside, against vLLM 3b3ffc97 (oracle/run_connector.py; testdata/golden).
func (s *Scheduler) ConnectorModels() sched.Capabilities {
	return sched.Capabilities{HybridGroups: true, Drafters: true, ConcurrentBatches: true, PackedGroups: true,
		MambaGroups: true}
}

// HasUnorderedLoads implements sched.UnorderedLoads: a bidirectional producer also pulls KV from
// the decoder (NixlConnector.has_unordered_loads,
// vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py:206-213@3b3ffc97). The consumer
// role the base class adds is the scheduler's own check.
func (s *Scheduler) HasUnorderedLoads() bool { return s.cfg.Bidirectional }

// LoadedGroups implements sched.GroupLoader: NIXL transfers the request's own blocks, so its load
// restores every transfer group (NixlConnector.get_loaded_kv_cache_group_ids, nixl/connector.py:
// 170-171), a bounded-replay window among them. Every group is a transfer group here
// (KVCacheGroupSpec.enable_kv_transfer is true unless HiSparse turns it off).
func (s *Scheduler) LoadedGroups(_ *sched.Request, all []int) []int { return all }

// Pulled is how many blocks the decoder's worker was asked to read for request id, per KV cache
// group, once its pull was planned: none per group when the local prefix cache held the whole
// prompt. It reports false before then.
func (s *Scheduler) Pulled(id string) ([]int, bool) { counts, ok := s.pull[id]; return counts, ok }

// Clip is get_exchange_clipped_blocks over this connector's groups (Config.ClipBlocks).
func (s *Scheduler) Clip(ids [][]int) [][]int { return s.cfg.ClipBlocks(ids) }

// Sent is how many blocks a finished prefill advertised to its decoder for request id, per KV
// cache group (remote_block_ids), once the connector held its blocks for the read; false when it
// did not.
func (s *Scheduler) Sent(id string) ([]int, bool) { counts, ok := s.sent[id]; return counts, ok }

// SentTokens is the remote_num_tokens a finished prefill advertised to its decoder for request id
// (the tokens it computed), with Sent's blocks; false when it advertised none.
func (s *Scheduler) SentTokens(id string) (int, bool) { n, ok := s.sentTokens[id]; return n, ok }

// Forget drops what Pulled holds for request id, once its pull has ended.
func (s *Scheduler) Forget(id string) { delete(s.pull, id) }

// MatchedTokens is get_num_new_matched_tokens (pull_scheduler.py:37-108@3b3ffc97).
func (s *Scheduler) MatchedTokens(r *sched.Request, localComputed int) (int, bool) {
	p := r.Transfer
	if p == nil {
		return 0, false
	}
	if p.DoRemotePrefill {
		// Remote prefill: pull every prompt block not computed locally.
		if n := s.remoteTokenCount(len(r.Prompt), p.RemoteNumTokens) - localComputed; n > 0 {
			return n, true
		}
	}
	if p.DoRemoteDecode && p.RemoteBlocks > 0 && p.HasRemote {
		// A prefiller holding part of the prompt on a decoder (bidirectional): pull it back
		// unless it is below the recompute threshold.
		n := min(p.RemoteNumTokens, len(r.Prompt)) - localComputed
		if n > 0 {
			if s.cfg.RecomputeThreshold > 0 && n < s.cfg.RecomputeThreshold {
				return 0, false
			}
			return n, true
		}
	}
	return 0, false
}

// AfterAlloc is update_state_after_alloc (pull_scheduler.py:110-194@3b3ffc97).
func (s *Scheduler) AfterAlloc(r *sched.Request, blocks sched.AllocatedBlocks, external int) {
	p := r.Transfer
	if p == nil {
		return
	}
	if p.DoRemoteDecode || (p.DoRemotePrefill && s.cfg.Bidirectional) {
		s.inBatch[r.ID] = true
	}
	if p.DoRemotePrefill || (p.DoRemoteDecode && s.cfg.Bidirectional && !p.RemoteBlocksProcessed) {
		if p.RemoteBlocks > 0 && p.HasRemote {
			s.recv[r.ID] = true
			// The blocks to pull are the unhashed ones the load fills, clipped to what the
			// prefiller keeps; a full local hit (no external tokens) pulls none, and only
			// notifies the prefiller to free its blocks (pull_scheduler.py:138-158@3b3ffc97).
			counts := []int{}
			if external > 0 {
				for _, b := range s.cfg.ClipBlocks(blocks.Unhashed) {
					counts = append(counts, len(b))
				}
			}
			s.pull[r.ID] = counts
		}
		// Only one transfer per request.
		p.DoRemotePrefill = false
		p.RemoteBlocksProcessed = true
	}
}

// Finished is request_finished (pull_scheduler.py:196-300@3b3ffc97) as the scheduler calls it for one
// KV cache group (NixlBaseConnector.request_finished, nixl/connector.py:262-269@3b3ffc97).
func (s *Scheduler) Finished(r *sched.Request, computedBlockIDs []int) bool {
	return s.FinishedAllGroups(r, [][]int{computedBlockIDs})
}

// FinishedAllGroups is request_finished_all_groups (nixl/connector.py:265-271@3b3ffc97): NIXL is
// SupportsHMA (nixl/connector.py:79@3b3ffc97), so with several KV cache groups it gets every group's block ids, and the
// request's blocks outlive it if any group holds one (pull_scheduler.py:253@3b3ffc97).
func (s *Scheduler) FinishedAllGroups(r *sched.Request, blockIDs [][]int) bool {
	p := r.Transfer
	if p == nil {
		return false
	}
	isPrefiller := p.DoRemoteDecode
	if p.DoRemotePrefill {
		// Finished before its pull was planned (aborted while waiting): tell the worker to
		// release the prefiller's blocks, and free this engine's at once.
		s.recv[r.ID] = true
		p.DoRemotePrefill = false
		return false
	}
	if !isPrefiller && !s.cfg.Bidirectional {
		return false
	}
	if r.Status != sched.FinishedLength && r.Status != sched.FinishedStopped {
		s.notProcessed[r.ID] = true
		return false
	}
	delay := false
	for _, g := range blockIDs {
		delay = delay || len(g) > 0
	}
	if delay {
		s.send[r.ID] = true
		// The blocks sent are the clipped lists (pull_scheduler.py:273-277@3b3ffc97).
		var counts []int
		for _, b := range s.cfg.ClipBlocks(blockIDs) {
			counts = append(counts, len(b))
		}
		s.sent[r.ID] = counts
		s.sentTokens[r.ID] = r.NumComputed
	}
	return delay
}

// AfterOutput is update_connector_output (base_scheduler.py:687-690@3b3ffc97): it stops heartbeats,
// which no scheduler decision reads.
func (s *Scheduler) AfterOutput(o sched.TransferOutcome) {
	for _, id := range o.FinishedSending {
		delete(s.send, id)
		// The read is done: the advertised block counts are no longer needed.
		delete(s.sent, id)
		delete(s.sentTokens, id)
	}
}

// BuildMeta is build_connector_meta (base_scheduler.py:628-686@3b3ffc97) as far as a scheduler
// decision depends on it: it clears the per-step sets the worker is handed.
func (s *Scheduler) BuildMeta() {
	s.recv = map[string]bool{}
	s.inBatch = map[string]bool{}
	s.notProcessed = map[string]bool{}
}
