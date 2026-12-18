// Original to blis-vllm.
//
// The engine side of the SimpleCPUOffloadConnector scheduler model: a GPUPool backed by the
// engine's real kv.Pool (GPUBridge), and the sched.Connector adapter that maps core/sched's hooks
// onto the model's own API (manager.py@3b3ffc97). The model keeps the scheduler state machine; this
// file is only translation, the sibling of core/vllm/offload.go for the OffloadingConnector.

package simplecpu

import (
	"fmt"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

var (
	_ GPUPool                     = (*GPUBridge)(nil)
	_ sched.Connector             = (*Connector)(nil)
	_ sched.MetaBuilder           = (*Connector)(nil)
	_ sched.PushWork              = (*Connector)(nil)
	_ sched.SupportsHMA           = (*Connector)(nil)
	_ sched.ConnectorCapabilities = (*Connector)(nil)
)

// bareHash drops the 4-byte KV-cache-group suffix a kv.Block hash carries (make_block_hash_with_
// group_id, kv_cache_utils.py:58-68@3b3ffc97), leaving the bare block hash the model keys the host
// cache by — the same form as a request's block hashes, so a host hit lookup matches a stored block.
func bareHash(h []byte) []byte {
	if len(h) > 4 {
		return h[:len(h)-4]
	}
	return h
}

// GPUBridge binds the model's GPUPool to the engine's real GPU block pool (kv.Pool), the engine's
// bind_gpu_block_pool. Reads give the scheduler a bare-hash view of a block; touch and free pin and
// release the real block, so the engine does not evict or reuse a GPU block a transfer still uses.
type GPUBridge struct{ pool *kv.Pool }

// NewGPUBridge wraps the engine's GPU block pool for the scheduler.
func NewGPUBridge(pool *kv.Pool) *GPUBridge { return &GPUBridge{pool: pool} }

func (g *GPUBridge) view(b *kv.Block) *Block {
	if b == nil {
		return nil
	}
	return &Block{ID: b.ID, isNull: b.Null, hash: bareHash(b.Hash), numTokens: b.HashTokens}
}

// Block is the GPU block with this id, or the null block (bind_gpu_block_pool reads).
func (g *GPUBridge) Block(id int) *Block { return g.view(g.pool.BlockByID(id)) }

// GetOneBlock is the GPU block caching this bare hash in the full-attention group, or nil.
func (g *GPUBridge) GetOneBlock(hash []byte) *Block { return g.view(g.pool.Cached(hash)) }

// IterFreeBlocks is the GPU free queue head to tail (eviction order), with bare hashes.
func (g *GPUBridge) IterFreeBlocks() []FreeNode {
	free := g.pool.IterFree()
	out := make([]FreeNode, 0, len(free))
	for _, f := range free {
		out = append(out, FreeNode{ID: f.ID, Hash: bareHash(f.Hash), IsNull: f.Null})
	}
	return out
}

func (g *GPUBridge) kvBlocks(bs []*Block) []*kv.Block {
	out := make([]*kv.Block, 0, len(bs))
	for _, b := range bs {
		blk := g.pool.BlockByID(b.ID)
		if blk == nil {
			// Every GPU block the scheduler touches or frees was handed to it by Block / GetOneBlock
			// / IterFreeBlocks, so it is materialized and resolvable. A nil here means the set was
			// built from an id the pool never allocated — a wiring bug. Fail loud rather than silently
			// drop it (which would leave a transfer's block unpinned or unfreed).
			panic(fmt.Sprintf("simplecpu: GPU block %d is not in the engine's pool (unresolvable by id)", b.ID))
		}
		out = append(out, blk)
	}
	return out
}

// Touch pins the GPU blocks (ref++), removing any from the free queue (touch).
func (g *GPUBridge) Touch(bs []*Block) { g.pool.Touch(g.kvBlocks(bs)) }

// FreeBlocks releases the GPU blocks (ref--); evictFirst returns a freed cached block to the
// eviction end, which the lazy store does for a block now mirrored on the host (free_blocks).
func (g *GPUBridge) FreeBlocks(bs []*Block, evictFirst bool) {
	kb := g.kvBlocks(bs)
	if evictFirst {
		g.pool.FreeEvictFirst(kb)
		return
	}
	g.pool.Free(kb)
}

// Connector is the SimpleCPUOffloadConnector's scheduler side as a sched.Connector: it maps
// core/sched's hooks onto the model (Scheduler), the way vLLM's SimpleCPUOffloadConnector forwards
// them to its SimpleCPUOffloadScheduler (simple_cpu_offload_connector.py:301-417@3b3ffc97). It is a
// SupportsHMA connector (request_finished_all_groups), a MetaBuilder (build_connector_meta inside
// schedule), and a PushWork connector (has_pending_push_work keeps the engine stepping while a
// store is in flight). Modelled for one full-attention group and synchronous scheduling.
type Connector struct {
	sched         *sched.Scheduler
	s             *Scheduler
	hashBlockSize int
	// views are the per-request Request objects handed to the model, one per live request. vLLM's
	// store/load state holds a reference to the live Request and reads its num_computed_tokens as it
	// advances; this port refreshes the same object in place each hook (and in build_connector_meta,
	// from the scheduler) so the model reads live values, not an admission-time snapshot.
	views map[string]*Request
}

// NewConnector wraps the model as a sched.Connector. sc is the scheduler the connector is installed
// on, read in build_connector_meta to refresh each request's live computed-token count;
// hashBlockSize is the request's hash block size.
func NewConnector(sc *sched.Scheduler, s *Scheduler, hashBlockSize int) *Connector {
	return &Connector{sched: sc, s: s, hashBlockSize: hashBlockSize, views: map[string]*Request{}}
}

// view returns the persistent Request object for r, refreshed in place from the live request. Block
// hashes are bare (group-0), the form the host cache is keyed by.
func (c *Connector) view(r *sched.Request) *Request {
	v := c.views[r.ID]
	if v == nil {
		v = &Request{ID: r.ID}
		c.views[r.ID] = v
	}
	c.refresh(v, r)
	return v
}

// refresh updates a view's live fields from its sched.Request.
func (c *Connector) refresh(v *Request, r *sched.Request) {
	hs := r.BlockHashes()
	hashes := make([][]byte, len(hs))
	for i, h := range hs {
		hashes[i] = []byte(h)
	}
	v.BlockHashes = hashes
	v.NumTokens = r.NumTokens()
	v.NumComputed = r.NumComputed
	v.Placeholders = r.Placeholders
	v.NumPromptTokens = r.NumPromptTokens()
}

// OnNewRequest is on_new_request: the SimpleCPUOffloadConnector defines none (no-op).
func (c *Connector) OnNewRequest(_ *sched.Request) {}

// MatchedTokens is get_num_new_matched_tokens (always asynchronous): the host tokens the cache can
// supply beyond the block-aligned local prefix.
func (c *Connector) MatchedTokens(r *sched.Request, localComputed int) (int, bool) {
	req := c.view(r)
	n, ok := c.s.GetNumNewMatchedTokens(req, localComputed)
	if req.SharedPrefixBoundary > 0 {
		r.SetSharedPrefixBoundary(req.SharedPrefixBoundary)
	}
	if !ok {
		return 0, false
	}
	return n, true // loads are always asynchronous
}

// AfterAlloc is update_state_after_alloc: register the eager store and build the load from the
// pinned hit blocks, taking the full-attention group's (group 0) allocated block ids.
func (c *Connector) AfterAlloc(r *sched.Request, blocks sched.AllocatedBlocks, external int) {
	var group0 []int
	if len(blocks.Groups) > 0 {
		group0 = blocks.Groups[0]
	} else {
		group0 = blocks.IDs
	}
	c.s.UpdateStateAfterAlloc(c.view(r), group0, external)
}

// Finished is request_finished for a connector that is not SupportsHMA; this one is, so core/sched
// calls FinishedAllGroups instead. Kept to satisfy sched.Connector.
func (c *Connector) Finished(r *sched.Request, computedBlockIDs []int) bool {
	return c.s.RequestFinished(c.view(r))
}

// FinishedAllGroups is request_finished_all_groups (SupportsHMA): queue the confirmed-but-unstored
// eager blocks of the full-attention group, then request_finished. Always returns false.
func (c *Connector) FinishedAllGroups(r *sched.Request, blockIDs [][]int) bool {
	var group0 []int
	if len(blockIDs) > 0 {
		group0 = blockIDs[0]
	}
	return c.s.RequestFinishedAllGroups(c.view(r), group0)
}

// AfterOutput is update_connector_output: load completions by request id (finished_recving) and
// store completions as the worker's per-event counts (SimpleCPUOffloadWorkerMetadata.completed_
// store_events), aggregated across world_size workers by the model.
func (c *Connector) AfterOutput(o sched.TransferOutcome) {
	var worker map[int]int
	if o.WorkerMeta != nil {
		wm, ok := o.WorkerMeta.(map[int]int)
		if !ok {
			// The SimpleCPUOffloadConnector's worker reports completed store events as a
			// map[int]int (event -> count); a non-nil WorkerMeta of any other type means the engine
			// handed this connector another connector's metadata. Fail loud rather than silently
			// drop it, which would wedge the store events (has_pending_stores never clears).
			panic(fmt.Sprintf("simplecpu: AfterOutput got WorkerMeta of type %T, want map[int]int", o.WorkerMeta))
		}
		worker = wm
	}
	c.s.UpdateConnectorOutput(o.FinishedRecving, worker)
}

// BuildMeta is build_connector_meta, called inside schedule() before the step advances computed
// tokens: assemble this step's load and store events from the scheduler output.
func (c *Connector) BuildMeta(step sched.StepOutput) any {
	// Refresh each scheduled request's view from the live request, as build_connector_meta runs
	// before the step advances computed tokens: the eager store reads num_computed_tokens here.
	for _, sr := range step.Reqs {
		if v := c.views[sr.ID]; v != nil {
			if r := c.sched.Request(sr.ID); r != nil {
				c.refresh(v, r)
			}
		}
	}
	reqs := make([]StepReq, 0, len(step.Reqs))
	for _, sr := range step.Reqs {
		var nb []int
		if len(sr.NewBlocks) > 0 {
			nb = sr.NewBlocks[0]
		}
		reqs = append(reqs, StepReq{ID: sr.ID, NewBlocks: nb, Full: sr.Full})
	}
	return c.s.BuildConnectorMeta(StepInput{
		Scheduled: step.Scheduled,
		Reqs:      reqs,
		Preempted: step.Preempted,
		Finished:  step.Finished,
	})
}

// HasPendingPushWork is has_pending_push_work -> has_pending_stores: a store is queued or in flight.
func (c *Connector) HasPendingPushWork() bool { return c.s.HasPendingStores() }

// ConnectorModels states the configurations the connector is diff-tested beside: one full-attention
// group, synchronous scheduling, no drafter — the zero value (sched.Capabilities).
func (c *Connector) ConnectorModels() sched.Capabilities { return sched.Capabilities{} }

// RequiresKVDelivery is requires_kv_delivery: false. The host cache is best-effort — a dropped
// store is just a future miss — so the connector opts out of the producer-role delivery default
// (simple_cpu_offload_connector.py:71-75@3b3ffc97), and a finished request's blocks are not held
// for a remote reader.
func (c *Connector) RequiresKVDelivery() bool { return false }
