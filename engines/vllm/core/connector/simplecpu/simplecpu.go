// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/simple_kv_offload/manager.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/distributed/kv_transfer/kv_connector/v1/simple_cpu_offload_connector.py and
// vllm/v1/simple_kv_offload/metadata.py at the same commit.
//
// Scope: this models the single full-attention KV cache group path (the common CPU/disk offload
// case) end to end — hit lookup, eager and lazy store, build_connector_meta, worker store-completion
// by event count, and request_finished. Multi-group (hybrid/HMA) matching, Mamba boundary-state
// hand-offs, sparse-retention junctions and fine-grained partial-tail stores are NOT modelled here;
// the oracle drives vLLM's real KVCacheCoordinator for those (oracle/run_simplecpu.py), and the
// scheduler-model/registry flip to `modelled` is gated on that diff-test passing (task 10).

package simplecpu

import "reflect"

// Medium is the router tier a stored block is labelled with: the CPU backend publishes "cpu"
// (MEDIUM_CPU), the disk backend "storage" (MEDIUM_STORAGE) (manager.py:185@3b3ffc97).
type Medium int

const (
	MediumCPU Medium = iota
	MediumStorage
)

func (m Medium) String() string {
	if m == MediumStorage {
		return "storage"
	}
	return "cpu"
}

// Config is the scheduler's resolved configuration (SimpleCPUOffloadScheduler.__init__ args).
type Config struct {
	// BlockSize is scheduler_block_size; HashBlockSize is hash_block_size (BlockSize % HashBlockSize == 0).
	BlockSize     int
	HashBlockSize int
	// Lazy is lazy_offload; WorldSize is parallel_config.world_size (_expected_worker_count).
	Lazy      bool
	WorldSize int
	// NumCPUBlocks is the derived host pool size (DeriveNumCPUBlocks); Medium labels the backend.
	NumCPUBlocks int
	Medium       Medium
	// TargetFree is _target_free (EstimateLazyTargetBlocks), used only in lazy mode.
	TargetFree int
	// SparseRetention is cache_config.prefix_cache_retention_interval is not None; the single-group
	// model treats cacheable tokens as dense and flags that sparse junctions are oracle-gated.
	SparseRetention bool
}

// Request is the scheduler's view of a request (vllm.v1.request.Request), as the SimpleCPU manager
// reads it. The engine adapter fills it from a sched.Request; tests set it directly.
type Request struct {
	ID              string
	BlockHashes     [][]byte // request.block_hashes (one per hash block, group 0)
	NumTokens       int      // request.num_tokens
	NumComputed     int      // request.num_computed_tokens
	Placeholders    int      // request.num_output_placeholders
	NumPromptTokens int      // request.num_prompt_tokens
	SkipExternal    bool     // request.skip_reading_external_kv
	// SharedPrefixBoundary is request.shared_prefix_boundary; the hit lookup may raise it on a
	// sparse-retention junction. The adapter writes it back onto the sched.Request.
	SharedPrefixBoundary int
}

// transferMeta is TransferMeta (manager.py:85-89@3b3ffc97): the GPU and CPU block ids of a copy.
type transferMeta struct {
	gpu []int
	cpu []int
}

// loadState is LoadRequestState (manager.py:92-97@3b3ffc97).
type loadState struct {
	req       *Request
	meta      transferMeta
	loadEvent *int
	finished  bool
}

// storeState is StoreRequestState (manager.py:101-109@3b3ffc97), eager mode only.
type storeState struct {
	req *Request
	// blockIDs are the accumulated block ids per group (group 0 only here).
	blockIDs    [][]int
	numStored   []int
	storeEvents map[int]bool
	finished    bool
}

// pendingHit is one _pending_cpu_hits entry (manager.py:241-243@3b3ffc97): the non-null hit blocks
// (pinned), the hit length, and the local prefix it was resolved against.
type pendingHit struct {
	blocks      []*Block
	hitLength   int
	numComputed int
}

// Meta is SimpleCPUOffloadMetadata (metadata.py@3b3ffc97): the flat per-step load and store block
// lists keyed by a monotonic event index, plus the preemption flush flag.
type Meta struct {
	LoadEvent       int
	LoadGPU         []int
	LoadCPU         []int
	LoadEventToReqs map[int][]string
	StoreEvent      int
	StoreGPU        []int
	StoreCPU        []int
	NeedFlush       bool
}

// InvalidJob is INVALID_JOB_ID (metadata.py:11@3b3ffc97): no load/store this step.
const InvalidJob = -1

// StepReq is one request of yield_req_data (manager.py:793@3b3ffc97): its new group-0 block ids,
// and whether NewBlocks is the whole (resumed/new) block table.
type StepReq struct {
	ID        string
	NewBlocks []int
	Full      bool
}

// StepInput is the part of SchedulerOutput the eager store reads.
type StepInput struct {
	Scheduled map[string]int // num_scheduled_tokens
	Reqs      []StepReq      // yield_req_data order
	Preempted []string       // preempted_req_ids
	Finished  []string       // finished_req_ids
}

// GPUPool is the engine's GPU block pool as the scheduler reads and pins it (bind_gpu_block_pool,
// simple_cpu_offload_connector.py:303@3b3ffc97): the free-queue walk the lazy store does, the
// per-block hash/null/token-count lookups the eager store and completion read, the cached-by-hash
// lookup, and the touch/free that pin a block while a transfer uses it. The standalone *BlockPool
// (unit tests) satisfies it directly; the engine binds a kv.Pool-backed GPUBridge (adapter.go).
// All hashes are the bare block hash (no group suffix), matching the request's block hashes.
type GPUPool interface {
	IterFreeBlocks() []FreeNode
	Block(id int) *Block
	GetOneBlock(hash []byte) *Block
	Touch(blocks []*Block)
	FreeBlocks(blocks []*Block, evictFirst bool)
}

// Scheduler is SimpleCPUOffloadScheduler for one full-attention group.
type Scheduler struct {
	cfg Config
	cpu *BlockPool
	gpu GPUPool

	// Load state.
	reqsToLoad       map[string]*loadState
	loadOrder        []string // insertion order of reqsToLoad (INV-6: Python dict order)
	loadEventToReqs  map[int][]string
	pendingCPUHits   map[string]*pendingHit
	pendingLocalHits map[string]int

	// Store state.
	storeEventToBlocks          map[int]*transferMeta
	abandonedStoreEventToBlocks map[int]*transferMeta
	reqsToStore                 map[string]*storeState
	storeEventToReqs            map[int][]string
	inFlightStoreGPU            map[int]bool
	pendingFinishedStores       map[string]*transferMeta
	pendingFinishedOrder        []string // insertion order of pendingFinishedStores
	abandonedReqsToLoad         map[string]*loadState

	// Event counters (monotonic).
	loadEventCounter  int
	storeEventCounter int
	// storeEventPendingCounts accumulate partial TP/PP worker reports until world_size is reached.
	storeEventPendingCounts map[int]int
	// noPendingHitSkips counts update_state_after_alloc calls that accepted external tokens with no
	// pinned CPU hit on record — vLLM's warn-and-skip path (manager.py:440-556@3b3ffc97). A nonzero
	// value means some planned load was dropped; it is observable rather than a silent skip.
	noPendingHitSkips int
}

// NoPendingHitSkips reports how many loads update_state_after_alloc dropped for want of a pinned
// CPU hit (the warn-and-skip path). Zero in normal operation.
func (s *Scheduler) NoPendingHitSkips() int { return s.noPendingHitSkips }

// New builds a scheduler over a host pool and the engine's GPU block pool, which it binds at
// construction (bind_gpu_block_pool, simple_cpu_offload_connector.py:303@3b3ffc97). cpu is sized at
// cfg.NumCPUBlocks. gpu MUST be a live, non-nil pool: unlike vLLM — whose _gpu_block_pool starts
// None and is bound in a later call, so its stores guard against the unbound window
// (manager.py:228, 651, 712, 1307@3b3ffc97) — this port has no bind-later window and refuses a nil
// pool rather than offer a nil-safety it cannot honour. A GPUPool is backed by a pointer
// (*BlockPool or *GPUBridge), so a typed-nil pointer is NOT the interface's nil and would not trip
// an `== nil` check; New detects it by reflection and panics loudly, as a wiring bug, rather than
// deferring to a later nil-deref inside the stores (the engine's buildSimpleOffload always binds a
// real GPUBridge, so this never fires in normal operation).
func New(cfg Config, cpu *BlockPool, gpu GPUPool) *Scheduler {
	if v := reflect.ValueOf(gpu); gpu == nil || (v.Kind() == reflect.Pointer && v.IsNil()) {
		panic("simplecpu: New requires a bound, non-nil GPU block pool (bind_gpu_block_pool); " +
			"got a nil GPUPool, which the stores cannot short-circuit safely")
	}
	if cfg.WorldSize < 1 {
		cfg.WorldSize = 1
	}
	return &Scheduler{
		cfg: cfg, cpu: cpu, gpu: gpu,
		reqsToLoad: map[string]*loadState{}, loadEventToReqs: map[int][]string{},
		pendingCPUHits: map[string]*pendingHit{}, pendingLocalHits: map[string]int{},
		storeEventToBlocks: map[int]*transferMeta{}, abandonedStoreEventToBlocks: map[int]*transferMeta{},
		reqsToStore: map[string]*storeState{}, storeEventToReqs: map[int][]string{},
		inFlightStoreGPU: map[int]bool{}, pendingFinishedStores: map[string]*transferMeta{},
		abandonedReqsToLoad: map[string]*loadState{}, storeEventPendingCounts: map[int]int{},
	}
}

// CPU exposes the host block pool (tests, events).
func (s *Scheduler) CPU() *BlockPool { return s.cpu }

// GetNumNewMatchedTokens is get_num_new_matched_tokens (manager.py:359-436@3b3ffc97): the external
// tokens the host cache can supply beyond the block-aligned local prefix, always loaded
// asynchronously. A stale pin from an earlier call on the same request is dropped first.
func (s *Scheduler) GetNumNewMatchedTokens(r *Request, numComputed int) (int, bool) {
	if stale := s.pendingCPUHits[r.ID]; stale != nil {
		delete(s.pendingCPUHits, r.ID)
		s.freePendingCPUHit(stale)
	}
	delete(s.pendingLocalHits, r.ID)

	if r.SkipExternal {
		return 0, false
	}
	if numComputed != 0 && !s.cfg.Lazy {
		// Refreshed at admission: a request waiting for blocks repeats this lookup every step.
		s.pendingLocalHits[r.ID] = numComputed
	}
	if s.cfg.BlockSize <= 0 || numComputed%s.cfg.BlockSize != 0 {
		// Transfers are whole-block copies: an external suffix cannot start mid-destination-block.
		return 0, false
	}
	numSkippedHashes := numComputed / s.cfg.HashBlockSize
	if numSkippedHashes >= len(r.BlockHashes) {
		return 0, false
	}
	remaining := r.BlockHashes[numSkippedHashes:]
	if len(remaining) == 0 {
		return 0, false
	}
	// Must recompute at least the last token (kv_cache_manager.get_computed_blocks parity).
	maxHitLen := r.NumTokens - 1 - numComputed
	if maxHitLen <= 0 {
		return 0, false
	}
	hitBlocks, hitLength, numUncached := s.cpu.FindLongestCacheHit(remaining, maxHitLen, s.cfg.BlockSize)
	// Pin the sparse-retention junction so recomputation retains/offloads at the fork point.
	junction := numComputed + hitLength + numUncached
	if numUncached != 0 && s.cfg.SparseRetention && junction > r.SharedPrefixBoundary {
		r.SharedPrefixBoundary = junction
	}
	if hitLength > 0 {
		pins := nonNull(hitBlocks)
		s.cpu.Touch(pins)
		s.pendingCPUHits[r.ID] = &pendingHit{blocks: pins, hitLength: hitLength, numComputed: numComputed}
		return hitLength, true
	}
	return 0, false
}

// UpdateStateAfterAlloc is update_state_after_alloc (manager.py:440-556@3b3ffc97): register the
// request's eager store state, requeue the inclusive local-prefix CPU copy, and, when the scheduler
// accepted external tokens, build the load from the pinned hit blocks (taking only the leading
// blocks the accepted count covers). groupBlockIDs are group 0's allocated block ids.
func (s *Scheduler) UpdateStateAfterAlloc(r *Request, groupBlockIDs []int, numExternal int) {
	if !s.cfg.Lazy && s.reqsToStore[r.ID] == nil {
		s.reqsToStore[r.ID] = &storeState{req: r, blockIDs: [][]int{nil}, numStored: []int{0}, storeEvents: map[int]bool{}}
	}
	if n := s.pendingLocalHits[r.ID]; n != 0 {
		delete(s.pendingLocalHits, r.ID)
		// Eager CPU is inclusive: a GPU prefix hit also uses the CPU copy, but eager stores skip it,
		// so move it to the MRU end now.
		s.requeueCPUPrefix(r, n)
	}
	pending := s.pendingCPUHits[r.ID]
	delete(s.pendingCPUHits, r.ID)
	if numExternal == 0 {
		if pending != nil {
			s.freePendingCPUHit(pending)
		}
		return
	}
	if pending == nil {
		// The scheduler accepted external tokens but no pinned CPU hit is on record for the request
		// (get_num_new_matched_tokens never ran, or its pin was already consumed). vLLM logs a warning
		// and skips the load (manager.py:440-556@3b3ffc97). Count it rather than skip silently, so a
		// run where this fires is visible (NoPendingHitSkips) instead of a quiet missing load.
		s.noPendingHitSkips++
		return
	}
	// The scheduler may accept fewer blocks than the hit reported: take the leading N per group.
	nTake := cdiv(numExternal, s.cfg.BlockSize)
	take := pending.blocks
	if nTake < len(take) {
		take = take[:nTake]
	}
	gpuStart := pending.numComputed / s.cfg.BlockSize
	var gpuIDs, cpuIDs []int
	var touch []*Block
	for i, cpuBlk := range take {
		if cpuBlk.IsNull() {
			continue
		}
		if gpuStart+i >= len(groupBlockIDs) {
			break
		}
		gpuIDs = append(gpuIDs, groupBlockIDs[gpuStart+i])
		cpuIDs = append(cpuIDs, cpuBlk.ID)
		touch = append(touch, cpuBlk)
	}
	s.cpu.Touch(touch)
	s.freePendingCPUHit(pending) // release the temporary pin
	for _, id := range gpuIDs {
		s.gpu.Touch([]*Block{s.gpu.Block(id)})
	}
	s.addLoad(r.ID, &loadState{req: r, meta: transferMeta{gpu: gpuIDs, cpu: cpuIDs}})
}

// BuildConnectorMeta is build_connector_meta (manager.py:558-621@3b3ffc97): assemble this step's
// store and load events. Stores are prepared (eager or lazy) and merged with the finished-store
// flush; loads are every registered load not yet issued to the worker.
func (s *Scheduler) BuildConnectorMeta(step StepInput) Meta {
	storeEvent := InvalidJob
	storeGPU, storeCPU, storeReqIDs := s.prepareStoreSpecs(step)
	for _, rid := range s.pendingFinishedOrder {
		t := s.pendingFinishedStores[rid]
		storeGPU = append(storeGPU, t.gpu...)
		storeCPU = append(storeCPU, t.cpu...)
		storeReqIDs = append(storeReqIDs, rid)
	}
	s.pendingFinishedStores = map[string]*transferMeta{}
	s.pendingFinishedOrder = nil

	if len(storeGPU) > 0 {
		storeEvent = s.storeEventCounter
		s.storeEventCounter++
		s.storeEventToBlocks[storeEvent] = &transferMeta{gpu: storeGPU, cpu: storeCPU}
		if len(storeReqIDs) > 0 { // eager mode
			s.storeEventToReqs[storeEvent] = dedupStrings(storeReqIDs)
			for _, rid := range s.storeEventToReqs[storeEvent] {
				if st := s.reqsToStore[rid]; st != nil {
					st.storeEvents[storeEvent] = true
				}
			}
		}
	}

	loadEvent := InvalidJob
	var loadGPU, loadCPU []int
	var loadReqs []string
	for _, rid := range s.loadOrder {
		ls := s.reqsToLoad[rid]
		if ls == nil || ls.loadEvent != nil {
			continue
		}
		loadGPU = append(loadGPU, ls.meta.gpu...)
		loadCPU = append(loadCPU, ls.meta.cpu...)
		loadReqs = append(loadReqs, rid)
	}
	if len(loadReqs) > 0 {
		loadEvent = s.loadEventCounter
		s.loadEventCounter++
		ev := loadEvent
		for _, rid := range loadReqs {
			e := ev
			s.reqsToLoad[rid].loadEvent = &e
		}
		s.loadEventToReqs[ev] = append([]string(nil), loadReqs...)
	}

	return Meta{
		LoadEvent: loadEvent, LoadGPU: loadGPU, LoadCPU: loadCPU,
		LoadEventToReqs: copyEventReqs(s.loadEventToReqs),
		StoreEvent:      storeEvent, StoreGPU: storeGPU, StoreCPU: storeCPU,
		NeedFlush: len(step.Preempted) > 0,
	}
}

// prepareStoreSpecs dispatches to the lazy or eager store (manager.py:623-635@3b3ffc97).
func (s *Scheduler) prepareStoreSpecs(step StepInput) (gpu, cpu []int, reqIDs []string) {
	if s.cfg.Lazy {
		return s.prepareLazyStore()
	}
	return s.prepareEagerStore(step)
}

// prepareLazyStore is _prepare_lazy_store_specs (manager.py:637-683@3b3ffc97): walk the GPU free
// queue from the eviction end, offloading hashed non-null blocks not already on the host, until
// target_free blocks are covered or host capacity is reached.
func (s *Scheduler) prepareLazyStore() (gpu, cpu []int, reqIDs []string) {
	// New guarantees s.gpu is bound (non-nil), so only the eager/no-target case short-circuits here;
	// vLLM's extra `gpu_pool is None` guard (manager.py:651@3b3ffc97) covers its bind-later window,
	// which this port does not have.
	if s.cfg.TargetFree <= 0 {
		return nil, nil, nil
	}
	numCPUFree := s.cpu.GetNumFreeBlocks()
	var gpuIDs []int
	for covered, node := range s.gpu.IterFreeBlocks() {
		if covered >= s.cfg.TargetFree || len(gpuIDs) >= numCPUFree {
			break
		}
		if node.Hash != nil && !node.IsNull && s.cpu.GetOneBlock(node.Hash) == nil {
			gpuIDs = append(gpuIDs, node.ID)
		}
	}
	if len(gpuIDs) == 0 {
		return nil, nil, nil
	}
	cpuBlocks := s.cpu.GetNewBlocks(len(gpuIDs))
	cpuIDs := make([]int, len(cpuBlocks))
	for i, b := range cpuBlocks {
		cpuIDs[i] = b.ID
	}
	gpuTouch := make([]*Block, len(gpuIDs))
	for i, id := range gpuIDs {
		gpuTouch[i] = s.gpu.Block(id)
	}
	s.gpu.Touch(gpuTouch)
	return gpuIDs, cpuIDs, nil
}

// prepareEagerStore is _prepare_eager_store_specs (manager.py:685-855@3b3ffc97) for the positional
// (non-boundary) path: preemption resets a request's cursor, then each scheduled request's
// confirmed-computed blocks are offloaded. (Mamba boundary-state hand-offs are oracle-gated.)
func (s *Scheduler) prepareEagerStore(step StepInput) (gpu, cpu []int, reqIDs []string) {
	// New guarantees s.gpu is bound (non-nil); vLLM's `gpu_block_pool is None` early return
	// (manager.py:712@3b3ffc97) covers its bind-later window, which this port does not have.
	preempted := map[string]bool{}
	for _, rid := range step.Preempted {
		preempted[rid] = true
		if st := s.reqsToStore[rid]; st != nil {
			st.blockIDs = [][]int{nil}
			st.numStored = []int{0}
		}
	}
	finished := map[string]bool{}
	for _, rid := range step.Finished {
		finished[rid] = true
	}

	var mergedGPU, mergedCPU []int
	for _, sr := range step.Reqs {
		st := s.reqsToStore[sr.ID]
		if st == nil || st.finished {
			continue
		}
		if sr.Full {
			st.blockIDs = [][]int{nil}
		}
		if len(sr.NewBlocks) > 0 {
			st.blockIDs[0] = append(st.blockIDs[0], sr.NewBlocks...)
		}
		if step.Scheduled[sr.ID] == 0 {
			continue
		}
		if len(st.blockIDs) == 0 || st.blockIDs[0] == nil {
			continue
		}
		gpuIDs, advanced := s.selectEagerBlocks(st)
		if len(gpuIDs) > 0 {
			cpuBlocks := s.cpu.GetNewBlocks(len(gpuIDs))
			cpuIDs := make([]int, len(cpuBlocks))
			for i, b := range cpuBlocks {
				cpuIDs[i] = b.ID
			}
			reqIDs = append(reqIDs, sr.ID)
			mergedGPU = append(mergedGPU, gpuIDs...)
			mergedCPU = append(mergedCPU, cpuIDs...)
			for _, id := range gpuIDs {
				s.inFlightStoreGPU[id] = true
				s.gpu.Touch([]*Block{s.gpu.Block(id)})
			}
		}
		st.numStored[0] += advanced
	}
	return mergedGPU, mergedCPU, dedupStrings(reqIDs)
}

// selectEagerBlocks is _select_eager_blocks_to_store (manager.py:869-1011@3b3ffc97) for group 0:
// the confirmed-computed blocks (num_computed - num_output_placeholders), capped by the cacheable
// prefix and by host free space, that are hashed, not already cached and not in flight. Returns the
// GPU block ids to store and how far the per-group cursor advanced (cached/in-flight/null blocks
// advance the cursor without being stored).
func (s *Scheduler) selectEagerBlocks(st *storeState) (gpuIDs []int, advanced int) {
	r := st.req
	confirmed := r.NumComputed - r.Placeholders
	cacheable := s.cacheableTokens(confirmed)
	if lim := len(r.BlockHashes) * s.cfg.HashBlockSize; lim < cacheable {
		cacheable = lim
	}
	numFree := s.cpu.GetNumFreeBlocks()
	groupIDs := st.blockIDs[0]
	ready := cacheable / s.cfg.BlockSize
	if ready > len(groupIDs) {
		ready = len(groupIDs)
	}
	start := st.numStored[0]
	for i := start; i < ready; i++ {
		if len(gpuIDs) >= numFree {
			break
		}
		gpuID := groupIDs[i]
		blk := s.gpu.Block(gpuID)
		if blk.IsNull() {
			// Recover from the retained prefix-cache tail (hashed in the GPU free queue).
			if i < len(r.BlockHashes) {
				if rec := s.gpu.GetOneBlock(r.BlockHashes[i]); rec != nil {
					blk, gpuID = rec, rec.ID
				} else {
					advanced++
					continue
				}
			} else {
				advanced++
				continue
			}
		}
		if s.classifyStore(blk) != admitReady {
			advanced++
			continue
		}
		gpuIDs = append(gpuIDs, gpuID)
		advanced++
	}
	return gpuIDs, advanced
}

type admission int

const (
	admitReady admission = iota
	admitNullBlock
	admitNotHashed
	admitInFlight
	admitAlreadyCached
)

// classifyStore is _classify_store_candidate (manager.py:1013-1027@3b3ffc97).
func (s *Scheduler) classifyStore(blk *Block) admission {
	switch {
	case blk.IsNull():
		return admitNullBlock
	case blk.Hash() == nil:
		return admitNotHashed
	case s.inFlightStoreGPU[blk.ID]:
		return admitInFlight
	case s.cpu.GetOneBlock(blk.Hash()) != nil:
		return admitAlreadyCached
	}
	return admitReady
}

// cacheableTokens mimics the GPU cache manager's cacheable prefix (get_num_cacheable_tokens).
// Dense retention returns the confirmed count; sparse-retention clamping is oracle-gated.
func (s *Scheduler) cacheableTokens(confirmed int) int {
	if confirmed < 0 {
		return 0
	}
	return confirmed
}

// UpdateConnectorOutput is update_connector_output (manager.py:1068-1092@3b3ffc97): load completions
// arrive by request id (finishedRecving); store completions arrive as per-event worker counts
// (workerMeta: event -> count this step) accumulated across steps until every world_size worker has
// reported. workerMeta is nil when the worker sent no store-completion metadata.
func (s *Scheduler) UpdateConnectorOutput(finishedRecving []string, workerMeta map[int]int) {
	for _, rid := range finishedRecving {
		s.cleanupLoadRequest(rid)
	}
	for _, ev := range sortedKeys(workerMeta) {
		count := workerMeta[ev]
		total := s.storeEventPendingCounts[ev] + count
		if total >= s.cfg.WorldSize {
			delete(s.storeEventPendingCounts, ev)
			s.processStoreEvent(ev)
		} else {
			s.storeEventPendingCounts[ev] = total
		}
	}
}

// processStoreEvent is _process_store_event (manager.py:1094-1131@3b3ffc97).
func (s *Scheduler) processStoreEvent(ev int) {
	t := s.storeEventToBlocks[ev]
	if t == nil {
		if ab := s.abandonedStoreEventToBlocks[ev]; ab != nil {
			delete(s.abandonedStoreEventToBlocks, ev)
			s.releaseTransferRefs(ab)
		}
		return
	}
	delete(s.storeEventToBlocks, ev)
	if !s.cfg.Lazy {
		for _, id := range t.gpu {
			delete(s.inFlightStoreGPU, id)
		}
	}
	s.processStoreCompletion(t)
	if !s.cfg.Lazy {
		for _, rid := range s.storeEventToReqs[ev] {
			if st := s.reqsToStore[rid]; st != nil {
				delete(st.storeEvents, ev)
				if st.finished && len(st.storeEvents) == 0 && s.pendingFinishedStores[rid] == nil {
					s.requeueCPUPrefix(st.req, -1)
					s.cleanupStoreRequest(rid)
				}
			}
		}
		delete(s.storeEventToReqs, ev)
	}
}

// processStoreCompletion is _process_store_completion (manager.py:1133-1239@3b3ffc97): register each
// copied block in the host prefix cache under its GPU primary hash, then free the host and GPU
// touch refs (GPU blocks returned to the eviction end in lazy mode).
func (s *Scheduler) processStoreCompletion(t *transferMeta) {
	cpuBlocks := make([]*Block, len(t.cpu))
	for i, id := range t.cpu {
		cpuBlocks[i] = s.cpu.Block(id)
	}
	for i, gid := range t.gpu {
		gb := s.gpu.Block(gid)
		if gb.Hash() != nil {
			s.cpu.InsertBlockHash(gb.Hash(), cpuBlocks[i], gb.numTokens)
		}
	}
	s.cpu.FreeBlocks(cpuBlocks, false)
	gpuBlocks := make([]*Block, len(t.gpu))
	for i, id := range t.gpu {
		gpuBlocks[i] = s.gpu.Block(id)
	}
	s.gpu.FreeBlocks(gpuBlocks, s.cfg.Lazy)
}

// releaseTransferRefs is _release_transfer_refs (manager.py:1241-1248@3b3ffc97): free refs of an
// abandoned transfer without caching its data.
func (s *Scheduler) releaseTransferRefs(t *transferMeta) {
	cpuBlocks := make([]*Block, len(t.cpu))
	for i, id := range t.cpu {
		cpuBlocks[i] = s.cpu.Block(id)
	}
	s.cpu.FreeBlocks(cpuBlocks, false)
	gpuBlocks := make([]*Block, len(t.gpu))
	for i, id := range t.gpu {
		gpuBlocks[i] = s.gpu.Block(id)
	}
	s.gpu.FreeBlocks(gpuBlocks, false)
}

// HasPendingStores is has_pending_stores (manager.py:1250-1256@3b3ffc97): a store transfer is queued
// or in flight.
func (s *Scheduler) HasPendingStores() bool {
	return len(s.pendingFinishedStores) > 0 || len(s.storeEventToBlocks) > 0 || len(s.abandonedStoreEventToBlocks) > 0
}

// RequestFinished is request_finished (manager.py:1258-1292@3b3ffc97): always returns false (GPU
// blocks are protected by ref_cnt). Cleanup is deferred while a load or store is in flight.
func (s *Scheduler) RequestFinished(r *Request) bool {
	if pending := s.pendingCPUHits[r.ID]; pending != nil {
		delete(s.pendingCPUHits, r.ID)
		s.freePendingCPUHit(pending)
	}
	delete(s.pendingLocalHits, r.ID)

	if ls := s.reqsToLoad[r.ID]; ls != nil {
		if ls.loadEvent != nil {
			ls.finished = true // defer: load in flight
		} else {
			s.cleanupLoadRequest(r.ID)
		}
	}
	if !s.cfg.Lazy {
		if st := s.reqsToStore[r.ID]; st != nil {
			if len(st.storeEvents) > 0 || s.pendingFinishedStores[r.ID] != nil {
				st.finished = true // defer: stores in flight
			} else {
				s.requeueCPUPrefix(r, -1)
				s.cleanupStoreRequest(r.ID)
			}
		}
	}
	return false
}

// RequestFinishedAllGroups is request_finished_all_groups (manager.py:1294-1300@3b3ffc97): queue the
// confirmed-but-unstored eager blocks, then run request_finished.
func (s *Scheduler) RequestFinishedAllGroups(r *Request, groupBlockIDs []int) bool {
	s.queueFinishedEagerStore(r, groupBlockIDs)
	return s.RequestFinished(r)
}

// queueFinishedEagerStore is _queue_finished_eager_store (manager.py:1302-1337@3b3ffc97) for the
// positional path: offload the confirmed eager blocks a request entering decode omitted. (The
// fine-grained partial-tail source is oracle-gated.)
func (s *Scheduler) queueFinishedEagerStore(r *Request, groupBlockIDs []int) {
	st := s.reqsToStore[r.ID]
	// New guarantees s.gpu is bound (non-nil); vLLM also guards `gpu_pool is None`
	// (manager.py:1307@3b3ffc97) for its bind-later window, which this port does not have.
	if st == nil {
		return
	}
	// Point the cursor view at the finish-time full table for selection.
	saved := st.blockIDs
	st.blockIDs = [][]int{append([]int(nil), groupBlockIDs...)}
	gpuIDs, _ := s.selectEagerBlocks(st)
	st.blockIDs = saved
	if len(gpuIDs) == 0 {
		return
	}
	cpuBlocks := s.cpu.GetNewBlocks(len(gpuIDs))
	cpuIDs := make([]int, len(cpuBlocks))
	for i, b := range cpuBlocks {
		cpuIDs[i] = b.ID
	}
	s.pendingFinishedStores[r.ID] = &transferMeta{gpu: gpuIDs, cpu: cpuIDs}
	s.pendingFinishedOrder = append(s.pendingFinishedOrder, r.ID)
	for _, id := range gpuIDs {
		s.inFlightStoreGPU[id] = true
		s.gpu.Touch([]*Block{s.gpu.Block(id)})
	}
}

// freePendingCPUHit is _free_pending_cpu_hit (manager.py:1408-1417@3b3ffc97): release the temporary
// pin, tail first.
func (s *Scheduler) freePendingCPUHit(p *pendingHit) {
	if len(p.blocks) == 0 {
		return
	}
	s.cpu.FreeBlocks(reversedBlocks(p.blocks), false)
}

// cleanupLoadRequest is _cleanup_load_request (manager.py:1419-1459@3b3ffc97): release a request's
// load resources, freeing host refs tail first and GPU refs. Returns the issued block count.
func (s *Scheduler) cleanupLoadRequest(rid string) int {
	st := s.reqsToLoad[rid]
	if st != nil {
		s.removeLoad(rid)
	} else {
		st = s.abandonedReqsToLoad[rid]
		delete(s.abandonedReqsToLoad, rid)
	}
	if st == nil {
		return 0
	}
	if st.loadEvent != nil {
		ev := *st.loadEvent
		reqs := s.loadEventToReqs[ev]
		reqs = removeString(reqs, rid)
		if len(reqs) == 0 {
			delete(s.loadEventToReqs, ev)
		} else {
			s.loadEventToReqs[ev] = reqs
		}
	}
	cpuBlocks := make([]*Block, len(st.meta.cpu))
	for i, id := range st.meta.cpu { // tail first
		cpuBlocks[len(st.meta.cpu)-1-i] = s.cpu.Block(id)
	}
	s.cpu.FreeBlocks(cpuBlocks, false)
	gpuBlocks := make([]*Block, len(st.meta.gpu))
	for i, id := range st.meta.gpu {
		gpuBlocks[i] = s.gpu.Block(id)
	}
	s.gpu.FreeBlocks(gpuBlocks, false)
	if st.loadEvent == nil {
		return 0
	}
	return len(st.meta.gpu)
}

// requeueCPUPrefix is _requeue_cpu_prefix (manager.py:1461-1478@3b3ffc97): touch the CPU prefix a
// lookup of the request would hit, then free it tail first so eviction takes a prefix's end before
// its start. maxLen < 0 means len(block_hashes)*hash_block_size.
func (s *Scheduler) requeueCPUPrefix(r *Request, maxLen int) {
	if maxLen < 0 {
		maxLen = len(r.BlockHashes) * s.cfg.HashBlockSize
	}
	hit, _, _ := s.cpu.FindLongestCacheHit(r.BlockHashes, maxLen, s.cfg.BlockSize)
	blocks := nonNull(hit)
	s.cpu.Touch(blocks)
	s.cpu.FreeBlocks(reversedBlocks(blocks), false)
}

// cleanupStoreRequest is _cleanup_store_request (manager.py:1480-1495@3b3ffc97): metadata-only
// cleanup; block caching/freeing is done at completion.
func (s *Scheduler) cleanupStoreRequest(rid string) {
	st := s.reqsToStore[rid]
	if st == nil {
		return
	}
	delete(s.reqsToStore, rid)
	for ev := range st.storeEvents {
		reqs := removeString(s.storeEventToReqs[ev], rid)
		if len(reqs) == 0 {
			delete(s.storeEventToReqs, ev)
		} else {
			s.storeEventToReqs[ev] = reqs
		}
	}
	st.storeEvents = map[int]bool{}
}

// addLoad registers a load keeping insertion order.
func (s *Scheduler) addLoad(rid string, ls *loadState) {
	if s.reqsToLoad[rid] == nil {
		s.loadOrder = append(s.loadOrder, rid)
	}
	s.reqsToLoad[rid] = ls
}

func (s *Scheduler) removeLoad(rid string) {
	delete(s.reqsToLoad, rid)
	s.loadOrder = removeString(s.loadOrder, rid)
}

// ---- helpers ----

func nonNull(blocks []*Block) []*Block {
	out := make([]*Block, 0, len(blocks))
	for _, b := range blocks {
		if b != nil && !b.IsNull() {
			out = append(out, b)
		}
	}
	return out
}

func reversedBlocks(in []*Block) []*Block {
	out := make([]*Block, len(in))
	for i, b := range in {
		out[len(in)-1-i] = b
	}
	return out
}

func dedupStrings(in []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, s := range in {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	return out
}

func removeString(in []string, v string) []string {
	out := in[:0:0]
	for _, s := range in {
		if s != v {
			out = append(out, s)
		}
	}
	return out
}

func copyEventReqs(m map[int][]string) map[int][]string {
	out := make(map[int][]string, len(m))
	for k, v := range m {
		out[k] = append([]string(nil), v...)
	}
	return out
}

func sortedKeys(m map[int]int) []int {
	out := make([]int, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	// Insertion order is not observable across a Go map; events are processed by ascending index,
	// which is deterministic and independent of report order (INV-6).
	for i := 1; i < len(out); i++ {
		for j := i; j > 0 && out[j-1] > out[j]; j-- {
			out[j-1], out[j] = out[j], out[j-1]
		}
	}
	return out
}
