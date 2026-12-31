// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/engine/core.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/v1/engine/core_client.py (DPLBAsyncMPClient, the internal load balancer) and
// vllm/v1/engine/coordinator.py (the stats publication and the wave start).

package vllm

import (
	"fmt"
	"slices"
	"sort"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/metrics"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"
	"github.com/inference-sim/inference-sim/substrate/load"

	core "github.com/inference-sim/inference-sim/engines/vllm/core/engine"
	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	engmetrics "github.com/inference-sim/inference-sim/engines/vllm/core/metrics"
	"github.com/inference-sim/inference-sim/engines/vllm/core/placement"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// DPGroup is a data-parallel group of vLLM 3b3ffc97 engine ranks behind one endpoint, through
// blis-schemas' engine.Engine: what vLLM's internal load balancer exposes (one front end, every
// rank behind it, data_parallel_load_balancing internal). A request is routed to a rank by the
// balancer (DPLBAsyncMPClient.get_core_engine_for_request, core_client.py:1837-1898@3b3ffc97);
// every rank steps in lockstep, one pass of DPEngineCoreProc.run_busy_loop
// (core.py:2885-2969@3b3ffc97) per batch, its waves, dummy batches and prefill throttle being
// core/engine.DP's, which tier 3 diff-tests against vLLM (oracle/run_dp.py).
//
// One contract batch is one lockstep iteration: every rank's scheduled requests, IDs unique
// across ranks. Its step time is the slowest rank's forward pass, the group's all-reduce making
// every rank wait for it; a rank with nothing ready runs vLLM's dummy batch inside that step.
// The pricer prices the iteration's per-rank batches (DPPricer) when it can, the merged batch
// otherwise.
//
// With a batch queue (async scheduling, max_concurrent_batches 2), each rank's step is its own
// step_with_batch_queue (core.py:774-903@3b3ffc97), diff-tested inside the DP loop against vLLM
// (oracle/run_dp.py, core/engine/testdata/golden-dp-async): a rank's batch stays queued past the
// iteration that scheduled it, and the iteration's Complete applies the output each rank's step
// blocked on, which is that rank's oldest queued batch, scheduled this iteration or earlier.
// The iteration's own forward passes are what it prices; the group's all-reduce still ends
// every iteration, so the contract keeps one iteration in flight.
type DPGroup struct {
	frontendLoRA *engmetrics.LoRAActivity

	// settings are the resolved settings the group was built from, which its twins are built from, and
	// rankPreempted counts the preemptions each rank's scheduler has made.
	settings      settings
	rankPreempted []int
	dp            *core.DP
	ranks         []*rankState
	// pool is the pool's placement as last stated, with the rack of each of its nodes: a rank's
	// engine keeps only its own endpoint, so PlaceAt starts from this and not from a rank's.
	pool   *placement.Placement
	pricer Pricer
	// servesRender is whether the server answers the router's render calls (ServesRender).
	servesRender bool
	rankOf       map[string]int
	// servedBy is the rank of each routed request whose KV a peer will fetch from the rank's p2p tier
	// (a kv_transfer_params remote_decoder), kept past its finish until the simulator asks
	// PeerAddrOf, as its rankOf entry is not.
	servedBy map[string]int
	// abortedOn are the requests Finish aborted, or that finished, while an iteration in flight
	// scheduled them, by rank: their rankOf entries go once no iteration in flight does.
	abortedOn map[string]int
	// inflight are the lockstep iterations whose batches run tokens and have not completed,
	// oldest first: at most the ranks' batch queue size (InFlightLimit).
	inflight []*dpIter
	// open is the iteration whose step still waits on a rank's output: a rank blocked on its
	// oldest queued batch, which runs tokens and completes with an in-flight iteration. Its
	// wave all-reduce (core.DP.EndStep) runs once every such rank has its output.
	open      *dpOpen
	queueSize int
	// balancing is dpHybrid or dpExternal when the ranks are exposed as endpoints a router chooses
	// between (dp.Fronts), and empty under the internal balancer.
	balancing string
	nextID    engine.BatchID
	// statsIntervalUs is the coordinator's publication interval; epoch is the interval the
	// balancer's counts were last published in, -1 before the first.
	statsIntervalUs int64
	epoch           int64
	// busyUntil is when an iteration that ran only dummy batches ends: no batch of it is in
	// flight through the contract, so the group asks to be stepped then (NextWake).
	busyUntil engine.Time
	// iterations counts the lockstep iterations run; dummySteps counts those of them that ran
	// only dummy batches (no rank ran tokens); last is the last ended iteration's per-rank record.
	iterations int
	dummySteps int
	last       []core.RankStep
	// lastKVEvents are the KV events the most recent Complete produced, grouped by the rank that
	// produced them (LastKVEventsByRank). Under external balancing the leader routes rank k's
	// events to endpoint k's sink; a Removed or Cleared event names no request, so it cannot be
	// routed from the batch split and must carry its rank from here. Reset at each Complete.
	lastKVEvents [][]engine.KVEvent
}

// rankState is one rank: its scheduler, its engine core and the requests it serves.
type rankState struct {
	e *Engine
}

// dpIter is one lockstep iteration in flight: its contract batch and each rank's batch it
// scheduled that runs tokens.
type dpIter struct {
	id    engine.BatchID
	batch engine.Batch
	rank  map[int]core.Batch
}

// dpOpen is the iteration under way: every rank's step record, and which ranks' steps wait on
// their oldest queued batch's output.
type dpOpen struct {
	steps []core.RankStep
	waits []bool
}

// DPPricer is engine.DPPricer: it prices one lockstep iteration of a data-parallel group from its
// per-rank batches, each rank's forward pass; the group's step is the slowest.
type DPPricer = engine.DPPricer

// newDPGroup builds a group of st.dp.ranks engines from one resolved configuration.
func newDPGroup(st settings, pricer Pricer) (*DPGroup, error) {
	if pricer == nil {
		return nil, fmt.Errorf("vllm: a pricer is required: the latency kernel's, or fixed durations")
	}
	n := st.dp.ranks
	g := &DPGroup{settings: st, rankPreempted: make([]int, n), dp: &core.DP{LB: core.NewLoadBalancers(n, st.dp.clients)}, pricer: pricer, servesRender: st.servesRender, rankOf: map[string]int{}, servedBy: map[string]int{}, abortedOn: map[string]int{},
		queueSize: max(st.queueSize, 1), statsIntervalUs: max(st.dp.statsIntervalUs, 1), epoch: -1}
	if st.dp.balancing != dpInternal {
		g.dp.Fronts = core.NewFronts(n, st.dp.local, st.dp.clients)
		g.balancing = st.dp.balancing
	}
	if st.placement != nil {
		pl := *st.placement
		pl.NodeRacks = append([]int(nil), pl.NodeRacks...)
		g.pool = &pl
	}
	for i := 0; i < n; i++ {
		// Each rank is a replica of tensor x pipeline workers, which fill the pool's nodes in order.
		rst := st
		if st.placement != nil {
			if need := st.placement.GroupNodes(n, rankWidth(*st.placement)); st.placement.Node+need > max(st.placement.Nodes, 1) {
				return nil, fmt.Errorf("vllm: a group of %d data-parallel ranks fills %d node(s) from node %d, and the pool has %d",
					n, need, st.placement.Node, max(st.placement.Nodes, 1))
			}
			pl := st.placement.ReplicaAt(i, rankWidth(*st.placement))
			rst.placement = &pl
		}
		e, err := newEngine(rst, pricer)
		if err != nil {
			return nil, err
		}
		e.dp = n
		rank := i
		e.queued = func(id string) bool { return g.inFlight(rank, id) }
		if e.pd != nil {
			// Each rank is its own engine core with its own connector (vLLM gives each its own
			// engine_id and side-channel port, nixl/base_scheduler.py:79-85@3b3ffc97), so each states
			// its own transfers. The group tells them apart by ID alone (TransferDone).
			e.pd.stride, e.pd.lane = n, i
		}
		if e.off != nil {
			// Likewise the offloading connector: each rank runs its own, with its own CPU tier
			// (the engine block's bytes are one engine's), and numbers its jobs the same way.
			e.off.stride, e.off.lane = n, i
		}
		if e.simpleOff != nil {
			// Likewise the SimpleCPUOffloadConnector: each rank runs its own worker over its own host
			// pool and numbers its transfers the same way, so a group's ranks' IDs stay distinct.
			e.simpleOff.stride, e.simpleOff.lane = n, i
		}
		g.ranks = append(g.ranks, &rankState{e: e})
		g.dp.Ranks = append(g.dp.Ranks, e.core)
		g.dp.Waves = append(g.dp.Waves, &core.Wave{PrefillScheduleInterval: st.dp.prefillInterval,
			SyncInterval: st.dp.syncInterval})
	}
	g.configureLoRAFrontend()
	if err := g.offsetPeerPorts(); err != nil {
		return nil, err
	}
	return g, nil
}

// publish is the coordinator's stats update at now: the balancer's counts become the ranks'
// [waiting, running, kv_cache_usage] at the first routing of each publication interval
// (coordinator.py:165, 269-272@3b3ffc97; core_client.py:1675-1688@3b3ffc97).
func (g *DPGroup) publish(now engine.Time) {
	epoch := int64(now) / g.statsIntervalUs
	if epoch == g.epoch {
		return
	}
	g.epoch = epoch
	counts := make([][3]float64, len(g.ranks))
	for i, r := range g.ranks {
		nr, nw := r.e.s.Counts()
		counts[i] = [3]float64{float64(nw), float64(nr), r.e.s.KV.Usage()}
	}
	if len(g.dp.Fronts) > 0 {
		g.dp.PublishFronts(counts)
		return
	}
	g.dp.LB.Publish(counts)
}

// Add routes the request with the internal load balancer and hands it to that rank; a request
// arriving at an idle wave starts the next wave on every rank (core.DP.Add). Under hybrid or
// external balancing the group has several endpoints and the router outside the engine picks
// one, so a request that names none is refused (AddToEndpoint).
func (g *DPGroup) Add(r engine.Request, now engine.Time) error {
	if g.balancing != "" {
		return fmt.Errorf("vllm: request %s names no endpoint: under %s data-parallel load balancing the group has %d "+
			"endpoints and the router outside the engine picks one (AddToEndpoint)", r.ID, g.balancing, g.Endpoints())
	}
	return g.add(r, now, func() (int, error) { return g.dp.Add(r.ID), nil })
}

// AddToEndpoint hands a request the router sent to endpoint e: under external balancing the one
// rank that endpoint serves, under hybrid the rank its node's front end balances the request to.
// It is the host's call for a router that chooses the rank or the node (llm-d's router with
// --data-parallel-rank pods, or per-node hybrid pods); the engine does not choose between
// endpoints. It is refused under the internal balancer, whose one endpoint is Add's.
func (g *DPGroup) AddToEndpoint(e int, r engine.Request, now engine.Time) error {
	if g.balancing == "" {
		return fmt.Errorf("vllm: request %s names endpoint %d, but the internal data-parallel balancer has one endpoint and "+
			"picks the rank itself (Add)", r.ID, e)
	}
	return g.add(r, now, func() (int, error) { return g.dp.AddFront(e, r.ID) })
}

// Endpoints is how many endpoints a router chooses between: one under the internal balancer, one
// per node under hybrid, one per rank under external.
func (g *DPGroup) Endpoints() int {
	if g.balancing == "" {
		return 1
	}
	return len(g.dp.Fronts)
}

// EndpointRanks is the first rank and the number of ranks endpoint e serves.
func (g *DPGroup) EndpointRanks(e int) (first, n int) {
	if g.balancing == "" {
		return 0, len(g.ranks)
	}
	if e < 0 || e >= len(g.dp.Fronts) {
		return 0, 0
	}
	fr := g.dp.Fronts[e]
	return fr.First, len(fr.LB.Counts)
}

func (g *DPGroup) add(r engine.Request, now engine.Time, route func() (int, error)) error {
	// A request that cannot exist is refused before the balancer sees it, so it takes no slot.
	if err := r.Validate(); err != nil {
		return err
	}
	if _, dup := g.rankOf[r.ID]; dup {
		return fmt.Errorf("vllm: request %s added twice", r.ID)
	}
	g.publish(now)
	rank, err := route()
	if err != nil {
		return err
	}
	if err := g.ranks[rank].e.Add(r, now); err != nil {
		g.dp.FinishedFront(rank, r.ID)
		return err
	}
	g.rankOf[r.ID] = rank
	if params, _ := g.ranks[rank].e.off.requestParams(r); params["remote_decoder"] != nil && g.PeerAddr() != "" {
		// A P/D prefill leg over the p2p tier: its rank's tier keeps the KV for the decoder's fetch,
		// which the simulator sends to the rank's address (PeerAddrOf).
		g.servedBy[r.ID] = rank
	}
	return nil
}

// Schedule starts one lockstep iteration: every rank with work takes its engine step up to where
// it blocks on a GPU result (core.DP.StepBegin). The contract batch is the iteration's batches
// that run tokens, in flight until Complete. A rank whose step blocks on a schedule that ran no
// tokens applies it at once: it has no forward pass to wait for. A rank whose step blocks on a
// batch that runs tokens waits for it: with one batch in flight (step()) that is the batch it
// just scheduled, with a batch queue (step_with_batch_queue) the one it queued the iteration
// before (vllm/v1/engine/core.py:838-850@3b3ffc97). The iteration ends, with its dummy batches
// and the wave's all-reduce, when no rank waits any longer.
//
// No iteration starts while one is under way, while an iteration of dummy batches is still
// running, or when no rank has work. An iteration that runs no tokens on any rank is not in
// flight: its dummy batches are priced, and the group steps again when they end.
func (g *DPGroup) Schedule(now engine.Time) (engine.Batch, error) {
	// Each rank's offload tiers take the call's instant, and each rank's p2p tier runs a round of
	// its poll thread when its interval has passed, as Engine.Schedule does for an engine's one tier
	// (offloadtiers_p2p.go). vLLM gives every DP replica a p2p tier of its own
	// (vllm/v1/kv_offload/tiering/p2p/manager.py:285-287@3b3ffc97). Without the rounds no rank's tier
	// ran its sessions: a peer's connect, lookup or fetch was never answered (inference-sim#2926).
	for _, r := range g.ranks {
		r.e.off.tick(now)
		if p := r.e.off.peer(); p != nil {
			p.advance(now)
			defer p.arm()
			p.round()
		}
	}
	b, err := g.schedule(now)
	if err == nil {
		// A WRITE a rank's round started is reported by the first schedule after it, whatever that
		// schedule ran, as Engine.Schedule reports its tier's.
		for _, r := range g.ranks {
			if r.e.off.peer() != nil {
				b.TransfersStarted = append(b.TransfersStarted, r.e.off.peerTransfers()...)
			}
		}
	}
	return b, err
}

// schedule is Schedule's lockstep iteration, after the ranks' tier rounds.
func (g *DPGroup) schedule(now engine.Time) (engine.Batch, error) {
	if len(g.inflight) >= g.InFlightLimit() {
		return engine.Batch{}, engine.ErrNoCapacity
	}
	if g.open != nil || now < g.busyUntil || !g.stepping() {
		return engine.Batch{}, nil
	}
	steps := g.dp.StepBegin()
	g.iterations++
	it := &dpIter{rank: map[int]core.Batch{}}
	open := &dpOpen{steps: steps, waits: make([]bool, len(steps))}
	waiting := false
	// skip_drafts across the group: the drafters propose nothing only when every rank allows it
	// (dp_utils.py:76-107@3b3ffc97). A rank that runs a dummy batch passes an empty scheduler
	// output, whose skip_drafts is false (SchedulerOutput.make_empty,
	// vllm/v1/worker/gpu/model_runner.py:964-998@3b3ffc97), so it keeps the group drafting.
	skipDrafts := true
	for i, st := range steps {
		e := g.ranks[i].e
		executed := false
		if st.Step.Scheduled != nil {
			cb := *st.Step.Scheduled
			rb, err := e.batchOf(cb)
			if err != nil {
				return engine.Batch{}, err
			}
			e.recordSchedule(cb)
			if core.Executed(cb) {
				it.batch.Reqs = append(it.batch.Reqs, rb.Reqs...)
				it.rank[i] = cb
				executed = true
				skipDrafts = skipDrafts && rb.SkipDrafts
			}
			it.batch.Preempted = append(it.batch.Preempted, rb.Preempted...)
			g.rankPreempted[i] += len(rb.Preempted)
			// The pulls this rank's schedule began, in rank order, whether or not it ran tokens: a
			// decode rank admits a remote prefill into WAITING_FOR_REMOTE_KVS in a schedule that
			// runs none.
			it.batch.TransfersStarted = append(it.batch.TransfersStarted, rb.TransfersStarted...)
		}
		skipDrafts = skipDrafts && executed
		if !st.Block {
			continue
		}
		if oldest, _ := e.core.Oldest(); core.Executed(oldest) {
			open.waits[i], waiting = true, true
			continue
		}
		res := e.core.StepEnd(st.Step)
		steps[i].Step = res
		e.finishStep(*res.Processed, nil, nil, res.Finished, now)
		if e.off != nil {
			// This rank applied an empty step here instead of through Complete (apply), so its
			// OnStepEnd tiering fold is skipped; fold its get_stats so a trailing cascade reaches the
			// rank's /metrics, as Engine's synchronous admit branch and batch-queue drainEmpty do.
			// Metrics-only (tierSet.foldStats); a rank's non-empty step folds through apply in
			// Complete, so there is no double-fold.
			e.off.tiers.foldStats()
		}
		// A request this step ended without running it (a failed pull under kv_load_failure_policy
		// "fail") finishes in the iteration's batch, as Engine.Schedule reports it.
		e.emptyFinished = append(e.emptyFinished, res.Finished...)
		fins := e.takeEmptyFinished()
		it.batch.Finished = append(it.batch.Finished, fins...)
		g.retire(fins)
	}
	it.batch.SkipDrafts = skipDrafts && !it.batch.Empty()
	if !it.batch.Empty() {
		g.nextID++
		it.id, it.batch.ID = g.nextID, g.nextID
		g.inflight = append(g.inflight, it)
	}
	switch {
	case waiting:
		g.open = open
	case it.batch.Empty():
		// Every rank ran a dummy batch, or nothing: no forward pass of it is in flight.
		g.dummySteps++
		g.endStep(steps)
		g.busyUntil = now + g.dummyTime()
	default:
		g.endStep(steps)
	}
	return it.batch, nil
}

// endStep ends an iteration: the dummy batches and the wave's all-reduce (core.DP.EndStep).
func (g *DPGroup) endStep(steps []core.RankStep) {
	g.dp.EndStep(steps)
	g.last = steps
}

// dummyTime prices an iteration of dummy batches on every rank.
func (g *DPGroup) dummyTime() engine.Duration {
	if p, ok := g.pricer.(DPPricer); ok {
		var worst engine.Duration
		for _, d := range p.StepTimesAcrossDP(make([]engine.Batch, len(g.ranks))) {
			worst = max(worst, d)
		}
		return max(worst, 1)
	}
	return max(g.pricer.StepTime(engine.Batch{}), 1)
}

// stepping reports whether a lockstep iteration would do anything: a rank has requests or
// unfinished work, or a wave is still running (run_busy_loop's idle check, v1/engine/core.py:2917-2921@3b3ffc97).
func (g *DPGroup) stepping() bool {
	for i, r := range g.ranks {
		if r.e.core.HasWork() || r.e.s.HasUnfinished() || g.dp.Waves[i].Running {
			return true
		}
	}
	return false
}

// polls reports whether the group, with no new input, would step again: a rank has unfinished requests, a
// batch queued that runs tokens, or a transfer outcome its next step reports, or a wave is running. A rank whose
// finished requests the connector still holds has requests to schedule (has_requests) but nothing that changes
// until the host ends the hold, so it does not keep the group polling (Engine.polls); the host's TransferDone
// steps it. Nor does a rank whose queue holds only schedules that ran nothing, as Engine's idle wake does not
// (Engine.scheduleQueued): a p2p tier reports pending work for as long as it runs (has_pending_work,
// offloadtiers_p2p.go), so its rank keeps scheduling empty batches under async scheduling, one of which is
// always queued, and the group would poll for ever (inference-sim#2926).
func (g *DPGroup) polls() bool {
	for i, r := range g.ranks {
		if queuedTokens(r.e) || r.e.polls() || g.dp.Waves[i].Running {
			return true
		}
	}
	return false
}

// queuedTokens reports whether the rank's oldest queued batch runs tokens; a queue of schedules that ran
// nothing holds no forward pass to wait for.
func queuedTokens(e *Engine) bool {
	oldest, ok := e.core.Oldest()
	return ok && core.Executed(oldest)
}

// StepTime prices the iteration: the slowest rank's forward pass (engine.SlowestRank). A DPPricer prices
// each rank's batch with the group's padding; another pricer prices each rank's batch alone.
func (g *DPGroup) StepTime(b engine.Batch) engine.Duration {
	return engine.SlowestRank(g.rankBatches(b), g.pricer, g.pricer.StepTime)
}

// inFlight reports whether an iteration in flight scheduled the request on rank r.
func (g *DPGroup) inFlight(r int, id string) bool {
	for _, it := range g.inflight {
		if cb, ok := it.rank[r]; ok {
			if _, sched := cb.Out.Scheduled[id]; sched {
				return true
			}
		}
	}
	return false
}

// rankBatches splits an iteration's batch into the ranks' own batches.
func (g *DPGroup) rankBatches(b engine.Batch) []engine.Batch {
	return engine.SplitByRank(b, len(g.ranks), func(id string) (int, bool) { r, ok := g.rankOf[id]; return r, ok })
}

// Complete applies an in-flight iteration's batches: on each rank, its batch's sampled tokens
// and update_from_output, the batch being that rank's oldest queued one (Core.StepEnd). The
// iteration under way whose ranks waited on these outputs then ends (endStep).
func (g *DPGroup) Complete(id engine.BatchID, outcome engine.Outcome, end engine.Time) (engine.Result, error) {
	idx := -1
	for i, it := range g.inflight {
		if it.id == id {
			idx = i
			break
		}
	}
	switch {
	case idx < 0:
		return engine.Result{}, engine.ErrUnknownBatch
	case idx > 0:
		return engine.Result{}, engine.ErrOutOfOrder
	}
	it := g.inflight[0]
	g.inflight = g.inflight[1:]
	// Each rank's tiers take the step's end as Engine.Complete's do, its p2p tier included.
	for _, r := range g.ranks {
		r.e.off.tick(end)
		if p := r.e.off.peer(); p != nil {
			p.advance(end)
			defer p.arm()
		}
	}
	res := engine.Result{Emitted: map[string]int{}}
	// Capture each rank's events as the rank that produced them, so the leader can route them to
	// that rank's endpoint under external balancing. Removed and Cleared events name no request,
	// so the rank cannot be recovered from the batch split later: it is recorded here.
	g.lastKVEvents = make([][]engine.KVEvent, len(g.ranks))
	for i, r := range g.ranks {
		cb, ok := it.rank[i]
		if !ok {
			continue
		}
		e := r.e
		if oldest, ok := e.core.Oldest(); !ok || oldest.ID != cb.ID {
			return engine.Result{}, fmt.Errorf("vllm: rank %d's batch %d is not its oldest queued batch", i, cb.ID)
		}
		waited := g.open != nil && g.open.waits[i]
		var base, step core.StepResult
		if waited {
			base = g.open.steps[i].Step
		}
		rr, _ := e.apply(cb, outcome, end, func() []sched.Finished {
			step = e.core.StepEnd(base)
			return step.Finished
		})
		if waited {
			g.open.steps[i].Step, g.open.waits[i] = step, false
		}
		for k, v := range rr.Emitted {
			res.Emitted[k] = v
		}
		res.FirstTokens = append(res.FirstTokens, rr.FirstTokens...)
		res.Finished = append(res.Finished, rr.Finished...)
		res.KVEvents = append(res.KVEvents, rr.KVEvents...)
		g.lastKVEvents[i] = append(g.lastKVEvents[i], rr.KVEvents...)
		// A rank's block IDs are its own pool's, so two ranks hold a block of the same ID. The
		// contract lets the host count distinct blocks across handoffs: give each rank's IDs a
		// range of their own.
		for _, h := range rr.Handoffs {
			off := int64(i) * int64(e.s.KV.Pool.NumBlocks())
			for k := range h.Blocks {
				h.Blocks[k] += off
			}
			// A request's KV sits on the node of the rank that computed it, so a group whose ranks
			// span nodes states that node for the peer's pull. A group on one node states nothing:
			// the host reads the pool's first node, as before.
			if g.spansNodes() {
				at := e.at
				h.At = &at
			}
			res.Handoffs = append(res.Handoffs, h)
		}
	}
	if g.open != nil && !slices.Contains(g.open.waits, true) {
		steps := g.open.steps
		g.open = nil
		g.endStep(steps)
	}
	g.retire(res.Finished)
	for id, r := range g.abortedOn {
		if !g.inFlight(r, id) {
			delete(g.rankOf, id)
			delete(g.abortedOn, id)
		}
	}
	sort.Strings(res.FirstTokens)
	sort.Slice(res.Finished, func(i, j int) bool { return res.Finished[i].ID < res.Finished[j].ID })
	return res, nil
}

// retire takes finished requests off the balancer and the group's rank map. A later iteration in
// flight may still name one: its rank entry stays, and its ID is refused, until that iteration
// completes, as an aborted request's does.
func (g *DPGroup) retire(fins []engine.Finished) {
	for _, f := range fins {
		g.dp.FinishedFront(g.rankOf[f.ID], f.ID)
		if r := g.rankOf[f.ID]; g.inFlight(r, f.ID) {
			g.abortedOn[f.ID] = r
		} else {
			delete(g.rankOf, f.ID)
		}
	}
}

// TransferDone implements engine.Engine: the end of a transfer one of the ranks started. Each rank
// numbers its transfers so that the ID names it (pd.newID), and the rank's connector reports the
// outcome with its next applied output, as that rank's worker does. An ID no rank issued is unknown.
func (g *DPGroup) TransferDone(id engine.TransferID, ok bool, now engine.Time) error {
	if id == 0 {
		return engine.ErrUnknownTransfer
	}
	return g.ranks[int((id-1)%engine.TransferID(len(g.ranks)))].e.TransferDone(id, ok, now)
}

// TierStreamOf is the rank whose OffloadingConnector started the tier copy id. Each rank numbers
// its transfer IDs so the ID names it ((id-1) mod ranks == lane == rank, offload.newID), the same
// decoding TransferDone uses to route the outcome back. The host keys its per-direction tier stream
// by this rank, so copies from different ranks overlap rather than serialising behind one group
// stream, as vLLM runs one connector per DP rank (newDPGroup, inference-sim#2924). It reads the ID,
// not the request, because a store can name an already-finished request (buildStores). An engine
// alone does not implement this, and the host keeps one stream per direction (byte-identical).
func (g *DPGroup) TierStreamOf(id engine.TransferID) int {
	return int((id - 1) % engine.TransferID(len(g.ranks)))
}

// Finish ends a request on its rank.
func (g *DPGroup) Finish(id string, why engine.FinishReason, now engine.Time) error {
	r, ok := g.rankOf[id]
	if !ok {
		return nil
	}
	g.dp.FinishedFront(r, id)
	err := g.ranks[r].e.Finish(id, why, now)
	if !g.inFlight(r, id) {
		// No iteration in flight names it any more; one that does still maps it to its rank
		// (rankBatches) until it completes, when its rank engine forgets it too.
		delete(g.rankOf, id)
	} else {
		g.abortedOn[id] = r
	}
	return err
}

// NextWake implements engine.Engine: with no batch in flight, a group with work steps again when
// its dummy batches end, as run_busy_loop steps again after them.
func (g *DPGroup) NextWake(now engine.Time) (engine.Time, bool) {
	at, ok := g.stepWake(now)
	// Each rank's p2p tier's next poll round, while it has work and the batch queue has room for the
	// schedule the wake steps, as Engine.NextWake asks for its tier's.
	if len(g.inflight) < g.InFlightLimit() {
		for _, r := range g.ranks {
			if p := r.e.off.peer(); p != nil {
				if w, has := p.wake(now); has && (!ok || w < at) {
					at, ok = w, true
				}
			}
		}
	}
	return at, ok
}

// stepWake is when the group steps again for its own work: when its dummy batches end, or a poll
// later, while no batch is in flight and a rank has work.
func (g *DPGroup) stepWake(now engine.Time) (engine.Time, bool) {
	if len(g.inflight) > 0 || g.open != nil || !g.polls() {
		return 0, false
	}
	if g.busyUntil > now {
		return g.busyUntil, true
	}
	return now + idlePollUs, true
}

// KVCacheCapacity is each rank's KV cache size, the figure every engine core of the group logs at
// start-up (Engine.KVCacheCapacity): the ranks are replicas of one pool, so it is one rank's.
func (g *DPGroup) KVCacheCapacity() kv.Capacity { return g.ranks[0].e.KVCacheCapacity() }

// InFlightLimit implements engine.Engine: each rank's max_concurrent_batches, as many lockstep
// iterations' batches as a rank's batch queue holds.
func (g *DPGroup) InFlightLimit() int { return g.queueSize }

// Metrics implements engine.Engine: every rank's families, each sample labelled with its rank
// as vLLM labels a DP engine's series with its index (engine="i").
func (g *DPGroup) Metrics(now engine.Time) engine.Metrics {
	out := engine.Metrics{At: now}
	byName := map[string]int{}
	for i, r := range g.ranks {
		for _, f := range r.e.Metrics(now).Families {
			k, ok := byName[f.Name]
			if !ok {
				k = len(out.Families)
				byName[f.Name] = k
				out.Families = append(out.Families, engine.Family{Name: f.Name, Kind: f.Kind, Help: f.Help})
			}
			for _, s := range f.Samples {
				labels := map[string]string{"engine": fmt.Sprint(i)}
				for lk, lv := range s.Labels {
					labels[lk] = lv
				}
				out.Families[k].Samples = append(out.Families[k].Samples,
					engine.Sample{Name: s.Name, Labels: labels, Value: s.Value})
			}
		}
	}
	return out
}

// Fields implements engine.Engine: every rank runs one release, so the group's list is Engine's.
func (g *DPGroup) Fields() fields.FieldList { return fieldList() }

// Snapshot implements engine.Engine: the group's totals.
func (g *DPGroup) Snapshot() engine.State {
	var st engine.State
	for _, r := range g.ranks {
		s := r.e.Snapshot()
		st.Waiting += s.Waiting
		st.Running += s.Running
		st.KVBlocksTotal += s.KVBlocksTotal
		st.KVBlocksUsed += s.KVBlocksUsed
		st.KVBlockSize = s.KVBlockSize
	}
	st.InFlight = len(g.inflight)
	return st
}

// PublishedCounter sums a counter across the ranks served by the group endpoint.
func (g *DPGroup) PublishedCounter(family, source string) float64 {
	var total float64
	for _, r := range g.ranks {
		total += r.e.PublishedCounter(family, source)
	}
	return total
}

// One OutputProcessor sees every rank's outputs only with a single API server
// (vllm/v1/engine/async_llm.py:937-967, vllm/v1/core/sched/scheduler.py:2840,3025-3031@3b3ffc97).
// The host can override the engine block's client count before the first request.
func (g *DPGroup) configureLoRAFrontend() {
	if g.balancing != "" || g.settings.sched.MaxLoRAs == 0 {
		return
	}
	if g.dp.LB.ClientCount() > 1 {
		g.frontendLoRA = nil
	} else if g.frontendLoRA == nil {
		g.frontendLoRA = engmetrics.NewLoRAActivity(g.settings.sched.MaxLoRAs)
	}
	for _, rank := range g.ranks {
		rank.e.frontendLoRA = g.frontendLoRA
	}
}

// AdapterBatchLimit reports max_lora to the router. Zero omits the gauge
// when BLIS cannot reproduce the API servers' combined publication.
func (g *DPGroup) AdapterBatchLimit() int {
	if g.dp.LB.ClientCount() > 1 {
		return 0
	}
	return g.ranks[0].e.AdapterBatchLimit()
}

// PublishedLoRA reads the internal balancer's shared frontend.
func (g *DPGroup) PublishedLoRA() (string, int64, bool) { return g.frontendLoRA.Published() }

// RankPublishedLoRA reads one externally balanced endpoint.
func (g *DPGroup) RankPublishedLoRA(rank int) (string, int64, bool) {
	if g.dp.LB.ClientCount() > 1 {
		return "", 0, false
	}
	return g.ranks[rank].e.PublishedLoRA()
}

// RankPublishedCounter reads the counter of a single externally balanced rank.
func (g *DPGroup) RankPublishedCounter(rank int, family, source string) float64 {
	return g.ranks[rank].e.PublishedCounter(family, source)
}

// RankMetrics is one rank's exported metrics, each sample labelled with the rank index as vLLM
// labels a DP engine's series (engine="i"), the same label Metrics gives the group's samples.
// Under external balancing an endpoint reports only its own rank's series, which the router then
// scrapes per instance; the group's aggregate Metrics is unchanged.
func (g *DPGroup) RankMetrics(rank int, now engine.Time) engine.Metrics {
	out := engine.Metrics{At: now}
	for _, f := range g.ranks[rank].e.Metrics(now).Families {
		fam := engine.Family{Name: f.Name, Kind: f.Kind, Help: f.Help}
		for _, s := range f.Samples {
			labels := map[string]string{"engine": fmt.Sprint(rank)}
			for lk, lv := range s.Labels {
				labels[lk] = lv
			}
			fam.Samples = append(fam.Samples, engine.Sample{Name: s.Name, Labels: labels, Value: s.Value})
		}
		out.Families = append(out.Families, fam)
	}
	return out
}

// RankSnapshot is one rank's routing state: under external balancing an endpoint reports only the
// rank it serves, not the group's totals (Snapshot). InFlight is the iterations in flight that
// scheduled this rank.
func (g *DPGroup) RankSnapshot(rank int) engine.State {
	st := g.ranks[rank].e.Snapshot()
	n := 0
	for _, it := range g.inflight {
		if _, ok := it.rank[rank]; ok {
			n++
		}
	}
	st.InFlight = n
	return st
}

// RankKVCacheCapacity is one rank's KV cache size; the ranks are replicas of one pool, so it is
// the same figure KVCacheCapacity reports for the group.
func (g *DPGroup) RankKVCacheCapacity(rank int) kv.Capacity { return g.ranks[rank].e.KVCacheCapacity() }

// RankOffloadMetrics is one rank's OffloadMetrics: each rank's engine core runs its own connector
// and its logger publishes under that engine's index.
func (g *DPGroup) RankOffloadMetrics(rank int) ([]string, []map[string]string, int64, int64) {
	return g.ranks[rank].e.OffloadMetrics()
}

// RankOffloadTieringMetrics is one rank's OffloadTieringMetrics: each rank's engine core runs its own
// tiering manager, which publishes its own series under that engine's index (vLLM labels each DP
// engine core's connector stats with its engine, v1/metrics/loggers.py:1214-1216@3b3ffc97).
func (g *DPGroup) RankOffloadTieringMetrics(rank int) []engine.Family {
	return g.ranks[rank].e.OffloadTieringMetrics()
}

// StepDue reports whether a lockstep iteration would run at now: the group has work on ANY rank
// (not only rank 0), no iteration is under way or mid-dummy, and a batch slot is free. It is the
// guard the leader's group step uses to decide whether to step; the conditions are Schedule's own
// early returns (ErrNoCapacity, and the open/busyUntil/stepping guard). A member's arrival while
// rank 0 is idle must still make this true, or a group with work only on ranks 1..dp-1 would never
// step.
func (g *DPGroup) StepDue(now engine.Time) bool {
	return len(g.inflight) < g.InFlightLimit() && g.open == nil && now >= g.busyUntil && g.stepping()
}

// LockstepSteps is the number of lockstep iterations begun and, of those, how many ran only dummy
// batches (no rank ran tokens). The leader compares the count across a step to tell whether one
// advanced.
func (g *DPGroup) LockstepSteps() (steps, dummy int) { return g.iterations, g.dummySteps }

// LastActive reports, for the last ended iteration, which ranks ran a real forward pass (not a
// dummy batch): rank i is active iff its step scheduled a batch that executed tokens.
func (g *DPGroup) LastActive() []bool {
	out := make([]bool, len(g.ranks))
	for i := range out {
		if i < len(g.last) && g.last[i].Step.Scheduled != nil {
			out[i] = core.Executed(*g.last[i].Step.Scheduled)
		}
	}
	return out
}

// LastKVEventsByRank is the KV events the most recent Complete produced, grouped by the rank that
// produced them; index r is rank r's events. Empty for a rank that produced none. The leader uses
// it to deliver each rank's events to that rank's endpoint under external balancing, which the
// batch split cannot do for a Removed or Cleared event (it names no request).
func (g *DPGroup) LastKVEventsByRank() [][]engine.KVEvent { return g.lastKVEvents }

// Assumptions includes gaps in the router's view of the group.
func (g *DPGroup) Assumptions() []string {
	a := g.ranks[0].e.Assumptions()
	if g.settings.sched.MaxLoRAs > 0 && g.dp.LB.ClientCount() > 1 {
		// Prometheus sums timestamps for identical labels across processes
		// (vllm/v1/metrics/loggers.py:1106-1126@3b3ffc97).
		return append(slices.Clip(a), "vllm:lora_requests_info omitted from router metrics: BLIS does not model how multiple API servers combine LoRA reports")
	}
	return a
}

// Plan implements engine.Planned: the pool's plan, which every rank states its transfers against. The
// ranks differ in the node they sit on, which a transfer states, not in the plan.
func (g *DPGroup) Plan() plan.PoolPlan { return g.ranks[0].e.Plan() }

var _ engine.Planned = (*DPGroup)(nil)

// spansNodes reports whether the group's ranks sit on more than one node.
func (g *DPGroup) spansNodes() bool {
	return g.pool != nil && g.pool.GroupNodes(len(g.ranks), rankWidth(*g.pool)) > 1
}

// rankWidth is the workers of one data-parallel rank, tensor x pipeline.
func rankWidth(p placement.Placement) int { return max(p.Tensor, 1) * max(p.Pipeline, 1) }

// SetPlacement states where the group sits: p.Node is the node of its first rank, and each rank is the replica
// of tensor x pipeline workers that fills the nodes after the ranks before it (placement.Placeable). A
// placement the pool cannot hold, or any rank having started a transfer, is refused and leaves every rank as it was.
func (g *DPGroup) SetPlacement(p placement.Placement) error {
	if err := p.Validate(); err != nil {
		return fmt.Errorf("vllm: placement: %w", err)
	}
	per := make([]placement.Placement, len(g.ranks))
	for i, r := range g.ranks {
		per[i] = p.ReplicaAt(i, rankWidth(p))
		if err := per[i].Validate(); err != nil {
			return fmt.Errorf("vllm: placement of rank %d: %w", i, err)
		}
		if r.e.startedTransfers() {
			return fmt.Errorf("vllm: placement: rank %d has started transfers against its old place", i)
		}
	}
	for i, r := range g.ranks {
		if err := r.e.SetPlacement(per[i]); err != nil {
			return err
		}
	}
	pl := p
	pl.NodeRacks = append([]int(nil), p.NodeRacks...)
	g.pool = &pl
	// The ranks moved: each rank's p2p tier learns where the others now sit.
	return g.placeRanks()
}

var _ placement.Placeable = (*DPGroup)(nil)

// PlaceAt implements engine.Placeable for the group: it is the pool's placement with its first node and rack
// given, and each rank then sits where the pool's layout puts it (SetPlacement). A pool of several nodes holds
// several groups (a pod each), and the host gives each its first node; one that would run past the pool's
// last node is refused.
func (g *DPGroup) PlaceAt(at plan.Endpoint) error {
	first := g.ranks[0].e
	if first.plan.Hardware == "" {
		if at != (plan.Endpoint{}) {
			return fmt.Errorf("vllm: the group states no placement, so it has no node %d rack %d to be placed at", at.Node, at.Rack)
		}
		return nil
	}
	base := first.placementOf()
	if g.pool != nil {
		// Keep the rack of every node the pool was given: At changes only the node asked for.
		base.NodeRacks = append([]int(nil), g.pool.NodeRacks...)
	}
	if need := base.GroupNodes(len(g.ranks), rankWidth(base)); at.Node+need > max(base.Nodes, 1) {
		return fmt.Errorf("vllm: the group fills %d node(s), so it cannot start at node %d of a pool of %d", need, at.Node, max(base.Nodes, 1))
	}
	return g.SetPlacement(base.At(at.Node, at.Rack))
}

var _ engine.Placeable = (*DPGroup)(nil)

// RecordSelected registers the group's pricer with d, as Engine.RecordSelected does. The ranks
// share one pricer (newDPGroup), so the group registers it once, not once per rank.
func (g *DPGroup) RecordSelected(d *load.Data) {
	if d == nil {
		return
	}
	if r, ok := g.pricer.(interface{ RecordSelected(*load.Data) }); ok {
		r.RecordSelected(d)
	}
}

// EnableKVEvents turns on the KV cache events of each endpoint's representative rank — the first
// rank the router scrapes for that endpoint (EndpointRanks). Under vLLM's internal data-parallel
// balancer the group is one router endpoint of rank index 0, so this enables rank 0 alone, exactly
// as #2677 requires: only rank 0's KV events reach the router's precise-prefix index, and ranks
// 1..dp-1 cache prefixes the router never sees. Under external balancing every rank is its own
// endpoint, so every rank publishes; the host routes each rank's events to its own endpoint (one
// InstanceSimulator per rank, keyed in the gateway by instance id, sim/llmd/kvevents.go). The form
// is endpoint-driven so the internal case stays byte-identical to enabling rank 0 directly.
func (g *DPGroup) EnableKVEvents() {
	for e := 0; e < g.Endpoints(); e++ {
		first, _ := g.EndpointRanks(e)
		g.ranks[first].e.EnableKVEvents()
	}
}

// KVEventsRefusal is the ranks' (Engine.KVEventsRefusal): every rank runs one configuration.
func (g *DPGroup) KVEventsRefusal() error { return g.ranks[0].e.KVEventsRefusal() }

// CachedTokensBySource reads the lookup on the rank serving id.
func (g *DPGroup) CachedTokensBySource(id string) metrics.CacheHits {
	if rank, ok := g.rankOf[id]; ok {
		return g.ranks[rank].e.CachedTokensBySource(id)
	}
	return metrics.CacheHits{}
}

// Ranks is the group's data-parallel width.
func (g *DPGroup) Ranks() int { return len(g.ranks) }

// pendingOrLast is rank r's record of the last iteration, for tests.
func (g *DPGroup) pendingOrLast(r int) *core.RankStep {
	if g.last == nil || r >= len(g.last) {
		return nil
	}
	return &g.last[r]
}

var _ engine.Engine = (*DPGroup)(nil)
