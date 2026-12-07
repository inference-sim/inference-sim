// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/managers/data_parallel_controller.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/managers/scheduler_components/dp_attn.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package sglang

import (
	"errors"
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"

	"github.com/inference-sim/inference-sim/engines/sglang/core/sched"
)

// The load-balance methods of the DP controller this port runs (LoadBalanceMethod,
// data_parallel_controller.py:106-120@c4af57ff). follow_bootstrap_room belongs to a node of a
// disaggregated pair: a request goes to rank bootstrap_room mod dp (:890-899).
const (
	BalanceRoundRobin          = "round_robin"
	BalanceTotalRequests       = "total_requests"
	BalanceTotalTokens         = "total_tokens"
	BalanceFollowBootstrapRoom = "follow_bootstrap_room"
)

// budgetRefreshUs is the throttle of DataParallelController.refresh_load_budget: at most one read of
// the ranks' load snapshots per 20 ms (data_parallel_controller.py:337-352@c4af57ff). The source
// throttles on the wall clock; the port throttles on simulated time.
const budgetRefreshUs = 20_000

// DPPricer is engine.DPPricer: it prices a lock-step iteration from every rank's batch.
type DPPricer = engine.DPPricer

// DPClassPricer is a DPPricer that also states where each rank's time goes by kernel class, from the one
// estimate of each rank's batch.
type DPClassPricer interface {
	StepTimesClassesAcrossDP(ranks []engine.Batch) ([]engine.Duration, []map[string]int64)
}

// DPGroup is the attention-DP group of an SGLang server (attn_dp_size above one) behind one endpoint,
// as an engine.Engine: one scheduler per DP rank, each with its own KV pool, request pool and radix
// cache, and the DataParallelController in front, which sends each request to one rank.
//
// The ranks step in lock-step. Every scheduler loop gathers the ranks' token counts and forward modes
// (prepare_mlp_sync_batch_raw, dp_attn.py:593-790@c4af57ff) and a rank with no batch runs an IDLE batch
// when any rank has tokens, so one contract batch is one iteration: every rank's batch, request IDs
// unique across ranks, and its forward pass takes as long as the slowest rank's. The experts of the
// group run over every rank's tokens gathered, which the pricer states in each rank's batch.
type DPGroup struct {
	ranks  []*Engine
	pricer Pricer
	method string

	// rankOf is the rank each request lives on, until it finishes.
	rankOf map[string]int
	// rr is round_robin_counter (data_parallel_controller.py:188, 877-888).
	rr int
	// DPBudget (data_parallel_controller.py:123-156): the requests and tokens each rank is believed
	// to hold, read from the ranks' loads at most every budgetRefreshUs and raised by each dispatch.
	budReqs, budToks []int
	// rankPreempted counts the preemptions each rank's scheduler has made.
	rankPreempted []int
	lastRefresh   engine.Time
	refreshed     bool

	inflight []*dpIter
	nextID   engine.BatchID

	// pd is the P/D state of a group whose ranks are P/D nodes (dpgroup_pd.go); nil when colocated.
	pd *dpPD
}

// dpIter is one lock-step iteration in flight: each rank's own batch that ran tokens.
type dpIter struct {
	id   engine.BatchID
	rank map[int]engine.BatchID
}

// NewDP builds a group of dp attention ranks from one scheduler configuration: every rank is a
// replica of the configuration, whose pool sizes and request limits are already per rank.
func NewDP(cfg sched.Config, dp int, method string, pricer Pricer, list fields.FieldList) (*DPGroup, error) {
	if dp < 2 {
		return nil, fmt.Errorf("sglang: a DP-attention group needs at least two ranks, got %d", dp)
	}
	pd := cfg.DisaggregationMode == "prefill" || cfg.DisaggregationMode == "decode"
	switch method {
	case BalanceRoundRobin, BalanceTotalRequests, BalanceTotalTokens:
	case BalanceFollowBootstrapRoom:
		if !pd {
			return nil, fmt.Errorf("sglang: load_balance_method follow_bootstrap_room routes by a P/D request's bootstrap room, which a colocated server's requests do not carry")
		}
	default:
		return nil, fmt.Errorf("sglang: load_balance_method %q is not one the DP controller has", method)
	}
	if cfg.DisaggregationMode == "prefill" && method != BalanceFollowBootstrapRoom {
		// The decode node's receiver reaches rank bootstrap_room mod dp only under follow_bootstrap_room;
		// otherwise it asks the prefill node's bootstrap server which rank holds the room, which the port
		// does not model.
		return nil, fmt.Errorf("sglang: a prefill node with DP attention and load_balance_method %q: the decode node queries the prefill rank of each room, which is not modelled (follow_bootstrap_room is)", method)
	}
	g := &DPGroup{pricer: pricer, method: method, rankOf: map[string]int{}, budReqs: make([]int, dp), budToks: make([]int, dp), rankPreempted: make([]int, dp)}
	if pd {
		g.pd = newDPPD(cfg.DisaggregationMode)
	}
	for i := 0; i < dp; i++ {
		e, err := New(cfg, pricer, list)
		if err != nil {
			return nil, err
		}
		g.ranks = append(g.ranks, e)
	}
	return g, nil
}

// RankOf is the rank a request lives on, while it is in the group.
func (g *DPGroup) RankOf(id string) (int, bool) {
	k, ok := g.rankOf[id]
	return k, ok
}

// Ranks is the number of attention-DP ranks.
func (g *DPGroup) Ranks() int { return len(g.ranks) }

// SetHost, SetHostFacts and SetDrafting state to every rank what the host resolved of the pool.
func (g *DPGroup) SetHost(h plan.HostPlan) {
	for _, r := range g.ranks {
		r.SetHost(h)
	}
}

func (g *DPGroup) SetHostFacts(h engine.HostFacts) {
	for _, r := range g.ranks {
		r.SetHostFacts(h)
	}
}

func (g *DPGroup) SetDrafting(d engine.DraftSpec) {
	for _, r := range g.ranks {
		r.SetDrafting(d)
	}
}

// pick is the rank the controller sends a request to (round_robin_scheduler, total_requests_scheduler
// and total_tokens_scheduler, data_parallel_controller.py:877-917@c4af57ff).
func (g *DPGroup) pick(r engine.Request, now engine.Time) int {
	switch g.method {
	case BalanceFollowBootstrapRoom:
		room, _ := roomOfRequest(r)
		return int(room % int64(len(g.ranks)))
	case BalanceRoundRobin:
		k := g.rr % len(g.ranks)
		g.rr = (g.rr + 1) % len(g.ranks)
		return k
	}
	// refresh_load_budget: the ranks' snapshots replace the speculative counts at most every 20 ms.
	if !g.refreshed || now-g.lastRefresh >= budgetRefreshUs {
		g.refreshed, g.lastRefresh = true, now
		for i, e := range g.ranks {
			g.budReqs[i], g.budToks[i] = e.sc.Load()
		}
	}
	k := 0
	if g.method == BalanceTotalRequests {
		// total_requests.index(min(total_requests)): the first rank of the least load.
		for i := range g.budReqs {
			if g.budReqs[i] < g.budReqs[k] {
				k = i
			}
		}
		g.budReqs[k]++
		return k
	}
	// total_tokens, with total_requests as the tie-break.
	for i := range g.budToks {
		if g.budToks[i] < g.budToks[k] || (g.budToks[i] == g.budToks[k] && g.budReqs[i] < g.budReqs[k]) {
			k = i
		}
	}
	g.budReqs[k]++
	g.budToks[k] += len(r.Prompt)
	return k
}

// Add sends the request to the rank the controller picks.
func (g *DPGroup) Add(r engine.Request, now engine.Time) error {
	if err := r.Validate(); err != nil {
		return err
	}
	if _, dup := g.rankOf[r.ID]; dup {
		return fmt.Errorf("sglang: request %s is already in the engine", r.ID)
	}
	var room int64
	if g.pd != nil {
		var err error
		if room, err = roomOfRequest(r); err != nil {
			return err
		}
		if _, used := g.pd.roomRank[room]; used {
			return fmt.Errorf("sglang: request %s: bootstrap room %d is already used", r.ID, room)
		}
	}
	rr, reqs, toks := g.rr, append([]int(nil), g.budReqs...), append([]int(nil), g.budToks...)
	k := g.pick(r, now)
	if err := g.ranks[k].Add(r, now); err != nil {
		// A request the rank refuses leaves no trace, the controller's counters included.
		g.rr, g.budReqs, g.budToks = rr, reqs, toks
		return err
	}
	g.rankOf[r.ID] = k
	if g.pd != nil {
		g.pd.roomRank[room], g.pd.roomOf[r.ID] = k, room
	}
	return nil
}

// gone drops what the group keeps of a request that left it.
func (g *DPGroup) gone(id string) {
	delete(g.rankOf, id)
	if g.pd != nil {
		if room, ok := g.pd.roomOf[id]; ok {
			delete(g.pd.roomRank, room)
			delete(g.pd.roomOf, id)
		}
	}
}

// InFlightLimit is the ranks' own: one in the normal loop, two under overlap scheduling.
func (g *DPGroup) InFlightLimit() int { return g.ranks[0].InFlightLimit() }

// Schedule runs one iteration of every rank's scheduler loop. The contract batch is the ranks'
// batches that run tokens; a rank with none runs the IDLE batch, which is no batch of the contract.
func (g *DPGroup) Schedule(now engine.Time) (engine.Batch, error) {
	if len(g.inflight) >= g.InFlightLimit() {
		return engine.Batch{}, engine.ErrNoCapacity
	}
	it := &dpIter{rank: map[int]engine.BatchID{}}
	var out engine.Batch
	for i, r := range g.ranks {
		rb, err := r.Schedule(now)
		if errors.Is(err, engine.ErrNoCapacity) {
			continue
		}
		if err != nil {
			return engine.Batch{}, err
		}
		out.Preempted = append(out.Preempted, rb.Preempted...)
		g.rankPreempted[i] += len(rb.Preempted)
		out.Finished = append(out.Finished, rb.Finished...)
		for _, f := range rb.Finished {
			g.gone(f.ID)
		}
		if g.pd != nil {
			out.TransfersStarted = append(out.TransfersStarted, g.renumber(i, rb.TransfersStarted)...)
		}
		if rb.ID != 0 {
			it.rank[i] = rb.ID
			out.Reqs = append(out.Reqs, rb.Reqs...)
		}
	}
	if len(it.rank) == 0 {
		return out, nil
	}
	g.nextID++
	it.id, out.ID = g.nextID, g.nextID
	g.inflight = append(g.inflight, it)
	return out, nil
}

// StepTime prices the iteration: the slowest rank's forward pass (engine.SlowestRank).
func (g *DPGroup) StepTime(b engine.Batch) engine.Duration {
	per := engine.SplitByRank(b, len(g.ranks), g.RankOf)
	return engine.SlowestRank(per, g.pricer, g.pricer.StepTime)
}

// StepTimeClasses implements engine.ClassPriced: the iteration's price and the class times of the rank
// that sets it, the slowest (its time is what the step costs); nil when the pricer states none.
func (g *DPGroup) StepTimeClasses(b engine.Batch) (engine.Duration, map[string]int64) {
	p, ok := g.pricer.(DPClassPricer)
	if !ok {
		return g.StepTime(b), nil
	}
	times, classes := p.StepTimesClassesAcrossDP(engine.SplitByRank(b, len(g.ranks), g.RankOf))
	worst, slow := engine.Slowest(times)
	if slow < 0 {
		return 1, nil
	}
	return worst, classes[slow]
}

// StepClassNanos implements engine.ClassTimed.
func (g *DPGroup) StepClassNanos(b engine.Batch) map[string]int64 {
	_, c := g.StepTimeClasses(b)
	return c
}

// Complete applies the oldest iteration's results on every rank that ran in it.
func (g *DPGroup) Complete(id engine.BatchID, o engine.Outcome, end engine.Time) (engine.Result, error) {
	if len(g.inflight) == 0 {
		return engine.Result{}, engine.ErrUnknownBatch
	}
	it := g.inflight[0]
	if it.id != id {
		for _, f := range g.inflight {
			if f.id == id {
				return engine.Result{}, engine.ErrOutOfOrder
			}
		}
		return engine.Result{}, engine.ErrUnknownBatch
	}
	out := engine.Result{Emitted: map[string]int{}}
	for i, r := range g.ranks {
		rid, ran := it.rank[i]
		if !ran {
			continue
		}
		res, err := r.Complete(rid, o, end)
		if err != nil {
			return engine.Result{}, err
		}
		for k, v := range res.Emitted {
			out.Emitted[k] = v
		}
		out.EmittedOrder = append(out.EmittedOrder, res.EmittedOrder...)
		out.FirstTokens = append(out.FirstTokens, res.FirstTokens...)
		out.Finished = append(out.Finished, res.Finished...)
		out.KVEvents = append(out.KVEvents, res.KVEvents...)
		out.Handoffs = append(out.Handoffs, res.Handoffs...)
		for _, f := range res.Finished {
			g.gone(f.ID)
		}
	}
	g.inflight = g.inflight[1:]
	return out, nil
}

// TransferDone reports a rank's write landed, by the group's transfer ID; a colocated group starts no
// transfer.
func (g *DPGroup) TransferDone(id engine.TransferID, ok bool, now engine.Time) error {
	if g.pd == nil {
		return g.ranks[0].TransferDone(id, ok, now)
	}
	rt, known := g.pd.transfer[id]
	if !known {
		return fmt.Errorf("%w: sglang: transfer %d is not a write of this group", engine.ErrUnknownTransfer, id)
	}
	delete(g.pd.transfer, id)
	return g.ranks[rt.rank].TransferDone(rt.id, ok, now)
}

// Finish ends a request on the rank that holds it.
func (g *DPGroup) Finish(id string, why engine.FinishReason, now engine.Time) error {
	k, ok := g.rankOf[id]
	if !ok {
		return nil
	}
	g.gone(id)
	return g.ranks[k].Finish(id, why, now)
}

// NextWake: nothing changes without an input.
func (g *DPGroup) NextWake(engine.Time) (engine.Time, bool) { return 0, false }

// Metrics is every rank's families, each sample labelled with its rank (dp_rank).
func (g *DPGroup) Metrics(now engine.Time) engine.Metrics {
	out := engine.Metrics{At: now}
	byName := map[string]int{}
	for i, r := range g.ranks {
		for _, f := range r.Metrics(now).Families {
			k, ok := byName[f.Name]
			if !ok {
				k = len(out.Families)
				byName[f.Name] = k
				out.Families = append(out.Families, engine.Family{Name: f.Name, Kind: f.Kind, Help: f.Help})
			}
			for _, s := range f.Samples {
				labels := map[string]string{"dp_rank": fmt.Sprint(i)}
				for lk, lv := range s.Labels {
					labels[lk] = lv
				}
				out.Families[k].Samples = append(out.Families[k].Samples, engine.Sample{Name: s.Name, Labels: labels, Value: s.Value})
			}
		}
	}
	return out
}

// Snapshot is the group's totals.
func (g *DPGroup) Snapshot() engine.State {
	var st engine.State
	for _, r := range g.ranks {
		s := r.Snapshot()
		st.Waiting += s.Waiting
		st.Running += s.Running
		st.KVBlocksTotal += s.KVBlocksTotal
		st.KVBlocksUsed += s.KVBlocksUsed
		st.KVBlockSize = s.KVBlockSize
	}
	st.InFlight = len(g.inflight)
	return st
}

// RankSnapshot is one rank's own state.
func (g *DPGroup) RankSnapshot(rank int) engine.State { return g.ranks[rank].Snapshot() }

// Fields is the field list of the release the engine models.
func (g *DPGroup) Fields() fields.FieldList { return g.ranks[0].Fields() }

// HostFacts implements engine.Hosted.
func (g *DPGroup) HostFacts() engine.HostFacts { return g.ranks[0].HostFacts() }

// Drafting implements engine.Drafting.
func (g *DPGroup) Drafting() engine.DraftSpec { return g.ranks[0].Drafting() }

// Plan states what a step of the group schedules: each rank's limits, over the ranks.
func (g *DPGroup) Plan() plan.PoolPlan {
	p := g.ranks[0].Plan()
	p.Batch.Requests *= len(g.ranks)
	p.Batch.Tokens *= units.Tokens(len(g.ranks))
	return p
}

var (
	_ engine.Engine      = (*DPGroup)(nil)
	_ engine.Planned     = (*DPGroup)(nil)
	_ engine.Hosted      = (*DPGroup)(nil)
	_ engine.ClassPriced = (*DPGroup)(nil)
	_ engine.ClassTimed  = (*DPGroup)(nil)
)
