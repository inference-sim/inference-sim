// Original to blis-sglang.

package sglang

import (
	"fmt"
	"math"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// DPRanks implements engine.RankObserver.
func (g *DPGroup) DPRanks() int { return len(g.ranks) }

// RankPreemptions implements engine.RankObserver: the preemptions each rank's scheduler has made.
func (g *DPGroup) RankPreemptions() []int { return append([]int(nil), g.rankPreempted...) }

var _ engine.RankObserver = (*DPGroup)(nil)

// twin builds a fresh group of the same ranks and balancer, priced by p, with what the host resolved of
// the pool stated to its ranks.
func (g *DPGroup) twin(p Pricer) (engine.Engine, error) {
	r0 := g.ranks[0]
	cfg := r0.cfg
	cfg.EnableKVEvents = false
	t, err := NewDP(cfg, len(g.ranks), g.method, p, r0.list)
	if err != nil {
		return nil, err
	}
	for _, r := range t.ranks {
		r.host, r.facts, r.drafting = r0.host, r0.facts, r0.drafting
	}
	return t, nil
}

// StubTwin implements engine.StubTwin: a fresh group of the same ranks and controller priced at one fixed
// step time.
func (g *DPGroup) StubTwin() (engine.Engine, error) { return g.twin(FixedPricer(stubStepUs)) }

// PricedTwin implements engine.PricedTwin: the same group with the engine's own pricer.
func (g *DPGroup) PricedTwin() (engine.Engine, error) { return g.twin(g.pricer) }

var (
	_ engine.StubTwin   = (*DPGroup)(nil)
	_ engine.PricedTwin = (*DPGroup)(nil)
)

// ClosedFormSummary implements engine.ClosedFormSummary for a group: the controller spreads the clients
// over the ranks to within one request, so each rank runs min(its clients, its request bound) when no
// cap of a rank can bind its busiest share (the scheduler's own test, on the rank with the most clients).
// The ranks are reported at their mean share, and the group's totals are their sums.
func (g *DPGroup) ClosedFormSummary(l engine.ClosedLoad) (engine.ScheduleSummary, bool) {
	if l.Validate() != nil {
		return engine.ScheduleSummary{}, false
	}
	peak, maxPrompt := 0, 0
	for _, p := range l.PromptTokens {
		maxPrompt = max(maxPrompt, p)
		for _, o := range l.OutputTokens {
			peak = max(peak, p+o)
		}
	}
	n := len(g.ranks)
	busiest := (l.Clients + n - 1) / n
	running, ok := g.ranks[0].sc.UnboundFor(busiest, peak, maxPrompt)
	if !ok {
		return engine.ScheduleSummary{}, false
	}
	mean := float64(l.Clients) / float64(n)
	perRank := math.Min(mean, float64(running))
	if running < busiest { // the request bound is below the busiest share: it is the bound
		perRank = float64(running)
	}
	// Imbalance is one: a step of the group is priced by asking its own twin for the step's requests, which the
	// controller deals to the ranks itself, so the busiest rank's share is already in the price.
	out := engine.ScheduleSummary{ClosedForm: true, Imbalance: 1}
	for i := 0; i < n; i++ {
		out.Ranks = append(out.Ranks, engine.RankSummary{Running: perRank, Waiting: mean - perRank})
	}
	out.Running, out.Waiting = perRank*float64(n), (mean-perRank)*float64(n)
	return out, true
}

var _ engine.ClosedFormSummary = (*DPGroup)(nil)

// RankTwin implements engine.RankReducer: a stub twin of one rank, when one rank with its share of the
// clients provably stands for the group.
//
// The argument. Take a group of n ranks built from one configuration (so every rank has the same
// scheduler, pool, request bound and pricer), behind the one DataParallelController, and a closed load of
// C clients, n dividing C, every request of which has the same prompt and output length. Claim: at every
// instant the n ranks are in the same state up to renaming of requests.
//   - At the start the controller deals C identical requests. Round robin gives each rank C/n. The
//     total_requests and total_tokens methods take the first rank of the least load, then raise that rank's
//     count (and its tokens by the prompt length), so with equal counts they deal in rank order and, C/n
//     rounds of n, give each rank C/n requests of the same length.
//   - The ranks step in lock-step (dp_attn.py): every iteration schedules every rank, a rank with nothing to
//     run runs an idle batch, and no rank's scheduling reads another's state; with equal states the ranks
//     make the same scheduling, retraction and completion decisions, so after each iteration they are again
//     in the same state.
//   - A request finishes on every rank in the same iteration, so the re-entering requests arrive m per
//     rank, n*m together. Between refreshes of the controller's load budget the counts it holds were equal
//     across the ranks when last read and are raised by whole rounds of n; at a refresh the counts are read
//     from ranks in equal states. In both cases the counts are equal across ranks, so the n*m requests are
//     dealt in rank order, m to each.
//
// By induction the ranks stay equal; each is then a single engine fed C/n clients, and the group's totals
// are n times one rank's. The argument needs identical requests and a load the ranks divide; a mixed load
// is dealt in an order a single engine's cycle of lengths does not reproduce, so it is declined and the
// full group is run. It is tested against the group's own twin (sim/engine_summary_sglang_dp_test.go).
func (g *DPGroup) RankTwin(l engine.ClosedLoad) (engine.Engine, int, error) {
	n := len(g.ranks)
	switch {
	case l.Validate() != nil:
		return nil, 0, l.Validate()
	case l.Clients%n != 0:
		return nil, 0, fmt.Errorf("sglang: %d clients do not divide over %d ranks", l.Clients, n)
	case !allEqual(l.PromptTokens) || !allEqual(l.OutputTokens):
		return nil, 0, fmt.Errorf("sglang: a load of several request lengths is dealt to the ranks in an order a single rank does not reproduce")
	}
	twin, err := g.ranks[0].twin(FixedPricer(stubStepUs))
	return twin, n, err
}

var _ engine.RankReducer = (*DPGroup)(nil)

func allEqual(v []int) bool {
	for _, x := range v {
		if x != v[0] {
			return false
		}
	}
	return len(v) > 0
}

// PrefixCaching implements engine.PrefixCaching.
func (g *DPGroup) PrefixCaching() bool { return g.ranks[0].PrefixCaching() }

var _ engine.PrefixCaching = (*DPGroup)(nil)
