// Original to blis-vllm.

package vllm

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

func (g *DPGroup) twinRefusal() error {
	switch {
	case g.balancing != "":
		return fmt.Errorf("vllm: a group under %s data-parallel load balancing is balanced by the router outside the engine, not by the group alone", g.balancing)
	case g.settings.connector != nil:
		return fmt.Errorf("vllm: a group with a KV connector has a schedule that depends on its transfers, not on its scheduler alone")
	case g.settings.offload != nil:
		return fmt.Errorf("vllm: a group with a KV offload tier has a schedule that depends on its transfers, not on its scheduler alone")
	}
	return nil
}

// StubTwin implements engine.StubTwin: a fresh group of the same ranks, balancer and waves priced at one
// fixed step time. The ranks are the engine's own, balanced by its own internal load balancer.
func (g *DPGroup) StubTwin() (engine.Engine, error) {
	if err := g.twinRefusal(); err != nil {
		return nil, err
	}
	return newDPGroup(g.settings, FixedPricer(stubStepUs))
}

// PricedTwin implements engine.PricedTwin: the same group with the engine's own pricer.
func (g *DPGroup) PricedTwin() (engine.Engine, error) {
	if err := g.twinRefusal(); err != nil {
		return nil, err
	}
	return newDPGroup(g.settings, g.pricer)
}

var (
	_ engine.StubTwin   = (*DPGroup)(nil)
	_ engine.PricedTwin = (*DPGroup)(nil)
)

// ClosedFormSummary implements engine.ClosedFormSummary for a group: the balancer spreads the clients
// over the ranks to within one request, so each rank runs min(its clients, its request bound) when no
// cap of a rank can bind its busiest share (the scheduler's own test, on the rank with the most clients).
// The ranks are reported at their mean share, and the group's totals are their sums.
func (g *DPGroup) ClosedFormSummary(l engine.ClosedLoad) (engine.ScheduleSummary, bool) {
	if l.Validate() != nil || g.twinRefusal() != nil {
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
	running, ok := g.ranks[0].e.s.UnboundFor(busiest, peak, maxPrompt)
	if !ok {
		return engine.ScheduleSummary{}, false
	}
	mean := float64(l.Clients) / float64(n)
	perRank := math.Min(mean, float64(running))
	if running < busiest { // the request bound is below the busiest share: it is the bound
		perRank = float64(running)
	}
	out := engine.ScheduleSummary{ClosedForm: true, Imbalance: float64(min(busiest, running)) / math.Max(perRank, 1e-9)}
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
// The argument. Take a group of n ranks built from one resolved configuration (so every rank has the same
// scheduler, pool, request bound and pricer), under the internal balancer with one front-end client, and a
// closed load of C clients, n dividing C, every request of which has the same prompt and output length.
// Claim: at every instant the n ranks are in the same state up to renaming of requests.
//   - At the start the balancer deals C identical requests: its score for a rank is the greater of the
//     rank's in-flight count (the client's own, updated at once) and its published waiting + running (which
//     the engine can only have below the in-flight count, since it counts a subset of the routed requests),
//     plus a penalty that depends on the rank's published waiting count and KV usage only. Equal scores
//     tie, and a tie goes to the first rank from a rotating start that moves by one at every routing. Each
//     routing raises the chosen rank's score, so the C requests are dealt round-robin and every rank
//     receives C/n of them, all identical.
//   - The ranks run in lockstep waves (core.DP): every iteration schedules every rank, a rank with
//     nothing to run runs a dummy batch, and no rank's step reads another's state; with equal states and
//     equal requests the ranks make the same scheduling, preemption and completion decisions, so after
//     each iteration they are again in the same state (the sync and prefill intervals count iterations,
//     the same for all ranks).
//   - A request finishes on every rank in the same iteration. The group's finishes are all processed before
//     the arrival events they cause run, so the balancer sees every rank with the same in-flight count and
//     the same published figures (published from equal states); the re-entering requests, as many as
//     finished, are dealt by the same round-robin, m per rank. The states stay equal.
//
// By induction the ranks stay equal; each is then a single engine fed C/n clients, and the group's totals
// are n times one rank's. The argument needs identical requests (a mixed load is dealt by the balancer to
// ranks in an order a single engine's cycle of lengths does not reproduce, and measurably differs), and
// breaks with several front-end clients (each keeps its own counts and rotation), with a load the ranks
// cannot divide, and with a pool the ranks do not share; those are declined here, and the full group is
// run. It is also tested against the group's own twin (sim/engine_summary_dp_test.go).
func (g *DPGroup) RankTwin(l engine.ClosedLoad) (engine.Engine, int, error) {
	if err := g.twinRefusal(); err != nil {
		return nil, 0, err
	}
	n := len(g.ranks)
	switch {
	case l.Validate() != nil:
		return nil, 0, l.Validate()
	case l.Clients%n != 0:
		return nil, 0, fmt.Errorf("vllm: %d clients do not divide over %d ranks", l.Clients, n)
	case g.settings.dp.clients > 1:
		return nil, 0, fmt.Errorf("vllm: a group with %d front-end clients deals requests by each client's own counts", g.settings.dp.clients)
	case !allEqual(l.PromptTokens) || !allEqual(l.OutputTokens):
		return nil, 0, fmt.Errorf("vllm: a load of several request lengths is dealt to the ranks in an order a single rank does not reproduce")
	}
	twin, err := newEngine(g.settings, FixedPricer(stubStepUs))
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

// maxClientsPerRank is the most clients a rank may have for the reduced form to answer the group:
// above it the ranks' bursts of arrivals over-state the step by 10 to 90 percent (46 sample points:
// dp 2 at 8 clients -1 percent TPOT, dp 8 at 128 clients +11, at 256 clients +9 to +79, throughput -6
// to -43), and the group is answered by running it.
const maxClientsPerRank = 16

// ReducedFormRefusal implements engine.ReducedFormLimit.
func (g *DPGroup) ReducedFormRefusal(l engine.ClosedLoad) string {
	if n := len(g.ranks); n > 1 && l.Clients > maxClientsPerRank*n {
		return fmt.Sprintf("a data-parallel group of %d ranks with more than %d clients a rank (%d): its prompts arrive in bursts of a rank each, which the reduced form does not model", n, maxClientsPerRank, l.Clients)
	}
	return ""
}

var _ engine.ReducedFormLimit = (*DPGroup)(nil)
