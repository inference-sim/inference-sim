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
