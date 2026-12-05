// Original to blis-sglang.

package sglang

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// stubStepUs is the step time of a stub twin. Any positive time gives the same schedule under a closed
// loop with no client delay.
const stubStepUs = 1000

// FixedPricer prices every step at the same duration, for a twin that holds step time fixed.
type FixedPricer engine.Duration

// StepTime implements Pricer.
func (f FixedPricer) StepTime(engine.Batch) engine.Duration { return max(engine.Duration(f), 1) }

// StubTwin implements engine.StubTwin: a fresh engine of the same scheduler configuration that prices
// every step at one fixed duration and publishes no KV events. It refuses a node of a disaggregated
// pair, whose schedule depends on its peer and the transfers between them.
func (e *Engine) StubTwin() (engine.Engine, error) { return e.twin(FixedPricer(stubStepUs)) }

// PricedTwin implements engine.PricedTwin: the same twin with the engine's own pricer.
func (e *Engine) PricedTwin() (engine.Engine, error) { return e.twin(e.pricer) }

var _ engine.PricedTwin = (*Engine)(nil)

func (e *Engine) twin(p Pricer) (engine.Engine, error) {
	if e.pd != nil {
		return nil, fmt.Errorf("sglang: a %s node of a disaggregated pair is scheduled with its peer, not alone", e.cfg.DisaggregationMode)
	}
	cfg := e.cfg
	cfg.EnableKVEvents = false
	twin, err := New(cfg, p, e.list)
	if err != nil {
		return nil, err
	}
	twin.host, twin.facts, twin.drafting = e.host, e.facts, e.drafting
	return twin, nil
}

var _ engine.StubTwin = (*Engine)(nil)

// ClosedFormSummary implements engine.ClosedFormSummary from the scheduler's own test of whether any cap
// can bind the load (sched.Scheduler.UnboundFor).
func (e *Engine) ClosedFormSummary(l engine.ClosedLoad) (engine.ScheduleSummary, bool) {
	if l.Validate() != nil || e.pd != nil || e.tier != nil {
		return engine.ScheduleSummary{}, false
	}
	peak, maxPrompt := 0, 0
	for _, p := range l.PromptTokens {
		maxPrompt = max(maxPrompt, p)
		for _, o := range l.OutputTokens {
			peak = max(peak, p+o)
		}
	}
	running, ok := e.sc.UnboundFor(l.Clients, peak, maxPrompt)
	if !ok {
		return engine.ScheduleSummary{}, false
	}
	return engine.ScheduleSummary{Running: float64(running), Waiting: float64(l.Clients - running), ClosedForm: true}, true
}

var _ engine.ClosedFormSummary = (*Engine)(nil)

// ClosedFormRefusal implements engine.ClosedFormRefusal: what the scheduler's test declines the load on.
func (e *Engine) ClosedFormRefusal(l engine.ClosedLoad) string {
	if err := l.Validate(); err != nil {
		return err.Error()
	}
	if e.pd != nil {
		return "the node is part of a disaggregated pair"
	}
	if e.tier != nil {
		return "the engine runs a host KV tier, whose transfers the closed form does not carry"
	}
	peak, maxPrompt := 0, 0
	for _, p := range l.PromptTokens {
		maxPrompt = max(maxPrompt, p)
		for _, o := range l.OutputTokens {
			peak = max(peak, p+o)
		}
	}
	_, why := e.sc.UnboundWhy(l.Clients, peak, maxPrompt)
	return why
}

var _ engine.ClosedFormRefusal = (*Engine)(nil)

// PrefixCaching implements engine.PrefixCaching: the radix cache keeps the prompts of finished requests. The scheduler builds no
// other tree cache (sched.New refuses it), so caching is on unless disable_radix_cache turned the cache off (cfg.Disable), as a
// P/D decode node's is.
func (e *Engine) PrefixCaching() bool {
	return e.cfg.TreeCache == "UnifiedRadixCache" && !e.cfg.Disable
}

var _ engine.PrefixCaching = (*Engine)(nil)
