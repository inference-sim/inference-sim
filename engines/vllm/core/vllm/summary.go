// Original to blis-vllm. StubTwin has no upstream counterpart: it is how a simulator asks the engine for a copy
// of itself at a fixed step price.

package vllm

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// stubStepUs is the step time of a stub twin. Any positive time gives the same schedule under a
// closed loop with no client delay; this one keeps the twin's microsecond clock exact.
const stubStepUs = 1000

// StubTwin implements engine.StubTwin: a fresh engine of the same resolved settings that prices
// every step at one fixed duration. It refuses a pool whose schedule depends on more than its own
// scheduler: a KV connector or offload tier (transfers and their pricing), and a data-parallel rank.
func (e *Engine) StubTwin() (engine.Engine, error) {
	if err := e.twinRefusal(); err != nil {
		return nil, err
	}
	return newEngine(e.settings, FixedPricer(stubStepUs))
}

// PricedTwin implements engine.PricedTwin: the same twin with the engine's own pricer, for a load whose
// schedule depends on step times.
func (e *Engine) PricedTwin() (engine.Engine, error) {
	if err := e.twinRefusal(); err != nil {
		return nil, err
	}
	return newEngine(e.settings, e.pricer)
}

var _ engine.PricedTwin = (*Engine)(nil)

func (e *Engine) twinRefusal() error {
	switch {
	case e.settings.connector != nil:
		return fmt.Errorf("vllm: a pool with a KV connector has a schedule that depends on its transfers, not on its scheduler alone")
	case e.settings.offload != nil:
		return fmt.Errorf("vllm: a pool with a KV offload tier has a schedule that depends on its transfers, not on its scheduler alone")
	case e.dp != 1:
		return fmt.Errorf("vllm: a data-parallel rank is scheduled with its group, not alone")
	}
	return nil
}

var _ engine.StubTwin = (*Engine)(nil)

// ClosedFormSummary implements engine.ClosedFormSummary from the scheduler's own test of whether any
// cap can bind the load (sched.Scheduler.UnboundFor). It refuses, as StubTwin does, a pool whose
// schedule depends on its transfers or on its group, and a pool whose engine core throttles prefills
// (prefill_schedule_interval above 1): that rule is the core's (core.Core.PrefillScheduleInterval),
// which the scheduler's test does not see.
func (e *Engine) ClosedFormSummary(l engine.ClosedLoad) (engine.ScheduleSummary, bool) {
	if l.Validate() != nil || e.settings.connector != nil || e.settings.offload != nil || e.dp != 1 ||
		e.settings.dp.prefillInterval > 1 {
		return engine.ScheduleSummary{}, false
	}
	peak, maxPrompt := 0, 0
	for _, p := range l.PromptTokens {
		maxPrompt = max(maxPrompt, p)
		for _, o := range l.OutputTokens {
			peak = max(peak, p+o)
		}
	}
	running, ok := e.s.UnboundFor(l.Clients, peak, maxPrompt)
	if !ok {
		return engine.ScheduleSummary{}, false
	}
	return engine.ScheduleSummary{Running: float64(running), Waiting: float64(l.Clients - running), ClosedForm: true}, true
}

var _ engine.ClosedFormSummary = (*Engine)(nil)

// ReducedFormRefusal implements engine.ReducedFormLimit: the reduced queueing form admits a prompt at the
// next step, so it does not model an engine core that schedules prefills only every
// prefill_schedule_interval-th step (_should_throttle_prefills, vllm/v1/engine/core.py:706-710@3b3ffc97).
func (e *Engine) ReducedFormRefusal(engine.ClosedLoad) string {
	if n := e.settings.dp.prefillInterval; n > 1 {
		return fmt.Sprintf("a pool whose engine core schedules prefills every %d steps (prefill_schedule_interval %d), "+
			"which the reduced form does not model", n, n)
	}
	return ""
}

var _ engine.ReducedFormLimit = (*Engine)(nil)
