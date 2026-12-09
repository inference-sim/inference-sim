package sim

import (
	"errors"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/enginetest"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// idlePoller holds the requests it is given and runs no forward pass before until (never when
// until is 0): each schedule runs nothing, and the engine asks to be stepped again pollUs later.
// That is the shape of the #2922 and #2926 hangs, which SIM-7's step count did not see because no
// step ran tokens (inference-sim#2927). On its storeAt-th poll (none when 0) it starts one CPU-tier
// store, priced by the Environment. From until on it is the FIFO. Methods it does not override are
// the FIFO's.
type idlePoller struct {
	*enginetest.FIFO
	until   engine.Time
	pollUs  engine.Duration
	storeAt int
	polls   int
	held    bool
}

func (e *idlePoller) idle(now engine.Time) bool { return e.until == 0 || now < e.until }

func (e *idlePoller) Add(r engine.Request, now engine.Time) error {
	e.held = true
	return e.FIFO.Add(r, now)
}

func (e *idlePoller) Schedule(now engine.Time) (engine.Batch, error) {
	if !e.idle(now) {
		return e.FIFO.Schedule(now)
	}
	e.polls++
	var b engine.Batch
	if e.polls == e.storeAt {
		b.TransfersStarted = []engine.Transfer{tierTransfer(1001, "a", engine.TransferStore)}
	}
	return b, nil
}

func (e *idlePoller) NextWake(now engine.Time) (engine.Time, bool) {
	if e.held && e.idle(now) {
		return now + e.pollUs, true
	}
	return e.FIFO.NextWake(now)
}

// Plan implements engine.Planned, for the store's pricing.
func (e *idlePoller) Plan() plan.PoolPlan { return tierPlan() }

func (e *idlePoller) TransferDone(id engine.TransferID, ok bool, now engine.Time) error {
	if id > 1000 {
		return nil
	}
	return e.FIFO.TransferDone(id, ok, now)
}

// runIdle drives d until its events run out, the watchdog fires or maxEvents have run, which bounds
// a run the watchdog does not stop.
func runIdle(d *EngineDriver, maxEvents int) {
	for i := 0; i < maxEvents && d.HasPendingEvents() && d.StallErr() == nil; i++ {
		d.ProcessNextEvent()
	}
}

func newIdlePoller(t *testing.T, until engine.Time, storeAt int) *idlePoller {
	t.Helper()
	fifo, err := enginetest.NewFIFO(enginetest.FIFOConfig{MaxRunning: 4, TokenBudget: 64, StepBaseUs: 100, StepPerTokenUs: 1})
	if err != nil {
		t.Fatal(err)
	}
	return &idlePoller{FIFO: fifo, until: until, pollUs: 10, storeAt: storeAt}
}

// SIM-7 (inference-sim#2927): an engine that keeps asking to be stepped and never runs a forward
// pass, lands anything or takes a new request fails the run after the watchdog's limit of such
// schedules, naming what it saw; before, no step ran tokens, so the watchdog never counted one and
// the run polled for ever.
func TestEngineDriver_WatchdogFailsAnEngineThatOnlyPollsIdle(t *testing.T) {
	eng := newIdlePoller(t, 0, 0)
	d := NewEngineDriver(eng, EngineDriverConfig{Horizon: 1 << 40, StallSteps: 50})
	d.InjectArrival(&Request{ID: "a", InputTokens: tokens(10), OutputTokens: tokens(4)})
	runIdle(d, 100_000)
	err := d.StallErr()
	if !errors.Is(err, ErrNoProgress) {
		t.Fatalf("an engine that polls idle for ever: StallErr = %v after %d polls, want ErrNoProgress", err, eng.polls)
	}
	if !strings.Contains(err.Error(), "ran no forward pass while the engine still asked to be stepped") {
		t.Errorf("the error does not say what stalled: %v", err)
	}
	if eng.polls > 60 {
		t.Errorf("the watchdog fired after %d polls, want it at its limit of 50", eng.polls)
	}
}

// The closest run that must not trip it (SIM-9): idle polling that something new interrupts is
// waiting, not a stall. With a limit of 50, the engine polls idle about 120 times before it runs its
// requests, but never 50 in a row without news: a second request arrives at 400 µs, a tier store it
// starts on its 75th poll lands 100 µs later, and it runs from 1200 µs. Every request completes.
// Without either reset (an arrival, a landing) the count passes 50 and the run fails.
func TestEngineDriver_WatchdogAllowsIdlePollingThatArrivalsAndLandingsInterrupt(t *testing.T) {
	eng := newIdlePoller(t, 1200, 75)
	d := NewEngineDriver(eng, EngineDriverConfig{Horizon: 1 << 40, StallSteps: 50, Environment: tierEnv(100)})
	d.InjectArrival(&Request{ID: "a", InputTokens: tokens(10), OutputTokens: tokens(4)})
	d.InjectArrivalAt(&Request{ID: "b", InputTokens: tokens(10), OutputTokens: tokens(4)}, 400)
	runIdle(d, 100_000)
	if err := d.StallErr(); err != nil {
		t.Fatalf("idle polling interrupted by an arrival and a landing: StallErr = %v after %d polls", err, eng.polls)
	}
	if eng.polls < 100 {
		t.Fatalf("the engine polled idle %d times; the test needs more than twice the limit to mean anything", eng.polls)
	}
	if d.Metrics.CompletedRequests != 2 {
		t.Errorf("completed %d requests, want 2", d.Metrics.CompletedRequests)
	}
}

// blockedPoller is a FIFO that follows every schedule that runs a forward pass with two that run
// nothing, a step apart, as an engine whose batch queue is full returns empty schedules until its
// step completes (vLLM's step_with_batch_queue, vllm/v1/engine/core.py:835-842@3b3ffc97).
type blockedPoller struct {
	*enginetest.FIFO
	empties int
}

func (e *blockedPoller) Schedule(now engine.Time) (engine.Batch, error) {
	if e.empties > 0 {
		e.empties--
		return engine.Batch{}, nil
	}
	b, err := e.FIFO.Schedule(now)
	if err == nil && !b.Empty() {
		e.empties = 2
	}
	return b, err
}

func (e *blockedPoller) NextWake(now engine.Time) (engine.Time, bool) {
	if e.empties > 0 {
		return now + 1, true
	}
	return e.FIFO.NextWake(now)
}

// A forward pass is progress for the idle count even when it emits nothing: a 240-token prompt
// prefills in 30 chunks of 8 that emit nothing, each followed by two empty schedules. That is 60
// idle schedules against a limit of 50, which every forward pass interrupts, and 30 silent steps,
// under the step count's limit. The request completes.
func TestEngineDriver_WatchdogIdleCountEndsAtEachForwardPass(t *testing.T) {
	fifo, err := enginetest.NewFIFO(enginetest.FIFOConfig{MaxRunning: 1, TokenBudget: 8, StepBaseUs: 10, StepPerTokenUs: 0})
	if err != nil {
		t.Fatal(err)
	}
	d := NewEngineDriver(&blockedPoller{FIFO: fifo}, EngineDriverConfig{Horizon: 1 << 40, StallSteps: 50})
	d.InjectArrival(&Request{ID: "a", InputTokens: tokens(240), OutputTokens: tokens(2)})
	runIdle(d, 100_000)
	if err := d.StallErr(); err != nil {
		t.Fatalf("a long prefill behind a full batch queue: StallErr = %v", err)
	}
	if d.Metrics.CompletedRequests != 1 {
		t.Errorf("completed %d requests, want 1", d.Metrics.CompletedRequests)
	}
}
