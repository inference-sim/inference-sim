package sim

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm/dprankview"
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

// dummyForeverGroup is the leader's engine of an external DP group whose every lockstep step runs
// only dummy batches and which asks to be stepped again a step later: the #2922 hang's shape at the
// leader (inference-sim#2927). Everything else is rank 0's view of a real group.
type dummyForeverGroup struct {
	engine.Engine
	ranks, steps int
}

func (g *dummyForeverGroup) StepDue(engine.Time) bool  { return true }
func (g *dummyForeverGroup) LockstepSteps() (int, int) { return g.steps, g.steps }
func (g *dummyForeverGroup) LastActive() []bool        { return make([]bool, g.ranks) }
func (g *dummyForeverGroup) Schedule(engine.Time) (engine.Batch, error) {
	g.steps++
	return engine.Batch{}, nil
}
func (g *dummyForeverGroup) NextWake(now engine.Time) (engine.Time, bool) { return now + 100, true }

// pumpGroup runs the group's drivers in event order until their events run out, a watchdog fires
// or maxEvents have run.
func pumpGroup(drivers []*EngineDriver, maxEvents int) {
	for range maxEvents {
		best := -1
		var bt int64
		for i, d := range drivers {
			if d.StallErr() != nil {
				return
			}
			if !d.HasPendingEvents() {
				continue
			}
			if t := d.PeekNextEventTime(); best == -1 || t < bt {
				best, bt = i, t
			}
		}
		if best == -1 {
			return
		}
		drivers[best].ProcessNextEvent()
	}
}

// The group's leader counts its dummy-only lockstep steps toward the idle watchdog (SIM-7,
// inference-sim#2927): a group that dummy-steps for ever, as in inference-sim#2922, fails the run at
// the limit. Before, the leader counted only the ranks that ran tokens, so it never fired.
func TestEngineDriver_WatchdogFailsAGroupThatOnlyDummySteps(t *testing.T) {
	const dp = 2
	g := externalDPGroupEngine(t, dp)
	views := dprankview.NewEndpointViews(g)
	leader := &dummyForeverGroup{Engine: views[0], ranks: dp}
	drivers := []*EngineDriver{
		NewEngineDriver(leader, EngineDriverConfig{Horizon: 1 << 60, StallSteps: 50}),
		NewEngineDriver(views[1], EngineDriverConfig{Horizon: 1 << 60, StallSteps: 50}),
	}
	for k := range drivers {
		drivers[k].JoinGroup(drivers[0], k)
	}
	drivers[1].InjectArrival(&Request{ID: "a", InputTokens: tokens(10), OutputTokens: tokens(2)})
	pumpGroup(drivers, 100_000)
	if err := drivers[0].StallErr(); !errors.Is(err, ErrNoProgress) {
		t.Fatalf("a group that only dummy-steps: the leader's StallErr = %v after %d steps, want ErrNoProgress", err, leader.steps)
	}
}

// A real group's run holds dummy-only steps where each wave winds down; each real step, on any
// rank, ends the leader's run of them. Rank 0 serves nothing here, so only the other ranks' steps can
// end it. At most 10 dummy-only steps come in a row and about 60 in all: under a limit of 16 every
// request completes and no watchdog fires.
func TestEngineDriver_WatchdogLetsAGroupDummyStepBetweenRealSteps(t *testing.T) {
	const dp = 4
	g := externalDPGroupEngine(t, dp)
	views := dprankview.NewEndpointViews(g)
	drivers := make([]*EngineDriver, len(views))
	for k, v := range views {
		drivers[k] = NewEngineDriver(v, EngineDriverConfig{Horizon: 1 << 60, StallSteps: 16})
	}
	for k := range drivers {
		drivers[k].JoinGroup(drivers[0], k)
	}
	// Requests arrive in bursts far enough apart that each wave ends and the group dummy-steps.
	var reqs []*Request
	for i := range 24 {
		r := &Request{ID: fmt.Sprintf("r%d", i), InputTokens: tokens(20 + i), OutputTokens: tokens(3 + i%4),
			ArrivalTime: int64(i/4) * 50_000}
		r.MaxOutputLen = len(r.OutputTokens)
		reqs = append(reqs, r)
		drivers[1+i%(dp-1)].InjectArrivalAt(r, r.ArrivalTime)
	}
	pumpGroup(drivers, 1_000_000)
	for k, d := range drivers {
		if err := d.StallErr(); err != nil {
			t.Fatalf("driver %d: StallErr = %v", k, err)
		}
	}
	for _, r := range reqs {
		if r.State != StateCompleted {
			t.Errorf("request %s ended %q, not completed", r.ID, r.State)
		}
	}
	if _, dummy := g.LockstepSteps(); dummy <= 2*16 {
		t.Fatalf("the group ran %d dummy-only steps; the test needs well over the limit of 16 to mean anything", dummy)
	}
}

// A member rank's news is the group's: an arrival on rank 1 resets the idle count its leader keeps
// for the group, as one on rank 0 would. Rank 1 takes a request every 4 ms, 40 of the leader's
// 100 µs dummy steps, ten times, far past the limit of 50 dummy steps in all: the watchdog fires
// only 50 dummy steps after the last, naming the ten requests rank 1's driver holds. Before, rank 1's
// arrivals reset only its own driver's count, which counts nothing, and the leader fired at its 51st
// dummy step.
func TestEngineDriver_WatchdogCountsAGroupsMembersNewsForTheGroup(t *testing.T) {
	const dp = 2
	g := externalDPGroupEngine(t, dp)
	views := dprankview.NewEndpointViews(g)
	leader := &dummyForeverGroup{Engine: views[0], ranks: dp}
	drivers := []*EngineDriver{
		NewEngineDriver(leader, EngineDriverConfig{Horizon: 1 << 60, StallSteps: 50}),
		NewEngineDriver(views[1], EngineDriverConfig{Horizon: 1 << 60, StallSteps: 50}),
	}
	for k := range drivers {
		drivers[k].JoinGroup(drivers[0], k)
	}
	const last = 9 * 4000
	for i := range 10 {
		drivers[1].InjectArrivalAt(&Request{ID: fmt.Sprintf("r%d", i), InputTokens: tokens(10), OutputTokens: tokens(2)}, int64(i)*4000)
	}
	pumpGroup(drivers, 100_000)
	err := drivers[0].StallErr()
	if !errors.Is(err, ErrNoProgress) {
		t.Fatalf("the leader's StallErr = %v, want ErrNoProgress once rank 1's arrivals stop", err)
	}
	// One dummy step every 100 µs: the last arrival is at the 360th.
	if leader.steps < last/100+50 {
		t.Errorf("the watchdog fired at dummy step %d, before 50 had passed since rank 1's last arrival at step %d", leader.steps, last/100)
	}
	if !strings.Contains(err.Error(), "10 request(s) held by the group's drivers") {
		t.Errorf("the error does not count the requests rank 1 holds: %v", err)
	}
}

// refusingPoller is an idlePoller whose engine refuses every request named x...
type refusingPoller struct{ *idlePoller }

func (e *refusingPoller) Add(r engine.Request, now engine.Time) error {
	if strings.HasPrefix(r.ID, "x") {
		return errors.New("refused")
	}
	return e.idlePoller.Add(r, now)
}

// A request the engine refuses is no news: a refused Add leaves no trace in the engine
// (engine.Engine.Add), so it does not reset the idle count. The engine polls idle with one request;
// requests it refuses arrive every 200 µs, 20 polls apart, until 20 ms. The watchdog still fires 50
// polls after the first schedule, long before the refusals stop.
func TestEngineDriver_WatchdogIgnoresARefusedRequest(t *testing.T) {
	eng := &refusingPoller{idlePoller: newIdlePoller(t, 0, 0)}
	d := NewEngineDriver(eng, EngineDriverConfig{Horizon: 1 << 40, StallSteps: 50})
	d.InjectArrival(&Request{ID: "a", InputTokens: tokens(10), OutputTokens: tokens(4)})
	for i := 1; i <= 100; i++ {
		d.InjectArrivalAt(&Request{ID: fmt.Sprintf("x%d", i), InputTokens: tokens(10), OutputTokens: tokens(4)}, int64(i)*200)
	}
	runIdle(d, 100_000)
	if !errors.Is(d.StallErr(), ErrNoProgress) {
		t.Fatalf("StallErr = %v, want ErrNoProgress", d.StallErr())
	}
	if d.Clock >= 20_000 {
		t.Errorf("the watchdog fired at %d µs, after the refused requests stopped: a refusal reset its count", d.Clock)
	}
}
