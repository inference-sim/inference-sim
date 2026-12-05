package sim

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// SummarizeSchedule runs twin, an engine priced at a fixed step time (engine.StubTwin), under the
// closed loop l and reports how it schedules it. The engine is driven by the same EngineDriver a run
// uses, so its pipeline queue, the order of a response and the next request, and every admission
// rule are the run's own; the loop has no host delay and no think time, which keeps every client at
// the engine (see engine.ScheduleSummary).
func SummarizeSchedule(twin engine.Engine, l engine.ClosedLoad) (engine.ScheduleSummary, error) {
	if err := l.Validate(); err != nil {
		return engine.ScheduleSummary{}, err
	}
	d := NewEngineDriver(twin, EngineDriverConfig{Horizon: 1 << 60})
	sent := 0
	next := func(at int64) *Request {
		i := sent
		sent++
		in := make([]TokenID, l.PromptTokens[i%len(l.PromptTokens)])
		base := TokenID(i%1000+1) * 1_000_003
		for j := range in {
			in[j] = base + TokenID(j)
		}
		out := make([]TokenID, l.OutputTokens[i%len(l.OutputTokens)])
		for j := range out {
			out[j] = TokenID(j + 1)
		}
		return &Request{ID: fmt.Sprintf("summary-%d", i), InputTokens: in, OutputTokens: out, ArrivalTime: at}
	}
	d.OnRequestDone = func(_ *Request, at int64) []*Request {
		if sent >= l.Requests {
			return nil
		}
		return []*Request{next(at)}
	}
	for c := 0; c < l.Clients; c++ {
		d.InjectArrival(next(0))
	}

	var sum engine.ScheduleSummary
	var running, waiting float64
	var c0, c1 int
	var p0, p1 int64
	started := false
	lastStep := 0
	for d.HasPendingEvents() {
		d.ProcessNextEvent()
		if err := d.StallErr(); err != nil {
			return engine.ScheduleSummary{}, err
		}
		if r := d.Refusal(); r != nil {
			return engine.ScheduleSummary{}, fmt.Errorf("the engine refused the summary load: %v", r)
		}
		// The window opens when the first generation has completed and closes when the last request
		// is sent, after which clients leave the engine one by one.
		inWindow := d.Metrics.CompletedRequests >= l.Clients && sent < l.Requests
		if inWindow {
			if !started {
				started, c0, p0 = true, d.Metrics.CompletedRequests, d.Metrics.PreemptionCount
			}
			c1, p1 = d.Metrics.CompletedRequests, d.Metrics.PreemptionCount
		}
		if d.stepIdx != lastStep {
			lastStep = d.stepIdx
			if inWindow {
				s := twin.Snapshot()
				running += float64(s.Running)
				waiting += float64(s.Waiting)
				sum.Steps++
			}
		}
	}
	sum.Completed = c1 - c0
	if !started || sum.Steps == 0 || sum.Completed <= 0 {
		return engine.ScheduleSummary{}, fmt.Errorf("the summary load of %d requests for %d clients leaves no window: send more requests", l.Requests, l.Clients)
	}
	sum.PreemptionsPer = float64(p1-p0) / float64(sum.Completed)
	sum.Running, sum.Waiting = running/float64(sum.Steps), waiting/float64(sum.Steps)
	return sum, nil
}
