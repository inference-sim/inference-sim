package sim

import (
	"fmt"
	"math"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// SummarizeSchedule runs twin, an engine priced at a fixed step time (engine.StubTwin), under the
// closed loop l and reports how it schedules it. The engine is driven by the same EngineDriver a run
// uses, so its pipeline queue, the order of a response and the next request, and every admission
// rule are the run's own; the loop has no host delay and no think time, which keeps every client at
// the engine (see engine.ScheduleSummary).
//
// l.Requests is the most requests it sends: the run stops as soon as the schedule is stationary, that
// is, when one more generation of Clients completions moves the window's mean running set by less than
// 1.5% and its preemptions per request by less than 0.04 and 7%; the summary is then over every step of
// the window so far. A load whose generations never agree runs to the last request.
func SummarizeSchedule(twin engine.Engine, l engine.ClosedLoad) (engine.ScheduleSummary, error) {
	return summarizeSchedule(twin, l, true)
}

// SummarizeEngine is the schedule summary of e under l: stated in closed form when e can prove that no
// cap of its own binds the load (engine.ClosedFormSummary), else from a run of its stub twin
// (engine.StubTwin, SummarizeSchedule). It returns an error naming why when e offers neither.
func SummarizeEngine(e engine.Engine, l engine.ClosedLoad) (engine.ScheduleSummary, error) {
	if err := l.Validate(); err != nil {
		return engine.ScheduleSummary{}, err
	}
	declined := ""
	if cf, ok := e.(engine.ClosedFormSummary); ok {
		if s, ok := cf.ClosedFormSummary(l); ok {
			return s, nil
		}
		if r, ok := e.(engine.ClosedFormRefusal); ok {
			declined = r.ClosedFormRefusal(l)
		}
	}
	s, err := summarizeRun(e, l)
	s.Declined = declined
	return s, err
}

func summarizeRun(e engine.Engine, l engine.ClosedLoad) (engine.ScheduleSummary, error) {
	if rr, ok := e.(engine.RankReducer); ok && l.Host.Zero() {
		if rank, n, err := rr.RankTwin(l); err == nil && n > 0 && l.Clients%n == 0 {
			// One rank with its share of the clients stands for the group (the implementation's argument
			// says why that is exact): its summary scaled by the ranks. A rank that cannot be summarized,
			// or a load the ranks do not divide, falls back to the whole group below.
			one := l
			one.Clients = l.Clients / n
			one.Requests = max(l.Requests/n, one.Clients)
			if s, err := SummarizeSchedule(rank, one); err == nil {
				ranks := make([]engine.RankSummary, n)
				for i := range ranks {
					ranks[i] = engine.RankSummary{Running: s.Running, Waiting: s.Waiting, PreemptionsPer: s.PreemptionsPer / float64(n)}
				}
				s.Running, s.Waiting = s.Running*float64(n), s.Waiting*float64(n)
				s.Ranks, s.Imbalance, s.Reduction = ranks, 1, "one rank x ranks"
				return s, nil
			}
		}
	}
	var twin engine.Engine
	var err error
	if l.Host.Zero() {
		st, ok := e.(engine.StubTwin)
		if !ok {
			return engine.ScheduleSummary{}, fmt.Errorf("the engine cannot summarize its schedule: it states no closed form and builds no stub twin")
		}
		twin, err = st.StubTwin()
	} else {
		pt, ok := e.(engine.PricedTwin)
		if !ok {
			return engine.ScheduleSummary{}, fmt.Errorf("the engine cannot summarize a load with host delays: it builds no priced twin")
		}
		twin, err = pt.PricedTwin()
	}
	if err != nil {
		return engine.ScheduleSummary{}, err
	}
	return SummarizeSchedule(twin, l)
}

func summarizeSchedule(twin engine.Engine, l engine.ClosedLoad, early bool) (sum engine.ScheduleSummary, err error) {
	// An engine's own fatal (SGLang cannot allocate a request slot in a recurrent-state pool that is too small)
	// is an error of the summary, not a crash of the caller.
	defer func() {
		if r := recover(); r != nil {
			sum, err = engine.ScheduleSummary{}, fmt.Errorf("the engine failed under the summary load: %v", r)
		}
	}()
	return summarizeScheduleOf(twin, l, early)
}

func summarizeScheduleOf(twin engine.Engine, l engine.ClosedLoad, early bool) (engine.ScheduleSummary, error) {
	if err := l.Validate(); err != nil {
		return engine.ScheduleSummary{}, err
	}
	d := NewEngineDriver(twin, EngineDriverConfig{Horizon: 1 << 60, Acceptance: l.Acceptance,
		OutputTokenProcessingTime: l.Host.OutputTokenUs, PostDecodeFixedOverhead: l.Host.PostDecodeUs,
		QueueingTime: queueing(l.Host.QueueingUs)})
	sent := 0
	next := func(at int64) *Request {
		i := sent
		sent++
		in := make([]TokenID, l.PromptTokens[i%len(l.PromptTokens)])
		for j := range in {
			in[j] = summaryToken(i, j)
		}
		out := make([]TokenID, l.OutputTokens[i%len(l.OutputTokens)])
		for j := range out {
			out[j] = summaryToken(i, len(in)+j)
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
	ro, isGroup := twin.(engine.RankObserver)
	var rankRun, rankWait []float64
	var rankP0, rankP1 []int
	var imbalance float64
	if isGroup {
		rankRun, rankWait = make([]float64, ro.DPRanks()), make([]float64, ro.DPRanks())
	}
	// gen.end is the completion count that closes the generation in progress; prevRun and prevPre are
	// the window's estimates at the last generation's close.
	var gen struct{ end int }
	var prevRun, prevPre float64
	var prevRank [][2]float64 // each rank's running mean and preemption share at the last generation's close
	gens := 0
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
				if isGroup {
					rankP0 = ro.RankPreemptions()
				}
			}
			c1, p1 = d.Metrics.CompletedRequests, d.Metrics.PreemptionCount
			if isGroup {
				rankP1 = ro.RankPreemptions()
			}
		}
		if started && early && inWindow && d.Metrics.CompletedRequests >= gen.end && gen.end > 0 {
			// A generation of Clients completions has closed: the estimate over the window so far is
			// compared with the estimate one generation earlier.
			cumRun := running / float64(max(sum.Steps, 1))
			cumPre := float64(p1-p0) / float64(max(c1-c0, 1))
			gens++
			stationary := gens >= 2 && math.Abs(cumRun-prevRun) <= 0.015*math.Max(cumRun, 1) &&
				math.Abs(cumPre-prevPre) <= 0.04+0.07*math.Max(cumPre, prevPre)
			// A group is stationary when each of its ranks is, by the same rule on its own figures.
			cur := make([][2]float64, len(rankRun))
			for r := range rankRun {
				cur[r] = [2]float64{rankRun[r] / float64(max(sum.Steps, 1)), float64(rankP1[r]-rankP0[r]) / float64(max(c1-c0, 1))}
				if len(prevRank) != len(cur) {
					stationary = false
					continue
				}
				stationary = stationary && math.Abs(cur[r][0]-prevRank[r][0]) <= 0.015*math.Max(cur[r][0], 1) &&
					math.Abs(cur[r][1]-prevRank[r][1]) <= 0.04+0.07*math.Max(cur[r][1], prevRank[r][1])
			}
			prevRank = cur
			prevRun, prevPre = cumRun, cumPre
			gen.end = d.Metrics.CompletedRequests + l.Clients
			if stationary {
				break
			}
		}
		if started && gen.end == 0 {
			gen.end = d.Metrics.CompletedRequests + l.Clients
		}
		if d.stepIdx != lastStep {
			lastStep = d.stepIdx
			if inWindow {
				s := twin.Snapshot()
				if isGroup {
					top, sumRun := 0, 0
					for r := range rankRun {
						rs := ro.RankSnapshot(r)
						rankRun[r] += float64(rs.Running)
						rankWait[r] += float64(rs.Waiting)
						top, sumRun = max(top, rs.Running), sumRun+rs.Running
					}
					if sumRun > 0 {
						imbalance += float64(top) * float64(len(rankRun)) / float64(sumRun)
					} else {
						imbalance++
					}
				}
				running += float64(s.Running)
				waiting += float64(s.Waiting)
				sum.Steps++
			}
		}
	}
	if n := d.Metrics.DroppedUnservable; n > 0 {
		return engine.ScheduleSummary{}, fmt.Errorf("the engine dropped %d of the summary load's requests as unservable: the load does not fit this engine", n)
	}
	sum.Completed = c1 - c0
	if !started || sum.Steps == 0 || sum.Completed <= 0 {
		return engine.ScheduleSummary{}, fmt.Errorf("the summary load of %d requests for %d clients leaves no window: send more requests", l.Requests, l.Clients)
	}
	sum.PreemptionsPer = float64(p1-p0) / float64(sum.Completed)
	sum.Running, sum.Waiting = running/float64(sum.Steps), waiting/float64(sum.Steps)
	if isGroup {
		sum.Imbalance = imbalance / float64(sum.Steps)
		for r := range rankRun {
			sum.Ranks = append(sum.Ranks, engine.RankSummary{Running: rankRun[r] / float64(sum.Steps), Waiting: rankWait[r] / float64(sum.Steps),
				PreemptionsPer: float64(rankP1[r]-rankP0[r]) / float64(sum.Completed)})
		}
	}
	return sum, nil
}

// summaryToken is token j of request i: a pseudo-random id in [3, 90], small enough for any engine's
// vocabulary, so that two prompts share no full page of tokens and the radix or prefix cache finds no
// hit among them.
func summaryToken(i, j int) TokenID {
	x := uint32(i)*2654435761 + uint32(j)*40503 + 12345
	x ^= x >> 15
	x *= 2246822519
	x ^= x >> 13
	return TokenID(3 + x%88)
}

// queueing is the host's queueing time as a function of a request: the same delay for every one, nil for none.
func queueing(us int64) func(*Request) int64 {
	if us == 0 {
		return nil
	}
	return func(*Request) int64 { return us }
}
