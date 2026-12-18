package cmd

// The workload side of blis estimate's reduced form beyond a plain closed loop (SIM-28): an open loop
// (a rate the workload states, or a trace's recorded arrival times) and a replay whose sessions send
// their rounds back to back. Each is reduced to the statistics the form needs, read from the same
// source run and replay build their requests from; nothing here draws a random number.

import (
	"math"
	"os"
	"slices"

	sim "github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/estimate"
	"github.com/inference-sim/inference-sim/sim/workload"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

// openArrivals is an open loop's arrival side: the rate over the measured requests, the squared
// coefficient of variation of the gaps between arrivals, and the span from the first to the last.
type openArrivals struct {
	rate, scv, span float64
}

// recordedArrivals reduces a trace's recorded arrival times to an open loop's rate and spread. It
// returns nil and no reason when every record arrives at one instant (a static batch), and a reason
// when the times cannot be read as an open loop.
func recordedArrivals(tr *workload.TraceV2) (*openArrivals, estimateCause) {
	n := len(tr.Records)
	if n == 0 {
		return nil, refusedCause("a trace with no record")
	}
	ts := make([]int64, n)
	for i, r := range tr.Records {
		ts[i] = r.ArrivalTimeUs
	}
	slices.Sort(ts)
	span := float64(ts[n-1]-ts[0]) / 1e6
	if span <= 0 {
		return nil, estimateCause{}
	}
	mean := span / float64(n-1)
	var ss float64
	for i := 1; i < n; i++ {
		g := float64(ts[i]-ts[i-1]) / 1e6
		ss += (g - mean) * (g - mean)
	}
	scv := 1.0
	if n > 2 {
		scv = ss / float64(n-2) / (mean * mean)
	}
	return &openArrivals{rate: float64(n-1) / span, scv: math.Min(scv, 25), span: span}, estimateCause{}
}

// sessionsAsClosedLoop reads a closed-loop replay with no session pool as a closed loop: each session
// sends its next round when the last completes, so when no round waits after the one before (its
// recorded gap is zero and it states no think time) and the rounds carry absolute prompts, the
// sessions are a closed loop of as many clients, each request its own. Sessions that start at
// different times are a loop that ramps up: it returns the clients, the mean start after the first
// session's, or why the replay is not such a loop.
func sessionsAsClosedLoop(tr *workload.TraceV2) (int, float64, estimateCause) {
	if tr.Header.SessionContextGrowth == "accumulate" {
		return 0, 0, causeOf(gapSessionReplay, "sessions whose rounds accumulate their context")
	}
	first := map[string]int64{}
	earliest := int64(math.MaxInt64)
	for _, r := range tr.Records {
		switch {
		case r.SessionID == "":
			return 0, 0, causeOf(gapSessionReplay, "records outside a session, sent at their recorded times")
		case r.ThinkTimeUs != nil && *r.ThinkTimeUs > 0:
			return 0, 0, causeOf(gapThinkTime, "sessions replayed with their own think times")
		}
		if t, ok := first[r.SessionID]; ok {
			if r.ArrivalTimeUs != t {
				return 0, 0, causeOf(gapThinkTime, "sessions replayed with their own think times")
			}
			continue
		}
		first[r.SessionID] = r.ArrivalTimeUs
		earliest = min(earliest, r.ArrivalTimeUs)
	}
	var sum float64
	for _, t := range first {
		sum += float64(t - earliest)
	}
	return len(first), sum / float64(max(len(first), 1)) / 1e6, estimateCause{}
}

// generatedOpenLoop reduces a generated workload whose clients send at a rate to an open loop: the
// aggregate rate, the arrival process's spread (Poisson 1, a gamma or Weibull law its cv squared, a
// constant 0) and the span the requests take at that rate.
func generatedOpenLoop(sp *workload.WorkloadSpec, requests int) (*openArrivals, estimateCause) {
	if sp.AggregateRate <= 0 {
		return nil, refusedCause("an open loop with no rate")
	}
	scv := -1.0
	for _, c := range sp.Clients {
		var v float64
		switch c.Arrival.Process {
		case "", "poisson":
			v = 1
		case "constant", "deterministic":
			v = 0
		case "gamma", "weibull":
			if c.Arrival.CV == nil || c.Arrival.Shape != nil || c.Arrival.Scale != nil {
				return nil, causeOf(gapArrivalProcess, "an arrival law stated by its fitted parameters")
			}
			v = *c.Arrival.CV * *c.Arrival.CV
		default:
			return nil, causeOf(gapArrivalProcess, "an arrival process the reduced form does not model: "+c.Arrival.Process)
		}
		if c.CustomSamplerFactory != nil {
			return nil, causeOf(gapArrivalProcess, "an arrival sampler built by the program")
		}
		if scv >= 0 && v != scv {
			return nil, causeOf(gapArrivalProcess, "clients with different arrival processes")
		}
		scv = v
	}
	rate := sp.AggregateRate
	return &openArrivals{rate: rate, scv: math.Max(scv, 0), span: float64(max(requests-1, 0)) / rate}, estimateCause{}
}

// openSide states an open loop's arrival side for the reduced form: the rate and spread, at most 16
// lengths of the prompt law (its quantiles, equally likely) and each length's demand on the host, as
// the pool's cost model prices it for the run's driver.
func (d deployFacts) openSide(w *reducedWorkload, hf sim.HostFacts) (estimate.Open, error) {
	o := w.open
	op := estimate.Open{Rate: o.rate, ArrivalSCV: o.scv, Span: o.span, MaxRunning: float64(w.maxRunning)}
	queued := hf.Plan.Host.Admission.Enabled() && !w.remotePrompt
	if g := w.agentic; g != nil { // each bucket's new tokens, its cached prefix, its whole prompt for the host
		for _, b := range g.buckets {
			h, err := hf.Environment.HostDemand(hf.Plan, int(math.Round(b.prompt)))
			if err != nil {
				return op, err
			}
			part := estimate.HostPart{Delay: h.Delay.Seconds()}
			if w.remotePrompt { // a decode node receives its request past the API server's admission
				part.Delay = 0
			}
			if queued {
				part.Service = h.Service.Seconds()
			}
			if w.remotePrompt { // a decode node holds the whole prompt its peer computed
				op.Prompts, op.Cached = append(op.Prompts, 1), append(op.Cached, math.Max(b.prompt-1, 0))
			} else {
				op.Prompts = append(op.Prompts, math.Max(b.prompt-b.cached, 1))
				op.Cached = append(op.Cached, b.cached)
			}
			op.Host = append(op.Host, part)
		}
		return op, nil
	}
	q := w.promptQ
	if len(q) == 0 {
		q = []int{int(math.Round(w.promptMean))}
	}
	stride := max(len(q)/16, 1)
	for i := stride / 2; i < len(q); i += stride {
		L := max(q[i], 1)
		h, err := hf.Environment.HostDemand(hf.Plan, L)
		if err != nil {
			return op, err
		}
		part := estimate.HostPart{Delay: h.Delay.Seconds()}
		if w.remotePrompt { // a decode node receives its request past the API server's admission
			part.Delay = 0
		}
		if queued {
			part.Service = h.Service.Seconds()
		}
		if w.remotePrompt { // a decode node holds the whole prompt its peer computed
			op.Prompts, op.Cached = append(op.Prompts, 1), append(op.Cached, float64(L-1))
		} else {
			op.Prompts = append(op.Prompts, float64(L))
		}
		op.Host = append(op.Host, part)
	}
	return op, nil
}

// deadlineRisk names why the answer may be wrong because a trace's recorded deadlines would cut
// requests short, which the reduced form does not model: a slow request's time in the system (its
// 99th-percentile first token and its decode) nears the shortest deadline.
func (a *reducedAnswer) deadlineRisk() estimateCause {
	if a.w.deadline <= 0 {
		return estimateCause{}
	}
	st := a.res.State
	if e2e := a.res.TTFTP99 + st.Decodes*st.Step + a.load.CompletionHost; e2e > 0.9*a.w.deadline {
		return causeOf(gapDeadline, "requests that approach their recorded deadlines")
	}
	return estimateCause{}
}

// recordedClosedLoop reads a trace a closed loop recorded: every session's rounds start together, and
// each later round was sent when the round before completed (its arrival is the recorded last chunk of
// the one before, to the microsecond). Replayed at those times by the same engine, the rounds
// complete as they did, so the trace is that loop: it returns the sessions, the loop's clients, or 0
// when the trace is not such a loop.
func recordedClosedLoop(tr *workload.TraceV2) int {
	type round struct {
		idx        int
		arr, ended int64
	}
	sessions := map[string][]round{}
	for _, r := range tr.Records {
		if r.SessionID == "" || r.LastChunkTimeUs <= 0 {
			return 0
		}
		sessions[r.SessionID] = append(sessions[r.SessionID], round{r.RoundIndex, r.ArrivalTimeUs, r.LastChunkTimeUs})
	}
	if len(sessions) < 2 && len(tr.Records) < 2 {
		return 0
	}
	start, first := int64(0), true
	for _, rs := range sessions {
		slices.SortFunc(rs, func(a, b round) int { return a.idx - b.idx })
		for k, r := range rs {
			switch {
			case r.idx != k:
				return 0
			case k == 0 && first:
				start, first = r.arr, false
			case k == 0 && r.arr != start:
				return 0
			case k > 0 && r.arr != rs[k-1].ended:
				return 0
			}
		}
	}
	return len(sessions)
}

// fromResultReplays says whether --from-result names a Result whose frame's generator is a replay
// (a trace or an agentic corpus), so that estimate starts it as replay does; false with no
// --from-result, or one that cannot be read (the start-up refuses it with its cause).
func fromResultReplays() bool {
	if fromResultPath == "" {
		return false
	}
	raw, err := os.ReadFile(fromResultPath)
	if err != nil {
		return false
	}
	var doc result.Result
	if result.Unmarshal(raw, &doc) != nil {
		return false
	}
	return replaysATrace(&doc)
}
