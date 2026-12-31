package sim

// The *Metrics side of the engine's recorder seam (engine_seams.go): the host's report record
// written exactly as the engine used to write it.

func (m *Metrics) RecordArrival(req *Request, arrivedAt float64) {
	m.Requests[req.ID] = NewRequestMetrics(req, arrivedAt)
}

func (m *Metrics) RecordDrop(req *Request, contextOverflow bool) {
	m.DroppedUnservable++
	m.RecordUnserved(req, contextOverflow)
	delete(m.Requests, req.ID)
}

func (m *Metrics) RecordInputTokens(tokens int64) { m.TotalInputTokens += int(tokens) }

func (m *Metrics) RecordTimedOut(req *Request) {
	m.TimedOutRequests++
	m.RecordTimeout(req)
}

func (m *Metrics) RecordPreemption()       { m.PreemptionCount++ }
func (m *Metrics) PreemptionsSoFar() int64 { return m.PreemptionCount }

// RecordScheduled measures the wait until first scheduling. A request scheduled
// on arrival keeps its zero delay even if the engine later preempts it.
func (m *Metrics) RecordScheduled(req *Request, now int64, lookup PrefixLookup) {
	if _, scheduled := m.RequestSchedulingDelays[req.ID]; !scheduled {
		m.RequestSchedulingDelays[req.ID] = now - req.ArrivalTime
	}
	m.recordPrefixLookup(req, lookup)
}

func (m *Metrics) RecordFirstToken(req *Request) {
	m.RequestTTFTs[req.ID] = float64(req.FirstTokenTime)
}

func (m *Metrics) RecordQueueSnapshot(waiting, running int) {
	m.NumWaitQRequests = append(m.NumWaitQRequests, waiting)
	m.NumRunningBatchRequests = append(m.NumRunningBatchRequests, running)
}

func (m *Metrics) RecordKVUsage(used, duration int64, weight bool) {
	if used > m.PeakKVBlocksUsed {
		m.PeakKVBlocksUsed = used
	}
	if weight {
		m.KVBlocksUsed += float64(float64(used) * float64(duration))
	}
}

func (m *Metrics) RecordCompletion(c Completion) {
	req := c.Req
	m.CompletedRequests++
	if c.OutputTokens > 0 {
		m.TotalOutputTokens += c.OutputTokens
	}
	m.RequestE2Es[req.ID] = float64(c.E2E)
	// A request with fewer than two output tokens had no gap between tokens: it has no ITL, not
	// a zero one that request-averaged consumers would count as a sample (#1894).
	if c.OutputTokens >= 2 {
		m.RequestITLs[req.ID] = c.ITL
	}
	m.RequestStepCounters = append(m.RequestStepCounters, c.Steps)
	m.RequestCompletionTimes[req.ID] = float64(c.E2E + req.ArrivalTime)
	m.recordCompletionOrder(req.ID, c.Clock, c.OutputTokens, c.Overhead)
	m.AllITLs.Add(req.ITL)
	gaps := req.ClientTokenGaps()
	m.ClientGaps.Add(gaps)
	m.ClientChunkGaps.Add(req.ClientITL)
	m.StepOwners = append(m.StepOwners,
		StepOwner{CompletionUs: c.E2E + req.ArrivalTime, Steps: len(req.ITL), ClientGaps: len(gaps),
			ClientChunkGaps: len(req.ClientITL), Phase: req.Phase})
}

func (m *Metrics) RecordLengthCapped(req *Request) {
	m.LengthCappedRequests++
	// Refresh Requests: NewRequestMetrics was called at enqueue before LengthCapped was known,
	// so the per-request JSON reflects the flag.
	if rm, ok := m.Requests[req.ID]; ok {
		rm.LengthCapped = true
		m.Requests[req.ID] = rm
	}
}

func (m *Metrics) RecordKVAllocationFailure()      { m.KVAllocationFailures++ }
func (m *Metrics) RecordAdapterLoad(id string)     { m.AdapterLoadCounts[id]++ }
func (m *Metrics) RecordAdapterEviction(id string) { m.AdapterEvictionCounts[id]++ }

func (m *Metrics) RecordStillHeldAtEnd(waiting, running int) {
	m.StillQueued = waiting
	m.StillRunning = running
}
