package cmd

// The Result's per-request rows (DEV-9, #2071): one row per generated request, with its fate,
// the times the run measured for it, and the token record the engine emitted. They replaced the
// requests array of the --metrics-path file and the []SimResult of --results-path, both removed;
// the accuracy harness reads the rows from the Result.

import (
	"sort"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"

	sim "github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
)

// requestRows builds one row per created request, in creation order, from the fate ledger
// (fate and drop reason), the facts recorded at creation (arrival, prompt, tags) and the
// engine's per-request record (latencies, tokens, cache hits, instance).
//
// A latency is stated only where the request produced it (the contract's rule): the time to
// first token and the request latency for a completed request that emitted a token, and the
// time per output token for one that emitted two or more. A request that did not complete
// states none, since the run does not keep the token count of an unfinished request.
func requestRows(cs *cluster.ClusterSimulator, m *sim.Metrics) []result.RequestRow {
	facts := cs.RequestFacts()
	byID := make(map[string]sim.RequestMetrics, len(m.Requests))
	for _, rm := range m.RequestRows() {
		byID[rm.ID] = rm
	}
	recs := cs.Fates().Records()
	rows := make([]result.RequestRow, 0, len(recs))
	ends := make([]int64, 0, len(recs))
	for _, rec := range recs {
		f := facts[rec.ID]
		row := result.RequestRow{
			ID: rec.ID, Fate: result.Fate(rec.Fate), ArrivalUs: f.ArrivalUs, PromptTokens: f.PromptTokens,
			Model: f.Model, Adapter: f.Adapter, SLOClass: f.SLOClass, TenantID: f.TenantID,
			SessionID: f.SessionID, RoundIndex: f.RoundIndex, Phase: result.Phase(f.Phase),
		}
		if rec.Fate != sim.FateNotStarted {
			endedUs := rec.At
			row.EndedUs = &endedUs
		}
		if rec.Fate == sim.FateDropped {
			row.DropReason = result.DropReason(rec.Reason)
		}
		if a := f.Agentic; a != nil {
			row.Agentic = &result.AgenticTag{Lane: a.Lane, Tree: a.Tree, TraceID: a.TraceID, Stream: a.Stream,
				Kind: result.AgenticKind(a.Kind), StreamInstance: a.StreamInstance, Turn: a.Turn, Outcome: a.Outcome}
		}
		// The times of the preemptions the engine made of this request, whether or not it
		// went on to complete: the run keeps them apart from the per-request metrics.
		row.Preemptions = len(m.RequestPreemptions[rec.ID])
		row.PreemptedAtUs = m.RequestPreemptions[rec.ID]
		if rm, ok := byID[rec.ID]; ok {
			row.Instance = rm.HandledBy
			row.CachedLocalTokens, row.CachedExternalTokens = int(rm.CacheHits.Device), int(rm.CacheHits.External())
			if d, ok := m.RequestSchedulingDelays[rec.ID]; ok {
				row.SchedulingDelayUs = &d
				if row.CachedLocalTokens != 0 || row.CachedExternalTokens != 0 {
					hits := rm.CacheHits
					row.CachedTokensBySource = &hits
				}
				// The prompt tokens the engine computed itself at first scheduling: the prompt
				// less what the device cache and the external tier supplied (#1973).
				row.ComputedTokens = max(f.PromptTokens-row.CachedLocalTokens-row.CachedExternalTokens, 0)
			}
			if rm.GatewayQueueDelay > 0 {
				us := int64(float64(rm.GatewayQueueDelay*1e3) + 0.5)
				row.GatewayQueueDelayUs = &us
			}
			if rec.Fate == sim.FateCompleted {
				fillCompleted(&row, rm, m)
			} else {
				fillUnfinished(&row, rm, m)
			}
		}
		rows = append(rows, row)
		ends = append(ends, rec.At)
	}
	numberCompletions(rows, ends)
	return rows
}

// numberCompletions gives each completed row its 1-based place in the run's completion order:
// by the clock the fate was written at, ties by the engine's own completion order, then by
// creation order. The numbers are 1..completed, each used once, as the contract requires.
func numberCompletions(rows []result.RequestRow, ends []int64) {
	var idx []int
	for i := range rows {
		if rows[i].Fate == result.FateCompleted {
			idx = append(idx, i)
		}
	}
	sort.SliceStable(idx, func(a, b int) bool {
		x, y := idx[a], idx[b]
		if ends[x] != ends[y] {
			return ends[x] < ends[y]
		}
		if rows[x].CompletionIndex != rows[y].CompletionIndex {
			return rows[x].CompletionIndex < rows[y].CompletionIndex
		}
		return x < y
	})
	for rank, i := range idx {
		rows[i].CompletionIndex = rank + 1
	}
}

// fillUnfinished states what a request that did not complete produced before it was cut off,
// whether by its client deadline or by the horizon: the output tokens the engine emitted for it,
// and its time to first token when it got that far. It states no E2E, and no TPOT, since those
// are samples only of a completed request (the contract's rule). A request that emitted nothing
// states nothing, as before.
func fillUnfinished(row *result.RequestRow, rm sim.RequestMetrics, m *sim.Metrics) {
	n := rm.EmittedOutputTokens()
	if n < 1 {
		return
	}
	row.OutputTokens = n
	if t, ok := m.RequestTTFTs[rm.ID]; ok {
		ttft := int64(t)
		row.TTFTUs = &ttft
	}
}

// fillCompleted states a completed request's token record, latencies and completion index.
func fillCompleted(row *result.RequestRow, rm sim.RequestMetrics, m *sim.Metrics) {
	row.OutputTokens = rm.OutputTokens
	row.LengthCapped = rm.LengthCapped
	row.CompletionIndex = rm.CompletionIndex
	if rm.OutputTokens < 1 {
		return
	}
	// The row states the figures the measured-window aggregate averages, through the same
	// functions (sim.RequestMetrics.ClientLatencyTicks, TimePerOutputTokenTicks), so a mean of
	// the rows equals the aggregate: E2E without the completion overhead, and the request's own
	// time per output token, not the per-step interval of the engine that served its last leg.
	ttftTicks, e2eTicks := m.RequestTTFTs[rm.ID], m.RequestE2Es[rm.ID]
	ttft, e2e := int64(ttftTicks), int64(rm.ClientLatencyTicks(e2eTicks))
	row.TTFTUs, row.E2EUs = &ttft, &e2e
	if tpot, ok := rm.TimePerOutputTokenTicks(ttftTicks, e2eTicks); ok {
		row.TPOTUs = &tpot
	}
}
