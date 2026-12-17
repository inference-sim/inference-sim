package cmd

import (
	"slices"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// recordingEngine passes every call to the engine it wraps and keeps each batch scheduled, and each
// result completed with the instant it completed at.
type recordingEngine struct {
	engine.Engine
	batches []engine.Batch
	at      []engine.Time
	results []engine.Result
	ends    []engine.Time
}

func (e *recordingEngine) Schedule(now engine.Time) (engine.Batch, error) {
	b, err := e.Engine.Schedule(now)
	if err == nil && !b.Empty() {
		e.batches = append(e.batches, b)
		e.at = append(e.at, now)
	}
	return b, err
}

func (e *recordingEngine) Complete(id engine.BatchID, o engine.Outcome, end engine.Time) (engine.Result, error) {
	res, err := e.Engine.Complete(id, o, end)
	if err == nil {
		e.results = append(e.results, res)
		e.ends = append(e.ends, end)
	}
	return res, err
}

// sglangDeadlineRun drives two requests through an EngineDriver over the real SGLang engine: "peer",
// which has no deadline, and, when deadline > 0, "doomed" with that deadline. Both arrive at 0 and
// share the first pass.
func sglangDeadlineRun(t *testing.T, deadline int64) (*sim.EngineDriver, *recordingEngine, map[string]*sim.Request, map[string]int, map[string]int) {
	t.Helper()
	spec, data := sglangTestSpec(t, "glm-5-h200-fp8-sglang-tp8.yaml")
	eng, err := newContractEngine(spec, data)
	if err != nil {
		t.Fatal(err)
	}
	rec := &recordingEngine{Engine: eng}
	d := sim.NewEngineDriver(rec, sim.EngineDriverConfig{Horizon: 1 << 62})
	firsts, dones := map[string]int{}, map[string]int{}
	d.OnFirstToken = func(r *sim.Request, _ int64) { firsts[r.ID]++ }
	d.OnRequestDone = func(r *sim.Request, _ int64) []*sim.Request {
		dones[r.ID]++
		return nil
	}
	reqs := map[string]*sim.Request{}
	ids := []string{"peer"}
	if deadline > 0 {
		ids = append(ids, "doomed")
	}
	for i, id := range ids {
		prompt := make([]sim.TokenID, 1000)
		for j := range prompt {
			prompt[j] = sim.TokenID(1 + i*1000 + j) // distinct prompts: no prefix is shared
		}
		r := &sim.Request{ID: id, InputTokens: prompt, OutputTokens: []sim.TokenID{5, 6, 7, 8}}
		if id == "doomed" {
			r.Deadline = deadline
		}
		reqs[id] = r
		d.InjectArrival(r)
	}
	d.Run()
	return d, rec, reqs, firsts, dones
}

// A request whose client deadline falls while its pass is in flight, after the engine scheduled it
// and before the pass completes, is retired by the engine without output (inference-sim#2253): the
// completion of that pass emits no token and no finish for it, no later pass schedules it, the host
// records no first token or completion for it, and the engine holds nothing of it afterwards. The
// request sharing its pass runs as it would alone.
func TestSGLangDeadlineBetweenScheduleAndCompleteEmitsNothing(t *testing.T) {
	alone, aloneRec, _, _, _ := sglangDeadlineRun(t, 0)
	if len(aloneRec.batches) == 0 || len(aloneRec.ends) == 0 {
		t.Fatal("the request alone ran no pass")
	}
	// The first pass of both requests prefills both prompts in one batch; it ends at aloneRec.ends[0]
	// or later. A deadline at half the lone request's first pass falls inside it.
	deadline := aloneRec.ends[0] / 2
	if deadline <= 0 {
		t.Fatalf("the first pass ends at %d us, too short to put a deadline inside it", aloneRec.ends[0])
	}

	d, rec, reqs, firsts, dones := sglangDeadlineRun(t, deadline)
	if len(rec.batches) == 0 || len(rec.ends) == 0 {
		t.Fatal("no pass ran")
	}
	first := rec.batches[0]
	scheduled := map[string]int{}
	for _, s := range first.Reqs {
		scheduled[s.ID] = s.Tokens
	}
	if scheduled["doomed"] != 1000 || scheduled["peer"] != 1000 {
		t.Fatalf("the first pass is %+v, want both 1000-token prompts", first.Reqs)
	}
	// The pass was scheduled at 0, before the deadline, and completes after it: the deadline is
	// between Schedule and Complete. Under SGLang's overlap schedule the pass after it, which decodes
	// both requests, is scheduled before the deadline too, so two passes holding the request are in
	// flight at the deadline.
	if rec.at[0] >= deadline || rec.ends[0] <= deadline {
		t.Fatalf("the first pass runs from %d to %d us, not across the deadline at %d us", rec.at[0], rec.ends[0], deadline)
	}
	secondHoldsDoomed := false
	if len(rec.batches) > 1 {
		for _, s := range rec.batches[1].Reqs {
			secondHoldsDoomed = secondHoldsDoomed || s.ID == "doomed"
		}
	}
	if !secondHoldsDoomed || rec.at[1] >= deadline {
		t.Fatalf("no second pass holding the doomed request is scheduled before the deadline at %d us: batches %+v at %v", deadline, rec.batches, rec.at)
	}

	// The engine: nothing of the doomed request after its fate.
	for i, res := range rec.results {
		if n, ok := res.Emitted["doomed"]; ok {
			t.Errorf("the pass completed at %d us emits %d token(s) for the timed-out request", rec.ends[i], n)
		}
		if slices.Contains(res.FirstTokens, "doomed") {
			t.Errorf("the pass completed at %d us reports a first token for the timed-out request", rec.ends[i])
		}
		for _, f := range res.Finished {
			if f.ID == "doomed" {
				t.Errorf("the pass completed at %d us finishes the timed-out request (%s)", rec.ends[i], f.Reason)
			}
		}
	}
	for i, b := range rec.batches {
		for _, s := range b.Reqs {
			if s.ID == "doomed" && rec.at[i] >= deadline {
				t.Errorf("batch %d, scheduled at %d us, schedules the request timed out at %d us", b.ID, rec.at[i], deadline)
			}
		}
	}
	// The first pass's completion still emits for the request beside it, so the checks above are not
	// vacuous.
	if !slices.Contains(rec.results[0].FirstTokens, "peer") {
		t.Errorf("the first pass's completion reports no first token for the request sharing it: %+v", rec.results[0])
	}

	// The host: the doomed request timed out once, with no first token and no completion.
	m := d.Metrics
	if got := reqs["doomed"].State; got != sim.StateTimedOut {
		t.Errorf("the doomed request ends %v, want timed out", got)
	}
	if firsts["doomed"] != 0 || reqs["doomed"].TTFTSet {
		t.Errorf("the host saw a first token for the timed-out request")
	}
	if _, ok := m.RequestTTFTs["doomed"]; ok {
		t.Errorf("the report holds a TTFT for the timed-out request")
	}
	if _, ok := m.RequestE2Es["doomed"]; ok {
		t.Errorf("the report holds an end-to-end latency for the timed-out request")
	}
	if dones["doomed"] != 1 || dones["peer"] != 1 || firsts["peer"] != 1 {
		t.Errorf("done callbacks %v and first tokens %v, want each request done once and one first token for the other", dones, firsts)
	}
	if m.TimedOutRequests != 1 || m.CompletedRequests != 1 {
		t.Errorf("%d timed out and %d completed, want 1 and 1", m.TimedOutRequests, m.CompletedRequests)
	}
	if got, want := m.TotalOutputTokens, alone.Metrics.TotalOutputTokens; got != want {
		t.Errorf("the run's output is %d tokens, want the other request's %d alone", got, want)
	}

	// The engine holds nothing of either request at the end, and its KV is as the other request
	// leaves it alone.
	s, sAlone := rec.Snapshot(), aloneRec.Snapshot()
	if s.Waiting != 0 || s.Running != 0 || s.InFlight != 0 {
		t.Errorf("the engine still holds requests at the end: %+v", s)
	}
	if s.KVBlocksUsed != sAlone.KVBlocksUsed {
		t.Errorf("the engine ends with %d KV blocks used, %d when the other request runs alone", s.KVBlocksUsed, sAlone.KVBlocksUsed)
	}
}
