package cluster

import (
	"fmt"
	"slices"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/trace"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/internal/testutil"
	"github.com/inference-sim/inference-sim/sim/workload"
)

// phasedRequests returns n warm-up requests of the same prompt followed by m measured requests
// of that prompt, all recorded at arrival 0 (inference-sim#1926).
func phasedRequests(n, m, prompt, out int) []*sim.Request {
	mk := func(id string, phase sim.Phase) *sim.Request {
		r := &sim.Request{ID: id, InputTokens: make([]sim.TokenID, prompt), OutputTokens: make([]sim.TokenID, out),
			State: sim.StateQueued, Phase: phase}
		for j := range r.InputTokens {
			r.InputTokens[j] = sim.TokenID(j + 1) // the same prompt, so the warm-up leaves it cached
		}
		return r
	}
	var reqs []*sim.Request
	for i := 0; i < n; i++ {
		reqs = append(reqs, mk(fmt.Sprintf("warm_%d", i), sim.PhaseWarmup))
	}
	for i := 0; i < m; i++ {
		reqs = append(reqs, mk(fmt.Sprintf("meas_%d", i), "measured"))
	}
	return reqs
}

func phasedCluster(t *testing.T, reqs []*sim.Request, phases []trace.Phase, horizon int64) *ClusterSimulator {
	t.Helper()
	cfg := newTestDeploymentConfig(1)
	if horizon > 0 {
		cfg.Horizon = horizon
		editEngine(&cfg, func(c *simConfig) { c.Horizon = horizon })
	}
	return phasedClusterWithConfig(t, reqs, phases, cfg)
}

func phasedClusterWithConfig(t *testing.T, reqs []*sim.Request, phases []trace.Phase, cfg DeploymentConfig) *ClusterSimulator {
	t.Helper()
	gate, initial, err := workload.NewPhaseGate(phases, reqs)
	if err != nil {
		t.Fatal(err)
	}
	cs := newTestCluster(cfg, NewSliceRequestSource(initial), nil)
	cs.SetGate(gate)
	mustRun(t, cs)
	return cs
}

// A phase starts after the one before it drains, and the engine's prefix cache carries across:
// the measured requests arrive after the last warm-up request ended, complete, and hit the prefix
// the warm-up left, which sent together at the start they could not.
func TestPhaseGate_MeasuredPhaseStartsAfterWarmupDrainsWithCacheCarried(t *testing.T) {
	phases := []trace.Phase{{Name: "warmup"}, {Name: "measured", OffsetUs: 1000}}
	cs := phasedCluster(t, phasedRequests(2, 2, 256, 8), phases, 0)
	tally := cs.Fates().Tally()
	if tally.ByFate[sim.FateCompleted] != 4 || tally.Created != 4 {
		t.Fatalf("tally = %+v, want 4 created and completed", tally)
	}
	m := cs.AggregatedMetrics()
	var lastWarmEnd int64
	for _, id := range []string{"warm_0", "warm_1"} {
		end, ok := m.ClientCompletionTime(id)
		if !ok {
			t.Fatalf("%s has no client completion", id)
		}
		lastWarmEnd = max(lastWarmEnd, end)
	}
	for _, id := range []string{"meas_0", "meas_1"} {
		f := cs.RequestFacts()[id]
		if f.ArrivalUs != lastWarmEnd+1000 {
			t.Errorf("%s arrives at %d, want the warm-up's drain %d plus the phase offset 1000", id, f.ArrivalUs, lastWarmEnd)
		}
	}
	hits := 0
	for _, rm := range m.RequestRows() {
		if rm.ID[:4] == "meas" {
			hits += int(rm.CacheHits.Device)
		}
	}
	if hits == 0 {
		t.Errorf("the measured requests hit no cached token: the warm-up's prefix did not carry across the phases")
	}
}

// Each worker sends again as soon as its response stream ends (#3169). A peak count
// alone would also pass if every worker waited through the server's completion overhead.
func TestPhaseGate_ConcurrencyLimitsTheRequestsInFlight(t *testing.T) {
	for _, tc := range []struct {
		name string
		cfg  func() DeploymentConfig
	}{
		{"colocated", func() DeploymentConfig { return newTestDeploymentConfig(1) }},
		{"pd", func() DeploymentConfig { return newTestDisaggDeploymentConfig(2, 1, 1) }},
	} {
		for _, limit := range []int{1, 2, 3} {
			t.Run(fmt.Sprintf("%s/c=%d", tc.name, limit), func(t *testing.T) {
				phases := []trace.Phase{{Name: "warmup"}, {Name: "measured", Concurrency: limit}}
				reqs := phasedRequests(1, 3*limit, 128, 16)
				// The second measured request can finish before the first.
				reqs[2].OutputTokens = reqs[2].OutputTokens[:8]
				cs := phasedClusterWithConfig(t, reqs, phases, tc.cfg())
				m := cs.AggregatedMetrics()
				start, ok := m.ClientCompletionTime("warm_0")
				if !ok {
					t.Fatal("warm-up did not complete")
				}
				var arrivals, ends []int64
				for _, req := range reqs[1:] {
					end, ok := m.ClientCompletionTime(req.ID)
					if !ok {
						t.Fatalf("%s did not complete", req.ID)
					}
					fate, ok := cs.Fates().Fate(req.ID)
					if !ok || fate.Fate != sim.FateCompleted || fate.At != end+testutil.DefaultFakePostDecodeOverheadTicks {
						t.Errorf("%s fate %v must include completion overhead after client end %d", req.ID, fate, end)
					}
					arrivals = append(arrivals, cs.RequestFacts()[req.ID].ArrivalUs)
					ends = append(ends, end)
				}
				// Once all slots are filled, the nth stream ending must coincide
				// with the nth replacement, including ties.
				slices.Sort(arrivals)
				slices.Sort(ends)
				want := append(slices.Repeat([]int64{start}, limit), ends[:len(ends)-limit]...)
				if !slices.Equal(arrivals, want) {
					t.Errorf("arrivals %v, want %v as client slots open", arrivals, want)
				}
			})
		}
	}
}

// A run cut short before a phase starts leaves its requests not started, each with a row.
func TestPhaseGate_UnsentRequestsEndNotStarted(t *testing.T) {
	phases := []trace.Phase{{Name: "warmup"}, {Name: "measured"}}
	cs := phasedCluster(t, phasedRequests(1, 3, 256, 5000), phases, 20_000)
	tally := cs.Fates().Tally()
	if tally.PlannedNotIssued != 3 || tally.Created != 1 || tally.Total() != 1 {
		t.Fatalf("tally = %+v, want the 3 unsent measured requests planned and not issued, 1 generated", tally)
	}
	if f := cs.RequestFacts()["meas_0"]; f.Phase != "measured" || f.PromptTokens != 256 {
		t.Errorf("unsent request facts = %+v, want phase measured and 256 prompt tokens", f)
	}
}
