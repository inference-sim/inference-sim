package llmd

import (
	"testing"

	"github.com/inference-sim/inference-sim/sim/cluster"
)

// With one adapter slot per worker, requests for A should stay with A while
// requests for B go elsewhere. After A drains, its cached weights alone
// should no longer give that worker a higher score.
func TestLoRAAffinity_FollowsAdapterActivity(t *testing.T) {
	t.Run("single", func(t *testing.T) { checkLoRAAffinity(t, "") })
	t.Run("internal_dp", func(t *testing.T) { checkLoRAAffinity(t, "data_parallel_size: 2\n") })
}

func checkLoRAAffinity(t *testing.T, extra string) {
	t.Helper()
	dep := testDeployment(2)
	dep.NewEngine = compatEngineFactoryStating(false, pdTicks, "max_loras: 1\n"+extra)
	reqs := testRequests(8, 5, 0, 0)
	// A base request takes the first pick. The second worker runs A.
	// At the first 50 ms scrape both requests are still generating.
	reqs[1].Adapter = "a"
	for i, adapter := range []string{"a", "a", "b", "b"} {
		reqs[i+2].Adapter = adapter
		reqs[i+2].ArrivalTime = 60_000
	}
	for _, r := range reqs[6:] {
		r.Adapter = "a"
		r.ArrivalTime = 500_000
	}

	cs := newCluster(dep, cluster.NewSliceRequestSource(reqs), nil)
	cs.SetGateway(New(Options{Model: "test-model", EPPFlags: append(DefaultEPPFlags(), "--config-text="+loraAffinityConfig)}))
	if err := cs.Run(); err != nil {
		t.Fatal(err)
	}
	m := cs.AggregatedMetrics()
	if got := m.CompletedRequests; got != len(reqs) {
		t.Fatalf("completed %d of %d requests", got, len(reqs))
	}
	if m.RequestCompletionTimes[reqs[1].ID] <= float64(reqs[2].ArrivalTime) {
		t.Fatal("A finished before the second wave arrived")
	}
	for _, r := range reqs[:6] {
		if m.RequestCompletionTimes[r.ID] >= float64(reqs[6].ArrivalTime) {
			t.Fatalf("%s was still running when the final pair arrived", r.ID)
		}
	}
	free, active := reqs[0].AssignedInstance, reqs[1].AssignedInstance
	if free == active {
		t.Fatalf("expected the initial tie to split, both requests went to %s", active)
	}
	// Two requests per adapter distinguish a preference from a rotating tie.
	for i, want := range []string{active, active, free, free} {
		r := reqs[i+2]
		if r.AssignedInstance != want {
			t.Errorf("%s for %s went to %s, want %s", r.ID, r.Adapter, r.AssignedInstance, want)
		}
	}
	if reqs[6].AssignedInstance == reqs[7].AssignedInstance {
		t.Errorf("both requests after drain went to %s, want a tie", reqs[6].AssignedInstance)
	}
}
