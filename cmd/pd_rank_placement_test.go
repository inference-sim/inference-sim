package cmd

import (
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/inference-sim/inference-sim/sim/cluster"
)

// A pod an autoscaler adds to a P/D pool (#2826 H3b) sits where its rank does: its endpoint is the
// one a startup instance of that rank has, the engine built at its rank's index is placed there,
// and the pools' capacity is their layout's group count.
func TestRankEndpoint_ARunTimePodSitsAtItsRank(t *testing.T) {
	pools, restore := openPools(t, capExamplesDir, "pd-unequal-tp.yaml", 2, 1)
	defer restore()
	if got := pools.poolCapacity(); got != (cluster.PDPoolCapacity{Prefill: 4, Decode: 1}) {
		t.Fatalf("pool capacity %+v, want 4 TP4 prefill groups on two nodes and 1 TP8 decode group", got)
	}
	endpoint := pools.instanceEndpoint()
	for _, tc := range []struct {
		role    cluster.PoolRole
		rank    int
		startup cluster.InstanceID
	}{
		{cluster.PoolRolePrefill, 0, "instance_0"},
		{cluster.PoolRolePrefill, 1, "instance_1"},
		{cluster.PoolRoleDecode, 0, "instance_2"},
	} {
		if got, want := pools.rankEndpoint(tc.role, tc.rank), endpoint(tc.startup); got != want {
			t.Errorf("%v rank %d: endpoint %+v, want the startup %s's %+v", tc.role, tc.rank, got, tc.startup, want)
		}
	}
	// Prefill rank 3 is on the pool's second node, where no startup pod sits.
	id := cluster.PDRankID("autoscale-m-000001", cluster.PoolRolePrefill, 3)
	at := endpoint(id)
	if at != pools.rankEndpoint(cluster.PoolRolePrefill, 3) || at == endpoint("instance_0") || at.Node != 1 {
		t.Errorf("%s endpoint %+v, want prefill rank 3's on the pool's node 1", id, at)
	}
	eng := &recordingPlacement{}
	if err := placeInstance(eng, pools, cluster.PDRankIndex(cluster.PoolRolePrefill, 3)); err != nil || eng.at != at {
		t.Errorf("the engine built at prefill rank 3's index is placed at %+v (%v), want %+v", eng.at, err, at)
	}
}

// pdAutoscaleRun runs pd-unequal-tp.yaml (2 prefill, 1 decode) with the model autoscaler at the
// given analyzer minimum and returns each added pod's completed requests by ID.
func pdAutoscaleRun(t *testing.T, minReplicas, requests string) map[string]float64 {
	t.Helper()
	bundle := filepath.Join(t.TempDir(), "bundle.yaml")
	if err := os.WriteFile(bundle, []byte("node_pools:\n  - name: gpu-pool\n    gpu_type: h200\n    gpus_per_node: 8\n"+
		"    gpu_memory_gib: 139.80072021\n    initial_nodes: 3\n    min_nodes: 1\n    max_nodes: 3\n    cost_per_hour: 32\n"+
		"instance_lifecycle:\n  drain_policy: WAIT\n"+
		"autoscaler:\n  interval_us: 1000000\n  analyzer: {kind: threshold, signal: in_flight, target: 2, min_replicas: "+minReplicas+"}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", capExamplesDir, "--scenario", "pd-unequal-tp.yaml",
		"--num-instances", "3", "--prefill-instances", "2", "--decode-instances", "1",
		"--rate", "20", "--num-requests", requests, "--seed", "3", "--policy-config", bundle)
	if n, _ := strconv.Atoi(requests); err != nil || !completedIs(stdout, n) {
		t.Fatalf("P/D run with the autoscaler: %v\n%s", err, lastLines(stderr, 8))
	}
	instances, _ := resultDoc(t, stdout)["reports"].(map[string]any)["engine"].(map[string]any)["instances"].(map[string]any)
	served := map[string]float64{}
	for id, v := range instances {
		if _, _, ok := cluster.ParsePDRankID(cluster.InstanceID(id)); ok {
			served[id] = v.(map[string]any)["completed_requests"].(float64)
		}
	}
	return served
}

// A P/D run whose model autoscaler scales the prefill pool up runs to the end (it panicked when
// the added pod took the deployment's configuration, which is neither pool's), and the added
// pods, on the free prefill ranks, serve prefills through the router.
func TestPDAutoscaler_ScaleUpPlacesPrefillPodsOnFreeRanks(t *testing.T) {
	served := map[int]float64{}
	for id, n := range pdAutoscaleRun(t, "3", "80") {
		role, rank, _ := cluster.ParsePDRankID(cluster.InstanceID(id))
		if role != cluster.PoolRolePrefill || rank < 2 || rank > 3 {
			t.Errorf("added pod %s: %v rank %d, want a free prefill rank (2 or 3)", id, role, rank)
		}
		served[rank] += n
	}
	if served[2] == 0 || served[3] == 0 {
		t.Errorf("prefills served by the pods on prefill ranks 2 and 3: %v; want both to serve", served)
	}
}

// At min_replicas 2 the first idle tick drains startup prefill instance_0, before any scale-up.
// The pods the load then adds take its rank 0 as well as ranks 2 and 3, and a later scale-down
// cancels a Pending pod instead of swapping a drained pod for a cold one: every added pod serves
// (#2972 review).
func TestPDAutoscaler_ADrainedStartupRankIsReusedAndScaleDownCancelsPending(t *testing.T) {
	ranks := map[int]bool{}
	for id, n := range pdAutoscaleRun(t, "2", "400") {
		_, rank, _ := cluster.ParsePDRankID(cluster.InstanceID(id))
		ranks[rank] = true
		if n == 0 {
			t.Errorf("added pod %s served no request: a scale-down started it in place of a drained pod", id)
		}
	}
	if !ranks[0] {
		t.Errorf("added pods hold prefill ranks %v; want the drained instance_0's rank 0 among them", ranks)
	}
}
