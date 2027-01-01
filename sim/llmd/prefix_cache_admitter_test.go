package llmd

import (
	"fmt"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
)

// One outstanding request activates admission. A single leaked reservation
// therefore changes the next cold probe even after the engine drains.
func runPrefixAdmission(t *testing.T, reqs []*sim.Request, producer string, delay int64) preciseRun {
	t.Helper()
	plugins := fmt.Sprintf(`- type: inflight-load-producer
  parameters: {prefixMatchInfoProducerName: %[1]s}
- type: concurrency-detector
  parameters: {concurrencyMode: requests, maxConcurrency: 4}
- type: prefix-cache-aware-admitter
  parameters:
    prefixMatchInfoProducerName: %[1]s
    saturationDetectorRef: concurrency-detector
    shedThreshold: 0.25
    minHitRatio: 0.6
`, producer)
	var config string
	if producer == "approx-prefix-cache-producer" {
		config = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: approx-prefix-cache-producer
  parameters: {autoTune: false, blockSizeTokens: 64}
` + plugins + `- type: single-profile-handler
- type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: max-score-picker
`
	} else {
		config = preciseConfig(plugins)
	}
	config += `flowControl:
  saturationDetector: {pluginRef: concurrency-detector}
`
	for _, r := range reqs {
		r.SLOClass = "sheddable"
	}
	return runPrecise(t, testDeployment(1), reqs, config, Options{
		EPPFlags:       []string{"--pool-name=vllm", "--allow-experimental-plugins", "--config-text=" + config},
		Manifests:      []byte(poolManifests),
		PodLabels:      func(cluster.InstanceID, cluster.PoolRole) map[string]string { return map[string]string{"app": "vllm"} },
		KVEventDelayUs: delay,
	})
}

func TestPrefixCacheAdmissionRejectionIsolation(t *testing.T) {
	// A is in flight. B is rejected twice with the same tokens. If the
	// first rejection wrote B into the optimistic index, its retry gets in.
	reqs := testRequests(4, 19, 100, 512)
	reqs[1].InputTokens[0]++
	reqs[2].InputTokens = append([]sim.TokenID(nil), reqs[1].InputTokens...)
	reqs[3].InputTokens[0] += 2 // unrelated cold probe after A completes
	reqs[3].ArrivalTime = 1_000_000
	run := runPrefixAdmission(t, reqs, "approx-prefix-cache-producer", 0)
	for _, r := range reqs[1:3] {
		got, _ := run.cs.Fates().Fate(r.ID)
		if got != (sim.FateRecord{Fate: sim.FateDropped, Reason: sim.DropAdmission, At: r.ArrivalTime}) || r.AssignedInstance != "" {
			t.Errorf("%s should end at the gateway: fate=%+v instance=%q", r.ID, got, r.AssignedInstance)
		}
	}
	if len(run.gw.flights) != 0 || run.gw.pending != 0 {
		t.Errorf("gateway retained %d flights and %d pending requests", len(run.gw.flights), run.gw.pending)
	}
	first, _ := run.cs.Fates().Fate(reqs[0].ID)
	probe, _ := run.cs.Fates().Fate(reqs[3].ID)
	if first.Fate != sim.FateCompleted || first.At >= reqs[3].ArrivalTime || probe.Fate != sim.FateCompleted {
		t.Errorf("cold probe after drain: first=%+v probe=%+v", first, probe)
	}
}

// The two runs differ only in delivery of the engine's KV event to EPP.
// The second request must see the event only in the undelayed run.
func TestPrefixCacheAdmissionKVEventVisibility(t *testing.T) {
	probe := func(delay int64) sim.FateRecord {
		reqs := testRequests(2, 19, 20_000, 512)
		run := runPrefixAdmission(t, reqs, "precise-prefix-cache-producer", delay)
		first, _ := run.cs.Fates().Fate(reqs[0].ID)
		if first.Fate != sim.FateCompleted || first.At <= reqs[1].ArrivalTime {
			t.Fatalf("probe must overlap the first request: %+v", first)
		}
		got, _ := run.cs.Fates().Fate(reqs[1].ID)
		return got
	}
	if now, late := probe(0), probe(50_000); now.Fate != sim.FateCompleted || late.Reason != sim.DropAdmission {
		t.Errorf("same engine prefix with prompt vs delayed KV delivery: %+v vs %+v", now, late)
	}
}
