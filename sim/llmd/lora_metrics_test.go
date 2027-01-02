package llmd

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/sim/cluster"
)

// vllm/v1/metrics/loggers.py:1116@3b3ffc97 reports max_loras even when the
// CPU cache holds more adapters than can run in one batch.
func TestLoRARequestsInfoReportsGPUSlots(t *testing.T) {
	for _, tc := range []struct {
		name, settings string
		cacheSize      int
		wantLabel      string
	}{
		{"larger_cpu_cache", "max_loras: 2\nmax_cpu_loras: 16\n", 16, `max_lora="2"`},
		{"default_cpu_cache", "max_loras: 4\n", 4, `max_lora="4"`},
		{"disabled", "", 0, ""},
		{"one_server_dp", "data_parallel_size: 2\nmax_loras: 2\napi_server_count: 1\n", 0, `max_lora="2"`},
		{"multi_server_dp", "data_parallel_size: 2\nmax_loras: 2\napi_server_count: 2\n", 0, ""},
		{"disabled_dp", "data_parallel_size: 2\n", 0, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dep := testDeployment(1)
			dep.NewEngine = compatEngineFactoryStating(false, pdTicks, tc.settings)
			reqs := testRequests(1, 3, 0, 0)
			cs := newCluster(dep, cluster.NewSliceRequestSource(reqs), nil)
			gw := New(Options{Model: "test-model", EPPFlags: append(DefaultEPPFlags(), "--config-text="+loadOnlyConfig)})
			cs.SetGateway(gw)
			if err := cs.Run(); err != nil {
				t.Fatal(err)
			}
			inst := gw.host.Instances()[0]
			if got := inst.AdapterCapacity(); got != tc.cacheSize {
				t.Fatalf("CPU adapter capacity = %d, want %d", got, tc.cacheSize)
			}
			metrics := string(gw.rt.server.metricsText(inst))
			_, series, found := strings.Cut(metrics, "vllm:lora_requests_info{")
			if tc.wantLabel == "" {
				if found {
					t.Fatal("unexpected vllm:lora_requests_info")
				}
				return
			}
			if !found {
				t.Fatal("missing vllm:lora_requests_info")
			}
			labels, _, _ := strings.Cut(series, "}")
			if !strings.Contains(labels, tc.wantLabel) {
				t.Errorf("LoRA labels = %s, want %s", labels, tc.wantLabel)
			}
		})
	}
}
