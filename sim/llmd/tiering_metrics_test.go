package llmd

import (
	"regexp"
	"strconv"
	"strings"
	"testing"

	cengine "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"

	"github.com/inference-sim/inference-sim/sim/cluster"
)

// TestTieringSeries_ReachTheServedMetrics (#2621): an engine with a TieringOffloadingSpec fs tier
// publishes the TieringOffloadingManager's own series on its /metrics endpoint — the series the Go
// tracker computed every step but the step path discarded before this change. Over a prefix-sharing
// workload the tier is exercised, so the served scrape carries kv_offload_tiering_* families with
// non-trivial values: the chunk-query counter, a usage gauge, and a clock histogram's observation
// count. The clock counters read_time and write_time are never served (no honest value on virtual
// time).
func TestTieringSeries_ReachTheServedMetrics(t *testing.T) {
	dep := testDeployment(2)
	editEngine(&dep, func(c *cengine.SimConfig) { c.KVCacheConfig = cengine.NewKVCacheConfig(64, 16, 0, 0, 0, 0) })
	extra := "enable_scale_out: true\n" +
		"placement: {hardware: H100, tensor: 1, ranks_per_node: 8, nodes: 1}\n" +
		"kv_offload: {connector: OffloadingConnector, spec: TieringOffloadingSpec, cpu_bytes: 98304, bytes_per_block: 4096, " +
		"secondary_tiers: [{type: fs, root_dir: /mnt, device_class: nvme_gen4, enable_kv_events: true}]}\n"
	dep.NewEngine = compatEngineFactoryStating(false, pdTicks, extra)
	cs := newCluster(dep, cluster.NewSliceRequestSource(prefixGroups(16, 4, 48, 2000)), nil)
	gw := New(Options{Model: "test-model", EPPFlags: append(DefaultEPPFlags(), "--config-text="+preciseConfig(""))})
	cs.SetGateway(gw)
	if err := cs.Run(); err != nil {
		t.Fatalf("Run: %v", err)
	}

	// The union of every instance's final scrape: with two endpoints the tier activity may land on
	// either, so the families are proven present and non-trivial across the served endpoints.
	var all strings.Builder
	nonTrivial := false
	for _, inst := range gw.host.Instances() {
		text := string(gw.rt.server.metricsText(inst))
		all.WriteString(text)
		// A chunk-query counter sample above zero on any tier proves the tracker's series reached the
		// endpoint with real counts, not a registered zero.
		for _, v := range sampleValues(text, "vllm:kv_offload_tiering_chunk_queries_total") {
			if v > 0 {
				nonTrivial = true
			}
		}
	}
	text := all.String()
	if !nonTrivial {
		t.Fatalf("no non-trivial vllm:kv_offload_tiering_chunk_queries_total in any served scrape:\n%s", text)
	}
	for _, want := range []string{
		"# TYPE vllm:kv_offload_tiering_chunk_queries_total counter",
		"# TYPE vllm:kv_offload_tiering_primary_write_usage_perc gauge",
		"vllm:kv_offload_tiering_lookup_sync_delay_seconds_count{",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("served scrape is missing %q:\n%s", want, text)
		}
	}
	// The clock counters publish no honest value on virtual time and must never be served.
	for _, bad := range []string{"vllm:kv_offload_tiering_read_time", "vllm:kv_offload_tiering_write_time"} {
		if strings.Contains(text, bad) {
			t.Errorf("served scrape carries clock counter %q, which must stay refused:\n%s", bad, text)
		}
	}
}

// sampleValues returns the values of every sample line of the named series in a scrape.
func sampleValues(text, series string) []float64 {
	re := regexp.MustCompile(`(?m)^` + regexp.QuoteMeta(series) + `(?:\{[^}]*\})? (\S+)$`)
	var out []float64
	for _, m := range re.FindAllStringSubmatch(text, -1) {
		if v, err := strconv.ParseFloat(m[1], 64); err == nil {
			out = append(out, v)
		}
	}
	return out
}
