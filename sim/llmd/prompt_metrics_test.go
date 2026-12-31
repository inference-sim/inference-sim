package llmd

import (
	"bytes"
	"fmt"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/metrics"
)

// Serve all counters, including zero-valued sources. The returning 512-token
// prompt in offloadRun comes from the CPU tier, so it contributes no device hits.
func TestMetricsText_PromptCounters(t *testing.T) {
	text, _ := offloadRun(t, true, 128, 0)
	const queries = 64 + 12*512
	for _, family := range []struct {
		name    string
		sources map[string]int
	}{
		{"vllm:prefix_cache_queries_total", map[string]int{"": queries}},
		{"vllm:prefix_cache_hits_total", map[string]int{"": 0}},
		{"vllm:prompt_tokens_cached_total", map[string]int{"": 512}},
		{"vllm:prompt_tokens_by_source_total", map[string]int{"local_compute": queries - 512, "local_cache_hit": 0, "external_kv_transfer": 512}},
		{"vllm:prompt_tokens_cached_by_source_total", map[string]int{"device": 0, "host": 512, "disk": 0, "p2p": 0, "external_unspecified": 0}},
	} {
		if strings.Count(text, "# TYPE "+family.name+" counter\n") != 1 {
			t.Errorf("%s must be declared once as a counter", family.name)
		}
		for src, value := range family.sources {
			labels := `model_name="test-model"`
			if src != "" {
				labels += fmt.Sprintf(",source=%q", src)
			}
			want := fmt.Sprintf("%s{%s} %d\n", family.name, labels, value)
			if !strings.Contains(text, want) {
				t.Errorf("missing %s", want)
			}
		}
	}
	if t.Failed() {
		t.Log(text)
	}
}

// Distinct counts catch a label attached to the wrong source even when the
// offload run above has no hits for either source.
func TestPromptHistogramSeries_RendersBuckets(t *testing.T) {
	f := &engine.Family{Name: "vllm:request_prompt_tokens", Kind: engine.Histogram, Samples: []engine.Sample{
		{Name: "vllm:request_prompt_tokens_bucket", Labels: map[string]string{"le": "1000.0"}, Value: 2},
		{Name: "vllm:request_prompt_tokens_bucket", Labels: map[string]string{"le": "+Inf"}, Value: 3},
		{Name: "vllm:request_prompt_tokens_sum", Value: 6000},
		{Name: "vllm:request_prompt_tokens_count", Value: 3},
	}}
	var b bytes.Buffer
	promptHistogramSeries(&b, []sim.EngineMetrics{{PromptTokensHistogram: f}}, "test-model")
	text := b.String()
	for _, want := range []string{
		"# TYPE vllm:request_prompt_tokens histogram\n",
		`vllm:request_prompt_tokens_bucket{model_name="test-model",le="1000.0"} 2` + "\n",
		`vllm:request_prompt_tokens_sum{model_name="test-model"} 6000` + "\n",
		`vllm:request_prompt_tokens_count{model_name="test-model"} 3` + "\n",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("missing %q in:\n%s", want, text)
		}
	}
}

func TestPromptSeries_KeepsEachSourceLabel(t *testing.T) {
	p := sim.PromptCounters{Available: true, PrefixCacheQueries: 36, PrefixCacheHits: 1,
		LocalCompute: 21, LocalCacheHit: 1, ExternalKVTransfer: 14, Cached: 15,
		CachedBySource: metrics.CacheHits{Device: 1, Host: 2, Disk: 3, P2P: 4, ExternalUnspecified: 5}}
	var b bytes.Buffer
	promptSeries(&b, []sim.EngineMetrics{{Prompt: p}}, "test-model")
	text := b.String()
	for family, sources := range map[string]map[string]int{
		"vllm:prompt_tokens_by_source_total":        {"local_compute": 21, "local_cache_hit": 1, "external_kv_transfer": 14},
		"vllm:prompt_tokens_cached_by_source_total": {"device": 1, "host": 2, "disk": 3, "p2p": 4, "external_unspecified": 5},
	} {
		for source, value := range sources {
			want := fmt.Sprintf("%s{model_name=\"test-model\",source=%q} %d\n", family, source, value)
			if !strings.Contains(text, want) {
				t.Errorf("missing %s", want)
			}
		}
	}
}

// A rank that publishes a second counter reading at the same instant.
type promptMetricEngine struct {
	engine.Engine
	metrics engine.Metrics
}

func (e *promptMetricEngine) Metrics(engine.Time) engine.Metrics { return e.metrics }

func TestMetricsText_PromptCounterChangeOnOneRankInvalidatesCache(t *testing.T) {
	dep := testDeployment(2)
	dep.DPLockstepRanks = 2
	var ranks [2]promptMetricEngine
	dep.NewEngine = func(index int, ic sim.InstanceConfig) (*sim.EngineDriver, error) {
		d, err := compatEngineFactory(false)(index, ic)
		if err != nil {
			return nil, err
		}
		ranks[index].Engine = d.Engine()
		return sim.NewEngineDriver(&ranks[index], sim.EngineDriverConfig{Horizon: ic.Horizon, ScrapeEngineMetrics: true}), nil
	}
	cs := newCluster(dep, cluster.NewSliceRequestSource(nil), nil)
	gw := New(Options{Model: "test-model"})
	if err := gw.Start(cs); err != nil {
		t.Fatal(err)
	}
	defer gw.Stop()
	scrape := func() string { return string(gw.rt.server.metricsText(cs.Instances()[0])) }
	if text := scrape(); strings.Contains(text, "vllm:prompt_tokens") || strings.Contains(text, "vllm:prefix_cache") {
		t.Fatalf("published counters for an engine without them:\n%s", text)
	}
	for i := range ranks {
		ranks[i].metrics = ranks[i].Engine.Metrics(0)
	}
	initial := scrape()
	f, ok := ranks[1].metrics.Family("vllm:prompt_tokens_by_source")
	if !ok {
		t.Fatal("missing prompt token family")
	}
	for i, sample := range f.Samples {
		if sample.Labels["source"] == "local_compute" {
			f.Samples[i].Value = 73
		}
	}
	updated := scrape()
	const line = "vllm:prompt_tokens_by_source_total{engine=\"%d\",model_name=\"test-model\",source=\"local_compute\"} %d\n"
	for i, want := range []int{0, 73} {
		if !strings.Contains(initial, fmt.Sprintf(line, i, 0)) || !strings.Contains(updated, fmt.Sprintf(line, i, want)) {
			t.Errorf("rank %d: want 0 then %d local_compute tokens at the same instant, got:\n%s\n%s", i, want, initial, updated)
		}
	}
}
