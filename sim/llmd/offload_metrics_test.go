package llmd

import (
	"bytes"
	"fmt"
	"math/rand"
	"strconv"
	"strings"
	"testing"

	cengine "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
)

// offloadPrefixConfig scores endpoints by the approximate prefix index alone, which sizes itself
// from what the endpoints publish (autoTune on, no capacityTiers: both tiers).
const offloadPrefixConfig = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: approx-prefix-cache-producer
- type: prefix-cache-scorer
- type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: prefix-cache-scorer
  - pluginRef: max-score-picker
`

// offloadRun is one engine with 16-token KV blocks, with or without a CPU offload
// tier of 1000 one-block chunks, serving: a warm-up request, a 512-token prompt P, ten unique
// 512-token prompts, and P again, 500 ms apart. It returns the final scrape and the prefix score
// the router gave P's second request.
func offloadRun(t *testing.T, offload bool, gpuBlocks int64, canonLimit int) (text string, score float64) {
	t.Helper()
	dep := testDeployment(1)
	editEngine(&dep, func(c *cengine.SimConfig) { c.KVCacheConfig = cengine.NewKVCacheConfig(gpuBlocks, 16, 0, 0, 0, 0) })
	extra := "enable_scale_out: true\n"
	if offload {
		extra += "placement: {hardware: H100, tensor: 1, ranks_per_node: 8, nodes: 1}\n" +
			"kv_offload: {connector: OffloadingConnector, cpu_bytes: 4096000, bytes_per_block: 4096}\n"
	}
	dep.NewEngine = compatEngineFactoryStating(false, pdTicks, extra)
	rng := rand.New(rand.NewSource(11))
	req := func(id string, at int64, prompt []sim.TokenID) *sim.Request {
		return &sim.Request{ID: id, ArrivalTime: at, InputTokens: prompt,
			OutputTokens: sim.GenerateRandomTokenIDs(rng, 16), State: sim.StateQueued}
	}
	p := sim.GenerateRandomTokenIDs(rng, 512)
	reqs := []*sim.Request{req("warmup", 0, sim.GenerateRandomTokenIDs(rng, 64)), req("p1", 500000, p)}
	for i := 0; i < 10; i++ {
		reqs = append(reqs, req(fmt.Sprintf("churn%d", i), int64(i+2)*500000, sim.GenerateRandomTokenIDs(rng, 512)))
	}
	reqs = append(reqs, req("p2", 12*500000, append([]sim.TokenID(nil), p...)))
	cs := newCluster(dep, cluster.NewSliceRequestSource(reqs), nil)
	gw := New(Options{Model: "test-model", EPPFlags: append(DefaultEPPFlags(), "--config-text="+offloadPrefixConfig)})
	gw.canonCapacity = canonLimit
	score = -1
	gw.observe = func(kind, detail string) {
		if f := strings.Fields(detail); kind == "score" && len(f) == 3 && f[0] == "p2" {
			score, _ = strconv.ParseFloat(f[2], 64)
		}
	}
	cs.SetGateway(gw)
	if err := cs.Run(); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if m := cs.AggregatedMetrics(); m.CompletedRequests != len(reqs) {
		t.Fatalf("completed %d of %d requests", m.CompletedRequests, len(reqs))
	}
	if score < 0 {
		t.Fatal("the router reported no score for P's second request")
	}
	return string(gw.rt.server.metricsText(gw.host.Instances()[0])), score
}

// TestOffloadSeries_RouterIndexFollowsTheCPUTier: an engine with CPU offload publishes
// vllm:kv_offload_config_info and vllm:kv_offload_total_bytes_total with vLLM's labels, and the
// router's approximate prefix index sizes itself from the CPU tier: ten unique prompts (80
// index entries of 64 tokens) evict P from an index of the 2048-token HBM tier's 32 entries,
// but not from one of the CPU tier's 16000 tokens (250 entries), so P's second request scores
// its cached prefix. Without offload the series are absent and the index keeps the HBM size.
func TestOffloadSeries_RouterIndexFollowsTheCPUTier(t *testing.T) {
	text, score := offloadRun(t, true, 128, 0)
	// CPUOffloadingInfo (vllm/v1/kv_offload/cpu/common.py:41-80@3b3ffc97) of 4096000 bytes in
	// 4096-byte one-block chunks: 1000 chunks, one group of 16-token blocks, 16000 tokens.
	want := `vllm:kv_offload_config_info{model_name="test-model",cpu_num_chunks="1000",cpu_blocks_per_chunk="1",` +
		`cpu_kv_cache_size_bytes="4096000",cpu_kv_cache_size_tokens="16000"} 1`
	if !strings.Contains(text, "\n"+want+"\n") {
		t.Errorf("no %s in the scrape:\n%s", want, text)
	}
	// One worker's 4096 bytes a block: P's 32 blocks are loaded back once, and every distinct full
	// prompt block is stored once (the warm-up's 4, P's and the ten others' 32 each).
	for dir, blocks := range map[string]int{"CPU_to_GPU": 32, "GPU_to_CPU": 4 + 11*32} {
		want := fmt.Sprintf(`vllm:kv_offload_total_bytes_total{model_name="test-model",transfer_type=%q} %d`, dir, blocks*4096)
		if !strings.Contains(text, "\n"+want+"\n") {
			t.Errorf("no %s in the scrape:\n%s", want, text)
		}
	}
	if score <= 0.5 {
		t.Errorf("P's second request scored %g: the router's index forgot P, so it holds the HBM tier's entries, not the CPU tier's", score)
	}

	text, score = offloadRun(t, false, 128, 0)
	for _, name := range []string{"vllm:kv_offload_config_info", "vllm:kv_offload_total_bytes_total"} {
		if strings.Contains(text, name) {
			t.Errorf("an engine without KV offload publishes %s:\n%s", name, text)
		}
	}
	if score != 0 {
		t.Errorf("without offload P's second request scored %g; the HBM-sized index should have evicted P (the check above would be vacuous)", score)
	}
}

// Ten intervening prompts use 80 chains. They fit the router's 250-entry CPU
// index but exceed twice the 39 usable GPU blocks. Holding just the canonicalizer
// at its old limit makes the same router miss the returning prompt.
func TestGateway_OffloadedPrefixSurvivesChurn(t *testing.T) {
	_, score := offloadRun(t, true, 40, 0)
	_, limited := offloadRun(t, true, 40, 2*39)
	if score <= 0.5 || limited != 0 {
		t.Errorf("returning prefix scored %g (forced GPU limit %g), want a hit and a miss", score, limited)
	}
}

func TestOffloadSeries_UsesLargestPublishedRankCapacity(t *testing.T) {
	const key = "cpu_kv_cache_size_tokens"
	rank := func(tokens string) sim.EngineMetrics {
		return sim.EngineMetrics{
			OffloadInfoKeys: []string{key},
			OffloadInfo:     []map[string]string{{key: tokens}},
		}
	}
	metrics := []sim.EngineMetrics{rank("8192"), rank("16384"), rank("None"), rank("8192")}
	var b bytes.Buffer
	if got := offloadSeries(&b, metrics, "test-model"); got != 16384 {
		t.Errorf("reported %d tokens for one endpoint, want the largest rank's 16384", got)
	}
}
