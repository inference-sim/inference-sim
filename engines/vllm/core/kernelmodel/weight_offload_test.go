package kernelmodel

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// offloadScenario is MiniMax-M3 (MXFP8) on one 8-GPU H100 node at TP8 with MTP, as the InferenceX
// agentic recipe runs it: fp8 KV, 128-token blocks, a million-token context, and cpu_offload_gb
// set to offloadGB (left out when it is zero).
func offloadScenario(t *testing.T, offloadGB string, maxNumSeqs, captureSize int, pp int) (string, Repos) {
	t.Helper()
	line := ""
	if offloadGB != "" {
		line = "      cpu_offload_gb: " + offloadGB + "\n"
	}
	nodes, gpus := 1, 8
	if pp > 1 {
		nodes = pp
	}
	doc := fmt.Sprintf(`kind: Scenario
name: offload
engine: {kind: vllm}
model: minimax-m3-mxfp8
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory, cost-model-fabric, cost-model-offload-tiers]
cluster: {hardware: h100, fabric: ib-400g, nodes: %d, gpus_per_node: %d}
---
kind: Deployment
name: offload
pools:
  - role: colocated
    nodes: %d
    parallel: {tp: 8, pp: %d, dp: 1, enable_expert_parallel: false}
    engine:
      max_model_len: 1048576
      block_size: 128
      max_num_seqs: %d
      gpu_memory_utilization: 0.9
      enable_extensible_kv_cache: false
      max_cudagraph_capture_size: %d
      enable_prefix_caching: true
      language_model_only: true
      kv_cache_dtype: fp8
%s      speculative_config: {method: mtp, num_speculative_tokens: 3}
`, nodes, gpus, nodes, pp, maxNumSeqs, captureSize, line)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "offload.yaml"), []byte(doc), 0o644); err != nil {
		t.Fatal(err)
	}
	r := repos()
	r.Scenarios = dir
	return "offload.yaml", r
}

// vLLM's UVA offloader keeps cpu_offload_gb GiB of each rank's weights in host memory, so that much
// more of the rank's budget is KV. The engine's own logged pool (InferenceX's m_kv_cache_pool_tokens,
// the server log of each run states cpu_offload_gb 26.0) is the evidence: the pool this model sizes
// from the offload is within 2% of every logged one, where without the offload it is 2.7 times
// smaller and the engine would have refused the run. The scenario holds the extensible KV cache off:
// the logged runs do not record the sizing mode, and the pool is within 2% of each with the
// estimate rule, and 2.5-2.8% below it with the pin's measured sizing.
func TestWeightOffloadSizesTheKVPoolTheEngineLogged(t *testing.T) {
	for _, c := range []struct {
		id            string
		seqs, capture int
		logged        int64
	}{
		{"440738", 20, 80, 1456000}, {"440718", 16, 64, 1457024}, {"440739", 22, 88, 1440128},
		{"440737", 24, 96, 1452416}, {"440723", 12, 48, 1459200}, {"440716", 14, 56, 1458688},
	} {
		name, r := offloadScenario(t, "26.0", c.seqs, c.capture, 1)
		m, err := Open(name, r)
		if err != nil {
			t.Fatalf("point %s: %v", c.id, err)
		}
		s, err := m.Settings()
		if err != nil {
			t.Fatal(err)
		}
		pool := s.KVBlocks * int64(s.BlockSize)
		if d := float64(pool-c.logged) / float64(c.logged); d > 0.02 || d < -0.02 {
			t.Errorf("point %s: pool %d tokens, the engine logged %d (%.1f%%)", c.id, pool, c.logged, 100*d)
		}
	}
	name, r := offloadScenario(t, "", 20, 80, 1)
	m, err := Open(name, r)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Settings(); err == nil || !strings.Contains(err.Error(), "KV cache is needed") {
		t.Errorf("without the offload the pool cannot hold one request of max_model_len and vLLM would refuse it; got %v", err)
	}
}

// The offload moves bytes from HBM to the host and nothing else: the KV pool grows by the GiB
// offloaded over the bytes a block holds.
func TestWeightOffloadRaisesTheKVBudgetByTheBytesOffloaded(t *testing.T) {
	size := func(gb string) (blocks, perBlock int64) {
		name, r := offloadScenario(t, gb, 20, 80, 1)
		// A shorter context, so the unoffloaded pool opens as well.
		raw, err := os.ReadFile(filepath.Join(r.Scenarios, name))
		if err != nil {
			t.Fatal(err)
		}
		raw = []byte(strings.Replace(string(raw), "max_model_len: 1048576", "max_model_len: 65536", 1))
		if err := os.WriteFile(filepath.Join(r.Scenarios, name), raw, 0o644); err != nil {
			t.Fatal(err)
		}
		m, err := Open(name, r)
		if err != nil {
			t.Fatal(err)
		}
		s, err := m.Settings()
		if err != nil {
			t.Fatal(err)
		}
		return s.KVBlocks, s.KVBytesPerBlock
	}
	none, per := size("")
	off, _ := size("26.0")
	want := float64(26<<30) / float64(per)
	got := float64(off - none)
	if got < want*0.99 || got > want*1.01 {
		t.Errorf("26 GiB offloaded raised the pool by %.0f blocks, want %.0f (26 GiB over %d bytes a block)", got, want, per)
	}
	// Byte identity where the setting is not used: an explicit zero is the unset setting.
	zero, _ := size("0")
	if zero != none {
		t.Errorf("cpu_offload_gb 0 sized %d blocks, unset %d", zero, none)
	}
}

// Offloaded weights are read over the host link on every step, so a decode step is dearer than the
// same step with the weights in HBM, by about the time to read the weights it touches at the link's
// rate, and dearer the more is offloaded. The step is checked at one request, whose routed experts
// are few and whose dense weights are all read.
func TestWeightOffloadPricesTheHostReadEveryStep(t *testing.T) {
	step := func(gb string) int64 {
		name, r := offloadScenario(t, gb, 20, 80, 1)
		raw, _ := os.ReadFile(filepath.Join(r.Scenarios, name))
		raw = []byte(strings.Replace(string(raw), "max_model_len: 1048576", "max_model_len: 131072", 1))
		if err := os.WriteFile(filepath.Join(r.Scenarios, name), raw, 0o644); err != nil {
			t.Fatal(err)
		}
		m, err := Open(name, r)
		if err != nil {
			t.Fatal(err)
		}
		return m.StepTime(identicalDecodeBatch(8, 4096))
	}
	none, small, large := step(""), step("4.0"), step("26.0")
	if none >= small || small >= large {
		t.Fatalf("decode steps of %d, %d and %d ticks with 0, 4 and 26 GiB offloaded: the host read is not priced, or not growing", none, small, large)
	}
	// 26 GiB of weights at the host link's rate (H100: 46 GB/s) is about 0.6 s; a step reads a
	// part of them, never more, and never none.
	const ticksPerSecond = 1e6
	if extra := float64(large-none) / ticksPerSecond; extra > 0.61 || extra < 0.02 {
		t.Errorf("26 GiB offloaded adds %.3f s to a decode step, outside (0.02, 0.61) s: a step cannot read more than all of it", extra)
	}
}

// Pipeline parallelism offloads each stage's modules in turn, which is not modelled, and is refused
// by name.
func TestWeightOffloadBesidePipelineParallelismIsRefusedByName(t *testing.T) {
	name, r := offloadScenario(t, "26.0", 20, 80, 2)
	_, err := Open(name, r)
	if err == nil || !strings.Contains(err.Error(), "cpu_offload_gb") {
		t.Errorf("cpu_offload_gb beside pp 2: %v", err)
	}
}
