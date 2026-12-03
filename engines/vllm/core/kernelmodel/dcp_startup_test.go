package kernelmodel

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// dcpScenario is a GLM-5.3 prefill-style pool (tp 1, pcp 8, dp 4) at decode context parallelism
// dcp and the given max_model_len, as inference-sim#2599's production report ran it.
func dcpScenario(dcp, maxLen int) string {
	return fmt.Sprintf(`kind: Scenario
name: dcp
engine: {kind: vllm}
model: glm-5.3
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory]
cluster:
  hardware: h100
  fabric: ib-400g
  nodes: 4
  gpus_per_node: 8
---
kind: Deployment
name: dcp
pools:
  - role: colocated
    nodes: 4
    parallel: {tp: 1, pp: 1, dp: 4, dp_local: 1, pcp: 8, dcp: %d, enable_expert_parallel: true}
    engine:
      all2all_backend: deepep_high_throughput
      quantization: fp8
      kv_cache_dtype: fp8
      block_size: 64
      max_num_batched_tokens: 8192
      max_num_seqs: 4
      max_model_len: %d
      gpu_memory_utilization: 0.93
      enable_prefix_caching: true
      enforce_eager: true
      compilation_config: {cudagraph_mode: NONE}
`, dcp, maxLen)
}

func openDCP(t *testing.T, dcp, maxLen int) (*Model, error) {
	t.Helper()
	r := repos()
	r.Scenarios = t.TempDir()
	if err := os.WriteFile(filepath.Join(r.Scenarios, "dcp.yaml"), []byte(dcpScenario(dcp, maxLen)), 0o644); err != nil {
		t.Fatal(err)
	}
	return Open("dcp.yaml", r)
}

// The pool does not shard a sequence across decode-context-parallel ranks yet (#2599), so the
// pool holds (KVBlocks - 1) x block_size tokens of one request whatever the DCP width. Both
// start-up checks must read that pool: the engine core refuses a window above it
// (cdiv(max_model_len, block_size) > num_gpu_blocks - 1), and the kernel-model check must refuse
// exactly the same windows. Before this agreed, the kernel-model check divided max_model_len by
// DCP, passed a window the pool could not hold, and a request of that length would wait for ever
// in an engine that started.
func TestStartupChecksAgreeAtDecodeContextParallelism(t *testing.T) {
	for _, dcp := range []int{1, 8} {
		m, err := openDCP(t, dcp, 131072)
		if err != nil {
			t.Fatalf("dcp %d: %v", dcp, err)
		}
		s, err := m.Settings()
		if err != nil {
			t.Fatalf("dcp %d at 131072: %v", dcp, err)
		}
		held := (int(s.KVBlocks) - 1) * s.BlockSize // what the pool holds of one request
		for _, maxLen := range []int{held, held + 1, 2 * held} {
			m, err := openDCP(t, dcp, maxLen)
			if err != nil {
				t.Fatalf("dcp %d at %d: %v", dcp, maxLen, err)
			}
			_, err = m.Settings()
			engineCoreRefuses := (maxLen+s.BlockSize-1)/s.BlockSize > int(s.KVBlocks)-1
			if refused := err != nil; refused != engineCoreRefuses {
				t.Errorf("dcp %d, max_model_len %d (pool holds %d): kernel-model check refused=%v (%v), engine-core check refused=%v",
					dcp, maxLen, held, refused, err, engineCoreRefuses)
			}
		}
	}
}

// A stated decode_context_parallel_size above 1 and a stated cp_kv_cache_interleave_size are
// recorded in the run report's engine assumptions as not modelled, and a pool at dcp 1 records
// neither (#2599, B1).
func TestDecodeContextParallelismIsRecordedAsNotModelled(t *testing.T) {
	has := func(m *Model, name string) bool {
		for _, a := range m.EngineAssumptions() {
			if strings.HasPrefix(a, name+" = ") && strings.Contains(a, "not modelled") {
				return true
			}
		}
		return false
	}
	m, err := openDCP(t, 8, 131072)
	if err != nil {
		t.Fatal(err)
	}
	if !has(m, "decode_context_parallel_size") {
		t.Errorf("dcp 8 pool: the run report's assumptions %q do not record decode_context_parallel_size as not modelled", m.EngineAssumptions())
	}
	m1, err := openDCP(t, 1, 131072)
	if err != nil {
		t.Fatal(err)
	}
	if has(m1, "decode_context_parallel_size") {
		t.Errorf("dcp 1 pool records decode_context_parallel_size as not modelled: %q", m1.EngineAssumptions())
	}
}
