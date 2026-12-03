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
      dcp_comm_backend: ag_rs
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

// The pool shards a sequence across decode-context-parallel ranks (#2599 B3): its blocks span
// block_size x dcp tokens, so it holds (KVBlocks - 1) x block_size x dcp tokens of one request. Both
// start-up checks read that pool: the engine core refuses a window above it
// (cdiv(max_model_len, block_size x dcp) > num_gpu_blocks - 1; core/vllm TestUnderDecodeContext
// ParallelismTheSmallestPoolHoldsADCPTimesLongerWindow) and the kernel-model check must refuse
// exactly the same windows. B1 had them agree at the unsharded figure while the pool did not shard;
// with the pool sharded, the kernel-model check divides max_model_len by DCP first, as vLLM does,
// and a window that only a sharded pool holds starts.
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
		span := s.BlockSize * dcp
		held := (int(s.KVBlocks) - 1) * span // what the pool holds of one request
		for _, maxLen := range []int{held, held + 1, 2 * held} {
			m, err := openDCP(t, dcp, maxLen)
			if err != nil {
				t.Fatalf("dcp %d at %d: %v", dcp, maxLen, err)
			}
			_, err = m.Settings()
			engineCoreRefuses := (maxLen+span-1)/span > int(s.KVBlocks)-1
			if refused := err != nil; refused != engineCoreRefuses {
				t.Errorf("dcp %d, max_model_len %d (pool holds %d): kernel-model check refused=%v (%v), engine-core check refused=%v",
					dcp, maxLen, held, refused, err, engineCoreRefuses)
			}
		}
	}
	// The issue's threshold: at dcp 8 a window 8 times the unsharded pool's starts.
	one, _ := openDCP(t, 1, 131072)
	s1, _ := one.Settings()
	if m, err := openDCP(t, 8, (int(s1.KVBlocks)-1)*s1.BlockSize+1); err != nil {
		t.Fatal(err)
	} else if _, err := m.Settings(); err != nil {
		t.Errorf("dcp 8 refused a window one token past the unsharded pool, which its sharded pool holds: %v", err)
	}
}

// The run report no longer records decode context parallelism as not modelled: a full-attention
// pool models it (#2599 B3), at any width and interleave. A hybrid Mamba pool does not model it,
// and the kernel refuses that layout by name rather than record it (mamba_state.go), so no
// assumption is left to state.
func TestDecodeContextParallelismIsNoLongerRecordedAsNotModelled(t *testing.T) {
	m, err := openDCP(t, 8, 131072)
	if err != nil {
		t.Fatal(err)
	}
	for _, a := range m.EngineAssumptions() {
		if strings.Contains(a, "decode_context_parallel_size") || strings.Contains(a, "cp_kv_cache_interleave_size") {
			t.Errorf("dcp 8 pool records %q", a)
		}
	}
}
