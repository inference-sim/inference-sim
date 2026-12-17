// Original to blis-vllm.

package kernelmodel

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// openAISimulateEdited opens a committed AISimulate scenario with its text edited (old -> new).
func openAISimulateEdited(t *testing.T, scenario string, edits ...[2]string) *Model {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "..", "kerneltests", "testdata", "aisimulate", scenario))
	if err != nil {
		t.Fatal(err)
	}
	body := string(raw)
	for _, e := range edits {
		if !strings.Contains(body, e[0]) {
			t.Fatalf("%s has no %q", scenario, e[0])
		}
		body = strings.Replace(body, e[0], e[1], 1)
	}
	r := repos()
	r.Scenarios = t.TempDir()
	if err := os.WriteFile(filepath.Join(r.Scenarios, scenario), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	m, err := Open(scenario, r)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// The plan prices the backend vLLM's "auto" all2all_backend runs (_resolve_all2all_backend,
// vllm/config/parallel.py:129-172, :708; _maybe_fall_back_from_auto_one_sided_all2all,
// vllm/config/vllm.py:1195-1211, :2033@3b3ffc97). MiniMax-M2.5 NVFP4 (top_k 8) at tp 2, dp 2 with
// expert parallelism on one HGX B200 node runs flashinfer_nvlink_one_sided, which no allowed table
// measures, so the plan states it and the kernel records it as priced like NCCL's all-to-all. On
// H200, with a stated moe_backend, or with all2all_backend stated, it runs allgather_reducescatter,
// which dispatches through no all-to-all kernel.
func TestThePlanPricesTheBackendAutoResolves(t *testing.T) {
	const sc = "minimax-m2.5-b200-fp4-vllm-tp2-ep4-dp2.yaml"
	for _, c := range []struct {
		name  string
		edits [][2]string
		want  string
	}{
		{"auto on one HGX B200 node", nil, "flashinfer_nvlink_one_sided"},
		{"auto on H200", [][2]string{{"hardware: b200", "hardware: h200"}}, ""},
		{"auto beside moe_backend triton", [][2]string{{"      quantization: nvfp4\n", "      quantization: nvfp4\n      moe_backend: triton\n"}}, ""},
		{"stated allgather_reducescatter", [][2]string{{"      quantization: nvfp4\n", "      quantization: nvfp4\n      all2all_backend: allgather_reducescatter\n"}}, ""},
		{"auto without expert parallelism", [][2]string{{"enable_expert_parallel: true", "enable_expert_parallel: false"}}, ""},
	} {
		t.Run(c.name, func(t *testing.T) {
			m := openAISimulateEdited(t, sc, c.edits...)
			if got := m.Lowered().Plan.MoE.Dispatch.Library; got != c.want {
				t.Errorf("the plan's dispatch is %q, want %q", got, c.want)
			}
		})
	}
}
