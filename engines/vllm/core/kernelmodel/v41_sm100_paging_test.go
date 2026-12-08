package kernelmodel

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

// DeepSeek-V4.1's compressed and indexer caches take the page its sparse backends accept: 64 tokens on
// SM90 and 128 on SM100 (deepseek_v41/sparse_mla.py:117@3b3ffc97, mla/indexer.py:325@3b3ffc97; #2470). The
// bytes a sequence holds follow the page: a 128-token block holds twice the compressed entries per
// page, and the 512 B alignment of an SM100 page pads half as often per token. Before the page followed
// the chip, SM100 was priced at the SM90 block and held 17,563,648 B at 16,384 tokens, the SM90 figure.
func TestV41SequenceBytesFollowTheChipsSparsePage(t *testing.T) {
	r := repos()
	r.Scenarios = t.TempDir()
	held := func(chip string) int64 {
		body := fmt.Sprintf(`kind: Scenario
name: z
engine: {kind: vllm}
model: deepseek-v4.1-flash
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory]
cluster: {hardware: %s, nodes: 1, gpus_per_node: 8}
---
kind: Deployment
name: z
pools:
  - role: colocated
    nodes: 1
    parallel: {tp: 8, pp: 1, dp: 1, enable_expert_parallel: true}
    engine:
      max_num_batched_tokens: 8192
      max_num_seqs: 256
      max_model_len: 16384
      gpu_memory_utilization: 0.92
      compilation_config: {cudagraph_mode: PIECEWISE}
`, chip)
		if err := os.WriteFile(filepath.Join(r.Scenarios, chip+".yaml"), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		m, err := Open(chip+".yaml", r)
		if err != nil {
			t.Fatalf("%s: %v", chip, err)
		}
		return int64(m.Kernel().SequenceVariableBytes(16384))
	}
	sm90, sm100 := held("h200"), held("b200")
	if sm90 != 29933568 {
		t.Errorf("SM90 holds %d B for 16,384 tokens, want 29,933,568 (unchanged)", sm90)
	}
	// 128 blocks of 152,064 B: the 135,168 B page sum rounded to the specs' block-stride
	// alignment (TestV41KVBlockRoundsToItsSpecsStrideAlignment); 17,301,504 before it.
	if sm100 != 19464192 {
		t.Errorf("SM100 holds %d B for 16,384 tokens, want the 128-token pages' 19,464,192", sm100)
	}
}
