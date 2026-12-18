// Original to blis-vllm.

package kernelmodel

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/pack"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
)

// DeepSeek-V4.1's KV block is vLLM's: the largest group's page sum rounded up to the lcm of every
// spec's block-stride alignment (_get_kv_cache_bytes_per_block,
// vllm/v1/core/kv_cache_planning.py:436-453@3b3ffc97), on the block-outermost pool V4.1 runs. At
// block_size 128 on TP8 the widest group is eight window layers of 32-token pages, 528 B a token
// rounded to 512: 8 x 16,896 = 135,168 B; under explicit fp8_ds_mla, 211,968 B.
//
//   - SM100, the default record nvfp4_ds_mla (mega attention's packed_kv_cache_dtype,
//     vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py:245-248@3b3ffc97): the window spec
//     states lcm(528, 288) = 3,168 (attention.py:666-670@3b3ffc97), and with
//     indexer_sparse_logits on the indexer's key spec lcm(256, 1) = 256 (attention.py:1395-1408@3b3ffc97);
//     lcm(3168, 256) = 25,344, and 135,168 rounds up to 6 x 25,344 = 152,064.
//   - The same with indexer_sparse_logits off: 3,168, and 135,168 rounds up to 43 x 3,168 = 136,224.
//   - SM100, explicit fp8_ds_mla: lcm(528, 528) = 528 and 256, lcm 8,448; 211,968 rounds up to
//     26 x 8,448 = 219,648.
//   - SM90 at its 64-token page: neither spec states one (no MXFP8 record; the indexer's is not
//     set on SM90), so the page sum stands, 116,928 B.
//
// Before, no alignment reached either path, and SM100 blocks were 135,168 and 211,968 B.
func TestV41KVBlockRoundsToItsSpecsStrideAlignment(t *testing.T) {
	r := repos()
	r.Scenarios = t.TempDir()
	for _, c := range []struct {
		name, chip, dtype string
		block             int
		sparseOff         bool
		want              int64
	}{
		{"sm100 nvfp4_ds_mla sparse logits on", "b200", "fp8", 128, false, 152064},
		{"sm100 nvfp4_ds_mla sparse logits off", "b200", "fp8", 128, true, 136224},
		{"sm100 explicit fp8_ds_mla", "b200", "fp8_ds_mla", 128, false, 219648},
		{"sm90 unchanged", "h200", "fp8", 64, false, 116928},
	} {
		t.Run(c.name, func(t *testing.T) {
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
      block_size: %d
      kv_cache_dtype: %s
      max_num_batched_tokens: 8192
      max_num_seqs: 256
      max_model_len: 16384
      gpu_memory_utilization: 0.92
`, c.chip, c.block, c.dtype)
			name := c.chip + "-" + c.dtype + ".yaml"
			if err := os.WriteFile(filepath.Join(r.Scenarios, name), []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
			m, err := Open(name, r)
			if err != nil {
				t.Fatal(err)
			}
			runs, err := m.KVLayers()
			if err != nil {
				t.Fatal(err)
			}
			if c.sparseOff {
				// The indexer's key spec states no alignment when sparse logits are off.
				_, idx := pack.V41BlockStrideAlignment(10, "nvfp4_ds_mla", 528, 288, false)
				for i := range runs {
					if runs[i].Spec == "mla" && runs[i].HeadSize == 132 {
						runs[i].StrideAlignment = idx
					}
				}
			}
			var vr []vllm.KVLayerRun
			for _, r := range runs {
				vr = append(vr, vllm.KVLayerRun{Count: r.Count, Spec: r.Spec, SlidingWindow: r.SlidingWindow,
					NumKVHeads: r.NumKVHeads, HeadSize: r.HeadSize, BlockSize: r.BlockSize, TokensPerState: r.TokensPerState,
					StateBytes: r.StateBytes, ElemBytes: r.ElemBytes, Alignment: r.Alignment,
					StrideAlignment: r.StrideAlignment, BoundedReplay: r.BoundedReplay, Draft: r.Draft,
					BlockOutermost: r.BlockOutermost})
			}
			page, err := m.KVLayerPageBytes()
			if err != nil {
				t.Fatal(err)
			}
			engine, err := vllm.KVPoolBytesPerBlock(vr, false, c.block, page)
			if err != nil {
				t.Fatal(err)
			}
			if engine != c.want {
				t.Errorf("the engine's pool: %d B a block, want vLLM's %d", engine, c.want)
			}
			if c.sparseOff {
				return
			}
			b, err := m.KVBudget()
			if err != nil {
				t.Fatal(err)
			}
			if b.PerBlockBytes != c.want {
				t.Errorf("the kernel's pool: %d B a block, want vLLM's %d", b.PerBlockBytes, c.want)
			}
		})
	}
}
