// Original to blis-vllm.

package vllm

import (
	"strings"
	"testing"
)

// vLLM 3b3ffc97's OffloadingConnector takes the chunk size as blocks_per_chunk or as block_size, never
// both, and refuses a blocks_per_chunk of 0 or less
// (vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py:107-121@3b3ffc97). The key is
// read in kv_offload and in a MultiConnector's offloading child, and sizes the CPU tier the way
// the equal block_size does.
func TestBlocksPerChunkSizesTheCPUTierAsVLLMDoes(t *testing.T) {
	const tier = "kv_offload: {connector: OffloadingConnector, cpu_bytes: 3276800, bytes_per_block: 4096"
	cases := []struct {
		name, block string
		chunks      int
	}{
		{"kv_offload blocks_per_chunk 2", tier + ", blocks_per_chunk: 2}\n", 400},
		{"kv_offload the same as block_size 32", tier + ", block_size: 32}\n", 400},
		{"kv_offload blocks_per_chunk 1", tier + ", blocks_per_chunk: 1}\n", 800},
		{"child blocks_per_chunk 2", childWith(", blocks_per_chunk: 2"), 400},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			block := c.block
			if strings.Contains(block, "MultiConnector") {
				block = strings.Replace(block, "cpu_bytes_to_use: 819200", "cpu_bytes_to_use: 3276800", 1)
			}
			e := mustEngine(t, block)
			if _, free, _ := e.off.conn.CPU(); free != c.chunks {
				t.Errorf("%d CPU chunks, want %d", free, c.chunks)
			}
		})
	}
}

func TestBlocksPerChunkIsRefusedAsVLLMRefusesIt(t *testing.T) {
	const tier = "kv_offload: {connector: OffloadingConnector, cpu_bytes: 3276800, bytes_per_block: 4096"
	for _, c := range []struct{ name, block, want string }{
		{"beside block_size", tier + ", blocks_per_chunk: 2, block_size: 32}\n", "only one of them"},
		{"zero", tier + ", blocks_per_chunk: 0}\n", "must be greater than 0"},
		{"negative", tier + ", blocks_per_chunk: -1}\n", "must be greater than 0"},
		{"child zero", childWith(", blocks_per_chunk: 0"), "must be greater than 0"},
		{"child beside block_size", childWith(", blocks_per_chunk: 2, block_size: 32"), "only one of them"},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, err := build(t, c.block)()
			if err == nil {
				t.Fatal("built, want refused")
			}
			if !strings.Contains(err.Error(), c.want) || !strings.Contains(err.Error(), "offloading/config.py:") {
				t.Errorf("refusal %q does not say %q and cite config.py", err, c.want)
			}
		})
	}
}

// CPUOffloadingSpec sizes the CPU tier as vLLM 3b3ffc97 does (cpu/spec.py:181-229@3b3ffc97,
// offloading.CPUSizing): on a shared region (a GPU's device runtime) each rank's slot of a chunk
// is page-aligned (SHARED_REGION_PER_RANK, df763962fc); without one (the oracle's CPU platform)
// the world's copies share one page-aligned row; the replicated layout (copies 1) keeps one copy;
// TieringOffloadingSpec keeps the shared row (SHARED_REGION_PER_RANK False, tiering/spec.py:107@3b3ffc97).
// Two workers of 1000 bytes a block: a 4096-byte row, or two 4096-byte slots.
func TestTheCPUTierIsSizedAsVLLMSizesIt(t *testing.T) {
	const tier = "kv_offload: {connector: OffloadingConnector, cpu_bytes: 81920, bytes_per_block: 1000, workers: 2"
	for _, c := range []struct {
		name, block string
		chunks      int
	}{
		{"no shared region", tier + "}\n", 20},
		{"shared region, a slot a rank", tier + ", shared_region: true}\n", 10},
		{"replicated", tier + ", copies: 1}\n", 20},
		{"replicated on a shared region", tier + ", copies: 1, shared_region: true}\n", 20},
		// Two hosts of one worker each would not replicate; four workers on two hosts share one copy a
		// host, and the budget is split between the hosts (region_copies, cpu/spec.py:184-190@3b3ffc97).
		{"replicated on two hosts", "kv_offload: {connector: OffloadingConnector, cpu_bytes: 81920, bytes_per_block: 1000, workers: 4, copies: 2, shared_region: true}\n", 10},
		{"tiering on a shared region", tier + ", spec: TieringOffloadingSpec, shared_region: true}\n", 20},
	} {
		t.Run(c.name, func(t *testing.T) {
			e := mustEngine(t, c.block)
			if _, free, _ := e.off.conn.CPU(); free != c.chunks {
				t.Errorf("%d CPU chunks, want %d", free, c.chunks)
			}
		})
	}
}
