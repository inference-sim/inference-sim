// Moved from inference-sim/sim/kernelmodel/offload_copies_test.go at ca532abca209af41425c007974a5f3ef336f5981.

package kernelmodel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// A latent (MLA) cache is the same on every TP rank, so vLLM's replicated layout keeps one copy
// in the CPU tier; a head-sharded cache keeps one per TP worker (replicated_layout,
// offloading/config.py:187-198@3b3ffc97; _num_kv_copies, vllm/v1/kv_offload/cpu/spec.py:191,272-273@3b3ffc97).
func TestOffloadCopiesFollowTheKVLayout(t *testing.T) {
	if got := open(t, "deepseek-v3-h200-fp8-sglang-tp8.yaml").OffloadCopies(); got != 1 {
		t.Errorf("MLA at TP8: %d copies, want 1 (replicated layout)", got)
	}
	if got := open(t, "llama-3.1-70b-instruct-h100-fp8-vllm-tp4.yaml").OffloadCopies(); got != 4 {
		t.Errorf("GQA at TP4: %d copies, want 4", got)
	}
}

// GLM-5's DSA indexer keys are one head held alike on every rank (max_tp_shards 1,
// vllm/model_executor/models/deepseek_v2.py:660-669@3b3ffc97), so its cache stays replicated.
func TestOffloadCopiesIgnoreTheIndexer(t *testing.T) {
	if got := open(t, "glm-5-h200-fp8-sglang-tp8.yaml").OffloadCopies(); got != 1 {
		t.Errorf("sparse MLA with an indexer at TP8: %d copies, want 1", got)
	}
}

// vLLM takes use_mla from its model type list for its own model implementations, and from the
// latent shape on the Transformers backend (is_deepseek_mla,
// vllm/transformers_utils/model_arch_config_convertor.py:301-368@3b3ffc97; 65ada0c40e, vLLM PR
// 69689): Sarvam's MLA checkpoint runs on the Transformers backend at the pin
// (vllm/model_executor/models/registry.py:833@3b3ffc97; fb159244e6, vLLM PR 68728), so its
// 512 + 64 = 576-wide latent uses MLA and stays replicated, as DeepSeek-V2's does, while a
// latent no MLA kernel supports (MiniCPM3's 288) gets the per-worker layout, as a head-sharded
// cache does.
func TestOffloadLayoutFollowsVLLMsUseMLA(t *testing.T) {
	latent := func(rank, rope int) model.Node {
		return model.Node{Op: model.OpAttention, AttentionKind: model.AttentionMLA, NumQHeads: 16, NumKVHeads: 1,
			HeadDim: rank + rope, KVLoRARank: rank, QKRopeHeadDim: rope}
	}
	for _, c := range []struct {
		arch       string
		rank, rope int
		mla        bool
		copies     int64
	}{
		{"DeepseekV2ForCausalLM", 512, 64, true, 1},
		{"SarvamMLAForCausalLM", 512, 64, true, 1},
		{"SarvamMLAForCausalLM", 256, 32, false, 8},
	} {
		g := &model.Graph{
			Global:     model.GlobalShape{Architecture: c.arch, WeightDType: model.DTypeBF16, ContextWindow: 32768},
			LayerKinds: []model.LayerKind{{ID: "attn", Nodes: []model.Node{latent(c.rank, c.rope)}}},
			Stack:      model.Stack{Pattern: []string{"attn"}, Repeat: 4},
		}
		m := &Model{graph: g, id: identity{latentKV: latentKVOf(g), rankGPUs: 8, tpRanks: 8, gpusPerNode: 8}}
		if got := m.UsesMLA(); got != c.mla {
			t.Errorf("%s latent %d+%d: UsesMLA %v, want %v", c.arch, c.rank, c.rope, got, c.mla)
		}
		if got := m.OffloadCopies(); got != c.copies {
			t.Errorf("%s latent %d+%d at TP8: %d copies, want %d", c.arch, c.rank, c.rope, got, c.copies)
		}
	}
}

// Under the replicated latent layout the CPU tier holds one copy a host, world_size //
// local_world_size (region_copies, vllm/v1/kv_offload/cpu/spec.py:184-190@3b3ffc97), also when the
// TP group spans nodes (d619466567, vLLM PR 69677); a host of one worker, a world wider than the TP
// group, or a non-latent cache keeps a copy a worker.
func TestOffloadCopiesAreOneAHostUnderTheReplicatedLayout(t *testing.T) {
	for _, c := range []struct {
		name               string
		latent             bool
		world, tp, perNode int
		want               int64
	}{
		{"one node of eight", true, 8, 8, 8, 1},
		{"tp16 over two nodes", true, 16, 16, 8, 2},
		{"tp32 over four nodes", true, 32, 32, 8, 4},
		{"one GPU a node", true, 8, 8, 1, 8},
		{"pipeline parallel", true, 16, 8, 8, 16},
		{"not latent", false, 16, 16, 8, 16},
		{"one GPU", true, 1, 1, 8, 1},
	} {
		if got := offloadCopies(c.latent, c.world, c.tp, c.perNode); got != c.want {
			t.Errorf("%s: %d copies, want %d", c.name, got, c.want)
		}
	}
}
