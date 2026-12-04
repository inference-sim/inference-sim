// Moved from inference-sim/sim/kernelmodel/offload_copies_test.go at ca532abca209af41425c007974a5f3ef336f5981.

package kernelmodel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// A latent (MLA) cache is the same on every TP rank, so vLLM's replicated layout keeps one copy
// in the CPU tier; a head-sharded cache keeps one per TP worker (offloading/config.py:158-171,
// kv_offload/cpu/spec.py:103-121 at v0.31.0).
func TestOffloadCopiesFollowTheKVLayout(t *testing.T) {
	if got := open(t, "deepseek-v3-h200-fp8-sglang-tp8.yaml").OffloadCopies(); got != 1 {
		t.Errorf("MLA at TP8: %d copies, want 1 (replicated layout)", got)
	}
	if got := open(t, "llama-3.1-70b-instruct-h100-fp8-vllm-tp4.yaml").OffloadCopies(); got != 4 {
		t.Errorf("GQA at TP4: %d copies, want 4", got)
	}
}

// GLM-5's DSA indexer keys are one head held alike on every rank (max_tp_shards 1,
// deepseek_v2.py:661 at v0.31.0), so its cache stays replicated.
func TestOffloadCopiesIgnoreTheIndexer(t *testing.T) {
	if got := open(t, "glm-5-h200-fp8-sglang-tp8.yaml").OffloadCopies(); got != 1 {
		t.Errorf("sparse MLA with an indexer at TP8: %d copies, want 1", got)
	}
}

// vLLM takes use_mla from its model type list, not the layers (is_deepseek_mla,
// vllm/transformers_utils/model_arch_config_convertor.py:296-330@0fda86a3): Sarvam's MLA
// checkpoint (model type sarvam_mla) is not on it, so its latent cache gets the per-worker
// layout, as a head-sharded one does, while the same graph as DeepSeek-V2 stays replicated.
func TestOffloadLayoutFollowsVLLMsUseMLA(t *testing.T) {
	latent := model.Node{Op: model.OpAttention, AttentionKind: model.AttentionMLA, NumQHeads: 16, NumKVHeads: 1, HeadDim: 576}
	for _, c := range []struct {
		arch   string
		mla    bool
		copies int64
	}{
		{"DeepseekV2ForCausalLM", true, 1},
		{"SarvamMLAForCausalLM", false, 8},
	} {
		g := &model.Graph{
			Global:     model.GlobalShape{Architecture: c.arch, WeightDType: model.DTypeBF16, ContextWindow: 32768},
			LayerKinds: []model.LayerKind{{ID: "attn", Nodes: []model.Node{latent}}},
			Stack:      model.Stack{Pattern: []string{"attn"}, Repeat: 4},
		}
		m := &Model{graph: g, id: identity{latentKV: allLatent(g) && vllmUsesMLA(g), rankGPUs: 8, tpRanks: 8, gpusPerNode: 8}}
		if got := m.UsesMLA(); got != c.mla {
			t.Errorf("%s: UsesMLA %v, want %v", c.arch, got, c.mla)
		}
		if got := m.OffloadCopies(); got != c.copies {
			t.Errorf("%s at TP8: %d copies, want %d", c.arch, got, c.copies)
		}
	}
}
