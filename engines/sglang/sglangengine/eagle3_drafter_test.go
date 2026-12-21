// Original to blis-sglang.

package sglangengine

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/config"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// EAGLE3 drafts with a separate head checkpoint: the pool names the catalog drafter its
// speculative_draft_model_path ends in (here eagle3-gpt-oss-120b-bf16) so the cost model prices that
// drafter's graph; without a path it reads the target's own speculator, as before.
func TestEagle3NamesItsCatalogDrafter(t *testing.T) {
	str := func(s string) *string { return &s }
	a := &config.ServerArgs{SpeculativeAlgorithm: str("EAGLE3")}
	if d := draftingOf(a, nil); d.Drafter != "" || d.Method != "mtp" {
		t.Errorf("EAGLE3 without a draft path: method %q drafter %q, want the target's own (mtp, none)", d.Method, d.Drafter)
	}
	a.SpeculativeDraftModelPath = str("lmsys/EAGLE3-gpt-oss-120b-bf16")
	if d := draftingOf(a, nil); d.Drafter != "eagle3-gpt-oss-120b-bf16" || d.Method != "eagle3" {
		t.Errorf("EAGLE3 with a draft path: method %q drafter %q, want eagle3 and eagle3-gpt-oss-120b-bf16", d.Method, d.Drafter)
	}
}

// Without window layers, DefaultPoolConfigurator adds the draft layer count at
// the target's per-layer size (model_executor/pool_configurator.py:314-378@c4af57ff).
func TestEagleDefaultPoolChargesEachDraftLayerAtTheTargetWidth(t *testing.T) {
	h := newHost()
	h.oracleCase = "gptoss-b200-tp8-eagle3"
	const base = `model_path: m
tp_size: 8
page_size: 64
mem_fraction_static: 0.85
`
	s := specOf(t, base+`speculative_algorithm: EAGLE3
speculative_draft_model_path: org/draft
speculative_num_steps: 3
speculative_eagle_topk: 1
speculative_num_draft_tokens: 4
`)
	pool, err := h.Open(s)
	if err != nil {
		t.Fatal(err)
	}
	// A full-attention stack with the fake kernel's 100 KiB of KV per token.
	// At TP8 the target has two KV heads per rank and the draft has four.
	// The draft's feed-forward layers hold no KV.
	layer := func(id string, heads int) model.LayerKind {
		return model.LayerKind{ID: id, Nodes: []model.Node{{Op: model.OpAttention, HoldsEngineKV: model.Bool(true),
			AttentionKind: model.AttentionGQA, NumKVHeads: heads, HeadDim: 128}}}
	}
	pool.Graph = &model.Graph{
		LayerKinds: []model.LayerKind{
			layer("target", 16), layer("draft", 32),
			{ID: "mlp", Nodes: []model.Node{{Op: model.OpGEMM}}},
		},
		Stack:      model.Stack{Pattern: []string{"target"}, Repeat: 96},
		Speculator: &model.Speculator{Method: "eagle3", Stack: model.Stack{Pattern: []string{"draft", "mlp"}, Repeat: 2}},
	}
	m, err := MemoryOfPool(pool, s)
	if err != nil {
		t.Fatal(err)
	}
	const want = (96 + 2) * 1024
	wantTokens := m.AllocatableBytes / want / 64 * 64
	if m.PerTokenBytes != want || m.TokensPerRank != wantTokens {
		t.Errorf("default pool: %d B/token, %d tokens, want %d B/token and %d tokens",
			m.PerTokenBytes, m.TokensPerRank, want, wantTokens)
	}

	// An idle speculator in a checkpoint must not change the kernel's cell.
	pool.Graph.Stack.Repeat = 100
	plain, err := MemoryOfPool(pool, specOf(t, base))
	if err != nil {
		t.Fatal(err)
	}
	if plain.PerTokenBytes != 100*1024 {
		t.Errorf("without speculation: %d B/token, want the target's 100 KiB", plain.PerTokenBytes)
	}
}
