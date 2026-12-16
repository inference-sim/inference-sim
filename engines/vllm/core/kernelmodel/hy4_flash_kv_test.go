package kernelmodel

import (
	"os"
	"path/filepath"
	"testing"
)

// openHy4Flash opens hy4-flash at TP tp on chip, with max_model_len stated when it is above zero.
func openHy4Flash(t *testing.T, chip string, tp, maxModelLen int) (*Model, error) {
	t.Helper()
	body := "kind: Scenario\nname: v\nengine: {kind: vllm}\nmodel: hy4-flash\n" +
		"coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory]\n" +
		"cluster: {hardware: " + chip + ", nodes: 1, gpus_per_node: 8}\n---\nkind: Deployment\nname: v\npools:\n" +
		"  - role: colocated\n    nodes: 1\n    parallel: {tp: " + itoa(tp) + ", pp: 1, dp: 1, enable_expert_parallel: false}\n" +
		"    engine:\n      block_size: 64\n"
	if maxModelLen > 0 {
		body += "      max_model_len: " + itoa(maxModelLen) + "\n"
	}
	r := repos()
	r.Scenarios = t.TempDir()
	if err := os.WriteFile(filepath.Join(r.Scenarios, "v.yaml"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return Open("v.yaml", r)
}

// Hy4-flash's 30 window layers build MLAAttention with sliding_window set, which registers an
// MLAAttentionSpec under SlidingWindowManager (vllm/models/hy_v4_flash/nvidia/attention.py:196,
// vllm/model_executor/layers/attention/mla_attention.py:1756-1759@3b3ffc97), so they hold a
// 512-token ring, not the context. Only the 12 DSA layers' bf16 latent (576 x 2 B) grows with
// it, and a 64-token block is those 12 layers' pages.
func TestHy4FlashWindowLayersAreSlidingWindowMLA(t *testing.T) {
	m, err := openHy4Flash(t, "h200", 4, 32768)
	if err != nil {
		t.Fatal(err)
	}
	runs, err := m.KVLayers()
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]int{}
	for _, r := range runs {
		got[r.Spec] += r.Count
		if r.NumKVHeads != 1 || r.HeadSize != 1152 || r.ElemBytes != 1 {
			t.Errorf("%s run: %d head(s) of %d at %d B, want 1 of 1152 at 1 B", r.Spec, r.NumKVHeads, r.HeadSize, r.ElemBytes)
		}
		if w := map[string]int{"sliding_window_mla": 512}[r.Spec]; r.SlidingWindow != w {
			t.Errorf("%s run: window %d, want %d", r.Spec, r.SlidingWindow, w)
		}
	}
	if got["mla"] != 12 || got["sliding_window_mla"] != 30 || len(got) != 2 {
		t.Errorf("layers by spec %v, want 12 mla and 30 sliding_window_mla", got)
	}
	b, err := m.KVBudget()
	if err != nil {
		t.Fatal(err)
	}
	if want := int64(64 * 12 * 1152); b.PerBlockBytes != want {
		t.Errorf("%d bytes a block, want %d (the 12 DSA layers' latent)", b.PerBlockBytes, want)
	}
}

// At the checkpoint's 1M-token context, h100 TP8 holds one request's KV: about 14 GiB with the
// window layers as rings, which a full-length cache in every layer (47 GiB) would not fit.
func TestHy4FlashServesItsDefaultContextOnH100TP8(t *testing.T) {
	m, err := openHy4Flash(t, "h100", 8, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Settings(); err != nil {
		t.Fatal(err)
	}
}
