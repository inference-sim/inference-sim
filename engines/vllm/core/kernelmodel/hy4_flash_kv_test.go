package kernelmodel

import (
	"maps"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// openHy4Flash opens hy4-flash at TP tp on chip, with max_model_len stated when it is above zero
// and kv_cache_dtype when cacheDType is not empty.
func openHy4Flash(t *testing.T, chip string, tp, maxModelLen int, cacheDType string) (*Model, error) {
	t.Helper()
	body := "kind: Scenario\nname: v\nengine: {kind: vllm}\nmodel: hy4-flash\n" +
		"coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory]\n" +
		"cluster: {hardware: " + chip + ", nodes: 1, gpus_per_node: 8}\n---\nkind: Deployment\nname: v\npools:\n" +
		"  - role: colocated\n    nodes: 1\n    parallel: {tp: " + itoa(tp) + ", pp: 1, dp: 1, enable_expert_parallel: false}\n" +
		"    engine:\n      block_size: 64\n"
	if maxModelLen > 0 {
		body += "      max_model_len: " + itoa(maxModelLen) + "\n"
	}
	if cacheDType != "" {
		body += "      kv_cache_dtype: " + cacheDType + "\n"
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
// 512-token ring. Each of the 12 DSA layers stores one latent per token and one IndexPool
// key per four tokens (vllm/models/hy_v4_flash/common/indexpool_cache.py:108-145@3b3ffc97).
func TestHy4FlashWindowLayersAreSlidingWindowMLA(t *testing.T) {
	m, err := openHy4Flash(t, "h200", 4, 32768, "")
	if err != nil {
		t.Fatal(err)
	}
	checkHy4FlashKV(t, m, 1152)
}

func checkHy4FlashKV(t *testing.T, m *Model, latent int) {
	t.Helper()
	runs, err := m.KVLayers()
	if err != nil {
		t.Fatal(err)
	}
	got := map[KVLayerRun]int{}
	for _, r := range runs {
		count := r.Count
		r.Count = 0
		got[r] += count
	}
	want := map[KVLayerRun]int{
		{Spec: "mla", NumKVHeads: 1, HeadSize: latent, ElemBytes: 1, TokensPerState: 1}:                                    12,
		{Spec: "mla", NumKVHeads: 1, HeadSize: 132, ElemBytes: 1, TokensPerState: 4, BlockSize: 256}:                       12,
		{Spec: "sliding_window_mla", NumKVHeads: 1, HeadSize: latent, ElemBytes: 1, TokensPerState: 1, SlidingWindow: 512}: 30,
	}
	if !maps.Equal(got, want) {
		t.Errorf("layers by spec %+v, want %+v", got, want)
	}
	b, err := m.KVBudget()
	if err != nil {
		t.Fatal(err)
	}
	if want := int64(64 * 12 * (latent + 132/4)); b.PerBlockBytes != want {
		t.Errorf("%d bytes a block, want %d (the 12 DSA layers' latents and IndexPool keys)", b.PerBlockBytes, want)
	}
}

// The 64-key page spans 256 tokens. Keys and latents share a block table when their
// block sizes agree (vllm/models/hy_v4_flash/common/indexpool_cache.py:134-145,
// vllm/v1/core/kv_cache_planning.py:141-150,776-896@3b3ffc97).
func TestHy4FlashIndexPoolSharesLatentGroupAtEngineBlockSize(t *testing.T) {
	m, err := openHy4Flash(t, "h200", 4, 32768, "")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ blockSize, wantFull int }{
		{64, 2}, {128, 2}, {256, 1}, {512, 1},
	} {
		t.Run(itoa(tc.blockSize), func(t *testing.T) {
			e := m.engine
			e.BlockSize = tc.blockSize
			runs, err := kvLayersOf(m.graph, m.k.Deployment(), e, m.serving(""))
			if err != nil {
				t.Fatal(err)
			}
			layers := make([]vllm.KVLayerRun, len(runs))
			for i, r := range runs {
				layers[i] = vllm.KVLayerRun(r)
			}
			groups, err := vllm.KVGroupsWith(layers, kv.GroupOptions{BlockSize: tc.blockSize})
			if err != nil {
				t.Fatal(err)
			}
			full := 0
			for _, g := range groups {
				if g.Kind == kv.FullAttention {
					full++
				}
			}
			if full != tc.wantFull {
				t.Errorf("got %d full-attention groups, want %d", full, tc.wantFull)
			}
		})
	}
}

// A stage with just the first DSA layer still registers the keys before the latent
// (vllm/models/hy_v4_flash/nvidia/attention.py:167-180@3b3ffc97). A 512-token engine
// block holds two 64-key pages, so both runs use the engine's block size.
func TestHy4FlashDSAOnlyStageKeepsBothCaches(t *testing.T) {
	m, err := openHy4Flash(t, "h200", 4, 32768, "")
	if err != nil {
		t.Fatal(err)
	}
	g := *m.graph
	g.Stack = model.Stack{Prologue: g.Stack.Expand()[:1]}
	e := m.engine
	e.BlockSize = 512
	runs, err := kvLayersOf(&g, m.k.Deployment(), e, m.serving(""))
	if err != nil {
		t.Fatal(err)
	}
	if len(runs) != 2 || runs[0].Spec != "mla" || runs[0].HeadSize != 132 || runs[0].BlockSize != 0 ||
		runs[1].Spec != "mla" || runs[1].HeadSize != 1152 || runs[1].BlockSize != 0 {
		t.Errorf("got %+v, want an IndexPool key cache followed by a bf16 latent", runs)
	}
}

// At the checkpoint's 1M-token context, h100 TP8 holds one request's KV: about 14 GiB with the
// window layers as rings, which a full-length cache in every layer (47 GiB) would not fit.
func TestHy4FlashServesItsDefaultContextOnH100TP8(t *testing.T) {
	m, err := openHy4Flash(t, "h100", 8, 0, "")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Settings(); err != nil {
		t.Fatal(err)
	}
}

// vLLM serves fp8_ds_mla on Hy4-flash's window layers, as the model sets
// supports_fp8_ds_mla_sliding_window (vllm/models/hy_v4_flash/nvidia/attention.py:31-35@3b3ffc97),
// so every layer holds the 656 B packed record; nvfp4_ds_mla it refuses on a sliding-window MLA
// layer (vllm/model_executor/layers/attention/mla_attention.py:883-893@3b3ffc97).
func TestHy4FlashPackedCacheDTypes(t *testing.T) {
	m, err := openHy4Flash(t, "h200", 4, 32768, "fp8_ds_mla")
	if err != nil {
		t.Fatal(err)
	}
	checkHy4FlashKV(t, m, 656)
	if m, err = openHy4Flash(t, "b200", 2, 32768, "nvfp4_ds_mla"); err == nil {
		if _, err = m.KVLayers(); err == nil {
			t.Error("nvfp4_ds_mla on the window layers is accepted, want it refused as vLLM refuses it")
		}
	}
	if err != nil && !strings.Contains(err.Error(), "sliding-window MLA layer") {
		t.Errorf("nvfp4_ds_mla refused for %v, want vLLM's sliding-window refusal", err)
	}
}
