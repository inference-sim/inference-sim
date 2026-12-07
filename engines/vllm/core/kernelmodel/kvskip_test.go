package kernelmodel

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	vllm "github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
)

// --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window on Ergo at TP4 (two KV heads a
// rank, head 128) and block 64: the 16 global layers store FP8 at 64 tokens a block, the 48 window
// layers BF16 at 32 tokens a block, and every page is the shared 64 x 512 B = 32 KiB a layer
// (Platform._align_heterogeneous_kv_block_size, vllm/platforms/interface.py:875-981; Attention.
// get_kv_cache_config, model_executor/layers/attention/attention.py:676-721@3b3ffc97). So the pool's
// block is the same 16 layers x 32 KiB as an all-FP8 cache's, and a window block holds half the
// tokens. A drafter's window layer keeps the engine block, at BF16.
func TestSkipSlidingWindowKVIsVLLMsMixedPage(t *testing.T) {
	d, err := DefaultData()
	if err != nil {
		t.Fatal(err)
	}
	g, err := d.Model("ergo")
	if err != nil {
		t.Fatal(err)
	}
	runs := []KVLayerRun{
		{Count: 3, Spec: "sliding_window", SlidingWindow: 512, NumKVHeads: 2, HeadSize: 128},
		{Count: 1, Spec: "full", NumKVHeads: 2, HeadSize: 128},
	}
	var all []KVLayerRun
	for range 16 {
		all = append(all, runs...)
	}
	eng := engineconfig.Engine{CacheDType: "fp8", KVCacheDTypeSkipLayers: []string{"sliding_window"}, BlockSize: 64}
	got, err := skipSlidingWindowKV(g, eng, all)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range got {
		switch r.Spec {
		case "full":
			if r.ElemBytes != 1 || r.BlockSize != 0 {
				t.Errorf("global layer: %d B an element at block %d, want FP8 at the engine's 64", r.ElemBytes, r.BlockSize)
			}
		case "sliding_window":
			if r.ElemBytes != 2 || r.BlockSize != 32 {
				t.Errorf("window layer: %d B an element at block %d, want BF16 at 32", r.ElemBytes, r.BlockSize)
			}
		}
	}
	vr := make([]vllm.KVLayerRun, len(got))
	for i, r := range got {
		vr[i] = vllm.KVLayerRun{Count: r.Count, Spec: r.Spec, SlidingWindow: r.SlidingWindow, NumKVHeads: r.NumKVHeads,
			HeadSize: r.HeadSize, BlockSize: r.BlockSize, ElemBytes: r.ElemBytes}
	}
	per, err := vllm.KVPoolBytesPerBlock(vr, false, 64, 0)
	if err != nil {
		t.Fatal(err)
	}
	if per != 16*64*2*2*128 {
		t.Errorf("pool block %d B, want 16 layers x 32 KiB = %d", per, 16*64*2*2*128)
	}
	layers, _ := vllm.KVLayers(vr)
	groups, err := kv.GroupLayers(layers, kv.GroupOptions{BlockSize: 64})
	if err != nil {
		t.Fatal(err)
	}
	for _, gr := range groups {
		want := 0
		if gr.Kind == kv.SlidingWindow {
			want = 32
		}
		if bs := gr.BlockSize; bs != want && !(want == 0 && bs == 64) {
			t.Errorf("group %+v: block %d, want %d", gr, bs, want)
		}
	}
	// A drafter's window layer keeps the engine block at BF16.
	dr, err := skipSlidingWindowKV(g, eng, []KVLayerRun{{Count: 5, Spec: "sliding_window", SlidingWindow: 32768, NumKVHeads: 2, HeadSize: 128, Draft: true}})
	if err != nil || dr[0].ElemBytes != 2 || dr[0].BlockSize != 0 {
		t.Errorf("drafter window layer: %+v, %v", dr, err)
	}
	// No skip list, or an unquantized cache: the runs are the ones given.
	for _, e := range []engineconfig.Engine{{CacheDType: "fp8", BlockSize: 64}, {KVCacheDTypeSkipLayers: []string{"sliding_window"}, BlockSize: 64}} {
		if out, _ := skipSlidingWindowKV(g, e, runs); out[0].ElemBytes != 0 || out[0].BlockSize != 0 {
			t.Errorf("%+v: the runs changed: %+v", e, out)
		}
	}
}
