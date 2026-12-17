package kernelmodel

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	vllm "github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/scenario"
	latencykernel "github.com/inference-sim/inference-sim/substrate/kernel"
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
	got, err := skipSlidingWindowKV(g, eng, all, 10, 4)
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
		if bs := gr.BlockSize; bs != want && (want != 0 || bs != 64) {
			t.Errorf("group %+v: block %d, want %d", gr, bs, want)
		}
	}
	// A drafter's window layer keeps the engine block at BF16.
	dr, err := skipSlidingWindowKV(g, eng, []KVLayerRun{{Count: 5, Spec: "sliding_window", SlidingWindow: 32768, NumKVHeads: 2, HeadSize: 128, Draft: true}}, 10, 4)
	if err != nil || dr[0].ElemBytes != 2 || dr[0].BlockSize != 0 {
		t.Errorf("drafter window layer: %+v, %v", dr, err)
	}
	// No skip list, or an unquantized cache: the runs are the ones given.
	for _, e := range []engineconfig.Engine{{CacheDType: "fp8", BlockSize: 64}, {KVCacheDTypeSkipLayers: []string{"sliding_window"}, BlockSize: 64}} {
		if out, _ := skipSlidingWindowKV(g, e, runs, 10, 4); out[0].ElemBytes != 0 || out[0].BlockSize != 0 {
			t.Errorf("%+v: the runs changed: %+v", e, out)
		}
	}
}

// The window layer's block is the largest kernel block of its backend within the shared page
// (_largest_kernel_block_within, model_executor/layers/attention/attention.py:106-157, 676-721@3b3ffc97).
// At block 256 that page holds 128 BF16 tokens: FlashAttention offers every multiple of 16
// (flash_attn.py:473-480) and FlashInfer with large pages 128 (flashinfer.py:678-700), so the window
// block is 128; FlashInfer without large pages (use_trtllm_attention false, or off SM100) offers 64 at
// most, and vLLM pads a 64-token window page to the shared page, which is refused, not priced at 128.
// At block 64 every backend agrees on 32. An unstated backend is refused only where they differ.
func TestSkipSlidingWindowBlockIsTheBackendsKernelBlock(t *testing.T) {
	d, err := DefaultData()
	if err != nil {
		t.Fatal(err)
	}
	g, err := d.Model("ergo")
	if err != nil {
		t.Fatal(err)
	}
	runs := []KVLayerRun{{Count: 3, Spec: "sliding_window", SlidingWindow: 512, NumKVHeads: 2, HeadSize: 128},
		{Count: 1, Spec: "full", NumKVHeads: 2, HeadSize: 128}}
	off := false
	for _, c := range []struct {
		name    string
		backend string
		trtllm  *bool
		family  int
		block   int
		want    int // the window block; 0 refused
	}{
		{"flashinfer, large pages", "FLASHINFER", nil, 10, 256, 128},
		{"flashinfer, use_trtllm_attention false", "FLASHINFER", &off, 10, 256, 0},
		{"flashinfer on sm90", "FLASHINFER", nil, 9, 256, 0},
		{"flash_attn on sm90", "FLASH_ATTN", nil, 9, 256, 128},
		{"unstated on sm100", "", nil, 10, 256, 128},
		{"unstated on sm90", "", nil, 9, 256, 0},
		{"flashinfer, use_trtllm_attention false, block 64", "FLASHINFER", &off, 10, 64, 32},
		{"unstated on sm90, block 128", "", nil, 9, 128, 64},
	} {
		eng := engineconfig.Engine{CacheDType: "fp8", KVCacheDTypeSkipLayers: []string{"sliding_window"}, BlockSize: c.block,
			AttentionBackend: c.backend, UseTRTLLMAttention: c.trtllm}
		got, err := skipSlidingWindowKV(g, eng, runs, c.family, 4)
		switch {
		case c.want == 0 && err == nil:
			t.Errorf("%s: window block %d, want refused (vLLM pads the window page)", c.name, got[0].BlockSize)
		case c.want != 0 && err != nil:
			t.Errorf("%s: %v", c.name, err)
		case c.want != 0 && got[0].BlockSize != c.want:
			t.Errorf("%s: window block %d, want %d", c.name, got[0].BlockSize, c.want)
		}
	}
}

// With kv_cache_dtype_skip_layers the platform raises the primary block until its FP8 page covers a
// BF16 window page at the smallest kernel block, 16 (Platform._align_heterogeneous_kv_block_size,
// vllm/platforms/interface.py:951-975@3b3ffc97): block_size 16 becomes 16 x cdiv(2 x 16, 16) = 32, and
// the window layers run at 16. A block of 32 or more is kept.
func TestSkipSlidingWindowRaisesABlockOf16To32(t *testing.T) {
	d, err := DefaultData()
	if err != nil {
		t.Fatal(err)
	}
	g, err := d.Model("ergo")
	if err != nil {
		t.Fatal(err)
	}
	in := latencykernel.Inputs{Scenario: &scenario.Scenario{Engine: &scenario.Engine{Kind: "vllm", Version: upstream.Version}},
		Deployment: &deployment.Deployment{Pools: []deployment.Pool{{}}},
		Chip:       &hardware.Chip{MemoryGiB: 186, ComputeCapability: "10.0"}, Model: g}
	skip := []string{"sliding_window"}
	for _, c := range []struct {
		e    engineconfig.Engine
		want int
	}{
		{engineconfig.Engine{CacheDType: "fp8", KVCacheDTypeSkipLayers: skip, BlockSize: 16}, 32},
		{engineconfig.Engine{CacheDType: "fp8", KVCacheDTypeSkipLayers: skip, BlockSize: 32}, 32},
		{engineconfig.Engine{CacheDType: "fp8", KVCacheDTypeSkipLayers: skip, BlockSize: 64}, 64},
		{engineconfig.Engine{CacheDType: "fp8", BlockSize: 16}, 16},
	} {
		r := resolveEngine(in, c.e)
		if r.engine.BlockSize != c.want {
			t.Errorf("block_size %d, skip %v: resolved %d, want %d", c.e.BlockSize, c.e.KVCacheDTypeSkipLayers, r.engine.BlockSize, c.want)
		}
		if r.engine.BlockSize != c.e.BlockSize && r.sources["block_size"] == vllm.SourceStated {
			t.Errorf("block_size %d: a raised block_size is reported as stated", c.e.BlockSize)
		}
		runs := []KVLayerRun{{Count: 3, Spec: "sliding_window", SlidingWindow: 512, NumKVHeads: 2, HeadSize: 128},
			{Count: 1, Spec: "full", NumKVHeads: 2, HeadSize: 128}}
		if _, err := skipSlidingWindowKV(g, r.engine, runs, 10, 4); err != nil {
			t.Errorf("block_size %d: %v", c.e.BlockSize, err)
		}
	}
}
