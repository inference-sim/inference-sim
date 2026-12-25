// Original to blis-vllm.

package kv

import "testing"

// Isolate Hy4-flash's 42 latents, excluding the separate IndexPool keys: 12 DSA layers and 30 window
// layers, each the same latent under SlidingWindowManager with a 512-token window
// (vllm/model_executor/layers/attention/mla_attention.py:1756-1759@3b3ffc97). Their pages are equal,
// so vLLM's uniform-page grouping forms one full-attention group of the 12 and three window groups
// of 10, and a block is 12 layers' pages.
func TestPlainSlidingWindowMLAGroupsByUniformPages(t *testing.T) {
	var layers []Layer
	for i := 0; i < 42; i++ {
		l := Layer{Spec: LayerMLA, KVHeads: 1, HeadSize: 1152, ElemBytes: 1}
		if i >= 12 {
			l.Spec, l.Window = LayerSlidingWindowMLA, 512
		}
		layers = append(layers, l)
	}
	groups, members, err := groupLayers(layers, GroupOptions{BlockSize: 64})
	if err != nil {
		t.Fatal(err)
	}
	var full, window int
	for i, g := range groups {
		switch {
		case g.Kind == FullAttention && len(members[i]) == 12:
			full++
		case g.Kind == SlidingWindowMLA && g.Window == 512 && len(members[i]) == 10:
			window++
		default:
			t.Errorf("group %d: %+v of %d layers", i, g, len(members[i]))
		}
	}
	if full != 1 || window != 3 {
		t.Errorf("%d full and %d window groups, want 1 and 3", full, window)
	}
	b, err := PoolBytesPerBlock(layers, GroupOptions{}, 64)
	if err != nil {
		t.Fatal(err)
	}
	if want := int64(12 * 64 * 1152); b != want {
		t.Errorf("%d bytes a block, want %d", b, want)
	}
}
