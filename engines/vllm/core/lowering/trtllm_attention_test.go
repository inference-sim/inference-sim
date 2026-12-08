// Original to blis-vllm.

package lowering

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// trtllmPrefill is vLLM's use_trtllm_attention for a prefill on SM100 (vllm/utils/flashinfer.py:934-1028,
// v1/attention/backends/flashinfer.py:1916-1932@3b3ffc97): forced on, a quantized query or sinks run
// trtllm-gen; auto-detect runs it only for an unquantized ("auto") cache; forced off never; a page of
// 128 tokens or more forces it.
func TestTRTLLMPrefillIsVLLMsSelection(t *testing.T) {
	on, off := true, false
	for _, c := range []struct {
		name  string
		force *bool
		page  int
		cache string
		qFP8  bool
		sinks bool
		want  bool
	}{
		{"auto, bf16 cache", nil, 64, "auto", false, false, true},
		{"auto, fp8 cache, query fp8", nil, 64, "fp8", true, false, true},
		{"auto, fp8 cache, query bf16 (disable_flashinfer_q_quantization)", nil, 64, "fp8", false, false, false},
		{"forced, fp8 cache, query bf16", &on, 64, "fp8", false, false, true},
		{"forced, bf16 cache", &on, 64, "auto", false, false, true},
		{"off, bf16 cache", &off, 64, "auto", false, false, false},
		{"off, query fp8", &off, 64, "fp8", true, false, false},
		{"auto, sinks", nil, 64, "fp8", false, true, true},
		// Forced off, FlashInfer offers no kernel block of 128 or more (_kernel_block_sizes needs
		// can_use_trtllm_attention, which is false when use_trtllm_attention is,
		// v1/attention/backends/flashinfer.py:686-699, vllm/utils/flashinfer.py:927-928@3b3ffc97), so an
		// engine block of 128 runs on 64-token kernel pages (select_common_block_size,
		// vllm/v1/worker/utils.py:535-592) and nothing forces trtllm-gen: the sliding-window layer's
		// page of B/2 under kv_cache_dtype_skip_layers and the global layer's page of B alike.
		{"off, engine block 128", &off, 128, "fp8", false, false, false},
		{"off, engine block 256, bf16 cache", &off, 256, "auto", false, false, false},
		{"auto, page 128, fp8 cache, query bf16", nil, 128, "fp8", false, false, true},
	} {
		if got := trtllmPrefill(c.force, c.page, c.cache, c.qFP8, c.sinks); got != c.want {
			t.Errorf("%s: trtllm-gen prefill %t, want %t", c.name, got, c.want)
		}
	}
}

// Ergo on GB200 (SM100) with an fp8 cache that skips the sliding-window layers, as the recipe serves
// it (recipes/models/Amazon-FMR/Ergo.yaml@3b3ffc97: use_trtllm_attention and
// disable_flashinfer_q_quantization): FlashInfer runs trtllm-gen for the prefill of all 64 layers,
// the 48 sliding-window layers on a bf16 cache and the 16 global ones on fp8, and the plan states
// that kernel for each, keyed to the pinned FlashInfer build. With the query quantization disabled
// and use_trtllm_attention left to auto-detect, the global layers run FlashInfer's own prefill and
// only the sliding-window layers are stated. Nothing is stated when no knob is set, on H200 (no
// trtllm-gen prefill on SM90), or under decode context parallelism.
func TestErgoPrefillStatesTheTRTLLMKernelPerLayer(t *testing.T) {
	gb200 := where{"ergo", "gb200-nvl72", "tp: 4, pp: 1, dp: 2, enable_expert_parallel: true"}
	on, off := true, false
	skip := []string{"sliding_window"}
	count := func(l *plan.Lowered) map[plan.Dtype]int {
		n := map[plan.Dtype]int{}
		for _, ll := range l.Plan.Layers {
			if ll.Primitive != plan.PrimAttentionPrefill {
				continue
			}
			if ll.KernelImpl.Variant != trtllmPrefillKernel || ll.KernelImpl.CodeHash == "" {
				t.Errorf("layer %d states %+v, want the pinned build of %s", ll.Layer, ll.KernelImpl, trtllmPrefillKernel)
			}
			n[ll.Shape.Dtype]++
		}
		return n
	}
	for _, c := range []struct {
		name      string
		at        where
		s         vllmsettings.Settings
		bf16, fp8 int
	}{
		{"recipe", gb200, vllmsettings.Settings{CacheDType: "fp8", KVCacheDTypeSkipLayers: skip, BlockSize: 64,
			UseTRTLLMAttention: &on, DisableFlashInferQQuantization: true}, 48, 16},
		{"forced, every layer fp8", gb200, vllmsettings.Settings{CacheDType: "fp8", BlockSize: 64, UseTRTLLMAttention: &on}, 0, 64},
		{"auto, query bf16", gb200, vllmsettings.Settings{CacheDType: "fp8", KVCacheDTypeSkipLayers: skip, BlockSize: 64,
			DisableFlashInferQQuantization: true}, 48, 0},
		{"forced off, block 128", gb200, vllmsettings.Settings{CacheDType: "fp8", KVCacheDTypeSkipLayers: skip, BlockSize: 128,
			UseTRTLLMAttention: &off}, 0, 0},
		{"no knob", gb200, vllmsettings.Settings{CacheDType: "fp8", KVCacheDTypeSkipLayers: skip, BlockSize: 64}, 0, 0},
		{"h200", where{"ergo", "h200", "tp: 4, pp: 1, dp: 2, enable_expert_parallel: true"},
			vllmsettings.Settings{UseTRTLLMAttention: &on}, 0, 0},
	} {
		l := lowered(t, c.at, c.s)
		got := count(l)
		if got["bf16"] != c.bf16 || got["fp8"] != c.fp8 || len(got) > 2 {
			t.Errorf("%s: prefill kernels stated on %v, want %d bf16 and %d fp8 layers", c.name, got, c.bf16, c.fp8)
		}
		if _, ok := noted(l, "trtllm_prefill_kernel"); ok != (c.bf16+c.fp8 > 0) {
			t.Errorf("%s: trtllm_prefill_kernel noted %t", c.name, ok)
		}
	}
}
