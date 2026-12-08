// Original to blis-vllm.

package lowering

import (
	"strings"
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
		{"off, page 128", &off, 128, "fp8", false, false, true},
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
	on := true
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

// attention_backend is accepted where it names the backend vLLM's priority list puts first for the
// part (vllm/platforms/cuda.py:154-179@3b3ffc97): FLASHINFER on SM100, FLASH_ATTN on SM90; another
// is refused. The draft's backend may be FLASH_ATTN (the non-causal choice) or, on SM100, FLASHINFER.
func TestAStatedAttentionBackendIsTheDefaultSelection(t *testing.T) {
	gb200 := where{"ergo", "gb200-nvl72", "tp: 4, pp: 1, dp: 2, enable_expert_parallel: true"}
	h200 := where{"ergo", "h200", "tp: 4, pp: 1, dp: 2, enable_expert_parallel: true"}
	for _, c := range []struct {
		name string
		at   where
		s    vllmsettings.Settings
		ok   bool
	}{
		{"FLASHINFER on gb200", gb200, vllmsettings.Settings{AttentionBackend: "FLASHINFER"}, true},
		{"FLASH_ATTN on gb200", gb200, vllmsettings.Settings{AttentionBackend: "FLASH_ATTN"}, false},
		{"FLASH_ATTN on h200", h200, vllmsettings.Settings{AttentionBackend: "FLASH_ATTN"}, true},
		{"FLASHINFER on h200", h200, vllmsettings.Settings{AttentionBackend: "FLASHINFER"}, false},
		{"TRITON_ATTN on gb200", gb200, vllmsettings.Settings{AttentionBackend: "TRITON_ATTN"}, false},
		{"draft FLASH_ATTN on gb200", gb200, vllmsettings.Settings{Speculative: &vllmsettings.Speculative{
			Method: "dspark", NumSpecTokens: 8, AttentionBackend: "FLASH_ATTN"}}, true},
		{"draft TRITON_ATTN on gb200", gb200, vllmsettings.Settings{Speculative: &vllmsettings.Speculative{
			Method: "dspark", NumSpecTokens: 8, AttentionBackend: "TRITON_ATTN"}}, false},
	} {
		_, err := tryLower(t, c.at, c.s)
		if c.ok && err != nil {
			t.Errorf("%s: %v", c.name, err)
		}
		if !c.ok && (err == nil || !strings.Contains(err.Error(), "attention_backend")) {
			t.Errorf("%s: %v, want a refusal naming attention_backend", c.name, err)
		}
	}
}
