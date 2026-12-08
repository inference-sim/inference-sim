// Original to blis-vllm.

package kernelmodel

import (
	"fmt"
	"slices"
	"strings"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// skipSlidingWindowKV applies kv_cache_dtype_skip_layers [sliding_window] (vllm/config/cache.py:297
// @3b3ffc97) to the pool's KV layer runs. Every layer vLLM builds with a sliding window, the
// drafter's included, stores the model dtype (Attention.__init__ sets its kv_cache_dtype to "auto",
// model_executor/layers/attention/attention.py:333-347@3b3ffc97); every other attention layer stores the
// quantized cache dtype. The element widths are then stated on the runs.
//
// The block sizes follow vLLM's heterogeneous-dtype alignment. Platform.
// _align_heterogeneous_kv_block_size (platforms/interface.py:875-981) keeps the primary block size B
// when B x the quantized page already covers the skipped page at the smallest kernel block (true
// whenever the skipped page is at most B/kmin times the primary's, as BF16 over FP8 is at B >= 2 x
// kmin), and records the shared page B x primary page. A target sliding-window layer then takes the
// largest kernel block whose model-dtype page fits that shared page (get_kv_cache_config and
// _largest_kernel_block_within, attention/attention.py:106-155, 676-721@3b3ffc97): B x primary / skipped tokens, B/2 for
// BF16 over FP8. A drafter's window layer does not read the shared page (is_draft_layer) and keeps the
// engine's block, its page reconciled by unify as any other.
//
// What is not mapped is refused: a skip list of layer indices, a cache dtype other than fp8, a
// stated block whose half is not a kernel block, and a window backend whose largest kernel block
// within the shared page is below B/2, so that vLLM pads the window page (windowKernelBlock).
//
// family is the chip's compute-capability major and tp the tensor-parallel width: the window layers'
// backend offers its kernel blocks by them (windowKernelBlock).
func skipSlidingWindowKV(g *model.Graph, engine engineconfig.Engine, runs []KVLayerRun, family, tp int) ([]KVLayerRun, error) {
	if !slices.Contains(engine.KVCacheDTypeSkipLayers, "sliding_window") || len(runs) == 0 {
		return runs, nil
	}
	quant, err := attentionElemBytes(engine.CacheDType, g)
	if err != nil {
		return nil, err
	}
	auto, err := attentionElemBytes("auto", g)
	if err != nil {
		return nil, err
	}
	if quant == auto {
		return runs, nil
	}
	if quant != 1 || auto != 2 {
		return nil, fmt.Errorf("kv_cache_dtype_skip_layers with kv_cache_dtype %q over a %d-byte model dtype: only fp8 "+
			"beside bf16 is mapped (https://github.com/inference-sim/inference-sim/issues/2889)", engine.CacheDType, auto)
	}
	b := engine.BlockSize
	// The shared page holds B tokens of the primary; a BF16 window layer holds half as many. The
	// smallest kernel block of every GQA backend on these parts is 16 (FlashInfer _kernel_block_sizes,
	// flashinfer.py:678-700; FlashAttention MultipleOf(16), flash_attn.py:473-480).
	if b < 32 || b%32 != 0 {
		return nil, fmt.Errorf("kv_cache_dtype_skip_layers sliding_window at block_size %d: the window layers' block, "+
			"half of it, is not mapped below 16 or off a multiple of 16", b)
	}
	out := slices.Clone(runs)
	for i := range out {
		r := &out[i]
		switch r.Spec {
		case "full":
			r.ElemBytes = int(quant)
		case "sliding_window":
			r.ElemBytes = int(auto)
			if !r.Draft {
				budget := b * int(quant) / int(auto)
				if err := windowKernelBlock(g, engine, *r, family, tp, budget); err != nil {
					return nil, err
				}
				r.BlockSize = budget
			}
		default:
			return nil, fmt.Errorf("kv_cache_dtype_skip_layers beside a %s KV spec is not mapped", r.Spec)
		}
		if r.StateBytes != 0 {
			return nil, fmt.Errorf("kv_cache_dtype_skip_layers beside a stated cache entry is not mapped")
		}
	}
	return out, nil
}

// windowKernelBlock checks that a target window layer's block under the skip is the shared page's
// worth of its tokens, budget. vLLM gives the layer the largest kernel block of its backend whose
// page fits the shared page (_largest_kernel_block_within, model_executor/layers/attention/
// attention.py:106-157, 676-721@3b3ffc97), and pads the page up to the shared one. FlashAttention
// and Triton offer every multiple of 16 (flash_attn.py:473-480, triton_attn.py:345-346), so the block
// is budget. FlashInfer offers 16, 32 and 64, and 128 to 1024 only with large pages: on the SM100
// family, a per-rank query-to-KV head ratio above 1 that divides, head size 64, 128 or 256,
// use_trtllm_attention not false and no native multimodal prefix (_kernel_block_sizes,
// v1/attention/backends/flashinfer.py:678-700; can_use_trtllm_attention, vllm/utils/flashinfer.py:
// 923-931). Where that block is below budget, vLLM pads the window page (half of it wasted at 64 of
// 128 tokens), which is not mapped, so the run is refused rather than given the window layers twice
// their KV. An unstated backend is resolved by vLLM's selector; it is refused where the backends
// would answer differently.
func windowKernelBlock(g *model.Graph, engine engineconfig.Engine, r KVLayerRun, family, tp, budget int) error {
	any16 := budget / 16 * 16
	flashinfer := 0
	for _, s := range []int{16, 32, 64} {
		if s <= budget {
			flashinfer = s
		}
	}
	q := 0
	if g != nil {
		g.EachNode(func(_ string, n model.Node) {
			if q == 0 && n.Op == model.OpAttention && n.ReadsEngineKV() && n.AttentionKind == model.AttentionSWA {
				q = n.NumQHeads
			}
		})
	}
	qRank, kv := max(q/max(tp, 1), 1), max(r.NumKVHeads, 1)
	large := family == 10 && qRank/kv > 1 && qRank%kv == 0 && slices.Contains([]int{64, 128, 256}, r.HeadSize) &&
		(engine.UseTRTLLMAttention == nil || *engine.UseTRTLLMAttention)
	stated := strings.ToUpper(engine.AttentionBackend)
	if stated == "" {
		stated = strings.ToUpper(engine.AttentionConfigBackend)
	}
	multimodal := g != nil && g.Modality != "" && g.Modality != model.ModalityTextOnly
	if large && (stated != backendFlashInfer || !multimodal) {
		for _, s := range []int{128, 256, 512, 1024} {
			if s <= budget {
				flashinfer = s
			}
		}
	}
	var got int
	switch stated {
	case backendFlashAttn, backendTritonAttn:
		got = any16
	case backendFlashInfer:
		got = flashinfer
		if large && multimodal && budget > 64 {
			return fmt.Errorf("kv_cache_dtype_skip_layers sliding_window at block_size %d with attention_backend FLASHINFER "+
				"on a multimodal graph: whether FlashInfer serves its multimodal prefix natively, and so offers no kernel "+
				"block above 64 (_native_mm_prefix, v1/attention/backends/flashinfer.py:128-155@3b3ffc97), is not mapped "+
				"(https://github.com/inference-sim/inference-sim/issues/2889)", engine.BlockSize)
		}
	default:
		if flashinfer != any16 {
			return fmt.Errorf("kv_cache_dtype_skip_layers sliding_window at block_size %d with attention_backend %q: "+
				"FlashInfer would give the window layers a %d-token block and FlashAttention a %d-token one "+
				"(_largest_kernel_block_within, model_executor/layers/attention/attention.py:106-157@3b3ffc97), and the "+
				"backend vLLM selects is not resolved here; state attention_backend "+
				"(https://github.com/inference-sim/inference-sim/issues/2889)", engine.BlockSize, engine.AttentionBackend,
				flashinfer, any16)
		}
		got = flashinfer
	}
	if got != budget {
		return fmt.Errorf("kv_cache_dtype_skip_layers sliding_window at block_size %d: the window layers' %s backend runs "+
			"them at a %d-token block, below the %d tokens of the shared page, and vLLM pads each window page up to it "+
			"(_largest_kernel_block_within, model_executor/layers/attention/attention.py:106-157, 676-721; "+
			"_kernel_block_sizes, v1/attention/backends/flashinfer.py:678-700@3b3ffc97); a padded window page is not "+
			"mapped (https://github.com/inference-sim/inference-sim/issues/2889)", engine.BlockSize, stated, got, budget)
	}
	return nil
}

// The attention backends whose kernel blocks windowKernelBlock reads, as vLLM names them.
const (
	backendFlashInfer = "FLASHINFER"
	backendFlashAttn  = "FLASH_ATTN"
	backendTritonAttn = "TRITON_ATTN"
)
