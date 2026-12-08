// Original to blis-vllm.

package kernelmodel

import (
	"fmt"
	"slices"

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
// What is not mapped is refused: a skip list of layer indices, a cache dtype other than fp8, and a
// stated block whose half is not a kernel block.
func skipSlidingWindowKV(g *model.Graph, engine engineconfig.Engine, runs []KVLayerRun) ([]KVLayerRun, error) {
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
				r.BlockSize = b * int(quant) / int(auto)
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
