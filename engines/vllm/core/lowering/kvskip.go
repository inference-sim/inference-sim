// Original to blis-vllm.

package lowering

import (
	"slices"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// skippedSlidingWindowBytes is the KV element width of a sliding-window layer under
// kv_cache_dtype_skip_layers [sliding_window] (vllm/config/cache.py:297@3b3ffc97): Attention.__init__
// sets such a layer's kv_cache_dtype to "auto" (model_executor/layers/attention/attention.py:333-347@3b3ffc97),
// so it stores the model dtype while the other layers store the quantized one. 0 when nothing is
// skipped, or the cache is not quantized (then every layer is the model dtype already).
func skippedSlidingWindowBytes(eng vllmsettings.Settings, served model.DType) float64 {
	if !slices.Contains(eng.KVCacheDTypeSkipLayers, "sliding_window") {
		return 0
	}
	auto := cacheDTypeBytes("auto", served)
	if cacheDTypeBytes(eng.CacheDType, served) == auto {
		return 0
	}
	return auto
}
