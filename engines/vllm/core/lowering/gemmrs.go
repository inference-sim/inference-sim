// Original to blis-vllm.

package lowering

import (
	"fmt"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// gemmRSIgnoredBy are architectures whose model code at the pin does not read VLLM_ENABLE_GEMM_RS, so
// the variable changes nothing for them: only vllm/models/minimax_m3/nvidia/model.py:243,
// vllm/models/kimi_k3/nvidia/model.py:209@3b3ffc97 (and its specialized decode runtime, __init__.py:158) and
// vllm/models/deepseek_v41/nvidia/model.py:349@3b3ffc97 read it, each to fuse a GEMM with its
// reduce-scatter under sequence parallelism. The Ergo recipe states it
// (recipes/models/Amazon-FMR/Ergo.yaml@3b3ffc97); vllm/models/ergo does not read it.
var gemmRSIgnoredBy = map[string]bool{"ErgoForCausalLM": true}

// checkGEMMRS takes VLLM_ENABLE_GEMM_RS for a model whose code does not read it, where it changes
// nothing, and refuses it for any other: the fused GEMM + reduce-scatter those models run is not
// priced.
func checkGEMMRS(eng vllmsettings.Settings, g *model.Graph) error {
	if eng.GEMMRS == "" || gemmRSIgnoredBy[g.Global.Architecture] {
		return nil
	}
	return fmt.Errorf("env VLLM_ENABLE_GEMM_RS is read by the MiniMax-M3, Kimi-K3 and DeepSeek-V4.1 model files "+
		"(vllm/models/*/nvidia/model.py@3b3ffc97) to fuse a GEMM with its reduce-scatter, which is not priced; it is "+
		"taken only for a model whose code does not read it (%s is not one modelled so) "+
		"(https://github.com/inference-sim/inference-sim/issues/2627)", g.Global.Architecture)
}
