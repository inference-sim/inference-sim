// Original to blis-vllm.

package lowering

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
)

// At the pin the mega-MoE kernels run on SM90 too, for MXFP4 and block-FP8 experts
// (check_deep_gemm_mega_moe_supported, vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:
// 213-241@3b3ffc97; flashinfer_moe_ep.py:51-61@3b3ffc97). No coefficient prices an SM90 mega-MoE
// kernel, so a DeepSeek-V4 family deployment that names one on an SM90 part is refused, naming the
// pin's SM90 support and the missing coefficient. Before, the refusal said the kernels need SM100,
// which vLLM no longer says. On SM100 the backend is accepted, as before.
func TestAMegaMoEBackendOnSM90IsRefusedForWantOfACoefficient(t *testing.T) {
	for _, backend := range []string{"deep_gemm_mega_moe", "flashinfer_moe_ep_cutedsl"} {
		set := vllmsettings.Settings{MoEBackend: backend}
		_, err := tryLower(t, where{"deepseek-v4.1-flash", "h200", "tp: 8, pp: 1, dp: 1, enable_expert_parallel: true"}, set)
		if err == nil || !strings.Contains(err.Error(), "(SM90)") || !strings.Contains(err.Error(), "no coefficient prices an SM90 mega-MoE kernel") {
			t.Errorf("%s on h200: err %v, want the SM90 refusal for want of a coefficient", backend, err)
		}
		if _, err := tryLower(t, where{"deepseek-v4.1-flash", "b200", "tp: 8, pp: 1, dp: 1, enable_expert_parallel: true"}, set); err != nil &&
			strings.Contains(err.Error(), "mega-MoE") {
			t.Errorf("%s on b200: refused, %v", backend, err)
		}
	}
}
