// Original to blis-sglang.

package lower

import (
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// sparsePrefillForm is the kernel a DSA model's (GlmMoeDsaForCausalLM, GLM-5) sparse prefill runs on under the
// resolved dsa_prefill_backend, as the plan states it to the cost model (nil backend: not stated, no form).
//
// flashmla_sparse on SM90 pads a rank's heads: required_padding is 64 below SM100 (dsa_backend.py:3398-3419
// at c4af57ff), so a rank with fewer heads computes 64. A bf16 cache takes this path
// (dsa_backend.py:5094-5096, "bf16 kv cache"); an fp8 cache takes flashmla_kv on Hopper
// (dsa_backend.py:5084-5093), a different kernel the traces do not time, so no pad is stated for it.
//
// trtllm on SM100 and SM103 with an fp8 cache is TRT-LLM-gen's fmhaSm100f StaticTokenSparse kernel (CI traces
// of GLM-5.2 on B200 and GB300: fmhaSm100fKernel_QkvE4m3...HQk576HV512...StaticTokenSparse...Q8 and Q16),
// which takes the rank's own heads and gathers the selected entries; its raw fp8 MLA record is 576 bytes
// (dsa_backend.py uses_raw_fp8_dsa_kv_layout).
func sparsePrefillForm(g *model.Graph, chip *hardware.Chip, record string, backend *string) ([]plan.HeadPad, bool) {
	if g.Global.Architecture != "GlmMoeDsaForCausalLM" || backend == nil || chip == nil {
		return nil, false
	}
	family, _ := chip.CapabilityMajor()
	switch {
	case family == 9 && *backend == "flashmla_sparse":
		return []plan.HeadPad{{Below: 64, Heads: 64}}, false
	case family >= 10 && family != 12 && *backend == "trtllm" && strings.HasPrefix(record, "fp8"):
		return nil, true
	}
	return nil, false
}
