// Original to blis-vllm.

package lowering

import (
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// sparsePrefillForm is the kernel a DSA model's (GlmMoeDsaForCausalLM, GLM-5) sparse prefill runs on, as the
// plan states it to the cost model: the head pad of FlashMLA's sparse kernels on SM90, and the gather form of
// TRT-LLM-gen's sparse kernel on SM100 and SM103.
//
// SM90, fp8 cache only (vllm/v1/attention/backends/mla/flashmla_sparse.py:66-76, 97-104, 486-488@3b3ffc97): with
// fewer than MIN_HEADS_FOR_BF16_PREFILL = 32 heads a rank it runs the FP8 decode kernel for prefill too
// (fp8_use_mixed_batch), whose heads pad to 64 (_compute_fp8_decode_padded_heads, flashmla_sparse.py:807-810@3b3ffc97); with 32 and more
// it runs the BF16 prefill kernel, "which requires padding the number of heads to 128". A bf16 or auto cache
// takes FLASH_ATTN_MLA_SPARSE, first in the SM90 priority (platforms/cuda.py:138-153@3b3ffc97) and the backend that
// serves cache dtype auto, float16 and bfloat16 (flashattn_mla_sparse.py:41-47@3b3ffc97), which pads nothing.
//
// SM100 and SM103, fp8 cache only: vLLM picks FLASHINFER_MLA_SPARSE for a quantized cache
// (platforms/cuda.py:96-104@3b3ffc97), whose TP-only path is TRT-LLM-gen's fmhaSm100f StaticTokenSparse kernel
// (flashinfer_mla_sparse.py use_prims_ts); under decode context parallelism "auto" takes prims_ts
// (flashinfer_mla_sparse.py:505-520@3b3ffc97), a different kernel. A bf16 cache runs FA4 or FlashMLA (cuda.py:105-118@3b3ffc97).
func sparsePrefillForm(g *model.Graph, chip hardware.Chip, record string, dcp int) ([]plan.HeadPad, bool) {
	if g.Global.Architecture != "GlmMoeDsaForCausalLM" || !strings.HasPrefix(record, "fp8") {
		return nil, false
	}
	family, _ := chip.CapabilityMajor()
	switch {
	case family == 9:
		return []plan.HeadPad{{Below: 32, Heads: 64}, {Heads: 128}}, false
	case family >= 10 && family != 12:
		return nil, dcp <= 1
	}
	return nil, false
}
