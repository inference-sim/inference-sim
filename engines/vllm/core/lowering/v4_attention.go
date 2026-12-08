// Original to blis-vllm.

package lowering

import (
	"errors"
	"fmt"
	"slices"

	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
)

// The attention classes the DeepSeek-V4 family builds its sparse-MLA layers with, by vLLM's names.
const (
	v4FlashMLA         = "DeepseekV4FlashMLAAttention"
	v4MegaAttn         = "DeepseekV4MegaAttnAttention"
	v4FlashInferMLA    = "DeepseekV4FlashInferMLAAttention"
	v4FlashInferSM120  = "DeepseekV4FlashInferSM120Attention"
	v41HopperAttention = "DeepseekV41HopperAttention"
	v41AmpereAttention = "DeepseekV41AmpereAttention"
)

// v4AttentionKind is the attention class a DeepSeek-V4-family sparse-MLA layer is built with for the
// stated backend, and the one it is built with when none is stated: the generic selector does not build
// these layers, the model's own _select_dsv4_attn_cls does from attention_config.backend
// (vllm/models/deepseek_v41/nvidia/model.py:226-307@3b3ffc97 for V4.1, vllm/models/deepseek_v4/nvidia/model.py:545-576
// for V4, both @3b3ffc97), or refuses with its own message. A stated backend that names none of the
// classes' choices falls through to the default, as vLLM's code does. Mega attention is the SM100 V4.1
// default with no LoRA where it serves the layout; whether it does is the rules pack's resolution of the
// cache record (nvfp4_ds_mla is mega attention's, CacheDTypeResolutions), the choice the lowering prices.
func v4AttentionKind(arch, backend string, c lowerContext, lora bool, in Input) (attnLayerKind, error) {
	family := c.family
	pcp := c.pool.Parallel.PCP
	tp := max(c.pool.Parallel.TP, 1)
	mega := family == 10 && !lora && in.Rules.ResolveCacheDType(arch, family, tp, "auto") == "nvfp4_ds_mla"
	pick := v41AttentionClass
	if arch != enginefacts.ArchDeepseekV41 {
		pick = v4AttentionClass
	}
	runs, err := pick(backend, family, pcp, lora, mega)
	if err != nil {
		return attnLayerKind{}, err
	}
	if runs == v4MegaAttn && backend != "" {
		if err := megaAttnServes(family, tp); err != nil {
			return attnLayerKind{}, err
		}
	}
	auto, _ := pick("", family, pcp, lora, mega)
	return attnLayerKind{Stated: backend, Runs: runs, Auto: auto}, nil
}

// v41AttentionClass is DeepSeek-V4.1's _select_dsv4_attn_cls (vllm/models/deepseek_v41/nvidia/model.py:226-307@3b3ffc97).
func v41AttentionClass(backend string, family, pcp int, lora, mega bool) (string, error) {
	if family == 8 {
		if backend != "" || pcp > 1 {
			return "", errors.New("DeepSeek-V4.1 on SM80 runs its own sparse-MLA kernels: it takes " + //nolint:staticcheck // vLLM's message, verbatim
				"no attention backend choice and no prefill context parallelism.")
		}
		return v41AmpereAttention, nil
	}
	flashMLA := []string{"FLASHMLA_SPARSE", "FLASHMLA_SPARSE_DSV4", "FLASHMLA_SPARSE_DSV41"}
	if pcp > 1 {
		if backend != "" && !slices.Contains(flashMLA, backend) {
			return "", errors.New("DeepSeek-V4.1 PCP requires FlashMLA sparse attention.") //nolint:staticcheck // vLLM's message, verbatim
		}
		return v4FlashMLA, nil
	}
	if backend == "" && family == 9 {
		return v41HopperAttention, nil
	}
	switch {
	case backend == "FLASHINFER_MLA_SPARSE" || backend == "FLASHINFER_MLA_SPARSE_SM120":
		return "", errors.New(backend + " is not a DeepSeek V4.1 attention backend. " + //nolint:staticcheck // vLLM's message, verbatim
			"Use FLASHINFER_MLA_SPARSE_DSV41 for DeepSeek V4.1 FlashInfer sparse MLA.")
	case backend == "FLASHINFER_MLA_SPARSE_DSV4" || backend == "FLASHINFER_MLA_SPARSE_DSV41":
		if family == 12 {
			return v4FlashInferSM120, nil
		}
		return v4FlashInferMLA, nil
	case backend == "FLASHMLA_MEGA_ATTN_DSV41":
		if lora {
			return v4FlashMLA, nil
		}
		return v4MegaAttn, nil
	case slices.Contains(flashMLA, backend):
		return v4FlashMLA, nil
	}
	if family == 12 {
		return v4FlashInferSM120, nil
	}
	if mega {
		return v4MegaAttn, nil
	}
	return v4FlashMLA, nil
}

// v4AttentionClass is DeepSeek-V4's _select_dsv4_attn_cls (vllm/models/deepseek_v4/nvidia/model.py:545-576@3b3ffc97).
func v4AttentionClass(backend string, family, _ int, _, _ bool) (string, error) {
	switch backend {
	case "FLASHINFER_MLA_SPARSE", "FLASHINFER_MLA_SPARSE_SM120":
		return "", errors.New(backend + " is not a DeepSeek V4 attention backend. " + //nolint:staticcheck // vLLM's message, verbatim
			"Use FLASHINFER_MLA_SPARSE_DSV4 for DeepSeek V4 FlashInfer sparse MLA.")
	case "FLASHINFER_MLA_SPARSE_DSV4":
		if family == 12 {
			return v4FlashInferSM120, nil
		}
		return v4FlashInferMLA, nil
	case "FLASHMLA_SPARSE", "FLASHMLA_SPARSE_DSV4":
		return v4FlashMLA, nil
	}
	if family == 12 {
		return v4FlashInferSM120, nil
	}
	return v4FlashMLA, nil
}

// v41OGroups and v41Heads are DeepSeek-V4.1-Flash's o_groups and num_attention_heads (its config.json,
// substrate/catalog/models/deepseek-v4.1-flash), and wvGroupSize mega attention's heads per wo_a group
// (WV_GROUP_SIZE, vllm/models/deepseek_v41/common/ops/fused_layout.py:20@3b3ffc97).
const (
	v41OGroups  = 8
	v41Heads    = 64
	wvGroupSize = 8
)

// megaAttnServes is what a stated FLASHMLA_MEGA_ATTN_DSV41 needs. vLLM builds the class without asking
// is_available_for when the backend is stated (_select_dsv4_attn_cls), and its __init__ raises where the
// local head count is not a multiple of WV_GROUP_SIZE or the heads per wo_a group are not WV_GROUP_SIZE
// (DeepseekV4MegaAttnAttention.__init__, vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py:214-226@3b3ffc97;
// the message begins with the layer's prefix). The kernel is SM100's (is_flashmla_mega_attn_supported,
// :191-212): off SM100 vLLM has no message of its own before the kernel fails, so it is refused by name.
// Mega attention is an attention class, not a MoE backend: it does not need MegaMoE.
func megaAttnServes(family, tp int) error {
	heads, groups := v41Heads/max(tp, 1), v41OGroups/max(tp, 1)
	if heads%wvGroupSize != 0 {
		return fmt.Errorf("model.layers.0.attn: mega attention needs the local head count (%d) to be a multiple of %d.", //nolint:staticcheck // vLLM's message, verbatim but for the layer prefix
			heads, wvGroupSize)
	}
	if groups == 0 || heads/groups != wvGroupSize {
		return fmt.Errorf("model.layers.0.attn: mega attention needs %d heads per wo_a group.", wvGroupSize) //nolint:staticcheck // vLLM's message, verbatim but for the layer prefix
	}
	if family != 10 {
		return fmt.Errorf("attention_backend FLASHMLA_MEGA_ATTN_DSV41 off SM100: the FlashMLA mega-attention kernel " +
			"runs on SM100 only (is_flashmla_mega_attn_supported, vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py:191-212@3b3ffc97), " +
			"and vLLM raises no message of its own before the kernel fails, so this is not modelled " +
			"(https://github.com/inference-sim/inference-sim/issues/2627)")
	}
	return nil
}
