// Original to blis-vllm.

package lowering

import (
	"errors"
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
// (vllm/models/deepseek_v41/nvidia/model.py:226-307 for V4.1, vllm/models/deepseek_v4/nvidia/model.py:545-576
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
