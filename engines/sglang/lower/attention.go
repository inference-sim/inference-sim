// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/layers/attention/attention_registry.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package lower

import "github.com/inference-sim/inference-sim/engines/sglang/config"

// CheckAttentionBackends applies the CUDA builders' checks after ServerArgs resolution.
// An SSM skips attention. A split backend builds decode first, then prefill
// (python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py:92-102,216-230,278-284@c4af57ff).
func CheckAttentionBackends(a *config.ServerArgs, attentionArch string, major int) error {
	if attentionArch == "SSM" {
		return nil
	}
	prefill, decode := AttentionBackends(a)
	mla := attentionArch == "MLA" // python/sglang/srt/model_executor/model_runner.py:434@c4af57ff
	if err := checkAttentionBackend(decode, mla, major); err != nil {
		return err
	}
	if prefill != decode {
		return checkAttentionBackend(prefill, mla, major)
	}
	return nil
}

// python/sglang/srt/layers/attention/attention_registry.py:114-117,292-302,340-343@c4af57ff.
func checkAttentionBackend(backend string, mla bool, major int) error {
	const registry = "sglang/srt/layers/attention/attention_registry.py:"
	switch backend {
	case "fa3":
		supported := major == 8 && !mla || major == 9
		if !supported {
			return &config.UpstreamRefusal{Site: registry + "create_flashattention_v3_backend",
				Message: "FlashAttention v3 Backend requires SM>=80 and SM<=90. Please use `--attention-backend flashinfer`."}
		}
	case "trtllm_mha":
		if mla {
			return &config.UpstreamRefusal{Site: registry + "create_trtllm_mha_backend",
				Message: "trtllm_mha backend can only be used with non-MLA models."}
		}
	case "trtllm_mla":
		if !mla {
			return &config.UpstreamRefusal{Site: registry + "create_trtllm_mla_backend",
				Message: "trtllm_mla backend can only be used with MLA models."}
		}
	}
	return nil
}
