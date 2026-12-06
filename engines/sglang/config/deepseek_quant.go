// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/arg_groups/overrides.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/utils/common.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package config

// deepseekMoeQuantResolution is _deepseek_moe_quant_resolution (overrides.py:943-1024) for the
// accepted DeepSeek-family architectures on SM100: the quantization the checkpoint declares (or,
// for DeepseekV3ForCausalLM with none declared, fp8 when its first expert tensor is float8_e4m3fn,
// utils/common.py has_fp8_weights_in_checkpoint) becomes the quantization, and the MoE runner is
// FlashInfer's TRT-LLM kernel unless an all-to-all backend or a runner is stated. A compressed-tensors
// checkpoint of 4-bit integer groups of 32 (is_kimi_k2_k25_thinking_int4, ModelFacts.IsKimiInt4) takes the
// TRT-LLM runner too (overrides.py:959-965, 990-1004). The LongCat fp8 GEMM branch belongs to an
// architecture Resolve does not accept.
func (r *resolver) deepseekMoeQuantResolution() {
	const src = "_deepseek_moe_quant_resolution"
	if !r.chip.isSM100() {
		return
	}
	quantization := r.cfg.Quantization
	if quantization == nil {
		// _quantization_explicitly_unset is false: Resolve accepts no quantization field that the
		// user states as unset.
		if r.model.QuantMethod == nil && r.model.Architecture == "DeepseekV3ForCausalLM" {
			if r.model.HasFP8WeightsInCheckpoint {
				r.declare(src, "quantization", "fp8")
				q := "fp8"
				quantization = &q
			}
		} else if r.model.QuantMethod != nil {
			r.declare(src, "quantization", *r.model.QuantMethod)
			q := *r.model.QuantMethod
			quantization = &q
		}
	}
	runnerQuant := quantization == nil || r.model.IsKimiInt4
	if quantization != nil {
		switch *quantization {
		case "fp8", "modelopt_fp8", "modelopt_fp4", "modelopt_mixed":
			runnerQuant = true
		}
	}
	if r.cfg.MoeA2aBackend == "none" && r.cfg.MoeRunnerBackend == "auto" && runnerQuant {
		r.declare(src, "moe_runner_backend", "flashinfer_trtllm")
	}
}
