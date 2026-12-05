// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/layers/attention/qsa/config.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package config

// Qwen4-Exp (Qwen4ExpForConditionalGeneration, served as Qwen3.8-Flash-Next): a hybrid of Gated
// DeltaNet and sparse attention layers over a compressed indexer (QSA). It is in the Qwen3 MoE
// family's registration (qwen3MoeFamily) and the Mamba radix-cache architectures; this file holds
// its own override.

func (r *resolver) isQwen4Exp() bool {
	return r.model.Architecture == "Qwen4ExpForConditionalGeneration"
}

// qwen4ExpOverrides is _qwen4_exp_overrides (qwen4_exp.py:20-105). Its three refusals (PD over MORI
// with pipeline parallelism, unified memory, the fp8 QSA indexer on another chip or without the
// compressed indexer) and the dense-TP reset need a field Resolve does not accept (accepted.go).
func (r *resolver) qwen4ExpOverrides() {
	const src = "_qwen4_exp_overrides"
	if r.cfg.PleOffloadEmbedding == nil {
		// CUDA platform, and ModelConfig.dtype is bfloat16.
		r.declare(src, "ple_offload_embedding", r.model.DTypeBF16)
	}
	// Same attention-shape policy as the Qwen3.5 hybrids, restated there so that compressed QSA owns
	// page_size.
	if r.chip.isSM100() && r.cfg.AttentionBackend == nil {
		backend := "triton"
		if r.defaultAttentionBackend() == "trtllm_mha" &&
			(r.mambaExtraBuffer() || r.cfg.DisableRadixCache || r.cfg.SpeculativeAlgorithm != nil) {
			backend = "trtllm_mha"
		}
		page := 1
		if backend == "trtllm_mha" {
			page = 64
		}
		r.declare(src, "attention_backend", backend, "page_size", page)
	}
	// Compressed slot = full_slot // ratio; all backends need page-aligned pages.
	if r.model.HasQSAProfile {
		r.declare(src, "page_size", 64)
	}
}
