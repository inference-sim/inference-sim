// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/arg_groups/model_overrides/llama4.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/arg_groups/model_overrides/qwen3_vl.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package config

// llama4Overrides is _llama4_overrides (llama4.py:16-44) on CUDA: the attention backend by the part
// (TRT-LLM MHA on SM100, FlashAttention 3 on SM90) when none is stated, and on SM100 the FlashInfer
// TRT-LLM MoE runner for an fp8 or ModelOpt fp8 quantization under runner auto.
func (r *resolver) llama4Overrides() {
	const src = "_llama4_overrides"
	if r.cfg.AttentionBackend == nil {
		switch {
		case r.chip.isSM100():
			r.declare(src, "attention_backend", "trtllm_mha")
		case r.chip.isSM90():
			r.declare(src, "attention_backend", "fa3")
		}
	}
	if r.chip.isSM100() && r.cfg.MoeRunnerBackend == "auto" && (is(r.cfg.Quantization, "fp8") || is(r.cfg.Quantization, "modelopt_fp8")) {
		r.declare(src, "moe_runner_backend", "flashinfer_trtllm")
	}
}

// qwen3VLHopperServingOverrides is _qwen3vl_hopper_serving_overrides (qwen3_vl.py:80-136): on an SM90 part of
// 60 GiB or more (large_hopper_qwen3_vl_model_type, :16-27), for a multimodal qwen3_vl checkpoint, the
// profiled serving defaults. The two environment defaults it sets (SGLANG_VLM_CACHE_SIZE_MB,
// SGLANG_MM_FEATURE_CACHE_MB) are not fields; with neither set by the input, embedding retention is off.
func (r *resolver) qwen3VLHopperServingOverrides() {
	const src = "_qwen3vl_hopper_serving_overrides"
	if !r.chip.isSM90() || r.chip.MemoryMiB < 60*1024 || !r.model.IsMultimodal ||
		(r.model.ModelType != "qwen3_vl" && r.model.ModelType != "qwen3_vl_moe") {
		return
	}
	preprocess := 0
	if r.cfg.MmPreprocessCacheSizeMb == nil {
		r.declare(src, "mm_preprocess_cache_size_mb", 0)
	} else {
		preprocess = *r.cfg.MmPreprocessCacheSizeMb
	}
	retention := preprocess > 0
	if r.cfg.MmFeatureTransport == nil && r.cfg.Nnodes == 1 && !retention {
		r.declare(src, "mm_feature_transport", "cuda_ipc")
	}
	if r.cfg.RadixEvictionPolicy == "lru" && !r.internal.RadixEvictionPolicyExplicitlySet {
		r.declare(src, "radix_eviction_policy", "priority")
	}
	if r.cfg.PrefillDecodeInterval == nil {
		r.declare(src, "prefill_decode_interval", 22)
	}
	if r.cfg.AttentionBackend == nil && r.cfg.DecodeAttentionBackend == nil {
		r.declare(src, "decode_attention_backend", "flashinfer")
	}
}
