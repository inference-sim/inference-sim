// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/arg_groups/model_overrides/minimax_m3.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package config

// MiniMax-M3 (MiniMaxM3SparseForConditionalGeneration): dense and block-sparse attention layers over routed
// experts, with a vision tower.

// miniMaxM3Family is the registration of _minimax_m3_overrides (minimax_m3.py:41-44).
var miniMaxM3Family = map[string]bool{"MiniMaxM3SparseForCausalLM": true, "MiniMaxM3SparseForConditionalGeneration": true}

// miniMaxM3Overrides is _minimax_m3_overrides (minimax_m3.py:45-262) on CUDA SM90 and SM100 (no HIP part is
// accepted): the checkpoint's quantization, FA3 on Hopper and FA4 (TRT-LLM MHA with an fp8_e4m3 cache) on
// SM100 with page size 128, DeepGEMM experts for MXFP8 on SM100, the routed TRT-LLM runner for ModelOpt
// mixed precision, and Triton experts for bf16 weights. The native NVFP4 stack (quantization
// minimax_m3_nvfp4: an mxfp8 block naming NVFP4 packed experts, _resolve_quant_method :22-38) reads
// quantization_config fields the model facts do not carry, and quantization minimax_m3_nvfp4 is not an
// accepted value, so that branch is not reached.
func (r *resolver) miniMaxM3Overrides() {
	const src = "_minimax_m3_overrides"
	quant := r.cfg.Quantization
	if quant == nil && r.model.QuantMethod != nil {
		// _quantization_explicitly_unset is false: Resolve accepts no quantization field stated as unset.
		// awq and gptq (LOADER_RESOLVED_QUANT_METHODS) are not methods an accepted checkpoint states.
		q := *r.model.QuantMethod
		r.declare(src, "quantization", q)
		quant = &q
	}
	notSet := r.cfg.AttentionBackend == nil && r.cfg.PrefillAttentionBackend == nil && r.cfg.DecodeAttentionBackend == nil
	switch {
	case r.chip.isSM100():
		backend := r.cfg.AttentionBackend
		if notSet {
			// SGLANG_DISABLE_M3_FP8_ATTN_GEMM is an environment variable Resolve does not accept: off.
			b := "fa4"
			if r.cfg.KvCacheDtype == "fp8_e4m3" {
				b = "trtllm_mha"
			}
			r.declare(src, "attention_backend", b)
			backend = &b
		}
		if r.cfg.PageSize == nil && (is(backend, "fa4") || is(backend, "trtllm_mha")) {
			r.declare(src, "page_size", 128)
		}
		switch {
		case r.cfg.MoeRunnerBackend == "auto" && is(quant, "mxfp8"):
			r.declare(src, "moe_runner_backend", "deep_gemm")
		case r.cfg.MoeRunnerBackend == "auto" && is(quant, "modelopt_mixed"):
			r.declare(src, "moe_runner_backend", "flashinfer_trtllm_routed")
		}
	case r.chip.isSM90():
		backend := r.cfg.AttentionBackend
		if notSet {
			b := "fa3"
			r.declare(src, "attention_backend", b)
			backend = &b
		}
		if r.cfg.PageSize == nil && is(backend, "fa3") {
			r.declare(src, "page_size", 128)
		}
	}
	if quant == nil && (r.cfg.MoeRunnerBackend == "auto" || r.cfg.MoeRunnerBackend == "deep_gemm") {
		r.declare(src, "moe_runner_backend", "triton")
	}
}
