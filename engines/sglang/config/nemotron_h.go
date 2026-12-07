// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/arg_groups/model_overrides/nemotron_h.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package config

// Nemotron-H (NemotronHForCausalLM): Mamba2 and attention layers over latent routed experts. Resolve models
// NemotronHForCausalLM; the other two registrations are listed as SGLang lists them.

// nemotronHFamily is the registration of _nemotron_h_overrides (nemotron_h.py:18-22).
var nemotronHFamily = map[string]bool{
	"NemotronHForCausalLM": true, "NemotronHPuzzleForCausalLM": true, "NemotronH_Omni_Reasoning_V3": true,
}

// nemotronHOverrides is _nemotron_h_overrides (nemotron_h.py:23-162) on CUDA (no HIP part is accepted): the
// ModelOpt quantization the checkpoint names, the MoE runner by part and quantization, and on SM100 with no
// attention backend stated, TRT-LLM MHA (with page size 64 and the extra-buffer Mamba strategy under EAGLE-style
// speculation at top-k 1), or Triton for other speculation.
func (r *resolver) nemotronHOverrides() {
	const src = "_nemotron_h_overrides"
	mq := r.modelConfigQuantization()
	isModelopt := mq != nil && (*mq == "modelopt" || *mq == "modelopt_fp8" || *mq == "modelopt_fp4" || *mq == "modelopt_mixed")
	var quantization *string
	if r.cfg.Quantization != nil {
		q := *r.cfg.Quantization
		quantization = &q
	}
	if isModelopt {
		if !is(r.model.MlpHiddenAct, "relu2") {
			r.raise("model_overrides/nemotron_h.py:_nemotron_h_overrides", "")
			return
		}
		q := *mq
		if q == "modelopt" {
			switch {
			case is(r.model.QuantAlgo, "MIXED_PRECISION"):
				q = "modelopt_mixed"
			case is(r.model.QuantAlgo, "NVFP4"):
				q = "modelopt_fp4"
			default:
				q = "modelopt_fp8"
			}
		}
		r.declare(src, "quantization", q)
		quantization = &q
	}
	remap := r.cfg.EnableEplb || r.cfg.EpNumRedundantExperts > 0 || r.cfg.InitExpertLocation != "trivial"
	if remap {
		r.validateNemotronHExpertRemap()
	}
	w4a16 := isModelopt && quantization != nil && *quantization == "modelopt_mixed" &&
		contains2(r.model.MixedPrecisionMoEQuantAlgos, "W4A16_NVFP4")
	auto := r.cfg.MoeRunnerBackend == "auto"
	switch {
	case w4a16:
		if r.cfg.MoeA2aBackend != "none" {
			r.raise("model_overrides/nemotron_h.py:_nemotron_h_overrides", "W4A16_NVFP4 MoE layers require --moe-a2a-backend=none.")
			return
		}
		// SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16 is an environment variable Resolve does not accept (its default,
		// off, holds), so the CuTe DSL opt-in is off.
		if !auto && r.cfg.MoeRunnerBackend != "marlin" {
			r.raise("model_overrides/nemotron_h.py:_nemotron_h_overrides", "W4A16_NVFP4 MoE layers require --moe-runner-backend=marlin, "+
				"or flashinfer_cutedsl on SM100-family GPUs with SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16=1.")
			return
		}
		if auto {
			r.declare(src, "moe_runner_backend", "marlin")
		}
	case remap && auto && r.chip.isSM100() && r.cfg.MoeA2aBackend == "none":
		r.declare(src, "moe_runner_backend", "flashinfer_trtllm_routed")
	case (isModelopt || mq == nil) && auto:
		fp4 := (mq != nil && (*mq == "modelopt_fp4" || *mq == "modelopt_mixed")) || (quantization != nil && *quantization == "modelopt_fp4")
		switch {
		case r.chip.isSM100() && r.cfg.MoeA2aBackend == "none":
			r.declare(src, "moe_runner_backend", "flashinfer_trtllm")
		case fp4 && r.chip.Capability[0] >= 8 && r.chip.Capability[0] < 10:
			r.declare(src, "moe_runner_backend", "marlin")
		default:
			r.declare(src, "moe_runner_backend", "flashinfer_cutlass")
		}
	}
	// is_blackwell: of the accepted parts, SM100.
	if r.chip.isSM100() && r.cfg.AttentionBackend == nil && r.cfg.PrefillAttentionBackend == nil && r.cfg.DecodeAttentionBackend == nil {
		if r.cfg.SpeculativeAlgorithm != nil {
			alg := upper(*r.cfg.SpeculativeAlgorithm)
			if k := r.cfg.SpeculativeEagleTopk; k == nil || *k == 1 {
				r.declare(src, "attention_backend", "trtllm_mha")
				if r.cfg.PageSize == nil {
					r.declare(src, "page_size", 64)
				}
				if r.cfg.MambaRadixCacheStrategy == "auto" {
					r.declare(src, "mamba_radix_cache_strategy", "extra_buffer")
				}
				if r.cfg.SpeculativeDraftAttentionBackend == nil && (alg == "EAGLE" || alg == "NEXTN" || alg == "DSPARK") {
					r.declare(src, "speculative_draft_attention_backend", "trtllm_mha")
				}
			} else {
				r.declare(src, "attention_backend", "triton")
				if r.cfg.SpeculativeDraftAttentionBackend == nil && (alg == "EAGLE" || alg == "NEXTN" || alg == "DFLASH" || alg == "DSPARK") {
					r.declare(src, "speculative_draft_attention_backend", "flashinfer")
				}
			}
		} else {
			r.declare(src, "attention_backend", "trtllm_mha")
		}
	}
}

// validateNemotronHExpertRemap is _validate_expert_remap (nemotron_h.py:165-190) for NemotronHForCausalLM.
func (r *resolver) validateNemotronHExpertRemap() {
	const site = "model_overrides/nemotron_h.py:_validate_expert_remap"
	if r.cfg.MoeRunnerBackend == "flashinfer_trtllm" {
		r.raise(site, "flashinfer_trtllm routes inside the kernel and does not support EPLB or redundant experts on Nemotron-H; use --moe-runner-backend flashinfer_trtllm_routed.")
		return
	}
	if r.cfg.EnableEplb && r.cfg.MoeRunnerBackend == "flashinfer_cutedsl" && r.cfg.MoeA2aBackend == "none" {
		r.raise(site, "flashinfer_cutedsl without an a2a backend does not migrate its expert scales on EPLB rebalance; use --moe-runner-backend flashinfer_trtllm_routed or set --moe-a2a-backend.")
	}
}
