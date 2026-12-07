// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/arg_groups/overrides.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/arg_groups/moe_hook.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package config

// handleMoeKernelConfig is handle_moe_kernel_config (moe_hook.py:68-190) as far as the accepted
// inputs reach it: the quantization-driven runner resolutions (_moe_runner_backend_quant_constraints),
// of which only the SM120 modelopt_fp4 rule changes anything for the quantizations Resolve resolves, the
// runner compatibility asserts, which hold for the runners it resolves, and the shared-expert fusion write
// (_moe_runner_fusion_disable).
func (r *resolver) handleMoeKernelConfig() {
	r.moeRunnerBackendQuantConstraints()
	r.moeRunnerFusionDisable()
}

// moeRunnerBackendQuantConstraints is _moe_runner_backend_quant_constraints (overrides.py:1763-1840) for the
// accepted quantizations (none, fp8, modelopt_fp4, mxfp8): modelopt_fp4 on SM110 or SM120 runs FlashInfer's
// CUTLASS MoE where the runner is auto, the TRT-LLM-gen MoE kernels being SM100's (:1826-1835). The catalog
// holds no SM110 part. An MXFP8 checkpoint runs one of MXFP8_MOE_RUNNER_BACKEND_CHOICES (choices.py:226-232),
// FlashInfer's TRT-LLM runner unless the flashinfer_megamoe all-to-all is stated (not an accepted value); an
// auto or other runner becomes that default. nvfp4_online is not accepted.
func (r *resolver) moeRunnerBackendQuantConstraints() {
	if r.cfg.MoeRunnerBackend == "auto" && is(r.cfg.Quantization, "modelopt_fp4") && r.chip.isSM120() {
		r.declare("_moe_runner_backend_quant_constraints", "moe_runner_backend", "flashinfer_cutlass")
	}
	if !is(r.cfg.Quantization, "mxfp8") {
		return
	}
	switch r.cfg.MoeRunnerBackend {
	case "cutlass", "deep_gemm", "flashinfer_megamoe", "flashinfer_trtllm", "flashinfer_trtllm_routed":
		return
	}
	r.declare("_moe_runner_backend_quant_constraints", "moe_runner_backend", "flashinfer_trtllm")
}

// moeRunnerFusionDisable is _moe_runner_fusion_disable (overrides.py:1529-1553): shared-expert
// fusion is switched off for the MoE runners that do not fuse them.
func (r *resolver) moeRunnerFusionDisable() {
	switch r.cfg.MoeRunnerBackend {
	case "lora_triton", "lora_cutedsl", "lora_marlin", "flashinfer_cutedsl",
		"flashinfer_trtllm", "experimental_sgl_trtllm", "flashinfer_trtllm_routed":
		r.declare("_moe_runner_fusion_disable", "disable_shared_experts_fusion", true)
	}
}
