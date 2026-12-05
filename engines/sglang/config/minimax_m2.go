// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/arg_groups/model_overrides/minimax_m2.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package config

// MiniMax-M2 (MiniMaxM2ForCausalLM): grouped-query attention over routed experts.

func (r *resolver) isMiniMaxM2() bool { return r.model.Architecture == "MiniMaxM2ForCausalLM" }

// miniMaxM2Overrides is _minimax_m2_overrides (minimax_m2.py:16-35): TF32 matmul for the gate GEMM, and
// on SM100 the routed FlashInfer TRT-LLM runner for a ModelOpt FP4 checkpoint.
func (r *resolver) miniMaxM2Overrides() {
	const src = "_minimax_m2_overrides"
	r.declare(src, "enable_tf32_matmul", true)
	if r.chip.isSM100() && r.cfg.MoeRunnerBackend == "auto" && is(r.model.QuantMethod, "modelopt_fp4") {
		r.declare(src, "moe_runner_backend", "flashinfer_trtllm_routed")
	}
}
