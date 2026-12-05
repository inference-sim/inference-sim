// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/arg_groups/model_overrides/glm5_next.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/arg_groups/glm5_next_hook.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package config

// GLM-5.3 Flash (Glm5NextForConditionalGeneration): DeepSeek sparse attention over a Kimi
// delta-attention hybrid. It is in the DeepSeek family's registration (deepseekFamily), so its
// attention backend, page size and MoE resolution are that family's; this file holds its own.

func (r *resolver) isGlm5Next() bool {
	return r.model.Architecture == "Glm5NextForConditionalGeneration"
}

// glm5NextOverrides is _glm5_next_overrides (glm5_next.py:11-39): a small state pool with lazily
// allocated tracking slots, leaving the rest to KV. Each default yields to an explicit value.
func (r *resolver) glm5NextOverrides() {
	const src = "_glm5_next_overrides"
	if r.cfg.MambaFullMemoryRatio == nil {
		r.declare(src, "mamba_full_memory_ratio", 0.25)
	}
	// Replaces the extra_buffer pick "auto" would make, where the lazy variant is supported.
	if r.cfg.MambaRadixCacheStrategy == "auto" && r.supportsMambaCacheExtraBuffer() &&
		r.cfg.DisaggregationMode == "null" && !r.cfg.DisableOverlapSchedule && r.cfg.PpSize == 1 {
		r.declare(src, "mamba_radix_cache_strategy", "extra_buffer_lazy")
	}
}

// applyGlm5NextSpecBackendDefaults is apply_glm5_next_spec_backend_defaults (glm5_next_hook.py:17-41).
// The ReplaySSM ring (enable_linear_replayssm_spec) is not an accepted field, so it is off.
func (r *resolver) applyGlm5NextSpecBackendDefaults() {
	if r.cfg.SpeculativeAlgorithm == nil || r.cfg.LinearAttnVerifyBackend != nil || !(r.chip.isSM100() || (r.chip.isSM90() && r.cfg.EnableLinearReplayssmSpec)) {
		return
	}
	r.declare("apply_glm5_next_spec_backend_defaults", "linear_attn_verify_backend", "nv_cutedsl")
}
