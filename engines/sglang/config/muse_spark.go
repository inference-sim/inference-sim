// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/arg_groups/muse_spark_hook.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/arg_groups/overrides.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package config

// Muse Spark (MuseSparkForConditionalGeneration): its launch defaults and its model override.

func (r *resolver) isMuseSpark() bool {
	return r.model.Architecture == "MuseSparkForConditionalGeneration"
}

// applyMuseSparkLaunchDefaults is apply_muse_spark_env_defaults (muse_spark_hook.py:37-75), which
// runs before the CUDA-graph and memory steps, and _apply_muse_spark_launch_defaults (:78-130).
// The environment defaults it sets (graph-pool and KV-sizing switches) are not fields. The DFlash
// draft branch is not reachable: DFLASH is not an accepted speculative algorithm.
func (r *resolver) applyMuseSparkLaunchDefaults() {
	if !r.isMuseSpark() {
		return
	}
	const src = "muse_spark_launch_defaults"
	d := map[string]any{}
	order := []string{}
	set := func(k string, v any) { d[k] = v; order = append(order, k) }
	// ModelConfig.quantization reads the checkpoint's quantization_config (the fact QuantMethod).
	if r.cfg.Quantization == nil && r.model.QuantMethod != nil && *r.model.QuantMethod == "modelopt_fp4" {
		set("quantization", "modelopt_fp4")
	}
	quant := ""
	if q, ok := d["quantization"].(string); ok {
		quant = q
	} else if r.cfg.Quantization != nil {
		quant = *r.cfg.Quantization
	}
	if quant == "modelopt_fp4" && r.cfg.MoeRunnerBackend == "auto" {
		switch {
		case r.chip.isSM100():
			set("moe_runner_backend", "flashinfer_trtllm")
		case r.chip.isSM90():
			set("moe_runner_backend", "marlin")
		}
	}
	if r.cfg.MemFractionStatic == nil {
		switch {
		case r.chip.Capability[0] >= 10:
			set("mem_fraction_static", 0.8)
		case r.chip.isSM90():
			set("mem_fraction_static", 0.85)
		}
	}
	if r.cfg.EnableMegamoeForLayernormSp == nil {
		set("enable_megamoe_for_layernorm_sp", r.chip.isSM100() && quant == "modelopt_fp4" &&
			r.cfg.DisaggregationMode != "decode" && r.cfg.EnableLayernormSp &&
			r.cfg.EpSize > 1 && r.cfg.EpSize == r.cfg.TpSize)
	}
	for _, k := range order {
		r.declare(src, k, d[k])
	}
}

// museSparkOverrides is _muse_spark_overrides (overrides.py:316-333).
func (r *resolver) museSparkOverrides() {
	const src = "_muse_spark_overrides"
	if r.cfg.EnableTf32Matmul == nil {
		r.declare(src, "enable_tf32_matmul", true)
	}
	if r.cfg.KvCacheDtype == "auto" {
		r.declare(src, "kv_cache_dtype", "fp8_e4m3")
	}
	// NaViT shards over the full TP group only, so attention TP narrower than TP needs the
	// replicated (data-parallel) encoder.
	if r.cfg.MmEnableDpEncoder == nil && r.cfg.AttnDpSize > 1 {
		r.declare(src, "mm_enable_dp_encoder", true)
	}
}
