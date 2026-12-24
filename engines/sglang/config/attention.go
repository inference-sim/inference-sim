// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/arg_groups/attention_hook.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/arg_groups/model_override_base.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/arg_groups/overrides.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package config

// handleAttentionBackendCompatibility follows the CUDA steps for the accepted backends in
// python/sglang/srt/arg_groups/attention_hook.py:113-246@c4af57ff.
func (r *resolver) handleAttentionBackendCompatibility() {
	r.attentionBackendDefault()
	r.mlaBackendPageConstraints()
	r.mlaKVCacheDtypeChecks()
	r.checkTRTLLMMHA()
	// python/sglang/srt/arg_groups/overrides.py:1521-1528@c4af57ff.
	if is(r.cfg.AttentionBackend, "fa3") && r.cfg.KvCacheDtype == "fp8_e5m2" {
		r.declare("_attention_backend_fa3_fp8_fallback", "attention_backend", "triton")
	}
	r.fa4PageConstraint()
}

// attentionBackends is attention_backends_of (model_override_base.py:154-168@c4af57ff): the prefill and
// decode backends, each falling back to attention_backend.
func (r *resolver) attentionBackends() (prefill, decode *string) {
	prefill, decode = r.cfg.PrefillAttentionBackend, r.cfg.DecodeAttentionBackend
	if prefill == nil || *prefill == "" {
		prefill = r.cfg.AttentionBackend
	}
	if decode == nil || *decode == "" {
		decode = r.cfg.AttentionBackend
	}
	return prefill, decode
}

// attentionBackendDefault is _attention_backend_default (overrides.py:1385-1398@c4af57ff).
func (r *resolver) attentionBackendDefault() {
	const src = "_attention_backend_default"
	p, d := r.cfg.PrefillAttentionBackend, r.cfg.DecodeAttentionBackend
	if p != nil && d != nil && *p == *d {
		r.declare(src, "attention_backend", *p)
		return
	}
	if r.cfg.AttentionBackend == nil {
		r.declare(src, "attention_backend", r.defaultAttentionBackend())
	}
}

// noSpecOrTopkOne is is_no_spec_infer_or_topk_one (utils/common.py:3960-3966).
func (r *resolver) noSpecOrTopkOne() bool {
	k := r.cfg.SpeculativeEagleTopk
	return k == nil || (*k == 1 && (r.cfg.PageSize == nil || *r.cfg.PageSize == 1))
}

// defaultAttentionBackend is get_default_attn_backend (model_override_base.py:304-378@c4af57ff) on CUDA.
func (r *resolver) defaultAttentionBackend() string {
	if !r.model.useMLA() {
		switch {
		case r.chip.isHopperWithCUDA123() && r.noSpecOrTopkOne():
			return "fa3"
		case r.chip.isSM100() && r.noSpecOrTopkOne() &&
			(r.cfg.SpeculativeAlgorithm == nil || r.cfg.SpeculativeEagleTopk != nil || upper(*r.cfg.SpeculativeAlgorithm) == "DFLASH"):
			if r.model.HasAsymmetricKV {
				return "fa4"
			}
			return "trtllm_mha"
		default:
			// SGLang's CUDA image installs flashinfer; FlashInfer has no attention sinks.
			if !r.model.HasAttentionSinks {
				return "flashinfer"
			}
			return "triton"
		}
	}
	switch {
	case r.chip.isHopperWithCUDA123():
		return "fa3"
	case r.chip.isSM100():
		return "flashinfer"
	}
	return "triton"
}

// mlaBackendPageConstraints is _mla_backend_page_constraints (overrides.py:1402-1458@c4af57ff): each
// backend's page sizes, the adjustments chained on one value.
func (r *resolver) mlaBackendPageConstraints() {
	page := r.cfg.PageSize
	in := func(sizes ...int) bool {
		if page == nil {
			return false
		}
		for _, s := range sizes {
			if *page == s {
				return true
			}
		}
		return false
	}
	a, d, p, sd := r.cfg.AttentionBackend, r.cfg.DecodeAttentionBackend, r.cfg.PrefillAttentionBackend,
		r.cfg.SpeculativeDraftAttentionBackend
	if is(a, "flashmla") || is(d, "flashmla") {
		page = ptr(64)
	}
	if (is(a, "trtllm_mla") || is(d, "trtllm_mla")) && !in(32, 64) {
		page = ptr(64)
	}
	if (is(a, "cutedsl_mla") || is(d, "cutedsl_mla") || is(p, "cutedsl_mla")) && !in(32, 64) {
		page = ptr(64)
	}
	if (is(a, "trtllm_mha") || is(d, "trtllm_mha") || is(p, "trtllm_mha") || is(sd, "trtllm_mha")) && !in(16, 32, 64, 128) {
		page = ptr(64)
	}
	if (is(a, "hpc_ops") || is(d, "hpc_ops") || is(p, "hpc_ops")) && !in(64) {
		page = ptr(64)
	}
	if !equalJSON(page, r.cfg.PageSize) {
		r.declare("_mla_backend_page_constraints", "page_size", page)
	}
}

// _mla_kv_cache_dtype_checks reads the base and decode fields, even with a prefill override
// (python/sglang/srt/arg_groups/overrides.py:1462-1476@c4af57ff).
func (r *resolver) mlaKVCacheDtypeChecks() {
	if !is(r.cfg.AttentionBackend, "trtllm_mla") && !is(r.cfg.DecodeAttentionBackend, "trtllm_mla") {
		return
	}
	const site = "overrides.py:_mla_kv_cache_dtype_checks"
	// is_blackwell (python/sglang/srt/runtime_context.py:1867@c4af57ff,
	// python/sglang/srt/utils/device.py:292-295@c4af57ff) includes SM11x.
	if major := r.chip.Capability[0]; major < 10 || major > 12 {
		r.raise(site, "TRTLLM MLA backend is only supported on Blackwell GPUs (SM100/SM12x). Please use a different backend.")
	}
	switch r.cfg.KvCacheDtype {
	case "fp8_e4m3", "bf16", "auto":
	default:
		r.raise(site, "TensorRT-LLM MLA backend only supports kv-cache-dtype of fp8_e4m3, bf16, or auto.")
	}
}

// python/sglang/srt/arg_groups/attention_hook.py:203-242@c4af57ff checks effective prefill
// before decode. The accepted inputs have skip-softmax off and no prefill context parallelism.
func (r *resolver) checkTRTLLMMHA() {
	const site = "attention_hook.py:handle_attention_backend_compatibility"
	prefill, decode := r.attentionBackends()
	supported := r.chip.isSM90() || r.chip.isSM100() || r.chip.isSM120()
	if is(prefill, "trtllm_mha") {
		if !supported {
			r.raise(site, "TRTLLM MHA backend for prefill requires Hopper (SM90), Blackwell (SM100), or SM120 GPUs. Please use a different prefill backend.")
		}
		if r.chip.isSM120() && r.cfg.KvCacheDtype == "fp8_e4m3" {
			r.raise(site, "TRTLLM FMHAv2 prefill on SM120 does not support fp8_e4m3 KV cache or skip-softmax.")
		}
	}
	if is(decode, "trtllm_mha") && !supported {
		r.raise(site, "TRTLLM MHA backend for decode is only supported on Hopper (SM90), Blackwell (SM100) and (SM120) GPUs. Please use a different decode backend.")
	}
}

// fa4PageConstraint is _fa4_page_constraint (overrides.py:1532-1555@c4af57ff) for the accepted
// architectures, none of which is DiffusionGemma.
func (r *resolver) fa4PageConstraint() {
	a, d, p := r.cfg.AttentionBackend, r.cfg.DecodeAttentionBackend, r.cfg.PrefillAttentionBackend
	topk := 0
	if r.cfg.SpeculativeEagleTopk != nil {
		topk = *r.cfg.SpeculativeEagleTopk
	}
	if (is(a, "fa4") || is(d, "fa4") || is(p, "fa4")) && !r.model.useMLA() && r.chip.isSM100() && topk <= 1 {
		r.declare("_fa4_page_constraint", "page_size", 128)
	}
}

func is(p *string, v string) bool { return p != nil && *p == v }

func upper(s string) string {
	b := []byte(s)
	for i, c := range b {
		if 'a' <= c && c <= 'z' {
			b[i] = c - 'a' + 'A'
		}
	}
	return string(b)
}
