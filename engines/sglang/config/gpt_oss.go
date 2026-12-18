// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/arg_groups/model_overrides/gpt_oss.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/arg_groups/model_hook.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package config

// GPT-OSS (GptOssForCausalLM): sliding-window and full attention layers with learned sinks over MXFP4
// routed experts.

func (r *resolver) isGptOss() bool { return r.model.Architecture == "GptOssForCausalLM" }

// gptOssOverrides is _gpt_oss_overrides (gpt_oss.py:19-110) on CUDA: the attention backend by the part
// (TRT-LLM MHA on SM100, FlashAttention 3 on SM90, Triton on any other CUDA part), bfloat16 for the MXFP4
// checkpoint's Triton kernels, and the FlashInfer MXFP4 runner on SM90, SM100 and SM120 for that checkpoint
// (gpt_oss.py:59-76), Triton for a bf16 one without expert parallelism.
func (r *resolver) gptOssOverrides() {
	const src = "_gpt_oss_overrides"
	if r.cfg.AttentionBackend == nil && r.cfg.PrefillAttentionBackend == nil && r.cfg.DecodeAttentionBackend == nil {
		switch {
		case r.chip.isSM100():
			r.declare(src, "attention_backend", "trtllm_mha")
		case r.chip.isSM90():
			r.declare(src, "attention_backend", "fa3")
		default:
			// Neither SM100 nor SM90 (SM80, SM89, SM120 on CUDA): triton (gpt_oss.py:35-39).
			r.declare(src, "attention_backend", "triton")
		}
	}
	mxfp4 := is(r.model.QuantMethod, "mxfp4")
	if mxfp4 {
		r.declare(src, "dtype", "bfloat16")
	}
	if r.cfg.MoeRunnerBackend == "auto" {
		switch {
		case (r.chip.isSM100() || r.chip.isSM120() || r.chip.isSM90()) && mxfp4:
			r.declare(src, "moe_runner_backend", "flashinfer_mxfp4")
		case r.cfg.EpSize == 1 && r.cfg.Quantization == nil:
			r.declare(src, "moe_runner_backend", "triton")
		}
	}
}

// validateGptOssAttentionBackend is the GptOssForCausalLM branch of handle_model_specific_adjustments
// (model_hook.py:522-546): the resolved prefill and decode backends must be among those that carry
// sliding windows and sinks.
func (r *resolver) validateGptOssAttentionBackend() {
	p, d := r.attentionBackends()
	ok := func(b *string) bool {
		return b != nil && (*b == "triton" || *b == "trtllm_mha" || *b == "fa3" || *b == "fa4" || *b == "ascend" ||
			*b == "intel_amx" || *b == "intel_xpu" || *b == "aiter")
	}
	if !ok(p) || !ok(d) {
		r.raise("model_hook.py:handle_model_specific_adjustments", "GptOssForCausalLM requires one of ['triton', 'trtllm_mha', 'fa3', 'fa4', 'ascend', 'intel_amx', 'intel_xpu', 'aiter'] attention backend, but got the following backends\n- Prefill: "+str0(p)+"\n- Decode: "+str0(d)+"\n")
	}
}

func str0(p *string) string {
	if p == nil {
		return "None"
	}
	return *p
}
