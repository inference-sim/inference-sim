// Original to blis-vllm.

package pack_test

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/pack"
	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/v0_35"
)

// The "auto" all2all backend is vLLM's two steps at the pin: _resolve_all2all_backend
// (vllm/config/parallel.py:129-172, called at :708@3b3ffc97) and
// VllmConfig._maybe_fall_back_from_auto_one_sided_all2all (vllm/config/vllm.py:1195-1211, called
// at :2033@3b3ffc97). The cases are vLLM's own tests of the two (tests/test_config.py:1900-2260@3b3ffc97)
// and the Ergo checkpoints on GB200 with expert parallelism: _one_sided_model_unsupported_reason
// (vllm/config/vllm.py:426-449) reads model_config.quantization, which _verify_quantization sets to
// the checkpoint's quant_method ("mxfp4", "mxfp8") or to the stated --quantization ("online" for
// Ergo-bf16's online MXFP8), and none of them is modelopt_fp4 or 128x128 block fp8.
func TestAutoAll2AllBackendIsVLLMs(t *testing.T) {
	p := v0_35.Pack()
	const one, ag = "flashinfer_nvlink_one_sided", "allgather_reducescatter"
	bf16 := pack.OneSidedModel{MoE: true, Experts: 128, TopK: 8, DType: "bf16"}
	gb200 := pack.All2AllDeployment{ExpertParallel: true, ComputeCapability: "10.0", HostCPU: "grace", Model: bf16}
	hgx := func(cc string) pack.All2AllDeployment {
		return pack.All2AllDeployment{ExpertParallel: true, ComputeCapability: cc, HostCPU: "x86", OneNode: true, Model: bf16}
	}
	with := func(d pack.All2AllDeployment, f func(*pack.All2AllDeployment)) pack.All2AllDeployment {
		f(&d)
		return d
	}
	model := func(d pack.All2AllDeployment, f func(*pack.OneSidedModel)) pack.All2AllDeployment {
		f(&d.Model)
		return d
	}
	ergo := pack.OneSidedModel{MoE: true, Experts: 256, TopK: 8, DType: "bf16"}
	for _, c := range []struct {
		name, backend string
		d             pack.All2AllDeployment
		want, why     string
	}{
		// test_all2all_backend_defaults_to_one_sided_only_on_measured_platforms
		{"GB200 (ARM, 10.0)", "", gb200, one, ""},
		{"GB300 (ARM, 10.3)", "auto", with(gb200, func(d *pack.All2AllDeployment) { d.ComputeCapability = "10.3" }), one, ""},
		{"VR200 (ARM, 10.7)", "", with(gb200, func(d *pack.All2AllDeployment) { d.ComputeCapability = "10.7" }), one, ""},
		{"HGX B200 (x86, 10.0)", "", hgx("10.0"), one, ""},
		{"HGX B300 (x86, 10.3)", "", hgx("10.3"), one, ""},
		{"GB10 (ARM, 12.1)", "", with(gb200, func(d *pack.All2AllDeployment) { d.ComputeCapability = "12.1" }), ag, ""},
		{"GH200 (ARM, 9.0)", "", with(gb200, func(d *pack.All2AllDeployment) { d.ComputeCapability = "9.0" }), ag, ""},
		{"H200 (x86, 9.0)", "", hgx("9.0"), ag, ""},
		// test_one_sided_all2all_default_on_hgx_needs_one_full_node / _needs_one_node_for_any_layout
		{"HGX, EP group across nodes", "", with(hgx("10.0"), func(d *pack.All2AllDeployment) { d.OneNode = false }), ag, ""},
		// test_one_sided_all2all_default_skips_elastic_ep
		{"GB200, elastic EP", "", with(gb200, func(d *pack.All2AllDeployment) { d.ElasticEP = true }), ag, ""},
		{"HGX, elastic EP", "", with(hgx("10.0"), func(d *pack.All2AllDeployment) { d.ElasticEP = true }), ag, ""},
		// test_one_sided_all2all_default_requires_expert_parallel
		{"GB200, no expert parallelism", "", with(gb200, func(d *pack.All2AllDeployment) { d.ExpertParallel = false }), ag, ""},
		// test_explicit_all2all_backend_survives_an_unmeasured_host
		{"explicit one-sided on H200", one, hgx("9.0"), one, ""},
		{"explicit one-sided, LoRA (no fallback)", one, with(gb200, func(d *pack.All2AllDeployment) { d.LoRA = true }), one, ""},
		{"explicit one-sided without EP", one, with(gb200, func(d *pack.All2AllDeployment) { d.ExpertParallel = false }), ag, ""},
		{"removed pplx", "pplx", gb200, ag, ""},
		{"alias flashinfer_all2allv", "flashinfer_all2allv", gb200, "flashinfer_nvlink_two_sided", ""},
		{"explicit allgather_reducescatter", ag, gb200, ag, ""},
		// test_one_sided_all2all_default_follows_dispatch_format
		{"block FP8 128x128", "", model(hgx("10.0"), func(m *pack.OneSidedModel) { m.Quantization, m.FP8Block128 = "fp8", true }), one, ""},
		{"online FP8 (per tensor)", "", model(hgx("10.0"), func(m *pack.OneSidedModel) { m.Quantization = "fp8" }), ag, "quantization=\"fp8\""},
		{"ModelOpt NVFP4", "", model(gb200, func(m *pack.OneSidedModel) { m.Quantization = "modelopt_fp4" }), one, ""},
		{"FP16", "", model(gb200, func(m *pack.OneSidedModel) { m.DType = "fp16" }), one, ""},
		{"FP32", "", model(gb200, func(m *pack.OneSidedModel) { m.DType = "fp32" }), ag, "dtype=fp32"},
		{"compressed-tensors", "", model(gb200, func(m *pack.OneSidedModel) { m.Quantization = "compressed-tensors" }), ag, "quantization=\"compressed-tensors\""},
		// test_one_sided_all2all_default_skips_heterogeneous_moe_layers
		{"heterogeneous MoE layers", "", model(hgx("10.0"), func(m *pack.OneSidedModel) { m.HeterogeneousMoE = true }), ag, "MoE layers with different"},
		// test_one_sided_all2all_default_follows_supported_top_k
		{"top_k 5", "", model(hgx("10.0"), func(m *pack.OneSidedModel) { m.TopK = 5 }), ag, "top_k=5"},
		{"top_k 22", "", model(hgx("10.0"), func(m *pack.OneSidedModel) { m.TopK = 22 }), one, ""},
		// test_one_sided_all2all_default_follows_explicit_moe_backend
		{"moe_backend auto", "", with(hgx("10.0"), func(d *pack.All2AllDeployment) { d.MoEBackend = "auto" }), one, ""},
		{"moe_backend triton", "", with(hgx("10.0"), func(d *pack.All2AllDeployment) { d.MoEBackend = "triton" }), ag, "moe_backend=\"triton\""},
		{"moe_backend deep_gemm", "", with(hgx("10.0"), func(d *pack.All2AllDeployment) { d.MoEBackend = "deep_gemm" }), ag, "moe_backend=\"deep_gemm\""},
		{"LoRA", "", with(gb200, func(d *pack.All2AllDeployment) { d.LoRA = true }), ag, "LoRA"},
		{"batch invariant", "", with(gb200, func(d *pack.All2AllDeployment) { d.BatchInvariant = true }), ag, "VLLM_BATCH_INVARIANT=1"},
		// A separate MoE drafter shares the communicator (vllm/config/vllm.py:1176-1192).
		{"MoE draft of other top_k", "", with(gb200, func(d *pack.All2AllDeployment) {
			d.Draft = &pack.OneSidedModel{MoE: true, Experts: 128, TopK: 4, DType: "bf16"}
		}), ag, "different num_experts or top_k"},
		{"MoE draft, FP32", "", with(gb200, func(d *pack.All2AllDeployment) {
			d.Draft = &pack.OneSidedModel{MoE: true, Experts: 128, TopK: 8, DType: "fp32"}
		}), ag, "draft model dtype=fp32"},
		{"dense draft", "", with(gb200, func(d *pack.All2AllDeployment) { d.Draft = &pack.OneSidedModel{DType: "fp32"} }), one, ""},
		// Ergo on GB200 with EP (recipes/models/Amazon-FMR/Ergo.yaml@3b3ffc97 leaves all2all_backend unset there).
		{"Ergo (MXFP4 checkpoint)", "", with(gb200, func(d *pack.All2AllDeployment) { d.Model = ergo; d.Model.Quantization = "mxfp4" }), ag, "quantization=\"mxfp4\""},
		{"Ergo-mxfp8 (MXFP8 checkpoint)", "", with(gb200, func(d *pack.All2AllDeployment) { d.Model = ergo; d.Model.Quantization = "mxfp8" }), ag, "quantization=\"mxfp8\""},
		{"Ergo-bf16, online MXFP8", "", with(gb200, func(d *pack.All2AllDeployment) { d.Model = ergo; d.Model.Quantization = "online" }), ag, "quantization=\"online\""},
		{"Ergo-bf16 served BF16", "", with(gb200, func(d *pack.All2AllDeployment) { d.Model = ergo }), one, ""},
		{"Ergo-mxfp8, moe_backend deep_gemm", "", with(gb200, func(d *pack.All2AllDeployment) {
			d.Model = ergo
			d.Model.Quantization = "mxfp8"
			d.MoEBackend = "deep_gemm"
		}), ag, "moe_backend=\"deep_gemm\""},
	} {
		got, why := p.ResolveAll2AllBackend(c.backend, c.d)
		if got != c.want || (c.why == "") != (why == "") || !strings.Contains(why, c.why) {
			t.Errorf("%s: %q (%q), want %q (%q)", c.name, got, why, c.want, c.why)
		}
	}
}

// The binding to passthrough runs after the fallback (vllm/config/vllm.py:2033 before
// kernel.py:644@3b3ffc97): a FlashInfer MoE-EP megakernel is an explicit moe_backend, so "auto"
// falls back to allgather_reducescatter, which binds to passthrough.
func TestAutoBesideASelfCommunicatingMoEBackendIsPassthrough(t *testing.T) {
	p := v0_35.Pack()
	d := pack.All2AllDeployment{ExpertParallel: true, ComputeCapability: "10.0", HostCPU: "grace",
		MoEBackend: "flashinfer_moe_ep_cutedsl", Model: pack.OneSidedModel{MoE: true, Experts: 256, TopK: 8, DType: "bf16"}}
	if got, _ := p.ResolvedAll2AllBackendFor("", "flashinfer_moe_ep_cutedsl", d); got != "passthrough" {
		t.Errorf("auto beside flashinfer_moe_ep_cutedsl runs %q, want passthrough", got)
	}
}
