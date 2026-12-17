// Original to blis-vllm.

package pack

import (
	"fmt"
	"slices"
)

// OneSidedAll2All is the data of vLLM's choice of flashinfer_nvlink_one_sided for
// all2all_backend "auto": the platforms it was measured to win on and the models its dispatch
// carries.
type OneSidedAll2All struct {
	// Backend is the backend "auto" picks where it applies, flashinfer_nvlink_one_sided.
	Backend string
	// RackCapabilityMajor is the compute capability family of the Grace and Vera NVL racks
	// (GB200, GB300, VR200), on an ARM host (_is_gb200_gb300_or_vr200).
	RackCapabilityMajor int
	// HGXCapabilities are the capabilities of the x86 HGX boards (B200, B300) it applies to on
	// one node (_is_hgx_b200_or_b300).
	HGXCapabilities []string
	// SupportedTopK are the top_k values the pinned FlashInfer one-sided kernel accepts
	// (_ONE_SIDED_SUPPORTED_TOP_K).
	SupportedTopK map[int]bool
}

// OneSidedModel is what _one_sided_model_unsupported_reason reads of a model: ModelConfig as
// vLLM resolves it.
type OneSidedModel struct {
	// MoE is model_config.is_moe.
	MoE bool
	// HeterogeneousMoE is MoE layers that differ in num_experts or top_k (block_configs).
	HeterogeneousMoE bool
	// Experts and TopK are get_num_experts and get_num_experts_per_tok.
	Experts, TopK int
	// Quantization is model_config.quantization as _verify_quantization settles it ("" none).
	Quantization string
	// DType is model_config.dtype for an unquantized model: bf16, fp16, fp32.
	DType string
	// FP8Block128 is quantization_config.weight_block_size == [128, 128].
	FP8Block128 bool
}

// All2AllDeployment is what the "auto" resolution reads of a deployment beside the backend.
type All2AllDeployment struct {
	ExpertParallel bool
	// ElasticEP is enable_elastic_ep, which no deployment here can state.
	ElasticEP bool
	// ComputeCapability ("10.0") and HostCPU ("grace", "x86") identify the platform.
	ComputeCapability string
	HostCPU           string
	// OneNode is the HGX condition on the launch: nnodes == 1, data_parallel_size_local 0 or
	// data_parallel_size, and an executor of mp, uni or ray.
	OneNode bool
	// LoRA is a lora_config.
	LoRA bool
	// MoEBackend is kernel_config.moe_backend, "" or "auto" for the default.
	MoEBackend string
	// BatchInvariant is VLLM_BATCH_INVARIANT=1.
	BatchInvariant bool
	// Model is the target; Draft a separate drafter checkpoint (nil for none), with
	// DraftMoEBackend its speculative moe_backend.
	Model           OneSidedModel
	Draft           *OneSidedModel
	DraftMoEBackend string
}

func autoMoEBackend(b string) bool { b = NormalizeMoEBackend(b); return b == "" || b == "auto" }

// prefersOneSided is _prefers_one_sided_all2all (vllm/config/parallel.py:105-126@3b3ffc97).
func (o *OneSidedAll2All) prefersOneSided(d All2AllDeployment) bool {
	if !d.ExpertParallel || d.ElasticEP {
		return false
	}
	var major, minor int
	if _, err := fmt.Sscanf(d.ComputeCapability, "%d.%d", &major, &minor); err != nil {
		return false
	}
	// _is_gb200_gb300_or_vr200 (:75-87): CUDA, an ARM host, capability family 100.
	if d.HostCPU == "grace" && major == o.RackCapabilityMajor {
		return true
	}
	// _is_hgx_b200_or_b300 (:90-102) on one physical node.
	return d.OneNode && d.HostCPU == "x86" && slices.Contains(o.HGXCapabilities, d.ComputeCapability)
}

// modelUnsupported is _one_sided_model_unsupported_reason (vllm/config/vllm.py:426-449@3b3ffc97).
func (o *OneSidedAll2All) modelUnsupported(m OneSidedModel) string {
	if m.HeterogeneousMoE {
		return "MoE layers with different num_experts or top_k"
	}
	if m.TopK != 0 && !o.SupportedTopK[m.TopK] {
		return fmt.Sprintf("top_k=%d", m.TopK)
	}
	switch m.Quantization {
	case "":
		if m.DType == "bf16" || m.DType == "fp16" {
			return ""
		}
		return "dtype=" + m.DType
	case "modelopt_fp4":
		return ""
	case "fp8":
		if m.FP8Block128 {
			return ""
		}
	}
	return fmt.Sprintf("quantization=%q", m.Quantization)
}

// OneSidedUnsupported is VllmConfig._one_sided_all2all_unsupported_reason
// (vllm/config/vllm.py:1157-1193@3b3ffc97): why the deployment cannot run the one-sided
// dispatch, or "".
func (o *OneSidedAll2All) OneSidedUnsupported(d All2AllDeployment) string {
	if d.LoRA {
		return "LoRA"
	}
	if !autoMoEBackend(d.MoEBackend) {
		return fmt.Sprintf("moe_backend=%q", d.MoEBackend)
	}
	if d.BatchInvariant {
		return "VLLM_BATCH_INVARIANT=1"
	}
	if r := o.modelUnsupported(d.Model); r != "" {
		return r
	}
	if dr := d.Draft; dr != nil && dr.MoE {
		if !autoMoEBackend(d.DraftMoEBackend) {
			return fmt.Sprintf("draft moe_backend=%q", d.DraftMoEBackend)
		}
		if r := o.modelUnsupported(*dr); r != "" {
			return "draft model " + r
		}
		if d.Model.MoE && (dr.Experts != d.Model.Experts || dr.TopK != d.Model.TopK) {
			return "a draft model with different num_experts or top_k"
		}
	}
	return ""
}

// ResolveAll2AllBackend is the backend vLLM runs for a stated all2all_backend in deployment d,
// and why when "auto" fell back from the one-sided backend. It is the two steps of the pin, in
// their order:
//
//  1. ParallelConfig: _resolve_all2all_backend (vllm/config/parallel.py:129-172@3b3ffc97, called
//     at :708): pplx and naive run as allgather_reducescatter; "auto" is the one-sided backend
//     where _prefers_one_sided_all2all holds, else allgather_reducescatter; the one-sided backend
//     without expert parallelism is allgather_reducescatter. FlashInfer's one-sided module is
//     taken to be installed (has_flashinfer_nvlink_one_sided): it ships with the vLLM images.
//  2. VllmConfig._maybe_fall_back_from_auto_one_sided_all2all (vllm/config/vllm.py:1195-1211@3b3ffc97,
//     called at :2033, before the MoE-EP binding to passthrough): a one-sided backend "auto"
//     picked falls back to allgather_reducescatter for a deployment it does not support. A
//     one-sided backend stated by name is kept.
//
// A deprecated alias is then replaced by the backend that runs (All2AllBackendRenames). With no
// OneSidedAll2All rule it is EffectiveAll2AllBackend.
func (p *Pack) ResolveAll2AllBackend(backend string, d All2AllDeployment) (string, string) {
	o := p.OneSidedAll2All
	if o == nil {
		return p.EffectiveAll2AllBackend(backend), ""
	}
	if backend == "" {
		backend = p.DefaultAll2AllBackend
	}
	const ag = "allgather_reducescatter"
	if backend == "pplx" || backend == "naive" {
		return ag, ""
	}
	auto := backend == "auto"
	if auto {
		if !o.prefersOneSided(d) {
			return ag, ""
		}
		backend = o.Backend
	}
	if backend == o.Backend {
		if !d.ExpertParallel {
			return ag, ""
		}
		if auto {
			if r := o.OneSidedUnsupported(d); r != "" {
				return ag, "all2all_backend='auto': using 'allgather_reducescatter' instead of '" + o.Backend +
					"', which does not support " + r
			}
		}
	}
	if to, ok := p.All2AllBackendRenames[backend]; ok {
		return to, ""
	}
	return backend, ""
}

// ResolvedAll2AllBackendFor is ResolvedAll2AllBackend in deployment d: the backend
// ResolveAll2AllBackend gives, bound to passthrough beside a self-communicating MoE backend
// when it is allgather_reducescatter (bind_passthrough_all2all_backend,
// vllm/config/kernel.py:223-257@3b3ffc97, which runs after the fallback).
func (p *Pack) ResolvedAll2AllBackendFor(backend, moeBackend string, d All2AllDeployment) (string, string) {
	eff, why := p.ResolveAll2AllBackend(backend, d)
	if eff == p.EffectiveAll2AllBackend("") && p.SelfCommunicatingMoEBackends[NormalizeMoEBackend(moeBackend)] {
		return "passthrough", ""
	}
	return eff, why
}
