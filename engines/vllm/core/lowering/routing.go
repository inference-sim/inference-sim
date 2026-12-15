// Original to blis-vllm.

package lowering

import (
	"fmt"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// fp8Channel is the routed-expert format of FP8 weights with one scale per output channel and
// dynamic per-token activation scales (kFp8StaticChannelSym x kFp8DynamicTokenSym,
// compressed_tensors_moe_w8a8_fp8.py:86-111@3b3ffc97).
const fp8Channel = "fp8_channel"

// routedExpertFormat names the format of the stack's routed experts for the backend census below:
// "fp8_block", fp8Channel, "bf16", "nvfp4", or the node's own dtype word for any other. It is "" when
// the stack has no routed experts, and "mixed" when two routed nodes differ.
//
// FP8 is fp8Channel where the graph says so: a Beam graph of a compressed-tensors checkpoint with no
// stated scale, which the deriver writes only for per-channel FP8 weights with dynamic per-token
// activations and refuses for any other group (beam_ct_fp8, substrate/catalog/scripts/
// derive_graph.py:9949-9981). Any other FP8 with no 32-element global scale keeps the "fp8_block"
// label: a graph states no per-tensor or per-channel granularity (model.WeightScale), so the
// per-channel compressed-tensors checkpoints of other families (gemma-4-*-fp8-dynamic,
// llama-4-scout-*-fp8-dynamic) are labelled block (inference-sim/inference-sim#2988).
func routedExpertFormat(g *model.Graph) string {
	found := ""
	for _, lk := range stackKinds(g.LayerKinds, g.Stack) {
		for _, n := range lk.Nodes {
			if n.Op != model.OpGroupedGEMM || n.TopK <= 0 || n.IsSharedExpert() {
				continue
			}
			d := n.WeightDType
			if d == "" {
				d = g.Global.WeightDType
			}
			word := string(d)
			switch {
			case d == model.DTypeFP8 && g.Global.WeightScale == nil && n.WeightScale == nil && beamChannelFP8(g):
				word = fp8Channel
			case d == model.DTypeFP8 && (g.Global.WeightScale == nil || g.Global.WeightScale.Elements != 32):
				word = "fp8_block"
			case d == model.DTypeBF16 || d == model.DTypeFP16:
				word = "bf16"
			}
			if found != "" && found != word {
				return "mixed"
			}
			found = word
		}
	}
	return found
}

// beamChannelFP8 is whether a graph's unscaled FP8 is Beam's per-channel compressed-tensors layout
// (routedExpertFormat).
func beamChannelFP8(g *model.Graph) bool {
	return isBeam(g) && strings.EqualFold(g.Global.QuantMethod, "compressed-tensors")
}

// modularMoEBackends are the stated moe_backend words whose experts classes are all modular for the
// block-FP8, BF16 and NVFP4 weights routingMode resolves: Triton, DeepGEMM, vLLM's CUTLASS,
// FlashInfer's CUTLASS, Marlin and Humming
// (fused_moe/oracle/fp8.py backend_to_kernel_cls, :154-282@3b3ffc97). "triton" is not in the set
// for MXFP4, where it selects the monolithic OpenAI Triton experts (oracle/mxfp4.py).
var modularMoEBackends = map[string]bool{
	"triton": true, "deep_gemm": true, "cutlass": true, "flashinfer_cutlass": true,
	"marlin": true, "humming": true,
}

// moeDispatch is the MoE layers' parallel configuration as the experts classes read it
// (FusedMoEParallelConfig, vllm/model_executor/layers/fused_moe/config.py:1072-1330@3b3ffc97).
type moeDispatch struct {
	// dp is the data-parallel size; all2all is use_all2all_kernels (fused_moe/config.py:1093-1096@3b3ffc97): expert
	// parallelism with dp, pcp or a sequence-parallel MoE input; sp is the sequence-parallel MoE
	// input; eplb is enable_eplb.
	dp          int
	all2all, sp bool
	eplb        bool
	// agrs is use_ag_rs_all2all_kernels, the resolved backend allgather_reducescatter; agrsKnown
	// is false only where the backend is vLLM's "auto" and the release's rules do not resolve it
	// (autoResolved): on a Blackwell part "auto" can choose flashinfer_nvlink_one_sided
	// (vllm/config/parallel.py:105-168@3b3ffc97).
	agrs, agrsKnown bool
}

// routingMode says where the routed MoE layers' expert selection runs, as the experts class vLLM
// 3b3ffc97 resolves decides it: MoERunner._apply_quant_method passes router_logits into a monolithic
// experts kernel and runs router.select_experts as its own launch for a modular one
// (fused_moe/runner/moe_runner.py:647-692@3b3ffc97). The reason is the note to record when the
// answer rests on an assumption or is not resolved; it is "" when the resolution is certain.
//
//   - Hopper (SM90): the TRT-LLM and mxint4 experts require a Blackwell-family part
//     (_supports_current_device, trtllm_fp8_moe.py:200-208@3b3ffc97, trtllm_bf16_moe.py:116-124@3b3ffc97,
//     trtllm_nvfp4_moe.py:226-234@3b3ffc97, trtllm_mxint4_moe.py:44-55@3b3ffc97), so block-FP8 (Triton at
//     expert-parallel width 1, FlashInfer's CUTLASS above it, oracle/fp8.py:128-138@3b3ffc97), BF16
//     and NVFP4 experts, and an INT4 checkpoint's Marlin experts, are all modular: separate.
//   - Blackwell (SM100) with block-FP8, BF16 or NVFP4 experts and the engine's own choice or
//     flashinfer_trtllm: the TRT-LLM class is first in each oracle's order, and its monolithic
//     variant is taken over the modular one when it supports the model's routing method and the
//     parallel configuration (backend_to_kernel_cls returns [Monolithic, Modular];
//     is_supported_config, modular_kernel.py:679-725@3b3ffc97). The monolithic kernels support
//     DeepSeekV3, Renormalize, Sigmoid and MiniMax2 routing (_supports_routing_method,
//     trtllm_fp8_moe.py:443-476@3b3ffc97, trtllm_bf16_moe.py:290-300@3b3ffc97, trtllm_nvfp4_moe.py:527-540@3b3ffc97),
//     the routing every catalog MoE family uses; that is stated as an assumption. They run only
//     without EPLB and, for block-FP8 and BF16, without all-to-all kernels or with the all-gather
//     and reduce-scatter ones, block-FP8 also without a sequence-parallel input; NVFP4 only
//     without all-to-all kernels (_supports_parallel_config, trtllm_fp8_moe.py:225-232@3b3ffc97,
//     trtllm_bf16_moe.py:280-287@3b3ffc97, trtllm_nvfp4_moe.py:519-524@3b3ffc97). Elsewhere the modular
//     TRT-LLM class runs: separate. Above one data-parallel rank the block-FP8 monolithic kernel
//     is handed vLLM's own top-k, so the selection is a launch of its own again (vLLM a14b387d73:
//     moe_runner.py:648-668@3b3ffc97; the naive DP/EP prepare/finalize, which that kernel runs
//     under here, takes precomputed routing, naive_dp_ep.py:350-351@3b3ffc97, trtllm_fp8_moe.py:479-480@3b3ffc97; the
//     padding mask is on by default, VLLM_MOE_SKIP_PADDING, envs.py:1775@3b3ffc97, and the GPU
//     runner always states it, gpu/model_runner.py:1501@3b3ffc97): separate. Otherwise fused.
//   - Per-channel FP8 (fp8Channel) on SM90 or SM100 with the engine's choice or a stated modular
//     backend: separate, as no TRT-LLM or FlashInfer CUTLASS class takes it (the Beam MoE-backend
//     oracle, oracle/beammoe, records vLLM's CUTLASS experts for it). A stated flashinfer_trtllm for
//     it is refused before routingMode runs: by vLLM's own message (fp8ChannelTRTLLMRefusal off SM100,
//     beamMoE on it).
//   - A stated modular backend: separate.
//   - Anything else (MXFP4, MXFP8, INT4 on Blackwell, a part of another family, a stated backend
//     outside both sets, or a Blackwell answer that turns on an "auto" all-to-all backend): not
//     stated, with the reason.
func routingMode(g *model.Graph, c *lowerContext, stated string, d moeDispatch) (plan.MoERouting, string) {
	format := routedExpertFormat(g)
	if format == "" {
		return plan.RoutingNotStated, ""
	}
	backend := strings.ReplaceAll(strings.ToLower(stated), "-", "_")
	if backend == "auto" {
		backend = ""
	}
	engineChoice := backend == "" || backend == "flashinfer_trtllm"
	resolvable := format == "fp8_block" || format == "bf16" || format == "nvfp4"
	switch {
	case format == fp8Channel && (c.family == 9 || c.family == 10) && (backend == "" || modularMoEBackends[backend]):
		// No TRT-LLM class takes per-channel FP8 weights (_supports_quant_scheme, trtllm_fp8_moe.py:257-266,
		// :423-433@3b3ffc97), nor does FlashInfer's CUTLASS (flashinfer_cutlass_moe.py:183-217@3b3ffc97), so
		// the engine's own choice is vLLM's CUTLASS (TritonOrCutlassExperts, oracle/beammoe), a stated
		// modular backend is itself, and every one is modular: separate.
		return plan.RoutingSeparate, ""
	case c.family == 9 && backend != "flashinfer_trtllm" && (backend == "" || modularMoEBackends[backend]) &&
		(resolvable || format == string(model.DTypeINT4)):
		return plan.RoutingSeparate, ""
	case c.family == 10 && resolvable && modularMoEBackends[backend]:
		return plan.RoutingSeparate, ""
	case c.family == 10 && resolvable && engineChoice:
		mode := func(agrs bool) plan.MoERouting {
			mono := !d.eplb
			switch format {
			case "fp8_block":
				mono = mono && (!d.all2all || agrs) && !d.sp
			case "bf16":
				mono = mono && (!d.all2all || agrs)
			case "nvfp4":
				mono = mono && !d.all2all
			}
			if !mono || format == "fp8_block" && d.dp > 1 {
				return plan.RoutingSeparate
			}
			return plan.RoutingFused
		}
		r := mode(d.agrs)
		if !d.agrsKnown && d.all2all && r != mode(!d.agrs) {
			return plan.RoutingNotStated, "whether the TRT-LLM monolithic experts run turns on the all-to-all " +
				"backend vLLM's \"auto\" chooses on this part (flashinfer_nvlink_one_sided or " +
				"allgather_reducescatter), which this release's rules do not resolve, so no selection launch is counted"
		}
		if r == plan.RoutingSeparate {
			return r, ""
		}
		return r, "the TRT-LLM monolithic experts are first in the oracle's order and take " +
			"router logits; the model's routing method is taken to be one they support " +
			"(DeepSeekV3, Renormalize, Sigmoid or MiniMax2), as every catalog MoE family's is"
	}
	return plan.RoutingNotStated, "the experts class vLLM resolves for " + format + " routed experts" +
		" (moe_backend " + strconvQuote(stated) + ") is not resolved here, so no selection launch is counted"
}

// fp8ChannelTRTLLMRefusal is vLLM's refusal of a stated moe_backend "flashinfer_trtllm" for per-channel
// FP8 routed experts off the SM100 family. The compressed-tensors per-channel W8A8 method selects its
// backend with select_fp8_moe_backend (compressed_tensors_moe_w8a8_fp8.py:106-112@3b3ffc97), which
// takes a stated backend through return_or_raise (fused_moe/oracle/fp8.py:478-502@3b3ffc97): both
// TRT-LLM FP8 classes (backend_to_kernel_cls, :156-163) refuse a part outside the SM100 family first
// (_supports_current_device, trtllm_fp8_moe.py:200-208; is_supported_config, modular_kernel.py:
// 689-691@3b3ffc97), and the last rejection is raised (fused_moe/oracle/base.py:336-342@3b3ffc97), the
// device named by CudaPlatform.device_name, "cuda" (vllm/platforms/cuda.py:264@3b3ffc97). On SM100
// the same call raises for the quantization scheme instead, which the Beam MoE-backend oracle records
// (beamMoEOnSM100), so that family is left to it, as is a chip with no stated capability.
func fp8ChannelTRTLLMRefusal(g *model.Graph, family int, stated string) error {
	backend := strings.ReplaceAll(strings.ToLower(stated), "-", "_")
	if backend != "flashinfer_trtllm" || routedExpertFormat(g) != fp8Channel || family <= 0 || family == 10 {
		return nil
	}
	return fmt.Errorf("vLLM 3b3ffc97 refuses moe_backend %q for per-channel FP8 routed experts on SM%d: \"Fp8 MoE "+
		"backend 'FLASHINFER_TRTLLM' does not support the deployment configuration since kernel does not support "+
		"current device cuda.\" (vllm/model_executor/layers/fused_moe/oracle/base.py:338@3b3ffc97; the TRT-LLM FP8 "+
		"experts run on the SM100 family only, trtllm_fp8_moe.py:200-208@3b3ffc97); leave moe_backend unstated for vLLM's own "+
		"choice of experts", stated, family*10)
}

func strconvQuote(s string) string { return `"` + s + `"` }
