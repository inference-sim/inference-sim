// Original to blis-vllm.

package lowering

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// megaMoEBackend is vLLM's native MegaMoE backend, NATIVE_MEGA_MOE_BACKENDS
// (vllm/config/kernel.py:192@3b3ffc97): the one backend whose MoE layers are built from DeepGEMM's
// MegaMoE kernel by the model's own code rather than through FusedMoE.
const megaMoEBackend = "deep_gemm_mega_moe"

// runsMegaMoEBackend is whether the deployment names megaMoEBackend.
func runsMegaMoEBackend(eng vllmsettings.Settings) bool {
	return strings.ReplaceAll(strings.ToLower(strings.TrimSpace(eng.MoEBackend)), "-", "_") == megaMoEBackend
}

// megaMoE is how one architecture's vLLM code runs its MoE layers under megaMoEBackend: one DeepGEMM
// launch that writes the rank's tokens into a symmetric buffer every expert-parallel rank maps and
// returns the combined output, with no torch.distributed collective in the step
// (DeepGemmMegaMoEExperts.forward, vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:
// 989-1108@3b3ffc97: prepare_megamoe_inputs at :1079 or prepare_megamoe_nvfp4_inputs at :1051, the
// kernel at :1098; the CPU barrier at :967-974 runs before the first launch only). Each model wires
// the class in itself and decides whether the shared expert runs inside the launch and whether the
// residual stream is sequence-parallel, so those are the rule's.
type megaMoE struct {
	// arch is the architecture, for the plan's notes.
	arch string
	// sequenceParallel is whether the model's code token-shards its residual stream under MegaMoE on
	// this layout, where the lowering, not the rules pack, decides it; nil where the pack decides it
	// (DeepSeek-V4 and V4.1, pack.ModelSequenceParallel) or the model has none.
	sequenceParallel func(pl deployment.Parallelism) bool
	// denseMLPPairs is how many all-gather and reduce-scatter pairs a dense layer's MLP adds under
	// that sequence parallelism: 1 for an MLP that stays tensor-parallel, 0 for one built
	// replicated, which needs no collective. Attention adds its one pair on every layer.
	denseMLPPairs int
	// tokenSharded is the roles of the nodes that run on the rank's token shard under it.
	tokenSharded []string
	// fused is the roles of the GEMMs the launch runs inside it on this layout; nil when none.
	fused func(g *model.Graph, lay layout) []string
	// notes states how the rule's terms are priced where no coefficient measures them.
	notes func(eng vllmsettings.Settings, sp bool, note func(name, value, reason string))
}

// sharedExpertRoles are the graph roles of a shared expert's two GEMMs, as the catalog graphs of the
// models below name them.
var sharedExpertRoles = []string{"shared_down", "shared_gate_up"}

// megaMoEOf is the MegaMoE rule for the pool, nil where the pool does not run MegaMoE or the rule is
// not modelled, so its lowering is the one it had before. Ergo's rule is build pr-71223's
// (ergoMegaMoE); every other rule is the pin's, on an SM100-family part only: refuseMegaMoE refuses
// every SM90 pool, with vLLM's message where vLLM refuses it and for want of a coefficient where it
// runs the SM90 kernel (https://github.com/inference-sim/inference-sim/issues/2889).
func megaMoEOf(g *model.Graph, eng vllmsettings.Settings, family int) *megaMoE {
	if g == nil {
		return nil
	}
	if ergoMegaMoE(g, eng) {
		return &ergoMegaMoERule
	}
	if eng.VLLMBuild != "" || family != 10 || !runsMegaMoEBackend(eng) || stackRoutedExperts(g) == 0 {
		return nil
	}
	r, ok := megaMoERules[strings.TrimSpace(g.Global.Architecture)]
	if !ok || (r.applies != nil && !r.applies(g)) {
		return nil
	}
	return &r.megaMoE
}

// megaMoENotModelled is why a pin pool that names megaMoEBackend on an SM100-family part keeps the
// generic MoE price although vLLM builds a MegaMoE launch for its architecture, so the Result says the
// launch is not priced; "" where megaMoEOf answers the pool or vLLM builds no MegaMoE for it.
func megaMoENotModelled(g *model.Graph, eng vllmsettings.Settings, family int) string {
	if g == nil || eng.VLLMBuild != "" || !runsMegaMoEBackend(eng) || stackRoutedExperts(g) == 0 {
		return ""
	}
	arch := strings.TrimSpace(g.Global.Architecture)
	// Muse Spark is neither modelled nor refused on SM90 or SM100 (refuseMegaMoE has no Muse case),
	// so it carries the note on both; every other architecture is refused on SM90.
	if family != 10 && (family != 9 || !museSparkArchitectures[arch]) {
		return ""
	}
	const keeps = "; the pool keeps the generic MoE price, its dispatch and combine priced as the framework " +
		"collective the launch does not run"
	if r, ok := megaMoERules[arch]; ok && r.applies != nil && !r.applies(g) {
		return "vLLM builds DeepGEMM MegaMoE for " + arch + " under moe_backend " + strconv.Quote(megaMoEBackend) +
			" (vllm/model_executor/models/registry.py@3b3ffc97), but how it runs this checkpoint's " +
			routedExpertFormat(g) + " routed experts is not modelled (the layer runs MEGA_MOE_MXFP4, " +
			"vllm/models/deepseek_v4/nvidia/model.py:397, kimi_k3/nvidia/model.py:578@3b3ffc97)" + keeps
	}
	if museSparkArchitectures[arch] {
		return "vLLM builds MuseSparkMegaMoEExperts for " + arch + " under moe_backend " +
			strconv.Quote(megaMoEBackend) + " (vllm/models/muse_spark/nvidia/model.py:636@3b3ffc97), with a " +
			"per-step sequence parallelism and a TRT-LLM MoE below a token threshold (:395-404, 546; " +
			"mega_moe.py:63-77@3b3ffc97) a pool plan cannot state, so it is not modelled" + keeps
	}
	return ""
}

// megaMoERule is a pin rule and the checkpoints it is known for.
type megaMoERule struct {
	megaMoE
	// applies is whether vLLM's behaviour is known for the checkpoint; nil is every checkpoint
	// refuseMegaMoE lets through.
	applies func(g *model.Graph) bool
}

// The architectures vLLM 3b3ffc97 builds DeepGemmMegaMoEExperts, or a subclass that keeps its
// forward, for under moe_backend deep_gemm_mega_moe (registry.py:99, 379-382, 430-433, 484-499,
// 544-547, 647-654@3b3ffc97 name the model packages). Muse Spark is not here: it runs its own
// MuseSparkMegaMoEExperts, turns its sequence parallelism on per step by the step's token count, and
// on an NVFP4 checkpoint runs TRT-LLM's MoE at or below 128 (TP 4) or 256 (TP 8) tokens
// (is_sequence_parallel_active, use_hybrid_moe and get_trtllm_token_threshold,
// vllm/models/muse_spark/nvidia/model.py:395-404, 546@3b3ffc97, mega_moe.py:63-77@3b3ffc97), which a
// pool plan cannot state; it keeps the price it had (musefusion.go).
var megaMoERules = map[string]megaMoERule{
	// DeepseekV4MoE._init_mega_moe_experts (vllm/models/deepseek_v4/nvidia/model.py:349-406@3b3ffc97).
	// V4.1 builds the same class (DeepseekV4MoE subclasses it without overriding the MegaMoE path,
	// vllm/models/deepseek_v41/nvidia/model.py:85-87, 147-177@3b3ffc97), and so do the MTP and DSpark
	// drafters' layers (deepseek_v4/nvidia/mtp.py:134, dspark.py:119; deepseek_v41/nvidia/dspark.py:
	// 164@3b3ffc97). The sequence parallelism is the pack's.
	enginefacts.ArchDeepseekV4:  deepseekV4MegaMoE(enginefacts.ArchDeepseekV4),
	enginefacts.ArchDeepseekV41: deepseekV4MegaMoE(enginefacts.ArchDeepseekV41),
	// KimiMoE under use_mega_moe (vllm/models/kimi_k3/nvidia/model.py:550-578@3b3ffc97); K3.1 is
	// served by the same class (registry.py:496-499@3b3ffc97).
	kimiK3Architecture:  kimiK3MegaMoE(kimiK3Architecture),
	kimiK31Architecture: kimiK3MegaMoE(kimiK31Architecture),
	// MiniMaxM3MoE._init_mega_moe (vllm/models/minimax_m3/nvidia/model.py:575-628@3b3ffc97).
	minimaxM3Architecture: {megaMoE: megaMoE{
		arch: minimaxM3Architecture,
		// _use_sequence_parallel (model.py:226-239@3b3ffc97): MegaMoE, expert parallelism and TP > 1.
		sequenceParallel: func(pl deployment.Parallelism) bool { return pl.EnableExpertParallel && pl.TP > 1 },
		// The dense MLP stays tensor-parallel: it all-gathers its input and reduce-scatters its output
		// (MiniMaxM3MLP.forward, model.py:464-485@3b3ffc97).
		denseMLPPairs: 1,
		// The router, fused_topk_bias and the launch run on the shard (_forward_mega_moe_local,
		// model.py:720-733@3b3ffc97), and the shared MLP is built replicated (disable_tp=True,
		// :586-595), so its GEMMs hold their full weight.
		tokenSharded: []string{"experts", "router", "shared_act", "shared_down", "shared_gate_up"},
		// The shared MLP is passed to the launch (:599, 624), which fuses it when it is in one of
		// MEGA_MOE_NVFP4's shared precisions, MXFP8 with 1x32 UE8M0 scales or BF16
		// (deep_gemm_mega_moe.py:171-178, 397-440@3b3ffc97); otherwise it runs apart on the shard
		// (:627-628).
		fused: func(g *model.Graph, _ layout) []string {
			if f := sharedExpertFormat(g); f == "mxfp8" || f == "bf16" {
				return slices.Clone(sharedExpertRoles)
			}
			return nil
		},
		notes: pinMegaMoENotes(minimaxM3Architecture, "vllm/models/minimax_m3/nvidia/model.py:575-628"),
	}},
	// Glm5NextMoE under use_mega_moe builds Glm5NextMegaMoEExperts, which keeps the base forward
	// (vllm/models/glm5next/common/model.py:296-298, 364-412@3b3ffc97; nvidia/mega_moe.py:29-74@3b3ffc97).
	// MegaMoE refuses TP > 1 (model.py:378-381), so there is no sequence parallelism.
	glm5NextArchitecture: {megaMoE: megaMoE{
		arch: glm5NextArchitecture,
		// num_shared_experts=config.n_shared_experts or 0 (model.py:412@3b3ffc97): the launch fuses
		// every shared expert, in the routed format (_fusable_shared_experts, mega_moe.py:70-74), with
		// its full weight, as TP is 1. The MTP layer builds the same MoE (common/mtp.py:252-275@3b3ffc97).
		fused: func(g *model.Graph, _ layout) []string {
			if sharedExpertFormat(g) == "" {
				return nil
			}
			return slices.Clone(sharedExpertRoles)
		},
		notes: pinMegaMoENotes(glm5NextArchitecture, "vllm/models/glm5next/common/model.py:364-412"),
	}},
	// Qwen4ExpMegaMoeBlock builds Qwen4ExpMegaMoEExperts, which keeps the base forward
	// (vllm/models/qwen4_exp/nvidia/model.py:342-343@3b3ffc97; nvidia/mega_moe.py:209, 308-416@3b3ffc97).
	// MegaMoE refuses TP > 1 (mega_moe.py:331-336), so there is no sequence parallelism, and the
	// shared expert is not passed to the launch (:388-400): "the sigmoid-gated shared expert stays
	// unfused" (:8-12).
	qwen4ExpArchitecture: {megaMoE: megaMoE{
		arch:  qwen4ExpArchitecture,
		notes: pinMegaMoENotes(qwen4ExpArchitecture, "vllm/models/qwen4_exp/nvidia/mega_moe.py:308-416"),
	}},
}

// The architectures the rules above name (vllm/model_executor/models/registry.py:430-433, 484-499,
// 544-547, 647-650@3b3ffc97).
const (
	kimiK3Architecture    = "KimiK3ForConditionalGeneration"
	kimiK31Architecture   = "KimiK31ForConditionalGeneration"
	minimaxM3Architecture = "MiniMaxM3SparseForConditionalGeneration"
	glm5NextArchitecture  = "Glm5NextForConditionalGeneration"
	qwen4ExpArchitecture  = "Qwen4ExpForConditionalGeneration"
)

func deepseekV4MegaMoE(arch string) megaMoERule {
	return megaMoERule{
		megaMoE: megaMoE{
			arch: arch,
			// fuse_shared_experts (vllm/models/deepseek_v4/nvidia/model.py:378-403@3b3ffc97): "Native
			// DeepGEMM fusion requires each EP rank to own the complete shared MLP. Sequence parallel
			// replicates those weights while sharding tokens. TP=1 is also naturally replicated. With
			// PP+TP the shared MLP remains tensor-sharded, so retain the serial path." The shared MLP is
			// built replicated under sequence parallelism (DeepseekV4MLP disable_tp, :142-176). An
			// MXFP4-expert checkpoint stores its FP8 linears with UE8M0 scales (DeepseekV4FP8Config
			// .is_scale_e8m0, vllm/models/deepseek_v4/quant_config.py:63-118@3b3ffc97), per 128x128 block
			// or per 1x32, both of which match MEGA_MOE_MXFP4's MXFP8 shared spec (_matches_weight_spec,
			// deep_gemm_mega_moe.py:153-160, 249-267@3b3ffc97). VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION
			// is not modelled (fields.json), so its default, 0, is the only value a pool runs.
			fused: func(g *model.Graph, lay layout) []string {
				f := sharedExpertFormat(g)
				replicated := lay.ModelSequenceParallel || max(lay.TP, 1) == 1
				if (f != "fp8_block" && f != "mxfp8") || !replicated {
					return nil
				}
				return slices.Clone(sharedExpertRoles)
			},
			notes: pinMegaMoENotes(arch, "vllm/models/deepseek_v4/nvidia/model.py:349-406"),
		},
		// The MegaMoE layer runs MEGA_MOE_MXFP4 whatever the checkpoint (model.py:397@3b3ffc97); how
		// vLLM loads another routed format into it is not stated, so only MXFP4 experts are modelled.
		applies: func(g *model.Graph) bool { return routedExpertFormat(g) == string(model.DTypeMXFP4) },
	}
}

func kimiK3MegaMoE(arch string) megaMoERule {
	return megaMoERule{
		megaMoE: megaMoE{
			arch: arch,
			// use_kimi_k3_sequence_parallel (vllm/models/kimi_k3/nvidia/model.py:148-167@3b3ffc97):
			// MegaMoE, expert parallelism and TP > 1, with or without PP. The data-parallel route it
			// also takes without MegaMoE is not modelled here.
			sequenceParallel: func(pl deployment.Parallelism) bool { return pl.EnableExpertParallel && pl.TP > 1 },
			// KimiMLP is replicated under sequence parallelism (disable_tp, model.py:261-286@3b3ffc97)
			// unless VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT, which is not modelled (fields.json; default 0,
			// vllm/envs.py:1790-1792@3b3ffc97), so the dense layer adds no collective.
			denseMLPPairs: 0,
			// The router and grouped top-k, the latent down projection, the launch, the replicated
			// latent up projection and the replicated shared MLP run on the shard (KimiMoE.forward,
			// model.py:720-759@3b3ffc97). The dense layer's MLP also runs on the shard with its full
			// weight; its roles are the DSpark drafter's too, which runs no sequence parallelism,
			// so it is priced tensor-parallel on every token: one layer's weight read under-counted.
			tokenSharded: []string{"experts", "routed_expert_down_proj", "routed_expert_up_proj", "router",
				"shared_act", "shared_down", "shared_gate_up"},
			// DeepGemmMegaMoEExperts(...) passes no shared_experts (model.py:564-578@3b3ffc97), so the
			// shared MLP runs apart and its output is added in the up projection's epilogue (:744-757).
			notes: pinMegaMoENotes(arch, "vllm/models/kimi_k3/nvidia/model.py:550-578"),
		},
		// The layer runs MEGA_MOE_MXFP4 (model.py:578@3b3ffc97); only MXFP4 experts are modelled.
		applies: func(g *model.Graph) bool { return routedExpertFormat(g) == string(model.DTypeMXFP4) },
	}
}

// sharedExpertFormat names the format of the stack's shared-expert gate_up GEMM as DeepGEMM's
// _matches_weight_spec reads it (deep_gemm_mega_moe.py:249-267@3b3ffc97): "bf16", "mxfp8" for FP8
// with one 1-byte scale per 32 elements, "fp8_block" for FP8 with coarser block scales, else the
// dtype's word. It is "" for a graph with no shared expert.
func sharedExpertFormat(g *model.Graph) string {
	for _, lk := range stackKinds(g.LayerKinds, g.Stack) {
		for _, n := range lk.Nodes {
			if n.Op != model.OpGEMM || n.Role != "shared_gate_up" {
				continue
			}
			d := n.WeightDType
			if d == "" {
				d = g.Global.WeightDType
			}
			switch {
			case d == model.DTypeBF16:
				return "bf16"
			case d == model.DTypeFP8 && g.Global.WeightScale != nil && g.Global.WeightScale.Elements == 32 &&
				g.Global.WeightScale.Bytes == 1:
				return "mxfp8"
			case d == model.DTypeFP8:
				return "fp8_block"
			}
			return string(d)
		}
	}
	return ""
}

// refuseMegaMoE refuses a pin pool that names megaMoEBackend where the model's vLLM code refuses it at
// startup, with vLLM's message. DeepSeek-V4's refusals are refuseV4Layouts', and Ergo's build
// pr-71223 ones ergoMegaMoERouting's; an architecture with no MegaMoE path is not refused here.
func refuseMegaMoE(g *model.Graph, eng vllmsettings.Settings, pl deployment.Parallelism, family int) error {
	if eng.VLLMBuild != "" || !runsMegaMoEBackend(eng) || stackRoutedExperts(g) == 0 {
		return nil
	}
	arch := strings.TrimSpace(g.Global.Architecture)
	refuse := func(msg, at string) error {
		return fmt.Errorf("moe_backend %q on %s: %q (%s@3b3ffc97)", megaMoEBackend, arch, msg, at)
	}
	ep := max(pl.TP, 1) * max(pl.DP, 1)
	// The physical experts EPLB runs: an unstated redundant count resolves to the smallest that makes
	// the expert-parallel width divide them (compute_eplb_num_redundant_experts,
	// vllm/config/parallel.py:783-807@3b3ffc97), as the plan's RedundantExperts does.
	physical := stackRoutedExperts(g)
	if eng.EPLB != nil && eng.EPLB.Enabled {
		physical += engineconfig.RedundantExperts(eng.EPLB.NumRedundantExperts, stackRoutedExperts(g), ep)
	}
	switch arch {
	case kimiK3Architecture, kimiK31Architecture:
		if !pl.EnableExpertParallel {
			return refuse("Kimi K3 MegaMoE requires expert parallel. Enable it with --enable-expert-parallel.",
				"vllm/models/kimi_k3/nvidia/model.py:432-436")
		}
		if stackRoutedExperts(g)%ep != 0 {
			return refuse(fmt.Sprintf("Kimi K3 num_experts=%d must be divisible by EP size %d.", stackRoutedExperts(g), ep),
				"vllm/models/kimi_k3/nvidia/model.py:554-558")
		}
	case minimaxM3Architecture:
		// _use_mega_moe (vllm/models/minimax_m3/nvidia/model.py:203-223@3b3ffc97): only a
		// ModelOptMxFp8Config with moe_quant_algo NVFP4 has it, the form a quant_method "mxfp8"
		// checkpoint with NVFP4 routed experts takes (modelopt.py:1299-1370@3b3ffc97).
		if g.Global.QuantMethod != "mxfp8" || routedExpertFormat(g) != string(model.DTypeNVFP4) {
			return refuse("MiniMax M3 MegaMoE requires a checkpoint with NVFP4 routed experts (moe_quant_algo: NVFP4). "+
				"Pick a different moe backend for this checkpoint.", "vllm/models/minimax_m3/nvidia/model.py:211-217")
		}
		if !pl.EnableExpertParallel {
			return refuse("MiniMax M3 MegaMoE requires expert parallel. Enable it with --enable-expert-parallel.",
				"vllm/models/minimax_m3/nvidia/model.py:218-222")
		}
		if stackRoutedExperts(g)%ep != 0 {
			return refuse(fmt.Sprintf("MiniMax M3 MegaMoE needs num_experts=%d divisible by the EP size %d.",
				stackRoutedExperts(g), ep), "vllm/models/minimax_m3/nvidia/model.py:602-606")
		}
		// Every MTP alias is rewritten to "mtp" (vllm/config/speculative.py:1536-1540@3b3ffc97), and MTP
		// builds the draft layers MegaMoE refuses.
		if s := eng.Speculative; s != nil && specMethod(s.Method) == "mtp" {
			return refuse("MiniMax M3 MegaMoE does not support MTP draft layers.",
				"vllm/models/minimax_m3/nvidia/model.py:1300-1303")
		}
	case glm5NextArchitecture:
		if !pl.EnableExpertParallel {
			return refuse("GLM-5.3 MegaMoE requires expert parallel. Enable it with --enable-expert-parallel, "+
				"or pick a different moe backend.", "vllm/models/glm5next/common/model.py:373-377")
		}
		if max(pl.TP, 1) != 1 {
			return refuse("GLM-5.3 MegaMoE requires tensor_parallel_size=1 (DP + EP).",
				"vllm/models/glm5next/common/model.py:378-381")
		}
		// A quantization config with no weight_block_size: of the catalog's methods only a block-FP8
		// checkpoint states one (Fp8Config; ModelOptNvFp4Config states none, modelopt.py:770-905).
		if method := megaMoEQuantMethod(g, eng); method != "" && routedExpertFormat(g) != "fp8_block" {
			return refuse("GLM-5.3 MegaMoE requires a BF16 or a block-FP8 checkpoint (quantization_config.weight_block_size).",
				"vllm/models/glm5next/common/model.py:388-393")
		}
		if physical%ep != 0 {
			return refuse(fmt.Sprintf("n_physical_experts=%d must be divisible by ep_size=%d.", physical, ep),
				"vllm/models/glm5next/common/model.py:394-398")
		}
	case qwen4ExpArchitecture:
		if !pl.EnableExpertParallel {
			return refuse("Qwen4Exp MegaMoE requires expert parallel. Enable it with --enable-expert-parallel.",
				"vllm/models/qwen4_exp/nvidia/mega_moe.py:319-323")
		}
		if max(pl.TP, 1) > 1 {
			return refuse("Qwen4Exp MegaMoE supports tensor parallel size 1; scale out with --data-parallel-size instead.",
				"vllm/models/qwen4_exp/nvidia/mega_moe.py:331-336")
		}
		// _checkpoint_expert_format (mega_moe.py:108-138@3b3ffc97): BF16, 128x128 block-FP8, MXFP8 or
		// MXFP4 experts; any other stored format raises.
		// routedExpertFormat names FP8 with 1x32 scales, MXFP8, by its dtype word.
		switch routedExpertFormat(g) {
		case "bf16", "fp8_block", string(model.DTypeMXFP4), string(model.DTypeFP8):
		default:
			return refuse("Qwen4Exp MegaMoE reads BF16, 128x128 block-FP8, MXFP8 or MXFP4 experts.",
				"vllm/models/qwen4_exp/nvidia/mega_moe.py:130-138")
		}
		if physical%ep != 0 {
			return refuse(fmt.Sprintf("%d experts do not divide evenly over %d EP ranks.", physical, ep),
				"vllm/models/qwen4_exp/nvidia/mega_moe.py:348-352")
		}
	default:
		return nil
	}
	// check_deep_gemm_mega_moe_supported (deep_gemm_mega_moe.py:213-241@3b3ffc97), from every model's
	// experts constructor.
	switch family {
	case 10:
		return nil
	case 9:
	default:
		return refuse("DeepGEMM MegaMoE requires SM90 or SM100 GPUs.",
			"vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:234")
	}
	// On SM90 only MXFP4 and the SM90 block-FP8 formats run (:227-232), and MXFP4 runs as
	// MEGA_MOE_MXFP4_SM90, whose one activation is swiglu (:193-202, 333-343@3b3ffc97).
	format, activation := megaMoEFormat(g, eng, arch, family)
	if format != string(model.DTypeMXFP4) && format != "fp8_block_sm90" {
		return refuse("DeepGEMM MegaMoE on SM90 supports MXFP4 and block-FP8 experts only, not "+format+".",
			"vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:227-232")
	}
	if format == string(model.DTypeMXFP4) && activation != "swiglu" {
		return refuse("DeepGEMM MegaMoE mxfp4 experts support ['swiglu'], not '"+activation+"'.",
			"vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:333-343")
	}
	// vLLM runs the SM90 kernel here; no coefficient prices it, so BLIS refuses it rather than price
	// it as another kernel, as refuseV4Layouts does for DeepSeek-V4.
	return fmt.Errorf("moe_backend %q on %s (SM90): vLLM runs DeepGEMM's SM90 MegaMoE kernel for %s experts here "+
		"(vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:193-211, 227-232@3b3ffc97), and no coefficient "+
		"prices an SM90 mega-MoE kernel, so BLIS does not model it (https://github.com/inference-sim/inference-sim/issues/2889)",
		megaMoEBackend, arch, format)
}

// megaMoEFormat is the MegaMoE weight format (MegaMoEWeightFormat.name) and the activation the model's
// experts constructor hands DeepGemmMegaMoEExperts on a part of this family, for an architecture
// refuseMegaMoE lets through to the platform check.
func megaMoEFormat(g *model.Graph, eng vllmsettings.Settings, arch string, family int) (format, activation string) {
	switch arch {
	case kimiK3Architecture, kimiK31Architecture:
		// MEGA_MOE_MXFP4 with MegaMoEActivation("situ") (vllm/models/kimi_k3/nvidia/model.py:564-578@3b3ffc97).
		return string(model.DTypeMXFP4), "situ"
	case minimaxM3Architecture:
		// MEGA_MOE_NVFP4, swiglu (vllm/models/minimax_m3/nvidia/model.py:608-626@3b3ffc97).
		return string(model.DTypeNVFP4), "swiglu"
	case glm5NextArchitecture:
		// BF16 without a block size, else FP8_BLOCK_SM90 on SM90 and MXFP8 on SM100, swiglu
		// (vllm/models/glm5next/nvidia/mega_moe.py:56-68@3b3ffc97; common/model.py:413@3b3ffc97).
		// refuseMegaMoE admits only the catalog's 128x128 block-FP8 checkpoint with a block size.
		if megaMoEQuantMethod(g, eng) == "" {
			return "bf16", "swiglu"
		}
		if family == 9 {
			return "fp8_block_sm90", "swiglu"
		}
		return "mxfp8", "swiglu"
	case qwen4ExpArchitecture:
		// mega_moe_expert_formats (vllm/models/qwen4_exp/nvidia/mega_moe.py:141-184@3b3ffc97): BF16 as
		// MEGA_MOE_BF16, block-FP8 requantized to MEGA_MOE_MXFP8, MXFP8 and MXFP4 as stored; the
		// default activation, swiglu (deep_gemm_mega_moe.py:59@3b3ffc97).
		switch routedExpertFormat(g) {
		case "bf16":
			return "bf16", "swiglu"
		case string(model.DTypeMXFP4):
			return string(model.DTypeMXFP4), "swiglu"
		}
		return "mxfp8", "swiglu"
	}
	return "", ""
}

// megaMoEQuantMethod is the quantization method the pool serves the checkpoint with: the stated one,
// else the checkpoint's.
func megaMoEQuantMethod(g *model.Graph, eng vllmsettings.Settings) string {
	if q := strings.TrimSpace(eng.Quantization); q != "" {
		return strings.ToLower(q)
	}
	return g.Global.QuantMethod
}

// megaMoESequenceParallelCollectives rewrites a layer's collectives for a model whose code keeps the
// residual stream token-sharded between layers under MegaMoE: each attention all-gathers its normed
// input and reduce-scatters its output (sp_all_gather, sp_reduce_scatter,
// vllm/models/common/ops/sequence_parallel.py@3b3ffc97) instead of all-reducing it, and a dense
// layer's MLP adds pairs more pairs. The MegaMoE launch reduces nothing itself, so no all-reduce of
// the target's layers runs. Both collectives move the BF16 hidden state, hidden x 2 bytes a token;
// the graph states no node for them. The drafter's layers keep theirs.
func megaMoESequenceParallelCollectives(g *model.Graph, kinds []model.LayerKind, runs []plan.CollectiveRun,
	densePairs int) []plan.AddedCollective {
	for i, r := range runs {
		if r.Op == string(model.OpAllReduce) && strings.HasPrefix(r.Section, "layer:") &&
			!strings.HasPrefix(r.Section, plan.LayerSection(plan.DraftKindPrefix)) {
			runs[i].Runs = false
		}
	}
	bytes := g.Global.HiddenSize * megaMoEActivationBytes
	var out []plan.AddedCollective
	for _, lk := range kinds {
		pairs := 1
		if !layerRunsRoutedExperts(lk.Nodes) {
			pairs += densePairs
		}
		for range pairs {
			out = append(out,
				plan.AddedCollective{Section: plan.LayerSection(lk.ID), Op: string(model.OpAllGather), BytesPerToken: bytes},
				plan.AddedCollective{Section: plan.LayerSection(lk.ID), Op: string(model.OpReduceScatter), BytesPerToken: bytes})
		}
	}
	return out
}

// megaMoEActivationBytes is the width of the residual stream the sequence-parallel collectives move,
// BF16 (the model dtype).
const megaMoEActivationBytes = 2

// pinMegaMoENotes states how a pin MegaMoE pool's terms are priced where no coefficient measures them
// (at is the model code that builds the launch). Assumptions, each unmeasured, named so a Result says
// so:
//
//   - The launch is priced as its parts: the routed grouped GEMM by its weight format's ramp, a fused
//     shared expert's GEMMs each at the longer of its compute and its weight read, and the dispatch and
//     combine as its bytes at the expert group's link rates with no NCCL launch floor, whatever routed
//     all2all backend is stated (lower). No overlap of the communication with the GEMMs is credited.
//   - Padding rows are not routed (MoESkipsPadding).
//   - Under the model's own sequence parallelism, the last hidden state's all-gather before the head,
//     one a step, is not priced.
func pinMegaMoENotes(arch, at string) func(vllmsettings.Settings, bool, func(name, value, reason string)) {
	return func(_ vllmsettings.Settings, sp bool, note func(name, value, reason string)) {
		note("mega_moe", "priced as its parts",
			"no coefficient measures DeepGEMM MegaMoE; the routed experts are priced by their weight format's grouped "+
				"GEMM, a shared expert the launch fuses at the longer of its compute and its weight read, and the in-kernel "+
				"dispatch and combine as its bytes "+
				"at the expert group's link rates with no NCCL launch floor, as the kernel moves them itself over a "+
				"symmetric buffer (vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:989-1108@3b3ffc97), with no "+
				"overlap credit; a stated routed all2all backend is not run, as the launch never uses it; padding rows "+
				"are not routed (prepare_megamoe.py:110-158@3b3ffc97) ("+at+"@3b3ffc97, "+arch+")")
		if sp {
			note("sequence_parallel_final_gather", "not priced",
				"the residual's last all-gather before the head runs once a step under "+arch+"'s MegaMoE sequence "+
					"parallelism and is not priced")
		}
	}
}

// ergoMegaMoERule is build pr-71223's ErgoMegaMoE (ergo_megamoe.go). Its dispatch and combine run
// inside the one DeepGEMM launch: DeepGemmMegaMoEExperts.forward writes the rank's tokens and their
// top-k ids into the symmetric buffer (prepare_megamoe_inputs into symm_buffer,
// vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:1255-1268@42df5c5d) and one kernel call
// returns the combined output (:1277-1284@42df5c5d); ErgoMegaMoE.forward is the gate,
// fused_topk_bias and that call (vllm/models/ergo/nvidia/mega_moe.py:264-276@42df5c5d). Under the
// sequence-parallel residual (model.py:7-12@42df5c5d) attention's wo (attention.py:58,111-112,137)
// and, on a dense layer, ErgoMLP's down (moe.py:89,97-101) all-gather their input and reduce-scatter
// their output; ErgoMegaMoE reduces nothing itself (mega_moe.py:277-279@42df5c5d).
var ergoMegaMoERule = megaMoE{
	arch: ergoArchitecture,
	// use_sequence_parallel (vllm/models/ergo/nvidia/model.py:50-58@42df5c5d).
	sequenceParallel: func(pl deployment.Parallelism) bool { return pl.EnableExpertParallel && pl.TP > 1 },
	// ErgoMLP stays tensor-parallel on a dense layer (moe.py:89,97-101@42df5c5d).
	denseMLPPairs: 1,
	tokenSharded:  ergoTokenSharded,
	fused:         func(*model.Graph, layout) []string { return slices.Clone(ergoMegaMoEFused) },
	notes:         ergoMegaMoENotes,
}

// MoESkipsPadding is whether the pool's MoE routes no padding row, so the data-parallel lockstep
// pad and an idle rank's dummy batch reach neither the dispatch nor the routed experts (the
// engine's lockstep then hands the experts only the group's real tokens, core/kernelmodel). It holds
// for every pool megaMoEOf answers, under VLLM_MOE_SKIP_PADDING's default 1
// (vllm/envs.py:1775@3b3ffc97, the same line at 42df5c5d):
//   - the GPU runner marks the rows past the scheduled tokens as padding
//     (vllm/v1/worker/gpu/model_runner.py:1501-1504@3b3ffc97), and a dummy batch that is not the
//     memory profile is padding whole (is_padding=not is_profile, :2016@3b3ffc97);
//   - DeepGemmMegaMoEExperts.forward passes that mask to prepare_megamoe_inputs
//     (deep_gemm_mega_moe.py:1023-1027, 1051-1092@3b3ffc97; :1199-1203, 1263@42df5c5d), which gives
//     each padded token expert id -1 and weight 0, "padding is unrouted" (prepare_megamoe.py:110,
//     128, 158@3b3ffc97), so the kernel neither sends it to an expert rank nor runs an expert on it.
//     Under the model's own sequence parallelism the model hands the launch its shard's mask
//     (sp_padding_mask: deepseek_v4/nvidia/model.py:1009, deepseek_v41/nvidia/model.py:1298,
//     kimi_k3/nvidia/model.py:1288, minimax_m3/nvidia/model.py:1583@3b3ffc97).
//
// The pad rows still run the dense layers and the replicated shared expert, which see every row. A
// stated VLLM_MOE_SKIP_PADDING is refused as not modelled (fields.json), so the default is the only
// value a pool can run. family is the part's compute capability major.
func MoESkipsPadding(g *model.Graph, e engineconfig.Engine, family int) bool {
	return g != nil && stackRoutedExperts(g) > 0 && megaMoEOf(g, vllmsettings.Of(e), family) != nil
}
