// Original to blis-vllm.

package lowering

import (
	"fmt"
	"slices"
	"strings"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// This file is build pr-71223 only (engineconfig.BuildMegaMoESP): the pin 3b3ffc97 plus
// `vllm-project/vllm#71223` at 42df5c5d3588efcce8cd643aa311da26443c223f. Every function here answers
// nothing for a pool that runs the pin, so the pin's lowering is unchanged.

const ergoMegaMoEBackend = "deep_gemm_mega_moe"

// ergoMegaMoE is whether the pool runs Ergo's MoE layers as ErgoMegaMoE: build pr-71223 builds it for
// every MoE layer when kernel_config.moe_backend is deep_gemm_mega_moe
// (vllm/models/ergo/nvidia/model.py:99-102@42df5c5d); the pin refuses that backend for Ergo
// (ergoMoEOnSM100).
func ergoMegaMoE(g *model.Graph, eng vllmsettings.Settings) bool {
	return eng.VLLMBuild == engineconfig.BuildMegaMoESP &&
		strings.TrimSpace(g.Global.Architecture) == ergoArchitecture &&
		strings.ReplaceAll(strings.ToLower(eng.MoEBackend), "-", "_") == ergoMegaMoEBackend
}

// ergoMegaMoEDispatchInKernel is whether ErgoMegaMoE's dispatch and combine run inside its one
// DeepGEMM launch rather than as collectives. DeepGemmMegaMoEExperts.forward writes the rank's
// tokens and their top-k ids into a symmetric buffer every EP rank maps (prepare_megamoe_inputs into
// symm_buffer, vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:1255-1268@42df5c5d), and
// one kernel call takes that buffer and returns the combined output
// (getattr(deep_gemm, fmt.kernel)(y, l1, l2, symm_buffer, ...), :1277-1284@42df5c5d). Nothing in the
// step calls torch.distributed or the all2all manager (the CPU barrier at :1149 runs before the
// first launch only), so no NCCL collective, and no NCCL launch floor, is paid per layer.
// ErgoMegaMoE.forward is the gate, fused_topk_bias and that call (vllm/models/ergo/nvidia/
// mega_moe.py:264-276@42df5c5d).
func ergoMegaMoEDispatchInKernel(g *model.Graph, eng vllmsettings.Settings) bool {
	return ergoMegaMoE(g, eng)
}

// MoESkipsPadding is whether the pool's MoE routes no padding row, so the data-parallel lockstep
// pad and an idle rank's dummy batch reach neither the dispatch nor the routed experts (the
// engine's lockstep then hands the experts only the group's real tokens, core/kernelmodel). It holds
// for build pr-71223's ErgoMegaMoE under VLLM_MOE_SKIP_PADDING's default 1
// (vllm/envs.py:1775@42df5c5d; the pin's is the same line, vllm/envs.py:1775@3b3ffc97):
//   - the GPU runner marks the rows past the scheduled tokens as padding
//     (vllm/v1/worker/gpu/model_runner.py:1501-1504@3b3ffc97), and a dummy batch that is not the
//     memory profile is padding whole (is_padding=not is_profile, :2016@3b3ffc97);
//   - DeepGemmMegaMoEExperts.forward passes that mask to prepare_megamoe_inputs
//     (deep_gemm_mega_moe.py:1199-1203, 1263@42df5c5d), which gives each padded token expert id -1
//     and weight 0, "padding is unrouted" (prepare_megamoe.py:110, 128, 158, 558@42df5c5d), so
//     the kernel neither sends it to an expert rank nor runs an expert on it.
//
// The pad rows still run the dense layers and the replicated shared expert, which see every row.
// Only the pr-71223 ErgoMegaMoE path is answered here. A stated VLLM_MOE_SKIP_PADDING is refused as
// not modelled (fields.json), so the default is the only value a pool can run.
func MoESkipsPadding(g *model.Graph, e engineconfig.Engine) bool {
	return g != nil && stackRoutedExperts(g) > 0 && ergoMegaMoE(g, vllmsettings.Of(e))
}

// ergoSequenceParallel is use_sequence_parallel (vllm/models/ergo/nvidia/model.py:50-58@42df5c5d):
// MegaMoE, expert parallelism and TP > 1 token-shard the residual stream between layers.
func ergoSequenceParallel(g *model.Graph, eng vllmsettings.Settings, pl deployment.Parallelism) bool {
	return ergoMegaMoE(g, eng) && pl.EnableExpertParallel && pl.TP > 1
}

// ergoMegaMoERouting is what ErgoMegaMoE.__init__ and DeepGemmMegaMoEExperts.__init__ decide
// (vllm/models/ergo/nvidia/mega_moe.py:168-247, fused_moe/deep_gemm_mega_moe.py:390-470@42df5c5d),
// in their order, for the checkpoint ckpt (ergoCheckpoint). The gate and fused_topk_bias run before
// the MegaMoE launch (mega_moe.py:264-276@42df5c5d), so selection is a launch of its own.
func ergoMegaMoERouting(g *model.Graph, ckpt string, family int, pl deployment.Parallelism,
	eng vllmsettings.Settings) (plan.MoERouting, error) {
	refuse := func(msg, at string) (plan.MoERouting, error) {
		return "", fmt.Errorf("vLLM build %s refuses %s with moe_backend %q: %s (%s@42df5c5d)",
			engineconfig.BuildMegaMoESP, ckpt, ergoMegaMoEBackend, msg, at)
	}
	if !pl.EnableExpertParallel {
		return refuse("Ergo MegaMoE requires expert parallel. Enable it with --enable-expert-parallel.",
			"vllm/models/ergo/nvidia/mega_moe.py:186-190")
	}
	experts, routedN, sharedN := 0, 0, 0
	g.EachNode(func(_ string, n model.Node) {
		switch {
		case runsRoutedExperts(n):
			experts, routedN = n.Experts, n.N
		case n.Op == model.OpGEMM && n.Role == "shared_up":
			sharedN = n.N
		}
	})
	ep := max(pl.TP, 1) * max(pl.DP, 1)
	physical := experts
	if eng.EPLB != nil && eng.EPLB.Enabled {
		physical += engineconfig.RedundantExperts(eng.EPLB.NumRedundantExperts, experts, ep)
	}
	if ep > 0 && physical%ep != 0 {
		return refuse(fmt.Sprintf("%d experts do not divide evenly over %d EP ranks.", physical, ep),
			"vllm/models/ergo/nvidia/mega_moe.py:202-206")
	}
	// _weight_format (mega_moe.py:77-83@42df5c5d): Mxfp4Config is MXFP4, ModelOptMxFp8Config MXFP8,
	// anything else must be the online MXFP8 config (_check_online_mxfp8, :56-67).
	format := "mxfp8"
	switch ckpt {
	case "ergo":
		format = "mxfp4"
	case "ergo-mxfp8", "ergo-bf16+online-mxfp8":
	default:
		return refuse(`Ergo MegaMoE runs MXFP8 routed experts; pass --quantization online --quantization-config '{"moe": "mxfp8"}'.`,
			"vllm/models/ergo/nvidia/mega_moe.py:64-67")
	}
	// check_deep_gemm_mega_moe_supported and the activation check (deep_gemm_mega_moe.py:223-264,
	// 416-427@42df5c5d) with Ergo's ReLU² (mega_moe.py:235).
	switch family {
	case 10:
	case 9:
		if format == "mxfp4" {
			return refuse("DeepGEMM MegaMoE mxfp4 experts support ['swiglu'], not 'relu2'.",
				"vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:419-427")
		}
		return refuse("DeepGEMM MegaMoE on SM90 supports MXFP4 and block-FP8 experts only, not mxfp8.",
			"vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:238-243")
	default:
		return refuse("DeepGEMM MegaMoE requires SM90 or SM100 GPUs.",
			"vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:244-245")
	}
	hidden := g.Global.HiddenSize
	if hidden%256 != 0 || routedN%256 != 0 || routedN > 8192 {
		return refuse("DeepGEMM ReLU² MegaMoE requires hidden and intermediate sizes to be multiples of 256 and "+
			"the intermediate size to be at most 8192.", "vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:252-264")
	}
	// _fusable_shared_experts (mega_moe.py:104-127@42df5c5d). Whether the installed DeepGEMM fuses a
	// BF16 shared expert (_kernel_fuses_shared_experts) is taken as the build vLLM pins
	// (cmake/external_projects/deepgemm.cmake), which the message names.
	if routedN > 0 && sharedN%routedN != 0 {
		return refuse(fmt.Sprintf("Ergo's shared expert width %d is not a multiple of the routed %d.", sharedN, routedN),
			"vllm/models/ergo/nvidia/mega_moe.py:117-121")
	}
	return plan.RoutingSeparate, nil
}

// ergoTokenSharded is the roles of Ergo's nodes that run on the rank's token shard under the
// sequence-parallel residual: the residual norms and mixes, the router and the whole ErgoMegaMoE
// launch, whose shared expert is replicated on every rank (mega_moe.py:161-165@42df5c5d), so its
// GEMMs hold their full weight (the cost model's TokenSharded rule). Attention and ErgoMLP all-gather
// their input and run on every token (attention.py:111-112, moe.py:97-98@42df5c5d). The plan's roles
// cover the drafter's nodes too (plan.TokenShardedRoles), and the DSpark drafter, which is not
// sequence-parallel, has input_norm and post_attn_norm nodes, so those two norms of the target are
// priced on every token: an over-count of two elementwise passes a layer.
var ergoTokenSharded = []string{
	"experts", "post_expert_norm", "post_ffn_norm", "router", "shared_act", "shared_down", "shared_up",
}

// ergoMegaMoEFused is the roles of Ergo's GEMMs that run inside the one MegaMoE launch: the BF16
// shared expert, which ErgoMegaMoE fuses unconditionally (_fusable_shared_experts,
// vllm/models/ergo/nvidia/mega_moe.py:107-127@42df5c5d) and sums into the launch's output ("one
// MegaMoE launch, which applies every norm and sums the shared expert in", :164-167; forward,
// :264-276). The router is a launch of its own before it (self.gate, :266), so it is not listed. It
// holds with or without the sequence-parallel residual.
var ergoMegaMoEFused = []string{"shared_down", "shared_up"}

// ergoMegaMoEFusedRoles is the roles the plan names fused for an Ergo pool that runs ErgoMegaMoE, a copy.
func ergoMegaMoEFusedRoles() []string { return slices.Clone(ergoMegaMoEFused) }

// ergoSequenceParallelCollectives rewrites Ergo's layer collectives for the sequence-parallel
// residual (model.py:7-12@42df5c5d). Each TP-sharded projection all-gathers its normed input and
// reduce-scatters its output (sp_all_gather, sp_reduce_scatter,
// vllm/models/common/ops/sequence_parallel.py:39-43,82-91@42df5c5d) instead of all-reducing it:
// attention's wo (attention.py:58,111-112,137) and, on a dense layer, ErgoMLP's down
// (moe.py:89,97-101). ErgoMegaMoE reduces nothing itself: the routes, the shared expert and the norms
// are one launch on the rank's shard (mega_moe.py:277-279), so the shared expert's, the routes' and
// the combine's all-reduces do not run. Both collectives move the BF16 hidden state, hidden x 2 bytes
// a token; the graph states no node for them.
func ergoSequenceParallelCollectives(g *model.Graph, kinds []model.LayerKind, runs []plan.CollectiveRun) []plan.AddedCollective {
	for i, r := range runs {
		if r.Op == string(model.OpAllReduce) && strings.HasPrefix(r.Section, "layer:") &&
			!strings.HasPrefix(r.Section, plan.LayerSection(plan.DraftKindPrefix)) {
			runs[i].Runs = false
		}
	}
	bytes := g.Global.HiddenSize * ergoActivationBytes
	var out []plan.AddedCollective
	for _, lk := range kinds {
		pairs := 1
		if !layerRunsRoutedExperts(lk.Nodes) {
			pairs = 2
		}
		for range pairs {
			out = append(out,
				plan.AddedCollective{Section: plan.LayerSection(lk.ID), Op: string(model.OpAllGather), BytesPerToken: bytes},
				plan.AddedCollective{Section: plan.LayerSection(lk.ID), Op: string(model.OpReduceScatter), BytesPerToken: bytes})
		}
	}
	return out
}

// ergoMegaMoENotes states how build pr-71223's Ergo terms are priced where no coefficient measures
// them. Assumptions, each an upper or unmeasured bound, named so a Result says so:
//
//   - The MegaMoE launch (dispatch, both GEMMs, the norms, the fused shared expert and the combine in
//     one DeepGEMM kernel) is priced as its parts: the routed grouped GEMM by its weight format's ramp,
//     the shared expert as two BF16 GEMMs on the shard with the full weight, each at the longer of its
//     compute and its weight read because the launch fuses it (ergoMegaMoEFused), and the dispatch and
//     combine as the bytes of the dense dispatch the plan resolves (allgather_reducescatter;
//     deep_gemm_mega_moe is not bound to passthrough, vllm/config/kernel.py:223-256@42df5c5d) on the
//     shard's rows, at the expert group's measured all-gather and reduce-scatter rates with no NCCL
//     launch floor, because the kernel moves them itself (ergoMegaMoEDispatchInKernel). No overlap
//     of the communication with the GEMMs is credited. RISK: unmeasured; the fused kernel may be
//     faster than its parts.
//   - Padding rows are not routed (MoESkipsPadding): the experts and the dispatch see only the data-
//     parallel group's real tokens.
//   - The final sp_all_gather of the last hidden state before the head (model.py:216-223@42df5c5d),
//     one per step, is not priced.
//   - With VLLM_ENABLE_GEMM_RS=1 (model.py:159-171@42df5c5d) attention's wo runs fused with its
//     reduce-scatter from 768 rows when the kernel can run it (attention.py:24,62-72,129-135); it is
//     priced as the unfused GEMM plus the reduce-scatter, no overlap credit: an upper bound.
func ergoMegaMoENotes(eng vllmsettings.Settings, sp bool, note func(name, value, reason string)) {
	note("mega_moe", "priced as its parts",
		"build "+engineconfig.BuildMegaMoESP+": no coefficient measures DeepGEMM MegaMoE; the routed experts are "+
			"priced by their weight format's grouped GEMM, the fused shared expert as BF16 GEMMs with the full weight on "+
			"the shard, each at the longer of its compute and its weight read, and the in-kernel dispatch and combine, when the plan's dispatch is the dense one (allgather_reducescatter), "+
			"as its bytes at the expert group's link rates with no NCCL launch floor, as the kernel moves them itself over a "+
			"symmetric buffer (vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:1277-1284@42df5c5d), with no overlap "+
			"credit; a stated routed all2all backend keeps that backend's NCCL all-to-all price; padding "+
			"rows are not routed (prepare_megamoe.py:128@42df5c5d) (vllm/models/ergo/nvidia/mega_moe.py@42df5c5d)")
	if !sp {
		return
	}
	note("sequence_parallel_final_gather", "not priced",
		"the residual's last all-gather before the head runs once a step (vllm/models/ergo/nvidia/model.py:216-223@42df5c5d) "+
			"and is not priced")
	if eng.GEMMRS == "1" {
		note("gemm_rs", "priced as wo GEMM + reduce-scatter",
			"VLLM_ENABLE_GEMM_RS=1 fuses attention's wo with its reduce-scatter from 768 rows where the kernel can run it "+
				"(vllm/models/ergo/nvidia/model.py:159-171, attention.py:24,62-72,129-135@42df5c5d); no coefficient "+
				"measures the fused kernel, so it is priced as the unfused GEMM and reduce-scatter, an upper bound")
	}
}

// ergoTokenShardedRoles is the roles the plan names token-sharded for an Ergo pool under the
// sequence-parallel residual, a copy.
func ergoTokenShardedRoles() []string { return slices.Clone(ergoTokenSharded) }
