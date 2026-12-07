// Original to blis-vllm.

package lowering

import (
	"fmt"
	"strings"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// ergoSharedOutRuns is whether Ergo's shared-expert down projection all-reduces its own output:
// RowParallelLinear(reduce_results=not tp_experts), and tp_experts is the routed experts'
// tensor-parallel width above one (vllm/models/ergo/nvidia/moe.py:170-171,222-229@3b3ffc97).
// Under expert parallelism FusedMoEParallelConfig sets the experts' tp_size to 1, so the shared
// expert reduces itself over the attention TP group; without it the experts are TP-sharded and the
// shared rows travel with the routes in one all-reduce (moe_route_rows, moe.py:268-275).
func ergoSharedOutRuns(l layout) bool { return l.TP > 1 && l.ExpertWidth > 1 }

// ergoArchitecture is Ergo's architecture name (vllm/model_executor/models/registry.py:102@3b3ffc97).
const ergoArchitecture = "ErgoForCausalLM"

// ergoCheckpoint names an Ergo checkpoint by its routed experts, as the MoE-backend oracle names
// it (oracle/ergomoe/ergomoe.json): "ergo" for MXFP4 experts, "ergo-mxfp8" for MXFP8 ones (fp8, one
// scale per 32), "ergo-bf16+online-mxfp8" for BF16 experts quantized to MXFP8 at load. It is "" for a
// model that is not Ergo, and "ergo-bf16" for BF16 experts served as stored, which the oracle did
// not run.
func ergoCheckpoint(g *model.Graph, onlineMoE string) string {
	if strings.TrimSpace(g.Global.Architecture) != ergoArchitecture {
		return ""
	}
	switch routedExpertFormat(g) {
	case string(model.DTypeMXFP4):
		return "ergo"
	case string(model.DTypeFP8), "fp8_block":
		// MXFP8 states its one-per-32 scale on the expert node, where routedExpertFormat reads the
		// global scale only.
		if ergoExpertScale(g) == 32 {
			return "ergo-mxfp8"
		}
	case "bf16":
		if onlineMoE == "mxfp8" {
			return "ergo-bf16+online-mxfp8"
		}
		return "ergo-bf16"
	}
	return ""
}

// ergoMoEAnswer is what vLLM does with one Ergo checkpoint and one --moe-backend on SM100: the
// experts class it builds, or the message it raises (refused), and where.
type ergoMoEAnswer struct {
	experts string
	refused string
	at      string
}

// ergoHookRefusal is Ergo's load step refusing an experts class it cannot hook its per-expert norm
// into (ErgoMoE.process_weights_after_loading, vllm/models/ergo/nvidia/moe.py:247-263@3b3ffc97).
func ergoHookRefusal(experts, method string) string {
	return "Ergo normalizes every route before the top-k sum, which needs DeepGEMM, Marlin, Triton or " +
		"TRTLLM-Gen MXFP4 experts; got " + experts + " from " + method + "."
}

const (
	ergoMXFP4MegaMoE = "moe_backend='deep_gemm_mega_moe' is not supported for MXFP4 MoE."
	ergoMXFP8MegaMoE = "moe_backend='deep_gemm_mega_moe' is not supported for MXFP8 MoE."
	ergoMXFP8Triton  = "Mxfp8 MoE backend 'TRITON_MXFP8' does not support the deployment configuration since kernel does not support current device cuda."
)

// ergoMoEOnSM100 is the decided table of the MoE-backend oracle (oracle/ergomoe, ergomoe.json: vLLM's
// own ErgoMoE built under its CudaPlatform at 10.0, at DP2xTP4 and DP4xTP4 with expert parallelism,
// both layouts giving the same answer; TestErgoMoETableIsTheOracles holds the two equal). The key is
// checkpoint and the normalized --moe-backend, "auto" for none. The table is applied at every
// layout: COVERAGE LIMIT, the oracle ran only those two.
var ergoMoEOnSM100 = map[[2]string]ergoMoEAnswer{
	{"ergo", "auto"}:              {experts: "TrtLlmMxfp4Mxfp8ExpertsModular"},
	{"ergo", "flashinfer_trtllm"}: {experts: "TrtLlmMxfp4Mxfp8ExpertsModular"},
	{"ergo", "marlin"}:            {experts: "MarlinExperts"},
	// map_mxfp4_backend gives [DEEPGEMM_MXFP4], whose activation key does not match Ergo's
	// kMxfp8Dynamic, so the filter leaves none and `assert last_error is not None` fails.
	{"ergo", "deep_gemm"}: {refused: "AssertionError (no DeepGEMM MXFP4 backend takes Ergo's MXFP8 activations)",
		at: "vllm/model_executor/layers/fused_moe/oracle/mxfp4.py:942@3b3ffc97"},
	{"ergo", "triton"}: {refused: "Mxfp4 MoE backend 'TRITON' does not support the deployment configuration since kernel does not support no act_and_mul MLP layer.",
		at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338@3b3ffc97"},
	{"ergo", "deep_gemm_mega_moe"}: {refused: ergoMXFP4MegaMoE,
		at: "vllm/model_executor/layers/fused_moe/oracle/mxfp4.py:454@3b3ffc97"},

	{"ergo-mxfp8", "auto"}:               {refused: ergoHookRefusal("TrtLlmFp8ExpertsModular", "ModelOptMxFp8FusedMoE"), at: "vllm/models/ergo/nvidia/moe.py:258@3b3ffc97"},
	{"ergo-mxfp8", "flashinfer_trtllm"}:  {refused: ergoHookRefusal("TrtLlmFp8ExpertsModular", "ModelOptMxFp8FusedMoE"), at: "vllm/models/ergo/nvidia/moe.py:258@3b3ffc97"},
	{"ergo-mxfp8", "deep_gemm"}:          {experts: "DeepGemmExperts"},
	{"ergo-mxfp8", "marlin"}:             {experts: "MarlinExperts"},
	{"ergo-mxfp8", "triton"}:             {refused: ergoMXFP8Triton, at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338@3b3ffc97"},
	{"ergo-mxfp8", "deep_gemm_mega_moe"}: {refused: ergoMXFP8MegaMoE, at: "vllm/model_executor/layers/fused_moe/oracle/mxfp8.py:138@3b3ffc97"},

	{"ergo-bf16+online-mxfp8", "auto"}:               {refused: ergoHookRefusal("TrtLlmFp8ExpertsModular", "Mxfp8OnlineMoEMethod"), at: "vllm/models/ergo/nvidia/moe.py:258@3b3ffc97"},
	{"ergo-bf16+online-mxfp8", "flashinfer_trtllm"}:  {refused: ergoHookRefusal("TrtLlmFp8ExpertsModular", "Mxfp8OnlineMoEMethod"), at: "vllm/models/ergo/nvidia/moe.py:258@3b3ffc97"},
	{"ergo-bf16+online-mxfp8", "deep_gemm"}:          {experts: "DeepGemmExperts"},
	{"ergo-bf16+online-mxfp8", "marlin"}:             {experts: "MarlinExperts"},
	{"ergo-bf16+online-mxfp8", "triton"}:             {refused: ergoMXFP8Triton, at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338@3b3ffc97"},
	{"ergo-bf16+online-mxfp8", "deep_gemm_mega_moe"}: {refused: ergoMXFP8MegaMoE, at: "vllm/model_executor/layers/fused_moe/oracle/mxfp8.py:138@3b3ffc97"},
}

// ergoMoE resolves Ergo's routed MoE as vLLM 3b3ffc97 does on SM100 (ergoMoEOnSM100): every experts
// class it starts with is modular, so expert selection is a launch of its own (MiniMax2 routing,
// fused_moe/config.py:178-185, run by the modular kernel's router.select_experts,
// runner/moe_runner.py:620-643), and a refusal is vLLM's own message. It also refuses what the
// lowering does not model for Ergo: online quantization of another checkpoint, DP above one with
// TP-sharded experts (vLLM's own NotImplementedError, moe.py:172-177), and a part outside the SM100
// family. ok is false for a model that is not Ergo.
func ergoMoE(g *model.Graph, c *lowerContext, eng vllmsettings.Settings) (r plan.MoERouting, why string, ok bool, err error) {
	if strings.TrimSpace(g.Global.Architecture) != ergoArchitecture {
		if eng.OnlineMoE() != "" {
			return "", "", false, fmt.Errorf("quantization \"online\" is modelled for %s only (%s)", ergoArchitecture, ergoIssue)
		}
		return "", "", false, nil
	}
	ckpt := ergoCheckpoint(g, eng.OnlineMoE())
	if eng.OnlineMoE() != "" && ckpt != "ergo-bf16+online-mxfp8" {
		return "", "", true, fmt.Errorf("quantization \"online\" quantizes an unquantized checkpoint; %s stores its "+
			"routed experts as %s, and vLLM refuses a stated method that differs from the checkpoint's "+
			"(vllm/config/model.py:1558-1566@3b3ffc97)", g.Name, routedExpertFormat(g))
	}
	pl := c.pool.Parallel
	if !pl.EnableExpertParallel && (pl.DP > 1 || c.lay.SequenceParallelMoE) && pl.TP*pl.DP > 1 {
		return "", "", true, fmt.Errorf("Ergo's TP-sharded experts need DP=1 without sequence parallelism; " +
			"enable expert parallelism instead. (vllm/models/ergo/nvidia/moe.py:172-177@3b3ffc97)")
	}
	if c.family != 10 {
		return plan.RoutingNotStated, "the Ergo MoE-backend oracle (oracle/ergomoe) ran SM100 only; the experts " +
			"class vLLM resolves on this part is not resolved here, so no selection launch is counted", true, nil
	}
	backend := strings.ReplaceAll(strings.ToLower(eng.MoEBackend), "-", "_")
	if backend == "" {
		backend = "auto"
	}
	a, found := ergoMoEOnSM100[[2]string{ckpt, backend}]
	switch {
	case !found:
		return plan.RoutingNotStated, "the Ergo MoE-backend oracle did not run " + ckpt + " with moe_backend " +
			strconvQuote(backend) + ", so no selection launch is counted", true, nil
	case a.refused != "":
		return "", "", true, fmt.Errorf("vLLM 3b3ffc97 refuses %s with moe_backend %q on SM100: %s (%s; "+
			"engines/vllm/oracle/ergomoe/ergomoe.json)", ckpt, backend, a.refused, a.at)
	}
	return plan.RoutingSeparate, "", true, nil
}

// ergoServedExperts is the format the routed experts are served in under online quantization:
// MXFP8, fp8 with one E8M0 byte per 32 weights (QUANT_KEY_NAMES/_WEIGHT_QUANT_KEY_NAMES "mxfp8" is
// kMxfp8Static, vllm/config/quantization.py:44-75@3b3ffc97); the zero value otherwise.
func ergoServedExperts(onlineMoE string) plan.ServedFormat {
	if onlineMoE != "mxfp8" {
		return plan.ServedFormat{}
	}
	return plan.ServedFormat{DType: string(model.DTypeFP8), ScaleElements: 32, ScaleBytes: 1}
}

const ergoIssue = "https://github.com/inference-sim/inference-sim/issues/2889"

// ergoExpertScale is the weights one scale covers in the routed experts' stated scale, 0 for none.
func ergoExpertScale(g *model.Graph) int {
	n := 0
	g.EachNode(func(_ string, x model.Node) {
		if runsRoutedExperts(x) && x.WeightScale != nil {
			n = x.WeightScale.Elements
		}
	})
	return n
}

// ergoTerms states the terms of the Ergo recipe the cost model does not price, as notes the Result
// carries, and refuses enable_batch_sharded_sampling where vLLM does. It reads the deployment only.
//
//   - enable_batch_sharded_sampling (vllm/config/parallel.py:310, v1/worker/gpu/sample/batch_shard.py:63
//     @3b3ffc97): with it each TP rank computes its vocabulary shard of every logits row
//     (compute_logits_local, models/ergo/nvidia/model.py:221-223) and the ranks exchange rows so each
//     samples and verifies only the requests it owns, instead of all-gathering every row's full
//     vocabulary. The cost model prices the all-gather path (logitsGather); the exchange moves about
//     1/TP of its bytes and each rank samples 1/TP of the rows, so the sampling term is over-stated.
//     vLLM refuses it at TP 1 or with max_num_seqs below TP (config/vllm.py:3602-3620).
//   - Ergo's strict-thinking logits processor, which vLLM adds for every Ergo model
//     (model_executor/models/config.py:997-1010) and which runs GPU ops on the logits every step
//     (models/ergo/strict_thinking.py:105-186): unpriced. Open vLLM PR #72412 measures it at about 26
//     launches and 70 us of GPU time a step outside the CUDA graph on 8 x B300.
//   - The FP32 logits of Ergo's head (head_dtype float32, models/ergo/configs.py:63): the head GEMM's
//     weights stay BF16 (torch.mm out_dtype=fp32, logits_processor.py:145-185), and the logits gather is
//     priced at BF16 width, half the bytes vLLM moves.
//   - A DSpark or DFlash drafter's sliding-window layers run on DFlashSlidingWindowManager
//     (attention.py:733-745, v1/core/single_type_kv_cache_manager.py:1346-1550): only the tail of
//     window + K x in-flight steps is backed. The engine manages them as SlidingWindowManager, which
//     backs a whole prefill chunk until the step frees it: the same blocks for a context within the
//     window, more transiently above it (inference-sim/inference-sim#2646).
func ergoTerms(g *model.Graph, draft *model.Graph, pl deploymentParallel, maxNumSeqs int, eng vllmsettings.Settings,
	note func(name, value, reason string)) error {
	if eng.BatchShardedSampling {
		switch {
		case pl.TP <= 1:
			return fmt.Errorf("enable_batch_sharded_sampling: vLLM refuses it: tensor_parallel_size is 1, so there is " +
				"nothing to shard (vllm/config/vllm.py:3611-3612@3b3ffc97)")
		case maxNumSeqs > 0 && maxNumSeqs < pl.TP:
			return fmt.Errorf("enable_batch_sharded_sampling: vLLM refuses it: max_num_seqs (%d) is below "+
				"tensor_parallel_size (%d) (vllm/config/vllm.py:3613-3619@3b3ffc97)", maxNumSeqs, pl.TP)
		}
		note("batch_sharded_sampling", "priced as the logits all-gather",
			"each TP rank samples only the requests it owns and the ranks exchange about 1/TP of the logits the "+
				"all-gather moves (v1/worker/gpu/sample/batch_shard.py:63@3b3ffc97); the plan prices the all-gather "+
				"path and every rank sampling every row")
	}
	if strings.TrimSpace(g.Global.Architecture) == ergoArchitecture {
		note("ergo_strict_thinking", "unpriced",
			"vLLM adds Ergo's strict-thinking logits processor to every Ergo model (model_executor/models/config.py:"+
				"997-1010@3b3ffc97) and it runs GPU ops on the logits each step (models/ergo/strict_thinking.py:105-186), "+
				"about 26 launches and 70 us a step on 8 x B300 (open vLLM PR #72412); the plan prices none of it")
		note("ergo_fp32_logits", "logits priced at bf16",
			"Ergo's head produces FP32 logits (head_dtype, models/ergo/configs.py:63@3b3ffc97); the logits gather is "+
				"priced at BF16 width")
	}
	if draft != nil {
		for _, lk := range draft.LayerKinds {
			for _, n := range lk.Nodes {
				if n.Op == model.OpAttention && n.AttentionKind == model.AttentionSWA {
					note("draft_sliding_window_manager", "SlidingWindowManager",
						"vLLM manages a DSpark or DFlash drafter's sliding-window layers with DFlashSlidingWindowManager, "+
							"which backs only the window plus K x in-flight drafts below the last target token "+
							"(v1/core/single_type_kv_cache_manager.py:1346@3b3ffc97); the engine runs SlidingWindowManager, "+
							"equal within the window and more blocks held transiently above it (inference-sim/inference-sim#2646)")
					return nil
				}
			}
		}
	}
	return nil
}

// deploymentParallel is the parallel widths ergoTerms reads.
type deploymentParallel struct{ TP int }
