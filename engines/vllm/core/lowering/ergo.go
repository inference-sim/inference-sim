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
// fused_moe/config.py:178-185@3b3ffc97, run by the modular kernel's router.select_experts,
// runner/moe_runner.py:678-694@3b3ffc97), and a refusal is vLLM's own message. It also refuses what the
// lowering does not model for Ergo: online quantization of another checkpoint, DP above one with
// TP-sharded experts (vLLM's own NotImplementedError, ergo/nvidia/moe.py:172-177@3b3ffc97), and
// deep_gemm_mega_moe on every part, which vLLM refuses for MXFP4 and MXFP8 experts whatever the
// platform. On a part outside the SM100 family any other backend is not resolved: the routing is
// not stated and a reason is returned. ok is false for a model that is not Ergo.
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
	if ergoMegaMoE(g, eng) {
		// Build pr-71223 builds ErgoMegaMoE, not ErgoMoE (ergo_megamoe.go).
		r, err := ergoMegaMoERouting(g, ckpt, c.family, pl, eng)
		return r, "", true, err
	}
	if !pl.EnableExpertParallel && (pl.DP > 1 || c.lay.SequenceParallelMoE) && pl.TP*pl.DP > 1 {
		return "", "", true, fmt.Errorf("Ergo's TP-sharded experts need DP=1 without sequence parallelism; " + //nolint:staticcheck // vLLM's message, verbatim
			"enable expert parallelism instead. (vllm/models/ergo/nvidia/moe.py:172-177@3b3ffc97)")
	}
	backend := strings.ReplaceAll(strings.ToLower(eng.MoEBackend), "-", "_")
	if backend == "" {
		backend = "auto"
	}
	// vLLM refuses deep_gemm_mega_moe for MXFP4 and MXFP8 experts by name, before any platform check
	// (map_mxfp4_backend, oracle/mxfp4.py:452-457; select_mxfp8_moe_backend, oracle/mxfp8.py:136-142@3b3ffc97),
	// so the refusal holds on every part, not only SM100.
	if a := ergoMoEOnSM100[[2]string{ckpt, backend}]; backend == "deep_gemm_mega_moe" && a.refused != "" {
		return "", "", true, fmt.Errorf("vLLM 3b3ffc97 refuses %s with moe_backend %q: %s (%s; "+
			"engines/vllm/oracle/ergomoe/ergomoe.json)", ckpt, backend, a.refused, a.at)
	}
	if c.family != 10 {
		return plan.RoutingNotStated, "the Ergo MoE-backend oracle (oracle/ergomoe) ran SM100 only; the experts " +
			"class vLLM resolves on this part is not resolved here, so no selection launch is counted", true, nil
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
//   - enable_batch_sharded_sampling (vllm/config/parallel.py:310, v1/worker/gpu/sample/batch_shard.py:63@3b3ffc97
//     @3b3ffc97): with it each TP rank computes its vocabulary shard of every logits row
//     (compute_logits_local, models/ergo/nvidia/model.py:221-223) and the ranks exchange rows so each
//     samples and verifies only the requests it owns, instead of all-gathering every row's full
//     vocabulary. For Ergo the plan states it (plan.SamplingPlan.RowSharded); for another
//     architecture it is noted and the all-gather path priced. vLLM refuses it at TP 1 or with
//     max_num_seqs below TP (config/vllm.py:3602-3620).
//   - Ergo's strict-thinking logits processor, which vLLM adds for every Ergo model
//     (model_executor/models/config.py:997-1010@3b3ffc97) and which runs GPU ops on the logits every step
//     (models/ergo/strict_thinking.py:105-186): stated as its eager launches and the FP32 copy's
//     traffic (ergoStrictThinkingLaunches).
//
// It returns how the logits are sampled (plan.SamplingPlan): Ergo's head produces FP32 logits
// (ergoLogitsElementBytes).
func ergoTerms(g *model.Graph, pl deploymentParallel, maxNumSeqs int, eng vllmsettings.Settings,
	note func(name, value, reason string)) (plan.SamplingPlan, error) {
	var sp plan.SamplingPlan
	sp.LogitsElementBytes = ergoLogitsElementBytes(g)
	if eng.BatchShardedSampling {
		switch {
		case pl.TP <= 1:
			return sp, fmt.Errorf("enable_batch_sharded_sampling: vLLM refuses it: tensor_parallel_size is 1, so there is " +
				"nothing to shard (vllm/config/vllm.py:3611-3612@3b3ffc97)")
		case maxNumSeqs > 0 && maxNumSeqs < pl.TP:
			return sp, fmt.Errorf("enable_batch_sharded_sampling: vLLM refuses it: max_num_seqs (%d) is below "+
				"tensor_parallel_size (%d) (vllm/config/vllm.py:3613-3619@3b3ffc97)", maxNumSeqs, pl.TP)
		}
		if strings.TrimSpace(g.Global.Architecture) == ergoArchitecture {
			// ErgoForCausalLM.compute_logits_local (models/ergo/nvidia/model.py:221-223) makes
			// batch_sharded_sampling_enabled true (batch_shard.py:58-66@3b3ffc97), so the model runner shards:
			// owner-sorted rows, compute_logits_local, all_to_all_vocab_shards (batch_shard.py:
			// 386-419, v1/worker/gpu/model_runner.py:1749-1764@3b3ffc97), and each rank samples its own rows.
			sp.RowSharded = true
		} else {
			note("batch_sharded_sampling", "priced as the logits all-gather",
				"each TP rank samples only the requests it owns and the ranks exchange about 1/TP of the logits the "+
					"all-gather moves (v1/worker/gpu/sample/batch_shard.py:63@3b3ffc97); whether this architecture "+
					"has compute_logits_local, without which vLLM falls back to the gather, is not resolved here, so the "+
					"plan prices the all-gather path and every rank sampling every row")
		}
	}
	if strings.TrimSpace(g.Global.Architecture) == ergoArchitecture {
		sp.ProcessorLaunches = ergoStrictThinkingLaunches
		// The FP32 working copy reads each logits element at the head's width and writes it at 4 bytes.
		sp.ProcessorBytesPerElement = sp.LogitsElementBytes + 4
	}
	return sp, nil
}

// ergoStrictThinkingLaunches is the kernels one sampling step launches for Ergo's strict-thinking
// logits processor, which ErgoForCausalLMConfig adds to every Ergo model served with the Ergo
// tokenizer (vllm/model_executor/models/config.py:997-1010@3b3ffc97; tokenizer_mode "auto" resolves
// to "ergo" for ErgoForCausalLM, config/model.py:839-840@3b3ffc97). Its add_request returns True, so every
// request needs logits processing and Sampler.apply_sampling_params first copies the logits to a new
// FP32 tensor (v1/worker/gpu/sample/sampler.py:237-241@3b3ffc97): 1 launch, reading each element at the logits'
// width and writing it at 4 bytes, over the whole vocabulary of every row the rank samples
// (plan.SamplingPlan.ProcessorBytesPerElement). ErgoStrictThinkingLogitsProcessor.apply
// (models/ergo/strict_thinking.py:164-186) then launches, one CUDA kernel per torch op:
//
//	scan_block_end (the Triton _scan_block_end_kernel, :64-73)                  1
//	self.closed[slots], prompt_len[slots] (index gathers, :178,182)            2
//	mask_strict_thinking (:93-101):
//	  input_ids == end_id, local_pos > 0, &, .to(int32), cumsum(0)              5
//	  torch.arange, rows - local_pos, seen[...], ==, ~closed, &                  6
//	  pos + 1, == prompt_len, &                                                  3
//	  logits[:, excluded_ids] (gather), masked_fill (clone + fill), index_put   4
//	  logits[:, end_id].masked_fill (clone + fill), the column copy back         3
//
// 24 launches, 25 with the copy. They run eagerly after the forward, outside the captured graph.
// Open vLLM PR 72412 measures about 26 launches a step on 8 x B300, which this count agrees with.
// The excluded-id columns (the tokenizer's special ids, a few hundred of 262,144) and the per-row
// vectors are not counted as traffic. COVERAGE LIMIT: a stated tokenizer_mode other than "ergo" or
// skip_tokenizer_init drops the processor in vLLM; neither is read by this engine (both
// inert_unproven in fields.json), so the processor is always priced.
const ergoStrictThinkingLaunches = 1 + 1 + 2 + 5 + 6 + 3 + 4 + 3

// ergoLogitsElementBytes is the width of Ergo's logits: ErgoConfig defaults head_dtype to float32
// (vllm/models/ergo/configs.py:63-64@3b3ffc97), ModelConfig.head_dtype returns it
// (config/model.py:2387-2413@3b3ffc97, _get_head_dtype config/model.py:2809-2830@3b3ffc97), and on CUDA LogitsProcessor._apply_head runs the head as
// torch.mm of the BF16 hidden states and the BF16 weight with out_dtype float32
// (model_executor/layers/logits_processor.py:140-183@3b3ffc97), so the weight stays BF16 and the logits the
// gather moves (logits_processor.py:196-198@3b3ffc97) and the sampler reads are FP32. 0 (the activation width) for any other
// model: a head_dtype from hf_overrides is not modelled (hf_overrides is not_modelled in fields.json).
func ergoLogitsElementBytes(g *model.Graph) float64 {
	if strings.TrimSpace(g.Global.Architecture) != ergoArchitecture {
		return 0
	}
	return 4
}

// deploymentParallel is the parallel widths ergoTerms reads.
type deploymentParallel struct{ TP int }

// ergoRoutedOutputGathers is the all-gather Ergo adds to each MoE layer under sequence-parallel MoE.
// With it ErgoMoE.forward chunks the layer input by TP rank (sequence_parallel_chunk), routes and runs
// the experts on the rank's chunk, and gathers the routed output back over the tensor-parallel group,
// tensor_model_parallel_all_gather(routed, 0) (vllm/models/ergo/nvidia/moe.py:117,305-309@3b3ffc97);
// the graph states no node for it. The gathered tensor is every token's hidden-wide routed output in
// the activation dtype (BF16), hidden x 2 bytes a token. One per layer kind that runs routed experts,
// so the cost model prices it once per layer of the kind; none without sequence-parallel MoE (it
// needs expert parallelism, TP > 1 and DP > 1, ParallelConfig.use_sequence_parallel_moe,
// config/parallel.py:990-1009) or for a model that is not Ergo.
func ergoRoutedOutputGathers(g *model.Graph, kinds []model.LayerKind, lay layout) []plan.AddedCollective {
	if strings.TrimSpace(g.Global.Architecture) != ergoArchitecture || !lay.SequenceParallelMoE || lay.TP <= 1 {
		return nil
	}
	var out []plan.AddedCollective
	for _, lk := range kinds {
		if layerRunsRoutedExperts(lk.Nodes) {
			out = append(out, plan.AddedCollective{Section: plan.LayerSection(lk.ID), Op: string(model.OpAllGather),
				BytesPerToken: g.Global.HiddenSize * ergoActivationBytes})
		}
	}
	return out
}

// ergoActivationBytes is the width of Ergo's routed output, BF16 (the model dtype).
const ergoActivationBytes = 2
