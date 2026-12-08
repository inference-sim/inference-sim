// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/layers/quantization/fp8.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/model_executor/cuda_graph_config.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/distributed/device_communicators/custom_all_reduce.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package lower

import (
	"fmt"
	"path"
	"slices"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"

	blissglang "github.com/inference-sim/inference-sim/engines/sglang"
	"github.com/inference-sim/inference-sim/engines/sglang/config"
)

// PoolInput is the documents the lowering of one pool reads: the deployment and the pool it
// selects, the catalog graph of the model and the catalog chip. The caller loads them; this
// package imports no loader (X7).
type PoolInput struct {
	Deployment *deployment.Deployment
	PoolIndex  int
	Model      *model.Graph
	// Draft is the catalog graph of a separate drafter checkpoint (DrafterOf names it), nil for none.
	Draft *model.Graph
	Chip  *hardware.Chip
}

// Args are the pool's ServerArgs as the lowering and the engine both read them: the engine block's
// fields by SGLang's own names, with the pool's tensor- and data-parallel widths (they are the
// pool's, not the block's: a block that states them must agree). A pool with parallelism beyond
// tensor and data is refused by name.
func Args(in PoolInput) (map[string]any, error) {
	if in.Deployment == nil {
		return nil, fmt.Errorf("lowering a pool needs its deployment")
	}
	if in.PoolIndex < 0 || in.PoolIndex >= len(in.Deployment.Pools) {
		return nil, fmt.Errorf("pool index %d is outside the deployment's %d pool(s)", in.PoolIndex, len(in.Deployment.Pools))
	}
	pool := in.Deployment.Pools[in.PoolIndex]
	args := map[string]any{}
	if !pool.Engine.IsZero() {
		if err := pool.Engine.Decode(&args); err != nil {
			return nil, fmt.Errorf("the pool's engine block: %w", err)
		}
	}
	if args == nil {
		args = map[string]any{}
	}
	// SGLang refuses a removed option before it reads the model or the parallelism.
	if err := config.CheckRemoved(args); err != nil {
		return nil, err
	}
	// The pool's role is the server's disaggregation_mode: llm-d launches a prefill pool with
	// --disaggregation-mode prefill and a decode pool with decode. A block that states another mode
	// disagrees with its pool and is refused.
	if mode := string(pool.Role); mode == "prefill" || mode == "decode" {
		if got, ok := args["disaggregation_mode"]; ok && got != mode {
			return nil, fmt.Errorf("pool %d has the role %s and its engine block states disaggregation_mode %v", in.PoolIndex, mode, got)
		}
		args["disaggregation_mode"] = mode
	}
	pl := pool.Parallel
	if pl.DCP > 1 || pl.PCP > 1 {
		return nil, &NotLowered{Name: "pool context parallelism (dcp, pcp)", Issue: issueLower}
	}
	// A pool's parallelism is the tensor width of one attention group and the number of groups: with
	// data parallelism that is SGLang's attention data parallelism, in which tp_size spans every GPU
	// (tp_size = tp x dp) and attn_dp_size is the number of groups, one scheduler each
	// (runtime_context.py:142-215, derive_parallel_widths@c4af57ff). dp_size, the replica count of
	// SGLang's data-parallel controller, stays one: replicas beside attention groups are refused by
	// handle_data_parallelism.
	tp, dp := max(pl.TP, 1), max(pl.DP, 1)
	world := tp * dp
	if pl.EnableExpertParallel {
		// Expert parallel is SGLang's ep_size: the experts shard over ep_size ranks of the
		// tensor-parallel group (moe_ep_size = ep_size, tp_size % ep_size == 0). A pool that enables
		// expert parallel spans the experts over every GPU of its tensor-parallel group, the form SGLang
		// recipes pass (--tp N --ep-size N); with attention groups that group is tp x dp wide.
		if got, ok := args["ep_size"]; ok {
			if n, isInt := asInt(got); !isInt || n != world {
				return nil, fmt.Errorf("the engine block states ep_size %v and the pool's expert parallelism spans tp_size %d: they must agree", got, world)
			}
		}
		args["ep_size"] = world
	}
	want := map[string]int{"tp_size": world, "dp_size": 1}
	// The pool's pipeline depth is SGLang's pp_size: pp_size stages of tp_size ranks each. A block that
	// states another depth disagrees with its pool.
	if pl.PP > 1 {
		want["pp_size"] = pl.PP
	} else if got, ok := args["pp_size"]; ok {
		if n, isInt := asInt(got); !isInt || n != 1 {
			return nil, fmt.Errorf("the engine block states pp_size %v and the pool's parallelism states pipeline depth 1: state the stages as the pool's pp", got)
		}
	}
	if dp > 1 {
		want["attn_dp_size"] = dp
	} else if got, ok := args["attn_dp_size"]; ok {
		// The pool's data-parallel width is the number of attention groups: a block that states groups the
		// pool's parallelism does not have would be priced as one group.
		if n, isInt := asInt(got); !isInt || n > 1 {
			return nil, fmt.Errorf("the engine block states attn_dp_size %v and the pool's parallelism states data parallel width 1: state the groups as the pool's dp", got)
		}
	}
	for name, w := range want {
		if got, ok := args[name]; ok {
			n, isInt := asInt(got)
			if !isInt || n != w {
				return nil, fmt.Errorf("the engine block states %s %v and the pool's parallelism states %d: they must agree", name, got, w)
			}
		}
		args[name] = w
	}
	// A draft path that is the target's own checkpoint is the path SGLang gives an MTP/EAGLE head that ships
	// inside the target: _handle_eagle_family sets speculative_draft_model_path to model_path and the
	// revision to the target's when the path is unset (arg_groups/speculative_hook.py:1332-1342@c4af57ff).
	// SGLang compares nothing here: the default IS model_path, so a stated path is the default exactly when
	// it equals model_path. Where the block states its model_path the two are compared as strings. Where it
	// does not (the pool's model is named by the catalog, and the placeholder below stands for its
	// checkpoint), the catalog cannot say which repository the checkpoint came from, so the path's base name
	// is compared with the model's catalog name: a LIMIT of this lowering, under which a separate drafter in
	// a directory of the target's name would be taken as the default. A path that differs is kept and
	// Resolve refuses it by name.
	if dp, ok := args["speculative_draft_model_path"].(string); ok && in.Model != nil {
		same := false
		if mp, stated := args["model_path"].(string); stated {
			same = dp == mp
		} else {
			same = strings.EqualFold(path.Base(dp), in.Model.Name)
		}
		if rev, has := args["speculative_draft_model_revision"]; same && (!has || rev == nil) {
			delete(args, "speculative_draft_model_path")
			delete(args, "speculative_draft_model_revision")
		}
	}
	if _, ok := args["model_path"]; !ok {
		// The catalog names the model; SGLang's ServerArgs requires a path and the resolution reads
		// only the model's facts, which the graph supplies.
		args["model_path"] = "<model>"
	}
	return args, nil
}

// Resolve resolves the pool's engine block as SGLang resolves a ServerArgs (Args, the chip and the
// model). Anything outside the input space config models is refused by name (config.NotModelled).
func Resolve(in PoolInput) (*config.Resolved, error) {
	if in.Model == nil || in.Chip == nil {
		return nil, fmt.Errorf("lowering a pool needs its model graph and chip")
	}
	args, err := Args(in)
	if err != nil {
		return nil, err
	}
	chip, err := ChipOf(in.Chip)
	if err != nil {
		return nil, err
	}
	facts, err := ModelFactsOf(in.Model)
	if err != nil {
		return nil, err
	}
	return config.Resolve(config.Input{Args: args, Chip: chip, Model: facts})
}

func asInt(v any) (int, bool) {
	switch n := v.(type) {
	case int:
		return n, true
	case int64:
		return int(n), true
	case uint64:
		return int(n), true
	case float64:
		return int(n), float64(int(n)) == n
	}
	return 0, false
}

// HostPlan is the host work SGLang runs around a request, in the plan's neutral words: the identity of
// the code that does it (Table DC), which keys the engine-path coefficients.
func HostPlan(*config.ServerArgs) plan.HostPlan {
	return plan.HostPlan{CodeID: blissglang.CodeIDOf(coefficient.CodePathHost)}
}

// Pool lowers one pool: it resolves the engine block (Resolve) and states, in the plan's neutral
// words, every setting SGLang resolved that the cost model prices. Each is read from the SGLang
// code its comment cites; the cost model applies no default of its own (SUB-6).
func Pool(in PoolInput) (*plan.Lowered, error) {
	res, err := Resolve(in)
	if err != nil {
		return nil, err
	}
	out, err := LowerWithDraft(&res.Args, in.Model, in.Draft, in.Chip)
	if err != nil {
		return nil, err
	}
	if in.Deployment != nil {
		if o := in.Deployment.PoolOffload(in.PoolIndex); o != nil && len(o.Tiers) > 0 {
			// HiCache's host tier is run by the engine; its copies are priced at the registry's tier rates.
			out.Overrides = append(out.Overrides, plan.Override{Field: "hicache_copy_rate", Requested: "SGLang's HiCache copy (io backend " + res.Args.HicacheIoBackend + ", the pool's page layout)",
				Resolved: "the registry's " + o.Tiers[0].Device + " tier rates", Reason: hicacheCopyReason})
		}
	}
	return out, nil
}

// hicacheCopyReason is why a host-tier copy is priced as the registry's tier rate: the rate is a
// payload rate measured on vLLM's swap_blocks over large contiguous blocks, while SGLang's HiCache
// copies KV a page at a time per layer, which sustains a lower rate that no measurement here states.
const hicacheCopyReason = "the registry's cpu_dram rates were measured on vLLM's swap_blocks over contiguous blocks of 1 MiB and more; " +
	"HiCache copies a page at a time per layer (mem_cache/l2_transfer.py, pool_host/mha.py), whose rate has no measurement in the registry, so a load-back or a backup is priced faster than it runs"

// Lower is Pool over arguments already resolved, for a pool with no separate drafter checkpoint.
func Lower(a *config.ServerArgs, g *model.Graph, chip *hardware.Chip) (*plan.Lowered, error) {
	return LowerWithDraft(a, g, nil, chip)
}

// LowerWithDraft is Lower for a pool whose drafter may be a checkpoint of its own: draft is that checkpoint's
// catalog graph, which must be the one the arguments name (DrafterOf), or nil when they name none.
func LowerWithDraft(a *config.ServerArgs, g, draft *model.Graph, chip *hardware.Chip) (*plan.Lowered, error) {
	if err := check(a); err != nil {
		return nil, err
	}
	out := &plan.Lowered{}
	p := &out.Plan
	out.Drafter = DrafterOf(a.SpeculativeAlgorithm, a.SpeculativeDraftModelPath)
	if err := checkDrafter(g, draft, out.Drafter); err != nil {
		return nil, err
	}
	// The identity of the code that does the host and the launch work (Table DC): the engine-path
	// coefficients are keyed by it, so a release that changes that code is priced by its own.
	p.Host = HostPlan(a)
	p.Graphs.CodeID = blissglang.CodeIDOf(coefficient.CodePathGraphs)
	note := func(name, value, reason string) {
		out.Notes = append(out.Notes, plan.Note{Name: name, Value: value, Reason: reason})
	}
	override := func(field, requested, resolved, reason string) {
		out.Overrides = append(out.Overrides, plan.Override{Field: field, Requested: requested, Resolved: resolved, Reason: reason})
	}
	hasRecurrent, moe := false, false
	g.EachNode(func(_ string, n model.Node) {
		hasRecurrent = hasRecurrent || n.Op == model.OpRecurrentUpdate
		moe = moe || n.Op == model.OpGroupedGEMM
	})
	if a.EnableTwoBatchOverlap || a.EnableSingleBatchOverlap {
		return nil, &NotLowered{Name: "two-batch / single-batch overlap", Issue: issueLower}
	}

	// The served weight format. A checkpoint is served in the format it was quantized in unless
	// --quantization names a method; a method that quantizes at load (a bf16 checkpoint served
	// as fp8, or its experts as nvfp4) changes the weights the graph states, which is not modelled.
	// modelopt_fp4 on a checkpoint whose graph stores nvfp4 nodes (ModelOptFp4Config's serialized path:
	// layers/quantization/modelopt_quant.py) serves each node as the graph states it, as blis-vllm's
	// servedDType does (storesNode): the plan names no format and the nvfp4 nodes are priced per node.
	served := ""
	if a.Quantization != nil {
		q := *a.Quantization
		switch {
		case q == "fp8" && g.Global.WeightDType == model.DTypeFP8:
			served = "fp8"
		case q == "mxfp8" && g.Global.QuantMethod == "mxfp8":
			// The checkpoint's own method (an MXFP8 block MiniMax-M3's override names): each node is served as
			// the graph stores it.
		case q == "modelopt_fp4" && storesNVFP4(g):
		case modeloptServesItsOwn(g, q):
			// A ModelOpt checkpoint's parsed method replaces the stated one (ModelConfig._verify_quantization,
			// configs/model_config.py:2371-2381, with _modelopt_override_quantization_method, layers/quantization/
			// base_config.py:223-253, and ModelOptMixedPrecisionConfig.override_quantization_method,
			// modelopt_quant.py:832-838): the weights are served as the graph stores them, node by node.
		case q == "compressed-tensors" && g.Global.WeightDType == model.DTypeINT4 && g.Global.QuantMethod == "compressed-tensors":
			// The checkpoint's own format: the quantization method only names the loader.
		default:
			why := " on a " + string(g.Global.WeightDType) + " checkpoint"
			if q == "modelopt_fp4" {
				why = " on a checkpoint that stores no nvfp4 weights (SGLang would quantize them on load)"
			}
			return nil, &NotLowered{Name: "quantization=" + q + why, Issue: issueLower}
		}
	}
	p.WeightFormat = served

	// The KV cache format: kv_cache_dtype (kv_cache_hook.py:40-47@297e54fd) names the element.
	switch a.KvCacheDtype {
	case "auto", "bfloat16", "float16", "half":
		p.Cache.Record, p.Cache.ElementBytes = "", 2
	case "fp8_e4m3", "fp8_e5m2":
		p.Cache.Record, p.Cache.ElementBytes = "fp8", 1
	default:
		return nil, &NotLowered{Name: "kv_cache_dtype=" + a.KvCacheDtype, Issue: issueLower}
	}
	// The kernel requires the recurrent state's width stated even for a model with no recurrent
	// layer (SUB-6); a model with one states it from mamba_ssm_dtype (qwen35.go).
	p.Cache.StateElementBytes = 4
	// The small kernels a decoder layer makes a prefill token, in passes over the hidden state (smallKernelPasses); the
	// cost model prices what its own graph nodes carry and adds the rest.
	p.PrefillSmallKernelPasses = smallKernelPasses(g, chip)
	// SGLang runs the FLA Triton chunk kernels for a gated-delta-rule prefill (the CI traces name them).
	p.RecurrentPrefill = plan.RecurrentPrefillTriton
	if hasRecurrent {
		if err := lowerRecurrent(a, g, &p.Cache, note); err != nil {
			return nil, err
		}
	}

	// The DSA attention backends: the plan carries no attention backend, and the substrate prices DSA
	// attention from the model graph's sparse-MLA lane (the part-wide attention pair), whatever kernel
	// the backend names. The pool states the substitution, so a result can name it (X19).
	if a.DsaPrefillBackend != nil {
		override("dsa_prefill_backend", *a.DsaPrefillBackend, dsaPricedAs, dsaReason)
	}
	if a.DsaDecodeBackend != nil {
		override("dsa_decode_backend", *a.DsaDecodeBackend, dsaPricedAs, dsaReason)
	}
	// Any other attention: the same slot is missing, so the backend SGLang resolves is not what is
	// priced either. The pool names the backends it resolved, so a result can name the substitution.
	// A model with learned attention sinks states its attention backend below, with the sink term it is priced without.
	if a.DsaPrefillBackend == nil && a.DsaDecodeBackend == nil && holdsEngineAttention(g) && !archTable[g.Global.Architecture].attentionSinks {
		prefill, decode := AttentionBackends(a)
		value := prefill
		if decode != prefill {
			value = "prefill " + prefill + ", decode " + decode
		}
		note("attention_backend", value, attentionReason)
	}

	// A P/D node on Mooncake moves its KV with the external mooncake transfer engine, which is not
	// SGLang's code (core/disagg/mooncake.go): its writes are priced as peer writes over the pool's
	// fabric, and its transfer queue is chosen by the decode node's peer port.
	if a.DisaggregationMode != "null" && a.DisaggregationTransferBackend == "mooncake" {
		note("disaggregation_transfer_backend", "mooncake", mooncakeReason)
	}
	// A speculating P/D node moves the drafter's KV rows with the target's in each write
	// (draft_token_to_kv_pool, disaggregation/prefill.py:380-449@c4af57ff); a write is priced at the
	// pool's KV bytes of a token.
	if a.DisaggregationMode != "null" && a.SpeculativeAlgorithm != nil {
		note("pd_draft_kv", *a.SpeculativeAlgorithm, pdDraftKVReason)
	}

	// Batch limits and the page.
	if a.PageSize == nil || a.MemFractionStatic == nil {
		return nil, fmt.Errorf("page_size and mem_fraction_static must resolve")
	}
	p.PageTokens = units.Tokens(*a.PageSize)
	p.MemoryFraction = *a.MemFractionStatic
	if a.ContextLength != nil {
		p.MaxContext = units.Tokens(*a.ContextLength)
	}
	decode := a.CudaGraphConfig.Decode
	reqs := 0
	if a.MaxRunningRequests != nil {
		reqs = *a.MaxRunningRequests
	} else {
		// SGLang derives the request limit from the pool the model runner sizes after the
		// weights load (resolve_max_num_reqs, kv_cache_configurator.py@297e54fd), which the
		// cost model cannot know before it prices the weights; the decode graphs' largest batch
		// stands in as the bound the step limit is read for.
		reqs = maxInt(decode.Bs)
		note("max_running_requests", fmt.Sprint(reqs),
			"stated by no field: SGLang sizes it from the KV pool; the largest decode CUDA-graph batch bounds a step")
	}
	if reqs <= 0 {
		return nil, fmt.Errorf("max_running_requests resolves to %d", reqs)
	}
	p.Batch.Requests = reqs
	// The tokens one step schedules: a prefill chunk (chunked_prefill_size) or, with chunking off,
	// the prefill budget (max_prefill_tokens); a decode step schedules one token per request.
	budget := a.MaxPrefillTokens
	if a.ChunkedPrefillSize != nil && *a.ChunkedPrefillSize > 0 {
		budget = min(budget, *a.ChunkedPrefillSize)
		if budget <= 0 {
			budget = *a.ChunkedPrefillSize
		}
	}
	p.Batch.Tokens = units.Tokens(max(budget, reqs))

	// CUDA graphs (cuda_graph_config.py:119-193@297e54fd): decode captures by batch size; prefill
	// is captured per token count.
	p.Graphs.Decode = launchOf(decode.Backend)
	p.Graphs.Other = launchOf(a.CudaGraphConfig.Prefill.Backend)
	if p.Graphs.Decode == plan.LaunchPiecewise {
		return nil, &NotLowered{Name: "a piecewise decode CUDA graph", Issue: issueLower}
	}
	if p.Graphs.Decode != plan.LaunchEager {
		p.Graphs.Mode = plan.GraphByBatch
		for _, bs := range decode.Bs {
			if bs <= reqs {
				p.Graphs.Buckets = append(p.Graphs.Buckets, bs)
			}
		}
		slices.Sort(p.Graphs.Buckets)
	}
	ceiling := 0
	if p.Graphs.Decode != plan.LaunchEager {
		ceiling = maxInt(p.Graphs.Buckets)
	}
	if p.Graphs.Other != plan.LaunchEager {
		ceiling = max(ceiling, maxInt(a.CudaGraphConfig.Prefill.Bs))
	}
	p.Graphs.Ceiling = units.Tokens(ceiling)
	if (p.Graphs.Decode != plan.LaunchEager || p.Graphs.Other != plan.LaunchEager) && ceiling <= 0 {
		return nil, fmt.Errorf("cuda_graph_config captures no size")
	}
	switch {
	case p.Graphs.Decode == plan.LaunchGraph && p.Graphs.Other == plan.LaunchEager,
		p.Graphs.Decode == plan.LaunchGraph && p.Graphs.Other == plan.LaunchPiecewise,
		p.Graphs.Decode == plan.LaunchGraph && p.Graphs.Other == plan.LaunchGraph,
		p.Graphs.Decode == plan.LaunchEager && p.Graphs.Other == plan.LaunchEager,
		// A prefill server disables its decode graphs (cuda_graph_hook.py:655-663@c4af57ff, disaggregation_mode prefill).
		p.Graphs.Decode == plan.LaunchEager && p.Graphs.Other == plan.LaunchPiecewise:
	default:
		return nil, &NotLowered{Name: fmt.Sprintf("decode graphs %s with prefill graphs %s", p.Graphs.Decode, p.Graphs.Other), Issue: issueLower}
	}

	// The overlap schedule keeps one step in flight while the next is scheduled
	// (disable_overlap_schedule, scheduler.py event_loop_overlap@297e54fd).
	p.InFlight = 1
	if !a.DisableOverlapSchedule {
		p.InFlight = 2
	}
	// Pipeline parallelism: each stage holds its share of the decoder layers (get_pp_indices), and the
	// loop keeps one batch in flight per stage (event_loop_pp, core/sched pp.go).
	if a.PpSize > 1 {
		p.Stages = ppStages(len(g.Stack.Expand()), a.PpSize)
		p.InFlight = a.PpSize
	}

	// Speculative decoding at top-k 1 (inference-sim/inference-sim#2355): a chain of speculative_num_steps
	// drafts, verified in one target pass. The draft passes are the engine's execution decisions and are
	// stated here, so the cost model prices what it is told and guesses none (SUB-6).
	if first, passes, ok := DraftPasses(a); ok {
		p.Drafts.Chain = *a.SpeculativeNumSteps
		p.Drafts.FirstPassRows, p.Drafts.PassRequests = first, passes
		if a.EnableMultiLayerEagle {
			note("enable_multi_layer_eagle", "true",
				"the multi-layer drafter runs its passes in _draft_extend_for_decode (speculative/multi_layer_eagle_worker_v2.py:814@297e54fd), a path "+
					"DraftPolicy cannot state; its draft passes are priced as a single-layer chain's, which "+
					"under-prices them (inference-sim/inference-sim#2355)")
		}
		note("speculative_first_draft_chain", "prefill_step",
			"the first draft chain of a request runs after its prefill in SGLang's draft-extend pass; it is priced "+
				"inside the prefill step, one step before the first verify, and the draft pass of a verify step "+
				"is priced inside that step")
	}

	// A multimodal class builds its vision tower beside the language model whatever the requests carry
	// (models/kimi_k25.py:676-686@c4af57ff builds MoonViT unconditionally). This lowering states no encoder run
	// (Lowered.Encoder nil): the substrate holds no tower weights and refuses an image request, so the tower's
	// resident bytes are left in the KV pool. The note names that substitution on every such pool.
	if g.PricesEncoder() {
		note("vision_tower", "not_resident",
			"SGLang builds and holds the graph's vision tower; this lowering states no encoder run, so the tower's weights are not "+
				"held (their bytes stay in the KV pool) and a request with an image is refused: a substitution, exact only for text requests "+
				"in a pool that is not KV-bound")
	}

	// Learned attention sinks (ModelConfig.has_attention_sinks): one logit a head that joins each softmax
	// denominator, a parameter of num_heads per rank handed to the attention backend (models/gpt_oss.py:430-436,
	// 498-508@c4af57ff). The backends that take them (trtllm_mha on SM100 and fa3 on SM90, the defaults
	// _gpt_oss_overrides resolves; any backend model_hook.py:522-546 accepts) run the sink inside the attention
	// kernel, with no launch of its own; the graph states the sinks and the cost model prices them. The plan has
	// no attention-backend slot: the substrate prices this attention from the graph's sliding-window and full
	// attention nodes with the registry's part-wide attention pair, which no measurement of these kernels keys.
	// The backend is therefore a substitution the pool states, so every Result names it (as the DSA backends are
	// named above).
	if archTable[g.Global.Architecture].attentionSinks {
		backend := "unstated"
		if a.AttentionBackend != nil {
			backend = *a.AttentionBackend
		}
		override("attention_backend", backend, sinkAttentionPricedAs, sinkAttentionReason)
	}

	// The routed experts' kernel (layers/quantization/fp8.py:2962-2972@297e54fd): under
	// moe_runner_backend auto, a block-fp8 MoE runs Triton's fused_moe unless the DeepEP-family
	// all-to-all selects DeepGEMM; the all-to-all backends are refused above (config).
	if moe {
		var experts plan.KernelImpl
		var routing plan.MoERouting
		var err error
		if a.MoeRunnerBackend == "flashinfer_mxfp4" {
			experts, routing, err = mxfp4Experts(a, g, chip, note)
		} else {
			experts, routing, err = expertsKernel(a, g, chip, note)
		}
		if err != nil {
			return nil, err
		}
		p.MoE.Experts, p.MoE.Routing = experts, routing
		if experts == plan.ExpertsTriton {
			if routedExpertsDType(g) == model.DTypeBF16 {
				note("moe_runner_backend", a.MoeRunnerBackend, tritonBF16ExpertsReason)
			} else {
				note("moe_runner_backend", a.MoeRunnerBackend, tritonExpertsReason)
			}
		}
		if a.MoeRunnerBackend == "flashinfer_trtllm" {
			if routedExpertsDType(g) == model.DTypeINT4 {
				note("int4_experts_ramp", "flashinfer_trtllm",
					"the routed experts run FlashInfer's TRT-LLM MXINT4 MoE (CompressedTensorsMxInt4MoE, compressed_tensors.py:1043-1047@c4af57ff); "+
						"the registry holds its ramp, floor and weight-stream rate for the B200 and B300 (gemm_*_mxint4_grouped_trtllm, graded assumed: "+
						"measured by AISimulate's SGLang 0.5.21 collection, a build earlier than the engine pin, and the engine release lists no "+
						"sm_100a build to name a code hash); a part without them is priced on the Marlin W4A16 grouped ramp, a transfer to another kernel")
			} else if routedExpertsDType(g) == model.DTypeNVFP4 {
				note("nvfp4_experts_ramp", "flashinfer_trtllm",
					"the routed experts run FlashInfer's TRT-LLM NVFP4 fused MoE (trtllm_fp4_block_scale_moe, layers/quantization/modelopt_quant.py); "+
						"the registry holds no NVFP4 grouped-expert ramp for the B200 or B300, so the substrate prices them on the dense NVFP4 "+
						"linear ramp (measured on FlashInfer's CuTe-DSL kernel), a ramp whose signed median TPOT error on a vLLM NVFP4 model is "+
						"+10.4 percent on the B200 and +19.8 percent on the B300 (inference-sim/blis-registry#51); the price is borrowed and not corrected")
			} else {
				note("moe_runner_backend", "flashinfer_trtllm",
					"the plan names no experts kernel: the substrate prices FlashInfer's TRT-LLM grouped GEMM on block-FP8 experts by its "+
						"assumed ramp (graded assumed: the engine release lists no sm_100a build to name a code hash); expert selection "+
						"runs inside the kernel only for a DeepSeek-V3-method router")
			}
		}
	}

	// Engram lookup tables (DeepSeek-V4.1): placement "gpu" is the default (EngramPlacement.GPU,
	// arg_groups/engram_config.py:42@c4af57ff), the rows are sharded over the tensor-parallel group in
	// device memory (layers/engram.py shard_range, :1230-1248@c4af57ff), and --engram-config is not a field
	// resolution accepts away from its default, so the tables sit on the device split tp_size ways.
	hasEngram := false
	g.EachNode(func(_ string, n model.Node) {
		hasEngram = hasEngram || (n.Op == model.OpGather && n.ResidencyControl == model.ResidencyEngramCPUOffload)
	})
	if hasEngram {
		p.Engram = plan.EngramPlacement{Host: false, Shards: max(a.TpSize, 1)}
	}

	// Allreduce: SGLang's CustomAllreduce handles a width in {2, 4, 6, 8} unless disabled
	// (custom_all_reduce.py:41,90@297e54fd); the cost model prices that backend as it does the SM
	// all-reduce.
	// With attention data parallelism the all-reduce is the attention group's.
	attnTP := ParallelOf(a).AttnTPSize
	out.Reported.SMAllReduce = attnTP > 1 && !a.DisableCustomAllReduce &&
		slices.Contains([]int{2, 4, 6, 8}, attnTP)

	// FlashInfer all-reduce fusion. Resolution turns it on (backend "auto") for the architectures
	// of overrides.py:929 on SM90/SM100 at tp > 1 without attention DP or an all-to-all
	// (overrides.py:984-1001@297e54fd), and --enable-flashinfer-allreduce-fusion states the same
	// backend (serving_hook.py:284-297). A step of at most FUSE_ALLREDUCE_MAX_BATCH_SIZE tokens
	// (layer_boundary/residual/add_norm.py:141-157) then runs each layer's two all-reduces
	// (attention to FFN, FFN to the next layer's attention: fusions/allreduce.py:68-163) with the
	// residual add and the norm that follows in one kernel, so two of a layer's norm nodes run
	// inside the all-reduce kernel the layer already launches. The first layer has no all-reduce
	// before its input norm; the plan states the per-layer figure, so that one launch is counted
	// as fused.
	if b := a.FlashinferAllreduceFusionBackend; b != nil && *b != "" {
		if *b != "auto" {
			return nil, &NotLowered{Name: "flashinfer_allreduce_fusion_backend=" + *b, Issue: issueLower}
		}
		if a.TpSize > 1 && !ParallelOf(a).AttnDPEnabled {
			p.Launches = []plan.LaunchChange{{FromTokens: 1, ToTokens: allreduceFusionMaxTokens, PerLayer: -2}}
			note("flashinfer_allreduce_fusion", "auto",
				"two norm launches per layer run inside the all-reduce kernel for steps of at most "+
					"2048 tokens; the first layer's input norm follows no all-reduce and is counted as fused too")
		}
	}
	runs, err := collectiveRuns(a, g, draft)
	if err != nil {
		return nil, err
	}
	p.Collectives.Runs = runs
	p.Collectives.Added = wholeWidthQKNormReductions(g, ParallelOf(a).AttnTPSize)
	// Under attention data parallelism the language-model head is still vocabulary-parallel over the whole
	// tensor-parallel group, not one attention group, unless enable_dp_lm_head moves it onto the groups
	// (glm4_moe.py:996, deepseek_v2.py:3453@c4af57ff: use_attn_tp_group=get_parallel().enable_dp_lm_head).
	p.Sharding = nodeLayouts(g, draft, ParallelOf(a).AttnDPEnabled && !a.EnableDpLmHead)
	p.Collectives.MoEGroupWidth, p.Collectives.MoEDispatches = moeGroup(a)
	draftWidth := 1
	if p.Drafts.Chain > 0 {
		draftWidth = p.Drafts.Chain + 1
	}
	p.Cache.WindowHolds = windowHolds(g, int(p.PageTokens), draftWidth)
	p.SparsePrefillHeadPad, p.SparsePrefillGather = sparsePrefillForm(g, chip, p.Cache.Record, a.DsaPrefillBackend)
	// SGLang's MLA prefill form depends on its backend, the cached prefix and graph capture
	// (attention_backend_handler.py at v0.5.23: MHA one-shot or chunked-KV without a prefix or past
	// chunked_prefix_cache_threshold, the absorbed method otherwise, and always under a captured
	// prefill); that choice is not modelled, and the pool is priced in the absorbed form.
	p.MLAPrefillAbsorbed = true
	return out, nil
}

// sinkAttentionPricedAs and sinkAttentionReason are the substitution a pool with learned attention sinks states
// for its attention backend.
const (
	sinkAttentionPricedAs = "the part-wide attention pair over the graph's sliding-window and full attention nodes"
	sinkAttentionReason   = "the plan has no attention-backend slot, so the kernel the backend names is not what is priced: " +
		"the substrate prices the attention from the graph's windowed and full nodes with the registry's part-wide pair, " +
		"a transfer from kernels measured without sinks, not a measurement of this backend"
)

// dsaPricedAs and dsaReason are the substitution a DSA pool states for its attention backends.
const (
	dsaPricedAs = "the part-wide sparse-MLA attention pair"
	dsaReason   = "flashmla_sparse, flashmla_kv, trtllm and fa3 are different kernels; the plan has no attention-backend " +
		"slot and the substrate prices DSA attention from the graph's sparse-MLA lane with the registry's part-wide attention " +
		"pair, so the backend the engine runs is not what is priced; that price is a transfer from the vLLM-measured kernel, " +
		"not a measurement of SGLang's (attention_backend nsa is the deprecated alias of dsa: " +
		"layers/attention/attention_registry.py:166-176@297e54fd)"
)

// attentionReason is the substitution a pool states for any attention backend other than DSA's.
const attentionReason = "the plan has no attention-backend slot: the substrate prices attention by the graph's attention kind with " +
	"the registry's part-wide attention entries for the chip, whatever kernel the backend names; where those entries are " +
	"measured, they are measured on vLLM's attention kernels, so the price of the backend SGLang runs is a transfer or an " +
	"assumption, not a measurement of it"

// tritonExpertsReason is the substitution a pool states when its routed experts run SGLang's Triton fused MoE.
const tritonExpertsReason = "the routed experts run SGLang's Triton fused MoE (layers/moe/fused_moe_triton); the plan names the " +
	"fused_moe_kernel variant, whose registry ramp is measured on vLLM's build of that kernel, and where no such entry " +
	"applies to the chip the substrate prices the experts on the dense block-FP8 GEMM ramp; neither is a measurement of " +
	"SGLang's kernel"

// tritonBF16ExpertsReason is the substitution note for unquantized routed experts on SGLang's Triton fused MoE:
// UnquantizedFusedMoEMethod runs fused_experts, the same fused_moe_kernel with no weight quantization
// (create_moe_runner falls through to MoeRunnerBackend.TRITON, layers/quantization/unquant.py:1679-1702@c4af57ff). The registry measures that kernel's
// grouped ramp only for FP8 weights, so the substrate prices bf16 routed experts on the bf16 GEMM ramp of their
// weight format.
const tritonBF16ExpertsReason = "the routed experts run SGLang's Triton fused MoE on unquantized bf16 weights " +
	"(UnquantizedFusedMoEMethod, layers/quantization/unquant.py:1679-1702@c4af57ff); the registry measures that kernel's grouped ramp only " +
	"for FP8 weights, so the substrate prices the experts on the bf16 GEMM ramp of their weight format, not a " +
	"measurement of SGLang's kernel"

// holdsEngineAttention is whether any node of the graph is an attention that holds the engine's KV cache.
func holdsEngineAttention(g *model.Graph) bool {
	holds := false
	g.EachNode(func(_ string, n model.Node) {
		holds = holds || n.ReadsEngineKV()
	})
	return holds
}

// allreduceFusionMaxTokens is FUSE_ALLREDUCE_MAX_BATCH_SIZE (layer_boundary/residual/add_norm.py:141@297e54fd).
const allreduceFusionMaxTokens = 2048

// launchOf is the plan's launch word for a CUDA-graph backend: a full graph, a breakable graph
// (attention eager between captured pieces, the plan's piecewise), or none.
func launchOf(backend string) plan.Launch {
	switch backend {
	case "full":
		return plan.LaunchGraph
	case "breakable":
		return plan.LaunchPiecewise
	}
	return plan.LaunchEager
}

func maxInt(l []int) int {
	m := 0
	for _, v := range l {
		m = max(m, v)
	}
	return m
}

// expertsKernel is the kernel SGLang runs the routed experts with, for a block-fp8 or bf16
// checkpoint under the resolved moe_runner_backend. Every backend this does not name is refused
// by name until its kernel is lowered.
func expertsKernel(a *config.ServerArgs, g *model.Graph, chip *hardware.Chip, note func(name, value, reason string)) (plan.KernelImpl, plan.MoERouting, error) {
	if a2aBackend(a) != "none" {
		return plan.KernelImpl{}, "", &NotLowered{Name: "moe_a2a_backend=" + a2aBackend(a), Issue: issueLower}
	}
	switch a.MoeRunnerBackend {
	case "auto", "triton":
		if routedExpertsDType(g) == model.DTypeINT4 && int4Group32(g) {
			// CompressedTensorsWNA16 on symmetric int4 groups of 32 (compressed_tensors.py:1041-1080@c4af57ff).
			// SGLang's own top-k selects the experts and the kernel takes the ids in either form.
			//   - triton, or auto on SM100/SM103 (use_blackwell_triton, :1053-1077): CompressedTensorsWNA16TritonMoE,
			//     Triton's fused_moe_kernel_gptq_awq over the int4 groups (fused_moe_triton_kernels.py:966-989).
			//     The plan names that kernel; the registry measures no ramp for it, so the substrate records that
			//     the routed term is priced by the int4 weight format (the Marlin W4A16 grouped ramp), and the
			//     plan notes the transfer.
			//   - auto elsewhere (:1079-1080): CompressedTensorsWNA16MoE, Marlin W4A16, which that ramp measures.
			major, _ := chip.CapabilityMajor()
			if a.MoeRunnerBackend == "triton" || major == 10 {
				note("int4_experts_ramp", a.MoeRunnerBackend,
					"the routed experts run Triton's WNA16 fused MoE (CompressedTensorsWNA16TritonMoE, fused_moe_kernel_gptq_awq; "+
						"compressed_tensors.py:1053-1077@c4af57ff); the registry holds no ramp for it, so the substrate prices them on the "+
						"Marlin W4A16 grouped ramp (measured on the int4 MoE of vLLM's Marlin kernel): a transfer to another kernel")
				return plan.KernelImpl{Library: "triton", Variant: "fused_moe_kernel_gptq_awq"}, plan.RoutingSeparate, nil
			}
			return plan.KernelImpl{}, plan.RoutingSeparate, nil
		}
		if g.Global.WeightDType == model.DTypeBF16 && routedExpertsDType(g) == model.DTypeBF16 && g.Global.Architecture == "MiniMaxM3SparseForConditionalGeneration" {
			// The unquantized method's Triton fused_moe (quantization/unquant.py; the runner MiniMax-M3's
			// override sets for bf16 weights, model_overrides/minimax_m3.py:254-262@c4af57ff), after SGLang's
			// own top-k. The registry measures Triton's grouped ramp on block-FP8 experts; bf16 experts are
			// priced on the bf16 grouped ramp, which the Result records.
			return plan.ExpertsTriton, plan.RoutingSeparate, nil
		}
		// Block-FP8 experts run Fp8MoEMethod's Triton path and unquantized bf16 experts UnquantizedFusedMoEMethod's
		// (MixtralForCausalLM and Qwen3MoeForCausalLM checkpoints are bf16 and name no runner, so auto is Triton
		// on SM90, and on SM100 for Mixtral, which no model override names; the oracle's mixtral-* and qwen3moe-h200-*
		// cases resolve moe_runner_backend auto).
		switch routedExpertsDType(g) {
		case model.DTypeFP8, model.DTypeBF16:
		default:
			return plan.KernelImpl{}, "", &NotLowered{Name: "moe_runner_backend=" + a.MoeRunnerBackend + " on " + string(g.Global.WeightDType) + " experts", Issue: issueLower}
		}
		return plan.ExpertsTriton, plan.RoutingSeparate, nil
	case "deep_gemm":
		// DeepGEMM's grouped GEMM on MXFP8 experts, MiniMax-M3's SM100 runner (model_overrides/minimax_m3.py:
		// 204-205@c4af57ff), after SGLang's own top-k. The plan names the library; the registry has no grouped ramp
		// for it, so the routed term is priced by the experts' weight format, which the Result records.
		if g.Global.QuantMethod == "mxfp8" && routedExpertsDType(g) == model.DTypeFP8 {
			return plan.KernelImpl{Library: "deep_gemm"}, plan.RoutingSeparate, nil
		}
		return plan.KernelImpl{}, "", &NotLowered{Name: "moe_runner_backend=deep_gemm on " + string(routedExpertsDType(g)) + " experts", Issue: issueLower}
	case "flashinfer_trtllm":
		// FlashInfer's TRT-LLM monolithic MoE (layers/moe/moe_runner/flashinfer_trtllm.py): router logits
		// in, expert selection inside the kernel. The substrate prices it where the plan names no experts
		// kernel, from the routed experts' format and its grouped-GEMM ramp; the block-fp8 form and the
		// nvfp4 form (trtllm_fp4_block_scale_moe) are priced.
		switch routedExpertsDType(g) {
		case model.DTypeFP8, model.DTypeNVFP4:
		case model.DTypeINT4:
			// CompressedTensorsMxInt4MoE, the TRT-LLM MXINT4 kernel, for symmetric int4 groups of 32 under
			// this backend (_is_mxint4a16, compressed_tensors.py:757-768, 1043-1047@c4af57ff), which calls
			// flashinfer's trtllm_mxint4_block_scale_moe on bf16 activations. The plan names it; the registry
			// measures its ramp, floor and weight-stream rate on the data-center Blackwell parts
			// (gemm_*_mxint4_grouped_trtllm), and a part without them is priced by the int4 weight format
			// (Marlin W4A16 ramp), which the Result records. DeepSeek-V3's router bypasses SGLang's own top-k
			// (the switch below), so the selection is fused. Another int4 layout runs another kernel.
			if !int4Group32(g) {
				return plan.KernelImpl{}, "", &NotLowered{Name: "moe_runner_backend=flashinfer_trtllm on int4 experts", Issue: issueLower}
			}
			if textArchitecture(g) == "DeepseekV3ForCausalLM" {
				return plan.ExpertsFlashInferTRTLLMMxInt4, plan.RoutingFused, nil
			}
		case model.DTypeBF16:
			// FlashInfer's bf16 TRT-LLM MoE (trtllm_bf16_moe) takes router logits like the other two
			// forms; the substrate prices it from the routed experts' bf16 format and the grouped-GEMM
			// ramp the registry holds for the chip. Only an architecture whose routing is stated below
			// reaches it.
			if a := g.Global.Architecture; a != "Qwen3_5MoeForConditionalGeneration" && a != "Qwen3MoeForCausalLM" && a != "NemotronHForCausalLM" {
				return plan.KernelImpl{}, "", &NotLowered{Name: "moe_runner_backend=flashinfer_trtllm on " + string(routedExpertsDType(g)) + " experts", Issue: issueLower}
			}
		default:
			return plan.KernelImpl{}, "", &NotLowered{Name: "moe_runner_backend=flashinfer_trtllm on " + string(routedExpertsDType(g)) + " experts", Issue: issueLower}
		}
		// SGLang selects the experts inside the kernel only when it can bypass its own top-k
		// (_can_bypass_trtllm_routing, layers/moe/topk.py:613-650, 794-803@297e54fd). That depends on the
		// router's method, grouped top-k, correction bias, scoring function, renormalisation and shared
		// slots, which the model graph does not carry; they are the architecture's own, so the answer is
		// stated per architecture from the model code, and an architecture not listed is refused by name
		// rather than guessed:
		//   - DeepseekV3ForCausalLM, GlmMoeDsaForCausalLM: the DeepSeek-V3 method (grouped top-k with a
		//     correction bias, renormalised): the kernel takes the logits, selection is fused.
		//   - DeepseekV4ForCausalLM: sqrt-softplus scoring (config.sqrtsoftplus_log1p), which the bypass
		//     test refuses: SGLang runs its own top-k, a launch of its own.
		//   - a multimodal class whose language model is one of these routes as that model does (textArch).
		//   - NemotronHForCausalLM: NemotronHMoE binds RoutingMethodType.DeepSeekV3 with a grouped top-k over a
		//     correction bias and renormalize=norm_topk_prob (models/nemotron_h.py:265-304@c4af57ff), its shared
		//     expert a separate MLP (:307-325), so the bypass holds iff norm_topk_prob does. The catalog commits
		//     no config.json for these checkpoints (licence); norm_topk_prob is true in the vendor config.json of
		//     both Nemotron-3-Super checkpoints the oracle reads (revisions 2dc98e2a, ff433f54). ASSUMED for the
		//     other Nemotron-H checkpoints; were it false, SGLang's own top-k would be a launch of its own.
		switch textArchitecture(g) {
		case "DeepseekV3ForCausalLM", "GlmMoeDsaForCausalLM", "NemotronHForCausalLM":
			return plan.KernelImpl{}, plan.RoutingFused, nil
		case "DeepseekV4ForCausalLM", "DeepseekV41ForCausalLM":
			return plan.KernelImpl{}, plan.RoutingSeparate, nil
		case "Qwen3MoeForCausalLM":
			// Qwen3MoeSparseMoeBlock builds TopK(top_k, renormalize=norm_topk_prob, use_grouped_topk=False) with a
			// plain softmax and binds RoutingMethodType.Renormalize (models/qwen3_moe.py:255-268, 308-315@c4af57ff); it
			// has no shared expert, so num_shared_topk_slots is 0, and the bypass test (_can_bypass_trtllm_routing,
			// layers/moe/topk.py) holds iff renormalize is true. norm_topk_prob is getattr(config, "norm_topk_prob",
			// True) (:255), false only for a GGUF checkpoint (:256-257), which no graph states. ASSUMED: the checkpoint
			// does not set it false; the graph does not carry it (qwen3-30b-a3b's config.json states true). If it were
			// false SGLang would select the experts in a launch of its own (RoutingSeparate).
			return plan.KernelImpl{}, plan.RoutingFused, nil
		case "MiniMaxM3SparseForConditionalGeneration":
			// MiniMaxM3MoE binds its runner with no routing method (topk.bind_runner_backend(runner),
			// models/minimax_m3.py:451-459@c4af57ff), so the bypass test fails on an unspecified method
			// (topk.py _can_bypass_trtllm_routing) and SGLang's own top-k is a launch of its own.
			return plan.KernelImpl{}, plan.RoutingSeparate, nil
		case "Qwen3_5MoeForConditionalGeneration":
			// Qwen2MoeSparseMoeBlock builds TopK(top_k, renormalize=norm_topk_prob) with a plain softmax
			// (no grouped top-k, no correction bias) and binds RoutingMethodType.RenormalizeNaive
			// (models/qwen2_moe.py:307-345@297e54fd); its shared expert is a separate MLP here (fusion is
			// off unless enable_cuda_shared_expert_fusion, which qwen3_5.py:1148-1160 does not pass), so
			// num_shared_topk_slots is 0. The bypass test (_can_bypass_trtllm_routing, topk.py:613-650)
			// then holds iff scoring is softmax and renormalize is true. ASSUMED: norm_topk_prob is true.
			// The checkpoint's config.json does not state it; vLLM reads this family with
			// getattr(config, "norm_topk_prob", True) (qwen3_next.py:232@4ba787ec), and Hugging Face's
			// Qwen3.5 router divides the top-k weights by their sum unconditionally. If it were false the
			// experts would be selected by a launch of SGLang's own (RoutingSeparate), a small step-time
			// difference.
			return plan.KernelImpl{}, plan.RoutingFused, nil
		}
		return plan.KernelImpl{}, "", &NotLowered{Name: "moe_runner_backend=flashinfer_trtllm on " + g.Global.Architecture +
			" (whether SGLang bypasses its own top-k depends on the router's method, scoring and renormalisation, which the graph does not carry; " +
			"a plain Renormalize softmax router, such as Qwen3-Next's, bypasses it only when norm_topk_prob holds)", Issue: issueLower}
	case "flashinfer_cutlass":
		// FlashInfer's CUTLASS fused MoE (layers/moe/moe_runner/flashinfer_cutlass.py@c4af57ff), which the
		// unquantized method (quantization/unquant.py:1264, 1401-1410), the FP8 and the NVFP4 ModelOpt methods
		// (modelopt_quant.py:1292-1296, 2387 ff.) run under this backend: SGLang's own top-k selects the experts
		// and the kernel takes their ids. The plan names the kernel; the registry measures its ramp on block-FP8
		// experts on the H100 (gemm_*_fp8_grouped_flashinfer_cutlass), and another format or part is priced by
		// the experts' weight format, which the Result records.
		switch routedExpertsDType(g) {
		case model.DTypeBF16, model.DTypeFP8, model.DTypeNVFP4:
			return plan.ExpertsFlashInferCutlass, plan.RoutingSeparate, nil
		}
		return plan.KernelImpl{}, "", &NotLowered{Name: "moe_runner_backend=flashinfer_cutlass on " + string(routedExpertsDType(g)) + " experts", Issue: issueLower}
	case "marlin":
		// Marlin's FP4 MoE on NVFP4 experts below compute capability 10 (ModelOptNvFp4FusedMoEMethod's Marlin
		// path, modelopt_quant.py:2406, 2760; prepare_moe_nvfp4_layer_for_marlin, marlin_utils_fp4.py): 4-bit
		// weights dequantized in the kernel against bf16 activations, after SGLang's own top-k. The substrate
		// prices NVFP4 experts on Hopper as that W4A16 form by their weight format.
		if major, _ := chip.CapabilityMajor(); routedExpertsDType(g) == model.DTypeNVFP4 && major >= 8 && major < 10 {
			return plan.KernelImpl{}, plan.RoutingSeparate, nil
		}
		return plan.KernelImpl{}, "", &NotLowered{Name: "moe_runner_backend=marlin on " + string(routedExpertsDType(g)) + " experts on compute capability " + chip.ComputeCapability, Issue: issueLower}
	}
	return plan.KernelImpl{}, "", &NotLowered{Name: "moe_runner_backend=" + a.MoeRunnerBackend, Issue: issueLower}
}

// mxfp4Experts is the kernel of --moe-runner-backend flashinfer_mxfp4 on MXFP4 routed experts, the
// backend DeepSeek-V4 resolves to on SM90 and SM100 (arg_groups/model_overrides/deepseek_v4.py:93-96@c4af57ff).
// Mxfp4MoEMethod picks the kernel by the part (layers/quantization/mxfp4.py:379-407@c4af57ff):
// SM100 runs FlashInfer's TRT-LLM-gen MXFP4 block-scale MoE (_fused_experts_flashinfer_mxfp4_sm100_trtllm_gen,
// moe_runner/flashinfer_trtllm.py), which the registry measures (ExpertsFlashInferTRTLLMMXFP4); SM90 runs
// FlashInfer's CUTLASS mixed-input fused MoE with W4 group scaling (cutlass_sm90), for which the registry
// holds no ramp, so the plan states no kernel and the substrate prices the experts by their weight format.
// Expert selection is a launch of its own: DeepSeek-V4 selects with its own top-k (sqrt-softplus scores,
// hash routing in the first layers), which the kernel receives as packed ids.
func mxfp4Experts(a *config.ServerArgs, g *model.Graph, chip *hardware.Chip, note func(name, value, reason string)) (plan.KernelImpl, plan.MoERouting, error) {
	if a2aBackend(a) != "none" {
		return plan.KernelImpl{}, "", &NotLowered{Name: "moe_a2a_backend=" + a2aBackend(a), Issue: issueLower}
	}
	switch routedExpertsDType(g) {
	case model.DTypeMXFP4:
	case model.DTypeNVFP4:
		// A graph that stores the routed experts as NVFP4 (a catalog entry that prices the checkpoint's
		// 4-bit experts at NVFP4's width) is run by the engine on the MXFP4 kernel the backend names. The
		// registry's MXFP4 ramp is measured for MXFP4 weights, so none is claimed: the substrate prices the
		// experts by the graph's weight format, and the plan says so.
		note("moe_runner_backend", "flashinfer_mxfp4",
			"the graph stores the routed experts as nvfp4 and the engine runs the MXFP4 kernel the backend names; the plan names no experts kernel "+
				"and the substrate prices them by the graph's nvfp4 weight format, not by the MXFP4 ramp")
		return plan.KernelImpl{}, plan.RoutingSeparate, nil
	default:
		return plan.KernelImpl{}, "", &NotLowered{Name: "moe_runner_backend=flashinfer_mxfp4 on " + string(routedExpertsDType(g)) + " experts", Issue: issueLower}
	}
	switch g.Global.Architecture {
	case "DeepseekV4ForCausalLM", "DeepseekV41ForCausalLM":
	case "GptOssForCausalLM":
		// GPT-OSS builds TopK(top_k, renormalize=True) (models/gpt_oss.py:215-219@c4af57ff); under the
		// flashinfer_mxfp4 runner the top-k is materialized, not bypassed (layers/moe/topk.py
		// bind_runner_backend: is_flashinfer_mxfp4 and not is_fp4_experts) and the kernel takes the ids
		// (_trtllm_mxfp4_moe_runner routing_method_type TopK, moe_runner/flashinfer_trtllm.py:332), so
		// selection is a launch of its own, as for DeepSeek-V4.
	default:
		return plan.KernelImpl{}, "", &NotLowered{Name: "moe_runner_backend=flashinfer_mxfp4 on " + g.Global.Architecture + " (its routing is not stated)", Issue: issueLower}
	}
	major, _ := chip.CapabilityMajor()
	switch major {
	case 10:
		return plan.ExpertsFlashInferTRTLLMMXFP4, plan.RoutingSeparate, nil
	case 9:
		note("moe_runner_backend", "flashinfer_mxfp4",
			"on SM90 the routed experts run FlashInfer's CUTLASS mixed-input MXFP4 fused MoE (cutlass_sm90, W4A16); the registry measures no ramp "+
				"for it, so the plan names no experts kernel and the substrate prices them by the MXFP4 weight format")
		return plan.KernelImpl{}, plan.RoutingSeparate, nil
	}
	return plan.KernelImpl{}, "", &NotLowered{Name: "moe_runner_backend=flashinfer_mxfp4 on compute capability " + chip.ComputeCapability, Issue: issueLower}
}

// mainStackKinds are the layer kinds the model's own stack uses (its prologue, pattern and epilogue); the
// speculator's kinds (an MTP module) are not part of what a step without speculation prices.
func mainStackKinds(g *model.Graph) []model.LayerKind {
	used := map[string]bool{}
	for _, list := range [][]string{g.Stack.Prologue, g.Stack.Pattern, g.Stack.Epilogue} {
		for _, id := range list {
			used[id] = true
		}
	}
	var out []model.LayerKind
	for _, lk := range g.LayerKinds {
		if used[lk.ID] {
			out = append(out, lk)
		}
	}
	return out
}

// storesNVFP4 reports whether any weight node of the model's own stack states nvfp4 as its stored width:
// the checkpoint is NVFP4-serialized (blis-vllm's storesNode).
func storesNVFP4(g *model.Graph) bool {
	for _, lk := range mainStackKinds(g) {
		for _, n := range lk.Nodes {
			if (n.Op == model.OpGEMM || n.Op == model.OpGroupedGEMM) && n.WeightDType == model.DTypeNVFP4 {
				return true
			}
		}
	}
	return false
}

// routedExpertsDType is the stored width of the routed experts of the model's own stack: the weight dtype
// of its routed GroupedGEMM nodes (a shared expert is not routed), the checkpoint's own where a node states
// none. Mixed widths, or no routed expert, give the empty dtype, which no experts kernel is lowered for.
func routedExpertsDType(g *model.Graph) model.DType {
	var d model.DType
	seen, mixed := false, false
	for _, lk := range mainStackKinds(g) {
		for _, n := range lk.Nodes {
			if n.Op != model.OpGroupedGEMM || n.IsSharedExpert() {
				continue
			}
			w := n.WeightDType
			if w == "" {
				w = g.Global.WeightDType
			}
			if seen && w != d {
				mixed = true
			}
			d, seen = w, true
		}
	}
	if mixed || !seen {
		return ""
	}
	return d
}

// checkDrafter holds a separate drafter's catalog graph to the one the arguments name (DrafterOf): the plan
// states collectives and layouts for its sections (collectiveRuns, nodeLayouts) as the cost model grafts it. A
// target that states a speculator of its own beside a separate drafter is refused: which of the two drafts is not
// modelled here.
func checkDrafter(g, draft *model.Graph, name string) error {
	switch {
	case name == "" && draft == nil:
		return nil
	case draft == nil:
		return fmt.Errorf("the pool drafts with the separate checkpoint %q, whose catalog graph was not given", name)
	case draft.Name != name:
		return fmt.Errorf("the pool drafts with %q and the drafter graph given is %q", name, draft.Name)
	case draft.Speculator == nil:
		return fmt.Errorf("the drafter %s states no speculator, so its graph does not describe a drafter", draft.Name)
	case g.Speculator != nil:
		return &NotLowered{Name: "a separate drafter checkpoint beside the target's own speculator", Issue: issueLower}
	case !drafterArchitectures[draft.Global.Architecture]:
		return &NotLowered{Name: "a drafter checkpoint of architecture " + draft.Global.Architecture + " (its sharding is not stated)", Issue: issueLower}
	}
	return nil
}

// DrafterOf names the catalog model whose graph is the pool's drafter: the repository a separate EAGLE3 draft
// checkpoint's speculative_draft_model_path ends in, lower-cased, which the host hands back to the environment to
// fetch the graph (the kernel grafts it onto the target as its speculator). SGLang loads that checkpoint as the
// draft model of its EAGLE3 worker (speculative_hook.py:131-141, models/llama_eagle3.py@c4af57ff). "" is no
// separate drafter: the pool does not speculate, or its draft ships inside the target (EAGLE, NEXTN), whose graph
// states it as its own speculator.
func DrafterOf(algorithm, draftPath *string) string {
	if algorithm == nil || draftPath == nil || *draftPath == "" || !strings.EqualFold(*algorithm, "EAGLE3") {
		return ""
	}
	return DrafterName(*draftPath)
}

// DrafterName is the catalog name a draft checkpoint's path names: its last element, lower-cased.
func DrafterName(draftPath string) string { return strings.ToLower(path.Base(draftPath)) }

// DrafterOfBlock is DrafterOf over a pool's stated engine block, before any resolution: the draft path is
// never defaulted to a separate checkpoint, so the stated block names the drafter the resolved one does.
func DrafterOfBlock(in PoolInput) (string, error) {
	args, err := Args(in)
	if err != nil {
		return "", err
	}
	alg, _ := args["speculative_algorithm"].(string)
	dp, _ := args["speculative_draft_model_path"].(string)
	return DrafterOf(&alg, &dp), nil
}

// DraftPasses states how the drafter's passes run when the resolved arguments speculate, and
// ok=false when they do not. SGLang's EAGLE worker (v2) extends the draft model over every token the
// target scheduled in a prefill step to write the draft KV (_draft_extend_for_prefill,
// speculative/eagle_worker_v2.py:961-1108@297e54fd), and the draft chain itself (draft(), :660) runs
// in the decode step of a request that has completed its prompt: the passes after the first are
// priced for the requests that complete their prompt in the step. A mid-prompt request's one head
// row in the extend pass (:1000-1050, last-position hidden state per request) is not priced. The
// host hands the words to the cost model as kernel Inputs.DraftFirstPassRows and DraftPassRequests.
func DraftPasses(a *config.ServerArgs) (first plan.FirstPassRows, passes plan.PassRequests, ok bool) {
	if a.SpeculativeAlgorithm == nil || a.SpeculativeNumSteps == nil {
		return "", "", false
	}
	return plan.FirstPassScheduled, plan.PassRequestsSampling, true
}

// mooncakeReason names the substitutions of a P/D node on the Mooncake transfer backend.
const mooncakeReason = "mooncake-transfer-engine: the external transfer engine's synchronous batch transfer is priced as a peer write over the pool's fabric, one chunk at a time on each of SGLang's transfer queues (mooncake/conn.py:3134-3572@c4af57ff); mooncake-session-port: the queue is chosen by the decode node's peer port, standing for the transfer engine's RPC port, which no record states"

// pdDraftKVReason names the substitution of a speculating P/D node's transfer.
const pdDraftKVReason = "pd-draft-kv: SGLang moves the drafter's KV rows (draft_token_to_kv_pool) in the same writes as the target's (disaggregation/prefill.py:380-449@c4af57ff); each write is priced at the pool's KV bytes per token, which holds the drafter's rows only where the pool's plan counts its layers; the first draft's seed (hidden state, top-k, DSA indices; build_eagle_disagg_draft_input, speculative/eagle_disaggregation.py:50-162@c4af57ff) travels in the metadata row, priced as the control message that carries it"
