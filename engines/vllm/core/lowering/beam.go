// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/models/beam/nvidia/allreduce.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408):
// BeamAllReduceWorkspace.create and __init__ (:12-65), beam_allreduce_norm_residual_norm (:110-154),
// _cuda_allreduce_norm_residual_norm (:157-205) and beam_finalize_allreduce_norm_residual_norm (:208-244).
// Also vllm/models/beam/nvidia/model.py (BeamDecoderLayer, :80-187; BeamModel's workspace, :257-266;
// BeamForCausalLM.compute_logits, :464-468), vllm/models/beam/nvidia/moe.py (defer_finalize and forward,
// :112-132), vllm/models/beam/nvidia/attention.py (use_merged_qkv_gate, :35-36; fuse_kv_insert, :146-150;
// forward, :172-231), vllm/models/beam/nvidia/activation.py (beam_softcap_logits, :31-59),
// vllm/model_executor/layers/fused_moe/layer.py (skip_final_all_reduce, :259-264),
// vllm/model_executor/layers/fused_moe/config.py (use_all2all_kernels, :1092-1096; use_deferred_moe_finalize
// and should_defer_moe_finalize, :1575-1647) and
// vllm/model_executor/layers/fused_moe/experts/trtllm_nvfp4_moe.py (_get_chunk_size, :284-303; :318-326).

package lowering

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"
)

// beamArchitecture is Beam's architecture (vllm/model_executor/models/registry.py:84@3b3ffc97).
const beamArchitecture = "BeamForCausalLM"

func isBeam(g *model.Graph) bool {
	return g != nil && strings.TrimSpace(g.Global.Architecture) == beamArchitecture
}

// The experts classes beamLayout.Experts names: the two TRT-LLM NVFP4 classes, whose top-k finalize
// Beam can defer (BeamSparseMoeBlock.defer_finalize, moe.py:112-122), and any other ("").
const (
	beamTRTLLMNVFP4Modular    = "TrtLlmNvFp4ExpertsModular"
	beamTRTLLMNVFP4Monolithic = "TrtLlmNvFp4ExpertsMonolithic"
)

// beamLayout is what vLLM 3b3ffc97 reads to decide Beam's residual boundaries. Each field is a
// resolved value.
type beamLayout struct {
	// CapabilityMajor is the device's compute-capability major.
	CapabilityMajor int
	// TP, DP and PCP are the tensor-, data- and prefill-context-parallel widths; 0 reads as 1.
	TP, DP, PCP int
	// ExpertParallel is enable_expert_parallel.
	ExpertParallel bool
	// BF16 is the model dtype being bfloat16, the only one the workspace takes.
	BF16 bool
	// Hidden is the hidden size, and MaxTokens max(max_num_batched_tokens, max_num_seqs), the most
	// tokens the workspace is sized for (model.py:258-266).
	Hidden, MaxTokens int
	// Multicast is FlashInfer's is_multicast_supported on the device: the GPUs of the TP group share
	// NVLink multicast memory (allreduce.py:45-46).
	Multicast bool
	// Experts is the routed experts' class vLLM builds (beamExpertsClass), "" where the oracle states
	// none; only beamTRTLLMNVFP4Modular and beamTRTLLMNVFP4Monolithic defer the finalize.
	Experts string
	// TopK and NumExperts are the routed experts' top-k and count, which the modular class's chunk
	// reads.
	TopK, NumExperts int
}

// beamWorkspace is BeamAllReduceWorkspace as vLLM builds it, or not.
type beamWorkspace struct {
	Built bool
	// The token bounds __init__ derives (allreduce.py:58-65): a step of at most OneShotMax tokens
	// reduces one-shot, of at most SmallBatchMax the small-batch one-shot, and of at least
	// SeparateNormMin runs the two-shot all-reduce apart from the Triton boundary.
	OneShotMax, SmallBatchMax, SeparateNormMin int
}

// The constants of allreduce.py:14 and :62-65.
const (
	beamOneShotMaxBytes       = 1024 * 1024
	beamSmallBatchBytes       = 3200 * 1024
	beamSeparateNormBytesRank = 10 * 1024 * 1024
)

// beamWorkspaceFor is BeamAllReduceWorkspace.create over the TP group (allreduce.py:20-49): a group
// of 2, 4 or 8 ranks, a bfloat16 model, a hidden size that is a multiple of 1024 in [1024, 8192], the
// Beam op built (the release builds csrc/beam for 9.0a, 10.0af and 10.3af, CMakeLists.txt:833-840@3b3ffc97)
// and FlashInfer installed (a dependency of the CUDA release), on a compute-capability-9 or -10 device
// with NVLink multicast, every rank agreeing.
func beamWorkspaceFor(l beamLayout) beamWorkspace {
	tp := max(l.TP, 1)
	if !slices.Contains([]int{2, 4, 8}, tp) || !l.BF16 || l.Hidden%1024 != 0 || l.Hidden < 1024 || l.Hidden > 8192 {
		return beamWorkspace{}
	}
	if (l.CapabilityMajor != 9 && l.CapabilityMajor != 10) || !l.Multicast {
		return beamWorkspace{}
	}
	token := l.Hidden * 2
	rankToken := tp * token
	return beamWorkspace{Built: true, OneShotMax: beamOneShotMaxBytes / rankToken,
		SmallBatchMax:   beamSmallBatchBytes / rankToken,
		SeparateNormMin: (beamSeparateNormBytesRank*tp + token - 1) / token}
}

// beamBoundaries is how Beam's decoder layers run their two residual boundaries under one layout.
type beamBoundaries struct {
	ws beamWorkspace
	// MoEFused is the MoE layers' MLP boundary taking the workspace: the experts leave their final
	// all-reduce to it, skip_final_all_reduce (model.py:127-130; layer.py:259-264): no all-to-all
	// kernels (expert parallelism with data or prefill-context parallelism above one,
	// use_all2all_kernels, config.py:1092-1096) and no sequence parallelism (Beam passes none).
	// A dense layer's always does where the workspace is built.
	MoEFused bool
	// DeferMax is the largest step whose MoE top-k finalize runs inside the boundary kernel
	// (should_defer_moe_finalize, config.py:1629-1636); 0 when it never does.
	DeferMax int
}

// beamBoundariesFor resolves the boundaries vLLM 3b3ffc97 builds for Beam under l.
func beamBoundariesFor(l beamLayout) beamBoundaries {
	b := beamBoundaries{ws: beamWorkspaceFor(l)}
	if !b.ws.Built {
		return b
	}
	tp, dp, pcp := max(l.TP, 1), max(l.DP, 1), max(l.PCP, 1)
	all2all := l.ExpertParallel && (dp > 1 || pcp > 1)
	b.MoEFused = !all2all
	// defer_finalize (moe.py:112-122) for the TRT-LLM NVFP4 classes, read by use_deferred_moe_finalize
	// (config.py:1575-1592): TP above one with dp, ep and pcp 1 (ep_size is tp x dp x pcp under
	// expert parallelism, FusedMoEParallelConfig.make) and no hidden-dim padding, which the
	// NVFP4 TRT-LLM experts do not apply at Beam's width.
	trtllm := l.Experts == beamTRTLLMNVFP4Modular || l.Experts == beamTRTLLMNVFP4Monolithic
	if b.MoEFused && trtllm && tp > 1 && dp == 1 && pcp == 1 && !l.ExpertParallel {
		b.DeferMax = l.MaxTokens
		if l.Experts == beamTRTLLMNVFP4Modular {
			// The modular class lowers the cap to its single-launch chunk when it is built
			// (trtllm_nvfp4_moe.py:318-326, _get_chunk_size :284-303).
			b.DeferMax = min(b.DeferMax, beamTRTLLMChunk(l.TopK, l.NumExperts))
		}
	}
	return b
}

// beamTRTLLMChunk is TrtLlmNvFp4ExpertsBase._get_chunk_size (trtllm_nvfp4_moe.py:284-303).
func beamTRTLLMChunk(topK, experts int) int {
	const maxGridY, tile = 65535, 128
	if topK <= 0 {
		return 300000
	}
	return min(300000, (experts+(maxGridY-experts+1)*tile-1)/topK)
}

// beamStep is the calls one Beam decoder layer makes at its two boundaries in a step of tokens, in
// the oracle's words (oracle/beamfusion): the attention's and the MLP's own reduction ("o_proj_reduce",
// "mlp_reduce", "experts_reduce", or "..._no_reduce" where the boundary takes it), then the boundary's
// ops: "beam_allreduce_norm" with its regime, or "beam_allreduce" and "beam_norm_residual_norm", or
// "beam_norm_residual_norm" alone. Finalize is, for an MoE layer, who runs the top-k finalize: the
// experts, or the boundary kernel.
type beamStep struct {
	Attn, MLP []string
	Finalize  string
}

// step is the layer's calls in a step of tokens (BeamDecoderLayer.forward, model.py:151-187).
func (b beamBoundaries) step(moe bool, tokens int) beamStep {
	var s beamStep
	fusedOp := func(unfinalized bool) string {
		w := b.ws
		small := !unfinalized && tokens <= w.SmallBatchMax
		name := "beam_allreduce_norm"
		if small || tokens <= w.OneShotMax {
			name += "_oneshot"
		} else {
			name += "_twoshot"
		}
		if small {
			name += "_small"
		}
		if unfinalized {
			name += "_finalize"
		}
		return name
	}
	boundary := func(fused bool) []string {
		switch {
		case !fused:
			return []string{"beam_norm_residual_norm"}
		case tokens >= b.ws.SeparateNormMin:
			return []string{"beam_allreduce", "beam_norm_residual_norm"}
		}
		return []string{fusedOp(false)}
	}
	reduce := func(module string) string {
		if b.ws.Built {
			return module + "_no_reduce"
		}
		return module + "_reduce"
	}
	s.Attn = append([]string{reduce("o_proj")}, boundary(b.ws.Built)...)
	if !moe {
		s.MLP = append([]string{reduce("mlp")}, boundary(b.ws.Built)...)
		return s
	}
	if b.DeferMax > 0 && tokens <= b.DeferMax {
		// BeamSparseMoeBlock.forward returns the unfinalized output (moe.py:127-130), and the
		// finalize boundary always takes the fused kernel (allreduce.py:208-244).
		s.Finalize, s.MLP = "boundary", []string{fusedOp(true)}
		return s
	}
	s.Finalize = "experts"
	s.MLP = append([]string{reduce("experts")}, boundary(b.ws.Built && b.MoEFused)...)
	return s
}

// beamBoundaryChange is, for one boundary's calls, the launches they make beyond the graph's all-reduce and
// norm nodes: the one fused kernel replaces both (-1); a separate all-reduce and norm, or a boundary
// whose all-reduce the graph's collective decisions already state, launch as the graph counts them.
func beamBoundaryChange(ops []string) int {
	for _, op := range ops {
		if strings.HasPrefix(op, "beam_allreduce_norm") {
			return -1
		}
	}
	return 0
}

// layerChange is the launch change of one decoder layer in a step of tokens: its two boundaries,
// and, for an MoE layer whose finalize the boundary runs, the experts' own finalize kernel, one of
// the grouped GEMM's launches (permute, offsets, GEMM, unpermute: the cost model's per-primitive
// count), which the deferred path does not launch (UnfinalizedMoEOutput, moe_output.py:11-23@3b3ffc97).
func (b beamBoundaries) layerChange(moe bool, tokens int) int {
	s := b.step(moe, tokens)
	n := beamBoundaryChange(s.Attn) + beamBoundaryChange(s.MLP)
	if s.Finalize == "boundary" {
		n--
	}
	return n
}

// beamKVInsertFused is BeamAttention's fused KV insert for one layer: fuse_kv_insert, the backend is
// FLASH_ATTN or FLASHINFER, decode-context parallelism is off and the layer shares no KV
// (attention.py:146-150), and at each call the cache is bfloat16, as the queries are
// (attention.py:190-199). Then beam_qk_norm_rope writes the KV cache and the attention layer is given
// no k and v, so its backend writes nothing (attention.py:201-222). cacheDType is the layer's
// kv_cache_dtype in vLLM's spelling; "auto" is the model's bfloat16.
func beamKVInsertFused(backend, cacheDType string, dcp int) bool {
	if backend != "FLASH_ATTN" && backend != "FLASHINFER" || max(dcp, 1) > 1 {
		return false
	}
	return cacheDType == "" || cacheDType == "auto" || cacheDType == "bfloat16"
}

// beamMergedQKVGate is use_merged_qkv_gate (attention.py:35-36): the q, k, v and gate projections are
// one MergedColumnParallelLinear when every rank holds a whole KV head, and the QKV and gate
// projections run apart otherwise (attention.py:72-102, 175-187).
func beamMergedQKVGate(kvHeads, tp int) bool { return kvHeads >= max(tp, 1) }

// beamSoftcapLaunches and beamSoftcapPasses are BeamForCausalLM.compute_logits' softcap
// (model.py:464-468): one Triton launch over the gathered logits of the rows the rank samples, which
// loads each element and stores it back in place in the logits dtype (beam_softcap_logits,
// activation.py:31-59), computing the tanh in FP32 between. compute_logits runs after the forward,
// outside the captured graph. Every Beam checkpoint the catalog holds states final_logit_softcapping
// (30.0, each config.json; TestBeamCheckpointsStateTheSoftcap), which the graph does not carry, so the
// lowering states it for the architecture. COVERAGE LIMIT: a Beam checkpoint without the softcap
// would be priced with it.
const (
	beamSoftcapLaunches = 1
	beamSoftcapPasses   = 2
)

// beamSampling adds Beam's softcap to the sampling plan sp.
func beamSampling(g *model.Graph, sp plan.SamplingPlan) plan.SamplingPlan {
	if !isBeam(g) {
		return sp
	}
	w := sp.LogitsElementBytes
	if w <= 0 {
		w = 2 // the head's bfloat16 logits: Beam's checkpoints state no head_dtype
	}
	sp.ProcessorLaunches += beamSoftcapLaunches
	sp.ProcessorBytesPerElement += beamSoftcapPasses * w
	return sp
}

// The grammar bitmask kernel's share of the sampling plan: vLLM's own Triton kernel
// _apply_grammar_bitmask_kernel, launched eagerly in sample() after the softcap and before the sampler
// (vllm/v1/worker/gpu/structured_outputs.py:30-130, vllm/v1/worker/gpu/model_runner.py:1768-1783@3b3ffc97),
// with one bitmask row per sampled position of each constrained request (k + 1 under speculation,
// mask_stride, vllm/v1/structured_output/__init__.py:364-366,476-478@3b3ffc97), reading one int32 of
// bitmask per 32 vocabulary entries (vllm/v1/structured_output/utils.py:56-57@3b3ffc97) and writing -inf
// only to the disallowed entries. The plan prices it over the rows the rank samples: vLLM loads
// mask_stride rows for every constrained request that is not mid-prefill, so a prompt's first token
// under speculation, a step that proposes no drafts and a trimmed verify read more rows than priced,
// and a mid-prefill chunk fewer (vllm/v1/worker/gpu/structured_outputs.py:99-115,
// vllm/v1/core/sched/scheduler.py:2519-2524@3b3ffc97); a row is a few tens of kilobytes.
const (
	beamBitmaskLaunches        = 1
	beamBitmaskBytesPerElement = 4.0 / 32
)

// beamGrammarSampling adds the grammar-constrained decoding of a pool whose every request the Beam
// parser constrains (beamConstrainedParser) to the sampling plan sp: the bitmask kernel, and the
// sampler awaiting the host, which under async scheduling defers each step's sampling until the host
// has processed the previous step's output and filled the bitmask (plan.SamplingPlan.AwaitsHost).
func beamGrammarSampling(sp plan.SamplingPlan) plan.SamplingPlan {
	sp.ProcessorLaunches += beamBitmaskLaunches
	sp.ProcessorBytesPerElement += beamBitmaskBytesPerElement
	sp.AwaitsHost = true
	return sp
}

// beamGrammarIssue is the open issue about pricing vLLM's grammar-constrained decoding in full
// (the host side: xgrammar fill, accept, rollback and compile).
const beamGrammarIssue = "https://github.com/inference-sim/inference-sim/issues/2991"

// beamGrammarNote is the Result note for a pool the Beam parser constrains: what is priced, and
// exactly what is not.
func beamGrammarNote(parser string) string {
	return parser + " \"beam\" with " + vllmsettings.BeamAlwaysConstrainOutputEnv + " on attaches an xgrammar " +
		"structural tag to every chat request (vllm/parser/beam.py:122-136,192-201@3b3ffc97), so every " +
		"simulated request is taken to be a chat request and grammar-constrained. Priced: the bitmask kernel " +
		"over every sampled row (one eager launch, and 4 bytes of bitmask read per 32 vocabulary entries, at " +
		"the HBM rate), and the step boundary under async scheduling: a step that decodes is sampled only " +
		"after the host has processed the previous step's output (vllm/v1/engine/core.py:798-833,875-901" +
		"@3b3ffc97), priced as the scheduler host overlapping only the forward pass, not the head, sampler or " +
		"drafter (an approximation: vLLM runs the next schedule beside the deferred sampling, which the " +
		"registry's one scheduler-host figure cannot separate from the output processing). NOT priced (" +
		beamGrammarIssue + "): the host's xgrammar work each step (a " +
		"bitmask fill per sampled row, the draft accepts and rollback, and the accept of the sampled " +
		"tokens in update_from_output; vllm/v1/structured_output/__init__.py:353-505@3b3ffc97), which no " +
		"registry entry measures, so the step boundary exposes only the host time the registry already " +
		"prices; the grammar compile before a request's first schedule " +
		"(WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR, vllm/v1/request.py:125-126@3b3ffc97), so a request is " +
		"schedulable at once; the bitmask's IPC, staging and host-to-device copies, the row mapping's copy " +
		"and, with a drafter, the draft-token fetch (vllm/v1/worker/gpu/structured_outputs.py:30-86, " +
		"vllm/v1/engine/core.py:887-894@3b3ffc97); the bitmask rows vLLM reads beyond the rows sampled (a " +
		"prompt's first token under speculation, a step without drafts); and the kernel's writes to " +
		"disallowed entries, whose count is the grammar state's."
}

// beamMulticast is whether the catalog states that the chip's GPUs share NVLink multicast memory
// (hardware.Chip.NVLinkMulticast, the CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED that FlashInfer's
// is_multicast_supported returns, vllm/models/beam/nvidia/allreduce.py:45-46@3b3ffc97), and whether
// it states it at all.
func beamMulticast(chip hardware.Chip) (multicast, known bool) {
	if chip.NVLinkMulticast == nil {
		return false, false
	}
	return *chip.NVLinkMulticast, true
}

// beamLayerKinds counts the target stack's decoder layers and, of them, the MoE ones.
func beamLayerKinds(g *model.Graph) (layers, moe int, err error) {
	byID := map[string]model.LayerKind{}
	for _, lk := range g.LayerKinds {
		byID[lk.ID] = lk
	}
	for _, id := range g.Stack.Expand() {
		lk, ok := byID[id]
		if !ok {
			return 0, 0, fmt.Errorf("lower: the stack names layer kind %q, which the graph does not declare", id)
		}
		layers++
		if layerRunsRoutedExperts(lk.Nodes) {
			moe++
		}
	}
	return layers, moe, nil
}

// beamLowering states what Beam's own kernels change in the plan p: the launches its fused boundaries,
// KV insert and unmerged gate projection add or remove (p.Launches), its logit softcap (p.Sampling),
// and, where the Beam parser constrains every request, the grammar bitmask and the sampler awaiting
// the host (beamGrammarSampling), with a note naming what is not priced. It runs after the batch limits and the attention backends are resolved. A model that
// is not Beam is left as it is.
func beamLowering(g *model.Graph, c *lowerContext, eng vllmsettings.Settings, backends *attentionSelection,
	p *plan.PoolPlan, note func(name, value, reason string)) error {
	if !isBeam(g) {
		return nil
	}
	p.Sampling = beamSampling(g, p.Sampling)
	if parser := beamConstrainedParser(g, eng); parser != "" {
		p.Sampling = beamGrammarSampling(p.Sampling)
		note("grammar_constrained_decoding", "priced in part", beamGrammarNote(parser))
	}
	layers, moeLayers, err := beamLayerKinds(g)
	if err != nil || layers == 0 {
		return err
	}
	pl := c.pool.Parallel
	maxTokens := max(int(p.Batch.Tokens), p.Batch.Requests)
	l := beamLayout{CapabilityMajor: c.family, TP: pl.TP, DP: pl.DP, PCP: pl.PCP, ExpertParallel: pl.EnableExpertParallel,
		BF16: true, Hidden: g.Global.HiddenSize, MaxTokens: maxTokens}
	// The routed experts class is the Beam MoE-backend oracle's answer (beamExpertsClass,
	// oracle/beammoe): only the TRT-LLM NVFP4 classes defer their finalize.
	l.Experts = beamExpertsClass(g, c.family, pl, eng)
	for _, lk := range g.LayerKinds {
		for _, n := range lk.Nodes {
			if runsRoutedExperts(n) {
				l.TopK, l.NumExperts = n.TopK, n.Experts
			}
		}
	}
	multicast, known := beamMulticast(c.chip)
	l.Multicast = multicast
	if !known {
		if l.Multicast = true; beamWorkspaceFor(l).Built {
			note("beam_allreduce_norm_fusion", "not resolved",
				"vLLM builds Beam's fused all-reduce and boundary kernel only where the TP group's GPUs share NVLink "+
					"multicast memory (BeamAllReduceWorkspace.create, vllm/models/beam/nvidia/allreduce.py:44-48@3b3ffc97), "+
					"and the catalog states no multicast fact for "+c.chip.Name+"; the plan prices the path vLLM takes "+
					"without it: the module's all-reduce and the Triton boundary kernel at every boundary, and the MoE "+
					"finalize in the experts")
		}
		l.Multicast = false
	}
	b := beamBoundariesFor(l)
	if b.ws.Built {
		note("beam_allreduce_norm_fusion", "fused below "+strconv.Itoa(b.ws.SeparateNormMin)+" tokens",
			"each boundary's all-reduce runs inside Beam's own multicast kernel with the post norm, the residual and the "+
				"next norm (one launch for the graph's all-reduce and norm nodes); it is priced on the plan's "+
				"tensor-parallel all-reduce lane, the measured lane of an SM all-reduce over peer memory, as no figure "+
				"of Beam's kernel exists")
	}

	// The per-layer constants: the KV insert, layer by layer, and the gate projection.
	capStr := ""
	if major, minor := capability(c.chip); major > 0 {
		capStr = fmt.Sprintf("%d.%d", major, minor)
	}
	stated := eng.BlockSize
	skipSWA := slices.Contains(eng.KVCacheDTypeSkipLayers, "sliding_window")
	byID := map[string]model.LayerKind{}
	for _, lk := range g.LayerKinds {
		byID[lk.ID] = lk
	}
	kvFused, unmerged := 0, 0
	unresolved := ""
	for _, id := range g.Stack.Expand() {
		for _, n := range byID[id].Nodes {
			if n.Op != model.OpAttention {
				continue
			}
			kv := eng.CacheDType
			if skipSWA && n.AttentionKind == model.AttentionSWA {
				kv = "auto" // kv_cache_dtype_skip_layers keeps a sliding layer at the model dtype
			}
			if kv == "" {
				kv = "auto"
			}
			backend, ok := backends.targetBackend(id)
			if !ok {
				a, err := lookupAttention(attnQueryFor(n, capStr, pl.TP, kv, stated, ""))
				if err != nil {
					unresolved = err.Error()
					continue
				}
				backend = a.Selected
			}
			if beamKVInsertFused(backend, kv, pl.DCP) {
				kvFused++
			}
			if !beamMergedQKVGate(n.NumKVHeads, pl.TP) {
				unmerged++
			}
		}
	}
	if unresolved != "" {
		note("beam_kv_insert", "not resolved", "the attention backend of a Beam layer is not resolved, so its KV write "+
			"is priced as the backend's own: "+unresolved)
	}
	if kvFused > 0 {
		note("beam_kv_insert", strconv.Itoa(kvFused)+" layers",
			"with a bfloat16 KV cache on FLASH_ATTN or FLASHINFER, beam_qk_norm_rope writes the KV cache and the "+
				"attention layer writes none (vllm/models/beam/nvidia/attention.py:146-150, 190-222@3b3ffc97): the "+
				"attention node's cache-write launch is not counted, and its bytes stay priced")
	}
	if unmerged > 0 {
		note("beam_qkv_gate_projection", "separate",
			"Beam merges q, k, v and the output gate into one GEMM only where each rank holds a whole KV head "+
				"(use_merged_qkv_gate, vllm/models/beam/nvidia/attention.py:35-36@3b3ffc97); at this width the gate "+
				"projection is a launch of its own, counted, but the cost model prices the two as one wider GEMM, "+
				"as it fuses consecutive column-parallel projections of one input")
	}

	// The launch change of the whole stack at a step of tokens, spread over its layers. The plan
	// states one change per layer, so a stack whose dense and MoE layers change by different counts
	// is stated as the rounded mean, and the note gives the exact total.
	dense := layers - moeLayers
	total := func(tokens int) int {
		return dense*b.layerChange(false, tokens) + moeLayers*b.layerChange(true, tokens) - kvFused + unmerged
	}
	top := max(maxTokens, 1)
	bounds := []int{1}
	for _, v := range []int{b.ws.SeparateNormMin, b.DeferMax + 1} {
		if v > 1 && v <= top {
			bounds = append(bounds, v)
		}
	}
	slices.Sort(bounds)
	bounds = slices.Compact(bounds)
	var changes []plan.LaunchChange
	var exact []string
	for i, from := range bounds {
		to := top
		if i+1 < len(bounds) {
			to = bounds[i+1] - 1
		}
		t := total(from)
		per := int(math.Round(float64(t) / float64(layers)))
		if per*layers != t {
			exact = append(exact, fmt.Sprintf("%d to %d tokens: %d over %d layers, stated as %d a layer", from, to, t, layers, per))
		}
		if per == 0 {
			continue
		}
		if n := len(changes); n > 0 && changes[n-1].PerLayer == per && int(changes[n-1].ToTokens) == from-1 {
			changes[n-1].ToTokens = units.Tokens(to)
			continue
		}
		changes = append(changes, plan.LaunchChange{FromTokens: units.Tokens(from), ToTokens: units.Tokens(to), PerLayer: per})
	}
	p.Launches = changes
	if len(exact) > 0 {
		note("beam_launch_change", "rounded per layer", "the plan states one launch change for every layer, and Beam's dense "+
			"and MoE layers differ: "+strings.Join(exact, "; "))
	}
	return nil
}
