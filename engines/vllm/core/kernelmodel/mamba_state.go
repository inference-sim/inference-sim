// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/model_executor/layers/mamba/mamba_utils.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// The recurrent layers' state shapes and dtypes: MambaStateShapeCalculator.mamba2_state_shape
// (mamba/mamba_utils.py:184-210@3b3ffc97), gated_delta_net_state_shape (mamba/mamba_utils.py:279-311@3b3ffc97),
// kda_state_shape (mamba/mamba_utils.py:313-337@3b3ffc97) and extra_groups_for_head_shards
// (mamba/mamba_utils.py:268-277@3b3ffc97); MambaStateDtypeCalculator._mamba_state_dtype
// (mamba/mamba_utils.py:100-113@3b3ffc97) and kda_state_dtype (mamba/mamba_utils.py:146-163@3b3ffc97). The spec
// and layer config each layer builds: MambaBase.get_kv_cache_spec and get_kv_cache_config
// (vllm/model_executor/layers/mamba/abstract.py:83-112@3b3ffc97), MambaMixer2.get_kv_cache_spec, a
// component spec of x | B | C (mamba_mixer2.py:1251-1260@3b3ffc97), and each layer's
// get_cache_checkpoint_alignment: Mamba2's (mamba_mixer2.py:1206-1211@3b3ffc97) and
// KimiK3DeltaAttention's (vllm/models/kimi_k3/nvidia/kda.py:940-941@3b3ffc97), with
// resolve_kda_prefill_backend (kimi_k3/nvidia/kda.py:492-531@3b3ffc97) and
// kda_prefill_checkpoint_alignment (vllm/model_executor/layers/mamba/kda_checkpoint.py:22-33@3b3ffc97).
// The engine settings the model hooks set: MambaModelConfig, NemotronHForCausalLMConfig and
// Qwen3_5ForConditionalGenerationConfig (vllm/model_executor/models/config.py:1341-1368, 1411-1438,
// 1588-1614@3b3ffc97);
// the hybrid block alignment is core/vllm.AlignHybridBlockSize.

package kernelmodel

import (
	"errors"
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
)

// kdaGateLowerBoundAssumption is the one fact the KDA prefill backend turns on that the model
// graph does not carry: whether the checkpoint states linear_attn_config.gate_lower_bound
// (FlashKDA needs a bounded gate, kda.py:359-375@3b3ffc97). The catalog's kimi-k3 config.json
// states -5.0, and this package takes every KDA graph to be a checkpoint that does.
const kdaGateLowerBoundAssumption = "kda_prefill_backend = flashkda: the graph does not carry the checkpoint's " +
	"linear_attn_config.gate_lower_bound, which FlashKDA needs bounded (vllm/models/kimi_k3/nvidia/kda.py:359-375@3b3ffc97); " +
	"the catalog's Kimi-K3 config states -5.0, and a KDA graph is taken to state one. A checkpoint without it runs the " +
	"triton backend, whose prefill checkpoint alignment is FLA_CHUNK_SIZE, 64, not FlashKDA's 16 " +
	"(vllm/model_executor/layers/mamba/kda_checkpoint.py:24-29@3b3ffc97)"

// mambaEnv is what the recurrent layers' spec turns on beside the graph and the engine block.
type mambaEnv struct {
	// tp is the pool's tensor-parallel width; dcp and pcp its decode and prefill context
	// parallel widths, which a recurrent layer does not shard under (MambaBase.supports_dcp is
	// False, mamba/abstract.py:26@3b3ffc97).
	tp, dcp, pcp int
	// capability is the chip's compute capability major version, 0 when unknown.
	capability int
	// maxModelLen is the window the engine serves when it is stated or the model's default, 0 when
	// the engine fits it to memory.
	maxModelLen int
}

// mambaPlan is what the model's recurrent layers resolve to: the one KV cache spec each builds,
// and the engine block size the hybrid alignment leaves.
type mambaPlan struct {
	// node is the geometry every recurrent layer of the model shares.
	node geometry
	// blockSize is the engine's block_size after the hybrid alignment; source says how.
	blockSize int
	source    string
	// run is the "mamba" run one layer of the model's main geometry is (Count 1); runs holds the
	// run of every geometry the model has, which is that one alone unless the architecture builds
	// several Mamba state layouts (Qwen4Exp's Gated DeltaNet layers and its per-layer embedding's
	// short convolution, get_mamba_specs_from_config, qwen4_exp/nvidia/model.py:1006-1026@3b3ffc97).
	run  KVLayerRun
	runs map[geometry]KVLayerRun
	// assumptions are the facts the plan could not read from the graph, as pricing assumptions.
	assumptions []string
}

// geometry is the fields of a recurrent node that decide its state, so two layers share one spec
// only when they agree.
type geometry struct {
	kind                                                   model.RecurrentKind
	heads, stateSize, groups, convKernel, intermediateSize int
	stateDType                                             model.DType
	convDilation                                           int
}

func recurrentGeometry(n model.Node) geometry {
	return geometry{n.RecurrentKind, n.NumHeads, n.StateSize, n.NumGroups, n.ConvKernel, n.IntermediateSize, n.StateDType, n.ConvDilation}
}

// stackNodes calls f for every node of the layer kinds the stack names, in model order.
func stackNodes(g *model.Graph, stack model.Stack, f func(kind string, n model.Node)) {
	kinds := map[string]model.LayerKind{}
	for _, k := range g.LayerKinds {
		kinds[k.ID] = k
	}
	for _, id := range stack.Expand() {
		for _, n := range kinds[id].Nodes {
			f(id, n)
		}
	}
}

// hasRecurrent is whether the target's stack holds a recurrent layer.
func hasRecurrent(g *model.Graph) bool {
	if g == nil || isInkling2(g) {
		// Inkling 2's short convolutions are not Mamba states: each layer's four streams live in
		// a sliding-window cache of the layer (inkling2KVLayers), so no Mamba page is aligned.
		return false
	}
	found := false
	stackNodes(g, g.Stack, func(_ string, n model.Node) { found = found || n.Op == model.OpRecurrentUpdate })
	return found
}

// planMamba is the spec the pinned vLLM builds for each of a graph's recurrent layers, and the block
// size its platform leaves the engine, for the engine block e (its unstated cache dtype already
// resolved). It is nil for a graph with no recurrent layer. What it does not read it refuses by
// name, naming the setting or the graph field.
func planMamba(g *model.Graph, e engineconfig.Engine, env mambaEnv) (*mambaPlan, error) {
	if !hasRecurrent(g) {
		return nil, nil
	}
	refuse := func(format string, a ...any) (*mambaPlan, error) {
		return nil, fmt.Errorf("recurrent layers: "+format, a...)
	}
	var first *model.Node
	var extra []model.Node // short convolutions beside the main geometry, where the architecture builds several layouts
	var mixed error
	several := isQwen4Exp(g.Global.Architecture)
	stackNodes(g, g.Stack, func(id string, n model.Node) {
		if n.Op != model.OpRecurrentUpdate || mixed != nil {
			return
		}
		switch {
		case several && n.RecurrentKind == model.RecurrentShortConv:
			for _, e := range extra {
				if recurrentGeometry(e) == recurrentGeometry(n) {
					return
				}
			}
			extra = append(extra, n)
		case first == nil:
			c := n
			first = &c
		case recurrentGeometry(*first) != recurrentGeometry(n):
			mixed = fmt.Errorf("layer kind %s: a %s state of another geometry than the model's other recurrent layers; "+
				"vLLM sizes one Mamba page for the model (Platform._align_hybrid_block_size, "+
				"vllm/platforms/interface.py:1137-1153@3b3ffc97), so a model of several is not mapped", id, n.RecurrentKind)
		}
	})
	if mixed != nil {
		return refuse("%v", mixed)
	}
	if first == nil {
		return refuse("the model's only recurrent layers are short convolutions, which only a Gated DeltaNet model's per-layer embedding builds")
	}
	n := *first
	if sp := g.Speculator; sp != nil && e.Speculative != nil && e.Speculative.NumSpecTokens > 0 {
		var drafter error
		stackNodes(g, sp.Stack, func(id string, d model.Node) {
			if d.Op == model.OpRecurrentUpdate && drafter == nil {
				drafter = fmt.Errorf("drafter layer kind %s holds a recurrent layer, whose state is not mapped", id)
			}
		})
		if drafter != nil {
			return refuse("%v", drafter)
		}
	}
	if env.dcp > 1 || env.pcp > 1 {
		return refuse("decode_context_parallel_size %d and prefill_context_parallel_size %d: a recurrent layer's state is "+
			"replicated across context-parallel ranks (MambaBase.supports_dcp is False, "+
			"vllm/model_executor/layers/mamba/abstract.py:26@3b3ffc97), which is not modelled "+
			"(https://github.com/inference-sim/inference-sim/issues/2799)", env.dcp, env.pcp)
	}

	// The cache mode that runs: a recurrent layer's state is cached when prefix caching is on and
	// not when it is off. The release has no mamba_cache_mode to state (vLLM PR 63830).
	if e.MambaCacheMode != "" {
		return refuse("mamba_cache_mode %q: this release has no mamba_cache_mode; the state is cached when enable_prefix_caching is on", e.MambaCacheMode)
	}
	mode := "none"
	if e.EnablePrefixCaching == nil || *e.EnablePrefixCaching {
		mode = "align"
	}

	numSpec := 0
	if sp := e.Speculative; sp != nil && sp.NumSpecTokens > 0 {
		numSpec = sp.NumSpecTokens
	}
	modelBytes, modelBF16 := modelDType(g)
	convBytes, ssmBytes, err := stateDTypes(n, e, modelBytes)
	if err != nil {
		return refuse("%v", err)
	}
	conv, ssm, err := stateElems(n, env.tp, numSpec)
	if err != nil {
		return refuse("%v", err)
	}
	state := conv*int64(convBytes) + ssm*int64(ssmBytes)
	// Every geometry's own state; the model's page is the largest (platforms/interface.py:1140-1147
	// @3b3ffc97), and the smaller states are padded to it.
	states := map[geometry]int64{recurrentGeometry(n): state}
	page := state
	for _, x := range extra {
		xconv, _, err := stateElems(x, env.tp, numSpec)
		if err != nil {
			return refuse("%v", err)
		}
		xc, _, err := stateDTypes(x, e, modelBytes)
		if err != nil {
			return refuse("%v", err)
		}
		states[recurrentGeometry(x)] = xconv * int64(xc)
		page = max(page, states[recurrentGeometry(x)])
	}

	plan := &mambaPlan{node: recurrentGeometry(n)}
	run := KVLayerRun{Count: 1, Spec: "mamba", StateBytes: int(state), MambaCacheMode: mode,
		NumSpeculativeBlocks: numSpec}
	kdaBackend := ""
	if n.RecurrentKind == model.RecurrentKDA {
		kdaBackend = kdaPrefillBackend(env.capability, modelBF16, n.StateSize, ssmBytes)
		if kdaBackend == "flashkda" {
			plan.assumptions = append(plan.assumptions, kdaGateLowerBoundAssumption)
		}
	}
	checkpoint, grid := 0, false
	if mode == "align" {
		checkpoint, grid = prefillCheckpointAlignment(n, kdaBackend, env.capability)
	}
	if checkpoint > 0 {
		run.NumPrefillCheckpointBlocks, run.PrefillCheckpointAlignment = 1, checkpoint
	}

	// Without prefix caching the Mamba block covers max_model_len, and with it the Mamba block is the
	// block_size (MambaModelConfig.verify_and_update_config, models/config.py:1361-1368@3b3ffc97).
	mambaBlock := 0
	if mode == "none" {
		if env.maxModelLen <= 0 {
			return refuse("mamba_cache_mode none sets mamba_block_size to max_model_len, which is not stated and which " +
				"the engine fits to the KV budget that this block size sizes")
		}
		mambaBlock = env.maxModelLen
	}

	attn, err := attentionOf(g, e, env.tp)
	if err != nil {
		return refuse("%v", err)
	}
	if !attn.present {
		// No attention layer, so no attention backend: update_block_size_for_backend returns
		// before it chooses or aligns a block size (interface.py:810-813@3b3ffc97), and the
		// block_size is the stated one or CacheConfig.DEFAULT_BLOCK_SIZE, 64 at the pin
		// (cache.py:185,487-488@3b3ffc97; 732e49d442 raised it from 16).
		plan.blockSize, plan.source = e.BlockSize, "stated"
		if plan.blockSize <= 0 {
			plan.blockSize, plan.source = vllm.DefaultBlockSize(), fmt.Sprintf("CacheConfig.DEFAULT_BLOCK_SIZE, %d (vllm/config/cache.py:185,487-488@3b3ffc97): "+
				"the model has no attention layer, so no attention backend aligns it (vllm/platforms/interface.py:810-812@3b3ffc97)", vllm.DefaultBlockSize())
		}
		run.BlockSize = mambaBlock
		if mode == "align" {
			run.BlockSize = plan.blockSize
		}
		plan.run, plan.runs = run, runsOf(run, states)
		return plan, nil
	}
	block := e.BlockSize
	if block <= 0 {
		switch {
		case attn.mla:
			// An MLA model's alignment is at least 128 tokens, and every dense MLA backend's smallest
			// kernel block (16, 32, 64 or 128) divides it, so the size the backends would have chosen
			// first, at most 128, does not change the result.
			block = 16
		case attn.kernelErr != nil:
			return refuse("block_size is not stated, and %v (%s)", attn.kernelErr, vllm.BlockSizeIssue)
		default:
			// Every non-MLA CUDA attention backend accepts a 16-token block (FlashAttention
			// flash_attn.py:472-480, FlashInfer flashinfer.py:678-700,732-749, Triton
			// triton_attn.py:345-346@3b3ffc97) and prefers none other (backend.py:167-176@3b3ffc97;
			// FlashAttention's preference differs only at fp8 KV and head size 512 on SM90,
			// flash_attn.py:484-490@3b3ffc97), so the platform
			// keeps CacheConfig.DEFAULT_BLOCK_SIZE (_preferred_block_size_for_backends,
			// vllm/platforms/interface.py:729-788@3b3ffc97), for the head sizes attentionOf accepts.
			block = vllm.DefaultBlockSize()
			plan.assumptions = append(plan.assumptions, fmt.Sprintf("block_size = %d before the hybrid alignment: unstated, and every "+
				"non-MLA CUDA attention backend accepts a 16-token block and any multiple of it up to the head size, and prefers none other, so vLLM keeps "+
				"CacheConfig.DEFAULT_BLOCK_SIZE, %d at the pin (vllm/platforms/interface.py:728-794@3b3ffc97, vllm/config/cache.py:185), "+
				"and the alignment starts from it (:1159-1165); the block-size oracle does not run for a model with recurrent layers", block, block))
		}
	}
	if attn.kernelErr != nil {
		return refuse("%v", attn.kernelErr)
	}
	if attn.mla && block > 128 && block%128 != 0 {
		return refuse("block_size %d beside MLA attention: above 128 and not a multiple of it, the result depends on the least "+
			"common multiple of the MLA backends' smallest kernel blocks, which the install selects", block)
	}
	// A model that packs every layer's page into one block row sizes the row itself, from the
	// alignment lcm(backend_block_alignment, checkpoint_alignment) (interface.py:1190-1209@3b3ffc97):
	// the checkpoint alignment is the prefill checkpoint's with prefix caching on, else 1.
	var packed int64
	if attn.packed {
		checkpoint := int64(1)
		if mode == "align" && run.PrefillCheckpointAlignment > 0 {
			checkpoint = int64(run.PrefillCheckpointAlignment)
		}
		packed, err = packedBlockOf(g, e, env.tp, attn.page1Token, page, lcm64(int64(attn.kernelMin), checkpoint))
		if err != nil {
			return refuse("%v", err)
		}
	}
	hb, err := vllm.AlignHybridBlockSize(vllm.HybridBlockInput{
		Block: block, AttnPage1Token: attn.page1Token, MambaPage: page,
		KernelBlockMin: attn.kernelMin, BackendBlockLCM: int(lcm64(int64(attn.kernelMin), int64(max(attn.indexerAlign, 1)))), MLA: attn.mla,
		MambaCacheMode: mode, MambaBlockSize: mambaBlock, Packed: packed, CheckpointAlignment: checkpoint,
	})
	if err != nil {
		return refuse("%v", err)
	}
	plan.blockSize = hb.BlockSize
	plan.source = fmt.Sprintf("vLLM 3b3ffc97 aligns a hybrid model's block_size so the attention page (%d bytes a token) holds the "+
		"%d-byte Mamba page (Platform._align_hybrid_block_size, vllm/platforms/interface.py:987-1247@3b3ffc97)", attn.page1Token, page)
	run.BlockSize, run.PageSizePadded = hb.MambaBlockSize, int(hb.PageSizePadded)
	if grid {
		// FlashInfer's GDN prefill keeps every checkpoint offset on the prefix-cache grid:
		// lcm(prefix_match_unit, alignment), or with no prefix_match_unit the mamba_block_size, which the hybrid alignment made a multiple of the
		// checkpoint alignment (get_mamba_prefill_checkpoint_grid and get_kv_cache_checkpoint_alignment,
		// vllm/model_executor/layers/mamba/abstract.py:162-192@3b3ffc97).
		run.PrefillCheckpointAlignment = hb.MambaBlockSize
		if u := e.PrefixMatchUnit; u > 0 {
			run.PrefillCheckpointAlignment = int(lcm64(int64(u), int64(checkpoint)))
		}
	}
	// Every Mamba spec, the per-layer embedding's short convolutions too, takes the model-wide
	// alignment (MambaBase.get_kv_cache_config, abstract.py:103-112@3b3ffc97); a short convolution
	// exports 1 (qwen4_exp/nvidia/ple_layer.py:196-197@3b3ffc97), so the lcm is the main layer's.
	plan.run, plan.runs = run, runsOf(run, states)
	return plan, nil
}

// prefillCheckpointAlignment is the prefill checkpoint alignment a recurrent layer exports on CUDA
// with prefix caching on (get_cache_checkpoint_alignment), or 0 where it exports none, and whether
// the checkpoint offsets keep to the prefix-cache grid (requires_grid_checkpoint_alignment):
//
//   - Mamba2 and a short convolution: 1 (mamba_mixer2.py:1206-1211@3b3ffc97, mamba/short_conv.py:355-358@3b3ffc97).
//   - KDA: its prefill backend's, 16 for FlashKDA and FLA_CHUNK_SIZE 64 for Triton
//     (kda_checkpoint.py:22-33@3b3ffc97).
//   - Gated DeltaNet: 64 on either CUDA prefill backend, FlashInfer's
//     FLASHINFER_GDN_CHECKPOINT_ALIGNMENT or Triton/FLA's FLA_CHUNK_SIZE
//     (qwen_gdn_linear_attn.py:1010-1022@3b3ffc97; gdn_attn.py:46@3b3ffc97, flash_linear_attention/ops/utils.py:32@3b3ffc97, vLLM
//     29c6cfc457 for Triton), FlashInfer's on the grid. FlashInfer runs where head_k_dim and
//     head_v_dim are 128 on SM90, and on SM10x and SM12x with CUDA runtime 13
//     (_resolve_gdn_prefill_backend, qwen_gdn_linear_attn.py:455-485@3b3ffc97); the pin's image is
//     CUDA 13.2.1 (docker/Dockerfile:25@3b3ffc97), so the runtime is taken as 13.
func prefillCheckpointAlignment(n model.Node, kdaBackend string, capability int) (alignment int, grid bool) {
	switch n.RecurrentKind {
	case model.RecurrentMamba2, model.RecurrentShortConv:
		return 1, false
	case model.RecurrentKDA:
		if kdaBackend == "flashkda" {
			return 16, false
		}
		return 64, false
	case model.RecurrentGDN:
		flashinfer := n.StateSize == 128 && (capability == 9 || capability == 10 || capability == 12)
		return 64, flashinfer
	}
	return 0, false
}

// runsOf is the "mamba" run of each geometry: the plan's run with that geometry's own state bytes.
func runsOf(run KVLayerRun, states map[geometry]int64) map[geometry]KVLayerRun {
	out := make(map[geometry]KVLayerRun, len(states))
	for g, b := range states {
		r := run
		r.StateBytes = int(b)
		out[g] = r
	}
	return out
}

// modelDType is the width of the model's activations, which the conv state takes under
// mamba_cache_dtype auto (MambaStateDtypeCalculator._mamba_state_dtype,
// mamba/mamba_utils.py:101-113@3b3ffc97), and whether they are bfloat16. The graph states the weights'
// dtype, not the model's: a weight format narrower than 16 bits is a storage width and the model
// computes in bf16, as the kernel reads it; a 16- or 32-bit format is its own compute width.
func modelDType(g *model.Graph) (bytes int, bf16 bool) {
	w := g.Global.WeightDType
	switch w {
	case model.DTypeFP32:
		return 4, false
	case model.DTypeFP16:
		return 2, false
	}
	return 2, true
}

// dtypeBytes is the width of a stored state dtype the graph names.
func dtypeBytes(d model.DType) (int, bool) {
	switch d {
	case model.DTypeFP32:
		return 4, true
	case model.DTypeBF16, model.DTypeFP16:
		return 2, true
	}
	return 0, false
}

// stateDTypes is the bytes of the conv state and of the temporal (SSM) state, as the layer's
// state-dtype calculator resolves mamba_cache_dtype and mamba_ssm_cache_dtype.
//
// The conv state is mamba_cache_dtype, the model's dtype under auto. The temporal state is
// mamba_ssm_cache_dtype when stated. Under auto, KDA's is float32 (kda_state_dtype,
// mamba/mamba_utils.py:147-164@3b3ffc97); a Mamba-2 layer's (NemotronH) and a GDN layer's (Qwen3.5) is
// what the model's hook sets, the checkpoint's value (config.py:1411-1432, 1588-1601@3b3ffc97),
// which the graph states as the node's state_dtype, and a graph without it is refused by name.
func stateDTypes(n model.Node, e engineconfig.Engine, modelBytes int) (conv, ssm int, err error) {
	stated := map[string]int{"float32": 4, "float16": 2, "bfloat16": 2}
	switch c := e.MambaCacheDType; c {
	case "", "auto":
		conv = modelBytes
	default:
		b, ok := stated[c]
		if !ok {
			return 0, 0, fmt.Errorf("mamba_cache_dtype %q is not auto, float32, float16 or bfloat16 (vllm/config/cache.py:176@3b3ffc97)", c)
		}
		conv = b
	}
	if n.RecurrentKind == model.RecurrentShortConv {
		return conv, 0, nil // no temporal state
	}
	s := e.MambaSSMCacheDType
	if s == "" || s == "auto" {
		node, named := dtypeBytes(n.StateDType)
		switch {
		case n.RecurrentKind == model.RecurrentKDA:
			if n.StateDType != "" && n.StateDType != model.DTypeFP32 {
				return 0, 0, fmt.Errorf("the %s node states state_dtype %s, and KDA's recurrent state is float32 under "+
					"mamba_ssm_cache_dtype auto (vllm/model_executor/layers/mamba/mamba_utils.py:147-164@3b3ffc97)", n.RecurrentKind, n.StateDType)
			}
			return conv, 4, nil
		case !named:
			return 0, 0, fmt.Errorf("the %s node states no state_dtype (fp32, bf16 or fp16), which the model's hook reads from the "+
				"checkpoint to resolve mamba_ssm_cache_dtype auto (vllm/model_executor/models/config.py:1411-1432, 1588-1601@3b3ffc97)", n.RecurrentKind)
		}
		return conv, node, nil
	}
	b, ok := stated[s]
	if !ok {
		return 0, 0, fmt.Errorf("mamba_ssm_cache_dtype %q is not auto, float32, float16 or bfloat16 (vllm/config/cache.py:176@3b3ffc97)", s)
	}
	if n.RecurrentKind == model.RecurrentKDA && s != "float32" && s != "bfloat16" {
		return 0, 0, fmt.Errorf("mamba_ssm_cache_dtype %q: KDA recurrent state supports only auto, float32, and bfloat16 "+
			"(vllm/model_executor/layers/mamba/mamba_utils.py:156-164@3b3ffc97)", s)
	}
	return conv, b, nil
}

// stateElems is the elements of the conv state and of the temporal state one rank holds for one
// layer, from the shape calculators (mamba/mamba_utils.py:183-337@3b3ffc97), in the "SD" layout whose
// element count the layout does not change. numSpec widens the conv state's window. The ReplaySSM
// rings and trackers (append_replayssm_ring, mamba/mamba_utils.py:82-98,213-254@3b3ffc97, and the rings
// gated_delta_net_state_shape adds at :302-311) are appended only under use_replayssm, false by
// default (vllm/config/cache.py:330@3b3ffc97) and refused where the engine block is read, so a
// page holds the conv and temporal states alone.
func stateElems(n model.Node, tp, numSpec int) (conv, ssm int64, err error) {
	tp = max(tp, 1)
	if n.RecurrentKind == model.RecurrentShortConv {
		// short_conv_state_shape at tensor-parallel width 1 (the state is replicated), with the
		// dilated window (conv_kernel - 1) x dilation plus the speculative rows
		// (qwen4_exp/nvidia/model.py:913-932@3b3ffc97; mamba/mamba_utils.py:256-266@3b3ffc97).
		if n.IntermediateSize <= 0 || n.ConvKernel <= 0 {
			return 0, 0, fmt.Errorf("the short_conv node states no intermediate_size or conv_kernel")
		}
		window := (n.ConvKernel-1)*max(n.ConvDilation, 1) + numSpec
		return int64(n.IntermediateSize) * int64(window), 0, nil
	}
	div := func(what string, v int) (int64, error) {
		if v <= 0 || v%tp != 0 {
			return 0, fmt.Errorf("%s %d is not divisible by tensor_parallel_size %d", what, v, tp)
		}
		return int64(v / tp), nil
	}
	need := func(field string, v int) error {
		if v <= 0 {
			return fmt.Errorf("the %s node states no %s", n.RecurrentKind, field)
		}
		return nil
	}
	for _, f := range []struct {
		name string
		v    int
	}{{"n_heads", n.NumHeads}, {"state_size", n.StateSize}, {"conv_kernel", n.ConvKernel}} {
		if err := need(f.name, f.v); err != nil {
			return 0, 0, err
		}
	}
	width := int64(n.ConvKernel - 1 + numSpec)
	switch n.RecurrentKind {
	case model.RecurrentMamba2:
		if err := errors.Join(need("n_groups", n.NumGroups), need("intermediate_size", n.IntermediateSize)); err != nil {
			return 0, 0, err
		}
		if n.IntermediateSize%n.NumHeads != 0 {
			return 0, 0, fmt.Errorf("the mamba2 node's intermediate_size %d is not divisible by n_heads %d, so its head dimension "+
				"is not whole", n.IntermediateSize, n.NumHeads)
		}
		headDim := n.IntermediateSize / n.NumHeads
		groups := n.NumGroups + extraGroupsForHeadShards(n.NumGroups, tp)
		cdim, err := div("the conv state's width", n.IntermediateSize+2*groups*n.StateSize)
		if err != nil {
			return 0, 0, err
		}
		heads, err := div("n_heads", n.NumHeads)
		if err != nil {
			return 0, 0, err
		}
		return cdim * width, heads * int64(headDim) * int64(n.StateSize), nil
	case model.RecurrentKDA:
		// num_k_heads = num_heads and head_k_dim = head_dim = state_size (kda_state_shape,
		// mamba/mamba_utils.py:314-337@3b3ffc97), so the conv state spans q, k and v.
		cdim, err := div("the conv state's width", 3*n.NumHeads*n.StateSize)
		if err != nil {
			return 0, 0, err
		}
		heads, err := div("n_heads", n.NumHeads)
		if err != nil {
			return 0, 0, err
		}
		return cdim * width, heads * int64(n.StateSize) * int64(n.StateSize), nil
	case model.RecurrentGDN:
		// The conv state spans q, k and v: intermediate_size is its whole width, 2 x
		// num_k_heads x head_k_dim + num_v_heads x head_v_dim, and the temporal state is
		// (num_v_heads, head_v_dim, head_k_dim) with n_heads the value heads and state_size both
		// head dimensions (gated_delta_net_state_shape, mamba/mamba_utils.py:280-303@3b3ffc97).
		if err := need("intermediate_size", n.IntermediateSize); err != nil {
			return 0, 0, err
		}
		cdim, err := div("the conv state's width", n.IntermediateSize)
		if err != nil {
			return 0, 0, err
		}
		heads, err := div("n_heads", n.NumHeads)
		if err != nil {
			return 0, 0, err
		}
		return cdim * width, heads * int64(n.StateSize) * int64(n.StateSize), nil
	}
	return 0, 0, fmt.Errorf("recurrent kind %q is not mapped", n.RecurrentKind)
}

// extraGroupsForHeadShards is MambaStateShapeCalculator.extra_groups_for_head_shards
// (mamba/mamba_utils.py:269-278@3b3ffc97): the groups added so every head's group is sharded with it.
func extraGroupsForHeadShards(groups, tp int) int {
	if groups%tp == 0 {
		return 0
	}
	return tp - groups
}

// kdaPrefillBackend is resolve_kda_prefill_backend for the default additional_config (backend
// "auto": the engine block cannot state kda_prefill_backend), vllm/models/kimi_k3/nvidia/kda.py:
// 492-531@3b3ffc97. "auto" takes FlashKDA where the chip is compute capability 9, 10 or 12, the
// head is 128 wide, the model computes in bfloat16, the recurrent state is bfloat16 or float32 and
// the gate is bounded (is_flashkda_supported, :359-375), and otherwise triton. FlashInfer is chosen
// only when named. The gate bound is the graph's missing fact (kdaGateLowerBoundAssumption).
func kdaPrefillBackend(capability int, modelBF16 bool, headDim, ssmBytes int) string {
	switch capability {
	case 9, 10, 12:
		if headDim == 128 && modelBF16 && (ssmBytes == 2 || ssmBytes == 4) {
			return "flashkda"
		}
	}
	return "triton"
}

// attentionFacts is what the hybrid alignment reads of the model's attention layers.
type attentionFacts struct {
	present bool
	mla     bool
	// packed is a packed DSA model: its layers' pages share one block row, which the model sizes.
	packed bool
	// kernelErr is why the attention backend's smallest kernel block is not known.
	kernelErr error
	// page1Token is the page of one token on a rank in bytes; kernelMin the smallest kernel block
	// of the attention backends, 16 for every non-MLA CUDA backend at a head size up to 256
	// (FlashAttention flash_attn.py:472-480, FlashInfer flashinfer.py:678-700 and Triton
	// triton_attn.py:345-346@3b3ffc97).
	page1Token int64
	kernelMin  int
	// indexerAlign is the least common multiple of the smallest kernel blocks of the attention
	// backends that hold no page of the model's attention, 1 when there are none: a QSA
	// indexer's (qsaIndexerBlockAlignment). It joins the backend LCM.
	indexerAlign int
}

// attentionOf reads the model-level attention geometry _align_hybrid_block_size uses
// (model_config.get_num_kv_heads, get_head_size, use_mla, interface.py:1016-1139@3b3ffc97) from
// the target's and its drafter's attention nodes, and refuses a model whose attention it cannot
// reduce to one.
func attentionOf(g *model.Graph, e engineconfig.Engine, tp int) (attentionFacts, error) {
	out := attentionFacts{indexerAlign: 1}
	var shape [3]int
	var err error
	packedKinds := packedDSAKinds(g)
	numSpec := 0
	if e.Speculative != nil {
		numSpec = e.Speculative.NumSpecTokens
	}
	visit := func(id string, n model.Node) {
		if n.Op != model.OpAttention || err != nil {
			return
		}
		// A packed DSA layer's indexer scorer keeps caches of its own that size no page of the
		// model's attention (packedDSALayerRuns).
		if packedKinds[id] && !n.ReadsEngineKV() && n.AttentionKind == model.AttentionGQA && n.CompressRatio < 2 {
			return
		}
		// A sparse-GQA layer's indexer scorer keeps caches of its own that size no page of the
		// model's attention (qwen4ExpAttentionRuns); its main node is an AttentionSpec of
		// K and V like a grouped-query layer's (qwen4_exp/nvidia/qsa.py:980-995@3b3ffc97).
		qsa := n.AttentionKind == sparseGQA
		if qsa && !n.ReadsEngineKV() {
			if n.CompressRatio > 0 {
				out.indexerAlign = int(lcm64(int64(out.indexerAlign), int64(qsaIndexerBlockAlignment(n.CompressRatio, numSpec))))
			}
			return
		}
		// GLM-5.3-Flash's sparse-MLA layer is an MLAAttentionSpec of its main latent
		// (glm5NextLayerRuns); its indexer's scorer keeps caches of its own that size no page of the
		// model's attention.
		sparseMLA := n.AttentionKind == model.AttentionSparseMLA && (isGlm5Next(g) || packedKinds[id])
		if sparseMLA && !n.ReadsEngineKV() {
			return
		}
		mla := n.AttentionKind == model.AttentionMLA || sparseMLA
		kv, head := max(n.NumKVHeads/max(tp, 1), 1), n.HeadDim
		if mla {
			kv = 1
		}
		geo := [3]int{kv, head, 0}
		if mla {
			geo[2] = 1
		}
		switch {
		case n.AttentionKind != model.AttentionMLA && n.AttentionKind != model.AttentionGQA && n.AttentionKind != model.AttentionSWA && !qsa && !sparseMLA:
			err = fmt.Errorf("layer kind %s: %s attention beside recurrent layers is not mapped", id, n.AttentionKind)
		case len(n.Caches) > 0 && !qsa && !sparseMLA:
			err = fmt.Errorf("layer kind %s: an attention node stating caches beside recurrent layers is not mapped", id)
		case head <= 0 || n.NumKVHeads <= 0:
			err = fmt.Errorf("layer kind %s: the attention node states no n_kv or d_h", id)
		case !mla && !qsa && head > 256 && out.kernelErr == nil:
			// Only FlashAttention 4 serves a head above 256 (FlashAttentionBackend.supports_head_size,
			// flash_attn.py:536-546@3b3ffc97), whether the install has it is not stated, and on SM90 with
			// an fp8 KV cache its kernel block at head size 512 is 64, not 16 (:426-453). Up to 256 every
			// backend's smallest kernel block is 16 and no FlashAttention version changes it.
			out.kernelErr = fmt.Errorf("layer kind %s: an attention head size %d beside recurrent layers: only FlashAttention 4 serves "+
				"a head above 256, and its kernel block at fp8 KV on SM90 is 64 where it is 16 otherwise, which the install and the "+
				"chip decide and the graph does not state", id, head)
		case out.present && geo != shape:
			err = fmt.Errorf("layer kind %s: attention layers of different geometry beside recurrent layers: vLLM aligns the "+
				"block size from one model-level page (model_config.get_head_size)", id)
		}
		out.present, out.mla, shape = true, mla, geo
		out.packed = out.packed || packedKinds[id] && sparseMLA
	}
	stackNodes(g, g.Stack, visit)
	if sp := g.Speculator; sp != nil && e.Speculative != nil && e.Speculative.NumSpecTokens > 0 {
		stackNodes(g, sp.Stack, visit)
	}
	if err != nil || !out.present {
		return out, err
	}
	elem, err := attentionElemBytes(e.CacheDType, g)
	if err != nil {
		return out, err
	}
	kv, head := int64(shape[0]), int64(shape[1])
	// AttentionSpec: K and V, MLAAttentionSpec: the latent alone
	// (vllm/v1/kv_cache_interface.py:589-649, 652-667@3b3ffc97).
	out.page1Token = kv * head * elem * 2
	out.kernelMin = 16
	if out.mla {
		out.page1Token = head * elem
		out.kernelMin = 64
	}
	return out, nil
}

// attentionElemBytes is the width of one element of the attention KV cache at cache_dtype: the
// model's dtype under auto, 2 for float16 and bfloat16, 1 for the fp8 formats. A packed format
// (nvfp4, the ds_mla layouts, turboquant, the per-token-head formats) has a page this alignment
// does not size, so it is refused.
func attentionElemBytes(cacheDType string, g *model.Graph) (int64, error) {
	switch cacheDType {
	case "", "auto":
		b, _ := modelDType(g)
		return int64(b), nil
	case "float16", "bfloat16":
		return 2, nil
	case "fp8", "fp8_e4m3", "fp8_e5m2":
		return 1, nil
	}
	return 0, fmt.Errorf("cache_dtype %q beside recurrent layers: its attention page is not sized by the hybrid block alignment", cacheDType)
}

// mambaRun is the "mamba" run a recurrent node in a layer kind is, or the reason it is not mapped.
func (p *mambaPlan) mambaRun(kind string, n model.Node) (KVLayerRun, error) {
	if p == nil {
		return KVLayerRun{}, fmt.Errorf("layer kind %s: recurrent state is not mapped to a KV cache spec: no recurrent plan "+
			"was resolved for this engine", kind)
	}
	if r, ok := p.runs[recurrentGeometry(n)]; ok {
		return r, nil
	}
	return KVLayerRun{}, fmt.Errorf("layer kind %s: a %s state of another geometry than the model's recurrent layers", kind, n.RecurrentKind)
}
