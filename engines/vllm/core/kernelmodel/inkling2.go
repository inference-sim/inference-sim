// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/models/inkling2/nvidia/attention.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).

package kernelmodel

import (
	"fmt"
	"math/bits"
	"slices"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	latencykernel "github.com/inference-sim/inference-sim/substrate/kernel"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
)

// archInkling2 is the architecture of Inkling 2 Small.
const archInkling2 = "Inkling2ForConditionalGeneration"

// isInkling2 is whether g is Inkling 2.
func isInkling2(g *model.Graph) bool {
	return g != nil && g.Global.Architecture == archInkling2
}

// withInkling2ExpertParallel is in with the priced pool's enable_expert_parallel on for Inkling 2.
// Its routed experts are always expert-parallel across the tensor-parallel group, whatever the flag
// says: Inkling2Experts takes ep_size and ep_rank from the tensor-parallel group and holds
// num_experts / ep_size whole experts (vllm/models/inkling2/nvidia/moe.py:98-101@3b3ffc97), and the
// recipe's TP4 is TP4 attention with EP4 experts. Left to the flag, a pool that omits it would be
// priced as every expert sliced over the ranks and padded for the Hopper repack. The expert group
// is the tensor-parallel group only, so a pool with data or prefill-context parallelism, where the
// flag would widen it to the product, is left as stated.
func withInkling2ExpertParallel(in latencykernel.Inputs) latencykernel.Inputs {
	if !isInkling2(in.Model) || in.Deployment == nil || in.PoolIndex >= len(in.Deployment.Pools) {
		return in
	}
	pl := in.Deployment.Pools[in.PoolIndex].Parallel
	if pl.EnableExpertParallel || pl.TP < 2 || pl.DP > 1 || pl.PCP > 1 {
		return in
	}
	dep := *in.Deployment
	dep.Pools = slices.Clone(dep.Pools)
	dep.Pools[in.PoolIndex].Parallel.EnableExpertParallel = true
	in.Deployment = &dep
	return in
}

// inkling2KVLayers is the KV cache specs Inkling 2 registers, in model order. Each decoder layer
// registers two caches, the conv state first (Inkling2DecoderLayer builds InklingConvState before
// Inkling2Attention, vllm/models/inkling2/nvidia/model.py:182-200@3b3ffc97):
//
//   - the conv state, one sliding-window AttentionSpec of window and block size sconv_kernel_size,
//     holding the layer's four short-convolution streams (K, V, attention output, MLP output)
//     packed head-major, num_kv_heads/TP heads of one padded width a head
//     (InklingConvState, vllm/models/inkling/nvidia/sconv_swa_attn.py:122-209): the width is the
//     next power of two over 2 x head_dim + 2 x hidden_size / (local KV heads), because Inkling 2
//     keeps the attention- and MLP-output streams replicated (replicate_hidden=True) so each rank
//     spreads the full hidden width over its local heads. The spec has no value half
//     (head_size_v=0). Its page is far above the attention pages; unify_kv_cache_spec_page_size
//     scales the attention blocks up to it, which kv.GroupLayers does;
//   - the attention cache: a SlidingWindowSpec of sliding_window_size on a local layer, full
//     attention on the others (Inkling2Attention.get_kv_cache_config, attention.py:318-324 and
//     _kv_cache_layer_config, :112-130@3b3ffc97), in the cache dtype, which the layer accepts by
//     the chip (inkling2CacheDType).
//
// A DSpark drafter's layers register after the target's: each is a plain Attention of the
// target's cache config (Inkling2DraftSelfAttention, dspark.py:118-181), a sliding window on a
// local layer and full attention on the other.
func inkling2KVLayers(g *model.Graph, pool deployment.Pool, engine engineconfig.Engine, ds deepseekServing) ([]KVLayerRun, error) {
	elem, err := inkling2CacheDType(ds.cacheDType, ds.family, engine.Speculative != nil && engine.Speculative.NumSpecTokens > 0)
	if err != nil {
		return nil, err
	}
	if sp := engine.Speculative; sp != nil && sp.NumSpecTokens > 0 {
		switch sp.KVCacheDType {
		case "", "auto", "bfloat16":
		default:
			return nil, fmt.Errorf("speculative kv_cache_dtype %q: the draft's cache is the model dtype's, and this mapping "+
				"sizes it bf16 only", sp.KVCacheDType)
		}
	}
	tp := max(pool.Parallel.TP, 1)
	kinds := map[string]model.LayerKind{}
	for _, k := range g.LayerKinds {
		kinds[k.ID] = k
	}
	var runs []KVLayerRun
	add := func(r KVLayerRun) {
		if l := len(runs) - 1; l >= 0 && sameRun(runs[l], r) {
			runs[l].Count++
			return
		}
		runs = append(runs, r)
	}
	attention := func(id string, n model.Node, draft bool) (KVLayerRun, error) {
		if n.AttentionKind != model.AttentionSWA && n.AttentionKind != model.AttentionGQA || len(n.Caches) > 0 {
			return KVLayerRun{}, fmt.Errorf("layer kind %s: only a grouped-query attention layer, windowed or full, without stated caches is mapped", id)
		}
		if n.NumKVHeads%tp != 0 || tp > n.NumKVHeads {
			return KVLayerRun{}, fmt.Errorf("layer kind %s: %d KV heads over tensor_parallel_size %d: Inkling 2 asserts tp_size <= num_kv_heads "+
				"and whole heads per rank (attention.py:204, sconv_swa_attn.py:144@3b3ffc97)", id, n.NumKVHeads, tp)
		}
		r := KVLayerRun{Count: 1, Spec: "full", NumKVHeads: n.NumKVHeads / tp, HeadSize: n.HeadDim, ElemBytes: elem, Draft: draft}
		if n.AttentionKind == model.AttentionSWA {
			r.Spec, r.SlidingWindow = "sliding_window", n.Window
		}
		return r, nil
	}
	for _, id := range g.Stack.Expand() {
		var attn *model.Node
		kernel := 0
		for _, n := range kinds[id].Nodes {
			switch n.Op {
			case model.OpAttention:
				if attn != nil {
					return nil, fmt.Errorf("layer kind %s: two attention nodes in a layer are not mapped", id)
				}
				c := n
				attn = &c
			case model.OpRecurrentUpdate:
				if n.RecurrentKind != model.RecurrentShortConv || n.ConvKernel <= 0 || kernel != 0 && n.ConvKernel != kernel {
					return nil, fmt.Errorf("layer kind %s: a recurrent node that is not a short convolution of the layer's one kernel size is not mapped", id)
				}
				kernel = n.ConvKernel
			}
		}
		if attn == nil || kernel == 0 {
			return nil, fmt.Errorf("layer kind %s: an Inkling 2 layer has an attention node and short convolutions", id)
		}
		ar, err := attention(id, *attn, false)
		if err != nil {
			return nil, err
		}
		local := ar.NumKVHeads
		perHead := g.Global.HiddenSize / local
		width := 1 << bits.Len(uint(2*attn.HeadDim+2*perHead-1))
		add(KVLayerRun{Count: 1, Spec: "sliding_window", SlidingWindow: kernel, BlockSize: kernel, NumKVHeads: local,
			HeadSize: width, StateBytes: width * 2, ElemBytes: 2})
		add(ar)
	}
	if sp := engine.Speculative; sp != nil && sp.NumSpecTokens > 0 && g.Speculator != nil {
		for _, id := range g.Speculator.Stack.Expand() {
			for _, n := range kinds[id].Nodes {
				if n.Op == model.OpRecurrentUpdate {
					return nil, fmt.Errorf("drafter layer kind %s holds a recurrent layer, whose state is not mapped", id)
				}
				if n.Op != model.OpAttention {
					continue
				}
				r, err := attention(id, n, true)
				if err != nil {
					return nil, err
				}
				add(r)
			}
		}
	}
	return runs, nil
}

// inkling2CacheDType is the element size of Inkling 2's attention cache under a cache dtype on a
// chip of a compute-capability major family, or vLLM's refusal. Inkling2Attention accepts auto and
// bfloat16 everywhere, adds float16, fp8 and fp8_e4m3 on the SM12x family and fp8 and fp8_e4m3
// below SM90, and refuses float16 beside speculative decoding
// (vllm/models/inkling2/nvidia/attention.py:293-303@3b3ffc97; the SM12x list, the float16 refusal
// and the cache-dtype spec came in vLLM commit ab18334a4f, the SM8x list in 43b5a7585b). The cache
// is then kv_cache_dtype_str_to_dtype of that dtype (:112-130): one byte under fp8, two otherwise. An unknown family (0) keeps auto and bfloat16
// alone, since which list vLLM builds is not known.
func inkling2CacheDType(dtype string, family int, speculative bool) (int, error) {
	supported := []string{"auto", "bfloat16"}
	switch {
	case family == 12:
		supported = append(supported, "float16", "fp8", "fp8_e4m3")
	case family > 0 && family < 9:
		supported = append(supported, "fp8", "fp8_e4m3")
	}
	if dtype == "" {
		dtype = "auto"
	}
	if !slices.Contains(supported, dtype) {
		return 0, fmt.Errorf("cache dtype %q on compute capability %d.x: Inkling2 KV cache dtype must be one of %q "+
			"(vllm/models/inkling2/nvidia/attention.py:293-300@3b3ffc97)", dtype, family, supported)
	}
	if dtype == "float16" && speculative {
		return 0, fmt.Errorf("cache dtype float16: Inkling2 FP16 KV requires speculative decoding disabled " +
			"(vllm/models/inkling2/nvidia/attention.py:302-303@3b3ffc97)")
	}
	if dtype == "fp8" || dtype == "fp8_e4m3" {
		return 1, nil
	}
	return 2, nil
}
