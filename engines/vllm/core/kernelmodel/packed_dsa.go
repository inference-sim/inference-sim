// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/models/kimi_k3/common/dsa_cache.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// The layer's caches are those KimiK3DSAAttention registers (vllm/models/kimi_k3/nvidia/dsa.py at the same commit).

package kernelmodel

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
)

// packedDSAScorer is the indexer scorer beside a sparse-MLA main node in layer kind lk, for a
// layer whose indexer keeps one key a token and no compressed pool: a non-engine-KV grouped-query
// attention node (the lightning indexer's block_index_scores), where GLM-5.3's scorer is itself a
// sparse-MLA node with a compression ratio (glm5NextLayerRuns). Nil when the layer kind has none.
func packedDSAScorer(lk model.LayerKind, main model.Node) *model.Node {
	if main.AttentionKind != model.AttentionSparseMLA || !main.ReadsEngineKV() {
		return nil
	}
	var scorer *model.Node
	for i := range lk.Nodes {
		c := lk.Nodes[i]
		if c.Op == model.OpAttention && !c.ReadsEngineKV() && c.AttentionKind == model.AttentionGQA && c.CompressRatio < 2 && c.HeadDim > 0 {
			if scorer != nil {
				return nil // two scorers: not this layer
			}
			scorer = &lk.Nodes[i]
		}
	}
	return scorer
}

// hasPackedDSA reports whether any layer kind of the model's stack is a packed DSA layer.
func hasPackedDSA(g *model.Graph) bool {
	kinds := map[string]model.LayerKind{}
	for _, k := range g.LayerKinds {
		kinds[k.ID] = k
	}
	found := false
	for _, id := range g.Stack.Expand() {
		for _, n := range kinds[id].Nodes {
			found = found || packedDSAScorer(kinds[id], n) != nil
		}
	}
	return found
}

// packedDSALayerRuns is the KV cache specs a packed DSA layer registers, in construction order: the
// indexer's key cache (KimiK3IndexerCache, a SelfAddressedMLASpec of one 132-byte key a token, 68 for
// MXFP4) and the main latent (MLAAttentionSpec at the cache dtype). Both are block-outermost only
// (KimiK3IndexerBackend.supported_kv_cache_layouts), which packs the model's layers of unequal pages
// into one block row.
func packedDSALayerRuns(g *model.Graph, id string, scorer, main model.Node, e engineconfig.Engine, draft bool) ([]KVLayerRun, error) {
	if main.HeadDim <= 0 {
		return nil, fmt.Errorf("layer kind %s: the sparse_mla main node states no d_h", id)
	}
	fp4, err := packedIndexerFP4(e)
	if err != nil {
		return nil, fmt.Errorf("layer kind %s: %w", id, err)
	}
	elem, err := attentionElemBytes(e.CacheDType, g)
	if err != nil {
		return nil, fmt.Errorf("layer kind %s: %w", id, err)
	}
	runs := []KVLayerRun{
		{Count: 1, Spec: "mla", NumKVHeads: 1, HeadSize: int(vllm.IndexerCacheEntryBytes(scorer.HeadDim, fp4)),
			BlockSize: e.BlockSize, TokensPerState: 1, ElemBytes: 1, BlockOutermost: true},
		{Count: 1, Spec: "mla", NumKVHeads: 1, HeadSize: main.HeadDim, BlockSize: e.BlockSize, TokensPerState: 1,
			ElemBytes: int(elem), BlockOutermost: true},
	}
	for i := range runs {
		runs[i].Draft = draft
	}
	return runs, nil
}

// packedIndexerFP4 is whether the indexer keeps MXFP4 keys: only on an explicit indexer_kv_dtype of
// mxfp4 (kimi_k3_indexer_uses_fp4), which needs SM10x, a fused key insert and no prefill context
// parallelism, none of which the graph states, so it is refused by name rather than sized.
func packedIndexerFP4(e engineconfig.Engine) (bool, error) {
	switch e.IndexerKVDType {
	case "", "auto", "fp8", "fp8_e4m3":
		return false, nil
	}
	return false, fmt.Errorf("indexer_kv_dtype %q: the packed DSA indexer keeps FP8 keys (132 bytes a token); MXFP4 keys (68) need "+
		"SM10x, the fused key insert and no prefill context parallelism, which the graph does not state", e.IndexerKVDType)
}

// packedDSAKinds are the ids of the layer kinds that hold a packed DSA layer.
func packedDSAKinds(g *model.Graph) map[string]bool {
	out := map[string]bool{}
	for _, k := range g.LayerKinds {
		for _, n := range k.Nodes {
			if packedDSAScorer(k, n) != nil {
				out[k.ID] = true
			}
		}
	}
	return out
}

// packedBlockOf is the block size the model class answers with for a packed DSA model
// (get_packed_hybrid_block_size -> packed_dsa_block_size), or zero for a model that is not one.
// stateBytes is the Mamba page, mlaPage1Token the main latent's page of one token, alignment
// lcm(backend_block_alignment, checkpoint_alignment).
func packedBlockOf(g *model.Graph, e engineconfig.Engine, tp int, mlaPage1Token, stateBytes, alignment int64) (int64, error) {
	kinds := map[string]model.LayerKind{}
	for _, k := range g.LayerKinds {
		kinds[k.ID] = k
	}
	var numDSA, numKDA, indexHead int
	for _, id := range g.Stack.Expand() {
		for _, n := range kinds[id].Nodes {
			if s := packedDSAScorer(kinds[id], n); s != nil {
				numDSA++
				indexHead = s.HeadDim
			}
			if n.Op == model.OpRecurrentUpdate && n.RecurrentKind == model.RecurrentKDA {
				numKDA++
			}
		}
	}
	if numDSA == 0 {
		return 0, nil
	}
	if numKDA == 0 {
		return 0, fmt.Errorf("a packed DSA model with no KDA layer: packed_dsa_block_size sizes the row from the KDA states")
	}
	fp4, err := packedIndexerFP4(e)
	if err != nil {
		return 0, err
	}
	var draft int64
	if sp := g.Speculator; sp != nil && e.Speculative != nil && e.Speculative.NumSpecTokens > 0 {
		draftBytes, err := denseMLADraftBytes(g, sp, e)
		if err != nil {
			return 0, err
		}
		draft = draftBytes
	}
	return vllm.PackedDSABlockSize(vllm.PackedDSAInput{NumDSA: numDSA, NumKDA: numKDA, IndexHeadDim: indexHead, IndexFP4: fp4,
		MLABytesPerToken: mlaPage1Token, StateBytes: stateBytes, Alignment: alignment, DraftBytesPerToken: draft, TP: tp})
}

// denseMLADraftBytes is dense_mla_draft_bytes_per_token: a dense MLA drafter's pages of one token,
// which share the DSA row (its full-attention MLA specs group with the target's). A drafter whose
// attention is not MLA adds none to the row, and its own pages are then grouped beside the packed
// ones, which is not mapped.
func denseMLADraftBytes(g *model.Graph, sp *model.Speculator, e engineconfig.Engine) (int64, error) {
	elem, err := attentionElemBytes(e.CacheDType, g)
	if err != nil {
		return 0, err
	}
	kinds := map[string]model.LayerKind{}
	for _, k := range g.LayerKinds {
		kinds[k.ID] = k
	}
	var total int64
	for _, id := range sp.Stack.Expand() {
		for _, n := range kinds[id].Nodes {
			if n.Op != model.OpAttention || !n.ReadsEngineKV() {
				continue
			}
			if n.AttentionKind != model.AttentionMLA {
				return 0, fmt.Errorf("drafter layer kind %s: a %s attention drafter beside packed DSA layers is not mapped "+
					"(only a dense MLA drafter shares the row)", id, n.AttentionKind)
			}
			total += int64(n.HeadDim) * elem
		}
	}
	return total, nil
}

func lcm64(a, b int64) int64 {
	g, h := a, b
	for h != 0 {
		g, h = h, g%h
	}
	return a / g * b
}
