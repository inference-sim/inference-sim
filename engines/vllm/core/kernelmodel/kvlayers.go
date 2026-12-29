// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/model_executor/models/gpt_oss.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// The KV cache spec each attention layer builds: gpt_oss.py:180, 188@3b3ffc97 (per_layer_sliding_window),
// vllm/models/minimax_m3/nvidia/model.py:1045-1055@3b3ffc97 (MiniMaxM3SparseAttention.get_kv_cache_config)
// and vllm/models/minimax_m3/common/indexer.py:170-179@3b3ffc97 (the indexer's), whose dtype is
// minimax_m3/common/indexer.py:135-148@3b3ffc97 and minimax_m3/nvidia/model.py:959-963@3b3ffc97;
// DeepSeek V4's and V4.1's caches as their modules register them:
// vllm/models/deepseek_v4/attention.py:296-378, 822-888@3b3ffc97,
// vllm/models/deepseek_v4/compressor.py:187-246@3b3ffc97,
// vllm/models/deepseek_v41/attention.py:426-605, 654-690, 1295-1326, 1338-1410@3b3ffc97,
// vllm/models/deepseek_v41/compressor.py:237-270@3b3ffc97 and
// vllm/v1/attention/backends/mla/sparse_swa.py:76-153@3b3ffc97; a recurrent layer's MambaSpec is
// mamba_state.go's.

package kernelmodel

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/pack"
)

// KVLayerRun is a run of consecutive attention layers of one KV cache spec, in core/vllm's
// kv_layers terms: Spec is "full", "sliding_window" or "indexer", or one of DeepSeek V4's "mla",
// "sliding_window_mla" and "circular_buffer", and NumKVHeads is per tensor-parallel rank. A
// DeepSeek V4 spec also states its own block size, the tokens a state covers, a packed state's
// bytes, the dtype's bytes, its page alignment, its block stride alignment and its window's
// bounded replay.
type KVLayerRun struct {
	Count           int
	Spec            string
	SlidingWindow   int
	NumKVHeads      int
	HeadSize        int
	BlockSize       int
	TokensPerState  int
	StateBytes      int
	ElemBytes       int
	Alignment       int
	StrideAlignment int
	BoundedReplay   bool
	// BlockOutermost marks a run whose backend supports block-outermost layouts only (kv.Layer).
	BlockOutermost bool
	// Draft marks a run of the drafter's layers: vLLM marks every attention layer the drafter
	// registers is_draft_layer (vllm/v1/worker/gpu/spec_decode/speculator.py:300-319@3b3ffc97),
	// and its layer config is_draft (vllm/v1/worker/gpu/attn_utils.py:152-153@3b3ffc97), which tags
	// the groups that hold it as the drafter's (core/vllm KVLayerRun.Draft).
	Draft bool
	// A "mamba" run is MambaSpec (core/vllm KVLayerRun): StateBytes per rank, BlockSize the
	// mamba_block_size, and the rest of the spec.
	PageSizePadded             int
	MambaCacheMode             string
	NumSpeculativeBlocks       int
	NumPrefillCheckpointBlocks int
	PrefillCheckpointAlignment int
}

// KVLayers is the pool's attention layers by the KV cache spec the pinned vLLM builds for each, in
// model order:
//
//   - a sliding-window attention node is SlidingWindowSpec (gpt-oss's even layers,
//     gpt_oss.py:180@3b3ffc97), except in a layer whose indexer selects positions from the whole
//     context: that layer keeps full-attention KV, and the window bounds only what its sparse
//     kernel reads (MiniMax-M3's sparse layers, minimax_m3/nvidia/model.py:1045-1055@3b3ffc97);
//   - a grouped-query node owning an index cache is the indexer's key-only spec, one head
//     (minimax_m3/common/indexer.py:170-179@3b3ffc97);
//   - Hy4-flash's DSA layers register the IndexPool keys before their latent (hy4IndexPoolRun);
//   - any other attention node is full attention;
//   - a recurrent node (Mamba-2, KDA, GDN) is MambaSpec, a "mamba" run (planMamba), beside the
//     attention layers' runs in model order.
//
// DeepSeek V4 and V4.1 are mapped by deepseekKVLayers, every cache they register in order.
//
// It is nil when every layer is full attention, which is one group. What it does not map is an
// error naming it: a recurrent layer whose state the graph or the engine block does not state,
// window and state caches other than a grouped-query or sliding-window node's own (a stated entry
// that is not the symmetric one is mapped, statedHeadBytes), another kind's indexer, shared KV
// beside these, and a drafter's layers beside them.
func (m *Model) KVLayers() ([]KVLayerRun, error) {
	runner, _ := m.ModelRunner()
	return kvLayersOf(m.graph, m.k.Deployment(), m.engine, m.serving(runner))
}

// serving is what the layers' caches turn on beside the graph and the pool.
func (m *Model) serving(runner string) deepseekServing {
	return deepseekServing{runner: runner, family: m.id.capabilityMajor, cacheDType: m.cacheDType,
		indexer: m.indexerRules, paging: m.pagingRules, mamba: m.resolved.mamba, mambaErr: m.resolved.mambaErr}
}

// PipelineStages is the pool's pipeline_parallel_size, at least one.
func (m *Model) PipelineStages() int { return max(m.k.Deployment().Parallel.PP, 1) }

// KVLayersOfStage is KVLayers for one pipeline stage's rank: only the layers vLLM places on
// stage pp of the pool's pipeline_parallel_size (get_pp_indices,
// vllm/distributed/utils.py:211-265@3b3ffc97), and on the last stage the drafter's, which
// registers after the target's (dspark.py, start_layer_id = num_hidden_layers,
// vllm/models/muse_spark/nvidia/dspark.py:470-478@3b3ffc97). Each worker sizes its pool from its own
// layers and free memory, and the engine keeps the smallest (get_kv_cache_configs,
// vllm/v1/core/kv_cache_planning.py:1355-1499, 1468-1482@3b3ffc97). At pp 1 it is KVLayers.
func (m *Model) KVLayersOfStage(stage int) ([]KVLayerRun, error) {
	pool := m.k.Deployment()
	pp := max(pool.Parallel.PP, 1)
	if pp == 1 {
		return m.KVLayers()
	}
	if stage < 0 || stage >= pp {
		return nil, fmt.Errorf("pipeline stage %d of %d", stage, pp)
	}
	g := *m.graph
	seq := g.Stack.Expand()
	if len(seq) < pp {
		return nil, fmt.Errorf("%d layers over %d pipeline stages", len(seq), pp)
	}
	lo, hi := ppIndices(len(seq), pp, stage)
	g.Stack = model.Stack{Pattern: seq[lo:hi], Repeat: 1}
	runner, _ := m.ModelRunner()
	e := m.engine
	// The drafter runs on the last stage only: earlier stages register none of its layers,
	// which kvLayersOf reads from the engine's draft length.
	if stage != pp-1 && e.Speculative != nil {
		cp := *e.Speculative
		cp.NumSpecTokens = 0
		e.Speculative = &cp
	}
	return kvLayersOf(&g, pool, e, m.serving(runner))
}

// ppIndices is get_pp_indices and get_default_pp_partition (vllm/distributed/utils.py:211-265@3b3ffc97)
// without VLLM_PP_LAYER_PARTITION: stage's [start, end) of layers over pp stages.
func ppIndices(layers, pp, stage int) (int, int) {
	parts := make([]int, pp)
	for i := range parts {
		parts[i] = layers / pp
	}
	if rem := layers % pp; rem > 0 {
		for i := 2; i < rem+2; i++ {
			parts[pp-i]++
		}
	}
	start := 0
	for i := range stage {
		start += parts[i]
	}
	return start, start + parts[stage]
}

func kvLayersOf(g *model.Graph, pool deployment.Pool, engine engineconfig.Engine, ds deepseekServing) ([]KVLayerRun, error) {
	runs, err := kvLayersRead(g, pool, engine, ds)
	if err == nil {
		runs, err = skipSlidingWindowKV(g, engine, runs, ds.family, max(pool.Parallel.TP, 1))
	}
	if err != nil {
		return nil, err
	}
	// attention_config.indexer_kv_dtype is read only for MiniMax-M3's indexer cache
	// (m3IndexerElemBytes). Stated for a model with no such cache nothing reads it, so it would be
	// dropped (inference-sim/inference-sim#2629); "auto" is every model's own default and is not a deviation.
	// DeepSeek V4 and V4.1 build their indexer's cache as an MLA spec, and deepseekKVLayers resolves the
	// dtype for it.
	if d := engine.IndexerKVDType; g != nil && d != "" && d != "auto" && !isDeepseekV4(g) {
		indexer := false
		for _, r := range runs {
			indexer = indexer || r.Spec == "indexer"
		}
		if !indexer && !hasSparseGQA(g) {
			return nil, fmt.Errorf("indexer_kv_dtype=%q is read only for MiniMax-M3's indexer cache, and this model has none, so a "+
				"stated value would be dropped (https://github.com/inference-sim/inference-sim/issues/2629)", d)
		}
	}
	return runs, nil
}

// isDeepseekV4 is whether g is DeepSeek V4 or V4.1.
func isDeepseekV4(g *model.Graph) bool {
	a := g.Global.Architecture
	return a == enginefacts.ArchDeepseekV4 || a == enginefacts.ArchDeepseekV41
}

// recurrentDrafterRefusal refuses an enabled speculator whose stack holds a recurrent layer, whatever
// the target is. vLLM registers a drafter's layers in the same KV cache config as the target's, so
// a recurrent drafter layer adds a Mamba group and changes the cache bytes; that state is not
// mapped. planMamba refuses it too for a recurrent target, but a full-attention target never reaches
// planMamba, and the attention-only drafter mapping below would skip the layer without a word.
func recurrentDrafterRefusal(g *model.Graph, e engineconfig.Engine) error {
	if g.Speculator == nil || e.Speculative == nil || e.Speculative.NumSpecTokens <= 0 {
		return nil
	}
	var err error
	stackNodes(g, g.Speculator.Stack, func(id string, d model.Node) {
		if d.Op == model.OpRecurrentUpdate && err == nil {
			err = fmt.Errorf("recurrent layers: drafter layer kind %s holds a recurrent layer, whose state is not mapped", id)
		}
	})
	return err
}

func kvLayersRead(g *model.Graph, pool deployment.Pool, engine engineconfig.Engine, ds deepseekServing) ([]KVLayerRun, error) {
	if g == nil {
		return nil, nil
	}
	if err := recurrentDrafterRefusal(g, engine); err != nil {
		return nil, err
	}
	if isDeepseekV4(g) {
		return deepseekKVLayers(g, pool, engine, ds)
	}
	if isMistralLarge4(g) {
		return mistralKVLayers(g, pool, engine, ds)
	}
	if isInkling2(g) {
		return inkling2KVLayers(g, pool, engine, ds)
	}
	kinds := map[string]model.LayerKind{}
	for _, k := range g.LayerKinds {
		kinds[k.ID] = k
	}
	tp := max(pool.Parallel.TP, 1)
	glm5 := isGlm5Next(g)
	packedScorers := packedDSAKinds(g)
	var runs []KVLayerRun
	plain, shared := true, false
	// Beside recurrent layers a model is a hybrid, whose groups are sized by page bytes, and an
	// MLA layer's page is one latent a token, not keys and values (MLAAttentionSpec,
	// vllm/v1/kv_cache_interface.py:653-667@3b3ffc97). An MLA-only model is one full-attention
	// group the kernel sizes, so its layers stay "full".
	hybridMLA := false
	for _, id := range g.Stack.Expand() {
		for _, n := range kinds[id].Nodes {
			hybridMLA = hybridMLA || n.Op == model.OpRecurrentUpdate
		}
	}
	// windowedMLA is a stack with a sliding-window MLA layer (Hy4-flash's), whose sparse-MLA
	// layers are mapped by their latent record. A Hy4-flash pipeline stage can be all DSA.
	hy4Flash := g.Global.Architecture == "HYV4FlashForConditionalGeneration"
	windowedMLA := hy4Flash
	for _, id := range g.Stack.Expand() {
		for _, n := range kinds[id].Nodes {
			windowedMLA = windowedMLA || n.Op == model.OpAttention && slidingMLA(n)
		}
	}
	for _, id := range g.Stack.Expand() {
		indexed := false
		for _, n := range kinds[id].Nodes {
			for _, c := range n.Caches {
				indexed = indexed || c.Kind == model.CacheIndex && c.Owned
			}
		}
		for _, n := range kinds[id].Nodes {
			if n.Op == model.OpRecurrentUpdate {
				if ds.mambaErr != nil {
					return nil, ds.mambaErr
				}
				r, err := ds.mamba.mambaRun(id, n)
				if err != nil {
					return nil, err
				}
				plain = false
				if l := len(runs) - 1; l >= 0 && sameRun(runs[l], r) {
					runs[l].Count++
				} else {
					runs = append(runs, r)
				}
				continue
			}
			if n.Op != model.OpAttention {
				continue
			}
			if hybridMLA && packedScorers[id] && !n.ReadsEngineKV() && n.AttentionKind == model.AttentionGQA && n.CompressRatio < 2 {
				continue // a packed DSA layer's indexer scorer registers its caches with its main node
			}
			if scorer := packedDSAScorer(kinds[id], n); scorer != nil && hybridMLA {
				// A sparse-MLA layer beside recurrent layers whose indexer keeps one key a token
				// registers the indexer's key cache and the main latent, packed into a block row.
				pr, err := packedDSALayerRuns(g, id, *scorer, n, engine, false)
				if err != nil {
					return nil, err
				}
				plain = false
				for _, r := range pr {
					if l := len(runs) - 1; l >= 0 && sameRun(runs[l], r) {
						runs[l].Count++
					} else {
						runs = append(runs, r)
					}
				}
				continue
			}
			if glm5 && n.AttentionKind == model.AttentionSparseMLA {
				// GLM-5.3-Flash's sparse-MLA layer registers the indexer's key cache, the kpool tail
				// ring and the main latent.
				gr, err := glm5NextLayerRuns(g, id, kinds[id], n, engine, false)
				if err != nil {
					return nil, err
				}
				plain = plain && len(gr) == 0
				for _, r := range gr {
					if l := len(runs) - 1; l >= 0 && sameRun(runs[l], r) {
						runs[l].Count++
					} else {
						runs = append(runs, r)
					}
				}
				continue
			}
			if windowedMLA && n.AttentionKind == model.AttentionSparseMLA && len(n.Caches) == 0 {
				// Beside sliding-window MLA layers each sparse-MLA layer registers its latent as an
				// MLAAttentionSpec, under SlidingWindowManager on a window layer
				// (MLAAttention.get_kv_cache_config, vllm/model_executor/layers/attention/mla_attention.py:
				// 1734-1764@3b3ffc97), so the runs state the latent record in bytes. A scorer has no latent.
				if !n.ReadsEngineKV() {
					continue
				}
				record, err := windowedMLARecord(ds.cacheDType, g, n.HeadDim)
				if err != nil {
					return nil, fmt.Errorf("layer kind %s: sliding-window MLA: %w", id, err)
				}
				r := KVLayerRun{Count: 1, Spec: "mla", NumKVHeads: 1, HeadSize: record, ElemBytes: 1,
					TokensPerState: 1}
				if slidingMLA(n) {
					r.Spec, r.SlidingWindow = "sliding_window_mla", n.Window
				}
				plain = false
				if l := len(runs) - 1; l >= 0 && sameRun(runs[l], r) {
					runs[l].Count++
				} else {
					runs = append(runs, r)
				}
				continue
			}
			if n.AttentionKind == sparseGQA {
				// Qwen4Exp's QSA layer registers the K/V cache and its indexer's two caches.
				qr, err := qsaLayerRuns(g, id, kinds[id], n, tp, engine, false)
				if err != nil {
					return nil, err
				}
				plain = plain && len(qr) == 0
				for _, r := range qr {
					if l := len(runs) - 1; l >= 0 && sameRun(runs[l], r) {
						runs[l].Count++
					} else {
						runs = append(runs, r)
					}
				}
				continue
			}
			r := KVLayerRun{Count: 1, Spec: "full", NumKVHeads: max(n.NumKVHeads/tp, 1), HeadSize: n.HeadDim}
			for _, c := range n.Caches {
				switch {
				case c.Kind == model.CacheKV:
					shared = shared || !c.Owned
					r.StateBytes = statedHeadBytes(n, c, ds.cacheDType, g)
				case c.Kind == model.CacheWindow && c.Owned && n.AttentionKind == model.AttentionSWA && c.Window == n.Window:
					// A sliding-window layer states its window ring where its entry is not the
					// symmetric one (MiMo-V2's window layers, a value head narrower than the key head).
					r.StateBytes = statedHeadBytes(n, c, ds.cacheDType, g)
				case c.Kind == model.CacheIndex && c.Owned && n.AttentionKind == model.AttentionGQA:
					b, err := m3IndexerElemBytes(engine.IndexerKVDType, c, n.HeadDim)
					if err != nil {
						return nil, fmt.Errorf("layer kind %s: %w", id, err)
					}
					r.Spec, r.NumKVHeads, r.ElemBytes = "indexer", 1, b
				case hy4Flash && n.Role == "block_index_scores" && c.Kind == model.CacheIndex && c.Owned:
					r = hy4IndexPoolRun(c, engine)
				default:
					return nil, fmt.Errorf("layer kind %s: its %s cache is not mapped to a KV cache spec", id, c.Kind)
				}
			}
			if n.AttentionKind == model.AttentionSWA && !indexed {
				r.Spec, r.SlidingWindow = "sliding_window", n.Window
			}
			mlaLatent(&r, n, hybridMLA)
			plain = plain && r.Spec == "full"
			if l := len(runs) - 1; l >= 0 && runs[l].Spec == r.Spec && runs[l].SlidingWindow == r.SlidingWindow &&
				runs[l].NumKVHeads == r.NumKVHeads && runs[l].HeadSize == r.HeadSize && runs[l].StateBytes == r.StateBytes {
				runs[l].Count++
			} else {
				runs = append(runs, r)
			}
		}
	}
	// A drafter's layers register after the target's, each attention its own spec: a speculator
	// the graph states (its stack, which a deployment's speculative.draft_model grafts in) is
	// mapped as the target's layers are, appended. A sliding-window-only drafter beside a hybrid
	// target is Muse Spark's DSpark (five 2048-token windows, global_attn_cfg,
	// vllm/models/muse_spark/nvidia/model.py:1226-1233@3b3ffc97).
	sp := engine.Speculative
	drafting := sp != nil && sp.NumSpecTokens > 0
	if drafting && g.Speculator != nil {
		for _, id := range g.Speculator.Stack.Expand() {
			for _, n := range kinds[id].Nodes {
				if n.Op != model.OpAttention {
					continue
				}
				if glm5 && n.AttentionKind == model.AttentionSparseMLA {
					// The MTP module's sparse-MLA layer registers the caches a target layer does.
					gr, err := glm5NextLayerRuns(g, id, kinds[id], n, engine, true)
					if err != nil {
						return nil, err
					}
					plain = false
					for _, r := range gr {
						if l := len(runs) - 1; l >= 0 && sameRun(runs[l], r) {
							runs[l].Count++
						} else {
							runs = append(runs, r)
						}
					}
					continue
				}
				if n.AttentionKind == sparseGQA {
					// The MTP module's QSA layer registers the caches a target layer does.
					qr, err := qsaLayerRuns(g, id, kinds[id], n, tp, engine, true)
					if err != nil {
						return nil, err
					}
					plain = false
					for _, r := range qr {
						if l := len(runs) - 1; l >= 0 && sameRun(runs[l], r) {
							runs[l].Count++
						} else {
							runs = append(runs, r)
						}
					}
					continue
				}
				r := KVLayerRun{Count: 1, Spec: "full", NumKVHeads: max(n.NumKVHeads/tp, 1), HeadSize: n.HeadDim,
					Draft: true}
				// The drafter's attention is mapped as the target's is: an owned window ring or KV
				// cache of the node's own kind sets its value width; any other cache is not mapped.
				for _, c := range n.Caches {
					switch {
					case c.Owned && c.Kind == model.CacheKV,
						c.Owned && c.Kind == model.CacheWindow && n.AttentionKind == model.AttentionSWA && c.Window == n.Window:
						r.StateBytes = statedHeadBytes(n, c, ds.cacheDType, g)
					case c.Owned && c.Kind == model.CacheIndex && n.AttentionKind == model.AttentionGQA:
						// The MTP module is a decoder layer built with a sparse attention (MiniMaxM3DecoderLayer
						// force_sparse_attn, vllm/models/minimax_m3/nvidia/mtp.py), so it registers the indexer's
						// key cache as a target sparse layer does, marked the drafter's.
						b, err := m3IndexerElemBytes(engine.IndexerKVDType, c, n.HeadDim)
						if err != nil {
							return nil, fmt.Errorf("drafter layer kind %s: %w", id, err)
						}
						r.Spec, r.NumKVHeads, r.ElemBytes = "indexer", 1, b
					default:
						return nil, fmt.Errorf("drafter layer kind %s states a %s cache, which is not mapped to a KV cache spec", id, c.Kind)
					}
				}
				if n.AttentionKind == model.AttentionSWA {
					r.Spec, r.SlidingWindow = "sliding_window", n.Window
				}
				mlaLatent(&r, n, hybridMLA)
				if r.Spec == "mla" && hasPackedDSA(g) {
					// A dense MLA drafter's latent shares the packed row with the target's: its page
					// is stated, not taken from the memory model's remainder (as the target's is).
					elem, err := attentionElemBytes(engine.CacheDType, g)
					if err != nil {
						return nil, fmt.Errorf("drafter layer kind %s: %w", id, err)
					}
					r.ElemBytes, r.BlockSize, r.BlockOutermost = int(elem), engine.BlockSize, true
				}
				plain = plain && r.Spec == "full"
				if l := len(runs) - 1; l >= 0 && sameRun(runs[l], r) {
					runs[l].Count++
				} else {
					runs = append(runs, r)
				}
			}
		}
	}
	switch {
	case plain:
		return nil, nil
	case shared:
		return nil, fmt.Errorf("a layer reading another layer's KV beside these KV cache specs is not mapped")
	case drafting && g.Speculator == nil:
		return nil, fmt.Errorf("a %s drafter's KV layers beside these KV cache specs are not mapped: the graph "+
			"states no speculator to read them from", sp.Method)
	}
	return runs, nil
}

// statedHeadBytes is the bytes one token holds in one KV head of a grouped-query layer whose stated
// cache is not the symmetric entry, keys and values of head_dim elements each, or 0 for a layer
// whose entry is that (the page the kernel infers). A layer whose value head is narrower than its
// key head (MiMo-V2: head_dim 192, v_head_dim 128) is one: vLLM's AttentionSpec sizes its page as
// kv heads x block x (head_size + head_size_v) x dtype
// (vllm/v1/kv_cache_interface.py:243-252, :645-649@3b3ffc97), which is what the graph's entry states,
// so the run states the page's content (state_content_bytes) as the graph gives it and the
// engine sizes the page from that instead of from head_size elements. It is 0 too for an entry
// that is not a whole number of bytes a head, a cache of several tokens an entry, or a cache
// dtype whose element is not a plain width: each is a page this does not size.
func statedHeadBytes(n model.Node, c model.Cache, cacheDType string, g *model.Graph) int {
	if (n.AttentionKind != model.AttentionGQA && n.AttentionKind != model.AttentionSWA) ||
		n.NumKVHeads < 1 || n.HeadDim < 1 || c.EntryTokens() != 1 {
		return 0
	}
	elem, err := attentionElemBytes(cacheDType, g)
	if err != nil || elem < 1 {
		return 0
	}
	entry := int64(c.EntryBytes(cacheDType))
	if entry == 2*int64(n.NumKVHeads)*int64(n.HeadDim)*elem || entry%int64(n.NumKVHeads) != 0 {
		return 0
	}
	return int(entry / int64(n.NumKVHeads))
}

// slidingMLA is a sparse-MLA attention that selects by a sliding window alone (a window, no top-k,
// no compression, no stated cache): Hy4-flash's window layers, which build MLAAttention with
// sliding_window set, so get_kv_cache_spec returns SlidingWindowManager's layer config
// (vllm/models/hy_v4_flash/nvidia/attention.py:196,
// vllm/model_executor/layers/attention/mla_attention.py:1756-1759@3b3ffc97).
func slidingMLA(n model.Node) bool {
	return n.AttentionKind == model.AttentionSparseMLA && n.Window > 0 && n.IndexTopK == 0 && n.CompressRatio < 2 &&
		len(n.Caches) == 0
}

// hy4IndexPoolRun maps the compressed keys to a one-head uint8 MLAAttentionSpec. Its block
// spans whole engine blocks, 64-key kernel pages and tail rings
// (vllm/models/hy_v4_flash/common/indexpool_cache.py:28,104-145@3b3ffc97).
// The ring itself is a separate cache.
func hy4IndexPoolRun(c model.Cache, e engineconfig.Engine) KVLayerRun {
	ratio := c.EntryTokens()
	numSpec := 0
	if e.Speculative != nil {
		numSpec = e.Speculative.NumSpecTokens
	}
	ring := ratio * nextPowerOfTwo((ratio+numSpec+ratio-1)/ratio)
	block := lcm64(int64(max(e.BlockSize, 1)), int64(64*ratio))
	r := KVLayerRun{Count: 1, Spec: "mla", NumKVHeads: 1, HeadSize: c.BytesPerEntry, ElemBytes: 1,
		TokensPerState: ratio, BlockSize: int(lcm64(block, int64(ring)))}
	if r.BlockSize == e.BlockSize {
		r.BlockSize = 0 // Use the same engine default as the latent so they share a block table.
	}
	return r
}

// windowedMLARecord is the latent record, in bytes a token, of a sparse-MLA layer in a stack with
// sliding-window MLA layers. fp8_ds_mla packs the latent with its scales into 656 bytes
// (DS_MLA_STATE_CONTENT_BYTES, vllm/v1/kv_cache_interface.py:37@3b3ffc97), which vLLM serves on
// the window layers of a model that sets supports_fp8_ds_mla_sliding_window, as Hy4-flash does
// (vllm/models/hy_v4_flash/nvidia/attention.py:31-35@3b3ffc97); nvfp4_ds_mla it refuses on any
// sliding-window MLA layer (_check_sliding_window_kv_cache_dtype,
// vllm/model_executor/layers/attention/mla_attention.py:883-893@3b3ffc97). Every other dtype is
// the latent's head_dim elements at attentionElemBytes.
func windowedMLARecord(cacheDType string, g *model.Graph, headDim int) (int, error) {
	switch cacheDType {
	case "fp8_ds_mla":
		return 656, nil
	case "nvfp4_ds_mla":
		return 0, fmt.Errorf("cache_dtype %q: vLLM refuses it on a sliding-window MLA layer "+
			"(vllm/model_executor/layers/attention/mla_attention.py:883-893@3b3ffc97)", cacheDType)
	}
	elem, err := attentionElemBytes(cacheDType, g)
	return headDim * int(elem), err
}

// mlaLatent turns a full-attention run of an MLA node, the target's or the drafter's, into the
// latent page vLLM gives it (MLAAttentionSpec: one latent a token, no V), in a hybrid model.
func mlaLatent(r *KVLayerRun, n model.Node, hybridMLA bool) {
	if hybridMLA && r.Spec == "full" && n.AttentionKind == model.AttentionMLA {
		r.Spec, r.TokensPerState = "mla", 1
	}
}

// m3IndexerElemBytes is the element size of MiniMax-M3's indexer key cache, which has its own
// dtype, attention_config.indexer_kv_dtype, not the cache dtype: "auto" (or unstated) is the
// model's default, bf16 (vllm/models/minimax_m3/nvidia/model.py:959-963@3b3ffc97), and the
// indexer refuses every dtype but bf16, fp8/fp8_e4m3 and nvfp4 (vllm/models/minimax_m3/common/
// indexer.py:135-148@3b3ffc97). nvfp4 (vLLM commit dbd49af222) packs head_dim/2 + head_dim/16
// bytes a key and runs on SM10x alone (vllm/config/attention.py:108-114@3b3ffc97); it is not
// modelled and is refused by name. The latency kernel prices the cache as the catalog graph states
// it, the model's default entry (c.BytesPerEntry, one key of head_dim elements), so a stated dtype
// whose entry differs from it is refused by name rather than sized one way and priced another.
func m3IndexerElemBytes(dtype string, c model.Cache, headDim int) (int, error) {
	elem := 0
	switch dtype {
	case "", "auto", "bf16":
		elem = 2
	case "fp8", "fp8_e4m3":
		elem = 1
	case "nvfp4":
		return 0, fmt.Errorf("indexer_kv_dtype=%q: vLLM's MiniMax M3 indexer cache accepts it, but its packed NVFP4 "+
			"keys are not modelled (https://github.com/inference-sim/inference-sim/issues/2629)", dtype)
	default:
		return 0, fmt.Errorf("indexer_kv_dtype=%q is not supported by the MiniMax M3 indexer cache (only 'bf16', "+
			"'fp8'/'fp8_e4m3' or 'nvfp4'; https://github.com/inference-sim/inference-sim/issues/2629)", dtype)
	}
	if headDim <= 0 || elem*headDim != c.BytesPerEntry {
		return 0, fmt.Errorf("indexer_kv_dtype %q stores %d bytes a key of %d elements, and the catalog graph's %s "+
			"cache states %d; the latency kernel prices the graph's entry, so this indexer dtype is not modelled "+
			"(https://github.com/inference-sim/inference-sim/issues/2629)",
			dtype, elem*headDim, headDim, c.Name, c.BytesPerEntry)
	}
	return elem, nil
}

// deepseekServing is what DeepSeek V4's caches turn on beside the graph and the pool: the model
// runner (V4.1's bounded replay needs V2) and the chip's compute-capability family, which picks
// V4.1's KV record (_use_v41_mxfp8_kv_record, vllm/models/deepseek_v41/attention.py:203-210@3b3ffc97:
// the SM10x family, and Ampere since vLLM commit 352dbd1db9, which the catalog graph does not state)
// and the graph's architecture overlay.
type deepseekServing struct {
	runner string
	family int
	// cacheDType is the cache dtype that runs, as the release's rules resolve the requested one
	// for the architecture, family and TP (enginefacts.EngineRules.ResolveCacheDType), which picks a
	// cache's record (V4.1's compressed cache is NVFP4 under nvfp4_ds_mla).
	cacheDType string
	// indexer resolves attention_config.indexer_kv_dtype for the DeepSeek indexer; nil when the
	// release's rules carry no such rule.
	indexer indexerKVDTypeRules
	// paging is the release's rule for the page the attention backends give an owned cache, nil where
	// the rules carry none (SUB-15).
	paging pagingRules
	// mamba is the spec the model's recurrent layers build (planMamba), nil for a model with none,
	// and mambaErr why they are not mapped.
	mamba    *mambaPlan
	mambaErr error
}

// indexerKVDTypeRules is the rules pack's resolution of the DeepSeek indexer's cache dtype
// (pack.Pack.ResolveIndexerKVDType); a release without the rule does not implement it.
type indexerKVDTypeRules interface {
	ResolveIndexerKVDType(architecture string, family int, requested string) (resolved string, known bool, err error)
}

// deepseekKVLayers is DeepSeek V4's and V4.1's KV cache layers as the pinned vLLM registers them,
// one per cache, in model order (all at 3b3ffc97): per layer of the target's stack, an indexer's key
// cache (V4's ratio-4 layers, deepseek_v4/attention.py:307-328@3b3ffc97; V4.1's kv sources,
// deepseek_v41/attention.py:541-569@3b3ffc97), the sliding window (DeepseekV4SWACache,
// v1/attention/backends/mla/sparse_swa.py:120-148@3b3ffc97), then the compressed MLA cache (a V4 layer
// of ratio above 1, deepseek_v4/attention.py:822-846@3b3ffc97; a V4.1 kv source,
// deepseek_v41/attention.py:1295-1326@3b3ffc97) and its compressor state, a sliding-window MLA spec
// on V4 (deepseek_v4/compressor.py:227-246@3b3ffc97) and a ring on V4.1
// (deepseek_v41/compressor.py:260-270@3b3ffc97); then the drafter's layers, which are pure sliding
// windows (MTP's, and DSpark's past the target's layers, of compress ratio 1:
// deepseek_v4/attention.py:240-247@3b3ffc97).
//
// The graph's caches give each spec's record: a window cache is the sliding window, a kv or index
// cache the compressed MLA cache at its tokens_per_entry, and a state cache the compressor's state,
// of 2 x coff x head_dim float32 rows. The graph is resolved for the chip's family first, as the
// kernel resolves it, so V4.1's SM100 record and alignment are the ones that run.
func deepseekKVLayers(g *model.Graph, pool deployment.Pool, engine engineconfig.Engine, ds deepseekServing) ([]KVLayerRun, error) {
	g, err := g.ForCapability(ds.family)
	if err != nil {
		return nil, fmt.Errorf("deepseek KV layers: %w", err)
	}
	v41 := g.Global.Architecture == enginefacts.ArchDeepseekV41
	indexerDType, err := resolveIndexerDType(g.Global.Architecture, ds, engine.IndexerKVDType)
	if err != nil {
		return nil, err
	}
	e := engine
	k := 0
	if sp := e.Speculative; sp != nil {
		k = sp.NumSpecTokens
	}
	// swa_bounded_replay defaults to true (vllm/config/cache.py:376@3b3ffc97) and V4.1 turns it off
	// only under prefill context parallelism without prefix caching (attention.py:632-639@3b3ffc97;
	// the V1-runner switch-off went with the V1 runner, aac1b2a4f3, and PCP gained bounded replay,
	// c7476c7a6f, fc47cc8fff). V4 states no bounded replay.
	prefixCaching := e.EnablePrefixCaching == nil || *e.EnablePrefixCaching
	replay := v41 && (max(pool.Parallel.PCP, 1) <= 1 || prefixCaching)
	if e.SWABoundedReplay != nil && !*e.SWABoundedReplay {
		replay = false
	}
	kinds := map[string]model.LayerKind{}
	for _, lk := range g.LayerKinds {
		kinds[lk.ID] = lk
	}
	// V4.1's window and indexer specs state block-stride alignments (pack.V41Strides), which the
	// block-outermost pool rounds its block to; V4 states none of its own here.
	windowStride, indexerStride := 0, 0
	if v41 {
		windowStride, indexerStride, _ = pack.V41Strides(g, ds.family, ds.cacheDType, pool.Parallel.DCP, pool.Parallel.PCP)
	}
	var runs []KVLayerRun
	// inDrafter is whether the layers being added are the drafter's: each of their caches is
	// marked (KVLayerRun.Draft).
	inDrafter := false
	add := func(r KVLayerRun) {
		r.Count, r.Draft = 1, inDrafter
		if l := len(runs) - 1; l >= 0 && sameRun(runs[l], r) {
			runs[l].Count++
			return
		}
		runs = append(runs, r)
	}
	layer := func(id string, draft bool) error {
		lk, ok := kinds[id]
		if !ok {
			return fmt.Errorf("deepseek KV layers: layer kind %s is not in the graph", id)
		}
		// The indexer's node (role block_index_scores) owns its key cache and, on V4, its own
		// compressor's state; the attention node owns the window, the compressed cache and the
		// main compressor's state. A cache another layer owns is that layer's.
		var index, indexState, swa, compressed, state *model.Cache
		indexRatio, ratio, indexHeadDim := 1, 1, 0
		for _, n := range lk.Nodes {
			if n.Op != model.OpAttention {
				continue
			}
			scorer := n.Role == "block_index_scores"
			for i := range n.Caches {
				c := &n.Caches[i]
				if c.Owned && ds.paging != nil {
					if b, a, ok := ds.paging.Paging(g.Global.Architecture, ds.family, c.Name); ok {
						paged := *c
						paged.BlockSize, paged.PageAlignment = b, a
						c = &paged
					}
				}
				if !c.Owned {
					continue
				}
				switch {
				case scorer && c.Kind == model.CacheIndex:
					index, indexRatio, indexHeadDim = c, max(n.CompressRatio, 1), n.HeadDim
				case scorer && c.Kind == model.CacheState:
					indexState = c
				case scorer:
					return fmt.Errorf("deepseek KV layers: layer kind %s: its indexer's %s cache is not mapped", id, c.Kind)
				case c.Kind == model.CacheWindow:
					swa = c
				case c.Kind == model.CacheKV:
					compressed, ratio = c, max(n.CompressRatio, 1)
				case c.Kind == model.CacheState:
					state = c
				default:
					return fmt.Errorf("deepseek KV layers: layer kind %s: its %s cache is not mapped", id, c.Kind)
				}
			}
		}
		if swa == nil {
			return fmt.Errorf("deepseek KV layers: layer kind %s owns no sliding-window cache", id)
		}
		if index != nil {
			if indexerDType != "" {
				if w := pack.IndexerRecordBytes(indexerDType, indexHeadDim); w != index.BytesPerEntry {
					return fmt.Errorf("deepseek KV layers: layer kind %s: indexer_kv_dtype %q runs as %s, a key record of %d bytes "+
						"for an index head of %d, and the catalog graph's %s cache states %d; the latency kernel keys the index "+
						"record by one cache dtype and prices the graph's, so this indexer dtype is not modelled "+
						"(https://github.com/inference-sim/inference-sim/issues/2629)",
						id, engine.IndexerKVDType, indexerDType, w, indexHeadDim, index.Name, index.BytesPerEntry)
				}
			}
			// DeepseekV4IndexerCache: a key-only MLAAttentionSpec at the engine's block size, one
			// state per compress_ratio tokens (deepseek_v4/attention.py:849-888@3b3ffc97,
			// deepseek_v41/attention.py:1338-1410@3b3ffc97).
			add(KVLayerRun{Spec: "mla", NumKVHeads: 1, HeadSize: index.BytesPerEntry,
				BlockSize: e.BlockSize, TokensPerState: index.EntryTokens(), Alignment: index.PageAlignment,
				StrideAlignment: indexerStride})
		}
		if indexState != nil {
			if v41 {
				return fmt.Errorf("deepseek KV layers: layer kind %s: a V4.1 indexer states no compressor state", id)
			}
			add(v4CompressorState(indexState, indexRatio, swa.PageAlignment))
		}
		add(KVLayerRun{Spec: "sliding_window_mla", SlidingWindow: swa.Window, NumKVHeads: 1, HeadSize: 512,
			BlockSize: swa.BlockSize, StateBytes: swa.EntryBytes(ds.cacheDType), Alignment: swa.PageAlignment,
			StrideAlignment: windowStride, BoundedReplay: replay})
		if draft || compressed == nil {
			return nil
		}
		add(KVLayerRun{Spec: "mla", NumKVHeads: 1, HeadSize: 512, BlockSize: e.BlockSize,
			TokensPerState: ratio, StateBytes: compressed.EntryBytes(ds.cacheDType), Alignment: compressed.PageAlignment})
		switch {
		case state == nil:
		case v41 && ratio > 1:
			// The compressor ring: drafts + bonus token + the previous row, as a power of two of at
			// least 8 (deepseek_v41/compressor.py:251-254@3b3ffc97), float32 rows of 2 x head_dim.
			add(KVLayerRun{Spec: "circular_buffer", NumKVHeads: 1, HeadSize: state.BytesPerEntry / 4,
				BlockSize: pack.CompressorRingRows(k), ElemBytes: 4})
		case v41:
		default:
			add(v4CompressorState(state, ratio, swa.PageAlignment))
		}
		return nil
	}
	for _, id := range g.Stack.Expand() {
		if err := layer(id, false); err != nil {
			return nil, err
		}
	}
	if sp := g.Speculator; sp != nil && e.Speculative != nil && e.Speculative.NumSpecTokens > 0 {
		inDrafter = true
		for _, id := range sp.Stack.Expand() {
			if err := layer(id, true); err != nil {
				return nil, err
			}
		}
	}
	return runs, nil
}

// resolveIndexerDType is the dtype that DeepSeek V4's indexer cache runs in for the requested
// attention_config.indexer_kv_dtype, on the serving chip (pack.Pack.ResolveIndexerKVDType), or
// vLLM's refusal of it. It is "" when the release's rules carry no such rule, where only an unstated
// or "auto" value is accepted, as before.
func resolveIndexerDType(arch string, ds deepseekServing, requested string) (string, error) {
	if ds.indexer != nil {
		resolved, known, err := ds.indexer.ResolveIndexerKVDType(arch, ds.family, requested)
		if err != nil {
			return "", fmt.Errorf("deepseek KV layers: indexer_kv_dtype=%q: vLLM refuses it for the DeepSeek sparse indexer: %w "+
				"(vllm/v1/attention/backends/mla/indexer.py:66-108@3b3ffc97; https://github.com/inference-sim/inference-sim/issues/2629)",
				requested, err)
		}
		if known {
			return resolved, nil
		}
	}
	if requested != "" && requested != "auto" {
		return "", fmt.Errorf("deepseek KV layers: indexer_kv_dtype=%q: this release's rules do not model the DeepSeek indexer's "+
			"cache dtype, so a stated value would be dropped (https://github.com/inference-sim/inference-sim/issues/2629)", requested)
	}
	return "", nil
}

// sameRun is whether two layers build one spec, so a run counts both.
func sameRun(a, b KVLayerRun) bool {
	a.Count, b.Count = 0, 0
	return a == b
}

// v4CompressorState is DeepSeek V4's CompressorStateCache spec (deepseek_v4/compressor.py:187-246@3b3ffc97
// @3b3ffc97): an MLAAttentionSpec in a sliding window of coff x ratio tokens (coff 2 at ratio 4, else 1), at block
// 4 for ratio 4 and 8 for 128, of float32 rows of 2 x coff x head_dim, which the graph states as
// its bytes per entry, aligned as the layer's fp8_ds_mla pages are.
func v4CompressorState(c *model.Cache, ratio, alignment int) KVLayerRun {
	coff, block := 1, 8
	if ratio == 4 {
		coff, block = 2, 4
	}
	return KVLayerRun{Spec: "sliding_window_mla", SlidingWindow: coff * ratio, NumKVHeads: 1,
		HeadSize: c.BytesPerEntry / 4, BlockSize: block, ElemBytes: 4, Alignment: alignment}
}

// pagingRules is the release's rule for the page the attention backends give an owned cache of an
// architecture on a chip of a capability family.
type pagingRules interface {
	Paging(architecture string, family int, cache string) (blockSize, pageAlignment int, ok bool)
}

// pagingOf is the rules' paging question, nil where they carry none.
func pagingOf(r enginefacts.EngineRules) pagingRules {
	p, _ := r.(pagingRules)
	return p
}
