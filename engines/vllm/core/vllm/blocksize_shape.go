// Original to blis-vllm.

package vllm

import (
	"encoding/json"
	"slices"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// The block-size table is keyed by what vLLM's selection reads of a model, not by the model's name: a
// catalog model whose attention matches a row's reads that row, so a new checkpoint of a known shape
// needs no new row (#3139). The oracle (oracle/blocksize/oracle.py) builds each key from the model's
// config.json by its architecture's rule; BlockSizeShapeOf builds it from the model's graph, and the
// oracle's check-shapes mode fails CI unless the two agree for every catalog model of an architecture
// the oracle has a rule for.

// BlockSizeLayer is one distinct attention layer as vLLM's selector receives it
// (v1/attention/selector.py:111-123@3b3ffc97), with the model's total head counts; the oracle divides
// them by each tensor-parallel width it runs.
type BlockSizeLayer struct {
	HeadSize         int  `json:"head_size"`
	NumHeads         int  `json:"num_heads"`
	NumKVHeads       int  `json:"num_kv_heads"`
	HasSink          bool `json:"has_sink"`
	HasSlidingWindow bool `json:"has_sliding_window"`
	UseMLA           bool `json:"use_mla"`
}

// BlockSizeMLA is what the latent backends' validity checks read of the text config
// (mla/flashinfer_mla.py:240-248, mla/flashinfer_mla_sparse.py:165-188, mla/tokenspeed_mla.py:157-166@3b3ffc97);
// the oracle hands the backends nothing else of the config.
type BlockSizeMLA struct {
	KVLoRARank    int `json:"kv_lora_rank"`
	QKNopeHeadDim int `json:"qk_nope_head_dim"`
	QKRopeHeadDim int `json:"qk_rope_head_dim"`
	VHeadDim      int `json:"v_head_dim"`
}

// BlockSizeShape is a block-size row's key: everything the oracle's run of a model reads.
type BlockSizeShape struct {
	// Layers are the model's distinct attention layers, the sliding-window ones first and each kind
	// in layer order, as the oracle's _distinct orders them (the order fixes the backend names
	// recorded and the layer whose head counts stand for the model).
	Layers []BlockSizeLayer `json:"layers,omitempty"`
	// MMPrefixLM is ModelConfig.is_mm_prefix_lm (vllm/config/model.py:1918-1922@3b3ffc97), which
	// narrows the backends the selector may pick.
	MMPrefixLM bool          `json:"mm_prefix_lm,omitempty"`
	MLA        *BlockSizeMLA `json:"mla,omitempty"`
	// LayerBackends is the architecture of a model whose layers hand the platform their own backend
	// classes instead of going through the selector (DeepSeek-V4); its rows are keyed by it alone.
	LayerBackends string `json:"layer_backends,omitempty"`
}

// BlockSizeDraftShape is the key of a drafter's layers in a speculative row: their selector inputs,
// and use_non_causal, which vLLM sets on all of them (v1/worker/gpu/spec_decode/dflash/utils.py:24-33@3b3ffc97).
type BlockSizeDraftShape struct {
	Layers    []BlockSizeLayer `json:"layers"`
	NonCausal bool             `json:"non_causal"`
}

// key is a shape's identity, for matching rows.
func shapeKey(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	return string(b)
}

const (
	// archDeepseekV4 takes the layer-backends path (oracle LAYER_BACKENDS).
	archDeepseekV4 = "DeepseekV4ForCausalLM"
	// archGemma4 is the one architecture whose convertor answers is_mm_prefix_lm true: when the text
	// config's use_bidirectional_attention is "vision" (Gemma4ModelArchConfigConvertor.is_mm_prefix_lm,
	// transformers_utils/model_arch_config_convertor.py:819-825@3b3ffc97). The graph does not record that
	// field; every Gemma-4 config in the catalog states "vision", and check-shapes fails on one that does not.
	archGemma4 = "Gemma4ForConditionalGeneration"
)

// BlockSizeShapeOf is the key of the rows that answer a model of the graph g, whose architecture is
// architecture (the graph's own, or the one the rules resolve for it), or nil when the graph has an
// attention layer the oracle's rules do not cover (sparse, chunked, or a latent layer without its
// prefill widths), which no row answers.
func BlockSizeShapeOf(g *model.Graph, architecture string) *BlockSizeShape {
	if g == nil {
		return nil
	}
	if architecture == archDeepseekV4 {
		return &BlockSizeShape{LayerBackends: architecture}
	}
	layers, mla, ok := blockSizeLayers(g, g.Stack)
	if !ok || len(layers) == 0 {
		return nil
	}
	return &BlockSizeShape{Layers: layers, MMPrefixLM: architecture == archGemma4, MLA: mla}
}

// BlockSizeDraftShapeOf is the key of a drafter graph's layers in a speculative row, with
// use_non_causal as the drafter's checkpoint states it, or nil when the graph's layers are not ones the
// oracle runs.
func BlockSizeDraftShapeOf(g *model.Graph, nonCausal bool) *BlockSizeDraftShape {
	if g == nil {
		return nil
	}
	layers, mla, ok := blockSizeLayers(g, g.Stack)
	if !ok || len(layers) == 0 || mla != nil {
		return nil
	}
	return &BlockSizeDraftShape{Layers: layers, NonCausal: nonCausal}
}

// blockSizeLayers are the distinct selector inputs of the stack's attention layers that read the
// engine's KV cache: a swa node is a sliding layer, a gqa node a full one, and an mla node a latent
// layer with one KV head and head size kv_lora_rank + qk_rope_head_dim (d_h,
// layers/attention/mla_attention.py:506-553@3b3ffc97). ok is false for a layer the rules do not cover.
func blockSizeLayers(g *model.Graph, st model.Stack) ([]BlockSizeLayer, *BlockSizeMLA, bool) {
	byID := map[string]model.LayerKind{}
	for _, lk := range g.LayerKinds {
		byID[lk.ID] = lk
	}
	var out []BlockSizeLayer
	var mla *BlockSizeMLA
	for _, id := range st.Expand() {
		for _, n := range byID[id].Nodes {
			if !n.ReadsEngineKV() {
				continue
			}
			L := BlockSizeLayer{HeadSize: n.HeadDim, NumHeads: n.NumQHeads, NumKVHeads: n.NumKVHeads, HasSink: n.Sinks}
			switch n.AttentionKind {
			case model.AttentionGQA:
				if n.AttentionChunk != 0 {
					return nil, nil, false
				}
			case model.AttentionSWA:
				L.HasSlidingWindow = true
			case model.AttentionMLA:
				if n.KVLoRARank <= 0 || n.PrefillQKHeadDim <= n.QKRopeHeadDim || n.PrefillVHeadDim <= 0 || n.Sinks {
					return nil, nil, false
				}
				L.UseMLA = true
				m := &BlockSizeMLA{KVLoRARank: n.KVLoRARank, QKNopeHeadDim: n.PrefillQKHeadDim - n.QKRopeHeadDim, QKRopeHeadDim: n.QKRopeHeadDim, VHeadDim: n.PrefillVHeadDim}
				if mla != nil && *mla != *m {
					return nil, nil, false
				}
				mla = m
			default:
				return nil, nil, false
			}
			if !slices.Contains(out, L) {
				out = append(out, L)
			}
		}
	}
	slices.SortStableFunc(out, func(a, b BlockSizeLayer) int {
		switch {
		case a.HasSlidingWindow == b.HasSlidingWindow:
			return 0
		case a.HasSlidingWindow:
			return -1
		}
		return 1
	})
	return out, mla, true
}
