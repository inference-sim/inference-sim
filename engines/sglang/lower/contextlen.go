// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/hf_transformers/common.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d):
// CONTEXT_LENGTH_KEYS and get_context_length (:679-716); also python/sglang/srt/configs/model_config.py
// (_derive_context_length, :1477-1521) at the same commit.

package lower

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// contextLengthKeys is CONTEXT_LENGTH_KEYS in SGLang's order of preference (common.py:679-691).
var contextLengthKeys = []string{"max_sequence_length", "seq_length", "max_seq_len", "model_max_length",
	"max_position_embeddings"}

// DerivedContextLength is get_context_length(hf_text_config) (common.py:693-716@c4af57ff), read from
// the graph's position facts: the first stated key of contextLengthKeys, times the RoPE factor.
// With no key stated it is 2048. ok is false for a graph that carries no position facts; the
// caller then falls back on the graph's context window, which predates them.
//
// The factor is the one SGLang sees under the transformers its image pins (5.19.0,
// python/pyproject.toml:101@c4af57ff). There, rope_scaling is an alias of rope_parameters, which
// standardize_rope_params fills for every config. The factor is therefore 1 when the block is
// nested by layer type (it has no top-level factor), when it states original_max_position_embeddings,
// when its type is llama3, or when its type is yarn or longrope (standardize_rope_params sets
// original_max_position_embeddings for those). Otherwise it is the stated factor, else 1.
func DerivedContextLength(g *model.Graph) (n int, ok bool) {
	p := g.Global.Positions
	if p == nil {
		return 0, false
	}
	factor := 1.0
	if r := p.Rope; r != nil && !r.Nested && len(r.Blocks) == 1 {
		b := r.Blocks[0]
		t := b.RopeType
		if t == "" {
			t = b.Type
		}
		switch {
		case b.OriginalMaxPositionEmbeddings != nil, t == "llama3", t == "yarn", t == "longrope":
		case b.Factor != nil:
			factor = *b.Factor
		}
	}
	for _, k := range contextLengthKeys {
		if v, stated := p.LengthKeys[k]; stated {
			return int(factor * float64(v)), true
		}
	}
	return 2048, true
}

// ContextLength is ModelConfig._derive_context_length (model_config.py:1477-1521@c4af57ff): a stated
// context_length at or below the derived one is the context length, and an unstated one is the
// derived one. A stated length above it is refused, as SGLang refuses it unless
// SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN is set, which no schema field carries. A graph with no
// position facts takes its context window as the derived length. ok is false when neither is
// stated and no context_length is given.
func ContextLength(g *model.Graph, stated int) (n int, ok bool, err error) {
	derived, has := DerivedContextLength(g)
	if !has {
		derived = g.Global.ContextWindow
		has = derived > 0
	}
	if stated > 0 {
		if has && stated > derived {
			return 0, true, fmt.Errorf("SGLang refuses this configuration: User-specified context_length (%d) is "+
				"greater than the derived context_length (%d) (model_config.py:1488-1510@c4af57ff; "+
				"SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN is not modelled)", stated, derived)
		}
		return stated, true, nil
	}
	return derived, has, nil
}
