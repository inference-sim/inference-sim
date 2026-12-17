// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/config/model.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408):
// _get_and_verify_max_len (vllm/config/model.py:2833-2975@3b3ffc97); also
// vllm/transformers_utils/model_arch_config_convertor.py (derive_max_model_len_and_key,
// model_arch_config_convertor.py:401-434@3b3ffc97) at the same commit.

package engineconfig

import (
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// maxLenKeys is possible_keys in vLLM's order (model_arch_config_convertor.py:403-420@3b3ffc97). The order
// decides nothing but the reported key: the smallest stated value wins.
var maxLenKeys = []string{"max_position_embeddings", "n_positions", "max_seq_len", "seq_length", "model_max_length",
	"max_target_positions", "max_sequence_length", "max_seq_length", "seq_len"}

// unscaledRopeTypes are the RoPE types whose factor vLLM does not apply to the length, because
// their max_position_embeddings is already scaled (config/model.py:2895-2904@3b3ffc97).
var unscaledRopeTypes = map[string]bool{"su": true, "longrope": true, "llama3": true, "yarn": true,
	"deepseek_yarn": true, "deepseek_llama_scaling": true}

// MaxModelLenWindow is the window vLLM derives from a model's configuration, read from the graph's
// position facts, together with the one an unstated or auto max_model_len takes.
//   - derived is derived_max_model_len: the smallest stated length key, or model_max_length where
//     that is stated (the Command-R override, :402-408), or 2048 when none is stated (:2780-2794).
//     It is scaled by the last stated factor among the RoPE blocks whose type is not one of
//     unscaledRopeTypes, unless the text model_type names gemma3 (:2796-2829).
//   - def is what an unstated max_model_len becomes: original_max_position_embeddings for a LongRoPE
//     block where the block states it, else derived (:2836-2848).
//
// For a graph that carries no position facts, both fall back on the deriver's context_window and
// default_context_window, which encode the same rule. ok is false when the graph states neither.
//
// Not modelled, as nothing in the schema reaches them: the pooling runner's tokenizer cap (only for
// pooling models with absolute positions, :2350-2360), the encoder's max_seq_length, a disabled
// sliding window, and a drafter's spec_target_max_model_len.
func MaxModelLenWindow(g *model.Graph) (derived, def int, ok bool) {
	p := g.Global.Positions
	if p == nil {
		if g.Global.ContextWindow < 1 {
			return 0, 0, false
		}
		return g.Global.ContextWindow, g.Global.DefaultWindow(), true
	}
	length, found := 0, false
	for _, k := range maxLenKeys {
		if v, stated := p.LengthKeys[k]; stated && (!found || v < length) {
			length, found = v, true
		}
	}
	if v, stated := p.LengthKeys["model_max_length"]; stated && v > 0 {
		length, found = v, true
	}
	if !found {
		length = 2048
	}
	scaled := float64(length)
	longrope, original := false, 0
	if r := p.Rope; r != nil && len(r.Blocks) > 0 && !strings.Contains(p.ModelType, "gemma3") {
		factor := 1.0
		for _, b := range r.Blocks {
			// patch_rope_parameters fills rope_type from type, else default
			// (vllm/transformers_utils/config.py), so either spelling is read.
			t := b.RopeType
			if t == "" {
				t = b.Type
			}
			if t == "" {
				t = "default"
			}
			if t == "longrope" {
				longrope = true
				if b.OriginalMaxPositionEmbeddings != nil {
					original = *b.OriginalMaxPositionEmbeddings
				}
			}
			if !unscaledRopeTypes[t] && b.Factor != nil {
				factor = *b.Factor
			}
		}
		scaled *= factor
	}
	derived = int(scaled)
	def = derived
	if longrope && original > 0 {
		def = original
	}
	return derived, def, true
}

// AdmitsMaxModelLen reports whether vLLM starts with a stated max_model_len n against the graph's
// derived window (config/model.py:2939-2967@3b3ffc97). A length above the derived one is refused unless the
// configuration's model_max_length admits it; VLLM_ALLOW_LONG_MAX_MODEL_LEN, which no schema
// field carries, is not read. ok is false when the graph states no window.
func AdmitsMaxModelLen(g *model.Graph, n int) (admits, ok bool) {
	derived, _, ok := MaxModelLenWindow(g)
	if !ok || n <= derived {
		return true, ok
	}
	if p := g.Global.Positions; p != nil {
		if m, stated := p.LengthKeys["model_max_length"]; stated && n <= m {
			return true, true
		}
	}
	return false, true
}
