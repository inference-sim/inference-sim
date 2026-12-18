// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/models/laguna.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package lower

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

const lagunaArch = "LagunaForCausalLM"

// lagunaHeads is LagunaAttention's split of each layer's heads over the attention tensor-parallel group
// (models/laguna.py:261-271@c4af57ff): the query heads, which differ by layer (num_attention_heads_per_layer),
// must divide evenly, and the key-value heads must divide evenly or, when fewer than the ranks, divide the
// ranks (each is then replicated). SGLang asserts both when it builds the model, so a width that breaks either
// is refused with the layer that breaks it.
func lagunaHeads(g *model.Graph, attnTP int) error {
	for _, lk := range mainStackKinds(g) {
		for _, n := range lk.Nodes {
			if n.Op != model.OpAttention {
				continue
			}
			if n.NumQHeads%attnTP != 0 {
				return fmt.Errorf("%s layer %s: SGLang asserts total_num_heads %% attn_tp_size == 0 (models/laguna.py:264@c4af57ff), "+
					"and its %d query heads do not divide over %d attention ranks", lagunaArch, lk.ID, n.NumQHeads, attnTP)
			}
			// kv % ranks is zero only when kv >= ranks divides evenly (a smaller kv is its own remainder), and
			// ranks % kv is zero when a smaller kv divides the ranks: SGLang's two cases, one of which must hold.
			if kv := n.NumKVHeads; kv%attnTP != 0 && attnTP%kv != 0 {
				return fmt.Errorf("%s layer %s: SGLang asserts that its %d key-value heads divide over, or divide, %d attention ranks "+
					"(models/laguna.py:267-270@c4af57ff)", lagunaArch, lk.ID, kv, attnTP)
			}
		}
	}
	return nil
}

// lagunaRouterReason is the substitution a Laguna pool states for its router: LagunaMoEGate holds its weight in
// float32 and runs the router GEMM in float32 on the hidden state cast up (models/laguna.py:112-131@c4af57ff),
// while the graph states the router at the checkpoint's bf16 and the plan has no slot for a node's served dtype.
const lagunaRouterReason = "LagunaMoEGate holds the router weight in float32 and runs the router GEMM in float32 " +
	"(models/laguna.py:112-131@c4af57ff); the plan has no slot for a node's served dtype, so the router is priced at the " +
	"graph's bf16: its resident weight is half of what SGLang holds (256 x hidden x 2 bytes a MoE layer on every rank) " +
	"and its GEMM is priced as a bf16 one"
