// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/distributed/utils.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package lower

import "github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

// ppStages is get_pp_indices (distributed/utils.py:110-150@c4af57ff) for every pipeline rank, with
// SGLANG_PP_LAYER_PARTITION unset (a deployment cannot state it): each of pp stages holds
// layers // pp decoder layers, and the last layers % pp stages one more. Nil at pp 1.
func ppStages(layers, pp int) []plan.LayerSpan {
	if pp <= 1 {
		return nil
	}
	base, rem := layers/pp, layers%pp
	out := make([]plan.LayerSpan, pp)
	for rank := range out {
		start, n := rank*base, base
		if rank >= pp-rem {
			// :140-144: the partitions without an extra layer come first.
			start, n = rank*(base+1)-(pp-rem), base+1
		}
		out[rank] = plan.LayerSpan{Start: start, End: start + n}
	}
	return out
}
