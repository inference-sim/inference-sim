// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/configs/mamba_utils.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/mem_cache/allocation_sizing.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package lower

import (
	"fmt"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/sglang/config"
	"github.com/inference-sim/inference-sim/engines/sglang/core/cache"
)

// issueHybrid is the issue that models the hybrid (Gated DeltaNet plus attention) model's cache.
const issueHybrid = "inference-sim/inference-sim#2366"

// lowerRecurrent states, for a model with recurrent layers, the width of the recurrent state's
// element and how many states a request keeps.
//
// The state's element is the temporal state's dtype: mamba2_state_dtype
// (configs/mamba_utils.py:47-110@297e54fd) takes SGLANG_MAMBA_SSM_DTYPE, which --mamba-ssm-dtype
// sets (arg_groups/serving_hook.py:439), then the model configuration's mamba_ssm_dtype, which
// the graph carries as the recurrent node's state_dtype, then float32. The convolution state is
// bfloat16 unless SGLANG_MAMBA_CONV_DTYPE names another width; that variable is not an input of
// Resolve (the oracle clears every SGLANG_ variable), so the width is bfloat16. The plan carries
// one state width, so the convolution state, a few percent of the state's elements, is priced at
// the temporal state's width; the plan notes it.
//
// With the radix cache off a request holds one slot of the mamba pool, the latest state
// (RecurrentLatest). With it on, SGLang keeps the states of cached prefixes in that pool by the
// mamba radix-cache strategy. For extra_buffer a request also holds tracking slots beside its
// working slot (get_mamba_tracking_slots, mem_cache/allocation_sizing.py:11-19): 2 with the
// overlap schedule, 1 without it or with extra_buffer_lazy, so 3 states a request with overlap and
// 2 otherwise. The plan's page-aligned word prices 2 (memory.go RecurrentStateBytes: two pages
// plus speculation and prefill checkpoints), so it is one state short with overlap, and it states
// neither the snapshot interval (mamba_track_interval) nor the pool's share of the cache budget.
// The pool is refused by name until the scheduler's side of it is lowered (#2366).
func lowerRecurrent(a *config.ServerArgs, g *model.Graph, c *plan.CacheFormat, note func(name, value, reason string)) error {
	var graphDType model.DType
	mixed := false
	g.EachNode(func(_ string, n model.Node) {
		if n.Op != model.OpRecurrentUpdate || n.RecurrentKind == model.RecurrentShortConv {
			// The short convolution of the per-layer embedding is not a mamba-pool state: it lives in the
			// PLE side-state pool at the convolution width (StatePerRequestBytes).
			return
		}
		if graphDType != "" && n.StateDType != graphDType {
			mixed = true
		}
		graphDType = n.StateDType
	})
	if mixed {
		return &NotLowered{Name: "recurrent layers with different state dtypes", Issue: issueHybrid}
	}
	temporal := model.DTypeFP32 // mamba2_state_dtype's default
	if graphDType != "" {
		temporal = graphDType
	}
	if a.MambaSsmDtype != nil {
		switch *a.MambaSsmDtype {
		case "float32":
			temporal = model.DTypeFP32
		case "bfloat16":
			temporal = model.DTypeBF16
		case "float16":
			temporal = model.DTypeFP16
		default:
			return &NotLowered{Name: "mamba_ssm_dtype=" + *a.MambaSsmDtype, Issue: issueHybrid}
		}
	}
	c.StateElementBytes = temporal.Bytes()
	note("recurrent_state_width", string(temporal),
		"the temporal state's dtype (mamba_ssm_dtype); the bfloat16 convolution state is priced at the same width")
	if a.DisableRadixCache {
		c.Recurrent = plan.RecurrentLatest
		return nil
	}
	if a.EnableInt8MambaCheckpoint {
		return &NotLowered{Name: "int8 mamba checkpoints", Issue: "inference-sim/inference-sim#2460"}
	}
	switch a.MambaRadixCacheStrategy {
	case "extra_buffer", "extra_buffer_lazy":
		c.Recurrent = plan.RecurrentTracked
		c.TrackingSlots = cache.MambaTrackingSlots(true, !a.DisableOverlapSchedule, a.MambaRadixCacheStrategy == "extra_buffer_lazy")
	case "no_buffer":
		// The cached states of prefixes are slots of the same pool, which the engine sizes; a request
		// itself holds its working state alone.
		c.Recurrent = plan.RecurrentLatest
	default:
		return &NotLowered{Name: "the mamba radix cache (strategy " + a.MambaRadixCacheStrategy + ")", Issue: issueHybrid}
	}
	return nil
}

// StatePerRequestBytes is mamba_cache_per_req (Mamba2CacheParams.mamba_cache_per_req, configs/mamba_utils.py)
// of a Gated-DeltaNet model on one rank: for every recurrent layer, its convolution state (the
// layer's intermediate width over tp, by the kernel less one, in bfloat16) and its temporal state
// (value heads over tp, by the head width squared, in the temporal dtype). The graph states the
// dimensions of the whole model; the head and width counts must divide by tp (SGLang pads the key
// groups when they do not; a graph that states no group count is taken to have the 16 of the catalog's
// Gated-DeltaNet models, so a width above 16 is refused). A recurrent family other than
// Gated DeltaNet is refused by name. mambaSsmDtype is --mamba-ssm-dtype, nil when unset.
func StatePerRequestBytes(g *model.Graph, tp int, mambaSsmDtype *string) (int64, error) {
	if tp < 1 {
		return 0, fmt.Errorf("lower: tensor parallel width %d", tp)
	}
	kinds := map[string]*model.LayerKind{}
	for i := range g.LayerKinds {
		kinds[g.LayerKinds[i].ID] = &g.LayerKinds[i]
	}
	var total int64
	ngram := false
	for _, id := range g.Stack.Expand() {
		k, ok := kinds[id]
		if !ok {
			continue
		}
		for _, n := range k.Nodes {
			if n.Op != model.OpRecurrentUpdate {
				continue
			}
			if n.RecurrentKind == model.RecurrentShortConv {
				// ShortConvPool (mem_cache/ple_state_pool.py@c4af57ff): per layer a replicated state of
				// intermediate_size channels by (kernel - 1) x dilation positions in the convolution dtype
				// (bfloat16), short_conv_state_shape (configs/qwen4_exp.py:102-109); and once per request the
				// N-gram context of dilation - 1 int64 token ids, the part ngram_context_len states.
				total += int64(n.IntermediateSize) * int64(n.ConvKernel-1) * int64(max(n.ConvDilation, 1)) * 2
				if !ngram {
					ngram = true
					total += 8 * int64(max(n.ConvDilation-1, 0))
				}
				continue
			}
			if n.RecurrentKind == model.RecurrentKDA {
				b, err := kdaStateBytes(n, tp, mambaSsmDtype)
				if err != nil {
					return 0, err
				}
				total += b
				continue
			}
			if n.RecurrentKind != model.RecurrentGDN {
				return 0, &NotLowered{Name: "the state of recurrent family " + string(n.RecurrentKind), Issue: issueHybrid}
			}
			if n.IntermediateSize%tp != 0 || n.NumHeads%tp != 0 || (n.NumGroups > 0 && n.NumGroups%tp != 0) || (n.NumGroups == 0 && tp > 16) {
				return 0, &NotLowered{Name: fmt.Sprintf("a state of %d channels and %d heads at tensor parallel width %d", n.IntermediateSize, n.NumHeads, tp), Issue: issueHybrid}
			}
			temporal := n.StateDType
			if temporal == "" {
				temporal = model.DTypeFP32
			}
			if mambaSsmDtype != nil {
				switch *mambaSsmDtype {
				case "float32":
					temporal = model.DTypeFP32
				case "bfloat16":
					temporal = model.DTypeBF16
				case "float16":
					temporal = model.DTypeFP16
				}
			}
			conv := int64(n.IntermediateSize/tp) * int64(n.ConvKernel-1) * 2
			total += conv + int64(float64(n.NumHeads/tp*n.StateSize*n.StateSize)*temporal.Bytes())
		}
	}
	return total, nil
}

// kdaStateBytes is mamba_cache_per_req of one Kimi delta-attention layer on one rank
// (KimiLinearStateShape.create and BaseLinearStateParams.mamba_cache_per_req, configs/mamba_utils.py
// and configs/glm5_next.py:258-268@c4af57ff): one convolution tensor of (kernel - 1) rows by the q, k
// and v channels a rank holds (each heads x head_dim over the width, key heads equal to value heads
// when the configuration states none), in bfloat16, and a temporal state of heads over the width by
// head_dim squared in the temporal dtype. SGLang divides the heads by the width with divide(), which
// refuses a width that does not divide them.
func kdaStateBytes(n model.Node, tp int, mambaSsmDtype *string) (int64, error) {
	if n.NumHeads%tp != 0 || n.StateSize <= 0 || n.ConvKernel < 1 {
		return 0, &NotLowered{Name: fmt.Sprintf("a delta-attention state of %d heads at tensor parallel width %d", n.NumHeads, tp), Issue: issueHybrid}
	}
	temporal := n.StateDType
	if temporal == "" {
		temporal = model.DTypeFP32
	}
	if mambaSsmDtype != nil {
		switch *mambaSsmDtype {
		case "float32":
			temporal = model.DTypeFP32
		case "bfloat16":
			temporal = model.DTypeBF16
		case "float16":
			temporal = model.DTypeFP16
		}
	}
	conv := int64(n.ConvKernel-1) * 3 * int64(n.NumHeads*n.StateSize/tp) * 2
	return conv + int64(float64(n.NumHeads/tp*n.StateSize*n.StateSize)*temporal.Bytes()), nil
}
