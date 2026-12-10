package latencykernel

import (
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/resolve"
)

// The prefill coefficients measured on the trtllm-gen kernel alone, one pair per data-center
// Blackwell part and per KV cache dtype of the sweep (registry/scripts/
// emit_attention_trtllm_gen.py). A part or a dtype without the pair has no measurement.
const (
	trtllmGenPrefillFloor = "attention_prefill_floor_trtllm_gen_kv_"
	trtllmGenPrefillScale = "attention_prefill_work_scale_trtllm_gen_kv_"
)

// prefillPair is a prefill attention floor and the fraction of the dense ramp it reaches.
type prefillPair struct {
	floor time.Duration
	scale float64
}

// prefillFor is the pair that prices one attention layer's prefill: the trtllm-gen lane's for a
// non-latent layer when the lane is priced (applyAttentionLane), the part's pooled pair
// otherwise. A latent layer is a different kernel and keeps the pooled pair.
func (k *Kernel) prefillFor(kind model.AttentionKind) prefillPair {
	if p, ok := k.laneByKind[kind]; ok {
		return p
	}
	if k.laneRuns && !latentAttention(kind) {
		return k.lanePair
	}
	return prefillPair{k.attentionPrefillFloor, k.attentionPrefillScale}
}

// The trtllm-gen lane is chosen by the kernel implementation the caller reports for the prefill
// primitive, and by nothing else (design X2, SUB-6, VAL-8). Which kernel an engine runs for a
// setting is the engine's to decide and to report: the cost model reads no engine setting, names
// no engine option and applies no engine default. It prices the implementation it is told runs,
// from the entry whose kernel_impls lists exactly that implementation (the lookup returns it as
// exact), and takes the part's pooled pair otherwise, recording why.

// lanePairs are the cache dtypes of the lane's entries. Which one prices is the one whose
// entries are keyed to the reported prefill implementation; the cost model does not derive it
// from the engine's cache dtype.
var lanePairs = []string{"bf16", "fp8"}

// applyAttentionLane prices the prefill of the non-latent attention layers on the trtllm-gen
// lane when, and only when, the caller reported the implementation of the attention.prefill
// primitive (Inputs.Operations or Inputs.Implementations) and one pair of the lane lists exactly
// that implementation (the lookup returns it as exact). The registry's lane is transferred from
// vLLM 0.25.0 and lists none, so on it the lane is not priced.
//
//   - A pair is exact: the lane prices the non-latent layers' prefill; where the operations or
//     the plan's lowered layers state the cache format, only the kinds they name.
//   - The caller reported operations (Inputs.Operations), which state the cache format each
//     non-latent prefill reads: the pair of that format is the one considered, so one kernel
//     that serves both formats, and is listed by both pairs, is not ambiguous. Reported in
//     two formats for the layers of one attention kind, the lane is refused: it is priced from
//     one pair for the layers of a kind. Two kinds that each read one format (vLLM's
//     kv_cache_dtype_skip_layers keeps the sliding-window layers at the model dtype beside an
//     fp8 cache for the others) are each priced from their own format's pair (laneByKind).
//   - Only the kernels by primitive were reported (Inputs.Implementations), and both pairs are
//     exact: refused, because the entries do not say which cache dtype the implementation
//     serves.
//   - No pair is exact: the part's pooled pair prices the prefill. When the sets carry the lane
//     and the lookup could not show it valid for the reported implementation (it lists none, lists
//     another, or the caller reported none), the reason is recorded as an assumption, so a reader
//     of the provenance sees that the lane was not priced and what it needs.
//
// A model with no non-latent layer has nothing for the lane to price. The match is by the
// primitive the lane's names bind to (attention.prefill), so a decode-only trtllm-gen
// implementation cannot admit the pair. When the plan reports several prefill implementations, a
// pair is exact only if it lists every one of them: one value cannot price a prefill that runs
// two kernels.
func (k *Kernel) applyAttentionLane(c *resolve.Coefficients, used map[model.AttentionKind]bool, g *model.Graph) error {
	plain := false
	for kind, u := range used {
		plain = plain || (u && !latentAttention(kind))
	}
	if !plain {
		return nil
	}
	var exact []string
	var why []string
	dtypes := lanePairs
	if ops := c.Operations(); len(ops) > 0 {
		// The operations state the cache format each non-latent prefill reads, which picks the
		// pair: the bf16 pair for a bf16 cache and the fp8 pair for an fp8 one. One kernel can
		// serve both formats and so be listed by both pairs; the format, not the kernel, says
		// which pair prices.
		formats, other := map[string]bool{}, map[string]bool{}
		byKind := map[string]map[string]bool{}
		for _, op := range ops {
			if !op.NonLatentPrefill {
				continue
			}
			f := ""
			for _, class := range op.Chain {
				if w, ok := strings.CutPrefix(class, "kv_"); ok {
					f = w
				}
			}
			if f != "" {
				formats[f] = true
				if byKind[op.AttentionKind] == nil {
					byKind[op.AttentionKind] = map[string]bool{}
				}
				byKind[op.AttentionKind][f] = true
			} else {
				other[op.CacheDtype] = true
			}
		}
		switch {
		case len(formats) == 0:
			dtypes = nil
			if len(other) > 0 && laneInSets(c) {
				names := slices.Sorted(maps.Keys(other))
				why = append(why, fmt.Sprintf("the non-latent prefill reads a cache of element type %q, and the lane is fitted on "+
					"a bf16 and on an fp8 cache only, so it is not priced from it (the plan states the element type in "+
					"PrimitiveShape.Dtype)", strings.Join(names, ", ")))
			}
		case len(other) == 0 && oneFormatPerKind(byKind):
			// Each kind the operations name is priced from its own format's pair, and a kind they
			// do not name keeps the pooled pair, also when every named kind reads one format.
			return k.applyLaneByKind(c, byKind)
		default:
			seen := slices.Sorted(maps.Keys(formats))
			for _, o := range slices.Sorted(maps.Keys(other)) {
				seen = append(seen, fmt.Sprintf("%q", o))
			}
			return fmt.Errorf("the non-latent prefill operations read caches of more than one element type (%s), and the "+
				"trtllm-gen lane is priced from one pair for the layers of a kind; the engine must report one cache "+
				"element type for them", strings.Join(seen, ", "))
		}
	} else if byKind := k.statedPrefillFormats(g); len(byKind) > 0 {
		// Reported by primitive (Inputs.Implementations), with the plan's lowered prefill layers
		// stating the element type of the cache each reads: the same rule as for operations.
		// The plan states the kernel per layer: a kind it names no layer of runs another prefill
		// (vLLM's use_trtllm_attention is decided per layer, vllm/utils/flashinfer.py:999-1003@3b3ffc97:
		// an fp8 layer with an unquantized query auto-detects false beside a sliding-window layer
		// kept at the model dtype, which auto-detects true), so it keeps the pooled pair.
		if oneFormatPerKind(byKind) {
			return k.applyLaneByKind(c, byKind)
		}
		formats := map[string]bool{}
		for _, f := range byKind {
			for w := range f {
				formats[w] = true
			}
		}
		return fmt.Errorf("the plan's non-latent prefill layers read caches of more than one element type (%s) "+
			"within one attention kind, and the trtllm-gen lane is priced from one pair for the layers of a kind",
			strings.Join(slices.Sorted(maps.Keys(formats)), ", "))
	}
	for _, dtype := range dtypes {
		ok, reason := laneExact(c, dtype)
		switch {
		case ok:
			exact = append(exact, dtype)
		case reason != "":
			why = append(why, reason)
		}
	}
	switch {
	case len(exact) > 1:
		return fmt.Errorf("the trtllm-gen prefill pairs of cache dtypes %v both list the prefill implementation the "+
			"engine reports (%s), so the kernel cannot tell which cache dtype it serves; each pair must list the "+
			"build it was moved to", exact, describeLaneRunning(c))
	case len(exact) == 1:
		k.laneRuns = true
		k.lanePair = lanePairOf(c, exact[0])
		return nil
	}
	k.assumeLanePooled(c, why)
	return nil
}

// assumeLanePooled records why the lane did not price a prefill it could have, when it did not.
func (k *Kernel) assumeLanePooled(c *resolve.Coefficients, why []string) {
	if len(why) == 0 {
		return
	}
	k.assume("trtllm_gen_prefill_lane", "pooled", "the trtllm-gen prefill pair cannot be shown valid for the prefill "+
		"implementation reported ("+describeLaneRunning(c)+"): "+strings.Join(why, "; ")+". Needed: the code hash of the "+
		"trtllm-gen prefill kernel of the engine's FlashInfer pin, which an engine release's kernel_impls.json would "+
		"publish (inference-sim/inference-sim#2466), stated on the entries and reported by the engine as the "+
		"implementation of attention.prefill. The part's pooled pair prices the prefill.")
}

// laneExact reports whether the lane's pair of a cache dtype prices the reported prefill: the
// rule the resolver uses to decide which operations read the part-wide pair, the whole family
// carried and each member shown valid for the implementation that runs. An entry of the pair
// keyed to another build is refused beside one keyed to the build that runs; the exact one
// prices, and the refusal of its sibling says nothing against it. When it does not, reason says
// why, or is "" when the sets do not carry the pair at all.
func laneExact(c *resolve.Coefficients, dtype string) (bool, string) {
	floor, scale := trtllmGenPrefillFloor+dtype, trtllmGenPrefillScale+dtype
	isExact := func(n string) bool { r, _ := c.Admitted(n); return r.Match == coefficient.KernelExact }
	if c.Has(floor) && c.Has(scale) && coefficient.ClassUsable(laneRunningPrimitive, "kv_"+dtype, c.Has, isExact) {
		return true, ""
	}
	if r := laneRefusedByImplementation(c, floor, scale); r != "" {
		return false, r
	}
	if !c.Has(floor) || !c.Has(scale) {
		return false, ""
	}
	for _, name := range []string{floor, scale} {
		if !isExact(name) {
			return false, fmt.Sprintf("%s states no kernel implementation it is valid for (kernel_impls), so it "+
				"applies to every build of the kernel and nothing shows it was measured on, or moved to, the one the "+
				"engine runs", name)
		}
	}
	return false, ""
}

// lanePairOf is the lane's pair of a cache dtype, as the sets carry it.
func lanePairOf(c *resolve.Coefficients, dtype string) prefillPair {
	floor, scale := trtllmGenPrefillFloor+dtype, trtllmGenPrefillScale+dtype
	return prefillPair{time.Duration(c.ValueOr(floor, 0) * float64(time.Microsecond)), c.ValueOr(scale, 0)}
}

// statedPrefillFormats are the cache element types the pool plan's lowered prefill layers state
// (plan.LoweredLayer Shape.Dtype), by the attention kind of the layer's primary attention, for the
// non-latent layers. It is empty unless every non-latent prefill layer the plan names states a
// lane element type (bf16 or fp8).
func (k *Kernel) statedPrefillFormats(g *model.Graph) map[string]map[string]bool {
	if g == nil {
		return nil
	}
	stack := g.Stack.Expand()
	kinds := map[string]model.LayerKind{}
	for _, lk := range g.LayerKinds {
		kinds[lk.ID] = lk
	}
	out := map[string]map[string]bool{}
	for _, l := range k.low.Layers {
		if l.Primitive != plan.PrimAttentionPrefill || l.Scorer || l.Layer < 0 || l.Layer >= len(stack) {
			continue
		}
		node, ok := attentionNodeOf(kinds[stack[l.Layer]], false)
		if !ok || latentAttention(node.AttentionKind) {
			continue
		}
		w := cacheDtypeWord(string(l.Shape.Dtype))
		if w == "" {
			return nil
		}
		kind := string(node.AttentionKind)
		if out[kind] == nil {
			out[kind] = map[string]bool{}
		}
		out[kind][w] = true
	}
	return out
}

// oneFormatPerKind reports whether the non-latent prefill operations of each attention kind read
// a cache of one element type.
func oneFormatPerKind(byKind map[string]map[string]bool) bool {
	for _, f := range byKind {
		if len(f) != 1 {
			return false
		}
	}
	return len(byKind) > 0
}

// applyLaneByKind prices each non-latent attention kind's prefill from the lane's pair of the one
// cache dtype its operations read, when that pair is exact for the reported implementation; a
// kind whose pair is not exact, and a kind no operation reports, keep the pooled pair, the first
// with the reason recorded.
func (k *Kernel) applyLaneByKind(c *resolve.Coefficients, byKind map[string]map[string]bool) error {
	var why []string
	for _, kind := range slices.Sorted(maps.Keys(byKind)) {
		for dtype := range byKind[kind] {
			ok, reason := laneExact(c, dtype)
			if !ok {
				if reason != "" {
					why = append(why, "the "+kind+" layers: "+reason)
				}
				continue
			}
			if k.laneByKind == nil {
				k.laneByKind = map[model.AttentionKind]prefillPair{}
			}
			k.laneByKind[model.AttentionKind(kind)] = lanePairOf(c, dtype)
		}
	}
	k.assumeLanePooled(c, why)
	return nil
}

// describeLaneRunning is the prefill implementations the caller reported, for a message.
func describeLaneRunning(c *resolve.Coefficients) string {
	if r := c.Implementations()[laneRunningPrimitive]; len(r) > 0 {
		return laneRunningPrimitive + " runs " + coefficient.DescribeImpls(r)
	}
	return "no implementation reported for " + laneRunningPrimitive
}

// laneRunningPrimitive is the lowered primitive the lane's coefficient names bind to.
const laneRunningPrimitive = "attention.prefill"

// laneRefusedByImplementation describes the lane entries the lookup refused because they list
// kernel implementations and the primitive's running set is not covered by them, or "" when it
// refused none.
func laneRefusedByImplementation(c *resolve.Coefficients, names ...string) string {
	var out []string
	for _, r := range c.Refused() {
		if slices.Contains(names, r.Entry.Name) {
			running := "no implementation of " + coefficient.PrimitiveOf(r.Entry.Name)
			if len(r.Running) > 0 {
				running = coefficient.PrimitiveOf(r.Entry.Name) + " runs " + coefficient.DescribeImpls(r.Running)
			}
			out = append(out, fmt.Sprintf("%s is valid for %s, and the engine reports %s", r.Entry.Name,
				coefficient.DescribeImpls(r.Entry.KernelImpls), running))
		}
	}
	if len(out) == 0 {
		return ""
	}
	return strings.Join(out, "; ") + "; a different build or kernel, or a prefill that also runs another, is not priced from it"
}

// laneInSets reports whether the sets carry the lane's entries for the deployment, admitted or
// refused for the implementations that run.
func laneInSets(c *resolve.Coefficients) bool {
	for _, dtype := range lanePairs {
		if c.Has(trtllmGenPrefillFloor + dtype) {
			return true
		}
		for _, r := range c.Refused() {
			if r.Entry.Name == trtllmGenPrefillFloor+dtype {
				return true
			}
		}
	}
	return false
}
