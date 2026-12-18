package latencykernel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// vLLM's kv_cache_dtype_skip_layers [sliding_window] keeps the sliding-window layers' cache at the
// model dtype beside an fp8 cache for the others (vllm/config/cache.py:297,
// model_executor/layers/attention/attention.py:333-347@3b3ffc97), and use_trtllm_attention runs
// trtllm-gen for the prefill of both (vllm/utils/flashinfer.py:934-1028@3b3ffc97). The lane is one
// pair per kind: each kind is priced from the pair of its own cache, not refused, and a kind that
// reads two element types is still refused.
func TestEachAttentionKindIsPricedFromTheLanePairOfItsOwnCache(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	raw := laneCase(t, d, "b200")
	g := *raw.Model
	g.LayerKinds = append([]model.LayerKind(nil), raw.Model.LayerKinds...)
	gqaKind := ""
	for i := range g.LayerKinds {
		g.LayerKinds[i].Nodes = append([]model.Node(nil), raw.Model.LayerKinds[i].Nodes...)
		if gqaKind != "" {
			continue
		}
		for j, n := range g.LayerKinds[i].Nodes {
			if n.Op == model.OpAttention && n.ReadsEngineKV() {
				g.LayerKinds[i].Nodes[j].AttentionKind, g.LayerKinds[i].Nodes[j].Window = model.AttentionGQA, 0
				gqaKind = g.LayerKinds[i].ID
				break
			}
		}
	}
	in := raw
	in.Model = &g
	in = keyLaneEntries(in, map[string]plan.KernelImpl{"bf16": laneBF16, "fp8": laneBF16})
	ops := prefillOps(t, in, bf16Cache, "bf16", laneBF16)
	stack := g.Stack.Expand()
	swa, gqa := 0, 0
	for i := range ops {
		if stack[ops[i].Layer] == gqaKind {
			ops[i].Format, ops[i].Dtype = fp8Cache, "fp8"
			gqa++
		} else {
			swa++
		}
	}
	if swa == 0 || gqa == 0 {
		t.Fatalf("the pool needs both kinds, has %d sliding-window and %d global layers", swa, gqa)
	}
	in.Operations = ops
	k, err := New(in)
	if err != nil {
		t.Fatalf("a sliding-window kind on a bf16 cache beside a kind on an fp8 cache: %v", err)
	}
	if why, ok := laneAssumed(k); ok {
		t.Fatalf("both kinds run the kernel the lane lists, and the lane is not priced: %s", why)
	}
	bf16, ok1 := k.laneByKind[model.AttentionSWA]
	fp8, ok2 := k.laneByKind[model.AttentionGQA]
	if !ok1 || !ok2 {
		t.Fatalf("the lane prices %v, want the swa and the gqa kinds", k.laneByKind)
	}
	if bf16 == fp8 {
		t.Errorf("both kinds are priced from one pair %v: the bf16 and the fp8 pairs differ in the registry", bf16)
	}
	if got := k.prefillFor(model.AttentionSWA); got != bf16 {
		t.Errorf("the swa prefill is priced from %v, want the bf16 pair %v", got, bf16)
	}
	if got := k.prefillFor(model.AttentionGQA); got != fp8 {
		t.Errorf("the gqa prefill is priced from %v, want the fp8 pair %v", got, fp8)
	}
	// One kind reading two element types is refused, as before.
	mixed := in
	two := append([]plan.Operation(nil), ops...)
	for i := range two {
		if stack[two[i].Layer] != gqaKind {
			two[i].Format, two[i].Dtype = fp8Cache, "fp8"
			break
		}
	}
	mixed.Operations = two
	if _, err := New(mixed); err == nil {
		t.Error("the swa layers read a bf16 and an fp8 cache, and the lane was priced")
	}
}

// Under kv_cache_dtype fp8 with kv_cache_dtype_skip_layers [sliding_window] and
// disable_flashinfer_q_quantization, vLLM runs trtllm-gen for the prefill of the sliding-window
// layers only: their cache is "auto", the full layers' is fp8 with an unquantized query, so
// use_trtllm_attention auto-detects false for them and they run FlashInfer's native prefill
// (vllm/utils/flashinfer.py:999-1003; v1/attention/backends/flashinfer.py:1917-1932@3b3ffc97). A
// plan that states the trtllm-gen prefill for the sliding-window layers alone prices only that
// kind on the lane; the full attention kind keeps the pooled pair.
func TestALanePrefillStatedForOneKindLeavesTheOtherKindOnThePooledPair(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	raw := laneCase(t, d, "b300")
	in := withPrefill(keyLaneEntries(raw, map[string]plan.KernelImpl{"bf16": laneBF16, "fp8": laneFP8}), laneBF16)
	stack := in.Model.Stack.Expand()
	kinds := map[string]model.LayerKind{}
	for _, lk := range in.Model.LayerKinds {
		kinds[lk.ID] = lk
	}
	other := model.AttentionKind("")
	in = withPlan(in, func(l *plan.Lowered) {
		l.Plan.Layers = nil
		for i, id := range stack {
			node, ok := attentionNodeOf(kinds[id], false)
			if !ok || latentAttention(node.AttentionKind) {
				continue
			}
			if node.AttentionKind != model.AttentionSWA {
				other = node.AttentionKind
				continue
			}
			l.Plan.Layers = append(l.Plan.Layers, plan.LoweredLayer{Layer: i, Primitive: plan.PrimAttentionPrefill,
				KernelImpl: laneBF16, Shape: plan.PrimitiveShape{Dtype: plan.Dtype(model.DTypeBF16)}})
		}
	})
	if other == "" || len(in.Lowered.Plan.Layers) == 0 {
		t.Fatalf("the model needs sliding-window and other non-latent layers")
	}
	k := mustKernel(t, in)
	pooled := prefillPair{k.attentionPrefillFloor, k.attentionPrefillScale}
	if got := k.prefillFor(model.AttentionSWA); got == pooled {
		t.Errorf("the sliding-window prefill is priced from the pooled pair %v, want the bf16 lane pair", got)
	}
	if got := k.prefillFor(other); got != pooled {
		t.Errorf("the %s prefill, which the plan does not state on trtllm-gen, is priced from %v, want the pooled pair %v",
			other, got, pooled)
	}
}
