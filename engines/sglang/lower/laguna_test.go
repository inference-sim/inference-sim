// Original to blis-sglang.

package lower

import (
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// The facts the lowering hands config.Resolve for Laguna-S-2.1 are the facts SGLang derives for the same checkpoint
// (the oracle's laguna-s21-* cases): model_type laguna, MHA attention, no quantization and no sinks.
func TestModelFactsOfLagunaMatchTheOracle(t *testing.T) {
	a := readAnswersByCase(t)
	for _, c := range []string{"laguna-s21-h200-tp8", "laguna-s21-b200-tp8"} {
		want, ok := a[c]
		if !ok {
			t.Fatalf("the oracle has no case %s", c)
		}
		got, err := ModelFactsOf(catalogGraph(t, "laguna-s-2.1"))
		if err != nil {
			t.Fatal(err)
		}
		got.HiddenSize, want.HiddenSize = nil, nil
		got.MixedPrecisionMoEQuantAlgos, want.MixedPrecisionMoEQuantAlgos = nil, nil
		got.QuantWeightBlockSize, want.QuantWeightBlockSize = nil, nil
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s: facts %+v, SGLang derives %+v", c, got, want)
		}
	}
}

// Laguna-S-2.1 lowers on Hopper and Blackwell parts at the widths its heads divide over: its bf16 routed experts
// run SGLang's Triton fused MoE after SGLang's own top-k (moe_runner_backend auto, the oracle's laguna-s21-* cases),
// its sliding-window layers hold a 512-token window ring, its output gate g_proj is column-parallel in every
// layer (models/laguna.py:302-310@c4af57ff), and the float32 router is a named substitution.
func TestLagunaLowersAsSGLangServesIt(t *testing.T) {
	g := catalogGraph(t, "laguna-s-2.1")
	for _, chip := range []string{"h200", "b200", "b300"} {
		for _, tp := range []int{1, 2, 4, 8} {
			low, err := Pool(PoolInput{Deployment: pool(t, tp, "context_length: 32768\n"), Model: g, Chip: chipFile(t, chip)})
			if err != nil {
				t.Fatalf("%s tp %d: %v", chip, tp, err)
			}
			p := low.Plan
			if p.MoE.Experts != plan.ExpertsTriton || p.MoE.Routing != plan.RoutingSeparate {
				t.Errorf("%s tp %d: experts %+v routing %q, want Triton's fused MoE after a separate top-k", chip, tp, p.MoE.Experts, p.MoE.Routing)
			}
			if len(p.Cache.WindowHolds) != 1 || p.Cache.WindowHolds[0].Window != 512 {
				t.Errorf("%s tp %d: window holds %+v, want one 512-token ring", chip, tp, p.Cache.WindowHolds)
			}
			if n := noteNamed(low, "router_dtype"); n == nil || n.Value != "float32" || !strings.Contains(n.Reason, "laguna.py:112-131") {
				t.Errorf("%s tp %d: router note %+v, want the float32 router named as a substitution", chip, tp, n)
			}
			for _, lk := range mainStackKinds(g) {
				pos := -1
				for i, n := range lk.Nodes {
					if n.Op == model.OpGEMM && n.Role == "g_proj" {
						pos = i
					}
				}
				found := false
				for _, l := range p.Sharding {
					if l.Section == plan.LayerSection(lk.ID) && l.Position == pos {
						found = l.TP == plan.TPColumn
					}
				}
				if pos < 0 || !found {
					t.Errorf("%s tp %d: layer %s states its g_proj (position %d) as column-parallel: %v", chip, tp, lk.ID, pos, found)
				}
			}
		}
	}
}

// LagunaAttention splits each layer's heads over the attention ranks and SGLang asserts the split
// (models/laguna.py:261-271@c4af57ff): the 72 query heads of a sliding-window layer do not divide over 16 ranks,
// and a key-value head count that neither divides over the ranks nor divides them is refused, while one that
// divides the ranks (replicated heads) is lowered.
func TestLagunaRefusesAHeadSplitSGLangAsserts(t *testing.T) {
	g := catalogGraph(t, "laguna-s-2.1")
	if err := lagunaHeads(g, 8); err != nil {
		t.Fatalf("tp 8: %v", err)
	}
	if err := lagunaHeads(g, 16); err == nil || !strings.Contains(err.Error(), "72 query heads") {
		t.Errorf("tp 16: err %v, want the 72 query heads of a sliding-window layer refused", err)
	}
	withKV := func(kv int) *model.Graph {
		h := catalogGraph(t, "laguna-s-2.1")
		for i := range h.LayerKinds {
			for j := range h.LayerKinds[i].Nodes {
				if h.LayerKinds[i].Nodes[j].Op == model.OpAttention {
					h.LayerKinds[i].Nodes[j].NumKVHeads = kv
				}
			}
		}
		return h
	}
	for _, c := range []struct {
		kv, tp int
		ok     bool
	}{{8, 4, true}, {2, 8, true}, {6, 4, false}, {3, 8, false}, {12, 8, false}} {
		err := lagunaHeads(withKV(c.kv), c.tp)
		if (err == nil) != c.ok || err != nil && !strings.Contains(err.Error(), "key-value heads") {
			t.Errorf("%d key-value heads over %d ranks: err %v, want accepted %v", c.kv, c.tp, err, c.ok)
		}
	}
	// Through the pool: tp 16 over two nodes is refused before anything is priced.
	d := pool(t, 16, "context_length: 32768\n")
	d.Pools[0].Nodes = 2
	if _, err := Pool(PoolInput{Deployment: d, Model: g, Chip: chipFile(t, "h200")}); err == nil || !strings.Contains(err.Error(), "laguna.py:264") {
		t.Errorf("tp 16 pool: err %v, want SGLang's head assertion", err)
	}
}

// The compressed-tensors NVFP4 Laguna checkpoints stay refused, with the architecture-level cause the agreement
// ratchets hold: SGLang serves them on CompressedTensorsW4A4Nvfp4 schemes (compressed_tensors.py:865-880,
// 1100-1114@c4af57ff) that no oracle case covers, while the bf16 checkpoint lowers.
func TestLagunaNVFP4CheckpointsAreRefusedByName(t *testing.T) {
	for _, name := range []string{"laguna-s-2.1-nvfp4", "laguna-xs-2.1-nvfp4"} {
		_, err := ModelFactsOf(catalogGraph(t, name))
		var nl *NotLowered
		if !errors.As(err, &nl) || nl.Error() != "architecture LagunaForCausalLM is not lowered (inference-sim/inference-sim#2344)" {
			t.Errorf("%s: err %v, want the architecture-level NotLowered the ratchets hold", name, err)
		}
	}
	if _, err := ModelFactsOf(catalogGraph(t, "laguna-s-2.1")); err != nil {
		t.Errorf("the bf16 checkpoint: %v", err)
	}
}

// FlashInfer's TRT-LLM MoE takes router logits and may select the experts in the kernel; whether it does for
// Laguna's sigmoid router with a correction bias is not stated, so the backend is refused by name.
func TestLagunaRefusesTheTRTLLMExpertsByName(t *testing.T) {
	_, err := Pool(PoolInput{Deployment: pool(t, 8, "context_length: 32768\nmoe_runner_backend: flashinfer_trtllm\n"),
		Model: catalogGraph(t, "laguna-s-2.1"), Chip: chipFile(t, "b200")})
	var nl *NotLowered
	if !errors.As(err, &nl) || !strings.Contains(nl.Name, "flashinfer_trtllm") {
		t.Errorf("flashinfer_trtllm: err %v, want NotLowered naming the backend", err)
	}
}
