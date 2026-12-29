// SPDX-License-Identifier: Apache-2.0

package lower

import (
	"errors"
	"fmt"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

var denseGraphs = []string{
	"llama-3.1-8b-instruct", "llama-3.1-70b-instruct", "qwen2.5-7b-instruct", "qwen3-14b", "mistral-nemo-instruct-2407",
	"granite-guardian-4.1-8b", "granite-4.2-30b",
}

// The facts the lowering hands config.Resolve for a dense decoder-only catalog model are the facts
// SGLang derives for the same checkpoint (the cases of oracle/serverargs/cases.json). SGLang names
// no override for these architectures, so the oracle's resolution on them is the check (SGL-1).
func TestDenseModelFactsMatchTheOracle(t *testing.T) {
	a := readAnswersByCase(t)
	for _, tc := range []struct{ graph, oracleCase string }{
		{"llama-3.1-8b-instruct", "llama31-8b-h100-defaults"},
		{"qwen2.5-7b-instruct", "qwen25-7b-h100-defaults"},
		{"qwen3-14b", "qwen3-14b-h100-defaults"},
		{"mistral-nemo-instruct-2407", "nemo-h100-defaults"},
		// Granite with tied (guardian 4.1) and untied (4.2) embeddings; testdata/granite-4.2-30b.graph.yaml
		// is derive_graph.py's graph of ibm-granite/granite-4.2-30b@9e668ce1c538387ef24d3644e9b0606647762636.
		{"granite-guardian-4.1-8b", "granite41-8b-h100-defaults"},
		{"granite-4.2-30b", "granite42-30b-h100-defaults"},
	} {
		want, ok := a[tc.oracleCase]
		if !ok {
			t.Fatalf("the oracle has no case %s", tc.oracleCase)
		}
		got, err := ModelFactsOf(graph(t, tc.graph))
		if err != nil {
			t.Fatalf("%s: %v", tc.graph, err)
		}
		got.HiddenSize, want.HiddenSize = nil, nil
		got.MixedPrecisionMoEQuantAlgos, want.MixedPrecisionMoEQuantAlgos = nil, nil
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s: facts %+v, SGLang derives %+v", tc.graph, got, want)
		}
	}
}

func bareChip(name, cc string) *hardware.Chip {
	return &hardware.Chip{Name: name, ComputeCapability: cc}
}

// A dense bf16 model resolves and lowers on every chip the engine knows the memory of, at SGLang's
// defaults and across tensor-parallel widths.
func TestDenseModelsLowerOnEveryChip(t *testing.T) {
	for _, g := range denseGraphs {
		for _, c := range []struct{ name, cc string }{
			{"h100", "9.0"}, {"h200", "9.0"}, {"b200", "10.0"}, {"b300", "10.3"}, {"gb200-nvl72", "10.0"}, {"gb300", "10.3"},
		} {
			for _, tp := range []int{1, 2, 4, 8} {
				in := PoolInput{Deployment: pool(t, tp, "{}\n"), Model: graph(t, g), Chip: bareChip(c.name, c.cc)}
				if _, err := Pool(in); err != nil {
					t.Errorf("%s on %s at tp %d: %v", g, c.name, tp, err)
				}
			}
		}
	}
}

// A dense graph whose nodes are quantised (the ModelOpt fp8 and fp4 Llama-3.3 checkpoints state a
// weight dtype per node under a bf16 global) carries the quantisation method, which the oracle's
// cases do not cover; it is refused naming itself, never lowered as bf16 (SGL-1).
func TestMixedPrecisionDenseGraphIsRefused(t *testing.T) {
	for _, g := range []string{"llama-3.3-70b-instruct-fp8", "llama-3.3-70b-instruct-fp4"} {
		_, err := Pool(PoolInput{Deployment: pool(t, 4, "{}\n"), Model: graph(t, g), Chip: bareChip("h200", "9.0")})
		var nl *NotLowered
		if !errors.As(err, &nl) || !strings.Contains(err.Error(), "weight_dtype") {
			t.Errorf("%s: got %v, want a NotLowered naming the per-node weight_dtype", g, err)
		}
	}
}

// A dense graph whose global weights are fp8 has no block scale to state, so it is refused too.
func TestFP8DenseGraphIsRefused(t *testing.T) {
	g := graph(t, "llama-3.1-8b-instruct")
	g.Global.WeightDType = model.DTypeFP8
	_, err := Pool(PoolInput{Deployment: pool(t, 1, "{}\n"), Model: g, Chip: bareChip("h200", "9.0")})
	var nl *NotLowered
	if !errors.As(err, &nl) {
		t.Errorf("an fp8 dense graph: got %v, want NotLowered", err)
	}
}

// Qwen3's fp8 checkpoint (qwen3-14b-fp8) states quant_method fp8 with 128 x 128 weight blocks in its
// config.json, so its graph lowers with those two facts, the ones SGLang's ModelConfig reads from
// quantization_config (oracle/run_serverargs.py model_facts), on every chip and tensor-parallel
// width. A graph of the same architecture with a scale of another block is still refused.
func TestQwen3FP8DenseGraphLowersWithItsBlockScale(t *testing.T) {
	f, err := ModelFactsOf(catalogGraph(t, "qwen3-14b-fp8"))
	if err != nil {
		t.Fatal(err)
	}
	if f.QuantMethod == nil || *f.QuantMethod != "fp8" || fmt.Sprint(f.QuantWeightBlockSize) != "[128 128]" {
		t.Errorf("qwen3-14b-fp8 facts %+v, want fp8 with 128 x 128 blocks", f)
	}
	for _, c := range []struct{ name, cc string }{
		{"h100", "9.0"}, {"h200", "9.0"}, {"b200", "10.0"}, {"b300", "10.3"}, {"gb200-nvl72", "10.0"}, {"gb300", "10.3"},
	} {
		for _, tp := range []int{1, 2, 4, 8} {
			in := PoolInput{Deployment: pool(t, tp, "{}\n"), Model: catalogGraph(t, "qwen3-14b-fp8"), Chip: bareChip(c.name, c.cc)}
			if _, err := Pool(in); err != nil {
				t.Errorf("qwen3-14b-fp8 on %s at tp %d: %v", c.name, tp, err)
			}
		}
	}
	g := catalogGraph(t, "qwen3-14b-fp8")
	s := *g.Global.WeightScale
	s.Elements = 32
	g.Global.WeightScale = &s
	var nl *NotLowered
	if _, err := ModelFactsOf(g); !errors.As(err, &nl) {
		t.Errorf("a qwen3 fp8 graph with a 32-element scale: got %v, want NotLowered", err)
	}
}

// The block a block-FP8 graph is lowered with is the block its checkpoint states (the graph's
// quant_block, from quantization_config.weight_block_size), the fact SGLang's ModelConfig reads as
// quant_weight_block_size, for every catalog fp8 graph of an architecture this lowering serves; no
// per-architecture table restates it. The same graph without its block is refused, never given one.
func TestAnFP8GraphIsLoweredWithTheBlockItsCheckpointStates(t *testing.T) {
	entries, err := os.ReadDir("../../../substrate/catalog/models")
	if err != nil {
		t.Fatal(err)
	}
	lowered := 0
	for _, e := range entries {
		g, err := contracts.LoadModelGraph("../../../substrate/catalog/models/" + e.Name() + "/graph.yaml")
		if err != nil || g.Global.WeightDType != model.DTypeFP8 || len(g.Global.QuantBlock) == 0 {
			continue
		}
		f, err := ModelFactsOf(g)
		if err != nil {
			continue // a graph this lowering refuses for another cause (an architecture it does not serve)
		}
		lowered++
		if !reflect.DeepEqual(f.QuantWeightBlockSize, g.Global.QuantBlock) {
			t.Errorf("%s: lowered with block %v, its checkpoint states %v", e.Name(), f.QuantWeightBlockSize, g.Global.QuantBlock)
		}
		g.Global.QuantBlock = nil
		var nl *NotLowered
		if _, err := ModelFactsOf(g); !errors.As(err, &nl) || !strings.Contains(err.Error(), "states no quant_block") {
			t.Errorf("%s without its block: got %v, want NotLowered naming quant_block", e.Name(), err)
		}
	}
	if lowered < 10 {
		t.Errorf("only %d catalog fp8 graphs lowered with a block; the law checked too few", lowered)
	}
}

// An fp8 graph whose checkpoint declares another method is refused by that method, never lowered as
// block FP8 because its block and scale agree: SGLang serves mxfp8 through Fp8Config with use_mxfp8,
// which needs compute capability 100 (layers/quantization/fp8.py:318-341@c4af57ff), so lowering it as
// fp8 would accept on h100 what SGLang refuses at load. The graph is qwen3-14b-fp8's under what the
// deriver writes for an MXFP8 checkpoint (minimax-m3-mxfp8): quant_method mxfp8, a [1, 32] block and
// one E8M0 byte per 32 elements; the same graph under fp8, or no method, still lowers.
func TestAnFP8GraphOfAnotherQuantMethodIsRefused(t *testing.T) {
	mxfp8 := func(method string) *model.Graph {
		g := catalogGraph(t, "qwen3-14b-fp8")
		g.Global.QuantMethod = method
		g.Global.QuantBlock = []int{1, 32}
		g.Global.WeightScale = &model.WeightScale{Elements: 32, Bytes: 1}
		return g
	}
	for _, m := range []string{"mxfp8", "compressed-tensors"} {
		var nl *NotLowered
		if _, err := ModelFactsOf(mxfp8(m)); !errors.As(err, &nl) || !strings.Contains(err.Error(), "quant method "+m) {
			t.Errorf("an fp8 graph under %s: got %v, want NotLowered naming the method", m, err)
		}
	}
	for _, m := range []string{"fp8", ""} {
		if _, err := ModelFactsOf(mxfp8(m)); err != nil {
			t.Errorf("an fp8 graph under %q with a [1, 32] block: %v, want it lowered", m, err)
		}
	}
}

// A block exempts only a block-FP8 graph from the mixed-width refusal: a graph whose global width is
// another (here bf16) with one fp8 GEMM is refused for its mixed widths whether or not it states a
// block, since its quantization method is not read from it.
func TestABlockExemptsOnlyAnFP8GraphFromTheMixedWidthRefusal(t *testing.T) {
	for _, block := range [][]int{{128, 128}, nil} {
		g := catalogGraph(t, "qwen3-14b-fp8")
		g.Global.WeightDType = model.DTypeBF16
		g.Global.QuantBlock = block
		for i, n := range g.LayerKinds[0].Nodes {
			if n.Op == model.OpGEMM {
				g.LayerKinds[0].Nodes[i].WeightDType = model.DTypeFP8
				break
			}
		}
		var nl *NotLowered
		if _, err := ModelFactsOf(g); !errors.As(err, &nl) || !strings.Contains(err.Error(), "a fp8 weight_dtype on nodes of a bf16 graph") {
			t.Errorf("a bf16 graph with an fp8 GEMM and block %v: got %v, want the mixed-width refusal", block, err)
		}
	}
}
