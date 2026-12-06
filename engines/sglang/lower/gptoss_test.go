// Original to blis-sglang.

package lower

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

	"github.com/inference-sim/inference-sim/engines/sglang/config"
	"github.com/inference-sim/inference-sim/engines/sglang/internal/testgz"
)

// SGLang serves GPT-OSS (GptOssForCausalLM); it lowered as "architecture not lowered" before. Its
// resolution (model_overrides/gpt_oss.py@c4af57ff; config TestResolveAgainstSGLang, cases gptoss-*):
// TRT-LLM MHA attention on a Blackwell part and FlashAttention 3 on a Hopper part, the FlashInfer MXFP4
// runner for the MXFP4 checkpoint, and a bfloat16 activation dtype. Its experts are selected by a launch
// of SGLang's own top-k, whose ids the kernel takes; on SM100 the registry's TRT-LLM MXFP4 kernel prices
// them and on SM90 the plan names none.
func TestGptOssLowersAndResolvesAsSGLangDoes(t *testing.T) {
	for _, tc := range []struct {
		chip, attention string
		experts         plan.KernelImpl
	}{
		{"b200", "trtllm_mha", plan.ExpertsFlashInferTRTLLMMXFP4},
		{"h200", "fa3", plan.KernelImpl{}},
	} {
		d := pool(t, 8, "context_length: 32768\nmem_fraction_static: 0.85\n")
		in := PoolInput{Deployment: d, Model: catalogGraph(t, "gpt-oss-120b"), Chip: chipFile(t, tc.chip)}
		res, err := Resolve(in)
		if err != nil {
			t.Fatalf("%s: %v", tc.chip, err)
		}
		a := res.Args
		if *a.AttentionBackend != tc.attention || a.MoeRunnerBackend != "flashinfer_mxfp4" || a.Dtype != "bfloat16" {
			t.Errorf("%s: attention %q runner %q dtype %q", tc.chip, *a.AttentionBackend, a.MoeRunnerBackend, a.Dtype)
		}
		low, err := Pool(in)
		if err != nil {
			t.Fatalf("%s: %v", tc.chip, err)
		}
		if low.Plan.MoE.Experts != tc.experts || low.Plan.MoE.Routing != plan.RoutingSeparate {
			t.Errorf("%s: experts %+v routing %q, want %+v with a separate selection", tc.chip, low.Plan.MoE.Experts, low.Plan.MoE.Routing, tc.experts)
		}
		if len(low.Plan.Cache.WindowHolds) == 0 {
			t.Errorf("%s: the sliding-window layers state no window ring", tc.chip)
		}
	}
}

// An attention backend GPT-OSS cannot run (no sliding window and sinks) is SGLang's own refusal, raised by
// handle_model_specific_adjustments with its own message (model_hook.py:523-551), not a refusal of the
// architecture; the backend it resolves by default on the same part is accepted.
func TestGptOssRefusesAnAttentionBackendWithoutSinks(t *testing.T) {
	in := func(block string) PoolInput {
		return PoolInput{Deployment: pool(t, 8, "context_length: 32768\n"+block), Model: catalogGraph(t, "gpt-oss-120b"), Chip: chipFile(t, "h200")}
	}
	if _, err := Resolve(in("")); err != nil {
		t.Fatalf("GPT-OSS at its default backend: %v", err)
	}
	_, err := Resolve(in("attention_backend: flashinfer\n"))
	if err == nil || !strings.Contains(err.Error(), "GptOssForCausalLM requires one of") || !strings.Contains(err.Error(), "Prefill: flashinfer") {
		t.Fatalf("flashinfer for GPT-OSS: err %v, want SGLang's backend refusal naming flashinfer", err)
	}
}

// The facts the lowering hands config.Resolve for GPT-OSS are the facts SGLang derives for the same checkpoint
// (the oracle's case gptoss-b200-tp8): the MXFP4 quantization method and the attention sinks included.
func TestModelFactsOfGptOssMatchTheOracle(t *testing.T) {
	b, err := testgz.ReadFile("../config/testdata/serverargs.json")
	if err != nil {
		t.Fatal(err)
	}
	var d struct {
		Cases []struct {
			Name       string            `json:"name"`
			ModelFacts config.ModelFacts `json:"model_facts"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(b, &d); err != nil {
		t.Fatal(err)
	}
	var want config.ModelFacts
	found := false
	for _, c := range d.Cases {
		if c.Name == "gptoss-b200-tp8" {
			want, found = c.ModelFacts, true
		}
	}
	if !found {
		t.Fatal("the oracle has no case gptoss-b200-tp8")
	}
	got, err := ModelFactsOf(catalogGraph(t, "gpt-oss-120b"))
	if err != nil {
		t.Fatal(err)
	}
	got.HiddenSize, want.HiddenSize = nil, nil
	if len(got.MixedPrecisionMoEQuantAlgos) == 0 && len(want.MixedPrecisionMoEQuantAlgos) == 0 {
		got.MixedPrecisionMoEQuantAlgos, want.MixedPrecisionMoEQuantAlgos = nil, nil
	}
	if len(got.QuantWeightBlockSize) == 0 && len(want.QuantWeightBlockSize) == 0 {
		got.QuantWeightBlockSize, want.QuantWeightBlockSize = nil, nil
	}
	if !reflect.DeepEqual(got, want) {
		gj, _ := json.Marshal(got)
		wj, _ := json.Marshal(want)
		t.Errorf("gpt-oss-120b: facts %s, SGLang derives %s", gj, wj)
	}
}

// The nightly serves GPT-OSS with EAGLE3 and a separate draft checkpoint (variant "MXFP4+Parsers+EAGLE3"; the
// draft path is a named substitution, lmsys/EAGLE3-gpt-oss-120b-bf16). Resolution is the oracle's (config
// TestResolveAgainstSGLang, cases gptoss-*-eagle3*): the draft revision resolves at "main", at most 48 requests
// run, and the speculative runner follows the target's. It was refused as an unmodelled separate draft before.
func TestGptOssEagle3WithASeparateDraftLowers(t *testing.T) {
	block := "context_length: 32768\nmem_fraction_static: 0.85\nspeculative_algorithm: EAGLE3\nspeculative_draft_model_path: lmsys/EAGLE3-gpt-oss-120b-bf16\n" +
		"speculative_num_steps: 3\nspeculative_eagle_topk: 1\nspeculative_num_draft_tokens: 4\n"
	for _, chip := range []string{"b200", "h200"} {
		in := PoolInput{Deployment: pool(t, 8, block), Model: catalogGraph(t, "gpt-oss-120b"), Chip: chipFile(t, chip)}
		res, err := Resolve(in)
		if err != nil {
			t.Fatalf("%s: %v", chip, err)
		}
		a := res.Args
		if a.SpeculativeDraftModelRevision == nil || *a.SpeculativeDraftModelRevision != "main" || *a.MaxRunningRequests != 48 {
			t.Errorf("%s: draft revision %v, max running requests %d", chip, a.SpeculativeDraftModelRevision, *a.MaxRunningRequests)
		}
		low, err := Pool(in)
		if err != nil {
			t.Fatalf("%s: %v", chip, err)
		}
		if low.Plan.Drafts.Chain != 3 {
			t.Errorf("%s: draft chain %d, want 3", chip, low.Plan.Drafts.Chain)
		}
	}
}

// The attention sinks and the backend that runs them are not priced as such: the plan says so in a note on every
// GPT-OSS pool, naming the backend, so a Result states the transfer. A model without sinks carries no such note.
func TestGptOssNamesItsSinkAttentionTransfer(t *testing.T) {
	noteOf := func(graph, chip string) (string, bool) {
		low, err := Pool(PoolInput{Deployment: pool(t, 8, "context_length: 32768\nmem_fraction_static: 0.85\n"), Model: catalogGraph(t, graph), Chip: chipFile(t, chip)})
		if err != nil {
			t.Fatalf("%s on %s: %v", graph, chip, err)
		}
		for _, n := range low.Notes {
			if n.Name == "attention_sinks" {
				return n.Value, true
			}
		}
		return "", false
	}
	for chip, want := range map[string]string{"b200": "trtllm_mha", "h200": "fa3"} {
		if v, ok := noteOf("gpt-oss-120b", chip); !ok || v != want {
			t.Errorf("gpt-oss-120b on %s: attention_sinks note %q (present %v), want %q", chip, v, ok, want)
		}
	}
	if _, ok := noteOf("deepseek-r1-0528", "h200"); ok {
		t.Error("deepseek-r1-0528 states a sink-attention transfer it does not have")
	}
}
