// Original to blis-sglang.

package lower

import (
	"encoding/json"
	"errors"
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
// handle_model_specific_adjustments with its own message (model_hook.py:522-546), not a refusal of the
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
// GPT-OSS with EAGLE3 and a separate draft checkpoint resolves as SGLang does and its plan names that checkpoint as
// its drafter (the catalog model the draft path ends in), so the cost model grafts and prices the drafter's graph.
// The plan states the drafter's collectives and layouts under the drafter's own sharding rules, in the sections the
// cost model names them: its layers under the draft prefix (all-reduces tensor-parallel, the fc whole on every
// rank) and its embedding's all-reduce. Without the drafter's graph, or with another drafter's, the pool is refused.
func TestGptOssEagle3WithASeparateDraftLowers(t *testing.T) {
	block := "context_length: 32768\nmem_fraction_static: 0.85\nspeculative_algorithm: EAGLE3\nspeculative_draft_model_path: lmsys/EAGLE3-gpt-oss-120b-bf16\n" +
		"speculative_num_steps: 3\nspeculative_eagle_topk: 1\nspeculative_num_draft_tokens: 4\n"
	const drafter = "eagle3-gpt-oss-120b-bf16"
	for _, chip := range []string{"b200", "h200"} {
		in := PoolInput{Deployment: pool(t, 8, block), Model: catalogGraph(t, "gpt-oss-120b"), Draft: catalogGraph(t, drafter), Chip: chipFile(t, chip)}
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
		if low.Plan.Drafts.Chain != 3 || low.Drafter != drafter {
			t.Errorf("%s: draft chain %d drafter %q, want 3 and %q", chip, low.Plan.Drafts.Chain, low.Drafter, drafter)
		}
		runs := map[string]bool{}
		for _, r := range low.Plan.Collectives.Runs {
			runs[r.Section+"|"+r.Role] = r.Runs
		}
		for _, k := range []string{plan.SectionDraftEmbedding + "|eagle3_embed_out", plan.LayerSection(plan.DraftKindPrefix+"eagle3_layer") + "|attn_out",
			plan.LayerSection(plan.DraftKindPrefix+"eagle3_layer") + "|mlp_out"} {
			if run, ok := runs[k]; !ok || !run {
				t.Errorf("%s: the drafter's collective %s is stated %v (present %v), want it run at tp 8", chip, k, run, ok)
			}
		}
		fc := false
		for _, l := range low.Plan.Sharding {
			fc = fc || (l.Section == plan.LayerSection(plan.DraftKindPrefix+"eagle3_context") && l.TP == plan.TPReplicated)
		}
		if !fc {
			t.Errorf("%s: the drafter's fc is not stated whole on every rank: %+v", chip, low.Plan.Sharding)
		}
		missing := in
		missing.Draft = nil
		if _, err := Pool(missing); err == nil || !strings.Contains(err.Error(), drafter) {
			t.Errorf("%s: without the drafter's graph: err %v, want a refusal naming %s", chip, err, drafter)
		}
		other := in
		other.Draft = catalogGraph(t, "minimax-m3-eagle3")
		if _, err := Pool(other); err == nil || !strings.Contains(err.Error(), "minimax-m3-eagle3") {
			t.Errorf("%s: with another drafter's graph: err %v, want a refusal naming it", chip, err)
		}
	}
}

// The backend that runs the attention sinks is not what is priced: every GPT-OSS pool states it as a substitution
// (Lowered.Overrides, which a Result lists as its substitutions), naming the backend it resolved on the part. The
// sinks themselves are priced from the graph and are no substitution. A model without sinks states neither.
func TestGptOssStatesItsSinkAttentionBackendAsASubstitution(t *testing.T) {
	overridesOf := func(graph, chip string) map[string]plan.Override {
		low, err := Pool(PoolInput{Deployment: pool(t, 8, "context_length: 32768\nmem_fraction_static: 0.85\n"), Model: catalogGraph(t, graph), Chip: chipFile(t, chip)})
		if err != nil {
			t.Fatalf("%s on %s: %v", graph, chip, err)
		}
		out := map[string]plan.Override{}
		for _, o := range low.Overrides {
			out[o.Field] = o
		}
		return out
	}
	for chip, want := range map[string]string{"b200": "trtllm_mha", "h200": "fa3"} {
		o := overridesOf("gpt-oss-120b", chip)
		if b, ok := o["attention_backend"]; !ok || b.Requested != want || !strings.Contains(b.Resolved, "part-wide attention pair") {
			t.Errorf("gpt-oss-120b on %s: attention_backend substitution %+v (present %v), want %q priced as the part-wide pair", chip, b, ok, want)
		}
		if s, ok := o["attention_sinks"]; ok {
			t.Errorf("gpt-oss-120b on %s: states the priced sink term as a substitution %+v", chip, s)
		}
	}
	o := overridesOf("deepseek-r1-0528", "h200")
	if _, ok := o["attention_sinks"]; ok {
		t.Error("deepseek-r1-0528 states a sink term it does not have")
	}
	if _, ok := o["attention_backend"]; ok {
		t.Error("deepseek-r1-0528 states an attention-backend substitution for sinks it does not have")
	}
}

// A separate drafter's graph is held to what the plan can state for it, and every other case is refused by name:
// a drafter graph that states no speculator does not describe a drafter; a target that ships a speculator of its
// own beside a separate drafter is not lowered (which of the two drafts is not modelled); and a drafter of an
// architecture whose sharding no table states is not lowered, naming that architecture. The catalog drafter of
// the same pool lowers.
func TestGptOssEagle3DrafterRefusalsNameTheirCause(t *testing.T) {
	block := "context_length: 32768\nmem_fraction_static: 0.85\nspeculative_algorithm: EAGLE3\nspeculative_draft_model_path: lmsys/EAGLE3-gpt-oss-120b-bf16\n" +
		"speculative_num_steps: 3\nspeculative_eagle_topk: 1\nspeculative_num_draft_tokens: 4\n"
	const drafter = "eagle3-gpt-oss-120b-bf16"
	base := func() PoolInput {
		return PoolInput{Deployment: pool(t, 8, block), Model: catalogGraph(t, "gpt-oss-120b"), Draft: catalogGraph(t, drafter), Chip: chipFile(t, "b200")}
	}
	if _, err := Pool(base()); err != nil {
		t.Fatalf("the catalog drafter: %v", err)
	}
	noSpec := base()
	d := *noSpec.Draft
	d.Speculator = nil
	noSpec.Draft = &d
	if _, err := Pool(noSpec); err == nil || !strings.Contains(err.Error(), "states no speculator") {
		t.Errorf("a drafter graph without a speculator: err %v, want a refusal saying it states none", err)
	}
	beside := base()
	g := *beside.Model
	g.Speculator = beside.Draft.Speculator
	beside.Model = &g
	var nl *NotLowered
	if _, err := Pool(beside); !errors.As(err, &nl) || !strings.Contains(nl.Name, "beside the target's own speculator") {
		t.Errorf("a separate drafter beside the target's speculator: err %v, want NotLowered naming it", err)
	}
	arch := base()
	a := *arch.Draft
	a.Global.Architecture = "MistralForCausalLMEagle3"
	arch.Draft = &a
	if _, err := Pool(arch); !errors.As(err, &nl) || !strings.Contains(nl.Name, "MistralForCausalLMEagle3") {
		t.Errorf("a drafter of an architecture without sharding rules: err %v, want NotLowered naming it", err)
	}
}

// Under attention data parallelism GPT-OSS's token embedding is vocabulary-parallel over one attention group
// (VocabParallelEmbedding with use_attn_tp_group=is_dp_attention_enabled(), models/gpt_oss.py:664-669@c4af57ff), so
// its all-reduce runs over that group: with 2 groups of 4 ranks each group reduces it, and with 8 groups of one rank
// nothing is reduced. Without attention DP the group is the whole tp 8.
func TestGptOssEmbeddingReducesOverTheAttentionGroup(t *testing.T) {
	for _, c := range []struct {
		tp, dp int
		runs   bool
	}{{8, 1, true}, {4, 2, true}, {1, 8, false}} {
		d := pool(t, c.tp, "context_length: 32768\nmem_fraction_static: 0.85\n")
		d.Pools[0].Parallel.DP = c.dp
		low, err := Pool(PoolInput{Deployment: d, Model: catalogGraph(t, "gpt-oss-120b"), Chip: chipFile(t, "b200")})
		if err != nil {
			t.Fatalf("tp %d dp %d: %v", c.tp, c.dp, err)
		}
		found := false
		for _, r := range low.Plan.Collectives.Runs {
			if r.Section == plan.SectionEmbedding && r.Role == "embed_out" {
				found = true
				if r.Runs != c.runs {
					t.Errorf("tp %d dp %d: the embedding all-reduce runs %v, want %v", c.tp, c.dp, r.Runs, c.runs)
				}
			}
		}
		if !found {
			t.Errorf("tp %d dp %d: the plan states no embedding all-reduce", c.tp, c.dp)
		}
	}
}
