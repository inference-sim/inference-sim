// Original to blis-vllm.

package lowering

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
)

// Under pipeline parallelism vLLM 3b3ffc97 builds the target's input embedding on the last stage
// too only when the speculator reads the target's hidden states, the drafter's class may reuse
// the target's embedding, and the target's model code asks spec_decode_needs_target_embed
// (vllm/model_executor/models/utils.py:959-972@3b3ffc97). LAW: the plan states it for exactly
// those pairs, and never at one stage. The method name alone (the rule BLIS kept before)
// put it there for DeepSeek-V4.1's DSpark, whose target builds it on the first stage alone
// (vllm/models/deepseek_v41/nvidia/model.py:961@3b3ffc97), and left it off for the MTP drafters of
// DeepSeek-V4, MiniMax-M3 and Nemotron-H, which reuse it (deepseek_v4/nvidia/mtp.py:300@3b3ffc97,
// minimax_m3/nvidia/mtp.py:146@3b3ffc97, nemotron_h_mtp.py:347@3b3ffc97).
func TestTheTargetEmbedIsOnTheLastStageWhereVLLMBuildsItForTheDrafter(t *testing.T) {
	gptOSS, err := data.Model("gpt-oss-120b")
	if err != nil {
		t.Fatal(err)
	}
	eagle3, err := data.Model("eagle3-gpt-oss-120b-bf16")
	if err != nil {
		t.Fatal(err)
	}
	spec := func(method string, n int) vllmsettings.Settings {
		return vllmsettings.Settings{CacheDType: "fp8",
			Speculative: &vllmsettings.Speculative{Method: method, NumSpecTokens: n}}
	}
	for _, c := range []struct {
		what   string
		at     where
		method string
		n      int
		want   bool
	}{
		{"DeepSeek-V4.1 DSpark: the target builds it on the first stage alone",
			where{"deepseek-v4.1-flash", "b200", "tp: 4, pp: 2, dp: 1"}, "dspark", 5, false},
		{"DeepSeek-V4 MTP reuses it", where{"deepseek-v4-pro", "b200", "tp: 4, pp: 2, dp: 1"}, "mtp", 1, true},
		{"MiniMax-M3 MTP reuses it", where{"minimax-m3", "h200", "tp: 4, pp: 2, dp: 1"}, "mtp", 1, true},
		{"Nemotron-H MTP reuses it", where{"nemotron-3-super-120b-a12b-bf16", "h200", "tp: 4, pp: 2, dp: 1"}, "mtp", 1, true},
		{"Qwen3.5 asks, but its MTP drafter has its own", where{"qwen3.5-397b-a17b", "h200", "tp: 4, pp: 2, dp: 1"}, "mtp", 1, false},
		{"GLM-5's target never asks", where{"glm-5", "h200", "tp: 4, pp: 2, dp: 1"}, "mtp", 1, false},
		{"Mistral Large 4 DSpark", where{"mistral-large-4-1t-a52b", "h200", "tp: 4, pp: 2, dp: 1"}, "dspark", 5, true},
		{"one stage", where{"minimax-m3", "h200", "tp: 8, pp: 1, dp: 1"}, "mtp", 1, false},
	} {
		l, err := tryLower(t, c.at, spec(c.method, c.n))
		if err != nil {
			t.Fatalf("%s: %v", c.what, err)
		}
		if got := l.Plan.Drafts.TargetEmbedOnLastStage; got != c.want {
			t.Errorf("%s: TargetEmbedOnLastStage %t, want %t", c.what, got, c.want)
		}
	}
	// A separate EAGLE-3 drafter of GPT-OSS, whose target asks (gpt_oss.py:473@3b3ffc97).
	l, err := tryLowerWithDraft(t, where{"gpt-oss-120b", "h200", "tp: 4, pp: 2, dp: 1"}, gptOSS, eagle3,
		vllmsettings.Settings{Speculative: &vllmsettings.Speculative{Method: "eagle3", NumSpecTokens: 3}})
	if err != nil {
		t.Fatal(err)
	}
	if !l.Plan.Drafts.TargetEmbedOnLastStage {
		t.Error("GPT-OSS with an EAGLE-3 drafter at pp 2: TargetEmbedOnLastStage false, want true")
	}
}
