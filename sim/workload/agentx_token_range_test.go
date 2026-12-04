package workload

import (
	"testing"

	"github.com/inference-sim/inference-sim/sim"
)

// TestAgentXPromptsCarryOnlyTokenIDsAModelCouldHave: a prompt token indexes the model's
// embedding table, so every token of every request the replay sends (template, marker and
// content) lies in [0, sim.MaxTokenID), the range every generated request draws from. An
// engine that checks the id (SGLang's scheduler refuses one at or past the vocabulary) then
// accepts the replay's prompts for any model whose vocabulary is at least MaxTokenID.
func TestAgentXPromptsCarryOnlyTokenIDsAModelCouldHave(t *testing.T) {
	c, err := LoadAgentXCorpus("testdata/agentx/weka_v7_slice.jsonl", "", 0, true)
	if err != nil {
		t.Fatal(err)
	}
	cfg := AgentXReplayConfig{Concurrency: 4, Seed: 42, DurationUs: 600 * 1e6, GraceUs: 120 * 1e6, IdleCapUs: 10e6, MinRatio: 0, MaxRatio: 1}
	h := runAgentX(t, c, cfg, agxConformanceService)
	if len(h.issued) == 0 {
		t.Fatal("the replay sent nothing")
	}
	content := 0
	for _, is := range h.issued {
		for _, tok := range is.req.InputTokens {
			if tok < 0 || tok >= sim.MaxTokenID {
				t.Fatalf("request %s carries token id %d, outside [0, %d)", is.req.ID, tok, sim.MaxTokenID)
			}
			if tok >= agxContentBase {
				content++
			}
		}
	}
	if content == 0 {
		t.Fatal("no content token was sent, so the range was not exercised")
	}
}
