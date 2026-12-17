// Original to blis-vllm.

package lowering

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

	vllmrules "github.com/inference-sim/inference-sim/engines/vllm/core/rulepack"
)

// vLLM builds gpt-oss's token embedding as a VocabParallelEmbedding over the tensor-parallel group
// (vllm/model_executor/models/gpt_oss.py:473-477@3b3ffc97, on the first pipeline stage): each rank holds a row shard of the table and the
// partial rows are all-reduced, so the reduction runs exactly when the group is wider than one rank. The
// catalog graph states the lookup and its reduction; this holds vLLM's plan to that rule at every width
// gpt-oss runs at, and to the table's row sharding.
func TestGptOssEmbeddingIsVocabularyParallelAsVLLMBuildsIt(t *testing.T) {
	g, err := data.Model("gpt-oss-120b")
	if err != nil {
		t.Fatal(err)
	}
	if len(g.Embedding) != 2 || g.Embedding[0].Role != "embed_tokens" || g.Embedding[1].Role != "embed_out" {
		t.Fatalf("gpt-oss-120b states no embedding lookup and reduction: %+v", g.Embedding)
	}
	if got := g.Embedding[0].Shard.Effective(); got != "rows" {
		t.Errorf("the embedding table is sharded by %q, want rows (one vocabulary shard a rank)", got)
	}
	s := shardingOf(vllmrules.Lookup(rulesVersion), g)
	for _, tp := range []int{1, 2, 4, 8} {
		lay := layout{TP: tp, DP: 1, ExpertWidth: 1, MoEGroupWidth: 1}
		runs, err := collectiveRuns(lay, s, s, g, g.Speculator, nil, g.LayerKinds)
		if err != nil {
			t.Fatalf("tp %d: %v", tp, err)
		}
		found := false
		for _, r := range runs {
			if r.Section == plan.SectionEmbedding && r.Role == "embed_out" {
				found = true
				if r.Runs != (tp > 1) {
					t.Errorf("tp %d: the embedding all-reduce runs = %t, want %t", tp, r.Runs, tp > 1)
				}
			}
		}
		if !found {
			t.Errorf("tp %d: the plan states no decision for the embedding all-reduce", tp)
		}
	}
}
