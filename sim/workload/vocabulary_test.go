// Original to BLIS.

package workload

import (
	"math/rand"
	"slices"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
)

// Synthetic prompts for a model with a small vocabulary (OPT-350m: 50272 ids; Mixtral: 32000) carry only
// ids the model's embedding table has: every id lies in [0, vocab). Two requests that share a prefix still
// share it after the fold, and a request of distinct ids is unchanged where they already fit.
func TestSyntheticTokensLieInsideTheModelsVocabulary(t *testing.T) {
	for _, vocab := range []int{50272, 32000} {
		rng := rand.New(rand.NewSource(7))
		prefix := sim.GenerateRandomTokenIDs(rng, 256)
		a := &sim.Request{InputTokens: append(slices.Clone(prefix), sim.GenerateRandomTokenIDs(rng, 64)...)}
		b := &sim.Request{InputTokens: append(slices.Clone(prefix), sim.GenerateRandomTokenIDs(rng, 64)...),
			OutputTokens: sim.GenerateRandomTokenIDs(rng, 32)}
		out := 0
		for _, id := range a.InputTokens {
			if int(id) >= vocab {
				out++
			}
		}
		if out == 0 {
			t.Fatalf("vocab %d: the draw has no id past the vocabulary, so the test checks nothing", vocab)
		}
		FoldAllToVocabulary([]*sim.Request{a, b}, vocab)
		for _, r := range []*sim.Request{a, b} {
			for _, id := range append(slices.Clone(r.InputTokens), r.OutputTokens...) {
				if id < 0 || int(id) >= vocab {
					t.Fatalf("vocab %d: id %d lies outside [0, %d)", vocab, id, vocab)
				}
			}
		}
		if !slices.Equal(a.InputTokens[:256], b.InputTokens[:256]) {
			t.Errorf("vocab %d: the shared prefix is no longer shared", vocab)
		}
	}
}

// A model whose vocabulary covers the generator's range keeps every id as drawn, so its prefix hashes,
// cache hits and Results are those of before.
func TestALargeVocabularyLeavesTheIDsAsDrawn(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	ids := sim.GenerateRandomTokenIDs(rng, 512)
	r := &sim.Request{InputTokens: slices.Clone(ids)}
	for _, vocab := range []int{0, sim.MaxTokenID, 151936} {
		FoldToVocabulary(r, vocab)
		if !slices.Equal(r.InputTokens, ids) {
			t.Fatalf("vocab %d changed the ids", vocab)
		}
	}
}
