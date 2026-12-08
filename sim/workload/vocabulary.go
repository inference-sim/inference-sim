// Original to BLIS.

package workload

import "github.com/inference-sim/inference-sim/sim"

// FoldToVocabulary keeps a request's token ids inside a model's vocabulary of vocab ids. Synthetic
// token ids are drawn from [0, sim.MaxTokenID); a model whose vocabulary is smaller (vocab_size, a
// checkpoint fact of the catalog graph) would be handed ids its embedding table has no row for, which no
// serving engine accepts. Each id t becomes t mod vocab. The map is a function of the id alone, so equal
// prompts stay equal and a shared prefix stays shared; it draws nothing, so no stream moves. A vocabulary
// of sim.MaxTokenID or more, or none (zero), leaves every id as drawn: the request is unchanged.
//
// The fold is applied in place and is idempotent, so a prefix slice that several requests share may be
// folded once per request.
func FoldToVocabulary(req *sim.Request, vocab int) {
	if req == nil || vocab <= 0 || vocab >= sim.MaxTokenID {
		return
	}
	fold(req.InputTokens, vocab)
	fold(req.OutputTokens, vocab)
}

// FoldAllToVocabulary is FoldToVocabulary over each request.
func FoldAllToVocabulary(reqs []*sim.Request, vocab int) {
	for _, r := range reqs {
		FoldToVocabulary(r, vocab)
	}
}

func fold(ids []sim.TokenID, vocab int) {
	v := sim.TokenID(vocab)
	for i, t := range ids {
		if t >= v || t < 0 {
			ids[i] = ((t % v) + v) % v
		}
	}
}
