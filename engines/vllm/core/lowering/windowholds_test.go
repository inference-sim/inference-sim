package lowering

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
)

// X3, SUB-6: the plan states how many pages a request holds in each window ring of the model, by
// the release's KV manager rule: cdiv(min(window - 1 + retained + in flight, max_model_len), block)
// + 1 (SlidingWindowSpec.max_admission_blocks_per_request). A decoding request has its drafted
// tokens in flight; the admission reservation counts the most tokens in flight at once, which is
// the concurrent batches times max_num_batched_tokens.
func TestThePlanStatesThePagesARequestHoldsInEachWindowRing(t *testing.T) {
	at := where{"deepseek-v4.1-flash", "h200", "tp: 8, pp: 1, dp: 1"}
	l := lowered(t, at, vllmsettings.Settings{})
	g, err := data.Model(at.model)
	if err != nil {
		t.Fatal(err)
	}
	rings := model.WindowRings(g)
	holds := l.Plan.Cache.WindowHolds
	if len(rings) == 0 || len(holds) != len(rings) {
		t.Fatalf("the model names %d window rings and the plan states %d holds", len(rings), len(holds))
	}
	page, maxLen := int(l.Plan.PageTokens), int(l.Plan.MaxContext)
	batches := 1
	if l.Plan.InFlight > 1 {
		batches = 2
	}
	maxInFlight := batches * int(l.Plan.Batch.Tokens)
	cdiv := func(n, b int) int { return (n + b - 1) / b }
	for i, h := range holds {
		block := h.Block
		if block < 1 {
			block = page
		}
		steady := cdiv(min(h.Window-1+1, maxLen), block) + 1
		admission := cdiv(min(h.Window-1+maxInFlight, maxLen), block) + 1
		if h.Steady != steady || h.Admission != admission || h.AdmissionRetained < h.Admission {
			t.Errorf("ring %d (window %d, block %d): holds %+v, want steady %d and admission %d", i, h.Window, h.Block, h, steady, admission)
		}
	}
}
