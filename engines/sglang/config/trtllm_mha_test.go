// Original to blis-sglang.

package config

import "testing"

// _mla_backend_page_constraints (overrides.py:1143-1200@c4af57ff): a TRT-LLM MHA backend named in any one
// of the four backend fields moves a page size it does not run (16, 32, 64, 128) to 64, and leaves one it
// runs. Each slot alone is checked, so a condition that needs two of them to hold fails.
func TestTrtllmMhaMovesAPageSizeItDoesNotRunToSixtyFour(t *testing.T) {
	str := func(s string) *string { return &s }
	for _, tc := range []struct {
		slot string
		set  func(*ServerArgs)
	}{
		{"attention_backend", func(a *ServerArgs) { a.AttentionBackend = str("trtllm_mha") }},
		{"decode_attention_backend", func(a *ServerArgs) { a.DecodeAttentionBackend = str("trtllm_mha") }},
		{"prefill_attention_backend", func(a *ServerArgs) { a.PrefillAttentionBackend = str("trtllm_mha") }},
		{"speculative_draft_attention_backend", func(a *ServerArgs) { a.SpeculativeDraftAttentionBackend = str("trtllm_mha") }},
	} {
		t.Run(tc.slot, func(t *testing.T) {
			for _, c := range []struct{ page, want int }{{1, 64}, {48, 64}, {16, 16}, {32, 32}, {64, 64}, {128, 128}} {
				r := passResolver(ModelFacts{}, func(a *ServerArgs) { tc.set(a); a.PageSize = i64(c.page) })
				r.mlaBackendPageConstraints()
				if got := *r.cfg.PageSize; got != c.want {
					t.Errorf("%s with page %d: resolved %d, want %d", tc.slot, c.page, got, c.want)
				}
			}
		})
	}
	// No TRT-LLM MHA backend: the page size stays.
	r := passResolver(ModelFacts{}, func(a *ServerArgs) { a.PageSize = i64(1) })
	r.mlaBackendPageConstraints()
	if *r.cfg.PageSize != 1 {
		t.Errorf("no trtllm_mha: page %d, want 1", *r.cfg.PageSize)
	}
}

// _handle_eagle_family (speculative_hook.py:1072-1282): the TRT-LLM MHA backend runs speculation at top-k 1
// only, whether it is the prefill or the decode backend.
func TestTrtllmMhaSpeculatesAtTopKOneOnly(t *testing.T) {
	const msg = "trtllm_mha backend only supports topk = 1 for speculative decoding."
	str := func(s string) *string { return &s }
	run := func(set func(*ServerArgs), topk int) *UpstreamRefusal {
		r := passResolver(ModelFacts{}, func(a *ServerArgs) {
			set(a)
			a.SpeculativeAlgorithm = str("EAGLE")
			a.SpeculativeEagleTopk, a.SpeculativeNumSteps, a.SpeculativeNumDraftTokens = i64(topk), i64(3), i64(4)
			a.PageSize = i64(1)
		})
		return refusalAt(r.handleEagleFamily)
	}
	for _, tc := range []struct {
		name string
		set  func(*ServerArgs)
	}{
		{"attention_backend", func(a *ServerArgs) { a.AttentionBackend = str("trtllm_mha") }},
		{"decode_attention_backend", func(a *ServerArgs) { a.DecodeAttentionBackend = str("trtllm_mha") }},
		{"prefill_attention_backend", func(a *ServerArgs) { a.PrefillAttentionBackend = str("trtllm_mha") }},
	} {
		if got := run(tc.set, 2); got == nil || got.Message != msg {
			t.Errorf("%s at top-k 2: %v, want the refusal %q", tc.name, got, msg)
		}
		if got := run(tc.set, 1); got != nil {
			t.Errorf("%s at top-k 1: refused: %v", tc.name, got)
		}
	}
}
