package sim

import "testing"

func prefillOf(t *testing.T, r interface {
	PrefillTokens(int, []int) (int, error)
}, decoding int, waiting ...int) int {
	t.Helper()
	n, err := r.PrefillTokens(decoding, waiting)
	if err != nil {
		t.Fatal(err)
	}
	return n
}

// vLLM's scheduler fills the budget the decoding requests leave with the waiting prompts, in turn,
// and the step carries both.
func TestPrefillRuleOfVLLMFillsTheBudgetTheDecodesLeave(t *testing.T) {
	r, err := NewPrefillRule(vllmEngine(t, 256, 4096, 100)) // max_num_batched_tokens 512
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		decoding int
		waiting  []int
		want     int
	}{
		{0, []int{100, 100, 100}, 300}, // all fit
		{0, []int{300, 300}, 512},      // the budget, one chunked
		{100, []int{300, 300}, 412},    // 512 minus a decode token each
		{200, []int{100}, 100},         // a short prompt takes only itself
		{250, []int{300}, 262},         // what 250 decodes leave
	} {
		if got := prefillOf(t, r, tc.decoding, tc.waiting...); got != tc.want {
			t.Errorf("decoding %d, waiting %v: %d prompt tokens, want %d", tc.decoding, tc.waiting, got, tc.want)
		}
	}
	if mixes, err := r.MixesDecode(); err != nil || !mixes {
		t.Errorf("vLLM chunked prefill carries the decoding requests with the prompt: %v, %v", mixes, err)
	}
}

// SGLang runs prefill and decode as separate steps unless mixed chunking is on, and fills a prefill step
// up to its prefill budget (the chunk size here) whatever is decoding.
func TestPrefillRuleOfSGLangSeparatesPrefillFromDecodeUnlessMixed(t *testing.T) {
	for _, mixed := range []bool{false, true} {
		cfg := sglangConfig(200000, 64)
		cfg.IsMixedChunk = mixed
		r, err := NewPrefillRule(sglangEngineOf(t, cfg, 100))
		if err != nil {
			t.Fatal(err)
		}
		if got := prefillOf(t, r, 8, 100, 100, 100); got != 300 {
			t.Errorf("mixed=%v: three 100-token prompts beside 8 decodes: %d prompt tokens, want 300", mixed, got)
		}
		// Two long prompts fill the chunk; with mixed chunking the 8 decodes take their tokens from
		// it, and the remainder is cut to a whole page (16 tokens): 512 - 8 = 504 -> 496.
		want := 512
		if mixed {
			want = 496
		}
		if got := prefillOf(t, r, 8, 400, 400); got != want {
			t.Errorf("mixed=%v: two 400-token prompts: %d prompt tokens, want %d", mixed, got, want)
		}
		got, err := r.MixesDecode()
		if err != nil || got != mixed {
			t.Errorf("mixed=%v: MixesDecode = %v, %v", mixed, got, err)
		}
	}
}
