package sim

import (
	"math"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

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
		chunks, cerr := r.ChunksPrompts()
		t.Logf("chunks done")
		depth, derr := r.InFlight()
		t.Logf("sglang mixed=%v: chunks prompts %v (%v), batches in flight %d (%v)", mixed, chunks, cerr, depth, derr)
		if cerr != nil || derr != nil || depth < 1 {
			t.Errorf("mixed=%v: ChunksPrompts %v, %v; InFlight %d, %v", mixed, chunks, cerr, depth, derr)
		}
	}
}

// ctxPriced prices a step by its tokens and by the context its requests carry, as a kernel does.
type ctxPriced struct{ base, perTok, perCtx float64 }

func (p ctxPriced) StepTime(b engine.Batch) engine.Duration {
	ctx := 0
	for _, r := range b.Reqs {
		ctx += r.Computed
	}
	return engine.Duration(p.base + p.perTok*float64(b.Tokens()) + p.perCtx*float64(ctx))
}

func within(got, lo, hi float64) bool { return got >= lo && got <= hi }

// The step price is the engine's own: a decode-only step is priced for its decodes and their context, a
// mixed step adds the prompt's tokens, and a prompt with a cached prefix adds the context it reads.
func TestStepPricerReadsTheEnginesOwnPrice(t *testing.T) {
	const base, perTok, perCtx = 2000.0, 20.0, 3.0
	e := pricedEngine(t, 400, ctxPriced{base, perTok, perCtx})
	sp, err := NewStepPricer(e)
	if err != nil {
		t.Fatal(err)
	}
	us := func(decoding, dctx, ptok, pctx int) float64 {
		s, err := sp.StepSeconds(decoding, dctx, ptok, pctx)
		if err != nil {
			t.Fatalf("(%d, %d, %d, %d): %v", decoding, dctx, ptok, pctx, err)
		}
		return s * 1e6
	}
	// Decode only: 8 decodes of context 100, to within the few tokens a decode is past its prompt.
	dec := us(8, 100, 0, 0)
	if lo, hi := base+perTok*8+perCtx*8*96, base+perTok*8+perCtx*8*108; !within(dec, lo, hi) {
		t.Errorf("decode-only step %.0f us, want between %.0f and %.0f", dec, lo, hi)
	}
	// A prompt of 100 tokens beside them adds its tokens and (no prefix) no context.
	mixed := us(8, 100, 100, 0)
	if d := mixed - dec; !within(d, perTok*100-perCtx*40, perTok*100+perCtx*40) {
		t.Errorf("a 100-token prompt added %.0f us, want about %.0f", d, perTok*100)
	}
	// With 64 tokens of prior context, held by the cache in whole blocks of 16, the prompt reads it.
	prefixed := us(8, 100, 100, 64) - mixed
	if !within(prefixed, perCtx*48, perCtx*80) {
		t.Errorf("64 tokens of prefix context added %.0f us, want about %.0f", prefixed, perCtx*64)
	}
	// No decodes: the prefill-only step.
	only := us(0, 0, 100, 0)
	if !within(only, base+perTok*100-1, base+perTok*100+1) {
		t.Errorf("prefill-only step %.0f us, want %.0f", only, base+perTok*100)
	}
	if _, err := sp.StepSeconds(0, 0, 0, 0); err == nil {
		t.Error("an empty step was priced")
	}
}

// Once the scheduler has formed one step, the engine's price of any other shape of the same kind is
// asked of the twin directly, at exactly the shape asked (the scheduler's own step carries the
// context a request happens to have reached, a few tokens off), and a prompt longer than any the
// scheduler has formed is still put to it, which refuses what the engine's context cannot hold.
func TestStepPricerPricesAskedShapesExactlyAfterOneStep(t *testing.T) {
	const base, perTok, perCtx = 2000.0, 20.0, 3.0
	e := pricedEngine(t, 400, ctxPriced{base, perTok, perCtx})
	sp, err := NewStepPricer(e)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := sp.StepSecondsPacked(8, 100, 1, 100, 0); err != nil {
		t.Fatal(err)
	}
	s, err := sp.StepSecondsPacked(6, 200, 2, 64, 32)
	if err != nil {
		t.Fatal(err)
	}
	want := base + perTok*float64(6+2*64) + perCtx*float64(6*200+2*32)
	if got := s * 1e6; math.Abs(got-want) > 1e-6 {
		t.Errorf("a step of 6 decodes at context 200 and 2 prompts of 64 after 32: %.3f us, want exactly %.3f", got, want)
	}
	if _, err := sp.StepSecondsPacked(8, 100, 1, 1<<20, 0); err == nil {
		t.Error("a prompt far longer than any formed was priced without the scheduler's refusal")
	}
}

// The direct price and the scheduler-formed price of one shape agree to within 1e-3. They are not
// equal: the scheduler's step carries the context each request has reached (a token or two off the
// one asked), and the direct one the context asked. estimate is an approximate form, and the
// deviation is of that order; the error against replay does not change.
func TestStepPricerDirectAndSchedulerPricesAgree(t *testing.T) {
	const base, perTok, perCtx = 2000.0, 20.0, 0.1
	price := ctxPriced{base, perTok, perCtx}
	shapes := [][5]int{{8, 100, 1, 100, 0}, {6, 200, 2, 64, 32}, {4, 150, 0, 0, 0}, {0, 0, 1, 90, 0}, {8, 120, 1, 80, 16}}
	warm, err := NewStepPricer(pricedEngine(t, 400, price))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := warm.StepSecondsPacked(8, 100, 1, 100, 0); err != nil {
		t.Fatal(err)
	}
	for _, s := range shapes {
		cold, err := NewStepPricer(pricedEngine(t, 400, price))
		if err != nil {
			t.Fatal(err)
		}
		a, err := cold.StepSecondsPacked(s[0], s[1], s[2], s[3], s[4])
		if err != nil {
			t.Fatalf("scheduler-formed %v: %v", s, err)
		}
		b, err := warm.StepSecondsPacked(s[0], s[1], s[2], s[3], s[4])
		if err != nil {
			t.Fatalf("direct %v: %v", s, err)
		}
		if math.Abs(a-b) > 1e-3*a {
			t.Errorf("shape %v: scheduler-formed %.1f us, direct %.1f us, more than 1e-3 apart", s, a*1e6, b*1e6)
		}
	}
}

// The scheduler's own answers about how it packs and how far ahead it forms steps: the vLLM engine chunks a prompt that
// does not fit and forms the step after the one in flight (two batches in flight); a test engine with one batch in flight
// and no chunking states neither.
func TestPrefillRuleStatesPackingAndBatchesInFlight(t *testing.T) {
	e := pricedEngine(t, 400, ctxPriced{2000, 20, 1})
	r, err := NewPrefillRule(e)
	if err != nil {
		t.Fatal(err)
	}
	chunks, err := r.ChunksPrompts()
	if err != nil {
		t.Fatalf("ChunksPrompts: %v", err)
	}
	depth, err := r.InFlight()
	if err != nil {
		t.Fatalf("InFlight: %v", err)
	}
	t.Logf("vllm test engine: chunks prompts %v, batches in flight %d", chunks, depth)
	if depth < 1 || depth > 2 {
		t.Errorf("batches in flight %d, want 1 or 2", depth)
	}
}

// A shape-priced engine's step price is a pure function of its requests' shapes: the same shapes under other ids
// and in another order price the same, which is what lets a model that makes up a step price it without the scheduler.
func TestAShapePricedEnginePricesByShapeAlone(t *testing.T) {
	e := pricedEngine(t, 400, ctxPriced{2000, 20, 3})
	var sp engine.ShapePriced = e
	if !sp.PricedByShape() {
		t.Fatal("the vLLM engine states no shape-priced step")
	}
	a := engine.Batch{Reqs: []engine.Scheduled{{ID: "x", Tokens: 1, Computed: 99, PromptLen: 96}, {ID: "y", Tokens: 64, Computed: 0, PromptLen: 64}}}
	b := engine.Batch{Reqs: []engine.Scheduled{{ID: "q", Tokens: 64, Computed: 0, PromptLen: 64}, {ID: "p", Tokens: 1, Computed: 99, PromptLen: 96}}}
	if e.StepTime(a) != e.StepTime(b) {
		t.Errorf("the same shapes under other ids and order price %d and %d", e.StepTime(a), e.StepTime(b))
	}
}

// A step that holds more tokens than the pool is refused at once, naming the pool, instead of after the twin has spent its probe
// budget trying to bring the requests into decode.
func TestStepPriceRefusesAStepLargerThanThePoolAtOnce(t *testing.T) {
	sp, err := NewStepPricer(sglangEngine(t, 2000, 16, 100))
	if err != nil {
		t.Fatal(err)
	}
	_, err = sp.StepSecondsPacked(8, 500, 0, 0, 0)
	if err == nil || !strings.Contains(err.Error(), "KV pool") {
		t.Fatalf("8 requests at a context of 500 in a pool of 2000 tokens: %v, want a refusal naming the KV pool", err)
	}
}

// The decoding requests a step price is read with are prefilled one after another, and the first must not finish before the last is
// in decode: a regression guard on a small chunk and a long context (the case that failed is a vLLM data-parallel group of 128
// requests at a context of 8704 prefilled 512 tokens a step, vLLM CI id 60610256679852178, which now takes the reduced form).
func TestStepPriceKeepsEarlyDecodersDecodingWhileTheLaterOnesPrefill(t *testing.T) {
	chunk := 16
	cfg := sglangConfig(200000, 16)
	cfg.ChunkedPrefillSize, cfg.MaxPrefillTokens = &chunk, 16
	cfg.MaxContextLen, cfg.MaxReqLen, cfg.MaxReqInputLen = 8192, 8192, 8192
	sp, err := NewStepPricer(sglangPricedEngine(t, cfg, sglangPricer100{}))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := sp.StepSecondsPacked(8, 1000, 0, 0, 0); err != nil {
		t.Fatalf("eight requests decoding at a context of 1000 with a chunk of 16 tokens: %v", err)
	}
}

type sglangPricer100 struct{}

func (sglangPricer100) StepTime(engine.Batch) engine.Duration { return 100 }

// A cache holds a prefix in whole blocks, so a prompt asked after a prior context that ends inside a
// block prefills the rest of that block too: the engine schedules more prompt tokens than asked. The
// pricer measures what the engine computes of such a prompt on a lone request and prices the step the
// scheduler forms, rather than refusing it as a prefix the cache does not hold.
func TestStepPricerPricesAPromptWhosePrefixEndsInsideABlock(t *testing.T) {
	const base, perTok, perCtx = 2000.0, 20.0, 3.0
	e := pricedEngineOf(t, "block_size: 512\nmax_num_seqs: 12\nmax_num_batched_tokens: 2048\nmax_model_len: 8192\nnum_gpu_blocks: 200"+
		"\nuse_v2_model_runner: false\nasync_scheduling: true\npipeline_parallel_size: 1\n", ctxPriced{base, perTok, perCtx})
	sp, err := NewStepPricer(e)
	if err != nil {
		t.Fatal(err)
	}
	// 3 prompt tokens after 1,000 cached: the cache holds 512 (one whole block), so the step prefills
	// the other 488 and the 3 asked.
	s, err := sp.StepSecondsPacked(4, 300, 1, 3, 1000)
	if err != nil {
		t.Fatalf("a prompt whose prefix ends inside a block was refused: %v", err)
	}
	us := s * 1e6
	if lo := base + perTok*float64(4+491); us < lo {
		t.Errorf("the step is priced at %.0f us, below the %.0f us of the tokens the engine prefills", us, lo)
	}
}

type countPriced struct{ calls *int }

func (c countPriced) StepTime(engine.Batch) engine.Duration { *c.calls++; return 100 }

// A step the engine cannot hold at once (more decoding requests than its request bound) is refused after one longer try, not
// after every longer output the retry loop can build: each retry builds as many requests again, with eight times the tokens, to fail
// the same way. An InferenceX trace replay with 8192 clients built 15 GB of probes this way and ran for over half an hour.
func TestStepPriceDoesNotLengthenTheOutputOfAStepTheEngineCannotHold(t *testing.T) {
	calls := 0
	e := pricedEngineOf(t, "block_size: 16\nmax_num_seqs: 12\nmax_num_batched_tokens: 512\nmax_model_len: 200000\nnum_gpu_blocks: 40000\n"+
		"use_v2_model_runner: false\nasync_scheduling: true\npipeline_parallel_size: 1\n", countPriced{&calls}) // a request bound of 12
	sp, err := NewStepPricer(e)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := sp.StepSecondsPacked(64, 200, 0, 0, 0); err == nil {
		t.Fatal("64 requests decoding at once on an engine that runs 12: want a refusal")
	}
	// Two tries (the output it starts with and eight times that) step the probe about 15000 times; every output up to 131072 tokens,
	// about 215000.
	if calls > 40000 {
		t.Errorf("the refusal took %d priced steps: the retry loop lengthened the output past the point where it brought no more requests into decode", calls)
	}
}
