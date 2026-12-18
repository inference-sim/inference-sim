package sim

import (
	"math"
	"reflect"
	"strings"
	"testing"

	blissglang "github.com/inference-sim/inference-sim/engines/sglang"
	"github.com/inference-sim/inference-sim/engines/sglang/core/sched"
	"github.com/inference-sim/inference-sim/engines/sglang/core/sglang"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// sglangEngine is an SGLang scheduler with a pool of the given tokens and running bound, at a fixed
// step price.
func sglangEngine(t *testing.T, poolTokens, maxRunning int, priceUs int64) *sglang.Engine {
	t.Helper()
	return sglangEngineOf(t, sglangConfig(poolTokens, maxRunning), priceUs)
}

func sglangEngineOf(t *testing.T, cfg sched.Config, priceUs int64) *sglang.Engine {
	t.Helper()
	list, err := blissglang.Fields()
	if err != nil {
		t.Fatal(err)
	}
	e, err := sglang.New(cfg, sglang.FixedPricer(priceUs), list)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func sglangPricedEngine(t *testing.T, cfg sched.Config, p sglang.Pricer) *sglang.Engine {
	t.Helper()
	list, err := blissglang.Fields()
	if err != nil {
		t.Fatal(err)
	}
	e, err := sglang.New(cfg, p, list)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func sglangConfig(poolTokens, maxRunning int) sched.Config {
	chunk := 512
	return sched.Config{PageSize: 16, MaxTotalNumTokens: poolTokens, ReqPoolSize: 64, MaxContextLen: 1024, VocabSize: 128,
		TreeCache: "UnifiedRadixCache", Allocator: "TokenToKVPoolAllocator", Policy: "fcfs", RadixEvictionPolicy: "lru",
		EOSTokenIDs: []int64{100}, MaxRunningRequests: maxRunning, PPMaxMicroBatchSize: maxRunning, PPSize: 1,
		MaxPrefillTokens: 2048, ChunkedPrefillSize: &chunk, MaxReqLen: 1024, MaxReqInputLen: 1024, ClipMaxNewTokens: 256,
		NewTokenRatio: sched.NewTokenRatioConfig{Init: 0.7, Min: 0.1, Decay: 0.001}, EnableOverlap: true, RetractDecodeSteps: 20}
}

func sglangTwinSummary(t *testing.T, e *sglang.Engine, l engine.ClosedLoad, early bool) engine.ScheduleSummary {
	t.Helper()
	tw, err := e.StubTwin()
	if err != nil {
		t.Fatal(err)
	}
	s, err := summarizeSchedule(tw, l, early)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// A pool that holds every running request runs the request bound with the rest waiting.
func TestSGLangSummaryRequestBound(t *testing.T) {
	l := engine.ClosedLoad{Clients: 12, Requests: 120, PromptTokens: []int{100}, OutputTokens: []int{150}}
	s := sglangTwinSummary(t, sglangEngine(t, 200000, 8, 100), l, true)
	if math.Abs(s.Running-8) > 0.5 || s.PreemptionsPer != 0 {
		t.Errorf("summary %+v, want about 8 running and no retraction", s)
	}
}

// The summary does not depend on the step price.
func TestSGLangSummaryDoesNotDependOnTheStepPrice(t *testing.T) {
	l := engine.ClosedLoad{Clients: 12, Requests: 96, PromptTokens: []int{100, 140}, OutputTokens: []int{150, 90}}
	want := sglangTwinSummary(t, sglangEngine(t, 20000, 8, 100), l, false)
	for _, price := range []int64{9, 4000} {
		if got := sglangTwinSummary(t, sglangEngine(t, 20000, 8, price), l, false); !reflect.DeepEqual(got, want) {
			t.Errorf("price %d us: %+v, want %+v", price, got, want)
		}
	}
}

// The closed-form guard against the SGLang scheduler it stands for, on both sides of its boundary.
func TestSGLangClosedFormGuardAgreesWithTheTwin(t *testing.T) {
	l := engine.ClosedLoad{Clients: 12, Requests: 96, PromptTokens: []int{100}, OutputTokens: []int{150}}
	accepted, declinedBound := 0, 0
	sawAccept := false
	for _, pool := range []int{2000, 4000, 6000, 9000, 12000, 16000, 24000, 48000, 200000} {
		e := sglangEngine(t, pool, 8, 100)
		cf, ok := e.ClosedFormSummary(l)
		if sawAccept && !ok {
			t.Errorf("a pool of %d tokens declined after a smaller pool was accepted", pool)
		}
		twin := sglangTwinSummary(t, e, l, false)
		if !ok {
			if twin.PreemptionsPer > 0 || twin.Running < 7.5 {
				declinedBound++
			}
			continue
		}
		sawAccept = true
		accepted++
		if twin.PreemptionsPer != 0 || math.Abs(twin.Running-cf.Running) > 0.02*cf.Running || math.Abs(twin.Waiting-cf.Waiting) > 1 {
			t.Errorf("pool %d: closed form %+v, twin %+v", pool, cf, twin)
		}
	}
	if accepted == 0 || declinedBound == 0 {
		t.Errorf("the sweep did not reach both sides: %d accepted, %d declined where a cap binds", accepted, declinedBound)
	}
}

// A disaggregated node declines both forms; a colocated one is summarized through SummarizeEngine.
func TestSGLangSummarizeEngine(t *testing.T) {
	l := engine.ClosedLoad{Clients: 12, Requests: 96, PromptTokens: []int{100}, OutputTokens: []int{150}}
	s, err := SummarizeEngine(sglangEngine(t, 200000, 8, 100), l)
	if err != nil || !s.ClosedForm || s.Running != 8 {
		t.Errorf("roomy pool: %+v, %v", s, err)
	}
}

// An SGLang engine that does not mix prefill with decode prices a prompt's step as the prefill-only
// step, and a decode-only step as its decodes with their context.
func TestStepPricerOfSGLangPricesPrefillAndDecodeSeparately(t *testing.T) {
	const base, perTok, perCtx = 2000.0, 20.0, 3.0
	sp, err := NewStepPricer(sglangPricedEngine(t, sglangConfig(200000, 64), ctxPriced{base, perTok, perCtx}))
	if err != nil {
		t.Fatal(err)
	}
	dec, err := sp.StepSeconds(8, 100, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if us := dec * 1e6; !within(us, base+perTok*8+perCtx*8*96, base+perTok*8+perCtx*8*110) {
		t.Errorf("decode-only step %.0f us", us)
	}
	pre, err := sp.StepSeconds(8, 100, 100, 0)
	if err != nil {
		t.Fatal(err)
	}
	if us := pre * 1e6; !within(us, base+perTok*100-1, base+perTok*100+1) {
		t.Errorf("a prompt beside 8 decodes priced %.0f us, want the prefill-only step %.0f", us, base+perTok*100)
	}
}

// A step as large as the engine's chunk is asked for as several prompts: one prompt that long, with its
// prior context, is longer than the context length and is refused or cut and the error names the context length, while the same tokens packed
// in prompts that fit are priced for what they carry, with and without prior context.
func TestStepPricerPacksPromptsLongerThanTheContextLength(t *testing.T) {
	cfg := sglangConfig(400000, 64)
	chunk := 8192
	cfg.ChunkedPrefillSize, cfg.MaxPrefillTokens = &chunk, 16384
	cfg.MaxContextLen, cfg.MaxReqLen, cfg.MaxReqInputLen = 8192, 8192, 8192
	cfg.ReqPoolSize = 128
	const base, perTok, perCtx = 2000.0, 20.0, 3.0
	sp, err := NewStepPricer(sglangPricedEngine(t, cfg, ctxPriced{base, perTok, perCtx}))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := sp.StepSeconds(0, 0, 8192, 512); err == nil || !strings.Contains(err.Error(), "context length") {
		t.Errorf("one 8,704-token prompt in an 8,192-token context: %v, want an error naming the context length", err)
	}
	for _, ctx := range []int{0, 512} {
		s, err := sp.StepSecondsPacked(0, 0, 8, 1024, ctx)
		if err != nil {
			t.Fatalf("eight prompts of 1,024 tokens with %d tokens of prior context: %v", ctx, err)
		}
		want := base + perTok*8*1024 + perCtx*float64(8*ctx)
		if us := s * 1e6; !within(us, want*0.99, want*1.01) {
			t.Errorf("prior context %d: %.0f us, want about %.0f", ctx, us, want)
		}
	}
}

// A static batch like the nightly runs (16 clients of 8,192-token prompts and 512 outputs, a pool of 403,328
// tokens, a request bound of 4,096) is bound by nothing, and the closed form says so without a run; a
// pool that cannot hold the clients' context declines and says what it declined on.
func TestSGLangClosedFormOfAStaticBatchAndItsRefusals(t *testing.T) {
	cfg := sglangConfig(403328, 4096)
	cfg.PageSize, cfg.MaxContextLen, cfg.MaxReqLen, cfg.MaxReqInputLen, cfg.ReqPoolSize = 1, 32768, 32768, 32768, 4096
	e := sglangEngineOf(t, cfg, 100)
	l := engine.ClosedLoad{Clients: 16, Requests: 48, PromptTokens: []int{8192}, OutputTokens: []int{512}}
	s, err := SummarizeEngine(e, l)
	if err != nil || !s.ClosedForm || s.Running != 16 || s.Waiting != 0 || s.Declined != "" {
		t.Fatalf("static batch: %+v (%v), want the closed form with 16 running", s, err)
	}
	cfg.MaxTotalNumTokens = 100000
	small := sglangEngineOf(t, cfg, 100)
	s, err = SummarizeEngine(small, l)
	if err != nil || s.ClosedForm || s.Declined == "" || !strings.Contains(s.Declined, "pool of 100000 tokens") {
		t.Fatalf("a pool that cannot hold the batch: %+v (%v), want a run that says what the closed form declined on", s, err)
	}
	cfg.MaxTotalNumTokens, cfg.MaxContextLen = 403328, 8192
	short := sglangEngineOf(t, cfg, 100)
	if why := short.ClosedFormRefusal(l); !strings.Contains(why, "context length 8192") {
		t.Errorf("a request longer than the context length: declined on %q", why)
	}
}

// SGLang's disaggregation_mode of a colocated server is the string "null" (server_args), not empty: it is
// not a disaggregated pair, and the closed form must not decline on it.
func TestSGLangClosedFormDoesNotTreatNullDisaggregationAsAPair(t *testing.T) {
	l := engine.ClosedLoad{Clients: 12, Requests: 96, PromptTokens: []int{100}, OutputTokens: []int{150}}
	for _, mode := range []string{"", "null"} {
		cfg := sglangConfig(200000, 8)
		cfg.DisaggregationMode = mode
		s, err := SummarizeEngine(sglangEngineOf(t, cfg, 100), l)
		if err != nil || !s.ClosedForm {
			t.Errorf("disaggregation_mode %q: %+v (%v), want the closed form", mode, s, err)
		}
	}
}

// A recurrent-state (hybrid) model is bound by nothing when its state pool holds every running request's
// slots with the engine's tracking and checkpoint slots, as its token pool must. The guard against the twin
// on both sides of that boundary: accepted pools run the bound with no failure; the declined sizes include
// ones where the engine cannot allocate a request slot (the summary reports that as an error, not a crash).
func TestSGLangClosedFormCoversARecurrentStateModelWhereNoCapBinds(t *testing.T) {
	l := engine.ClosedLoad{Clients: 12, Requests: 96, PromptTokens: []int{100}, OutputTokens: []int{150}}
	accepted, declinedFailing := 0, 0
	sawAccept := false
	for _, slots := range []int{16, 24, 48, 71, 72, 100, 4000} {
		cfg := sglangConfig(200000, 8)
		cfg.Mamba = &sched.MambaConfig{ExtraBuffer: true, MambaSize: slots, PingPongSize: 2, InitialTrackingSlots: 1,
			TrackInterval: 64, StateChunkSize: 64, TreeSlotInterval: 64, PathStateCap: 4, CheckpointsLevel: 1}
		e := sglangEngineOf(t, cfg, 100)
		cf, ok := e.ClosedFormSummary(l)
		if sawAccept && !ok {
			t.Errorf("%d state slots declined after a smaller pool was accepted", slots)
		}
		tw, err := e.StubTwin()
		if err != nil {
			t.Fatal(err)
		}
		s, runErr := summarizeSchedule(tw, l, false)
		if !ok {
			if runErr != nil || s.Running < 7.5 {
				declinedFailing++
			}
			continue
		}
		sawAccept = true
		accepted++
		if runErr != nil || s.PreemptionsPer != 0 || math.Abs(s.Running-cf.Running) > 0.02*cf.Running {
			t.Errorf("%d state slots: closed form %+v, twin %+v (%v)", slots, cf, s, runErr)
		}
	}
	if accepted == 0 || declinedFailing == 0 {
		t.Errorf("the sweep did not reach both sides: %d accepted, %d declined where the engine fails or binds", accepted, declinedFailing)
	}
}
