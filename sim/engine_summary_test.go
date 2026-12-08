package sim

import (
	"math"
	"reflect"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// vllmEngine is a vLLM engine of the given block pool and request bound at a fixed step price.
func vllmEngine(t *testing.T, maxSeqs, blocks int, priceUs int64) *vllm.Engine {
	t.Helper()
	return vllmEngineWith(t, maxSeqs, blocks, priceUs, "")
}

// vllmEngineWith is vllmEngine with extra engine settings (YAML lines) appended.
func vllmEngineWith(t *testing.T, maxSeqs, blocks int, priceUs int64, extra string) *vllm.Engine {
	t.Helper()
	src := "block_size: 16\nmax_num_seqs: " + itoa(maxSeqs) + "\nmax_num_batched_tokens: 512\nmax_model_len: 512\nnum_gpu_blocks: " +
		itoa(blocks) + "\nasync_scheduling: true\npipeline_parallel_size: 1\n" + extra
	var n yaml.Node
	if err := yaml.Unmarshal([]byte(src), &n); err != nil {
		t.Fatal(err)
	}
	f := vllm.Factory{Pricer: func(engine.Spec) (vllm.Pricer, error) { return vllm.FixedPricer(priceUs), nil }}
	e, err := f.New(engine.Spec{Kind: vllm.Kind, UpstreamVersion: vllm.Version, Config: *n.Content[0]})
	if err != nil {
		t.Fatal(err)
	}
	return e.(*vllm.Engine)
}

func itoa(n int) string { return strings.TrimSpace(strings.ReplaceAll(yamlInt(n), "\n", "")) }

func yamlInt(n int) string { b, _ := yaml.Marshal(n); return string(b) }

func twinSummary(t *testing.T, e *vllm.Engine, l engine.ClosedLoad) engine.ScheduleSummary {
	t.Helper()
	twin, err := e.StubTwin()
	if err != nil {
		t.Fatal(err)
	}
	s, err := SummarizeSchedule(twin, l)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// When the KV pool never binds, the engine admits as many clients as its request bound allows and
// the rest wait: the summary is the bound and the queue behind it, with no preemption.
func TestSummarizeScheduleRequestBoundWithAPoolThatNeverBinds(t *testing.T) {
	l := engine.ClosedLoad{Clients: 12, Requests: 120, PromptTokens: []int{64, 96}, OutputTokens: []int{32, 48}}
	s := twinSummary(t, vllmEngine(t, 8, 4096, 100), l)
	if math.Abs(s.Running-8) > 0.5 || math.Abs(s.Waiting-4) > 0.5 || s.PreemptionsPer != 0 {
		t.Errorf("summary %+v, want about 8 running, 4 waiting and no preemption", s)
	}
}

// A pool too small for the request bound preempts: the running set is below the bound and
// requests are preempted. A bigger pool preempts less.
func TestSummarizeScheduleAKVBoundPoolPreemptsAndRunsFewer(t *testing.T) {
	l := engine.ClosedLoad{Clients: 12, Requests: 120, PromptTokens: []int{100}, OutputTokens: []int{150}}
	small := twinSummary(t, vllmEngine(t, 12, 40, 100), l)
	big := twinSummary(t, vllmEngine(t, 12, 400, 100), l)
	if small.PreemptionsPer <= 0 {
		t.Errorf("a pool of 40 blocks for 12 requests of 250 tokens preempted nothing: %+v", small)
	}
	if !(small.Running < big.Running) || big.PreemptionsPer >= small.PreemptionsPer {
		t.Errorf("small pool %+v, big pool %+v: want fewer running and more preemption in the small one", small, big)
	}
}

// The schedule of a closed loop with no client delay does not depend on what a step costs, which
// is why a stub price answers for the real one: the same engine at very different step prices
// summarizes identically.
func TestSummarizeScheduleDoesNotDependOnTheStepPrice(t *testing.T) {
	l := engine.ClosedLoad{Clients: 10, Requests: 100, PromptTokens: []int{80, 120, 100}, OutputTokens: []int{60, 90}}
	// The twin is priced by the engine's own stub whatever the original's price; the summary of an
	// engine run directly at another price is the same.
	want := twinSummary(t, vllmEngine(t, 6, 60, 100), l)
	for _, price := range []int64{7, 5000} {
		direct, err := SummarizeSchedule(vllmEngine(t, 6, 60, price), l)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(direct, want) {
			t.Errorf("price %d us: %+v, want %+v", price, direct, want)
		}
	}
}

// An engine whose schedule depends on more than its scheduler declines to build a twin, naming why.
func TestStubTwinRefusesAPoolWithAKVConnector(t *testing.T) {
	_, err := decoder(t, "fail").StubTwin()
	if err == nil || !strings.Contains(err.Error(), "connector") {
		t.Fatalf("StubTwin of a pool with a KV connector returned %v, want a refusal naming the connector", err)
	}
}

// A load that leaves no window is refused, not summarized from nothing.
func TestSummarizeScheduleRefusesALoadWithNoWindow(t *testing.T) {
	_, err := SummarizeSchedule(mustTwin(t, vllmEngine(t, 8, 4096, 100)), engine.ClosedLoad{Clients: 8, Requests: 8, PromptTokens: []int{50}, OutputTokens: []int{20}})
	if err == nil {
		t.Fatal("a load that sends only the first generation was summarized")
	}
}

func mustTwin(t *testing.T, e *vllm.Engine) engine.Engine {
	t.Helper()
	tw, err := e.StubTwin()
	if err != nil {
		t.Fatal(err)
	}
	return tw
}

// The closed-form guard is checked against the scheduler it stands for, on both sides of its boundary:
// wherever it says no cap can bind, a run of the twin preempts nothing and runs the bound it states;
// the pool sizes it declines include the ones where the twin does preempt; and growing the pool never
// takes a "bound by nothing" back.
func TestClosedFormGuardAgreesWithTheTwinOnBothSidesOfItsBoundary(t *testing.T) {
	l := engine.ClosedLoad{Clients: 12, Requests: 96, PromptTokens: []int{100}, OutputTokens: []int{150}}
	var declinedPreempting, accepted int
	sawAccept := false
	for _, blocks := range []int{40, 60, 90, 120, 150, 154, 156, 160, 200, 400, 4000} {
		e := vllmEngine(t, 8, blocks, 100)
		cf, ok := e.ClosedFormSummary(l)
		if sawAccept && !ok {
			t.Errorf("%d blocks declined after a smaller pool was accepted", blocks)
		}
		twin, err := summarizeSchedule(mustTwin(t, e), l, false)
		if err != nil {
			t.Fatal(err)
		}
		if !ok {
			if twin.PreemptionsPer > 0 {
				declinedPreempting++
			}
			continue
		}
		sawAccept = true
		accepted++
		if !cf.ClosedForm || twin.PreemptionsPer != 0 {
			t.Errorf("%d blocks: closed form %+v, but the twin preempted %v per request", blocks, cf, twin.PreemptionsPer)
		}
		if math.Abs(twin.Running-cf.Running) > 0.02*cf.Running || math.Abs(twin.Waiting-cf.Waiting) > 1 {
			t.Errorf("%d blocks: closed form %+v, twin %+v", blocks, cf, twin)
		}
	}
	if accepted == 0 || declinedPreempting == 0 {
		t.Errorf("the sweep did not reach both sides of the boundary: %d accepted, %d declined and preempting", accepted, declinedPreempting)
	}
	// The engine core's prefill cadence is a rule the scheduler's own test does not see: a pool the sweep
	// accepts is declined once prefill_schedule_interval holds prefills back, and accepted at interval 1.
	for _, interval := range []int{1, 4} {
		e := vllmEngineWith(t, 8, 4000, 100, "prefill_schedule_interval: "+itoa(interval)+"\n")
		if _, ok := e.ClosedFormSummary(l); ok != (interval == 1) {
			t.Errorf("prefill_schedule_interval %d: closed form accepted %v, want %v", interval, ok, interval == 1)
		}
	}
}

// The reduced form does not model the engine core's prefill cadence: a pool with prefill_schedule_interval
// above 1 states it as a limit (engine.ReducedFormLimit), so estimate names a gap; interval 1 states none.
func TestReducedFormRefusesAPrefillScheduleInterval(t *testing.T) {
	l := engine.ClosedLoad{Clients: 12, Requests: 96, PromptTokens: []int{100}, OutputTokens: []int{150}}
	for _, interval := range []int{1, 4} {
		var e engine.Engine = vllmEngineWith(t, 8, 4000, 100, "prefill_schedule_interval: "+itoa(interval)+"\n")
		lim, ok := e.(engine.ReducedFormLimit)
		if !ok {
			t.Fatal("the vLLM engine states no reduced-form limit")
		}
		why := lim.ReducedFormRefusal(l)
		if (why != "") != (interval > 1) || (interval > 1 && !strings.Contains(why, "prefill_schedule_interval")) {
			t.Errorf("prefill_schedule_interval %d: refusal %q", interval, why)
		}
	}
}

// A token budget too small for the running set's decodes, or a load the pool cannot hold, is declined.
func TestClosedFormGuardDeclinesWhatCanBind(t *testing.T) {
	l := engine.ClosedLoad{Clients: 12, Requests: 96, PromptTokens: []int{100}, OutputTokens: []int{150}}
	if _, ok := vllmEngine(t, 8, 4000, 100).ClosedFormSummary(l); !ok {
		t.Fatal("a roomy pool was declined")
	}
	big := engine.ClosedLoad{Clients: 12, Requests: 96, PromptTokens: []int{100}, OutputTokens: []int{450}}
	if _, ok := vllmEngine(t, 8, 100, 100).ClosedFormSummary(big); ok {
		t.Error("a pool of 100 blocks for 8 requests of 550 tokens was declared unbound")
	}
	if _, ok := decoder(t, "fail").ClosedFormSummary(l); ok {
		t.Error("a pool with a KV connector was declared unbound")
	}
}

// SummarizeEngine answers from the closed form where it can and from the twin where it cannot.
func TestSummarizeEngineUsesTheClosedFormOnlyWhereItHolds(t *testing.T) {
	l := engine.ClosedLoad{Clients: 12, Requests: 96, PromptTokens: []int{100}, OutputTokens: []int{150}}
	roomy, err := SummarizeEngine(vllmEngine(t, 8, 4000, 100), l)
	if err != nil || !roomy.ClosedForm || roomy.Running != 8 || roomy.Waiting != 4 {
		t.Errorf("roomy pool: %+v, %v", roomy, err)
	}
	tight, err := SummarizeEngine(vllmEngine(t, 8, 40, 100), l)
	if err != nil || tight.ClosedForm || tight.PreemptionsPer <= 0 {
		t.Errorf("tight pool: %+v, %v", tight, err)
	}
}

// The stopping rule returns what the long run does, in fewer steps, on loads with and without
// preemption.
func TestSummaryStopsEarlyAndMatchesTheLongRun(t *testing.T) {
	for _, tc := range []struct {
		name          string
		maxSeqs, blks int
		l             engine.ClosedLoad
	}{
		{"unbound", 8, 4000, engine.ClosedLoad{Clients: 12, Requests: 240, PromptTokens: []int{100, 60}, OutputTokens: []int{150, 90}}},
		{"kv-bound", 12, 40, engine.ClosedLoad{Clients: 12, Requests: 240, PromptTokens: []int{100}, OutputTokens: []int{150}}},
		{"kv-bound-mixed", 12, 60, engine.ClosedLoad{Clients: 16, Requests: 320, PromptTokens: []int{50, 150, 100}, OutputTokens: []int{40, 200}}},
	} {
		short, err := summarizeSchedule(mustTwin(t, vllmEngine(t, tc.maxSeqs, tc.blks, 100)), tc.l, true)
		if err != nil {
			t.Fatal(err)
		}
		long, err := summarizeSchedule(mustTwin(t, vllmEngine(t, tc.maxSeqs, tc.blks, 100)), tc.l, false)
		if err != nil {
			t.Fatal(err)
		}
		if short.Steps >= long.Steps {
			t.Errorf("%s: the early stop took %d steps, the long run %d", tc.name, short.Steps, long.Steps)
		}
		if math.Abs(short.Running-long.Running) > 0.03*long.Running ||
			math.Abs(short.PreemptionsPer-long.PreemptionsPer) > 0.05+0.1*long.PreemptionsPer {
			t.Errorf("%s: early %+v, long %+v", tc.name, short, long)
		}
	}
}

// tokenPriced prices a step by its tokens, as a kernel does: more for a prefill chunk than a decode.
type tokenPriced struct{ base, per float64 }

func (p tokenPriced) StepTime(b engine.Batch) engine.Duration {
	return engine.Duration(p.base + p.per*float64(b.Tokens()))
}

func pricedEngine(t *testing.T, blocks int, p vllm.Pricer) *vllm.Engine {
	t.Helper()
	return pricedEngineOf(t, "block_size: 16\nmax_num_seqs: 12\nmax_num_batched_tokens: 512\nmax_model_len: 512\nnum_gpu_blocks: "+itoa(blocks)+
		"\nasync_scheduling: true\npipeline_parallel_size: 1\n", p)
}

// pricedEngineOf is a vLLM engine of the configuration src, priced by p.
func pricedEngineOf(t *testing.T, src string, p vllm.Pricer) *vllm.Engine {
	t.Helper()
	var n yaml.Node
	if err := yaml.Unmarshal([]byte(src), &n); err != nil {
		t.Fatal(err)
	}
	f := vllm.Factory{Pricer: func(engine.Spec) (vllm.Pricer, error) { return p, nil }}
	e, err := f.New(engine.Spec{Kind: vllm.Kind, UpstreamVersion: vllm.Version, Config: *n.Content[0]})
	if err != nil {
		t.Fatal(err)
	}
	return e.(*vllm.Engine)
}

// With host delays the loop runs on the engine's own pricing: a load with delays summarizes differently
// from the same load without them on a KV-bound pool, the delays are part of the load's key, and a load
// with none still summarizes the same whatever the engine's price.
func TestSummarizeEngineWithHostDelaysUsesThePricedTwin(t *testing.T) {
	l := engine.ClosedLoad{Clients: 12, Requests: 144, PromptTokens: []int{100}, OutputTokens: []int{150}}
	e := pricedEngine(t, 40, tokenPriced{2000, 20})
	zero, err := SummarizeEngine(e, l)
	if err != nil {
		t.Fatal(err)
	}
	stub, err := SummarizeEngine(pricedEngine(t, 40, tokenPriced{50, 1}), l)
	if err != nil || !reflect.DeepEqual(stub, zero) {
		t.Errorf("a load with no delay summarized differently at another price: %+v and %+v (%v)", zero, stub, err)
	}
	d := l
	d.Host = engine.HostDelays{QueueingUs: 30000, OutputTokenUs: 400, PostDecodeUs: 5000}
	withHost, err := SummarizeEngine(e, d)
	if err != nil {
		t.Fatal(err)
	}
	if reflect.DeepEqual(withHost, zero) {
		t.Errorf("host delays of tens of milliseconds left the KV-bound summary unchanged: %+v", zero)
	}
	if l.Key() == d.Key() {
		t.Error("the load's key ignores the host delays")
	}
}
