package sim

import (
	"math"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// vllmEngine is a vLLM v0.33.0 engine of the given block pool and request bound at a fixed step price.
func vllmEngine(t *testing.T, maxSeqs, blocks int, priceUs int64) *vllm.Engine {
	t.Helper()
	src := "block_size: 16\nmax_num_seqs: " + itoa(maxSeqs) + "\nmax_num_batched_tokens: 512\nmax_model_len: 512\nnum_gpu_blocks: " +
		itoa(blocks) + "\nuse_v2_model_runner: false\nasync_scheduling: true\npipeline_parallel_size: 1\n"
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

func itoa(n int) string { return strings.TrimSpace(strings.Replace(yamlInt(n), "\n", "", -1)) }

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
		if direct != want {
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
