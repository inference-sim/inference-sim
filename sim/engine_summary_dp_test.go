package sim

import (
	"fmt"
	"math"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// internalDPGroup is a dp-rank vLLM group under the engine's own (internal) load balancer, each rank with
// its own request bound and pool, at a fixed step price.
func internalDPGroup(t *testing.T, dp, blocksPerRank int, external bool) *vllm.DPGroup {
	t.Helper()
	src := fmt.Sprintf("block_size: 16\nmax_num_seqs: 8\nmax_num_batched_tokens: 256\nmax_model_len: 512\nnum_gpu_blocks: %d\n"+
		"use_v2_model_runner: false\nasync_scheduling: true\npipeline_parallel_size: 1\nenable_prefix_caching: true\ndata_parallel_size: %d\n", blocksPerRank, dp)
	if external {
		src += "data_parallel_external_lb: true\n"
	}
	var n yaml.Node
	if err := yaml.Unmarshal([]byte(src), &n); err != nil {
		t.Fatal(err)
	}
	f := vllm.Factory{Pricer: func(engine.Spec) (vllm.Pricer, error) { return vllm.FixedPricer(100), nil }}
	eng, err := f.New(engine.Spec{Kind: vllm.Kind, UpstreamVersion: vllm.Version, Config: *n.Content[0]})
	if err != nil {
		t.Fatal(err)
	}
	g, ok := eng.(*vllm.DPGroup)
	if !ok {
		t.Fatalf("a dp=%d engine is %T, not a *DPGroup", dp, eng)
	}
	return g
}

// A roomy group runs each rank's share of the clients: the closed form states the ranks and the group, and
// the group's own scheduler (its balancer and lockstep waves) run on the twin says the same.
func TestDPGroupClosedFormAgreesWithItsTwin(t *testing.T) {
	l := engine.ClosedLoad{Clients: 12, Requests: 144, PromptTokens: []int{100}, OutputTokens: []int{150}}
	g := internalDPGroup(t, 2, 4000, false)
	cf, ok := g.ClosedFormSummary(l)
	if !ok || !cf.ClosedForm || len(cf.Ranks) != 2 || cf.Running != 12 || cf.Ranks[0].Running != 6 || cf.Imbalance != 1 {
		t.Fatalf("closed form of 12 clients on 2 ranks of 8: %+v (%v)", cf, ok)
	}
	tw, err := g.StubTwin()
	if err != nil {
		t.Fatal(err)
	}
	s, err := summarizeSchedule(tw, l, false)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(s.Running-cf.Running) > 0.03*cf.Running || s.PreemptionsPer != 0 || len(s.Ranks) != 2 {
		t.Fatalf("twin %+v, closed form %+v", s, cf)
	}
	for r, rk := range s.Ranks {
		if math.Abs(rk.Running-6) > 0.5 {
			t.Errorf("rank %d runs %.2f, want about 6 (the balancer splits 12 clients over 2 ranks)", r, rk.Running)
		}
	}
	if s.Imbalance < 1 || s.Imbalance > 1.15 {
		t.Errorf("imbalance %.3f of an even split", s.Imbalance)
	}
}

// Past a rank's request bound a group runs the sum of its ranks' bounds, and a pool too small for them
// preempts; the ranks' preemptions add up to the group's.
func TestDPGroupSummaryOfAKVBoundGroup(t *testing.T) {
	l := engine.ClosedLoad{Clients: 24, Requests: 288, PromptTokens: []int{100}, OutputTokens: []int{150}}
	g := internalDPGroup(t, 2, 40, false)
	if _, ok := g.ClosedFormSummary(l); ok {
		t.Fatal("a pool of 40 blocks per rank for 8 requests of 250 tokens was declared unbound")
	}
	s, err := SummarizeEngine(g, l)
	if err != nil {
		t.Fatal(err)
	}
	if s.ClosedForm || len(s.Ranks) != 2 || s.PreemptionsPer <= 0 {
		t.Fatalf("summary %+v, want a run of the twin with per-rank figures and preemptions", s)
	}
	sum, run := 0.0, 0.0
	for _, rk := range s.Ranks {
		sum += rk.PreemptionsPer
		run += rk.Running
	}
	if math.Abs(sum-s.PreemptionsPer) > 1e-9 || math.Abs(run-s.Running) > 1e-9 {
		t.Errorf("ranks sum to %.4f preemptions and %.3f running, the group says %.4f and %.3f", sum, run, s.PreemptionsPer, s.Running)
	}
	if s.Running >= 16 {
		t.Errorf("a KV-bound group runs %.2f, at its request bound of 16", s.Running)
	}
}

// The group's summary does not depend on its step price either, and a group balanced outside the engine
// declines, naming why.
func TestDPGroupSummaryDoesNotDependOnThePriceAndExternalGroupsDecline(t *testing.T) {
	l := engine.ClosedLoad{Clients: 20, Requests: 200, PromptTokens: []int{100}, OutputTokens: []int{100}}
	want, err := SummarizeEngine(internalDPGroup(t, 2, 50, false), l)
	if err != nil {
		t.Fatal(err)
	}
	if want.ClosedForm {
		t.Fatal("expected a run")
	}
	tw, err := internalDPGroup(t, 2, 50, false).StubTwin()
	if err != nil {
		t.Fatal(err)
	}
	again, err := SummarizeSchedule(tw, l)
	if err != nil || again.Running != want.Running || again.PreemptionsPer != want.PreemptionsPer {
		t.Errorf("a second twin of the group summarized %+v (%v), want %+v", again, err, want)
	}
	if _, err := internalDPGroup(t, 2, 400, true).StubTwin(); err == nil {
		t.Error("a group under external load balancing built a twin")
	}
}

// The group's prefill rule is the sum over its ranks' steps: each rank fills its own budget with the
// prompts the balancer gave it.
func TestDPGroupPrefillRuleIsTheSumOverRanks(t *testing.T) {
	r, err := NewPrefillRule(internalDPGroup(t, 2, 4000, false))
	if err != nil {
		t.Fatal(err)
	}
	if got := prefillOf(t, r, 0, 100, 100, 100, 100); got != 400 {
		t.Errorf("four 100-token prompts on two ranks: %d prompt tokens, want 400", got)
	}
	// Two 300-token prompts a rank, each rank's budget of 256 less its two decodes.
	if got := prefillOf(t, r, 4, 300, 300, 300, 300); got != 2*(256-2) {
		t.Errorf("four 300-token prompts beside 4 decodes: %d prompt tokens, want %d", got, 2*(256-2))
	}
}
