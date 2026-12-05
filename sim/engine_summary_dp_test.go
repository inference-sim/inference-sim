package sim

import (
	"fmt"
	"math"
	"strings"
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

// The group's closed-form guard against its twin on both sides of its boundary: wherever it says no rank's
// cap can bind, the twin preempts nothing and runs each rank's share; the pool sizes it declines include
// ones where the twin does preempt; and accepting is monotone in the pool.
func TestDPGroupClosedFormGuardAgreesWithTheTwinOnBothSides(t *testing.T) {
	l := engine.ClosedLoad{Clients: 14, Requests: 168, PromptTokens: []int{100}, OutputTokens: []int{150}}
	accepted, declinedBinding := 0, 0
	sawAccept := false
	for _, blocks := range []int{40, 60, 90, 120, 150, 154, 160, 200, 400, 4000} {
		g := internalDPGroup(t, 2, blocks, false)
		cf, ok := g.ClosedFormSummary(l)
		if sawAccept && !ok {
			t.Errorf("%d blocks a rank declined after a smaller pool was accepted", blocks)
		}
		tw, err := g.StubTwin()
		if err != nil {
			t.Fatal(err)
		}
		s, err := summarizeSchedule(tw, l, false)
		if err != nil {
			t.Fatal(err)
		}
		if !ok {
			if s.PreemptionsPer > 0 || s.Running < 13.5 {
				declinedBinding++
			}
			continue
		}
		sawAccept = true
		accepted++
		if s.PreemptionsPer != 0 || math.Abs(s.Running-cf.Running) > 0.03*cf.Running {
			t.Errorf("%d blocks: closed form %+v, twin %+v", blocks, cf, s)
		}
		for r := range s.Ranks {
			if math.Abs(s.Ranks[r].Running-cf.Ranks[r].Running) > 0.6 {
				t.Errorf("%d blocks, rank %d: twin runs %.2f, closed form %.2f", blocks, r, s.Ranks[r].Running, cf.Ranks[r].Running)
			}
		}
	}
	if accepted == 0 || declinedBinding == 0 {
		t.Errorf("the sweep did not reach both sides: %d accepted, %d declined where a cap binds", accepted, declinedBinding)
	}
}

// The group's early stop returns what the long run does, rank by rank, in fewer steps.
func TestDPGroupSummaryStopsEarlyAndMatchesTheLongRunPerRank(t *testing.T) {
	l := engine.ClosedLoad{Clients: 24, Requests: 480, PromptTokens: []int{100, 60}, OutputTokens: []int{150, 90}}
	mk := func() engine.Engine {
		tw, err := internalDPGroup(t, 2, 40, false).StubTwin()
		if err != nil {
			t.Fatal(err)
		}
		return tw
	}
	short, err := summarizeSchedule(mk(), l, true)
	if err != nil {
		t.Fatal(err)
	}
	long, err := summarizeSchedule(mk(), l, false)
	if err != nil {
		t.Fatal(err)
	}
	if short.Steps >= long.Steps {
		t.Errorf("the early stop took %d steps, the long run %d", short.Steps, long.Steps)
	}
	// The group's figures converge as a single engine's do; a rank's are noisier (the balancer moves load
	// between ranks over a run), so a rank is held to a wider band.
	if math.Abs(short.Running-long.Running) > 0.03*long.Running || math.Abs(short.PreemptionsPer-long.PreemptionsPer) > 0.05+0.1*long.PreemptionsPer {
		t.Errorf("group: early %+v, long %+v", short, long)
	}
	for r := range long.Ranks {
		if math.Abs(short.Ranks[r].Running-long.Ranks[r].Running) > 0.07*long.Ranks[r].Running ||
			math.Abs(short.Ranks[r].PreemptionsPer-long.Ranks[r].PreemptionsPer) > 0.06+0.15*long.Ranks[r].PreemptionsPer {
			t.Errorf("rank %d: early %+v, long %+v", r, short.Ranks[r], long.Ranks[r])
		}
	}
}

// One rank with its share of the clients stands for a group of identical ranks on a load of identical
// requests: the reduced summary equals the full group's (its own twin, every rank run) at several rank
// counts and client counts, in a KV-tight pool where the ranks preempt.
func TestDPGroupOneRankStandsForTheGroupOnASingleLengthLoad(t *testing.T) {
	for _, tc := range []struct{ dp, clients, blocks int }{{2, 16, 40}, {4, 48, 40}, {3, 36, 50}, {5, 60, 45}, {2, 40, 60}, {2, 24, 400}} {
		l := engine.ClosedLoad{Clients: tc.clients, Requests: 12 * tc.clients, PromptTokens: []int{100}, OutputTokens: []int{150}}
		g := internalDPGroup(t, tc.dp, tc.blocks, false)
		full, err := g.StubTwin()
		if err != nil {
			t.Fatal(err)
		}
		want, err := summarizeSchedule(full, l, false)
		if err != nil {
			t.Fatal(err)
		}
		got, err := SummarizeEngine(g, l)
		if err != nil {
			t.Fatal(err)
		}
		if got.ClosedForm {
			continue // roomy: the closed form answers, which its own test covers
		}
		if got.Reduction != "one rank x ranks" || len(got.Ranks) != tc.dp || got.Imbalance != 1 {
			t.Errorf("dp=%d C=%d: %+v, want the one-rank reduction over %d ranks", tc.dp, tc.clients, got, tc.dp)
			continue
		}
		// Exactness: the rank twin run over the same window as the full group gives the group's figures to
		// the last digit, scaled by the ranks (the early stop of SummarizeEngine only shortens the window).
		rank, n, err := g.RankTwin(l)
		if err != nil {
			t.Fatal(err)
		}
		one := l
		one.Clients, one.Requests = l.Clients/n, l.Requests/n
		r, err := summarizeSchedule(rank, one, false)
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(r.Running*float64(n)-want.Running) > 1e-9*want.Running || math.Abs(r.PreemptionsPer-want.PreemptionsPer) > 1e-9 {
			t.Errorf("dp=%d C=%d blocks=%d: one rank x %d gives running %.2f and %.3f preemptions per request, the full group %.2f and %.3f",
				tc.dp, tc.clients, tc.blocks, n, r.Running*float64(n), r.PreemptionsPer, want.Running, want.PreemptionsPer)
		}
	}
}

// A mixed-length load, a load the ranks cannot divide, and a group with several front-end clients are
// not reduced: the full group is run.
func TestDPGroupReductionIsDeclinedWhereTheArgumentDoesNotHold(t *testing.T) {
	mixed := engine.ClosedLoad{Clients: 16, Requests: 192, PromptTokens: []int{80, 120}, OutputTokens: []int{100, 160}}
	odd := engine.ClosedLoad{Clients: 15, Requests: 180, PromptTokens: []int{100}, OutputTokens: []int{150}}
	g := internalDPGroup(t, 2, 40, false)
	for name, l := range map[string]engine.ClosedLoad{"mixed lengths": mixed, "indivisible clients": odd} {
		if _, _, err := g.RankTwin(l); err == nil {
			t.Errorf("%s: a rank twin was built", name)
		}
		s, err := SummarizeEngine(g, l)
		if err != nil || s.Reduction != "" || len(s.Ranks) != 2 {
			t.Errorf("%s: %+v (%v), want the full group run", name, s, err)
		}
	}
}

// A data-parallel group states the loads the reduced form is not validated for: more than 16 clients a
// rank (its ranks finish a request in the same step, so prompts reach it in bursts of a rank each). Up to
// 16 a rank the group says nothing; above, it names the burst.
func TestDPGroupStatesTheLoadsTheReducedFormIsNotValidatedFor(t *testing.T) {
	g := internalDPGroup(t, 2, 400, false)
	for _, tc := range []struct {
		clients int
		refused bool
	}{{8, false}, {32, false}, {33, true}, {256, true}} {
		why := g.ReducedFormRefusal(engine.ClosedLoad{Clients: tc.clients, Requests: 10 * tc.clients, PromptTokens: []int{100}, OutputTokens: []int{50}})
		if (why != "") != tc.refused || (tc.refused && !strings.Contains(why, "burst")) {
			t.Errorf("%d clients over 2 ranks: %q, want a refusal naming the bursts: %v", tc.clients, why, tc.refused)
		}
	}
}
