package sim

import (
	"math"
	"testing"

	blissglang "github.com/inference-sim/inference-sim/engines/sglang"
	"github.com/inference-sim/inference-sim/engines/sglang/core/sglang"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

func sglangDPGroup(t *testing.T, dp int, method string, poolTokens, maxRunning int) *sglang.DPGroup {
	t.Helper()
	list, err := blissglang.Fields()
	if err != nil {
		t.Fatal(err)
	}
	g, err := sglang.NewDP(sglangConfig(poolTokens, maxRunning), dp, method, sglang.FixedPricer(100), list)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

// One rank with its share of the clients stands for an SGLang attention-DP group on a load of identical
// requests under each of the controller's balancing methods: the reduced summary equals the full group's
// (its own twin, every rank run) at several rank counts and client counts, in a KV-tight pool where the
// ranks retract.
func TestSGLangDPOneRankStandsForTheGroupOnASingleLengthLoad(t *testing.T) {
	for _, method := range []string{sglang.BalanceRoundRobin, sglang.BalanceTotalRequests, sglang.BalanceTotalTokens} {
		for _, tc := range []struct{ dp, clients, pool, running int }{{2, 16, 1200, 8}, {4, 48, 1200, 12}, {3, 36, 1500, 16}, {2, 24, 40000, 16}} {
			l := engine.ClosedLoad{Clients: tc.clients, Requests: 12 * tc.clients, PromptTokens: []int{100}, OutputTokens: []int{150}}
			g := sglangDPGroup(t, tc.dp, method, tc.pool, tc.running)
			full, err := g.StubTwin()
			if err != nil {
				t.Fatal(err)
			}
			want, err := summarizeSchedule(full, l, false)
			if err != nil {
				t.Fatal(err)
			}
			rank, n, err := g.RankTwin(l)
			if err != nil || n != tc.dp {
				t.Fatalf("%s dp=%d: rank twin %v ranks %d", method, tc.dp, err, n)
			}
			one := l
			one.Clients, one.Requests = l.Clients/n, l.Requests/n
			r, err := summarizeSchedule(rank, one, false)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(r.Running*float64(n)-want.Running) > 1e-9*want.Running || math.Abs(r.PreemptionsPer-want.PreemptionsPer) > 1e-9 {
				t.Errorf("%s dp=%d C=%d pool=%d: one rank x %d gives running %.3f and %.4f preemptions per request, the full group %.3f and %.4f",
					method, tc.dp, tc.clients, tc.pool, n, r.Running*float64(n), r.PreemptionsPer, want.Running, want.PreemptionsPer)
			}
			got, err := SummarizeEngine(g, l)
			if err != nil {
				t.Fatal(err)
			}
			if !got.ClosedForm && (got.Reduction != "one rank x ranks" || len(got.Ranks) != tc.dp) {
				t.Errorf("%s dp=%d C=%d: %+v, want the closed form or the one-rank reduction", method, tc.dp, tc.clients, got)
			}
		}
	}
}

// A mixed-length load and a load the ranks cannot divide are not reduced: the full group is run.
func TestSGLangDPReductionIsDeclinedWhereTheArgumentDoesNotHold(t *testing.T) {
	mixed := engine.ClosedLoad{Clients: 16, Requests: 192, PromptTokens: []int{80, 120}, OutputTokens: []int{100, 160}}
	odd := engine.ClosedLoad{Clients: 15, Requests: 180, PromptTokens: []int{100}, OutputTokens: []int{150}}
	g := sglangDPGroup(t, 2, sglang.BalanceRoundRobin, 1200, 8)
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

// A group states a closed form for a roomy pool and a priced twin for a load with host delays.
func TestSGLangDPGroupSummarizesWithHostDelays(t *testing.T) {
	g := sglangDPGroup(t, 4, sglang.BalanceRoundRobin, 40000, 16)
	l := engine.ClosedLoad{Clients: 16, Requests: 96, PromptTokens: []int{100}, OutputTokens: []int{50}, Host: engine.HostDelays{OutputTokenUs: 50, PostDecodeUs: 200}}
	s, err := SummarizeEngine(g, l)
	if err != nil {
		t.Fatalf("a group with host delays refused: %v", err)
	}
	if len(s.Ranks) != 4 || math.Abs(s.Running-16) > 1.5 {
		t.Errorf("host-delay summary %+v, want 4 ranks running about 16", s)
	}
}

// A group is priced for a step of prompts that its ranks hold together: the step the scheduler forms for them
// carries every rank's share, not the first rank's alone.
func TestSGLangDPGroupPricesAStepOfPromptsOnEveryRank(t *testing.T) {
	cfg := sglangConfig(100000, 16)
	cfg.ChunkedPrefillSize = nil
	cfg.MaxPrefillTokens = 2048
	cfg.MaxContextLen, cfg.MaxReqLen, cfg.MaxReqInputLen = 4096, 4096, 4096
	list, err := blissglang.Fields()
	if err != nil {
		t.Fatal(err)
	}
	g, err := sglang.NewDP(cfg, 4, sglang.BalanceRoundRobin, sglang.FixedPricer(100), list)
	if err != nil {
		t.Fatal(err)
	}
	sp, err := NewStepPricer(g)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := sp.StepSecondsPacked(0, 0, 8, 1000, 0); err != nil {
		t.Fatalf("a step of 8 prompts of 1000 tokens over 4 ranks (2000 tokens a rank, within the budget): %v", err)
	}
}

// A group's prefill rule is the sum over its ranks of the chunk each rank takes: one long prompt on one rank is cut
// to that rank's chunk, and prompts on every rank take a chunk each.
func TestSGLangDPPrefillRuleCutsEachRankToItsChunk(t *testing.T) {
	g := sglangDPGroup(t, 4, sglang.BalanceRoundRobin, 100000, 16) // chunk 512 a rank
	r, err := NewPrefillRule(g)
	if err != nil {
		t.Fatal(err)
	}
	if got := prefillOf(t, r, 0, 900); got != 512 {
		t.Errorf("one 900-token prompt on a group of chunk 512 a rank: %d prompt tokens, want 512", got)
	}
	if got := prefillOf(t, r, 0, 900, 900, 900, 900); got != 4*512 {
		t.Errorf("four 900-token prompts over 4 ranks: %d prompt tokens, want %d", got, 4*512)
	}
}

// With one decoding request on each rank, a prompt waiting on each rank takes that rank's chunk, so the group's step carries
// every rank's chunk.
func TestSGLangDPPrefillRuleWithADecodePerRank(t *testing.T) {
	g := sglangDPGroup(t, 4, sglang.BalanceRoundRobin, 100000, 16) // chunk 512 a rank
	r, err := NewPrefillRule(g)
	if err != nil {
		t.Fatal(err)
	}
	if got := prefillOf(t, r, 4, 900, 900, 900, 900); got < 4*500 {
		t.Errorf("four 900-token prompts over 4 ranks that each decode one request: %d prompt tokens, want about %d", got, 4*512)
	}
}

// A group is not read from a step formed before every rank has been handed its prompt: eight ranks that each decode one request and
// each wait on a prompt carry every rank's chunk in the step the rule reports.
func TestSGLangDPPrefillRuleSeesEveryRankWhenManyDecode(t *testing.T) {
	g := sglangDPGroup(t, 8, sglang.BalanceRoundRobin, 100000, 16) // chunk 512 a rank
	r, err := NewPrefillRule(g)
	if err != nil {
		t.Fatal(err)
	}
	w := []int{900, 900, 900, 900, 900, 900, 900, 900}
	if got := prefillOf(t, r, 8, w...); got < 8*500 {
		t.Errorf("eight 900-token prompts over 8 ranks that each decode one request: %d prompt tokens, want about %d", got, 8*512)
	}
}

// A prompt behind a cached prior context is priced on a group: its ranks each hold the prefix, so each takes only the new tokens.
func TestSGLangDPGroupPricesPromptsBehindACachedPrefixOnEveryRank(t *testing.T) {
	g := sglangDPGroup(t, 4, sglang.BalanceRoundRobin, 100000, 16)
	sp, err := NewStepPricer(g)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := sp.StepSecondsPacked(0, 0, 4, 100, 512); err != nil {
		t.Fatalf("four prompts of 100 new tokens behind a cached prefix of 512, one to each of four ranks: %v", err)
	}
}

// A data-parallel group of eight ranks carries a chunk on each rank in a step, and the waiting prompts the budget is read with
// must be enough to give every rank one: the list sized for one rank's budget leaves five ranks empty.
func TestSGLangDPGroupStepCarriesAPromptOnEveryRank(t *testing.T) {
	g := sglangDPGroup(t, 8, sglang.BalanceRoundRobin, 200000, 16) // chunk 512 a rank
	r, err := NewPrefillRule(g)
	if err != nil {
		t.Fatal(err)
	}
	const rank, prompt = 512, 512
	if got, want := prefillOf(t, r, 0, PromptsToFill(g, rank, prompt)...), 8*rank; got != want {
		t.Errorf("eight 512-token prompts per step over 8 ranks: %d prompt tokens, want %d (one prompt on each rank)", got, want)
	}
	oneRank := PromptsToFill(sglangEngine(t, 100000, 16, 100), rank, prompt) // what a single engine is asked with
	if got := prefillOf(t, r, 0, oneRank...); got >= 8*rank {
		t.Errorf("the list sized for one rank (%d prompts) already fills the group (%d tokens): the test would not see the fix", len(oneRank), got)
	}
}
