package workload

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
)

func constDist(v float64) DistSpec {
	return DistSpec{Type: "constant", Params: map[string]float64{"value": v}}
}

// followUpSpec is one rate-based multi-turn client: round 0 prompts of 100 new tokens, outputs of
// 5, and (when followUp > 0) follow-up rounds of followUp new tokens.
func followUpSpec(closedLoop bool, growth string, followUp float64) *WorkloadSpec {
	mt := &MultiTurnSpec{MaxRounds: 4, ContextGrowth: growth}
	if followUp > 0 {
		d := constDist(followUp)
		mt.FollowUpInputDist = &d
	}
	return &WorkloadSpec{Version: "2", Seed: 5, Category: "reasoning", AggregateRate: 10, NumRequests: 12,
		Clients: []ClientSpec{{ID: "c", TenantID: "t", SLOClass: "standard", RateFraction: 1, ClosedLoop: &closedLoop,
			Arrival: ArrivalSpec{Process: "poisson"}, InputDist: constDist(100), OutputDist: constDist(5),
			Reasoning: &ReasoningSpec{ReasonRatioDist: constDist(0), MultiTurn: mt}}}}
}

func reasoningRounds(t *testing.T, mt *MultiTurnSpec) []*sim.Request {
	t.Helper()
	in, _ := NewLengthSampler(constDist(100))
	out, _ := NewLengthSampler(constDist(5))
	reqs, err := GenerateReasoningRequests(5, "s", &ReasoningSpec{MultiTurn: mt}, in, out, 0, "c", "t", "standard", "", "", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	return reqs
}

// Round 0 draws its prompt from input_distribution and every later round its new tokens from
// follow_up_input_distribution: accumulated, round k is 100 + k*(5 + 9) tokens; fresh, 100 then 9.
func TestGenerateReasoningRequests_FollowUpRoundsDrawTheirNewTokensFromTheFollowUpDistribution(t *testing.T) {
	nine := constDist(9)
	for _, c := range []struct {
		growth string
		want   func(k int) int
	}{
		{"accumulate", func(k int) int { return 100 + k*(5+9) }},
		{"", func(k int) int {
			if k == 0 {
				return 100
			}
			return 9
		}},
	} {
		reqs := reasoningRounds(t, &MultiTurnSpec{MaxRounds: 4, ContextGrowth: c.growth, FollowUpInputDist: &nine})
		for k, r := range reqs {
			if got := len(r.InputTokens); got != c.want(k) {
				t.Errorf("growth %q round %d: %d prompt tokens, want %d", c.growth, k, got, c.want(k))
			}
		}
	}
}

// The follow-up draw uses the stream input_distribution's draw uses: a follow-up distribution
// equal to input_distribution yields the same rounds, token for token, as none.
func TestGenerateReasoningRequests_FollowUpDrawUsesTheInputStream(t *testing.T) {
	same := constDist(100)
	a := reasoningRounds(t, &MultiTurnSpec{MaxRounds: 4, ContextGrowth: "accumulate"})
	b := reasoningRounds(t, &MultiTurnSpec{MaxRounds: 4, ContextGrowth: "accumulate", FollowUpInputDist: &same})
	for k := range a {
		if !reflect.DeepEqual(a[k].InputTokens, b[k].InputTokens) || !reflect.DeepEqual(a[k].OutputTokens, b[k].OutputTokens) {
			t.Fatalf("round %d differs when follow_up_input_distribution equals input_distribution", k)
		}
	}
}

// Every generation path honours the field: the open-loop (closed_loop: false) pre-generated
// rounds, and the closed-loop session manager's follow-ups; and a spec without it generates what
// one with the follow-up distribution equal to input_distribution does.
func TestGenerateWorkloadLazy_FollowUpInputDistributionOnEverySessionPath(t *testing.T) {
	drain := func(spec *WorkloadSpec) ([]*sim.Request, []SessionBlueprint) {
		src, bps, _, err := GenerateWorkloadLazy(spec, 1<<62, spec.NumRequests)
		if err != nil {
			t.Fatal(err)
		}
		var out []*sim.Request
		for {
			r, ok := src.Next()
			if !ok {
				break
			}
			out = append(out, r)
		}
		return out, bps
	}
	// Open loop: every round is pre-generated.
	open, _ := drain(followUpSpec(false, "accumulate", 9))
	for _, r := range open {
		if want := 100 + r.RoundIndex*(5+9); len(r.InputTokens) != want {
			t.Errorf("open-loop %s round %d: %d prompt tokens, want %d", r.SessionID, r.RoundIndex, len(r.InputTokens), want)
		}
	}
	// Closed loop: round 0 from the source, round 1 from the session manager.
	r0s, bps := drain(followUpSpec(true, "accumulate", 9))
	if len(r0s) == 0 || len(bps) == 0 {
		t.Fatalf("closed-loop generation gave %d rounds and %d blueprints", len(r0s), len(bps))
	}
	sm := NewSessionManager(bps)
	r0 := r0s[0]
	if len(r0.InputTokens) != 100 {
		t.Fatalf("closed-loop round 0 has %d prompt tokens, want input_distribution's 100", len(r0.InputTokens))
	}
	r0.State, r0.GeneratedTokens = sim.StateCompleted, len(r0.OutputTokens)
	next := sm.OnComplete(r0, 1000)
	if len(next) != 1 || len(next[0].InputTokens) != 100+5+9 {
		t.Fatalf("closed-loop round 1 = %v, want one round of 100 + 5 + 9 prompt tokens", next)
	}
	// Absent field: the same draws as a follow-up distribution equal to input_distribution.
	for _, closed := range []bool{false, true} {
		a, _ := drain(followUpSpec(closed, "accumulate", 0))
		b, _ := drain(followUpSpec(closed, "accumulate", 100))
		if len(a) != len(b) {
			t.Fatalf("closed_loop %v: %d vs %d requests", closed, len(a), len(b))
		}
		for i := range a {
			if a[i].ArrivalTime != b[i].ArrivalTime || !reflect.DeepEqual(a[i].InputTokens, b[i].InputTokens) {
				t.Fatalf("closed_loop %v: request %d differs between an absent field and one equal to input_distribution", closed, i)
			}
		}
	}
}

// The field is validated as input_distribution is, on clients and on cohorts, and parses
// strictly from YAML.
func TestMultiTurnSpec_FollowUpInputDistributionValidation(t *testing.T) {
	bad := []DistSpec{{Type: "zipf"}, {Type: "gaussian", Params: map[string]float64{"mean": 10}}}
	for _, d := range bad {
		s := followUpSpec(true, "accumulate", 9)
		dd := d
		s.Clients[0].Reasoning.MultiTurn.FollowUpInputDist = &dd
		if err := s.Validate(); err == nil || !strings.Contains(err.Error(), "follow_up_input_distribution") {
			t.Errorf("client with follow-up %+v: err = %v, want one naming follow_up_input_distribution", d, err)
		}
		c := followUpSpec(true, "accumulate", 0)
		c.Cohorts = []CohortSpec{{ID: "k", Population: 2, RateFraction: 1, SLOClass: "standard",
			Arrival: ArrivalSpec{Process: "poisson"}, InputDist: constDist(10), OutputDist: constDist(5),
			Reasoning: &ReasoningSpec{MultiTurn: &MultiTurnSpec{MaxRounds: 2, FollowUpInputDist: &dd}}}}
		if err := c.Validate(); err == nil || !strings.Contains(err.Error(), "follow_up_input_distribution") {
			t.Errorf("cohort with follow-up %+v: err = %v, want one naming follow_up_input_distribution", d, err)
		}
	}
	if err := followUpSpec(true, "accumulate", 9).Validate(); err != nil {
		t.Errorf("a valid follow-up distribution is refused: %v", err)
	}
	path := filepath.Join(t.TempDir(), "w.yaml")
	body := `version: "2"
seed: 1
category: reasoning
aggregate_rate: 10
num_requests: 4
clients:
  - id: c
    rate_fraction: 1
    arrival: {process: poisson}
    input_distribution: {type: constant, params: {value: 100}}
    output_distribution: {type: constant, params: {value: 5}}
    reasoning:
      reason_ratio_distribution: {type: constant, params: {value: 0}}
      multi_turn:
        max_rounds: 2
        context_growth: accumulate
        follow_up_input_distribution: {type: constant, params: {value: 9}}
`
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	s, err := LoadWorkloadSpec(path)
	if err != nil {
		t.Fatal(err)
	}
	if d := s.Clients[0].Reasoning.MultiTurn.FollowUpInputDist; d == nil || d.Params["value"] != 9 {
		t.Errorf("follow_up_input_distribution parsed as %+v", d)
	}
}
