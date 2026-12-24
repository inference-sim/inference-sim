package ledger_test

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
	"github.com/inference-sim/inference-sim/substrate/ledger"
	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

func asIssues(items []ledger.NewItem, at string) []ledger.Issue {
	var out []ledger.Issue
	for i, it := range items {
		out = append(out, ledger.Issue{Number: i + 1, State: "OPEN", Body: it.Body, CreatedAt: at})
	}
	return out
}

// Each LIF-9 trigger opens one item, naming the steward and its window and mentioning its
// team; a night that finds the same conditions opens none, and a closed item's condition found
// again opens a new one.
func TestRefreshItemsOpenOncePerTrigger(t *testing.T) {
	st := stewardGrids(t)
	var findings []ledger.Finding
	for trigger := range ledger.Triggers {
		findings = append(findings, ledger.Finding{Chip: "example-npu", Engine: "vllm", Trigger: trigger, Detail: "found by the night"})
	}
	sort.Slice(findings, func(i, j int) bool { return findings[i].Trigger < findings[j].Trigger })
	night := append(append([]ledger.Finding{}, findings...), findings[0], ledger.Finding{Chip: "h100", Trigger: "team_missing"})
	plan, err := ledger.PlanRefresh(st, night, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(plan.Open) != len(ledger.Triggers) {
		t.Fatalf("opened %d items for %d triggers, a duplicate and a chip with no steward", len(plan.Open), len(ledger.Triggers))
	}
	for _, it := range plan.Open {
		for _, want := range []string{"@example-accelerators/stewards", "Example Accelerators", ledger.Triggers[it.Trigger], "second MINOR or MAJOR release", ledger.LabelRefresh} {
			if !strings.Contains(it.Body, want) {
				t.Errorf("%s: the body does not say %q:\n%s", it.Trigger, want, it.Body)
			}
		}
		if len(it.Labels) != 1 || it.Labels[0] != ledger.LabelRefresh {
			t.Errorf("%s: labels %v", it.Trigger, it.Labels)
		}
	}
	issues := asIssues(plan.Open, "2027-01-02T00:00:00Z")
	if again, _ := ledger.PlanRefresh(st, findings, issues, nil); len(again.Open) != 0 || len(again.Items) != len(issues) {
		t.Errorf("the next night opened %d items and tracks %d", len(again.Open), len(again.Items))
	}
	issues[0].State = "CLOSED"
	if again, _ := ledger.PlanRefresh(st, findings, issues, nil); len(again.Open) != 1 || again.Open[0].Trigger != findings[0].Trigger {
		t.Errorf("a closed item's trigger found again: %+v", again.Open)
	}
	if _, err := ledger.PlanRefresh(st, []ledger.Finding{{Chip: "example-npu", Trigger: "stale"}}, nil, nil); err == nil {
		t.Error("a trigger LIF-9 does not name was accepted")
	}
}

// A window of W MINOR releases closes at the (W+1)-th MINOR or MAJOR cut after the item opened;
// patch cuts and cuts before the opening count for nothing, and an item open then has lapsed.
func TestRefreshWindowClosesAtTheSecondMinorCut(t *testing.T) {
	opened, _ := time.Parse(time.RFC3339, "2027-01-10T00:00:00Z")
	cuts := []steward.Cut{
		{Version: "v1.1.0", At: "2027-01-05T00:00:00Z"}, {Version: "v1.1.1", At: "2027-01-20T00:00:00Z"},
		{Version: "v1.2.0", At: "2027-02-01T00:00:00Z"}, {Version: "v2.0.0", At: "2027-03-01T00:00:00Z"},
		{Version: "v2.1.0", At: "2027-04-01T00:00:00Z"},
	}
	for w, want := range map[int]string{1: "v2.0.0", 2: "v2.1.0", 3: ""} {
		c, ok := ledger.WindowCloses(opened, w, cuts)
		if c.Version != want || ok != (want != "") {
			t.Errorf("window of %d: closes at %q (%v), want %q", w, c.Version, ok, want)
		}
	}
	st := stewardGrids(t)
	plan, _ := ledger.PlanRefresh(st, []ledger.Finding{{Chip: "example-npu", Engine: "vllm", Trigger: "fit_available"}}, nil, nil)
	issues := asIssues(plan.Open, opened.Format(time.RFC3339))
	for n, want := range map[int]bool{3: false, 4: true} {
		p, err := ledger.PlanRefresh(st, nil, issues, cuts[:n])
		if err != nil {
			t.Fatal(err)
		}
		if p.Items[0].Lapsed != want {
			t.Errorf("with %d cuts: lapsed %v, want %v", n, p.Items[0].Lapsed, want)
		}
	}
}

// The calibrated condition holds only when the chip's conformance runs select nothing below
// calibrated; with no run it is not evaluated and does not hold.
func TestCalibratedConditionIsTheMethodTest(t *testing.T) {
	run := func(methods ...vocab.Method) result.SelectedEntries {
		var r result.SelectedEntries
		for _, m := range methods {
			r.Coefficients = append(r.Coefficients, result.SelectedCoefficient{Set: "s", Name: string(m), Method: m})
		}
		return r
	}
	for _, c := range []struct {
		runs []result.SelectedEntries
		want bool
	}{
		{nil, false},
		{[]result.SelectedEntries{run(vocab.MethodMeasured, vocab.MethodCalibrated, vocab.MethodNotCharged)}, true},
		{[]result.SelectedEntries{run(vocab.MethodMeasured), run(vocab.MethodAssumed)}, false},
		{[]result.SelectedEntries{run(vocab.MethodRoofline)}, false},
	} {
		if got := ledger.CalibratedCondition(c.runs); got.Holds != c.want {
			t.Errorf("%v: %+v, want holds %v", c.runs, got, c.want)
		}
	}
}

// setYAML is a set with the steward's entry for example-npu and a maintainer's entry for every chip.
func setYAML(steward, maintainer float64) string {
	return fmt.Sprintf(`kind: CoefficientSet
name: cost-model-example
coefficients:
  - example_step_overhead: {value: %g, units: us_per_step, method: calibrated, fitted: true, scope: {hardware: [example-npu]}}
  - maintainer_value: {value: %g, units: us_per_step, method: assumed, fitted: false, scope: {}}
`, steward, maintainer)
}

// carryFixture is a steward whose release grid 1 was judged clean, whose candidate (grid 2)
// passed and landed 1100, and whose release grid 3 was judged with the given missing points.
func carryFixture(t *testing.T, missing int, extra ...stewardship.Grid) ledger.CarryInputs {
	st := stewardGrids(t, append([]stewardship.Grid{grid(stewardship.GridRelease, "vllm", "2027-01-01T00:00:00Z"),
		grid(stewardship.GridCandidate, "vllm", "2027-02-01T00:00:00Z"), grid(stewardship.GridRelease, "vllm", "2027-04-01T00:00:00Z")}, extra...)...)
	set := func(v float64) *coefficient.Set {
		s, err := contracts.ParseCoefficientSet("set", []byte(setYAML(v, 1)))
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	in := ledger.CarryInputs{Stewards: st, Lapsed: map[string]bool{},
		Judgments: map[string]*ledger.ReleaseJudgment{
			"example-npu-vllm-1": {Grid: "example-npu-vllm-1", Release: "r1"},
			"example-npu-vllm-3": {Grid: "example-npu-vllm-3", Release: "r2", Missing: missing}},
		Candidates: map[string]*ledger.StewardCandidate{}, Verdicts: map[string]*ledger.StewardVerdict{},
		Sets: func(string) (*coefficient.Set, error) { return set(1100), nil },
		At:   func(string, string) (*coefficient.Set, error) { return set(1200), nil }}
	for _, g := range st.Grids() {
		if g.Type == stewardship.GridCandidate {
			in.Candidates[g.Candidate] = &ledger.StewardCandidate{ID: g.Candidate, Chip: "example-npu", Engine: "vllm", Set: "cost-model-example"}
			in.Verdicts[g.Candidate] = &ledger.StewardVerdict{Candidate: g.Candidate, Passed: true}
		}
	}
	return in
}

// A release grid with a regression makes later releases carry, for each value the steward
// proposed since the last clean release grid, that release's value, until a candidate drawn
// after the regression passes; never while the chip is lapsed (VAL-6 Reach, LIF-9).
func TestARegressionCarriesTheLastUnregressedValues(t *testing.T) {
	carries := func(in ledger.CarryInputs) []ledger.Carry {
		t.Helper()
		out, err := ledger.CarryForward(in)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	got := carries(carryFixture(t, 1))
	if len(got) != 1 || got[0].Entry != "cost-model-example/example_step_overhead" || got[0].Since != "r1" || got[0].Want == nil || got[0].Want.Value != 1200 {
		t.Fatalf("carries: %+v", got)
	}
	if got := carries(carryFixture(t, 0)); len(got) != 0 {
		t.Errorf("a clean release grid carries %+v", got)
	}
	lapsed := carryFixture(t, 1)
	lapsed.Lapsed["example-npu"] = true
	if got := carries(lapsed); len(got) != 0 {
		t.Errorf("a lapsed chip carries %+v", got)
	}
	if got := carries(carryFixture(t, 1, grid(stewardship.GridCandidate, "vllm", "2027-05-01T00:00:00Z"))); len(got) != 0 {
		t.Errorf("a refresh that passed after the regression still carries %+v", got)
	}
	noClean := carryFixture(t, 1)
	noClean.Judgments["example-npu-vllm-1"].Missing = 2
	if got := carries(noClean); len(got) != 0 {
		t.Errorf("with no clean release grid, carries %+v", got)
	}

	dir := t.TempDir()
	write := func(v float64, other float64) {
		if err := os.WriteFile(filepath.Join(dir, "cost-model-example.yaml"), []byte(setYAML(v, other)), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write(1100, 1)
	if err := ledger.CheckCarried(got, dir); err == nil || !strings.Contains(err.Error(), "carries release r1's value 1200") {
		t.Errorf("a release holding the steward's regressed value: %v", err)
	}
	write(1200, 2)
	if err := ledger.CheckCarried(got, dir); err != nil {
		t.Errorf("a release carrying the value, with a maintainer's value changed: %v", err)
	}
}
