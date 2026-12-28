package ledger_test

import (
	"fmt"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/invariants"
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

// A steward whose items let two windows lapse, an item open past its window or one closed only
// after it, is inactive: no item opens for it. One lapsed window, or an item closed in time, does
// LIF-9: a steward is inactive once two consecutive windows have lapsed, a window being the
// release cut that closes it; two items lapsing in one window are one lapse, and a window that
// closes with no lapse resets the count.
func TestTwoLapsedWindowsMakeTheStewardInactive(t *testing.T) {
	st := stewardGrids(t)
	cuts := []steward.Cut{{Version: "v1.1.0", At: "2027-02-01T00:00:00Z"}, {Version: "v1.2.0", At: "2027-03-01T00:00:00Z"},
		{Version: "v1.3.0", At: "2027-04-01T00:00:00Z"}, {Version: "v1.4.0", At: "2027-05-01T00:00:00Z"}}
	triggers := []string{"fit_available", "prices_moved", "unmatched_entry", "lane_regression"}
	var findings []ledger.Finding
	for _, tr := range triggers {
		findings = append(findings, ledger.Finding{Chip: "example-npu", Engine: "vllm", Trigger: tr})
	}
	plan, _ := ledger.PlanRefresh(st, findings, nil, nil)
	again := []ledger.Finding{{Chip: "example-npu", Engine: "vllm", Trigger: "disagreement"}}
	// item is one refresh item: the day it opened (its window closes at the second MINOR cut
	// after it) and the day it closed, "" while open.
	type item struct{ opened, closed string }
	for name, c := range map[string]struct {
		items    []item
		inactive bool
	}{
		// Windows closing at v1.2.0 and v1.3.0.
		"two consecutive windows lapsed":     {[]item{{"2027-01-10", ""}, {"2027-02-10", ""}}, true},
		"one closed late, then one open":     {[]item{{"2027-01-10", "2027-03-02"}, {"2027-02-10", ""}}, true},
		"two lapses in one window":           {[]item{{"2027-01-10", ""}, {"2027-01-20", ""}}, false},
		"a window in time between lapses":    {[]item{{"2027-01-10", ""}, {"2027-02-10", "2027-03-15"}, {"2027-03-10", ""}}, false},
		"closed in time, then two lapses":    {[]item{{"2027-01-10", "2027-02-15"}, {"2027-02-10", ""}, {"2027-03-10", ""}}, true},
		"one lapse, then one closed in time": {[]item{{"2027-01-10", ""}, {"2027-02-10", "2027-03-15"}}, false},
	} {
		newestFirst := slices.Clone(cuts)
		slices.Reverse(newestFirst)
		for _, cuts := range [][]steward.Cut{cuts, newestFirst} {
			var is []ledger.Issue
			for i, it := range c.items {
				x := ledger.Issue{Number: i + 1, State: "OPEN", Body: plan.Open[i].Body, CreatedAt: it.opened + "T00:00:00Z"}
				if it.closed != "" {
					x.State, x.ClosedAt = "CLOSED", it.closed+"T00:00:00Z"
				}
				is = append(is, x)
			}
			p, err := ledger.PlanRefresh(st, again, is, cuts)
			if err != nil {
				t.Fatal(err)
			}
			if p.IsInactive("example-npu") != c.inactive || (len(p.Open) == 0) != c.inactive {
				t.Errorf("%s (cuts from %s): inactive %v (%v), opened %d", name, cuts[0].Version, p.IsInactive("example-npu"), p.Inactive, len(p.Open))
			}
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

// carryFixture is a steward whose release grid 1 (v1.0.0) was judged clean, whose candidate
// (grid 2) passed and landed 1100, and whose release grid 3 (v1.2.0) was judged with the given
// missing points; every judgment and verdict carries its seal.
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
	a := ledger.SealingAssigner(t)
	in := ledger.CarryInputs{Stewards: st, Lapsed: map[string]bool{}, Seals: a,
		Times: &steward.Times{Kind: "StewardshipTimes", At: "2027-12-01T00:00:00Z", Cuts: []steward.Cut{{Version: "v1.0.0", At: "2026-12-31T00:00:00Z"},
			{Version: "v1.2.0", At: "2027-03-31T00:00:00Z"}, {Version: "v1.3.0", At: "2027-04-02T00:00:00Z"}}},
		Judgments: map[string]*ledger.ReleaseJudgment{
			"example-npu-vllm-1": {Grid: "example-npu-vllm-1", Release: "v1.0.0", Previous: "v0.9.0"},
			"example-npu-vllm-3": {Grid: "example-npu-vllm-3", Release: "v1.2.0", Previous: "v1.1.0", Missing: missing}},
		Candidates: map[string]*ledger.StewardCandidate{}, Verdicts: map[string]*ledger.StewardVerdict{},
		Sets: func(string) (*coefficient.Set, error) { return set(1100), nil },
		At:   func(string, string) (*coefficient.Set, error) { return set(1200), nil }}
	for _, g := range st.Grids() {
		if g.Type == stewardship.GridCandidate {
			in.Candidates[g.Candidate] = &ledger.StewardCandidate{ID: g.Candidate, Chip: "example-npu", Engine: "vllm", Set: "cost-model-example"}
			in.Verdicts[g.Candidate] = &ledger.StewardVerdict{Candidate: g.Candidate, Passed: true}
		}
	}
	reseal(t, in)
	return in
}

// reseal seals every judgment and verdict of in, as the release and gate jobs do.
func reseal(t *testing.T, in ledger.CarryInputs) {
	for _, j := range in.Judgments {
		if err := in.Seals.SealJudgment(j); err != nil {
			t.Fatal(err)
		}
	}
	for _, v := range in.Verdicts {
		if err := in.Seals.SealVerdict(v); err != nil {
			t.Fatal(err)
		}
	}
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
	if len(got) != 1 || got[0].Entry != "cost-model-example/example_step_overhead" || got[0].Since != "v1.0.0" || got[0].Want == nil || got[0].Want.Value != 1200 {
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
	// A unit the dashboard could not score regresses the grid as a missing point does.
	unscored := carryFixture(t, 0)
	unscored.Judgments["example-npu-vllm-3"].NotScored = 1
	reseal(t, unscored)
	if got := carries(unscored); len(got) != 1 {
		t.Errorf("an unscored unit: carries %+v", got)
	}
	// A unit the release before could not price is unpaired: it regresses nothing.
	unpaired := carryFixture(t, 0)
	unpaired.Judgments["example-npu-vllm-3"].Unpaired = 3
	reseal(t, unpaired)
	if got := carries(unpaired); len(got) != 0 {
		t.Errorf("unpaired units: carries %+v", got)
	}
	// With no clean release grid, the release before the regressed one is the value carried.
	noClean := carryFixture(t, 1)
	noClean.Judgments["example-npu-vllm-1"].Missing = 2
	reseal(t, noClean)
	if got := carries(noClean); len(got) != 1 || got[0].Since != "v1.1.0" {
		t.Errorf("with no clean release grid, carries %+v, want v1.1.0's value", got)
	}
	// A closed release grid without a judgment, or a judgment or verdict nobody sealed, is
	// refused, never read as no regression.
	for name, f := range map[string]func(ledger.CarryInputs){
		"no judgment":        func(in ledger.CarryInputs) { delete(in.Judgments, "example-npu-vllm-3") },
		"an edited judgment": func(in ledger.CarryInputs) { in.Judgments["example-npu-vllm-3"].Missing = 0 },
		"an edited verdict": func(in ledger.CarryInputs) {
			for _, v := range in.Verdicts {
				v.Reason = "edited"
			}
		},
	} {
		in := carryFixture(t, 1)
		f(in)
		if _, err := ledger.CarryForward(in); err == nil {
			t.Errorf("%s: carried without refusing", name)
		}
	}
	// Every passing verdict's seal is verified, also on a chip whose release grids regress nothing
	// and on a lapsed one, since support-inputs counts its entries as landed.
	for _, regressed := range []int{0, 1} {
		in := carryFixture(t, regressed)
		in.Lapsed["example-npu"] = regressed == 1
		for _, v := range in.Verdicts {
			v.Reason = "edited"
		}
		if _, err := ledger.CarryForward(in); err == nil || !strings.Contains(err.Error(), "is not the one the gate job sealed") {
			t.Errorf("an edited verdict (regressed %d): %v", regressed, err)
		}
	}
	// A release grid whose version never became a published release is void: it needs no
	// judgment, and judges nothing.
	void := carryFixture(t, 1)
	delete(void.Judgments, "example-npu-vllm-3")
	void.Times.Cuts = void.Times.Cuts[:1]
	if _, err := ledger.CarryForward(void); err != nil {
		t.Errorf("a void release grid without a judgment: %v", err)
	}

	dir := t.TempDir()
	write := func(v float64, other float64) {
		if err := os.WriteFile(filepath.Join(dir, "cost-model-example.yaml"), []byte(setYAML(v, other)), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write(1100, 1)
	if err := ledger.CheckCarried(got, dir); err == nil || !strings.Contains(err.Error(), "carries release v1.0.0's value 1200") {
		t.Errorf("a release holding the steward's regressed value: %v", err)
	}
	write(1200, 2)
	if err := ledger.CheckCarried(got, dir); err != nil {
		t.Errorf("a release carrying the value, with a maintainer's value changed: %v", err)
	}
}

// A release's price changes on a chip are its registry entries that apply to the chip, and every
// other price input: the cost model, the chip's hardware entry, the catalog models, the contracts
// the cost model prices with, the engine's lowering and its upstream release (LIF-9, COV-14). A
// test file, another chip's entry, the gate defaults and another contract move nothing.
func TestPriceChangesNameEveryPriceInput(t *testing.T) {
	tree := func(files map[string]string) string {
		root := t.TempDir()
		base := map[string]string{
			"substrate/registry/coefficients/cost-model-example.yaml": setYAML(1100, 1),
			"substrate/kernel/k.go":                                   "package kernel",
			"substrate/catalog/hardware/example-npu.yaml":             "{}",
			"substrate/catalog/hardware/h100.yaml":                    "{}",
			"substrate/catalog/models/m/graph.yaml":                   "{}",
			"substrate/registry/gates/defaults.yaml":                  "min_points: 10",
			"substrate/contracts/vocab/v.go":                          "package vocab",
			"substrate/contracts/c.go":                                "package contracts",
			"substrate/contracts/invariants/i.go":                     "package invariants",
			"substrate/catalog/networks/n.yaml":                       "{}",
			"stack.json":                                              `{"engines": [{"kind": "vllm", "version": "0.35.0"}]}`,
		}
		for k, v := range files {
			base[k] = v
		}
		for rel, body := range base {
			p := filepath.Join(root, filepath.FromSlash(rel))
			if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		return root
	}
	from := tree(nil)
	for name, c := range map[string]struct {
		files    map[string]string
		lowered  bool
		want     string
		upgraded bool
	}{
		"nothing":             {nil, false, "", false},
		"a test file":         {map[string]string{"substrate/kernel/k_test.go": "package kernel"}, false, "", false},
		"another chip":        {map[string]string{"substrate/catalog/hardware/h100.yaml": "{a: 1}"}, false, "", false},
		"the steward's entry": {map[string]string{"substrate/registry/coefficients/cost-model-example.yaml": setYAML(1200, 1)}, false, "cost-model-example/example_step_overhead", false},
		"the cost model":      {map[string]string{"substrate/kernel/k.go": "package kernel // changed"}, false, "the cost model (substrate/kernel)", false},
		"the hardware entry":  {map[string]string{"substrate/catalog/hardware/example-npu.yaml": "{a: 1}"}, false, "the hardware entry of example-npu", false},
		"a model":             {map[string]string{"substrate/catalog/models/m/graph.yaml": "{a: 1}"}, false, "the catalog models", false},
		"the gate defaults":   {map[string]string{"substrate/registry/gates/defaults.yaml": "min_points: 12"}, false, "", false},
		"a package the cost model does not import": {map[string]string{"substrate/contracts/invariants/i.go": "package invariants // changed"}, false, "", false},
		"an imported package":                      {map[string]string{"substrate/contracts/vocab/v.go": "package vocab // changed"}, false, "the package substrate/contracts/vocab, which the cost model imports", false},
		"the root contracts package":               {map[string]string{"substrate/contracts/c.go": "package contracts // changed"}, false, "the package substrate/contracts, which the cost model imports", false},
		"a network":                                {map[string]string{"substrate/catalog/networks/n.yaml": "{a: 1}"}, false, "the catalog networks", false},
		"the lowering":                             {nil, true, "the lowering of vllm", false},
		"the engine release":                       {map[string]string{"stack.json": `{"engines": [{"kind": "vllm", "version": "0.36.0"}]}`}, false, "the engine release of vllm (0.35.0 to 0.36.0)", true},
	} {
		got, upgraded, err := ledger.PriceChanges(from, tree(c.files), "example-npu", "vllm", c.lowered)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Join(got, ", ") != c.want || upgraded != c.upgraded {
			t.Errorf("%s: %q (upgraded %v), want %q (%v)", name, got, upgraded, c.want, c.upgraded)
		}
	}
}

// KernelPackages is the cost model's import set, so no package it prices with is left out of the
// price inputs (COV-14), and every file those packages embed is a price input or named here as
// not a price.
func TestKernelPackagesAreTheCostModelsImports(t *testing.T) {
	cmd := exec.Command("go", "list", "-deps", "-f", "{{.ImportPath}}|{{.Dir}}|{{join .EmbedFiles \",\"}}", "./kernel/...")
	cmd.Dir = ".."
	out, err := cmd.Output()
	if err != nil {
		t.Fatal(err)
	}
	root, err := filepath.Abs("../..")
	if err != nil {
		t.Fatal(err)
	}
	const mod = "github.com/inference-sim/inference-sim/"
	var got []string
	var embedded []string
	for _, l := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		f := strings.SplitN(l, "|", 3)
		p, ok := strings.CutPrefix(f[0], mod)
		if !ok || (p+"/" != "substrate/" && !strings.HasPrefix(p, "substrate/")) || strings.HasPrefix(p+"/", "substrate/kernel/") {
			continue
		}
		got = append(got, p)
		dir, err := filepath.Rel(root, f[1])
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range strings.Split(f[2], ",") {
			if e != "" {
				embedded = append(embedded, filepath.ToSlash(filepath.Join(dir, e)))
			}
		}
	}
	sort.Strings(got)
	if want := slices.Sorted(slices.Values(ledger.KernelPackages)); !slices.Equal(got, want) {
		t.Errorf("the cost model imports %v; KernelPackages is %v", got, want)
	}
	// Registry entries are compared entry by entry; routers, workloads and measurement sources set
	// no price.
	notPrices := []string{"substrate/registry/", "substrate/catalog/routers/", "substrate/catalog/workloads/", "substrate/catalog/measurements/"}
	covered := func(f string) bool {
		for _, in := range ledger.PriceInputs("") {
			if d, top := strings.CutSuffix(in[0], "/*"); top {
				if path.Dir(f) == d {
					return true
				}
			} else if f == in[0] || strings.HasPrefix(f, in[0]+"/") {
				return true
			}
		}
		return slices.ContainsFunc(notPrices, func(p string) bool { return strings.HasPrefix(f, p) })
	}
	for _, f := range embedded {
		if !covered(f) {
			t.Errorf("%s is embedded in a package the cost model imports, and is no price input", f)
		}
	}
}

// The substrate's own findings on a stewarded chip (LIF-9): an entry of the chip below calibrated
// while the ledger holds fit units on it is fit_available, an entry keyed to a kernel no engine
// release publishes is unmatched_entry, and a space in force that does not cover a requirement is
// coverage_drift.
func TestStewardFindingsNameEachTrigger(t *testing.T) {
	st := stewardGrids(t)
	set, err := contracts.ParseCoefficientSet("set", []byte(`kind: CoefficientSet
name: cost-model-example
coefficients:
  - example_step_overhead: {value: 1, units: us_per_step, method: transferred, fitted: false, rationale: from a sibling chip, scope: {hardware: [example-npu]}}
  - everywhere: {value: 1, units: us_per_step, method: assumed, fitted: false, rationale: an assumption, scope: {}}
  - example_kernel: {value: 1, units: us_per_step, method: assumed, fitted: false, rationale: an assumption, scope: {hardware: [example-npu]}, kernel_impls: [{library: examplelib, variant: v, code_hash: `+strings.Repeat("ab", 32)+`}]}
`))
	if err != nil {
		t.Fatal(err)
	}
	srcs := &ledger.Sources{Sources: []ledger.Source{{ID: "example-npu-data", Stewarded: &ledger.Stewarded{Chip: "example-npu"}}}}
	in := ledger.FindingSources{Stewards: st, Sources: srcs, Sets: map[string]*coefficient.Set{"cost-model-example": set},
		Fit: &ledger.Published{Units: []string{"u1"}}, Units: map[string][]ledger.Unit{"example-npu-data": {{UnitID: "u1"}}},
		Required: &steward.Required{Kind: "RequiredConfigurations", Requirements: []steward.Requirement{{Chip: "example-npu", Engine: "vllm",
			Model: "m", Layout: stewardship.Layout{TP: 8, PP: 1, DP: 1}, From: "a dashboard point"}}}}
	triggers := func(in ledger.FindingSources) string {
		f, err := ledger.StewardFindings(in)
		if err != nil {
			t.Fatal(err)
		}
		var out []string
		for _, x := range f {
			out = append(out, x.Engine+":"+x.Trigger)
		}
		return strings.Join(out, " ")
	}
	if got := triggers(in); got != ":fit_available :fit_available :unmatched_entry vllm:coverage_drift" {
		t.Errorf("findings %q", got)
	}
	in.Fit = &ledger.Published{Units: []string{"u2"}}
	in.Required = nil
	if got := triggers(in); got != ":unmatched_entry" {
		t.Errorf("with no fit unit on the chip and no requirement: %q", got)
	}
}

// COV-14: the support error bound is the invariant registry's, so a change to it is a registry
// change; a registry without it is refused.
func TestTheSupportErrorBoundIsTheRegistrys(t *testing.T) {
	dir := t.TempDir()
	if err := os.CopyFS(dir, os.DirFS("../contracts/invariants")); err != nil {
		t.Fatal(err)
	}
	cov := filepath.Join(dir, "cov.yaml")
	raw, err := os.ReadFile(cov)
	if err != nil {
		t.Fatal(err)
	}
	for _, x := range []struct {
		value string
		want  float64
	}{{"15", 15}, {"", 0}} {
		edited := strings.Replace(string(raw), "support_error_bound_pct: 20", "support_error_bound_pct: "+x.value, 1)
		if x.value == "" {
			edited = strings.Replace(string(raw), "    support_error_bound_pct: 20\n", "    other_pct: 20\n", 1)
		}
		if err := os.WriteFile(cov, []byte(edited), 0o644); err != nil {
			t.Fatal(err)
		}
		reg, err := invariants.Load(dir)
		if err != nil {
			t.Fatal(err)
		}
		if got, err := ledger.SupportErrorBoundPct(reg); got != x.want || (err == nil) != (x.want > 0) {
			t.Errorf("bound %q: got %v, %v", x.value, got, err)
		}
	}
}
