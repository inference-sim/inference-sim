package ledger_test

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
	"github.com/inference-sim/inference-sim/substrate/ledger"
	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

const fitUnit = "1111111111111111111111111111111111111111111111111111111111111111"

// stewardGrids writes a catalog with a steward for example-npu, a space for vllm and sglang, and
// a grid of each (type, engine, drawn) given, and loads it.
func stewardGrids(t *testing.T, grids ...stewardship.Grid) *steward.Stewards {
	t.Helper()
	root := t.TempDir()
	put := func(rel string, v any) {
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		b, ok := v.([]byte)
		if !ok {
			b, _ = yaml.Marshal(v)
		}
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	put("hardware/example-npu.yaml", []byte("{}\n"))
	put("models/m/model.yaml", []byte("{}\n"))
	put("workloads/chatbot.yaml", []byte("{}\n"))
	put(steward.RecordsDir+"/example.yaml", stewardship.Record{Kind: stewardship.RecordKind, Organization: "Example Accelerators",
		Team: "example-accelerators/stewards", Contact: "stewards@example.com", Chips: []string{"example-npu"}, RefreshWindowReleases: 1})
	conf := stewardship.Configuration{Model: "m", Layout: stewardship.Layout{TP: 1, PP: 1, DP: 1}, Workload: "chatbot", Concurrency: 1}
	for _, engine := range []string{"sglang", "vllm"} {
		put(fmt.Sprintf("%s/example-npu-%s-v1.yaml", steward.SpacesDir, engine), stewardship.Space{Kind: stewardship.SpaceKind, Chip: "example-npu",
			Engine: engine, Version: 1, Repeats: 1, Sets: []stewardship.Set{{Models: []string{"m"}, Layouts: []stewardship.Layout{conf.Layout},
				Workloads: []string{"chatbot"}, Concurrencies: []int{1}}},
			Fingerprint: stewardship.Fingerprint{Firmware: "1", Driver: "2", Clocks: "c", Power: "p", HostCPU: "h", HostMemory: "m", HarnessCommit: strings.Repeat("ab", 20)},
			Approval:    stewardship.Approval{By: "example-maintainer", Date: "2026-12-01"}})
	}
	index := map[string]int{}
	for i, g := range grids {
		index[g.Engine]++
		g.Kind, g.Chip, g.SpaceVersion, g.Index, g.PartitionVersion, g.SeedSHA256 = stewardship.GridKind, "example-npu", 1, index[g.Engine], 1, strings.Repeat("0", 64)
		g.Seal = strings.Repeat("1", 64)
		if g.Judges == "" {
			g.Judges = fmt.Sprintf("v1.%d.0", i)
		}
		if g.Type == stewardship.GridRelease {
			g.Commit = strings.Repeat("ab", 20)
		}
		if g.Type == stewardship.GridCandidate {
			g.Judges, g.Candidate = fmt.Sprintf("%064x", i), fmt.Sprintf("example-candidate-%d", i)
		}
		drawn, _ := time.Parse(time.RFC3339, g.DrawnAt)
		g.DeadlineNotBefore = stewardship.NotBefore(drawn).Format(time.RFC3339)
		g.Configurations = []stewardship.Configuration{conf}
		put(fmt.Sprintf("%s/%s.yaml", steward.GridsDir, g.ID()), g)
	}
	st, err := steward.Load(root)
	if err != nil {
		t.Fatal(err)
	}
	return st
}

func grid(typ stewardship.GridType, engine, drawn string) stewardship.Grid {
	return stewardship.Grid{Type: typ, Engine: engine, DrawnAt: drawn}
}

// D12, §10.2: each candidate grid of a chip and engine counts once against the stewarded
// source's budget of two between two release cuts; a release grid, another engine's grid and a
// grid before the last cut do not count, and the third grid is refused.
func TestCandidateGridBudget(t *testing.T) {
	c, r := stewardship.GridCandidate, stewardship.GridRelease
	cuts := []steward.Cut{{Version: "v1.1.0", At: "2027-01-05T00:00:00Z"}, {Version: "v1.1.1", At: "2027-02-01T00:00:00Z"}}
	at := time.Date(2027, 1, 20, 0, 0, 0, 0, time.UTC)
	for _, x := range []struct {
		name  string
		grids []stewardship.Grid
		want  int
	}{
		{"none", nil, 0},
		{"one", []stewardship.Grid{grid(c, "vllm", "2027-01-06T00:00:00Z")}, 1},
		{"before the cut", []stewardship.Grid{grid(c, "vllm", "2027-01-04T00:00:00Z"), grid(c, "vllm", "2027-01-06T00:00:00Z")}, 1},
		{"release grids", []stewardship.Grid{grid(r, "vllm", "2027-01-06T00:00:00Z"), grid(r, "vllm", "2027-01-07T00:00:00Z"), grid(c, "vllm", "2027-01-08T00:00:00Z")}, 1},
		{"another engine", []stewardship.Grid{grid(c, "sglang", "2027-01-06T00:00:00Z"), grid(c, "sglang", "2027-01-07T00:00:00Z")}, 0},
		{"two", []stewardship.Grid{grid(c, "vllm", "2027-01-06T00:00:00Z"), grid(c, "vllm", "2027-01-07T00:00:00Z")}, 2},
	} {
		st := stewardGrids(t, x.grids...)
		if got := ledger.GridsSinceCut(st, "example-npu", "vllm", cuts, at); got != x.want {
			t.Errorf("%s: %d candidate grids counted, want %d", x.name, got, x.want)
		}
		cand := &ledger.StewardCandidate{ID: "example-new", Chip: "example-npu", Engine: "vllm", ValuesSHA256: strings.Repeat("e", 64)}
		err := ledger.CheckDrawable(st, cand, cuts, at)
		if (err != nil) != (x.want >= ledger.StewardGridBudget) {
			t.Errorf("%s: drawing another grid: %v", x.name, err)
		}
		// A cut after the two grids gives the chip and engine a new budget.
		if err := ledger.CheckDrawable(st, cand, cuts, at.Add(30*24*time.Hour)); err != nil {
			t.Errorf("%s: after the next cut: %v", x.name, err)
		}
	}
	st := stewardGrids(t, grid(c, "vllm", "2027-01-06T00:00:00Z"))
	judged := &ledger.StewardCandidate{ID: "example-candidate-0", Chip: "example-npu", Engine: "vllm", ValuesSHA256: strings.Repeat("e", 64)}
	if err := ledger.CheckDrawable(st, judged, cuts, at); err == nil {
		t.Error("a candidate was drawn a second grid")
	}
	judged.ID = "example-new"
	st.Records()["example-npu"].Inactive = true
	if err := ledger.CheckDrawable(st, judged, cuts, at); err == nil {
		t.Error("a chip with an inactive steward was drawn a candidate grid")
	}
	// A grid drawn under an earlier partition version's seed still spends budget and
	// judges its candidate: a new seed resets neither (`ledger check` refuses a forged one).
	st = stewardGrids(t, grid(c, "vllm", "2027-01-06T00:00:00Z"), grid(c, "vllm", "2027-01-07T00:00:00Z"))
	for _, g := range st.Grids() {
		g.SeedSHA256 = strings.Repeat("f", 64)
	}
	judged.ID = "example-candidate-0"
	if n := ledger.GridsSinceCut(st, "example-npu", "vllm", cuts, at); n != 2 {
		t.Errorf("%d of 2 grids of an earlier seed counted against the budget", n)
	}
	if err := ledger.CheckDrawable(st, judged, cuts, at); err == nil || !strings.Contains(err.Error(), "already judged") {
		t.Errorf("a candidate judged on a grid of an earlier seed was drawn again: %v", err)
	}
	if ledger.StewardGridBudget != 2 {
		t.Errorf("the budget is %d candidate grids; D12 sets it at two", ledger.StewardGridBudget)
	}
}

// candidateSet is a set with one calibrated entry for example-npu citing the fit unit, and one
// entry for another chip that is not the candidate's.
func candidateSet(edit func(*coefficient.Entry)) *coefficient.Set {
	e := coefficient.Entry{Name: "example_step_overhead", Value: 1200, Units: "us_per_step", Method: vocab.MethodCalibrated, Fitted: true,
		Scope: coefficient.Scope{Hardware: []string{"example-npu"}}, Rationale: "fitted", Validated: coefficient.MetricList{"tpot_us"},
		Sources: []coefficient.Source{{Kind: vocab.SourceMeasuredCase, Cite: ledger.FitUnitCite + fitUnit, Role: vocab.RolePrimary}}}
	if edit != nil {
		edit(&e)
	}
	other := e
	other.Scope.Hardware = []string{"h100"}
	return &coefficient.Set{Kind: "CoefficientSet", Name: "cost-model-example", Coefficients: []coefficient.Entry{e, other}}
}

func candidateFor(t *testing.T, set *coefficient.Set) *ledger.StewardCandidate {
	t.Helper()
	h, err := ledger.ValuesHash(ledger.CandidateEntries(set, "example-npu"))
	if err != nil {
		t.Fatal(err)
	}
	return &ledger.StewardCandidate{Kind: ledger.KindStewardCandidate, ID: "example-npu-vllm-step-1", Chip: "example-npu", Engine: "vllm",
		Set: set.Name, ValuesSHA256: h}
}

// VAL-6, D12: a candidate grid with a missing point fails on every lane, whatever the lanes
// show; the landed values must hash to the pre-registered hash; every fitted value is measured
// or calibrated and cites fit units on the fit list; nothing is judged before the deadline.
func TestStewardVerdict(t *testing.T) {
	fit := &ledger.Published{Kind: ledger.PublishedKind, Role: ledger.RoleFit, Units: []string{fitUnit}}
	set := candidateSet(nil)
	c := candidateFor(t, set)
	g := &stewardship.Grid{Type: stewardship.GridCandidate, Chip: "example-npu", Engine: "vllm", Index: 2, Candidate: c.ID, Judges: c.ValuesSHA256,
		Configurations: make([]stewardship.Configuration, 10)}
	closed := func(missing int) *steward.GridStatus {
		return &steward.GridStatus{Grid: g, Closed: true, Resolved: true, Missing: make([]stewardship.Configuration, missing)}
	}
	lanes := func(pass ...bool) *ledger.StewardLanes {
		l := &ledger.StewardLanes{Kind: ledger.KindStewardLanes, Candidate: c.ID, ValuesSHA256: c.ValuesSHA256}
		for i, p := range pass {
			l.Lanes = append(l.Lanes, ledger.LaneOutcome{Lane: fmt.Sprintf("workload=w%d", i), Passed: p})
		}
		return l
	}
	for _, x := range []struct {
		name    string
		missing int
		lanes   *ledger.StewardLanes
		passed  bool
	}{
		{"every lane passes", 0, lanes(true, true), true},
		{"a lane fails", 0, lanes(true, false), false},
		{"one missing point", 1, lanes(true, true), false},
		{"not yet judged", 0, nil, false},
	} {
		v, err := ledger.JudgeCandidate(c, set, fit, closed(x.missing), x.lanes)
		if err != nil {
			t.Fatalf("%s: %v", x.name, err)
		}
		if v.Passed != x.passed || v.Missing != x.missing {
			t.Errorf("%s: passed %v with %d missing, want %v", x.name, v.Passed, v.Missing, x.passed)
		}
		for _, l := range v.Lanes {
			if x.missing > 0 && l.Passed {
				t.Errorf("%s: lane %s passed with a missing point", x.name, l.Lane)
			}
		}
	}
	other := lanes(true)
	other.ValuesSHA256 = strings.Repeat("0", 64)
	if _, err := ledger.JudgeCandidate(c, set, fit, closed(0), other); err == nil {
		t.Error("lanes scored with other values were accepted")
	}
	open := closed(0)
	open.Closed = false
	if _, err := ledger.JudgeCandidate(c, set, fit, open, lanes(true)); err == nil {
		t.Error("a candidate was judged before its grid's deadline")
	}
	for name, edit := range map[string]func(*coefficient.Entry){
		"other values":   func(e *coefficient.Entry) { e.Value = 1100 },
		"assumed":        func(e *coefficient.Entry) { e.Method = vocab.MethodAssumed },
		"no fit unit":    func(e *coefficient.Entry) { e.Sources = nil },
		"not a fit unit": func(e *coefficient.Entry) { e.Sources[0].Cite = ledger.FitUnitCite + strings.Repeat("2", 64) },
		"another chip's": func(e *coefficient.Entry) { e.Scope.Hardware = []string{"example-npu", "h100"} },
	} {
		landed := candidateSet(edit)
		pre := c
		if name != "other values" && name != "another chip's" {
			pre = candidateFor(t, landed) // the steward pre-registered these values
		}
		judged := closed(0)
		own := *g
		own.Judges = pre.ValuesSHA256
		judged.Grid = &own
		if _, err := ledger.JudgeCandidate(pre, landed, fit, judged, lanes(true)); err == nil {
			t.Errorf("%s: the values were judged", name)
		}
	}
}

// The hash covers every field of the chip's entries and nothing outside them.
func TestValuesHashCoversExactlyTheCandidatesEntries(t *testing.T) {
	h := candidateFor(t, candidateSet(nil)).ValuesSHA256
	moved := candidateSet(nil)
	moved.Coefficients[1].Value = 1
	if got := candidateFor(t, moved).ValuesSHA256; got != h {
		t.Error("another chip's entry moved the candidate's hash")
	}
	// An entry shared with another chip is not the steward's to change.
	moved.Coefficients[1].Scope.Hardware = []string{"example-npu", "h100"}
	if got := candidateFor(t, moved).ValuesSHA256; got != h {
		t.Error("an entry shared with another chip moved the candidate's hash")
	}
	for name, edit := range map[string]func(*coefficient.Entry){
		"value":  func(e *coefficient.Entry) { e.Value = 1200.5 },
		"method": func(e *coefficient.Entry) { e.Method = vocab.MethodMeasured },
		"cite":   func(e *coefficient.Entry) { e.Sources[0].Cite += "0" },
	} {
		if got := candidateFor(t, candidateSet(edit)).ValuesSHA256; got == h {
			t.Errorf("a change of %s kept the hash", name)
		}
	}
}

// VAL-6: a candidate is scored with the release's set in which only the chip's entries are the
// candidate's; the candidate's other entries, wherever its pull request branched, are not.
func TestTheCandidateSetIsTheReleasesWithTheChipsEntriesReplaced(t *testing.T) {
	entry := func(name string, v float64, hw string) string {
		return fmt.Sprintf("  - %s: {value: %g, units: us_per_step, method: calibrated, fitted: true, scope: {hardware: [%s]}}\n", name, v, hw)
	}
	set := func(name string, entries ...string) []byte {
		return []byte("kind: CoefficientSet\nname: " + name + "\ncoefficients:\n" + strings.Join(entries, ""))
	}
	release := set("cost-model-example", entry("a", 1, "example-npu"), entry("b", 2, "h100"), entry("c", 3, "example-npu"))
	candidate := set("cost-model-example", entry("a", 10, "example-npu"), entry("b", 20, "h100"), entry("d", 40, "example-npu"))
	parse := func(raw []byte) *coefficient.Set {
		s, err := contracts.ParseCoefficientSet("set", raw)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	h, err := ledger.ValuesHash(ledger.CandidateEntries(parse(candidate), "example-npu"))
	if err != nil {
		t.Fatal(err)
	}
	out, err := ledger.CandidateSet(release, candidate, "example-npu", h)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, e := range parse(out).Coefficients {
		got = append(got, fmt.Sprintf("%s=%g", e.Name, e.Value))
	}
	if want := "a=10 d=40 b=2"; strings.Join(got, " ") != want {
		t.Errorf("the candidate set holds %v, want %s", got, want)
	}
	if _, err := ledger.CandidateSet(release, candidate, "example-npu", strings.Repeat("0", 64)); err == nil {
		t.Error("values other than the pre-registered ones were scored")
	}
	if _, err := ledger.CandidateSet(set("cost-model-other", entry("b", 2, "h100")), candidate, "example-npu", h); err == nil {
		t.Error("the candidate replaced another set")
	}
}
