package steward

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
)

// Cases are the fixtures under testdata/cases, each an overlay of a catalog, with what Check
// must refuse in it. ledger's differential test reads the same fixtures.
var cases = map[string][]string{
	"ok":       nil,
	"attempts": nil,
	"grid-off-space": {`stewardship/grids/example-npu-vllm-1.yaml: error: configurations[1]: tiny-llm tp1-pp1-dp1 chatbot c4 is not a configuration of space version 1`,
		`stewardship/grids/example-npu-vllm-3.yaml: error: index: chip example-npu and engine vllm have no grid 2; grids count from 1 with no gap`,
		`stewardship/grids/misnamed.yaml: error: candidate: example-c already has grid example-npu-vllm-3; a candidate is judged on one grid (D12)`,
		`stewardship/grids/misnamed.yaml: error: index: the file is misnamed.yaml; grid 4 of chip example-npu and engine vllm is example-npu-vllm-4.yaml`},
	"attempt-off-grid": {`stewardship/attempts/example-npu-vllm-1/first.yaml: error: attempts[0].configuration: tiny-llm tp1-pp1-dp1 chatbot c2 is not drawn on grid example-npu-vllm-1`,
		`stewardship/attempts/example-npu-vllm-9/x.yaml: error: grid: "example-npu-vllm-1", but the file is in the directory of grid example-npu-vllm-9`,
		`stewardship/attempts/example-npu-vllm-9/y.yaml: error: grid: no grid example-npu-vllm-9 under stewardship/grids`},
	"attempt-malformed": {`stewardship/attempts/example-npu-vllm-1/first.yaml: error: attempts[0].image_digest: "latest" is not sha256:<64 hex>`,
		`stewardship/attempts/example-npu-vllm-1/first.yaml: error: attempts[1].data: required: a measured attempt pins its data`},
	"unknown-chip":      {`stewardship/records/example.yaml: error: chips[0]: "no-such-chip" is not a catalog chip`},
	"two-records":       {`stewardship/records/b.yaml: error: chips[0]: "example-npu" is also in stewardship/records/a.yaml`},
	"unstewarded-space": {`stewardship/spaces/h100-vllm-v1.yaml: error: chip: "h100" is in no stewardship record`},
	"version-gap":       {`stewardship/spaces/example-npu-vllm-v3.yaml: error: version: chip example-npu and engine vllm have no space version 2`},
	"misnamed":          {`stewardship/spaces/example-npu-vllm-v2.yaml: error: version: the file is example-npu-vllm-v2.yaml; version 1 of chip example-npu and engine vllm is example-npu-vllm-v1.yaml`},
	"undecodable":       {`stewardship/spaces/example-npu-vllm-v1.yaml: stewardship/spaces/example-npu-vllm-v1.yaml: yaml: unmarshal errors`},
	"malformed": {`stewardship/records/example.yaml: error: team: "" is not a GitHub team`,
		`stewardship/spaces/example-npu-vllm-v1.yaml: error: repeats: 0, want 1 or more`},
	"unknown-model": {`error: sets[0].models[0]: "no-such-model" is not a catalog model`,
		`error: sets[0].workloads[0]: "no-such-workload" is not a catalog workload`},
	"uncovered": {`stewardship/spaces/example-npu-vllm-v1.yaml: error: sets: no configuration runs tiny-llm on tp2-pp1-dp1, which a dashboard point requires`},
	"steward-approved": {`stewardship/spaces/example-npu-vllm-v1.yaml: error: approval.by: example-former-member acts for the steward ` +
		`(left example-accelerators/stewards on 2026-10-01, 1 MINOR or MAJOR release(s) before, within the 1-release refresh window)`},
}

// fixture builds a catalog: the validator's fixture catalog, a fictional chip example-npu, and
// the case's overlay. It returns the root and the case's inputs.
func fixture(t *testing.T, name string) (string, Inputs) {
	t.Helper()
	root := t.TempDir()
	copyTree(t, filepath.Join("..", "cmd", "validate-catalog", "testdata", "catalog-ok"), root)
	chip, err := os.ReadFile(filepath.Join(root, "hardware", "h100.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "hardware", "example-npu.yaml"), chip, 0o644); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join("testdata", "cases", name)
	copyTree(t, filepath.Join(dir, "stewardship"), filepath.Join(root, "stewardship"))
	req, mem := filepath.Join(dir, "require.yaml"), filepath.Join(dir, "members.yaml")
	if _, err := os.Stat(req); err != nil {
		req = ""
	}
	if _, err := os.Stat(mem); err != nil {
		mem = ""
	}
	in, err := LoadInputs(req, mem)
	if err != nil {
		t.Fatal(err)
	}
	return root, in
}

func copyTree(t *testing.T, from, to string) {
	t.Helper()
	err := filepath.Walk(from, func(p string, info os.FileInfo, err error) error {
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(from, p)
		if info.IsDir() {
			return os.MkdirAll(filepath.Join(to, rel), 0o755)
		}
		b, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		return os.WriteFile(filepath.Join(to, rel), b, 0o644)
	})
	if err != nil {
		t.Fatal(err)
	}
}

func lines(files []File) string {
	var out []string
	for _, f := range files {
		out = append(out, f.Lines()...)
	}
	return strings.Join(out, "\n")
}

// Each fixture is refused naming the file and the field, or, for ok, passes.
func TestCheckRefusesEachCaseNamingTheField(t *testing.T) {
	for name, want := range cases {
		t.Run(name, func(t *testing.T) {
			root, in := fixture(t, name)
			files, err := Check(root, in)
			if err != nil {
				t.Fatal(err)
			}
			got := lines(files)
			if want == nil && got != "" {
				t.Fatalf("a well-formed stewardship was refused:\n%s", got)
			}
			for _, w := range want {
				if !strings.Contains(got, w) {
					t.Errorf("no line holds %q:\n%s", w, got)
				}
			}
		})
	}
}

// Without the inputs, coverage and the approver are not judged: the input is what states them.
func TestInputsAreWhatCoverageAndTheApproverAreCheckedAgainst(t *testing.T) {
	for _, name := range []string{"uncovered", "steward-approved"} {
		root, _ := fixture(t, name)
		files, err := Check(root, Inputs{})
		if err != nil {
			t.Fatal(err)
		}
		if got := lines(files); got != "" {
			t.Errorf("%s with no inputs: %s", name, got)
		}
	}
}

// LIF-8 is judged when a space merges: against a merge base that holds the space, a later
// member of the team does not refuse it; a space new against the base is still judged.
func TestTheApproverIsJudgedOnlyForSpacesNewAgainstTheBase(t *testing.T) {
	root, in := fixture(t, "steward-approved")
	in.Base = root
	files, err := Check(root, in)
	if err != nil {
		t.Fatal(err)
	}
	if got := lines(files); got != "" {
		t.Errorf("a merged space was judged again: %s", got)
	}
	in.Base, _ = fixture(t, "ok")
	if err := os.Remove(filepath.Join(in.Base, SpacesDir, "example-npu-vllm-v1.yaml")); err != nil {
		t.Fatal(err)
	}
	files, err = Check(root, in)
	if err != nil {
		t.Fatal(err)
	}
	if got := lines(files); !strings.Contains(got, "approval.by: example-former-member acts for the steward") {
		t.Errorf("a space new against the base was not judged: %q", got)
	}
	// The approver is judged against the record in force: a pull request that adds a space and
	// rewrites its steward's team or window, or writes its record, is refused.
	rec := filepath.Join(root, RecordsDir, "example.yaml")
	body, err := os.ReadFile(rec)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct{ name, base string }{{"changed", "refresh_window_releases: 1"}, {"new", ""}} {
		baseRec := filepath.Join(in.Base, RecordsDir, "example.yaml")
		if c.base == "" {
			if err := os.Remove(baseRec); err != nil {
				t.Fatal(err)
			}
		} else if err := os.WriteFile(baseRec, []byte(strings.Replace(string(body), c.base, "refresh_window_releases: 3", 1)), 0o644); err != nil {
			t.Fatal(err)
		}
		files, err = Check(root, in)
		if err != nil {
			t.Fatal(err)
		}
		if got := lines(files); !strings.Contains(got, "chip: stewardship/records/example.yaml is not the merge base's") {
			t.Errorf("a %s record in a pull request that adds a space: %q", c.name, got)
		}
	}
}

// LIF-8: a person acts for a steward while on its team and for one refresh window after
// leaving it; a window of W releases closes at the (W+1)-th MINOR or MAJOR cut (LIF-9).
func TestActsFor(t *testing.T) {
	m := &Membership{Kind: "TeamMembership",
		Teams:    []Team{{Team: "o/t", Members: []string{"now"}, Departed: []Departure{{Login: "left", Left: "2026-01-10"}}}},
		Releases: []Release{{"v1.1.0", "2026-02-01"}, {"v1.1.1", "2026-02-15"}, {"v1.2.0", "2026-03-01"}, {"v2.0.0", "2026-04-01"}}}
	for _, c := range []struct {
		login, date string
		window      int
		acts        bool
	}{
		{"now", "2027-01-01", 1, true},
		{"NOW", "2027-01-01", 1, true},
		{"left", "2026-01-01", 1, true},  // before leaving
		{"left", "2026-02-20", 1, true},  // one cut since; a patch does not count
		{"left", "2026-03-01", 1, false}, // the second cut closes a one-release window
		{"left", "2026-03-01", 2, true},
		{"left", "2026-04-01", 2, false},
		{"stranger", "2026-01-01", 1, false},
	} {
		if got, why := m.ActsFor("o/t", c.login, c.date, c.window); got != c.acts {
			t.Errorf("%s on %s, window %d: acts %v (%s), want %v", c.login, c.date, c.window, got, why, c.acts)
		}
	}
	if acts, _ := m.ActsFor("o/other", "stranger", "2026-01-01", 1); !acts {
		t.Error("an approver was cleared against a team the input does not list")
	}
}

// D12: a merged space version or request is never changed or removed; a new version may be
// added.
func TestCheckSpacesAgainstBase(t *testing.T) {
	base, _ := fixture(t, "version-gap")
	cand, _ := fixture(t, "version-gap")
	if err := CheckSpacesAgainstBase(base, cand); err != nil {
		t.Fatalf("an unchanged tree was refused: %v", err)
	}
	if err := os.WriteFile(filepath.Join(cand, SpacesDir, "example-npu-vllm-v2.yaml"), []byte("added\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := CheckSpacesAgainstBase(base, cand); err != nil {
		t.Errorf("adding a version was refused: %v", err)
	}
	v1 := filepath.Join(cand, SpacesDir, "example-npu-vllm-v1.yaml")
	if err := os.WriteFile(v1, []byte("changed\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(cand, SpacesDir, "example-npu-vllm-v3.yaml")); err != nil {
		t.Fatal(err)
	}
	err := CheckSpacesAgainstBase(base, cand)
	if err == nil || !strings.Contains(err.Error(), "example-npu-vllm-v1.yaml: changed") || !strings.Contains(err.Error(), "example-npu-vllm-v3.yaml: removed") {
		t.Errorf("a changed and a removed version: %v", err)
	}
	// A merged request for a release grid is kept as merged.
	req := []byte("kind: ReleaseGridRequest\nchip: example-npu\nengine: vllm\n")
	for _, dir := range []string{base, cand} {
		if err := os.MkdirAll(filepath.Join(dir, RequestsDir), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, RequestsDir, "example-npu-vllm-1.yaml"), req, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Remove(filepath.Join(cand, RequestsDir, "example-npu-vllm-1.yaml")); err != nil {
		t.Fatal(err)
	}
	if err := CheckSpacesAgainstBase(base, cand); err == nil || !strings.Contains(err.Error(), "example-npu-vllm-1.yaml: removed") {
		t.Errorf("a removed request: %v", err)
	}
	ledgerOnly := t.TempDir()
	if err := os.Mkdir(filepath.Join(ledgerOnly, "ledger"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := CheckSpacesAgainstBase(ledgerOnly, cand); err == nil || !strings.Contains(err.Error(), "not the merge base's whole catalog") {
		t.Errorf("a base holding only the ledger: %v", err)
	}
}

// Load answers, for a chip, which record covers it and so whether its steward is active.
func TestLoadAnswersForAChip(t *testing.T) {
	root, _ := fixture(t, "ok")
	s, err := Load(root)
	if err != nil {
		t.Fatal(err)
	}
	r, ok := s.Steward("example-npu")
	if !ok || r.Organization != "Example Accelerators" || r.Team != "example-accelerators/stewards" || r.RefreshWindowReleases != 1 || r.Inactive {
		t.Errorf("example-npu: %+v, %v", r, ok)
	}
	if _, ok := s.Steward("h100"); ok {
		t.Error("an unstewarded chip has a steward")
	}
	bad, _ := fixture(t, "two-records")
	if _, err := Load(bad); err == nil {
		t.Error("Load read records that Check refuses")
	}
}

// A night records who left each team since the last night, on that day, and keeps every earlier
// departure; a team the night could not read keeps its record (LIF-8).
func TestRecordMembershipRecordsDepartures(t *testing.T) {
	before := &Membership{Kind: "TeamMembership", Teams: []Team{
		{Team: "example-accelerators/stewards", Members: []string{"a", "b", "c"}, Departed: []Departure{{Login: "z", Left: "2026-10-01"}}},
		{Team: "example-other/stewards", Members: []string{"x"}}}}
	m := RecordMembership(before, map[string][]string{"example-accelerators/stewards": {"C", "a", "d"}}, "2026-12-24")
	team := m.Teams[0]
	if team.Team != "example-accelerators/stewards" || strings.Join(team.Members, ",") != "C,a,d" {
		t.Fatalf("members: %+v", team)
	}
	if len(team.Departed) != 2 || team.Departed[0].Login != "z" || team.Departed[1] != (Departure{Login: "b", Left: "2026-12-24"}) {
		t.Errorf("departures: %+v", team.Departed)
	}
	if len(m.Teams) != 2 || m.Teams[1].Members[0] != "x" {
		t.Errorf("an unread team: %+v", m.Teams)
	}
	m.Releases = []Release{{Version: "v1.2.0", Date: "2027-01-10"}, {Version: "v1.3.0", Date: "2027-02-10"}}
	for date, want := range map[string]bool{"2027-01-11": true, "2027-02-11": false} {
		if got, _ := m.ActsFor("example-accelerators/stewards", "b", date, 1); got != want {
			t.Errorf("b on %s acts %v, want %v", date, got, want)
		}
	}
}

// D12: coverage is held at merge. A space the merge base holds is not refused for a requirement
// added later; that drift is a refresh finding (CoverageGaps). A space new against the base is.
func TestCoverageIsHeldOnlyOnSpacesNewAgainstTheBase(t *testing.T) {
	root, in := fixture(t, "uncovered")
	st, err := Load(root)
	if err != nil {
		t.Fatal(err)
	}
	if gaps := CoverageGaps(st, in.Required); len(gaps) != 1 {
		t.Errorf("coverage gaps %v, want the one space", gaps)
	}
	in.Base = root
	files, err := Check(root, in)
	if err != nil {
		t.Fatal(err)
	}
	if got := lines(files); got != "" {
		t.Errorf("a merged space was refused for coverage: %s", got)
	}
	in.Base, _ = fixture(t, "ok")
	if err := os.Remove(filepath.Join(in.Base, SpacesDir, "example-npu-vllm-v1.yaml")); err != nil {
		t.Fatal(err)
	}
	files, _ = Check(root, in)
	if got := lines(files); !strings.Contains(got, "no configuration runs tiny-llm") {
		t.Errorf("a space new against the base was not judged for coverage: %q", got)
	}
}

// D12: a draw is recorded once, a release draws one grid per chip and engine, and a committed
// grid passes only as the copy of its recorded draw.
func TestOnlyARecordedDrawIsAGrid(t *testing.T) {
	root, in := fixture(t, "attempts")
	st, err := Load(root)
	if err != nil {
		t.Fatal(err)
	}
	g := *st.Grids()[0]
	d := &Draws{Kind: DrawsKind}
	req := func(n int) string { return fmt.Sprintf("%s-%s-%d", g.Chip, g.Engine, n) }
	// A release grid answers a request, and a request is answered once (D12).
	if err := d.Record([]*stewardship.Grid{&g}, nil); err == nil || !strings.Contains(err.Error(), "answers no request") {
		t.Errorf("a release grid answering no request: %v", err)
	}
	if err := d.Record([]*stewardship.Grid{&g}, []Answer{{req(1), g.ID()}}); err != nil {
		t.Fatal(err)
	}
	if err := d.Record(nil, []Answer{{req(1), g.ID()}}); err == nil || !strings.Contains(err.Error(), "answered twice") {
		t.Errorf("a request answered twice: %v", err)
	}
	if err := d.Record(nil, []Answer{{"other-chip-vllm-1", g.ID()}}); err == nil || !strings.Contains(err.Error(), "no recorded release grid of its chip and engine") {
		t.Errorf("an answer by a grid of another chip: %v", err)
	}
	if err := d.Record(nil, []Answer{{req(2), g.ID()}}); err != nil {
		t.Errorf("a second request answered by the grid already drawn: %v", err)
	}
	if err := d.Record([]*stewardship.Grid{&g}, nil); err == nil {
		t.Error("a grid was recorded twice")
	}
	second := g
	second.Index++
	if err := d.Record([]*stewardship.Grid{&second}, []Answer{{req(3), second.ID()}}); err == nil || !strings.Contains(err.Error(), "a release draws one") {
		t.Errorf("a second release grid for %s: %v", g.Judges, err)
	}
	for name, c := range map[string]struct {
		draws *Draws
		want  string
	}{
		"recorded":     {d, ""},
		"not recorded": {&Draws{Kind: DrawsKind}, "is not the draw the drawing job recorded"},
		"edited":       {&Draws{Kind: DrawsKind, Grids: []stewardship.Grid{func() stewardship.Grid { e := g; e.DrawnAt = "2027-01-03T00:00:00Z"; return e }()}}, "is not the draw the drawing job recorded"},
	} {
		in.Draws = c.draws
		files, err := Check(root, in)
		if err != nil {
			t.Fatal(err)
		}
		if got := lines(files); (c.want == "" && got != "") || !strings.Contains(got, c.want) {
			t.Errorf("%s: %q", name, got)
		}
	}
}

// LIF-8: a new space's approver is the person whose standing APPROVED review GitHub holds, with
// write access, and is judged on the day of that review, not the day the file states.
func TestTheApproverIsTheGitHubReviewer(t *testing.T) {
	root, in := fixture(t, "ok")
	// example-maintainer left the team on 2026-10-01; the second MINOR cut since, on 2026-11-30,
	// closed its window, so it may approve on the file's day (2026-12-01) and not before.
	in.Membership = &Membership{Kind: "TeamMembership",
		Teams:    []Team{{Team: "example-accelerators/stewards", Members: []string{"example-engineer"}, Departed: []Departure{{Login: "example-maintainer", Left: "2026-10-01"}}}},
		Releases: []Release{{"v1.5.0", "2026-11-10"}, {"v1.6.0", "2026-11-30"}}}
	head := strings.Repeat("ab", 20)
	review := func(login, state, at, perm string) Review {
		return Review{Login: login, State: state, SubmittedAt: at, CommitID: head, Permission: perm}
	}
	earlier := review("example-maintainer", "APPROVED", "2026-12-02T10:00:00Z", "write")
	earlier.CommitID = strings.Repeat("cd", 20)
	for _, c := range []struct {
		name    string
		reviews []Review
		want    string
	}{
		{"approved", []Review{review("example-maintainer", "APPROVED", "2026-12-02T10:00:00Z", "write")}, ""},
		{"approved, then a comment", []Review{review("example-maintainer", "APPROVED", "2026-12-02T10:00:00Z", "maintain"),
			review("example-maintainer", "COMMENTED", "2026-12-03T10:00:00Z", "maintain")}, ""},
		{"no review", nil, "GitHub holds no standing APPROVED review"},
		{"an approval of an earlier commit", []Review{earlier}, "GitHub holds no standing APPROVED review"},
		{"another approver", []Review{review("example-other", "APPROVED", "2026-12-02T10:00:00Z", "admin")}, "GitHub holds no standing APPROVED review"},
		{"read access only", []Review{review("example-maintainer", "APPROVED", "2026-12-02T10:00:00Z", "read")}, "GitHub holds no standing APPROVED review"},
		{"changes requested after", []Review{review("example-maintainer", "APPROVED", "2026-12-02T10:00:00Z", "write"),
			review("example-maintainer", "CHANGES_REQUESTED", "2026-12-03T10:00:00Z", "write")}, "GitHub holds no standing APPROVED review"},
		{"approved while acting for the steward", []Review{review("example-maintainer", "APPROVED", "2026-11-15T10:00:00Z", "write")},
			"example-maintainer acts for the steward"},
	} {
		in.Approvals = &Approvals{Kind: ApprovalsKind, Head: head, Reviews: c.reviews}
		files, err := Check(root, in)
		if err != nil {
			t.Fatal(err)
		}
		if got := lines(files); (c.want == "") != (got == "") || !strings.Contains(got, c.want) {
			t.Errorf("%s: %q, want %q", c.name, got, c.want)
		}
	}
}

// D12: a request for a release grid names a stewarded chip and an engine with a space in force,
// under <chip>-<engine>-<n>.yaml with n counting from 1, and a new one is the steward team's: its
// pull request's author or a standing approver of its head commit is on the chip's team (LIF-8).
func TestARequestNamesAStewardedSpaceAndIsTheTeams(t *testing.T) {
	root, in := fixture(t, "ok")
	body := func(chip, engine string) string {
		return "kind: ReleaseGridRequest\nchip: " + chip + "\nengine: " + engine + "\n"
	}
	write := func(files map[string]string) {
		t.Helper()
		if err := os.RemoveAll(filepath.Join(root, RequestsDir)); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(filepath.Join(root, RequestsDir), 0o755); err != nil {
			t.Fatal(err)
		}
		for name, b := range files {
			if err := os.WriteFile(filepath.Join(root, RequestsDir, name), []byte(b), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	npu := body("example-npu", "vllm")
	for _, c := range []struct {
		name  string
		files map[string]string
		want  string
	}{
		{"requested", map[string]string{"example-npu-vllm-1.yaml": npu, "example-npu-vllm-2.yaml": npu}, ""},
		{"another chip", map[string]string{"h100-vllm-1.yaml": body("h100", "vllm")}, "is in no stewardship record"},
		{"another engine", map[string]string{"example-npu-sglang-1.yaml": body("example-npu", "sglang")}, "has no measurement space"},
		{"misnamed", map[string]string{"example-npu-vllm-v1.yaml": npu}, "the file is example-npu-vllm-v1.yaml"},
		{"zero-padded", map[string]string{"example-npu-vllm-01.yaml": npu}, "the file is example-npu-vllm-01.yaml"},
		{"a gap", map[string]string{"example-npu-vllm-1.yaml": npu, "example-npu-vllm-3.yaml": npu}, "have no request 2"},
	} {
		write(c.files)
		files, err := Check(root, in)
		if err != nil {
			t.Fatal(err)
		}
		if got := lines(files); (c.want == "") != (got == "") || !strings.Contains(got, c.want) {
			t.Errorf("%s: %q, want %q", c.name, got, c.want)
		}
	}

	// The approval check: the author or a standing approver is on the team now.
	write(map[string]string{"example-npu-vllm-1.yaml": npu})
	in.Membership = &Membership{Kind: "TeamMembership", Teams: []Team{{Team: "example-accelerators/stewards", Members: []string{"example-engineer"},
		Departed: []Departure{{Login: "example-former-member", Left: "2026-10-01"}}}}}
	in.Base = t.TempDir()
	head := strings.Repeat("ab", 20)
	approve := func(login, commit string) Review {
		return Review{Login: login, State: "APPROVED", SubmittedAt: "2026-12-02T10:00:00Z", CommitID: commit, Permission: "read"}
	}
	for _, c := range []struct {
		name    string
		author  string
		reviews []Review
		ok      bool
	}{
		{"by a team member", "example-engineer", nil, true},
		{"approved by a team member", "example-maintainer", []Review{approve("example-engineer", head)}, true},
		{"by a maintainer alone", "example-maintainer", []Review{approve("example-maintainer", head)}, false},
		{"approved by a former member", "example-maintainer", []Review{approve("example-former-member", head)}, false},
		{"approved at an earlier commit", "example-maintainer", []Review{approve("example-engineer", strings.Repeat("cd", 20))}, false},
	} {
		in.Approvals = &Approvals{Kind: ApprovalsKind, Head: head, Author: c.author, Reviews: c.reviews}
		files, err := Check(root, in)
		if err != nil {
			t.Fatal(err)
		}
		if got := lines(files); strings.Contains(got, "is a member of") == c.ok {
			t.Errorf("%s: %q", c.name, got)
		}
	}
}
