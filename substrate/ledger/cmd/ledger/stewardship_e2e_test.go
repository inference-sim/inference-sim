package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
	"github.com/inference-sim/inference-sim/substrate/ledger"
	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

// stewardRun is a fictional steward's whole procedure (§12.11) in a scratch substrate tree,
// driven through the ledger command as the jobs and the steward run it. Each step is a method,
// so a later step (support levels, the stewarded band) extends the run.
type stewardRun struct {
	t    *testing.T
	root string
	// fitUnit is a training unit of the steward whose key draws fit, which the candidate cites.
	fitUnit string
	// attempts counts the attempts written, so each pins data of its own.
	attempts int
}

const (
	e2eSeed   = "5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a"
	e2eSource = "example-npu-data"
	e2eCommit = "89abcdef0123456789abcdef0123456789abcdef"
)

func (s *stewardRun) path(rel string) string { return filepath.Join(s.root, filepath.FromSlash(rel)) }

func (s *stewardRun) write(rel, body string) {
	s.t.Helper()
	if err := os.MkdirAll(filepath.Dir(s.path(rel)), 0o755); err != nil {
		s.t.Fatal(err)
	}
	if err := os.WriteFile(s.path(rel), []byte(body), 0o644); err != nil {
		s.t.Fatal(err)
	}
}

func (s *stewardRun) writeYAML(rel string, v any) {
	s.t.Helper()
	b, err := yaml.Marshal(v)
	if err != nil {
		s.t.Fatal(err)
	}
	s.write(rel, string(b))
}

// ledger runs the command and requires exit 0, returning its output.
func (s *stewardRun) ledger(args ...string) string {
	s.t.Helper()
	var out, errb bytes.Buffer
	if code := run(args, &out, &errb); code != 0 {
		s.t.Fatalf("ledger %v: exit %d\n%s%s", args, code, out.String(), errb.String())
	}
	return out.String()
}

// refused runs the command and requires exit 1 with want in its error.
func (s *stewardRun) refused(want string, args ...string) {
	s.t.Helper()
	var out, errb bytes.Buffer
	if code := run(args, &out, &errb); code != 1 || !strings.Contains(errb.String(), want) {
		s.t.Fatalf("ledger %v: exit %d, want 1 naming %q\n%s%s", args, code, want, out.String(), errb.String())
	}
}

func (s *stewardRun) ledgerDir() string { return s.path("catalog/ledger") }
func (s *stewardRun) gates() string     { return s.path("registry/gates") }

func (s *stewardRun) stewards() *steward.Stewards {
	s.t.Helper()
	st, err := steward.Load(s.path("catalog"))
	if err != nil {
		s.t.Fatal(err)
	}
	return st
}

// e2eSpace is a steward's space of the deployments e2eLayouts gives, at two concurrencies.
const e2eSpace = `kind: MeasurementSpace
chip: example-npu
engine: vllm
version: 1
sets:
  - models: [tiny-llm]
    layouts: [%s]
    workloads: [chatbot]
    concurrencies: [1, 8]
repeats: 3
fingerprint: {firmware: "1.0", driver: "2.0", clocks: default, power: default, host_cpu: example server CPU, host_memory: 512 GiB, harness_commit: 0123456789abcdef0123456789abcdef01234567}
approval: {by: example-maintainer, date: "2026-12-01"}
`

// e2eLayouts is the layouts at tp 1 and 2 and dp 1 to n, as the space writes them.
func e2eLayouts(n int) string {
	var ls []string
	for dp := 1; dp <= n; dp++ {
		ls = append(ls, fmt.Sprintf("{tp: 1, pp: 1, dp: %d}, {tp: 2, pp: 1, dp: %d}", dp, dp))
	}
	return strings.Join(ls, ", ")
}

const e2eFingerprint = `{firmware: "1.0", driver: "2.0", clocks: default, power: default, host_cpu: example server CPU, host_memory: 512 GiB, harness_commit: 0123456789abcdef0123456789abcdef01234567}`

// newStewardRun writes the record, the space, the ledger with the steward's training units, the
// gate defaults and the coefficient set, as the steward's first pull requests leave them.
func newStewardRun(t *testing.T) *stewardRun {
	s := &stewardRun{t: t, root: t.TempDir()}
	t.Setenv("LEDGER_SEED", e2eSeed)
	if err := copyTree(filepath.Join("..", "..", "..", "validate", "cmd", "validate-catalog", "testdata", "catalog-ok"), s.path("catalog")); err != nil {
		t.Fatal(err)
	}
	chip, err := os.ReadFile(s.path("catalog/hardware/h100.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	s.write("catalog/hardware/example-npu.yaml", string(chip))
	s.write("catalog/stewardship/records/example.yaml", "kind: StewardshipRecord\norganization: Example Accelerators\n"+
		"team: example-accelerators/stewards\ncontact: stewards@example.com\nchips: [example-npu]\nrefresh_window_releases: 1\n")
	// 120 deployments: enough for a release grid and two candidate grids of min_points (10).
	s.write("catalog/stewardship/spaces/example-npu-vllm-v1.yaml", fmt.Sprintf(e2eSpace, e2eLayouts(60)))

	raw, _ := hex.DecodeString(e2eSeed)
	sum := sha256.Sum256(raw)
	allRoles := ledger.CutPoints{{Role: ledger.RoleFit, From: 0, To: 29}, {Role: ledger.RoleSelect, From: 30, To: 39},
		{Role: ledger.RoleValidate, From: 40, To: 49}, {Role: ledger.RoleHeld, From: 50, To: 79}, {Role: ledger.RoleAnchor, From: 80, To: 99}}
	cfg := ledger.Config{Kind: "Ledger", PartitionVersion: 2, Rules: map[string]ledger.SourceRule{e2eSource: {CutPoints: allRoles}},
		Seed: ledger.SeedRecord{SHA256: hex.EncodeToString(sum[:]), GeneratedBy: "example-owner", GeneratedOn: "2026-11-04", RotationOwner: "example-owner"}}
	s.writeYAML("catalog/ledger/ledger.yaml", cfg)
	rev := "2f0f4cd8606d580567b253d02f3d699fe36db865"
	s.writeYAML("catalog/ledger/sources.yaml", ledger.Sources{Kind: "LedgerSources", Sources: []ledger.Source{{
		ID: e2eSource, Title: "Example Accelerators' measurements on example-npu", Units: "units/" + e2eSource + ".jsonl.gz",
		Revision:  ledger.Revision{Kind: "git_commit", URL: "https://github.com/example-accelerators/npu-data/tree/" + rev, Ref: rev},
		Stewarded: &ledger.Stewarded{Chip: "example-npu"},
		Licence: ledger.Licence{SPDX: "CC-BY-4.0", Evidence: []ledger.LicenceQuote{{URL: "https://github.com/example-accelerators/npu-data/blob/" + rev + "/LICENSE",
			SHA256: strings.Repeat("a", 64), Lines: "1", Quote: "Creative Commons Attribution 4.0"}}},
	}}})
	// One training measurement at every configuration of the space.
	sp, err := contracts.LoadMeasurementSpace(s.path("catalog/stewardship/spaces/example-npu-vllm-v1.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	var units []ledger.Unit
	for i, c := range sp.Configurations() {
		id := ledger.SpaceRoleKey("example-npu", "vllm", c)
		rk, _ := ledger.ID(id)
		id["record"], id["concurrency"] = i, c.Concurrency
		uid, _ := ledger.ID(id)
		units = append(units, ledger.Unit{UnitID: uid, RoleKey: rk, Identity: id, Measurements: []ledger.Measurement{{Record: fmt.Sprint(i),
			Measured: fmt.Sprintf("%064x", i+1), Duplicates: []string{}, Merged: []ledger.MergedRecord{}, Recorded: map[string]any{}}}})
	}
	var gz bytes.Buffer
	if err := ledger.EncodeUnits(&gz, units); err != nil {
		t.Fatal(err)
	}
	s.write("catalog/ledger/units/"+e2eSource+".jsonl.gz", gz.String())

	defaults, err := os.ReadFile(filepath.Join("..", "..", "..", "registry", "gates", "defaults.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	s.write("registry/gates/defaults.yaml", string(defaults))
	s.ledger("check", s.ledgerDir())

	l, err := ledger.Load(s.ledgerDir(), roleKeys)
	if err != nil {
		t.Fatal(err)
	}
	a, err := ledger.NewAssigner(l.Config, l.Legacy, roleKeys, e2eSeed)
	if err != nil {
		t.Fatal(err)
	}
	for i := range units {
		if r, _ := a.Role(e2eSource, &units[i]); r == ledger.RoleFit {
			s.fitUnit = units[i].UnitID
			break
		}
	}
	s.writeSet("registry/coefficients/cost-model-example.yaml", "1200.0")
	return s
}

// writeSet writes a coefficient set with one calibrated entry for example-npu, fitted to the
// steward's fit unit, as `ledger fit-entry` prints it.
func (s *stewardRun) writeSet(rel, value string) {
	s.t.Helper()
	entry := s.ledger("fit-entry", "-name", "example_step_overhead", "-value", value, "-units", "us_per_step", "-method", "calibrated",
		"-chip", "example-npu", "-fit-units", s.fitUnit, "-validated", "tpot_us", "-rationale", "fitted to the steward's fit units by the reference template")
	s.write(rel, "kind: CoefficientSet\nname: cost-model-example\ncoefficients:\n"+entry)
}

// drawRelease is the release job's draw at a release cut; the release bot commits the grids.
func (s *stewardRun) drawRelease(at string) {
	s.t.Helper()
	out := s.path("scratch/release")
	s.ledger("draw-grids", "-release", e2eCommit, "-at", at, "-gates", s.gates(), "-out", out, s.ledgerDir())
	s.commitGrids(out)
}

// drawCandidate is the gate job's draw for a merged pre-registration.
func (s *stewardRun) drawCandidate(id, at, times string) {
	s.t.Helper()
	out := s.path("scratch/" + id)
	s.ledger("draw-grids", "-candidate", id, "-at", at, "-times", times, "-gates", s.gates(), "-out", out, s.ledgerDir())
	s.commitGrids(out)
}

func (s *stewardRun) commitGrids(out string) {
	s.t.Helper()
	if err := copyTree(out, s.path("catalog/"+steward.GridsDir)); err != nil {
		s.t.Fatal(err)
	}
	s.ledger("validate", s.path("catalog"))
}

// preregister is the steward's pre-registration of the values in its candidate set file.
func (s *stewardRun) preregister(id, value string) {
	s.t.Helper()
	s.writeSet("candidates/"+id+".yaml", value)
	s.ledger("preregister", "-id", id, "-chip", "example-npu", "-engine", "vllm", "-out", s.path("registry/gates/steward/"+id+".yaml"), s.path("candidates/"+id+".yaml"))
}

// attempt is the reference harness writing one attempt to a submission file.
func (s *stewardRun) attempt(grid, file string, c stewardship.Configuration, outcome string) {
	s.t.Helper()
	fp := s.path("scratch/fingerprint.yaml")
	s.write("scratch/fingerprint.yaml", e2eFingerprint)
	data := s.path("scratch/data.json")
	s.attempts++
	s.write("scratch/data.json", fmt.Sprintf(`{"grid": %q, "config": %q, "attempt": %d}`, grid, c, s.attempts))
	args := []string{"attempt", "-grid", grid, "-source", e2eSource, "-config", c.String(), "-outcome", outcome, "-fingerprint", fp,
		"-image", "sha256:" + strings.Repeat("1", 64), "-out", s.path("catalog/stewardship/attempts/" + grid + "/" + file + ".yaml")}
	if outcome == "measured" {
		args = append(args, "-data", data, "-url", "https://data.example.com/npu/"+grid+"/"+file+".json")
	} else {
		args = append(args, "-reason", "the server did not start")
	}
	s.ledger(append(args, s.path("catalog"))...)
}

// edit rewrites one attempt of a committed submission, for the invalid attempts a careless
// harness writes.
func (s *stewardRun) edit(grid, file string, entry int, f func(*stewardship.Attempt)) {
	s.t.Helper()
	p := s.path("catalog/stewardship/attempts/" + grid + "/" + file + ".yaml")
	a, err := contracts.LoadStewardshipAttempts(p)
	if err != nil {
		s.t.Fatal(err)
	}
	f(&a.Attempts[entry])
	s.writeYAML("catalog/stewardship/attempts/"+grid+"/"+file+".yaml", a)
}

func (s *stewardRun) grid(id string) *stewardship.Grid {
	s.t.Helper()
	g := s.stewards().Grid(id)
	if g == nil {
		s.t.Fatalf("no grid %s", id)
	}
	return g
}

// times writes the StewardshipTimes input the jobs build from the API.
func (s *stewardRun) times(name, at string, cuts []steward.Cut, submitted map[string]string) string {
	s.t.Helper()
	t := steward.Times{Kind: "StewardshipTimes", At: at, Cuts: cuts, Submissions: []steward.SubmissionTime{}}
	for _, k := range sortedKeys(submitted) {
		t.Submissions = append(t.Submissions, steward.SubmissionTime{File: k, At: submitted[k]})
	}
	s.writeYAML("scratch/"+name+".yaml", t)
	return s.path("scratch/" + name + ".yaml")
}

// The whole procedure on fictional data: record, space, release draw, candidate
// pre-registration and draw, attempts (valid, failed, late, misnumbered, over the bound, of
// another fingerprint, and missing), the deadline, the gate's verdicts, the budget, the landing
// check and the prospective roles of the release.
func TestStewardshipEndToEnd(t *testing.T) {
	s := newStewardRun(t)
	cuts := []steward.Cut{{Version: "v1.1.0", At: "2027-01-05T00:00:00Z"}}

	// Release cut: the release job draws a release grid; its deadline is 60 days after the draw
	// (v1.1.0, the first MINOR cut after it, comes sooner).
	s.drawRelease("2027-01-04T00:00:00Z")
	rel := s.grid("example-npu-vllm-1")
	if rel.Type != stewardship.GridRelease || len(rel.Configurations) != 10 || rel.DeadlineNotBefore != "2027-03-05T00:00:00Z" {
		t.Fatalf("release grid: %+v", rel)
	}

	// Two candidates, pre-registered by hash, each drawn a candidate grid; a third is refused
	// until the next release cut.
	s.preregister("example-npu-vllm-step-1", "1100.0")
	s.preregister("example-npu-vllm-step-2", "1000.0")
	s.preregister("example-npu-vllm-step-3", "900.0")
	draw := s.times("draw", "2027-01-12T00:00:00Z", cuts, nil)
	s.drawCandidate("example-npu-vllm-step-1", "2027-01-10T00:00:00Z", draw)
	s.drawCandidate("example-npu-vllm-step-2", "2027-01-11T00:00:00Z", draw)
	s.refused("budget of 2", "draw-grids", "-candidate", "example-npu-vllm-step-3", "-at", "2027-01-12T00:00:00Z", "-times", draw,
		"-gates", s.gates(), "-out", s.path("scratch/third"), s.ledgerDir())
	s.refused("a candidate is drawn one grid", "draw-grids", "-candidate", "example-npu-vllm-step-1", "-at", "2027-01-21T00:00:00Z",
		"-times", s.times("later", "2027-01-21T00:00:00Z", append(cuts, steward.Cut{Version: "v1.1.1", At: "2027-01-20T00:00:00Z"}), nil),
		"-gates", s.gates(), "-out", s.path("scratch/again"), s.ledgerDir())
	candA, candB := s.grid("example-npu-vllm-2"), s.grid("example-npu-vllm-3")
	if candA.Type != stewardship.GridCandidate || candA.Candidate != "example-npu-vllm-step-1" || len(candB.Configurations) != 10 {
		t.Fatalf("candidate grids: %+v %+v", candA, candB)
	}
	seen := map[string]bool{}
	for _, g := range []*stewardship.Grid{rel, candA, candB} {
		for _, c := range g.Configurations {
			rk, _ := ledger.ID(ledger.SpaceRoleKey("example-npu", "vllm", c))
			if seen[rk] {
				t.Fatalf("the deployment of %s is drawn twice; a key judges once", c)
			}
			seen[rk] = true
		}
	}

	// The release grid's attempts. Valid: 0 (a failed attempt, then a measured one), 1, 6, 7, 8,
	// 9. Invalid: 2 (another fingerprint), 3 (numbered 3 with no 1 or 2), 4 (submitted late).
	// Missing: 5. Configuration 6 also has a fourth attempt, over the bound of 3.
	rc := rel.Configurations
	s.attempt(rel.ID(), "first", rc[0], "failed")
	for _, i := range []int{0, 1, 2, 3, 6, 7, 8, 9, 6, 6, 6} {
		s.attempt(rel.ID(), "first", rc[i], "measured")
	}
	s.edit(rel.ID(), "first", 3, func(a *stewardship.Attempt) { a.Fingerprint.Driver = "2.1" })
	s.edit(rel.ID(), "first", 4, func(a *stewardship.Attempt) { a.Number = 3 })
	s.attempt(rel.ID(), "late", rc[4], "measured")
	// Candidate A: every configuration measured. Candidate B: one left out.
	for _, c := range candA.Configurations {
		s.attempt(candA.ID(), "all", c, "measured")
	}
	for _, c := range candB.Configurations[1:] {
		s.attempt(candB.ID(), "all", c, "measured")
	}
	s.ledger("validate", s.path("catalog"))
	s.ledger("check", s.ledgerDir())

	// After both deadlines: the release grid's at 2027-03-05, the candidates' at v1.2.0.
	cuts = append(cuts, steward.Cut{Version: "v1.1.1", At: "2027-01-20T00:00:00Z"}, steward.Cut{Version: "v1.2.0", At: "2027-04-01T00:00:00Z"})
	times := s.times("closed", "2027-04-02T00:00:00Z", cuts, map[string]string{
		"stewardship/attempts/example-npu-vllm-1/first.yaml": "2027-02-01T00:00:00Z",
		"stewardship/attempts/example-npu-vllm-1/late.yaml":  "2027-03-06T00:00:00Z",
		"stewardship/attempts/example-npu-vllm-2/all.yaml":   "2027-02-02T00:00:00Z",
		"stewardship/attempts/example-npu-vllm-3/all.yaml":   "2027-02-03T00:00:00Z",
	})
	status := s.ledger("grid-status", "-times", times, s.path("catalog"))
	for _, want := range []string{
		"example-npu-vllm-1: release grid of space version 1, drawn 2027-01-04T00:00:00Z, deadline 2027-03-05T00:00:00Z, closed",
		"example-npu-vllm-1: attempts: 9 valid, 1 late, 1 misnumbered, 1 over the repeat bound, 1 wrong fingerprint",
		"example-npu-vllm-1: 4 of 10 configurations missing points",
		"example-npu-vllm-1: missing points: " + rc[5].String(),
		"example-npu-vllm-3: 1 of 10 configurations missing points",
	} {
		if !strings.Contains(status, want) {
			t.Errorf("grid-status has no line %q:\n%s", want, status)
		}
	}
	if strings.Contains(status, "example-npu-vllm-3: missing points: ") {
		t.Errorf("a candidate grid's missing points are listed, not counted:\n%s", status)
	}

	// The release with the grids judged: each valid measured attempt on the release grid is a
	// prospective anchor unit; no invalid attempt, and no training unit at a drawn key, is.
	pub := s.path("catalog/ledger/published")
	s.ledger("release", "-times", times, "-out", pub, s.ledgerDir())
	anchors := s.published("anchor")
	st := s.stewards()
	gs, err := st.Status(rel, mustTimes(t, times))
	if err != nil {
		t.Fatal(err)
	}
	for _, j := range gs.Attempts {
		if j.Attempt.Outcome != stewardship.OutcomeMeasured {
			continue
		}
		u, err := ledger.GridUnit(rel, j.Rel, j.Entry, &j.Attempt)
		if err != nil {
			t.Fatal(err)
		}
		if anchors[u.UnitID] != (j.Class == steward.Valid) {
			t.Errorf("attempt %d at %s (%s): on the anchor list %v", j.Attempt.Number, j.Attempt.Configuration, j.Class, anchors[u.UnitID])
		}
	}
	l, err := ledger.Load(s.ledgerDir(), roleKeys)
	if err != nil {
		t.Fatal(err)
	}
	for _, u := range l.Units[e2eSource] {
		if _, onGrid := u.Identity["grid"]; !onGrid && anchors[u.UnitID] {
			t.Errorf("training unit %s is an anchor; only a prospective unit keeps a held-out role (D12)", u.UnitID)
		}
	}

	// The gate after the deadline: candidate A passes when the whole-run gate passes its lanes;
	// candidate B fails on every lane for its one missing point, whatever the lanes show.
	lanes := func(id string) string {
		s.writeYAML("scratch/lanes-"+id+".yaml", ledger.StewardLanes{Kind: ledger.KindStewardLanes, Candidate: id,
			Lanes: []ledger.LaneOutcome{{Lane: "chip=example-npu", Passed: true}}})
		return s.path("scratch/lanes-" + id + ".yaml")
	}
	verdict := func(id string) *ledger.StewardVerdict {
		out := s.path("registry/gates/steward/verdicts/" + id + ".yaml")
		s.ledger("steward-gate", "-candidate", id, "-set", s.path("candidates/"+id+".yaml"), "-lanes", lanes(id), "-times", times,
			"-gates", s.gates(), "-out", out, s.ledgerDir())
		_, vs, err := ledger.LoadSteward(s.gates())
		if err != nil {
			t.Fatal(err)
		}
		return vs[id]
	}
	base := t.TempDir()
	if err := copyTree(s.root, base); err != nil {
		t.Fatal(err)
	}
	if v := verdict("example-npu-vllm-step-1"); !v.Passed || v.Missing != 0 {
		t.Errorf("candidate A: %+v", v)
	}
	if v := verdict("example-npu-vllm-step-2"); v.Passed || v.Missing != 1 || v.Lanes[0].Passed {
		t.Errorf("candidate B: %+v", v)
	}
	if err := ledger.VerifySteward(s.gates(), s.path("catalog")); err != nil {
		t.Error(err)
	}
	vb := verdict("example-npu-vllm-step-2")
	vb.ValuesSHA256 = strings.Repeat("0", 64)
	s.writeYAML("registry/gates/steward/verdicts/example-npu-vllm-step-2.yaml", vb)
	if err := ledger.VerifySteward(s.gates(), s.path("catalog")); err == nil {
		t.Error("a verdict on values other than its candidate's was accepted")
	}
	verdict("example-npu-vllm-step-2")

	// Landing: the pull request that commits A's passing verdict lands A's values; other values
	// are refused.
	baseLedger := filepath.Join(base, "catalog", "ledger")
	s.writeSet("registry/coefficients/cost-model-example.yaml", "1050.0")
	s.refused("not to the pre-registered", "check-base", baseLedger, s.ledgerDir())
	if err := copyTree(s.path("candidates/example-npu-vllm-step-1.yaml"), s.path("registry/coefficients/cost-model-example.yaml")); err != nil {
		t.Fatal(err)
	}
	s.ledger("check-base", baseLedger, s.ledgerDir())

	// Grids and attempts, once merged, stay as they are.
	s.edit(rel.ID(), "late", 0, func(a *stewardship.Attempt) { a.Number = 2 })
	s.refused("late.yaml: changed", "check-base", baseLedger, s.ledgerDir())

	// Two attempts that pin the same data are one measurement, and are refused.
	first := s.path("catalog/stewardship/attempts/" + rel.ID() + "/first.yaml")
	a, err := contracts.LoadStewardshipAttempts(first)
	if err != nil {
		t.Fatal(err)
	}
	s.edit(rel.ID(), "first", 2, func(x *stewardship.Attempt) { x.Data = a.Attempts[1].Data })
	s.refused("a measurement belongs to one unit", "check-base", baseLedger, s.ledgerDir())
}

func (s *stewardRun) published(role string) map[string]bool {
	s.t.Helper()
	var p ledger.Published
	b, err := os.ReadFile(s.path("catalog/ledger/published/" + role + ".yaml"))
	if err != nil {
		s.t.Fatal(err)
	}
	if err := yaml.Unmarshal(b, &p); err != nil {
		s.t.Fatal(err)
	}
	out := map[string]bool{}
	for _, id := range p.Units {
		out[id] = true
	}
	return out
}

func mustTimes(t *testing.T, p string) *steward.Times {
	t.Helper()
	times, err := steward.LoadTimes(p)
	if err != nil {
		t.Fatal(err)
	}
	return times
}

// D12: a unit list may not hold a grid unit's identity, in the attempt's source or in another
// source of the chip, or that unit would take the prospective role without being a valid attempt.
func TestAListedUnitCannotTakeAGridUnitsIdentity(t *testing.T) {
	for _, other := range []bool{false, true} {
		t.Run(fmt.Sprintf("other source %v", other), func(t *testing.T) {
			s := newStewardRun(t)
			s.drawRelease("2027-01-04T00:00:00Z")
			rel := s.grid("example-npu-vllm-1")
			s.attempt(rel.ID(), "first", rel.Configurations[0], "measured")
			gs, err := s.stewards().Status(rel, nil)
			if err != nil {
				t.Fatal(err)
			}
			j := gs.Attempts[0]
			u, err := ledger.GridUnit(rel, j.Rel, j.Entry, &j.Attempt)
			if err != nil {
				t.Fatal(err)
			}
			u.Measurements = []ledger.Measurement{{Record: "forged", Measured: strings.Repeat("f", 64), Duplicates: []string{}, Merged: []ledger.MergedRecord{}, Recorded: map[string]any{}}}
			src, units := e2eSource, []ledger.Unit{u}
			if other {
				src = e2eSource + "-2"
				s.addSource(src)
			} else {
				listed, _, err := ledger.ReadUnitList(s.path("catalog/ledger/units/" + src + ".jsonl.gz"))
				if err != nil {
					t.Fatal(err)
				}
				units = append(listed, u)
			}
			var gz bytes.Buffer
			if err := ledger.EncodeUnits(&gz, units); err != nil {
				t.Fatal(err)
			}
			s.write("catalog/ledger/units/"+src+".jsonl.gz", gz.String())
			s.refused("holds the identity of a measured attempt", "check", s.ledgerDir())
		})
	}
}

// A new partition version, with a new seed, resets nothing (D12): the grids drawn under the
// earlier version's seed still exclude their keys, judge their candidates and spend the budget.
// A grid whose seed is not the one ledger.yaml records for the partition version it names, now
// or in past_seeds, is refused by `ledger check`, since no job drew it.
func TestAnEarlierPartitionsGridsStillCount(t *testing.T) {
	s := newStewardRun(t)
	cuts := []steward.Cut{{Version: "v1.1.0", At: "2027-01-05T00:00:00Z"}}
	s.drawRelease("2027-01-04T00:00:00Z")
	for id, v := range map[string]string{"example-npu-vllm-step-1": "1100.0", "example-npu-vllm-step-2": "1000.0", "example-npu-vllm-step-3": "900.0"} {
		s.preregister(id, v)
	}
	s.drawCandidate("example-npu-vllm-step-1", "2027-01-10T00:00:00Z", s.times("draw", "2027-01-12T00:00:00Z", cuts, nil))
	old := s.grid("example-npu-vllm-2")

	// The next partition version, drawn from a new seed, records the old one in past_seeds.
	var cfg ledger.Config
	b, err := os.ReadFile(s.path("catalog/ledger/ledger.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if err := yaml.Unmarshal(b, &cfg); err != nil {
		t.Fatal(err)
	}
	newSeed := strings.Repeat("6b", 32)
	raw, _ := hex.DecodeString(newSeed)
	sum := sha256.Sum256(raw)
	cfg.PastSeeds = map[int]string{cfg.PartitionVersion: cfg.Seed.SHA256}
	cfg.PartitionVersion++
	cfg.Seed.SHA256 = hex.EncodeToString(sum[:])
	s.writeYAML("catalog/ledger/ledger.yaml", cfg)
	t.Setenv("LEDGER_SEED", newSeed)
	s.ledger("check", s.ledgerDir())
	base := t.TempDir()
	if err := copyTree(s.root, base); err != nil {
		t.Fatal(err)
	}
	baseLedger := filepath.Join(base, "catalog", "ledger")

	used, err := ledger.UsedKeys(s.stewards(), "example-npu", "vllm", 10)
	if want := len(s.grid("example-npu-vllm-1").Configurations) + len(old.Configurations); err != nil || len(used) != want {
		t.Fatalf("used keys: %d, want the earlier grids' %d (%v)", len(used), want, err)
	}
	later := s.times("later", "2027-01-12T00:00:00Z", cuts, nil)
	s.refused("a candidate is drawn one grid", "draw-grids", "-candidate", "example-npu-vllm-step-1", "-at", "2027-01-11T00:00:00Z",
		"-times", later, "-gates", s.gates(), "-out", s.path("scratch/again"), s.ledgerDir())
	s.drawCandidate("example-npu-vllm-step-2", "2027-01-11T00:00:00Z", later)
	for _, c := range s.grid("example-npu-vllm-3").Configurations {
		if id, _ := ledger.ID(ledger.SpaceRoleKey("example-npu", "vllm", c)); used[id] {
			t.Errorf("the new version's grid drew %s, a key an earlier version's grid drew", c)
		}
	}
	s.refused("budget of 2", "draw-grids", "-candidate", "example-npu-vllm-step-3", "-at", "2027-01-12T00:00:00Z",
		"-times", later, "-gates", s.gates(), "-out", s.path("scratch/third"), s.ledgerDir())

	// Forged grids: of an earlier version under a seed it did not record, and of a version
	// ledger.yaml records no seed for.
	gates, _, err := ledger.LoadSteward(s.gates())
	if err != nil {
		t.Fatal(err)
	}
	for _, x := range []struct {
		partition int
		want      string
	}{
		{old.PartitionVersion, fmt.Sprintf("is not the seed ledger.yaml records for partition version %d", old.PartitionVersion)},
		{old.PartitionVersion - 1, fmt.Sprintf("ledger.yaml records no seed for partition version %d", old.PartitionVersion-1)},
		{cfg.PartitionVersion + 1, fmt.Sprintf("ledger.yaml records no seed for partition version %d", cfg.PartitionVersion+1)},
	} {
		g := *old
		g.Index, g.Candidate, g.Judges = 4, "example-npu-vllm-step-3", gates["example-npu-vllm-step-3"].ValuesSHA256
		g.PartitionVersion = x.partition
		g.SeedSHA256, g.Seal = strings.Repeat("0", 64), strings.Repeat("f", 64)
		at := "catalog/" + steward.GridsDir + "/" + g.ID() + ".yaml"
		s.writeYAML(at, &g)
		s.refused(x.want, "check", s.ledgerDir())
		if err := os.Remove(s.path(at)); err != nil {
			t.Fatal(err)
		}
	}
	s.ledger("check", s.ledgerDir())

	// Against the base, the earlier version's grids, already merged, still count, and a grid
	// drawn since under the current version is accepted. A grid added under the earlier version
	// with the seed past_seeds records for it passes check, but check-base refuses it: no job
	// draws under a retired version, so it is a forgery or a draw that a version bump overtook.
	s.ledger("check-base", baseLedger, s.ledgerDir())
	g := *old
	g.Index, g.Candidate, g.Judges = 4, "example-npu-vllm-step-3", gates["example-npu-vllm-step-3"].ValuesSHA256
	g.Seal = strings.Repeat("f", 64)
	if g.SeedSHA256 != cfg.PastSeeds[g.PartitionVersion] {
		t.Fatalf("the earlier grid's seed %s is not the one past_seeds records", g.SeedSHA256)
	}
	s.writeYAML("catalog/"+steward.GridsDir+"/"+g.ID()+".yaml", &g)
	s.ledger("check", s.ledgerDir())
	s.refused(fmt.Sprintf("grid %s: added with partition version %d, but the base's partition version is %d", g.ID(), old.PartitionVersion, cfg.PartitionVersion),
		"check-base", baseLedger, s.ledgerDir())
}

// addSource adds a second source stewarded for example-npu, under the same rule.
func (s *stewardRun) addSource(id string) {
	s.t.Helper()
	var cfg ledger.Config
	var srcs ledger.Sources
	for p, v := range map[string]any{"catalog/ledger/ledger.yaml": &cfg, "catalog/ledger/sources.yaml": &srcs} {
		b, err := os.ReadFile(s.path(p))
		if err != nil {
			s.t.Fatal(err)
		}
		if err := yaml.Unmarshal(b, v); err != nil {
			s.t.Fatal(err)
		}
	}
	cfg.Rules[id] = cfg.Rules[e2eSource]
	src := srcs.Sources[0]
	src.ID, src.Units = id, "units/"+id+".jsonl.gz"
	srcs.Sources = append(srcs.Sources, src)
	s.writeYAML("catalog/ledger/ledger.yaml", cfg)
	s.writeYAML("catalog/ledger/sources.yaml", srcs)
}
