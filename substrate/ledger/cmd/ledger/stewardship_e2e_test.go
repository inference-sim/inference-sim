package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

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
	// requests counts the steward's requests for a release grid, which are numbered from 1.
	requests int
	// draws is the drawing jobs' record (the branch stewardship-draws); data maps each
	// attempt's data URL to its file, as the dashboard fetches them.
	draws string
	data  map[string]string
}

const (
	e2eSeed   = "5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a"
	e2eSource = "example-npu-data"
	e2eCommit = "89abcdef0123456789abcdef0123456789abcdef"
	// e2eRelease is the release the release grid judges, e2ePrevious the one before it.
	e2eRelease  = "v1.1.0"
	e2ePrevious = "v1.0.0"
	e2eDash     = "0123456789abcdef0123456789abcdef01234567"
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
	s := &stewardRun{t: t, root: t.TempDir(), data: map[string]string{}}
	s.draws = filepath.Join(t.TempDir(), "draws.yaml")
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
	units := s.writeUnits("example-npu", e2eSource, 1)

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

// request is the steward's next pull request asking for a release grid of example-npu and vllm;
// it names no release, and returns the request's id.
func (s *stewardRun) request() string {
	s.t.Helper()
	s.requests++
	id := fmt.Sprintf("example-npu-vllm-%d", s.requests)
	s.write("catalog/"+steward.RequestsDir+"/"+id+".yaml", "kind: ReleaseGridRequest\nchip: example-npu\nengine: vllm\n")
	s.ledger("validate", s.path("catalog"))
	return id
}

// drawRelease is the steward's request for a release grid, and the release-grids job's draw
// once it merges, against e2eRelease, the newest release published then; the record job appends
// the grids and answers to the draws record and the release bot commits the grids.
func (s *stewardRun) drawRelease(at, times string) {
	s.t.Helper()
	s.request()
	out := s.path("scratch/release")
	s.ledger("draw-grids", "-release", e2eRelease, "-commit", e2eCommit, "-draws", s.draws, "-at", at, "-times", times, "-gates", s.gates(), "-out", out, s.ledgerDir())
	s.commitGrids(out)
}

// drawCandidate is the gate job's draw for a merged pre-registration.
func (s *stewardRun) drawCandidate(id, at, times string) {
	s.t.Helper()
	out := s.path("scratch/" + id)
	s.ledger("draw-grids", "-candidate", id, "-draws", s.draws, "-at", at, "-times", times, "-gates", s.gates(), "-out", out, s.ledgerDir())
	s.commitGrids(out)
}

func (s *stewardRun) commitGrids(out string) {
	s.t.Helper()
	files, err := filepath.Glob(filepath.Join(out, "*.yaml"))
	answers := filepath.Join(out, "answers.json")
	_, noAnswers := os.Stat(answers)
	if err != nil || len(files) == 0 && noAnswers != nil {
		s.t.Fatalf("nothing drawn into %s (%v)", out, err)
	}
	args := []string{"record-draws", "-record", s.draws}
	if noAnswers == nil {
		args = append(args, "-answers", answers)
	}
	s.ledger(append(args, files...)...)
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			s.t.Fatal(err)
		}
		s.write("catalog/"+steward.GridsDir+"/"+filepath.Base(f), string(b))
	}
	s.ledger("validate", "-draws", s.draws, s.path("catalog"))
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
	s.attempts++
	rel := fmt.Sprintf("scratch/data/%d.json", s.attempts)
	data, url := s.path(rel), fmt.Sprintf("https://data.example.com/npu/%s/%s-%d.json", grid, file, s.attempts)
	m, err := json.Marshal(map[string]any{"kind": "StewardshipMeasurement", "configuration": configs([]stewardship.Configuration{c})[0],
		"requests": []map[string]int{{"input_tokens": 128, "output_tokens": 64}}, "ttft_mean_ms": 40 + s.attempts, "tpot_mean_ms": 12})
	if err != nil {
		s.t.Fatal(err)
	}
	s.write(rel, string(m))
	args := []string{"attempt", "-grid", grid, "-source", e2eSource, "-config", c.String(), "-outcome", outcome, "-fingerprint", fp,
		"-image", "sha256:" + strings.Repeat("1", 64), "-out", s.path("catalog/stewardship/attempts/" + grid + "/" + file + ".yaml")}
	if outcome == "measured" {
		s.data[url] = data
		args = append(args, "-data", data, "-url", url)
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

// tree is a checkout of the repository at a release, as support-inputs' -tree names one: the
// substrate tree at sub.
func (s *stewardRun) tree(sub string) string {
	s.t.Helper()
	d := s.t.TempDir()
	if err := os.Symlink(sub, filepath.Join(d, "substrate")); err != nil {
		s.t.Fatal(err)
	}
	return d
}

// repo is a clone of the repository whose tag e2ePrevious has the substrate at base, as the
// dashboard's nightly gives support-inputs (-repo).
func (s *stewardRun) repo(base string) string {
	s.t.Helper()
	d := s.t.TempDir()
	if err := copyTree(base, filepath.Join(d, "substrate")); err != nil {
		s.t.Fatal(err)
	}
	for _, args := range [][]string{{"init", "-q"}, {"add", "-A"}, {"-c", "user.name=example", "-c", "user.email=example@example.com", "commit", "-q", "-m", "release"},
		{"tag", e2ePrevious}} {
		if b, err := exec.Command("git", append([]string{"-C", d}, args...)...).CombinedOutput(); err != nil {
			s.t.Fatalf("git %v: %v\n%s", args, err, b)
		}
	}
	return d
}

// supportInputs writes the support inputs of e2eRelease, whose release before it has the
// substrate at base, to rel and returns them.
func (s *stewardRun) supportInputs(base, times, rel string) ledger.SupportInputs {
	s.t.Helper()
	s.ledger("support-inputs", "-release", e2eRelease+"="+e2eCommit, "-previous", e2ePrevious, "-tree", e2eRelease+"="+s.tree(s.root),
		"-repo", s.repo(base), "-draws", s.draws, "-gates", s.gates(), "-engines", "vllm", "-times", times, "-out", s.path(rel), s.ledgerDir())
	var in ledger.SupportInputs
	raw, err := os.ReadFile(s.path(rel))
	if err != nil {
		s.t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &in); err != nil {
		s.t.Fatal(err)
	}
	return in
}

// dashboard runs the dashboard's nightly on the support inputs at rel when BLIS_DASHBOARD names
// a checkout of accuracy-dashboard (its orchestrator/steward/testdata/e2e_driver.py, with a stub
// simulator): it returns the directory the nightly wrote (support.json, judgments/, lanes/), or
// "" without a checkout.
func (s *stewardRun) dashboard(rel string) string {
	s.t.Helper()
	dash := os.Getenv("BLIS_DASHBOARD")
	if dash == "" {
		return ""
	}
	m, err := json.Marshal(s.data)
	if err != nil {
		s.t.Fatal(err)
	}
	s.write("scratch/data-map.json", string(m))
	out := s.t.TempDir()
	// The driver builds each candidate's registry with this ledger, as the nightly does.
	bin := filepath.Join(out, "ledger")
	if b, err := exec.Command("go", "build", "-o", bin, ".").CombinedOutput(); err != nil {
		s.t.Fatalf("building the ledger: %v\n%s", err, b)
	}
	cmd := exec.Command("python3", filepath.Join(dash, "orchestrator", "steward", "testdata", "e2e_driver.py"), "--inputs", s.path(rel),
		"--data", s.path("scratch/data-map.json"), "--release", e2eRelease+"="+e2eCommit, "--out", out,
		"--ledger", bin, "--registry", s.path("registry"), "--candidates", s.path("candidates"))
	if b, err := cmd.CombinedOutput(); err != nil {
		s.t.Fatalf("the dashboard's nightly: %v\n%s", err, b)
	}
	return out
}

// publish runs what the scoring reads for the release's support level and stewarded band
// (COV-14): the release grid's prospective anchor units and missing points, and the prices the
// landing moved; then the nightly job's refresh items (LIF-9). The dashboard computes the level
// and the band from these support inputs (accuracy-dashboard orchestrator/steward).
func (s *stewardRun) publish(base, times string, rel *stewardship.Grid) {
	t := s.t
	t.Helper()
	set, err := os.ReadFile(s.path("candidates/example-npu-vllm-step-1.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	s.write("registry/gates/steward/sets/example-npu-vllm-step-1.yaml", string(set))
	// A committed grid the draws record does not hold is no grid (D12): the support inputs read
	// only recorded grids.
	forged := "catalog/" + steward.GridsDir + "/example-npu-vllm-4.yaml"
	g1, err := os.ReadFile(s.path("catalog/" + steward.GridsDir + "/" + rel.ID() + ".yaml"))
	if err != nil {
		t.Fatal(err)
	}
	s.write(forged, strings.NewReplacer(fmt.Sprintf("index: %d\n", rel.Index), "index: 4\n", "judges: "+e2eRelease, "judges: v1.2.0").Replace(string(g1)))
	in := s.supportInputs(base, times, "scratch/support.json")
	if err := os.Remove(s.path(forged)); err != nil {
		t.Fatal(err)
	}
	chips := map[string]ledger.ChipSupport{}
	for _, c := range in.Chips {
		chips[c.Chip] = c
	}
	npu, h100 := chips["example-npu"], chips["h100"]
	landed := []string{"cost-model-example/example_step_overhead"}
	if npu.Steward == nil || npu.Steward.Organization != "Example Accelerators" || !npu.Priced || npu.Calibrated.Holds ||
		!slices.Equal(npu.Sources, []string{e2eSource}) || !slices.Equal(npu.PricesChanged, landed) || !slices.Equal(npu.StewardLanded, landed) {
		t.Errorf("example-npu: %+v", npu)
	}
	if in.MinPoints != 10 || in.ErrorBoundPct != 20 {
		t.Errorf("thresholds: %d, %v", in.MinPoints, in.ErrorBoundPct)
	}
	if h100.Steward != nil || len(h100.ReleaseGrids) != 0 || len(h100.PricesChanged) != 0 {
		t.Errorf("h100, with no steward, and an entry scoped to example-npu changed: %+v", h100)
	}
	anchors := s.published("anchor")
	if len(npu.ReleaseGrids) != 1 {
		t.Fatalf("release grids: %+v", npu.ReleaseGrids)
	}
	g := npu.ReleaseGrids[0]
	if g.Grid != rel.ID() || g.Judges != e2eRelease || !g.Closed || len(g.PricesChangedSince) != 0 || !slices.Equal(missingConfigs(g.Missing), configs(rel.Configurations[2:6])) || len(g.Units) != 8 {
		t.Errorf("release grid: closed %v, missing %v, %d units", g.Closed, g.Missing, len(g.Units))
	}
	for _, u := range g.Units {
		if !anchors[u.UnitID] || u.SHA256 == "" {
			t.Errorf("unit %s at %+v: an anchor %v, pinned %q", u.UnitID, u.Configuration, anchors[u.UnitID], u.SHA256)
		}
	}
	// Only a sealed verdict lands an entry.
	vp := s.path("registry/gates/steward/verdicts/example-npu-vllm-step-1.yaml")
	sealed, err := os.ReadFile(vp)
	if err != nil {
		t.Fatal(err)
	}
	s.write("registry/gates/steward/verdicts/example-npu-vllm-step-1.yaml", regexp.MustCompile(`(?m)^seal: .*\n`).ReplaceAllString(string(sealed), ""))
	for _, c := range s.supportInputs(base, times, "scratch/unsealed.json").Chips {
		if c.Chip == "example-npu" && len(c.StewardLanded) != 0 {
			t.Errorf("an unsealed verdict landed %v", c.StewardLanded)
		}
	}
	s.write("registry/gates/steward/verdicts/example-npu-vllm-step-1.yaml", string(sealed))
	// A candidate grid's configurations are held, so its missing points are a count (COV-7).
	if len(npu.CandidateGrids) != 2 || npu.CandidateGrids[1].Missing != 1 || npu.CandidateGrids[0].Missing != 0 {
		t.Errorf("candidate grids: %+v", npu.CandidateGrids)
	}
	// Each candidate grid carries its deadline, from which the dashboard's lanes bound a retry.
	for _, cg := range npu.CandidateGrids {
		drawn, err := time.Parse(time.RFC3339, s.grid(cg.Grid).DrawnAt)
		if err != nil {
			t.Fatal(err)
		}
		if want, _ := steward.Deadline(drawn, mustTimes(t, times).Cuts); cg.Deadline != want.Format(time.RFC3339) {
			t.Errorf("candidate grid %s: deadline %q, want %s", cg.Grid, cg.Deadline, want.Format(time.RFC3339))
		}
	}
	if nightly := s.dashboard("scratch/support.json"); nightly != "" {
		s.checkLevels(filepath.Join(nightly, "support.json"))
	}

	// The nightly's record of the team, which the approver check reads (LIF-8).
	if got := s.ledger("teams", s.path("catalog")); got != "example-accelerators/stewards\texample-npu\n" {
		t.Errorf("teams: %q", got)
	}
	s.write("scratch/current.json", `{"example-accelerators/stewards": ["example-engineer"]}`)
	s.ledger("members", "-current", s.path("scratch/current.json"), "-times", times, "-today", "2027-04-02", "-out", s.path("scratch/members.yaml"))
	s.ledger("validate", "-members", s.path("scratch/members.yaml"), s.path("catalog"))

	findings := s.path("scratch/findings.yaml")
	s.writeYAML("scratch/findings.yaml", ledger.RefreshFindings{Kind: ledger.KindRefreshFindings, Findings: []ledger.Finding{
		{Chip: "example-npu", Engine: "vllm", Trigger: "lane_regression", Detail: "grid example-npu-vllm-1 has 4 missing points"},
		{Chip: "h100", Engine: "vllm", Trigger: "prices_moved", Detail: "no steward"}}})
	s.write("scratch/issues.json", "[]")
	var plan ledger.RefreshPlan
	if err := json.Unmarshal([]byte(s.ledger("refresh-items", "-issues", s.path("scratch/issues.json"), "-times", times, "-findings", findings, s.path("catalog"))), &plan); err != nil {
		t.Fatal(err)
	}
	if len(plan.Open) != 1 || plan.Open[0].Chip != "example-npu" || !strings.Contains(plan.Open[0].Body, "@example-accelerators/stewards") {
		t.Fatalf("refresh items: %+v", plan.Open)
	}
	issues, _ := json.Marshal([]ledger.Issue{{Number: 7, State: "OPEN", Body: plan.Open[0].Body, CreatedAt: "2027-04-02T00:00:00Z"}})
	s.write("scratch/issues.json", string(issues))
	if err := json.Unmarshal([]byte(s.ledger("refresh-items", "-issues", s.path("scratch/issues.json"), "-times", times, "-findings", findings, s.path("catalog"))), &plan); err != nil {
		t.Fatal(err)
	}
	if len(plan.Open) != 0 || len(plan.Items) != 1 || plan.Items[0].Lapsed {
		t.Errorf("the next night: %+v", plan)
	}
}

// judge is the release job's judgment step: the release is refused while its closed release
// grid has no sealed judgment; the job seals the dashboard's judgment at a pinned commit, and the
// carry-forward then runs on it (VAL-6 Reach, D12).
func (s *stewardRun) judge(nightly, times string) {
	t := s.t
	t.Helper()
	dash := s.path("scratch/dashboard")
	dir := filepath.Join(dash, "data", "supplemental", "steward", "judgments")
	if nightly != "" {
		if err := copyTree(filepath.Join(nightly, "judgments"), dir); err != nil {
			t.Fatal(err)
		}
	} else {
		s.write("scratch/dashboard/data/supplemental/steward/judgments/example-npu-vllm-1.json", `{"kind": "ReleaseGridJudgment", "grid": "example-npu-vllm-1",
"release": "`+e2eRelease+`", "previous": "`+e2ePrevious+`", "missing": 4, "not_scored": 0, "unpaired": 0, "lanes": [{"lane": "chip=example-npu engine=vllm", "worse": true}]}`)
	}
	s.write("scratch/issues.json", "[]")
	carry := []string{"carry-forward", "-issues", s.path("scratch/issues.json"), "-times", times, "-draws", s.draws, "-gates", s.gates(),
		"-coefficients", s.path("registry/coefficients")}
	s.refused("has no judgment", append(carry, s.ledgerDir())...)
	sealed := s.path("scratch/judgments")
	s.ledger("seal-judgments", "-dashboard", dash, "-commit", e2eDash, "-draws", s.draws, "-times", times, "-gates", s.gates(), "-out", sealed, s.ledgerDir())
	js, err := ledger.LoadReleaseJudgmentsIn(sealed)
	if err != nil {
		t.Fatal(err)
	}
	// Four missing points regress every lane; candidate A, drawn after the grid, passed, so
	// nothing is carried.
	if j := js["example-npu-vllm-1"]; j == nil || !j.Regressed() || j.Missing != 4 || j.Dashboard != e2eDash || j.Seal == "" {
		t.Fatalf("sealed judgment: %+v", j)
	}
	if out := s.ledger(append(carry, "-judgments", sealed, s.ledgerDir())...); out != "" {
		t.Errorf("carry-forward: %s", out)
	}
}

// checkLevels reads the dashboard's support.json for example-npu: the level names the release it
// judged, and the band and the grids are published beside the headline.
func (s *stewardRun) checkLevels(p string) {
	t := s.t
	t.Helper()
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Levels []struct {
			Chip, Engine, Level, Evidence string
			Judged                        struct{ Tag string }
			Band                          struct{ Points, Missing int }
			ReleaseGrids                  []struct {
				Grid    string
				Missing []json.RawMessage
			} `json:"release_grids"`
			CandidateGrids []struct {
				Grid    string
				Missing int
			} `json:"candidate_grids"`
		}
		Findings []struct{ Chip, Trigger string }
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	found := false
	for _, l := range doc.Levels {
		if l.Chip != "example-npu" {
			continue
		}
		found = true
		// The release grid's four missing points are a regression, so the chip stays priced; the
		// band counts them, and a candidate grid's missing points are only a count.
		if l.Level != "priced" || l.Evidence != "stewarded" || l.Judged.Tag != e2eRelease || l.Band.Points != 8 || l.Band.Missing != 4 ||
			len(l.ReleaseGrids) != 1 || len(l.ReleaseGrids[0].Missing) != 4 || len(l.CandidateGrids) != 2 || l.CandidateGrids[1].Missing != 1 {
			t.Errorf("example-npu's level: %+v", l)
		}
	}
	regressed := slices.ContainsFunc(doc.Findings, func(f struct{ Chip, Trigger string }) bool {
		return f.Chip == "example-npu" && f.Trigger == "lane_regression"
	})
	if !found || !regressed {
		t.Fatalf("support.json has no level for example-npu (%v) or no lane_regression finding (%v):\n%s", found, regressed, raw)
	}
	t.Log("dashboard levels, band and lanes judged")
}

func configs(cs []stewardship.Configuration) []ledger.GridConfig {
	var out []ledger.GridConfig
	for _, c := range cs {
		out = append(out, ledger.GridConfig{Model: c.Model, TP: c.Layout.TP, PP: c.Layout.PP, DP: c.Layout.DP, ExpertParallel: c.Layout.ExpertParallel,
			Workload: c.Workload, Concurrency: c.Concurrency})
	}
	return out
}

func missingConfigs(ps []ledger.GridPoint) []ledger.GridConfig {
	var out []ledger.GridConfig
	for _, p := range ps {
		out = append(out, p.Configuration)
	}
	return out
}

// The whole procedure on fictional data: record, space, release draw, candidate
// pre-registration and draw, attempts (valid, failed, late, misnumbered, over the bound, of
// another fingerprint, and missing), the deadline, the gate's verdicts, the budget, the landing
// check and the prospective roles of the release.
func TestStewardshipEndToEnd(t *testing.T) {
	s := newStewardRun(t)
	cuts := []steward.Cut{{Version: "v1.1.0", At: "2027-01-03T00:00:00Z"}}

	// Release cut: v1.1.0 is published. With no request no grid is drawn; once the steward's
	// request merges the release-grids job draws a release grid, whose deadline is no earlier
	// than 60 days after the draw.
	published := s.times("published", "2027-01-04T00:00:00Z", cuts, nil)
	if out := s.ledger("draw-grids", "-release", e2eRelease, "-commit", e2eCommit, "-draws", s.draws, "-at", "2027-01-04T00:00:00Z", "-times", published,
		"-gates", s.gates(), "-out", s.path("scratch/unrequested"), s.ledgerDir()); !strings.Contains(out, "no grid drawn") {
		t.Errorf("a release no steward asked a grid of: %s", out)
	}
	// Asking for no grid owes nothing: releases pass with no request and no item, and the
	// steward stays active.
	s.write("scratch/no-items.json", "[]")
	quiet := s.times("quiet", "2027-09-02T00:00:00Z", append(slices.Clone(cuts), steward.Cut{Version: "v1.2.0", At: "2027-05-01T00:00:00Z"},
		steward.Cut{Version: "v1.3.0", At: "2027-07-01T00:00:00Z"}, steward.Cut{Version: "v1.4.0", At: "2027-09-01T00:00:00Z"}), nil)
	var idle ledger.RefreshPlan
	if err := json.Unmarshal([]byte(s.ledger("refresh-items", "-issues", s.path("scratch/no-items.json"), "-times", quiet, s.path("catalog"))), &idle); err != nil {
		t.Fatal(err)
	}
	if len(idle.Inactive) != 0 || len(idle.Open) != 0 {
		t.Errorf("releases with no request: %+v", idle)
	}
	// A request is the steward team's: its pull request's author or a standing approver of its
	// head commit is on the team (LIF-8); anyone else's fails the approval check.
	if err := copyTree(s.path("catalog"), s.path("scratch/request-base")); err != nil {
		t.Fatal(err)
	}
	s.write("scratch/request-team.json", `{"example-accelerators/stewards": ["example-engineer"]}`)
	s.ledger("members", "-current", s.path("scratch/request-team.json"), "-times", published, "-today", "2027-01-03", "-out", s.path("scratch/request-members.yaml"))
	req := s.request()
	head := strings.Repeat("ab", 20)
	for author, want := range map[string]string{"example-maintainer": "is a member of example-accelerators/stewards", "example-engineer": ""} {
		s.write("scratch/request-approvals.yaml", "kind: SpaceApprovals\nhead: "+head+"\nauthor: "+author+"\nreviews: []\n")
		args := []string{"validate", "-members", s.path("scratch/request-members.yaml"), "-base", s.path("scratch/request-base"),
			"-approvals", s.path("scratch/request-approvals.yaml"), s.path("catalog")}
		var out, errb bytes.Buffer
		if code := run(args, &out, &errb); (code == 1) != (want != "") || !strings.Contains(out.String(), want) {
			t.Errorf("a request by %s: exit %d, want naming %q\n%s%s", author, code, want, out.String(), errb.String())
		}
	}
	// The request merged while e2ePrevious was the newest release; v1.1.0 ships before the
	// nightly draw, which draws against it: a request names no release, and a draw is of the
	// newest published release only.
	s.refused("not the newest", "draw-grids", "-release", e2ePrevious, "-commit", e2eCommit, "-draws", s.draws, "-at", "2027-01-04T00:00:00Z", "-times", published,
		"-gates", s.gates(), "-out", s.path("scratch/previous"), s.ledgerDir())
	out := s.path("scratch/release")
	s.ledger("draw-grids", "-release", e2eRelease, "-commit", e2eCommit, "-draws", s.draws, "-at", "2027-01-04T00:00:00Z", "-times", published, "-gates", s.gates(), "-out", out, s.ledgerDir())
	s.commitGrids(out)
	rel := s.grid("example-npu-vllm-1")
	if rel.Type != stewardship.GridRelease || rel.Judges != e2eRelease || len(rel.Configurations) != 10 || rel.DeadlineNotBefore != "2027-03-05T00:00:00Z" {
		t.Fatalf("release grid: %+v", rel)
	}
	// A request is answered once; a second of the same chip and engine before the next release
	// is answered by the grid already drawn, and no grid is drawn twice.
	if out := s.ledger("draw-grids", "-release", e2eRelease, "-commit", e2eCommit, "-draws", s.draws, "-at", "2027-01-04T01:00:00Z", "-times", published,
		"-gates", s.gates(), "-out", s.path("scratch/rerun"), s.ledgerDir()); !strings.Contains(out, "no grid drawn") {
		t.Errorf("a request answered again: %s", out)
	}
	dup := s.request()
	out = s.path("scratch/duplicate")
	if got := s.ledger("draw-grids", "-release", e2eRelease, "-commit", e2eCommit, "-draws", s.draws, "-at", "2027-01-05T00:00:00Z", "-times", published,
		"-gates", s.gates(), "-out", out, s.ledgerDir()); !strings.Contains(got, dup+" answered by "+rel.ID()) {
		t.Errorf("a duplicate request: %s", got)
	}
	s.commitGrids(out)
	d, err := steward.LoadDraws(s.draws)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range []string{req, dup} {
		if g, ok := d.Answered(r); !ok || g != rel.ID() {
			t.Errorf("request %s answered by %q (%v), want %s", r, g, ok, rel.ID())
		}
	}
	if len(d.Grids) != 1 {
		t.Errorf("grids drawn: %d, want 1", len(d.Grids))
	}

	// Two candidates, pre-registered by hash, each drawn a candidate grid; a third is refused
	// until the next release cut.
	s.preregister("example-npu-vllm-step-1", "1100.0")
	s.preregister("example-npu-vllm-step-2", "1000.0")
	s.preregister("example-npu-vllm-step-3", "900.0")
	draw := s.times("draw", "2027-01-12T00:00:00Z", cuts, nil)
	s.drawCandidate("example-npu-vllm-step-1", "2027-01-10T00:00:00Z", draw)
	s.drawCandidate("example-npu-vllm-step-2", "2027-01-11T00:00:00Z", draw)
	s.refused("budget of 2", "draw-grids", "-candidate", "example-npu-vllm-step-3", "-draws", s.draws, "-at", "2027-01-12T00:00:00Z", "-times", draw,
		"-gates", s.gates(), "-out", s.path("scratch/third"), s.ledgerDir())
	s.refused("a candidate is drawn one grid", "draw-grids", "-candidate", "example-npu-vllm-step-1", "-draws", s.draws, "-at", "2027-01-21T00:00:00Z",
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
		"stewardship/attempts/example-npu-vllm-1/late.yaml":  "2027-04-01T12:00:00Z",
		"stewardship/attempts/example-npu-vllm-2/all.yaml":   "2027-02-02T00:00:00Z",
		"stewardship/attempts/example-npu-vllm-3/all.yaml":   "2027-02-03T00:00:00Z",
	})
	status := s.ledger("grid-status", "-times", times, s.path("catalog"))
	for _, want := range []string{
		"example-npu-vllm-1: release grid of space version 1, drawn 2027-01-04T00:00:00Z, deadline 2027-04-01T00:00:00Z, closed",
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
	// The anchor list holds stewarded units, so the release carries stewarded.yaml (D12).
	s.ledger("check", "-release", s.ledgerDir())
	list, err := os.ReadFile(filepath.Join(pub, "stewarded.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(pub, "stewarded.yaml")); err != nil {
		t.Fatal(err)
	}
	s.refused("the anchor list holds stewarded units", "check", "-release", s.ledgerDir())
	s.write("catalog/ledger/published/stewarded.yaml", string(list))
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

	// The dashboard's nightly after the deadlines: the release grid's judgment and each closed
	// candidate grid's lanes, from the support inputs of the release before the landing.
	base := t.TempDir()
	if err := copyTree(s.root, base); err != nil {
		t.Fatal(err)
	}
	s.supportInputs(base, times, "scratch/support-nightly.json")
	// The registry the dashboard scores a candidate with is the release's, with only the
	// chip's entries the candidate's pre-registered values.
	cands, _, err := ledger.LoadSteward(s.gates())
	if err != nil {
		t.Fatal(err)
	}
	reg := t.TempDir()
	if err := copyTree(s.path("registry"), reg); err != nil {
		t.Fatal(err)
	}
	csArgs := []string{"-chip", "example-npu", "-set", "cost-model-example", "-registry", reg, s.path("candidates/example-npu-vllm-step-1.yaml")}
	s.refused("not to the pre-registered", append([]string{"candidate-set", "-values", strings.Repeat("0", 64)}, csArgs...)...)
	s.refused("not the pre-registered \"cost-model-other\"", "candidate-set", "-values", cands["example-npu-vllm-step-1"].ValuesSHA256, "-chip", "example-npu",
		"-set", "cost-model-other", "-registry", reg, s.path("candidates/example-npu-vllm-step-1.yaml"))
	if h := strings.TrimSpace(s.ledger(append([]string{"candidate-set", "-values", cands["example-npu-vllm-step-1"].ValuesSHA256}, csArgs...)...)); h != cands["example-npu-vllm-step-1"].ValuesSHA256 {
		t.Errorf("the candidate's registry holds values hashing to %s", h)
	}
	nightly := s.dashboard("scratch/support-nightly.json")

	// The gate after the deadline: candidate A passes when the dashboard passes its lanes;
	// candidate B fails on every lane for its one missing point, whatever the lanes show.
	lanes := func(id string) string {
		if nightly != "" {
			return filepath.Join(nightly, "lanes", id+".json")
		}
		cands, _, err := ledger.LoadSteward(s.gates())
		if err != nil {
			t.Fatal(err)
		}
		s.writeYAML("scratch/lanes-"+id+".yaml", ledger.StewardLanes{Kind: ledger.KindStewardLanes, Candidate: id,
			ValuesSHA256: cands[id].ValuesSHA256, Lanes: []ledger.LaneOutcome{{Lane: "chip=example-npu", Passed: true}}})
		return s.path("scratch/lanes-" + id + ".yaml")
	}
	verdict := func(id string) *ledger.StewardVerdict {
		out := s.path("registry/gates/steward/verdicts/" + id + ".yaml")
		s.ledger("steward-gate", "-candidate", id, "-set", s.path("candidates/"+id+".yaml"), "-lanes", lanes(id), "-times", times,
			"-draws", s.draws, "-gates", s.gates(), "-out", out, s.ledgerDir())
		_, vs, err := ledger.LoadSteward(s.gates())
		if err != nil {
			t.Fatal(err)
		}
		return vs[id]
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
	s.judge(nightly, times)

	// Landing: the pull request that commits A's passing verdict lands A's values; other values
	// are refused.
	baseLedger := filepath.Join(base, "catalog", "ledger")
	s.writeSet("registry/coefficients/cost-model-example.yaml", "1050.0")
	s.refused("not to the pre-registered", "check-base", baseLedger, s.ledgerDir())
	if err := copyTree(s.path("candidates/example-npu-vllm-step-1.yaml"), s.path("registry/coefficients/cost-model-example.yaml")); err != nil {
		t.Fatal(err)
	}
	s.ledger("check-base", baseLedger, s.ledgerDir())

	// Publishing: the support inputs the dashboard's scoring reads, and the nightly's refresh items.
	s.publish(base, times, rel)

	// A steward whose refresh items lapse two consecutive windows is inactive: the next release
	// draws it no grid (LIF-9). The items open on 2027-04-02 and 2027-05-15, so their windows
	// close at v1.4.0 and v1.5.0.
	s.writeYAML("scratch/two.yaml", ledger.RefreshFindings{Kind: ledger.KindRefreshFindings, Findings: []ledger.Finding{
		{Chip: "example-npu", Engine: "vllm", Trigger: "lane_regression", Detail: "a missing point"},
		{Chip: "example-npu", Engine: "vllm", Trigger: "prices_moved", Detail: "an entry changed"}}})
	s.write("scratch/none.json", "[]")
	var plan ledger.RefreshPlan
	if err := json.Unmarshal([]byte(s.ledger("refresh-items", "-issues", s.path("scratch/none.json"), "-times", times, "-findings", s.path("scratch/two.yaml"),
		s.path("catalog"))), &plan); err != nil {
		t.Fatal(err)
	}
	var open []ledger.Issue
	for i, o := range plan.Open {
		open = append(open, ledger.Issue{Number: i + 1, State: "OPEN", Body: o.Body, CreatedAt: []string{"2027-04-02T00:00:00Z", "2027-05-15T00:00:00Z"}[i]})
	}
	b, _ := json.Marshal(open)
	s.write("scratch/lapsed.json", string(b))
	later := s.times("later", "2027-07-02T00:00:00Z", append(cuts, steward.Cut{Version: "v1.3.0", At: "2027-05-01T00:00:00Z"},
		steward.Cut{Version: "v1.4.0", At: "2027-06-01T00:00:00Z"}, steward.Cut{Version: "v1.5.0", At: "2027-07-01T00:00:00Z"}), nil)
	s.request()
	if out := s.ledger("draw-grids", "-release", "v1.5.0", "-commit", e2eCommit, "-draws", s.draws, "-issues", s.path("scratch/lapsed.json"), "-times", later,
		"-at", "2027-07-01T00:00:00Z", "-gates", s.gates(), "-out", s.path("scratch/lapsed"), s.ledgerDir()); len(open) != 2 ||
		!strings.Contains(out, "no release grid for example-npu vllm: its steward lapsed 2 refresh windows") {
		t.Errorf("an inactive steward's release draw (%d items): %s", len(open), out)
	}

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
			cuts := []steward.Cut{{Version: "v1.1.0", At: "2027-01-03T00:00:00Z"}}
			s.drawRelease("2027-01-04T00:00:00Z", s.times("published", "2027-01-04T00:00:00Z", cuts, nil))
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
	s.drawRelease("2027-01-04T00:00:00Z", s.times("published", "2027-01-04T00:00:00Z", []steward.Cut{{Version: "v1.1.0", At: "2027-01-03T00:00:00Z"}}, nil))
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
	s.refused("a candidate is drawn one grid", "draw-grids", "-candidate", "example-npu-vllm-step-1", "-draws", s.draws, "-at", "2027-01-11T00:00:00Z",
		"-times", later, "-gates", s.gates(), "-out", s.path("scratch/again"), s.ledgerDir())
	s.drawCandidate("example-npu-vllm-step-2", "2027-01-11T00:00:00Z", later)
	for _, c := range s.grid("example-npu-vllm-3").Configurations {
		if id, _ := ledger.ID(ledger.SpaceRoleKey("example-npu", "vllm", c)); used[id] {
			t.Errorf("the new version's grid drew %s, a key an earlier version's grid drew", c)
		}
	}
	s.refused("budget of 2", "draw-grids", "-candidate", "example-npu-vllm-step-3", "-draws", s.draws, "-at", "2027-01-12T00:00:00Z",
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
// writeUnits writes the source's units: one training measurement at every configuration of the
// chip's vllm space, their measured hashes counting from first; it returns them.
func (s *stewardRun) writeUnits(chip, src string, first int) []ledger.Unit {
	s.t.Helper()
	sp, err := contracts.LoadMeasurementSpace(s.path("catalog/stewardship/spaces/" + chip + "-vllm-v1.yaml"))
	if err != nil {
		s.t.Fatal(err)
	}
	var units []ledger.Unit
	for i, c := range sp.Configurations() {
		id := ledger.SpaceRoleKey(chip, "vllm", c)
		rk, _ := ledger.ID(id)
		id["record"], id["concurrency"] = i, c.Concurrency
		uid, _ := ledger.ID(id)
		units = append(units, ledger.Unit{UnitID: uid, RoleKey: rk, Identity: id, Measurements: []ledger.Measurement{{Record: fmt.Sprint(i),
			Measured: fmt.Sprintf("%064x", i+first), Duplicates: []string{}, Merged: []ledger.MergedRecord{}, Recorded: map[string]any{}}}})
	}
	var gz bytes.Buffer
	if err := ledger.EncodeUnits(&gz, units); err != nil {
		s.t.Fatal(err)
	}
	s.write("catalog/ledger/units/"+src+".jsonl.gz", gz.String())
	return units
}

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

// A request is answered for its own chip and engine only (D12): with two stewarded chips, a
// request for one draws no grid of the other, and the other's grid never answers it.
func TestARequestIsAnsweredForItsOwnChip(t *testing.T) {
	s := newStewardRun(t)
	chip, err := os.ReadFile(s.path("catalog/hardware/example-npu.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	s.write("catalog/hardware/example-npu2.yaml", string(chip))
	s.write("catalog/stewardship/records/example.yaml", "kind: StewardshipRecord\norganization: Example Accelerators\n"+
		"team: example-accelerators/stewards\ncontact: stewards@example.com\nchips: [example-npu, example-npu2]\nrefresh_window_releases: 1\n")
	s.write("catalog/stewardship/spaces/example-npu2-vllm-v1.yaml",
		strings.Replace(fmt.Sprintf(e2eSpace, e2eLayouts(60)), "chip: example-npu\n", "chip: example-npu2\n", 1))
	s.addSource(e2eSource + "-2")
	var srcs ledger.Sources
	b, err := os.ReadFile(s.path("catalog/ledger/sources.yaml"))
	if err != nil || yaml.Unmarshal(b, &srcs) != nil {
		t.Fatal(err)
	}
	srcs.Sources[1].Stewarded = &ledger.Stewarded{Chip: "example-npu2"}
	s.writeYAML("catalog/ledger/sources.yaml", srcs)
	s.writeUnits("example-npu2", e2eSource+"-2", 1001)
	published := s.times("published", "2027-01-04T00:00:00Z", []steward.Cut{{Version: "v1.1.0", At: "2027-01-03T00:00:00Z"}}, nil)
	draw := func(name, at string) string {
		out := s.path("scratch/" + name)
		got := s.ledger("draw-grids", "-release", e2eRelease, "-commit", e2eCommit, "-draws", s.draws, "-at", at, "-times", published,
			"-gates", s.gates(), "-out", out, s.ledgerDir())
		s.commitGrids(out)
		return got
	}

	s.drawRelease("2027-01-04T00:00:00Z", published)
	d, err := steward.LoadDraws(s.draws)
	if err != nil {
		t.Fatal(err)
	}
	if len(d.Grids) != 1 || d.Grids[0].Chip != "example-npu" {
		t.Fatalf("a request for example-npu drew %+v", d.Grids)
	}
	s.write("catalog/"+steward.RequestsDir+"/example-npu2-vllm-1.yaml", "kind: ReleaseGridRequest\nchip: example-npu2\nengine: vllm\n")
	if got := draw("npu2", "2027-01-05T00:00:00Z"); strings.Contains(got, "answered by") {
		t.Errorf("example-npu2's request answered by another chip's grid: %s", got)
	}
	if d, err = steward.LoadDraws(s.draws); err != nil {
		t.Fatal(err)
	}
	if g, ok := d.Answered("example-npu2-vllm-1"); !ok || g != "example-npu2-vllm-1" || len(d.Grids) != 2 {
		t.Errorf("example-npu2's request answered by %q (%v), %d grid(s)", g, ok, len(d.Grids))
	}
}
