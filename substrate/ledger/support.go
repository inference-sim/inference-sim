package ledger

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/invariants"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
	"github.com/inference-sim/inference-sim/substrate/validate/dataset"
	"github.com/inference-sim/inference-sim/substrate/validate/registry"
	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

// Support inputs (COV-14): what the substrate holds about each catalog chip and engine for the
// support level of a release. The level, the stewarded band and the paired supplement are
// computed by accuracy-dashboard's scoring, the only scorer (COV-1, RFC #3199 decision 5); this
// file reads only the catalog, the registry and the stewardship files.

// KindSupportInputs is SupportInputs.Kind.
const KindSupportInputs = "SupportInputs"

// SupportErrorBoundPct is the support error bound (COV-14) the invariant registry holds: the
// most a band's median relative error, and the upper end of its 95 percent interval, may be on
// each headline metric for the level steward-checked or validated.
func SupportErrorBoundPct(reg *invariants.Registry) (float64, error) {
	inv, ok := reg.Get("COV-14")
	if v := inv.Thresholds["support_error_bound_pct"]; ok && v > 0 {
		return v, nil
	}
	return 0, errors.New("the invariant registry's COV-14 holds no thresholds.support_error_bound_pct")
}

// SupportInputs is one release's support inputs, one entry per catalog chip and engine.
type SupportInputs struct {
	Kind string `json:"kind"`
	// Release is the release version whose prices the entries describe, Commit its commit and
	// Previous the release before it ("" for none).
	Release  string `json:"release"`
	Commit   string `json:"commit"`
	Previous string `json:"previous"`
	// MinPoints, MarginPct and ErrorBoundPct are the thresholds a level is judged by: min_points
	// and the margin d of VAL-6 (registry/gates/defaults.yaml), and SupportErrorBoundPct.
	MinPoints     int           `json:"min_points"`
	MarginPct     float64       `json:"margin_pct"`
	ErrorBoundPct float64       `json:"error_bound_pct"`
	Chips         []ChipSupport `json:"chips"`
}

// ChipSupport is what the substrate holds about one chip and engine.
type ChipSupport struct {
	Chip   string `json:"chip"`
	Engine string `json:"engine"`
	// Priced: the chip is a catalog chip, so it has its datasheet facts, and the completeness
	// test every release passes (VAL-2, SUB-7) gives every primitive family a value on it.
	Priced     bool      `json:"priced"`
	Calibrated Condition `json:"calibrated"`
	// Steward is the chip's stewardship record, nil when the chip has none (LIF-8).
	Steward *StewardOf `json:"steward"`
	// Sources are the ledger sources stewarded for the chip; their points never join the
	// headline (COV-11).
	Sources []string `json:"stewarded_sources"`
	// PricesChanged names what moved the chip's prices since the previous release
	// (PriceChanges). Empty when nothing moved them (COV-14).
	PricesChanged []string `json:"prices_changed"`
	// StewardLanded are the entries of PricesChanged that hold a passing steward candidate's
	// values: the steward's own change, judged by its candidate grid (VAL-6).
	StewardLanded []string `json:"steward_landed"`
	// EngineUpgraded is true when the release moved the engine to another upstream release.
	EngineUpgraded bool            `json:"engine_upgraded"`
	ReleaseGrids   []ReleaseGrid   `json:"release_grids"`
	CandidateGrids []CandidateGrid `json:"candidate_grids"`
}

// CandidateGrid is a steward candidate's grid and its intake. Its missing points are published
// only as a count (COV-7, D12).
type CandidateGrid struct {
	Grid      string `json:"grid"`
	Candidate string `json:"candidate"`
	Set       string `json:"set"`
	// ValuesSHA256 is the pre-registered hash of the candidate's values, which the lanes
	// are scored with.
	ValuesSHA256 string `json:"values_sha256"`
	// Deadline is the grid's deadline, from which the lanes' scoring bounds its retries of a
	// failing host.
	Deadline string        `json:"deadline"`
	Closed   bool          `json:"closed"`
	Missing  int           `json:"missing"`
	Units    []GridUnitRef `json:"units"`
}

// Condition is whether a level's condition holds, and why.
type Condition struct {
	Holds  bool   `json:"holds"`
	Reason string `json:"reason"`
}

// StewardOf is the record of a chip's steward.
type StewardOf struct {
	Organization          string `json:"organization"`
	Team                  string `json:"team"`
	RefreshWindowReleases int    `json:"refresh_window_releases"`
	Active                bool   `json:"active"`
}

// ReleaseGrid is a release grid of the chip and engine and its intake at the times given.
type ReleaseGrid struct {
	Grid     string `json:"grid"`
	Judges   string `json:"judges"`
	DrawnAt  string `json:"drawn_at"`
	Deadline string `json:"deadline"`
	// Resolved is false until the first MINOR or MAJOR cut after the draw; Deadline is then
	// the earliest it can be.
	Resolved bool `json:"resolved"`
	Closed   bool `json:"closed"`
	// PricesChangedSince names what moved the chip's prices from the release the grid judges
	// to this release; a closed grid with none still judges this release's prices.
	PricesChangedSince []string `json:"prices_changed_since"`
	// Missing are the drawn configurations with no valid measured attempt; at the deadline,
	// the grid's missing points (D12).
	Missing []GridPoint `json:"missing"`
	// Units are the valid measured attempts: the grid's prospective anchor units.
	Units []GridUnitRef `json:"units"`
}

// GridPoint is a drawn configuration and its role key.
type GridPoint struct {
	RoleKey       string     `json:"role_key"`
	Configuration GridConfig `json:"configuration"`
}

// GridUnitRef is one prospective anchor unit and the data it pins.
type GridUnitRef struct {
	UnitID        string     `json:"unit_id"`
	RoleKey       string     `json:"role_key"`
	Configuration GridConfig `json:"configuration"`
	URL           string     `json:"url"`
	SHA256        string     `json:"sha256"`
}

// GridConfig is a configuration as the dashboard reads it.
type GridConfig struct {
	Model          string `json:"model"`
	TP             int    `json:"tp"`
	PP             int    `json:"pp"`
	DP             int    `json:"dp"`
	ExpertParallel bool   `json:"expert_parallel"`
	Workload       string `json:"workload"`
	Concurrency    int    `json:"concurrency"`
}

func configOf(c stewardship.Configuration) GridConfig {
	return GridConfig{c.Model, c.Layout.TP, c.Layout.PP, c.Layout.DP, c.Layout.ExpertParallel, c.Workload, c.Concurrency}
}

// SupportSources are the inputs of BuildSupportInputs.
type SupportSources struct {
	// Catalog, Ledger and Gates are main's: its chips, records and attempts, the sources.yaml
	// that names the stewarded sources, and the gate defaults, pre-registrations and verdicts.
	Catalog, Ledger, Gates string
	// Draws is the record of the drawn grids, the only grids read (D12).
	Draws *steward.Draws
	// Release is the release version described, Commit its commit, Previous the release before
	// it ("" for none).
	Release, Commit, Previous string
	// Tree returns a checkout of the repository at a release version: it is asked for Release,
	// Previous, and the release of every closed release grid.
	Tree func(version string) (string, error)
	// Lowered names, by release version, the engines whose lowering changed from that release to
	// Release; the caller diffs the engines' directories, which the substrate does not read (X7).
	Lowered map[string][]string
	Engines []string
	// Conformance holds the selected-entry reports of the conformance scenarios' runs, by
	// "<chip>/<engine>".
	Conformance map[string][]result.SelectedEntries
	Times       *steward.Times
	// Plan is the refresh items' plan, which says whose steward is inactive; nil for none.
	Plan *RefreshPlan
}

// BuildSupportInputs builds the support inputs of every catalog chip and engine.
func BuildSupportInputs(in SupportSources) (*SupportInputs, error) {
	st, err := steward.Load(in.Catalog)
	if err != nil {
		return nil, err
	}
	st.UseDraws(in.Draws)
	srcs, err := LoadSources(in.Ledger)
	if err != nil {
		return nil, err
	}
	tree := in.Tree
	rel, err := tree(in.Release)
	if err != nil {
		return nil, err
	}
	cur, err := registryEntries(filepath.Join(rel, "substrate", "registry"))
	if err != nil {
		return nil, err
	}
	landed, err := stewardLanded(in.Gates, cur)
	if err != nil {
		return nil, err
	}
	cands, _, err := LoadSteward(in.Gates)
	if err != nil {
		return nil, err
	}
	chips, err := filepath.Glob(filepath.Join(in.Catalog, "hardware", "*.yaml"))
	if err != nil {
		return nil, err
	}
	minPoints, err := GateMinPoints(in.Gates)
	if err != nil {
		return nil, err
	}
	margin, err := GateMargin(in.Gates)
	if err != nil {
		return nil, err
	}
	reg, err := invariants.Embedded()
	if err != nil {
		return nil, err
	}
	bound, err := SupportErrorBoundPct(reg)
	if err != nil {
		return nil, err
	}
	out := &SupportInputs{Kind: KindSupportInputs, Release: in.Release, Commit: in.Commit, Previous: in.Previous, MinPoints: minPoints,
		MarginPct: 100 * margin, ErrorBoundPct: bound, Chips: []ChipSupport{}}
	stewarded := srcs.stewardedChips()
	for _, p := range chips {
		chip := dataset.Stem(p)
		for _, engine := range in.Engines {
			c := ChipSupport{Chip: chip, Engine: engine, Priced: true, Sources: []string{}, PricesChanged: []string{}, StewardLanded: []string{},
				ReleaseGrids: []ReleaseGrid{}, CandidateGrids: []CandidateGrid{}, Calibrated: CalibratedCondition(in.Conformance[chip+"/"+engine])}
			if r, ok := st.Steward(chip); ok {
				c.Steward = &StewardOf{Organization: r.Organization, Team: r.Team, RefreshWindowReleases: r.RefreshWindowReleases,
					Active: !r.Inactive && (in.Plan == nil || !in.Plan.IsInactive(chip))}
			}
			for _, id := range sortedKeys(stewarded) {
				if stewarded[id] == chip {
					c.Sources = append(c.Sources, id)
				}
			}
			if in.Previous != "" {
				prev, err := tree(in.Previous)
				if err != nil {
					return nil, err
				}
				if c.PricesChanged, c.EngineUpgraded, err = PriceChanges(prev, rel, chip, engine, slices.Contains(in.Lowered[in.Previous], engine)); err != nil {
					return nil, err
				}
			}
			for _, n := range c.PricesChanged {
				if landed[chip][n] {
					c.StewardLanded = append(c.StewardLanded, n)
				}
			}
			for _, g := range st.Grids() {
				if g.Chip != chip || g.Engine != engine {
					continue
				}
				if g.Type == stewardship.GridCandidate {
					cg, err := candidateGrid(st, g, cands[g.Candidate], in.Times)
					if err != nil {
						return nil, err
					}
					c.CandidateGrids = append(c.CandidateGrids, cg)
					continue
				}
				if in.Times.Void(g) {
					continue
				}
				rg, err := releaseGrid(st, g, in.Times)
				if err != nil {
					return nil, err
				}
				if rg.Closed && g.Judges != in.Release {
					from, err := tree(g.Judges)
					if err != nil {
						return nil, err
					}
					if rg.PricesChangedSince, _, err = PriceChanges(from, rel, chip, engine, slices.Contains(in.Lowered[g.Judges], engine)); err != nil {
						return nil, err
					}
				}
				c.ReleaseGrids = append(c.ReleaseGrids, rg)
			}
			out.Chips = append(out.Chips, c)
		}
	}
	return out, nil
}

// unitRefs returns the grid's prospective units: its valid measured attempts.
func unitRefs(g *stewardship.Grid, s *steward.GridStatus) ([]GridUnitRef, error) {
	out := []GridUnitRef{}
	for _, j := range s.Attempts {
		if j.Class != steward.Valid || j.Attempt.Outcome != stewardship.OutcomeMeasured {
			continue
		}
		u, err := GridUnit(g, j.Rel, j.Entry, &j.Attempt)
		if err != nil {
			return nil, err
		}
		out = append(out, GridUnitRef{UnitID: u.UnitID, RoleKey: u.RoleKey, Configuration: configOf(j.Attempt.Configuration),
			URL: j.Attempt.Data.URL, SHA256: j.Attempt.Data.SHA256})
	}
	return out, nil
}

func candidateGrid(st *steward.Stewards, g *stewardship.Grid, c *StewardCandidate, times *steward.Times) (CandidateGrid, error) {
	if c == nil {
		return CandidateGrid{}, fmt.Errorf("grid %s judges %s, which has no pre-registration", g.ID(), g.Candidate)
	}
	s, err := st.Status(g, times)
	if err != nil {
		return CandidateGrid{}, err
	}
	units, err := unitRefs(g, s)
	return CandidateGrid{Grid: g.ID(), Candidate: g.Candidate, Set: c.Set, ValuesSHA256: c.ValuesSHA256, Deadline: s.Deadline.Format(time.RFC3339), Closed: s.Closed, Missing: len(s.Missing), Units: units}, err
}

func releaseGrid(st *steward.Stewards, g *stewardship.Grid, times *steward.Times) (ReleaseGrid, error) {
	s, err := st.Status(g, times)
	if err != nil {
		return ReleaseGrid{}, err
	}
	rg := ReleaseGrid{Grid: g.ID(), Judges: g.Judges, DrawnAt: g.DrawnAt, Deadline: s.Deadline.Format(time.RFC3339),
		Resolved: s.Resolved, Closed: s.Closed, PricesChangedSince: []string{}, Missing: []GridPoint{}}
	for _, c := range s.Missing {
		rk, err := ID(SpaceRoleKey(g.Chip, g.Engine, c))
		if err != nil {
			return ReleaseGrid{}, err
		}
		rg.Missing = append(rg.Missing, GridPoint{RoleKey: rk, Configuration: configOf(c)})
	}
	rg.Units, err = unitRefs(g, s)
	return rg, err
}

// CalibratedCondition is the method test of G1 over a chip and engine's conformance runs
// (COV-14). A Result does not record each term's share of the predicted time, so the test is
// the strict form: every coefficient a run selected is measured, calibrated or not charged.
// With no run the condition is not evaluated, and a condition not evaluated does not hold.
func CalibratedCondition(reports []result.SelectedEntries) Condition {
	if len(reports) == 0 {
		return Condition{Reason: "no conformance scenario's run is given for the chip and engine, so the method test is not evaluated"}
	}
	for _, r := range reports {
		for _, c := range r.Coefficients {
			if c.Method != vocab.MethodMeasured && c.Method != vocab.MethodCalibrated && c.Method != vocab.MethodNotCharged {
				return Condition{Reason: fmt.Sprintf("%s/%s is %s, below calibrated", c.Set, c.Name, c.Method)}
			}
		}
	}
	return Condition{Holds: true, Reason: fmt.Sprintf("every coefficient of %d conformance run(s) is measured, calibrated or not charged", len(reports))}
}

// stewardLanded returns, by chip, the entries of cur that hold the values of a passing steward
// candidate for the chip.
func stewardLanded(gates string, cur map[string]keyedEntry) (map[string]map[string]bool, error) {
	out := map[string]map[string]bool{}
	cands, verdicts, err := LoadSteward(gates)
	if err != nil {
		return nil, err
	}
	for _, id := range sortedKeys(verdicts) {
		c := cands[id]
		// Only a verdict the gate job sealed lands anything. This job holds no seed; the release
		// job's carry-forward refuses every passing verdict whose seal does not verify.
		if c == nil || !verdicts[id].Passed || verdicts[id].Seal == "" {
			continue
		}
		set, err := contracts.LoadCoefficientSet(filepath.Join(gates, DirSteward, "sets", id+".yaml"))
		if err != nil {
			return nil, err
		}
		for _, e := range CandidateEntries(set, c.Chip) {
			k, err := entryKey(c.Set, e)
			if err != nil {
				return nil, err
			}
			if got, ok := cur[k]; ok && reflect.DeepEqual(got.entry, e) {
				if out[c.Chip] == nil {
					out[c.Chip] = map[string]bool{}
				}
				out[c.Chip][got.name] = true
			}
		}
	}
	return out, nil
}

type keyedEntry struct {
	name  string
	entry coefficient.Entry
}

// registryEntries reads every coefficient entry of a registry, keyed by set, name and scope.
func registryEntries(root string) (map[string]keyedEntry, error) {
	paths, err := registry.SetPaths(root)
	if err != nil {
		return nil, err
	}
	out := map[string]keyedEntry{}
	for _, p := range paths {
		s, err := contracts.LoadCoefficientSet(p)
		if err != nil {
			return nil, err
		}
		for _, e := range s.Coefficients {
			k, err := entryKey(dataset.Stem(p), e)
			if err != nil {
				return nil, err
			}
			out[k] = keyedEntry{name: dataset.Stem(p) + "/" + e.Name, entry: e}
		}
	}
	return out, nil
}

func entryKey(set string, e coefficient.Entry) (string, error) {
	scope, err := json.Marshal(e.Scope)
	return set + "/" + e.Name + " " + string(scope), err
}

// appliesTo reports whether an entry can price chip: its scope names no hardware, or names it.
func appliesTo(e coefficient.Entry, chip string) bool {
	if len(e.Scope.Hardware) == 0 {
		return true
	}
	for _, h := range e.Scope.Hardware {
		if strings.EqualFold(h, chip) {
			return true
		}
	}
	return false
}

// KernelPackages are the substrate packages the cost model imports, outside substrate/kernel
// (`go list -deps ./kernel/...`; TestKernelPackagesAreTheCostModelsImports keeps the two equal).
var KernelPackages = []string{
	"substrate",
	"substrate/contracts",
	"substrate/contracts/check",
	"substrate/contracts/engine/plan",
	"substrate/contracts/enginefacts",
	"substrate/contracts/kernel",
	"substrate/contracts/metrics",
	"substrate/contracts/spec/acceptance",
	"substrate/contracts/spec/coefficient",
	"substrate/contracts/spec/connector",
	"substrate/contracts/spec/deployment",
	"substrate/contracts/spec/evaluation",
	"substrate/contracts/spec/frame",
	"substrate/contracts/spec/hardware",
	"substrate/contracts/spec/homes",
	"substrate/contracts/spec/kernelimpls",
	"substrate/contracts/spec/measurement",
	"substrate/contracts/spec/model",
	"substrate/contracts/spec/pointrecord",
	"substrate/contracts/spec/result",
	"substrate/contracts/spec/result/pluginrec",
	"substrate/contracts/spec/router",
	"substrate/contracts/spec/routertable",
	"substrate/contracts/spec/routing",
	"substrate/contracts/spec/scenario",
	"substrate/contracts/spec/stewardship",
	"substrate/contracts/spec/trace",
	"substrate/contracts/spec/workload",
	"substrate/contracts/units",
	"substrate/contracts/vocab",
	"substrate/load",
	"substrate/validate/dataset",
}

// PriceInputs are the substrate files besides the registry entries whose change can move a
// chip's prices (LIF-9, §13.3), each with what the change is called: the cost model, the chip's
// hardware entry ("" names every chip's), the catalog models, devices and networks, the embedded
// snapshot, and the files of each package the cost model imports (KernelPackages; a path ending
// in /* names a directory's own files). No
// machine-readable price-change report exists, so a change to any of them counts as moving every
// chip it applies to: counting too much is safe, too little is not (COV-14). The engine's
// lowering is the caller's to state (Lowered): the substrate reads no engine file (X7). The
// release notes list the commits that touch these, the coefficients, the engines and stack.json.
func PriceInputs(chip string) [][2]string {
	hw := [2]string{"substrate/catalog/hardware/" + chip + ".yaml", "the hardware entry of " + chip}
	if chip == "" {
		hw = [2]string{"substrate/catalog/hardware", "the hardware entries"}
	}
	in := [][2]string{{"substrate/kernel", "the cost model (substrate/kernel)"}, hw, {"substrate/catalog/models", "the catalog models"},
		{"substrate/catalog/devices", "the catalog devices"}, {"substrate/catalog/networks", "the catalog networks"},
		{"substrate/load/snapshot", "the embedded catalog snapshot (substrate/load/snapshot)"}}
	for _, p := range KernelPackages {
		in = append(in, [2]string{p + "/*", "the package " + p + ", which the cost model imports"})
	}
	return in
}

// PriceChanges names what moved chip's prices on engine from the release checked out at from to
// the one at to: each registry entry applying to the chip that was added, removed or changed;
// each price input that changed (PriceInputs); the engine's lowering, when lowered says it
// changed; and the engine release, when stack.json moved it (the second result).
func PriceChanges(from, to, chip, engine string, lowered bool) ([]string, bool, error) {
	reg := func(t string) (map[string]keyedEntry, error) {
		return registryEntries(filepath.Join(t, "substrate", "registry"))
	}
	prev, err := reg(from)
	if err != nil {
		return nil, false, err
	}
	cur, err := reg(to)
	if err != nil {
		return nil, false, err
	}
	out := []string{}
	seen := map[string]bool{}
	note := func(k keyedEntry) {
		if appliesTo(k.entry, chip) && !seen[k.name] {
			seen[k.name] = true
			out = append(out, k.name)
		}
	}
	for k, c := range cur {
		if p, ok := prev[k]; !ok || !reflect.DeepEqual(p.entry, c.entry) {
			note(c)
		}
	}
	for k, p := range prev {
		if _, ok := cur[k]; !ok {
			note(p)
		}
	}
	sort.Strings(out)
	for _, in := range PriceInputs(chip) {
		a, err := treeDigest(filepath.Join(from, in[0]))
		if err != nil {
			return nil, false, err
		}
		b, err := treeDigest(filepath.Join(to, in[0]))
		if err != nil {
			return nil, false, err
		}
		if a != b {
			out = append(out, in[1])
		}
	}
	if lowered {
		out = append(out, "the lowering of "+engine)
	}
	va, err := engineVersion(from, engine)
	if err != nil {
		return nil, false, err
	}
	vb, err := engineVersion(to, engine)
	if err != nil {
		return nil, false, err
	}
	if va != vb {
		out = append(out, fmt.Sprintf("the engine release of %s (%s to %s)", engine, va, vb))
	}
	return out, va != vb, nil
}

// treeDigest hashes the non-test files under p (a file or a directory; dir/* names only the
// directory's own files), "" when p is absent.
func treeDigest(p string) (string, error) {
	top := filepath.Base(p) == "*"
	if top {
		p = filepath.Dir(p)
	}
	if r, err := filepath.EvalSymlinks(p); err == nil {
		p = r
	} else if errors.Is(err, fs.ErrNotExist) {
		return "", nil
	}
	h := sha256.New()
	err := filepath.WalkDir(p, func(f string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if d.Name() == "testdata" || top && f != p {
				return filepath.SkipDir
			}
			return nil
		}
		if strings.HasSuffix(f, "_test.go") {
			return nil
		}
		raw, err := os.ReadFile(f)
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(p, f)
		_, _ = fmt.Fprintf(h, "%s\x00%d\x00", filepath.ToSlash(rel), len(raw))
		h.Write(raw)
		return nil
	})
	return hex.EncodeToString(h.Sum(nil)), err
}

// engineVersion is the engine's release in the checkout's stack.json, "" when it names none.
func engineVersion(tree, engine string) (string, error) {
	raw, err := os.ReadFile(filepath.Join(tree, "stack.json"))
	if errors.Is(err, fs.ErrNotExist) {
		return "", nil
	}
	if err != nil {
		return "", err
	}
	var st struct {
		Engines []struct {
			Kind    string `json:"kind"`
			Version string `json:"version"`
		} `json:"engines"`
	}
	if err := json.Unmarshal(raw, &st); err != nil {
		return "", fmt.Errorf("%s/stack.json: %w", tree, err)
	}
	for _, e := range st.Engines {
		if e.Kind == engine {
			return e.Version, nil
		}
	}
	return "", nil
}
