package ledger

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts"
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

const (
	// KindSupportInputs is SupportInputs.Kind.
	KindSupportInputs = "SupportInputs"
	// SupportErrorBoundPct is the support error bound (COV-14): the most a band's median relative
	// error, and the upper end of its 95 percent interval, may be on each headline metric for the
	// level steward-checked or validated. The design leaves the number to the invariant
	// registry, which holds none yet; it is a Go constant so that no gate pin moves.
	SupportErrorBoundPct = 20
)

// SupportInputs is one release's support inputs, one entry per catalog chip and engine.
type SupportInputs struct {
	Kind string `json:"kind"`
	// Release is the release commit whose registry the entries describe.
	Release string `json:"release"`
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
	// PricesChanged names what moved the chip's prices since the previous release: each
	// registry entry applying to the chip that was added, removed or changed, and the engine's
	// lowering when the release changed it. Empty when nothing moved them (COV-14).
	PricesChanged []string `json:"prices_changed"`
	// StewardLanded are the entries of PricesChanged that hold a passing steward candidate's
	// values: the steward's own change, judged by its candidate grid (VAL-6).
	StewardLanded []string      `json:"steward_landed"`
	ReleaseGrids  []ReleaseGrid `json:"release_grids"`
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
	// Catalog is the catalog directory of main: its chips, records, grids and attempts.
	Catalog string
	// Ledger is the catalog/ledger directory whose sources.yaml names the stewarded sources.
	Ledger  string
	Release string
	// Registry and Previous are the registry directories of the release and of the release
	// before it; Previous empty compares nothing.
	Registry, Previous string
	// Gates is the gates directory of main: its defaults, and the steward verdicts that name
	// the landed candidates.
	Gates   string
	Engines []string
	// Lowered names the engines whose lowering the release changed.
	Lowered map[string]bool
	// Conformance holds the selected-entry reports of the conformance scenarios' runs, by
	// "<chip>/<engine>".
	Conformance map[string][]result.SelectedEntries
	Times       *steward.Times
}

// BuildSupportInputs builds the support inputs of every catalog chip and engine.
func BuildSupportInputs(in SupportSources) (*SupportInputs, error) {
	st, err := steward.Load(in.Catalog)
	if err != nil {
		return nil, err
	}
	srcs, err := LoadSources(in.Ledger)
	if err != nil {
		return nil, err
	}
	cur, err := registryEntries(in.Registry)
	if err != nil {
		return nil, err
	}
	var prev map[string]keyedEntry
	if in.Previous != "" {
		if prev, err = registryEntries(in.Previous); err != nil {
			return nil, err
		}
	}
	landed, err := stewardLanded(in.Gates, cur)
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
	out := &SupportInputs{Kind: KindSupportInputs, Release: in.Release, MinPoints: minPoints, MarginPct: 100 * margin,
		ErrorBoundPct: SupportErrorBoundPct, Chips: []ChipSupport{}}
	stewarded := srcs.stewardedChips()
	for _, p := range chips {
		chip := dataset.Stem(p)
		for _, engine := range in.Engines {
			c := ChipSupport{Chip: chip, Engine: engine, Priced: true, Sources: []string{}, StewardLanded: []string{}, ReleaseGrids: []ReleaseGrid{},
				Calibrated: CalibratedCondition(in.Conformance[chip+"/"+engine])}
			if r, ok := st.Steward(chip); ok {
				c.Steward = &StewardOf{Organization: r.Organization, Team: r.Team, RefreshWindowReleases: r.RefreshWindowReleases, Active: !r.Inactive}
			}
			for _, id := range sortedKeys(stewarded) {
				if stewarded[id] == chip {
					c.Sources = append(c.Sources, id)
				}
			}
			c.PricesChanged = pricesChanged(prev, cur, chip)
			for _, n := range c.PricesChanged {
				if landed[chip][n] {
					c.StewardLanded = append(c.StewardLanded, n)
				}
			}
			if in.Previous != "" && in.Lowered[engine] {
				c.PricesChanged = append(c.PricesChanged, "lowering of "+engine)
			}
			for _, g := range st.Grids() {
				if g.Type != stewardship.GridRelease || g.Chip != chip || g.Engine != engine {
					continue
				}
				rg, err := releaseGrid(st, g, in.Times)
				if err != nil {
					return nil, err
				}
				c.ReleaseGrids = append(c.ReleaseGrids, rg)
			}
			out.Chips = append(out.Chips, c)
		}
	}
	return out, nil
}

func releaseGrid(st *steward.Stewards, g *stewardship.Grid, times *steward.Times) (ReleaseGrid, error) {
	s, err := st.Status(g, times)
	if err != nil {
		return ReleaseGrid{}, err
	}
	rg := ReleaseGrid{Grid: g.ID(), Judges: g.Judges, DrawnAt: g.DrawnAt, Deadline: s.Deadline.Format(time.RFC3339),
		Resolved: s.Resolved, Closed: s.Closed, Missing: []GridPoint{}, Units: []GridUnitRef{}}
	for _, c := range s.Missing {
		rk, err := ID(SpaceRoleKey(g.Chip, g.Engine, c))
		if err != nil {
			return ReleaseGrid{}, err
		}
		rg.Missing = append(rg.Missing, GridPoint{RoleKey: rk, Configuration: configOf(c)})
	}
	for _, j := range s.Attempts {
		if j.Class != steward.Valid || j.Attempt.Outcome != stewardship.OutcomeMeasured {
			continue
		}
		u, err := GridUnit(g, j.Rel, j.Entry, &j.Attempt)
		if err != nil {
			return ReleaseGrid{}, err
		}
		rg.Units = append(rg.Units, GridUnitRef{UnitID: u.UnitID, RoleKey: u.RoleKey, Configuration: configOf(j.Attempt.Configuration),
			URL: j.Attempt.Data.URL, SHA256: j.Attempt.Data.SHA256})
	}
	return rg, nil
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
		if c == nil || !verdicts[id].Passed {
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

// pricesChanged lists the entries applying to chip that differ between prev and cur, each once.
func pricesChanged(prev, cur map[string]keyedEntry, chip string) []string {
	out := []string{}
	if prev == nil {
		return out
	}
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
	return out
}
