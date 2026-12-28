package ledger

import (
	"errors"
	"fmt"
	"path/filepath"
	"reflect"
	"sort"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

// A release grid's judgment (VAL-6 Reach, D12). After a release grid's deadline, accuracy-
// dashboard's paired supplement scores its prospective anchor units against the release it
// judges and the release before it (COV-9) and publishes, per lane, whether the release is worse
// beyond d, at data/supplemental/steward/judgments/<grid>.json. The release job takes it from a
// pinned dashboard commit, seals it (seal-judgments), and the release bot commits it at
// registry/gates/steward/release/<grid>.yaml.
const (
	DirReleaseJudgments = "steward/release"
	KindReleaseJudgment = "ReleaseGridJudgment"
)

// ReleaseJudgment is the paired supplement's judgment of one release grid.
type ReleaseJudgment struct {
	Kind string `yaml:"kind"`
	Grid string `yaml:"grid"`
	// Release is the release the grid judges, Previous the release before it.
	Release  string `yaml:"release"`
	Previous string `yaml:"previous"`
	// Missing counts the grid's missing points at its deadline: configurations with no valid
	// measured attempt, as the intake counts them. NotScored counts the units the dashboard
	// could not score on the release; each is a regression, but not a missing point. Unpaired
	// counts the units the release scored and the release before it could not price (a model,
	// layout or chip it lacks): they stay in the band and out of the comparison, and regress
	// nothing (VAL-6 Reach).
	Missing   int         `yaml:"missing"`
	NotScored int         `yaml:"not_scored"`
	Unpaired  int         `yaml:"unpaired"`
	Lanes     []LaneWorse `yaml:"lanes"`
	// Dashboard is the accuracy-dashboard commit the judgment was taken from, SHA256 the
	// file's hash there, and Seal the release job's seal of the other fields: a judgment is
	// the dashboard's output at a pinned commit, never a file a person wrote.
	Dashboard string `yaml:"dashboard,omitempty"`
	SHA256    string `yaml:"sha256,omitempty"`
	Seal      string `yaml:"seal,omitempty"`
}

// SealJudgment seals j.
func (a *Assigner) SealJudgment(j *ReleaseJudgment) error {
	j.Seal = ""
	s, err := a.SealDoc("release-judgment", j)
	j.Seal = s
	return err
}

// JudgmentSealed reports whether j carries the release job's seal.
func (a *Assigner) JudgmentSealed(j *ReleaseJudgment) bool {
	c := *j
	c.Seal = ""
	return a.SealedDoc("release-judgment", &c, j.Seal)
}

// LaneWorse is whether the release is worse than the one before it beyond d on a lane.
type LaneWorse struct {
	Lane  string `yaml:"lane"`
	Worse bool   `yaml:"worse"`
}

// Regressed reports whether the grid shows a regression: a lane worse beyond d, or a missing
// point, which is a regression on every lane (VAL-6 Criteria).
func (j *ReleaseJudgment) Regressed() bool {
	if j.Missing > 0 || j.NotScored > 0 {
		return true
	}
	for _, l := range j.Lanes {
		if l.Worse {
			return true
		}
	}
	return false
}

// LoadReleaseJudgments reads the judgments under gates, by grid id.
func LoadReleaseJudgments(gates string) (map[string]*ReleaseJudgment, error) {
	return LoadReleaseJudgmentsIn(filepath.Join(gates, DirReleaseJudgments))
}

// LoadReleaseJudgmentsIn reads the judgments in dir, by grid id.
func LoadReleaseJudgmentsIn(dir string) (map[string]*ReleaseJudgment, error) {
	paths, err := filepath.Glob(filepath.Join(dir, "*.yaml"))
	if err != nil {
		return nil, err
	}
	out := map[string]*ReleaseJudgment{}
	var errs []error
	for _, p := range paths {
		var j ReleaseJudgment
		if err := decodeStrictFile(p, &j); err != nil {
			errs = append(errs, err)
			continue
		}
		if j.Kind != KindReleaseJudgment || j.Grid+".yaml" != filepath.Base(p) {
			errs = append(errs, fmt.Errorf("%s: a %s of the grid its file names", p, KindReleaseJudgment))
			continue
		}
		out[j.Grid] = &j
	}
	return out, errors.Join(errs...)
}

// Carry is one value a release must carry while its chip's release grid shows a regression: the
// value of Since, the last release judged without it, in place of a value the steward proposed
// after it. Want is nil when Since had no such entry.
type Carry struct {
	Chip, Engine, Since string
	Entry               string
	Scope               coefficient.Scope
	Want                *coefficient.Entry
}

// CarryInputs are the inputs of CarryForward.
type CarryInputs struct {
	Stewards   *steward.Stewards
	Judgments  map[string]*ReleaseJudgment
	Candidates map[string]*StewardCandidate
	Verdicts   map[string]*StewardVerdict
	// Sets returns the coefficient set a candidate landed (registry/gates/steward/sets/<id>.yaml).
	Sets func(candidate string) (*coefficient.Set, error)
	// At returns a registry set at a release commit.
	At func(commit, set string) (*coefficient.Set, error)
	// Lapsed names the chips with a refresh item open past its window, or whose steward is
	// inactive (LIF-9).
	Lapsed map[string]bool
	// Times says which release grids are closed; each closed one must have a judgment.
	Times *steward.Times
	// Seals verifies the seals of the judgments and the verdicts.
	Seals *Assigner
}

// CarryForward lists the values the release must carry (VAL-6 Reach): for each stewarded chip
// and engine whose record is active and not lapsed (LIF-9), and whose latest judged release grid
// shows a regression, every value a passing steward candidate drawn after the last release grid
// judged without one landed, at that release's value; with no such grid, every value a passing
// candidate drawn before the regressed grid landed, at the value of the release before the
// regressed one. It ends when a candidate drawn after the regressed grid passes the gate. A
// value a maintainer landed is never carried. A closed release grid without a sealed judgment,
// or a passing verdict without its seal, is refused: a judgment missing would otherwise switch
// the carry-forward off.
func CarryForward(in CarryInputs) ([]Carry, error) {
	type pair struct{ chip, engine string }
	grids := map[pair][]*stewardship.Grid{}
	for _, g := range in.Stewards.Grids() {
		grids[pair{g.Chip, g.Engine}] = append(grids[pair{g.Chip, g.Engine}], g)
	}
	var out []Carry
	var errs []error
	// Every passing verdict is verified, whatever its chip's state: support-inputs, holding no
	// seed, counts a passing verdict's entries as the steward's landing (COV-14).
	for _, id := range sortedKeys(in.Verdicts) {
		if v := in.Verdicts[id]; v.Passed && !in.Seals.VerdictSealed(v) {
			errs = append(errs, fmt.Errorf("verdict %s is not the one the gate job sealed", id))
		}
	}
	for p, gs := range grids {
		r, ok := in.Stewards.Steward(p.chip)
		if !ok || r.Inactive || in.Lapsed[p.chip] {
			continue
		}
		var judged []*stewardship.Grid
		for _, g := range gs {
			if g.Type != stewardship.GridRelease || in.Times.Void(g) {
				continue
			}
			j := in.Judgments[g.ID()]
			if j == nil {
				st, err := in.Stewards.Status(g, in.Times)
				if err != nil {
					return nil, err
				}
				if st.Closed {
					errs = append(errs, fmt.Errorf("release grid %s is closed and has no judgment; the release job seals the dashboard's judgment of it before the release (seal-judgments)", g.ID()))
				}
				continue
			}
			if !in.Seals.JudgmentSealed(j) || j.Grid != g.ID() || j.Release != g.Judges {
				errs = append(errs, fmt.Errorf("the judgment of release grid %s is not the one the release job sealed for it", g.ID()))
				continue
			}
			judged = append(judged, g)
		}
		sort.Slice(judged, func(i, j int) bool { return judged[i].Index < judged[j].Index })
		if len(judged) == 0 || !in.Judgments[judged[len(judged)-1].ID()].Regressed() {
			continue
		}
		regressed := judged[len(judged)-1]
		var clean *stewardship.Grid
		for _, g := range judged {
			if !in.Judgments[g.ID()].Regressed() {
				clean = g
			}
		}
		var proposed []*StewardCandidate
		refreshed := false
		for _, g := range gs {
			v, c := in.Verdicts[g.Candidate], in.Candidates[g.Candidate]
			if g.Type != stewardship.GridCandidate || v == nil || c == nil || !v.Passed {
				continue
			}
			if !in.Seals.VerdictSealed(v) {
				continue // refused above
			}
			switch {
			case g.DrawnAt > regressed.DrawnAt:
				refreshed = true
			case clean == nil || g.DrawnAt > clean.DrawnAt:
				proposed = append(proposed, c)
			}
		}
		if refreshed {
			continue
		}
		since := in.Judgments[regressed.ID()].Previous
		if clean != nil {
			since = in.Judgments[clean.ID()].Release
		}
		for _, c := range proposed {
			cs, err := in.Sets(c.ID)
			if err != nil {
				errs = append(errs, err)
				continue
			}
			old, err := in.At(since, c.Set)
			if err != nil {
				errs = append(errs, err)
				continue
			}
			for _, e := range CandidateEntries(cs, p.chip) {
				k := Carry{Chip: p.chip, Engine: p.engine, Since: since, Entry: c.Set + "/" + e.Name, Scope: e.Scope}
				for i, o := range old.Coefficients {
					if o.Name == e.Name && reflect.DeepEqual(o.Scope, e.Scope) {
						k.Want = &old.Coefficients[i]
					}
				}
				out = append(out, k)
			}
		}
	}
	sort.Slice(out, func(i, j int) bool {
		a, b := out[i], out[j]
		return a.Chip+"/"+a.Engine+"/"+a.Entry < b.Chip+"/"+b.Engine+"/"+b.Entry
	})
	return out, errors.Join(errs...)
}

// CheckCarried refuses a registry that does not hold each carried value: the entry of Since,
// or no entry where Since had none.
func CheckCarried(carries []Carry, coefficients string) error {
	var errs []error
	for _, k := range carries {
		set, name, _ := strings.Cut(k.Entry, "/")
		s, err := contracts.LoadCoefficientSet(filepath.Join(coefficients, set+".yaml"))
		if err != nil {
			errs = append(errs, err)
			continue
		}
		var got *coefficient.Entry
		for i, e := range s.Coefficients {
			if e.Name == name && reflect.DeepEqual(e.Scope, k.Scope) {
				got = &s.Coefficients[i]
			}
		}
		switch {
		case k.Want == nil && got != nil:
			errs = append(errs, fmt.Errorf("%s on %s: release %s had no such entry and the chip's release grid shows a regression, so the release carries none until a refresh passes the gate (VAL-6, D12)", k.Entry, k.Chip, k.Since))
		case k.Want != nil && (got == nil || !reflect.DeepEqual(*got, *k.Want)):
			errs = append(errs, fmt.Errorf("%s on %s: the chip's release grid shows a regression, so the release carries release %s's value %v until a refresh passes the gate (VAL-6, D12)", k.Entry, k.Chip, k.Since, k.Want.Value))
		}
	}
	return errors.Join(errs...)
}
