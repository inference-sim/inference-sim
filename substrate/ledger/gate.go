package ledger

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
	"github.com/inference-sim/inference-sim/substrate/validate/steward"
	"gopkg.in/yaml.v3"
)

// A steward's pre-registration (VAL-6 Reach, D12). On a chip whose only held units are a
// stewarded source's, the steward pre-registers a candidate by the content hash of its values,
// registry/gates/steward/<id>.yaml; the gate job draws a candidate grid for it; after the
// grid's deadline the gate job writes its verdict, registry/gates/steward/verdicts/<id>.yaml,
// which is published whether it passes or fails (§12.3). The pull request that commits a
// passing verdict lands the values, and they must hash to the pre-registered hash.
const (
	DirSteward           = "steward"
	DirStewardVerdicts   = "steward/verdicts"
	KindStewardCandidate = "StewardCandidate"
	KindStewardVerdict   = "StewardVerdict"
	KindStewardLanes     = "StewardLanes"
	// FitUnitCite prefixes the unit_id a fitted entry cites as a measured_case source.
	FitUnitCite = "ledger-unit:"
	// StewardGridBudget is the number of candidate grids a chip and engine may draw between
	// two release cuts (D12). It counts against the stewarded source's own budget, never the
	// partition version's (§10.2, D7).
	StewardGridBudget = 2
)

// GateMinPoints reads min_points, the fewest configurations a grid draws, from the gate
// defaults in gates (defaults.yaml). The pre-registrations own that file, and the ledger may
// not import them (Table 1), so it reads this one key.
func GateMinPoints(gates string) (int, error) {
	p := filepath.Join(gates, "defaults.yaml")
	var d map[string]any
	if err := decodeStrictFile(p, &d); err != nil {
		return 0, err
	}
	n, ok := d["min_points"].(int)
	if !ok || n < 1 {
		return 0, fmt.Errorf("%s: min_points: %v, want a count of at least 1", p, d["min_points"])
	}
	return n, nil
}

// GateMargin reads margin.error, the margin d of VAL-6 as a relative error, from the gate
// defaults in gates (defaults.yaml).
func GateMargin(gates string) (float64, error) {
	p := filepath.Join(gates, "defaults.yaml")
	var d map[string]any
	if err := decodeStrictFile(p, &d); err != nil {
		return 0, err
	}
	m, _ := d["margin"].(map[string]any)
	var e float64
	switch v := m["error"].(type) {
	case float64:
		e = v
	case int:
		e = float64(v)
	default:
		return 0, fmt.Errorf("%s: margin.error: %v, want a margin of 0 or more", p, m["error"])
	}
	if e < 0 {
		return 0, fmt.Errorf("%s: margin.error: %v, want a margin of 0 or more", p, e)
	}
	return e, nil
}

// StewardCandidate is a steward's pre-registration of a candidate. Its values are the entries
// of the coefficient set whose scope names the chip and no other hardware (CandidateEntries);
// only their hash is committed before the grid is drawn, which fixes them first (D12).
type StewardCandidate struct {
	Kind         string `yaml:"kind"`
	ID           string `yaml:"id"`
	Chip         string `yaml:"chip"`
	Engine       string `yaml:"engine"`
	Set          string `yaml:"set"`
	ValuesSHA256 string `yaml:"values_sha256"`
}

// StewardLanes is the whole-run gate's VAL-6 judgment of a candidate on its grid's units,
// one outcome per lane. The criteria and their statistic are the whole-run gate's (defaults.yaml).
type StewardLanes struct {
	Kind      string `yaml:"kind"`
	Candidate string `yaml:"candidate"`
	// ValuesSHA256 is the hash of the values the candidate side was scored with, which the
	// gate requires to be the pre-registered hash.
	ValuesSHA256 string        `yaml:"values_sha256"`
	Lanes        []LaneOutcome `yaml:"lanes"`
}

// LaneOutcome is one lane's outcome.
type LaneOutcome struct {
	Lane   string `yaml:"lane"`
	Passed bool   `yaml:"passed"`
}

// StewardVerdict is the gate's verdict on a candidate, published with its result.
type StewardVerdict struct {
	Kind         string `yaml:"kind"`
	Candidate    string `yaml:"candidate"`
	Grid         string `yaml:"grid"`
	ValuesSHA256 string `yaml:"values_sha256"`
	Deadline     string `yaml:"deadline"`
	// Missing counts the grid's missing points; a candidate grid's configurations are held,
	// so they are not listed (D7).
	Missing int           `yaml:"missing"`
	Lanes   []LaneOutcome `yaml:"lanes"`
	Passed  bool          `yaml:"passed"`
	Reason  string        `yaml:"reason"`
	// Seal is the partition secret's seal of the other fields (Assigner.SealDoc): only the
	// gate job writes a verdict, and the release job refuses one it did not seal.
	Seal string `yaml:"seal"`
}

// SealVerdict seals v.
func (a *Assigner) SealVerdict(v *StewardVerdict) error {
	v.Seal = ""
	s, err := a.SealDoc("steward-verdict", v)
	v.Seal = s
	return err
}

// VerdictSealed reports whether v carries the gate job's seal.
func (a *Assigner) VerdictSealed(v *StewardVerdict) bool {
	c := *v
	c.Seal = ""
	return a.SealedDoc("steward-verdict", &c, v.Seal)
}

var (
	slugRe        = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]*$`)
	candidateIDRe = regexp.MustCompile(`^[a-z0-9][a-z0-9.-]{2,63}$`)
)

// Validate checks a candidate record on its own.
func (c *StewardCandidate) Validate() error {
	var errs []error
	e := func(f string, a ...any) { errs = append(errs, fmt.Errorf(c.ID+": "+f, a...)) }
	if c.Kind != KindStewardCandidate {
		e("kind: %q, want %q", c.Kind, KindStewardCandidate)
	}
	if !candidateIDRe.MatchString(c.ID) {
		e("id: lowercase letters, digits, dots and dashes, 3 to 64 characters")
	}
	for f, v := range map[string]string{"chip": c.Chip, "engine": c.Engine, "set": c.Set} {
		if !slugRe.MatchString(v) {
			e("%s: %q is not a catalog name", f, v)
		}
	}
	if !hex64.MatchString(c.ValuesSHA256) {
		e("values_sha256: %q is not a SHA-256 (ledger candidate-hash computes it)", c.ValuesSHA256)
	}
	return errors.Join(errs...)
}

// CandidateEntries returns the entries of set whose scope names chip and no other hardware:
// the values a steward's candidate for the chip changes, in file order.
func CandidateEntries(set *coefficient.Set, chip string) []coefficient.Entry {
	var out []coefficient.Entry
	for _, e := range set.Coefficients {
		if chipOnly(e, chip) {
			out = append(out, e)
		}
	}
	return out
}

func chipOnly(e coefficient.Entry, chip string) bool {
	return len(e.Scope.Hardware) == 1 && strings.EqualFold(e.Scope.Hardware[0], chip)
}

// ValuesHash is a candidate's content hash: the SHA-256 of the canonical JSON of its
// entries, every field of each, numbers as Go prints them.
func ValuesHash(entries []coefficient.Entry) (string, error) {
	if len(entries) == 0 {
		return "", errors.New("the set has no entry scoped to the chip alone, so the candidate holds no value")
	}
	g, err := jsonValue(entries)
	if err != nil {
		return "", err
	}
	return MeasuredID(g)
}

// CandidateHash loads a coefficient set file and returns the content hash of chip's entries.
func CandidateHash(setPath, chip string) (string, error) {
	set, err := contracts.LoadCoefficientSet(setPath)
	if err != nil {
		return "", err
	}
	return ValuesHash(CandidateEntries(set, chip))
}

// CandidateSet is the coefficient set a candidate is scored with (VAL-6): the release's set file
// with only chip's entries (CandidateEntries) replaced by the candidate's, which must hash to
// want. Every other entry stays the release's, byte for byte; the candidate's take the place of
// the release's first one, or follow the last entry when the release has none.
func CandidateSet(release, candidate []byte, chip, want string) ([]byte, error) {
	rs, rn, err := setAndItems("the release's set", release)
	if err != nil {
		return nil, err
	}
	cs, cn, err := setAndItems("the candidate's set", candidate)
	if err != nil {
		return nil, err
	}
	if rs.Name != cs.Name {
		return nil, fmt.Errorf("the candidate's set is %s, not the release's %s", cs.Name, rs.Name)
	}
	if h, err := ValuesHash(CandidateEntries(cs, chip)); err != nil || h != want {
		return nil, errors.Join(err, fmt.Errorf("the candidate's values hash to %s, not to the pre-registered %s (D12)", h, want))
	}
	var theirs []*yaml.Node
	for i, e := range cs.Coefficients {
		if chipOnly(e, chip) {
			theirs = append(theirs, cn.Content[i])
		}
	}
	var items []*yaml.Node
	placed := false
	for i, e := range rs.Coefficients {
		if !chipOnly(e, chip) {
			items = append(items, rn.Content[i])
		} else if !placed {
			items, placed = append(items, theirs...), true
		}
	}
	if !placed {
		items = append(items, theirs...)
	}
	rn.Content = items
	return yaml.Marshal(rn.doc)
}

// setItems is a parsed set file's coefficients sequence, beside the document it is in.
type setItems struct {
	*yaml.Node
	doc *yaml.Node
}

// setAndItems decodes a coefficient set and its coefficients' nodes, in file order.
func setAndItems(name string, raw []byte) (*coefficient.Set, setItems, error) {
	s, err := contracts.ParseCoefficientSet(name, raw)
	if err != nil {
		return nil, setItems{}, err
	}
	var doc yaml.Node
	if err := decodeStrict(name, raw, &doc); err != nil {
		return nil, setItems{}, err
	}
	m := doc.Content[0]
	for i := 0; i+1 < len(m.Content); i += 2 {
		if m.Content[i].Value == "coefficients" && len(m.Content[i+1].Content) == len(s.Coefficients) {
			return s, setItems{m.Content[i+1], &doc}, nil
		}
	}
	return nil, setItems{}, fmt.Errorf("%s: no coefficients list", name)
}

// CheckCandidateValues is the gate's check of a candidate's values (D1, T-V2): they hash to
// the pre-registered hash, and every value fitted to the steward's data (fitted, or citing a
// ledger unit) is measured or calibrated and cites at least one unit, each on the release's fit
// list.
func CheckCandidateValues(c *StewardCandidate, set *coefficient.Set, fit *Published) error {
	entries := CandidateEntries(set, c.Chip)
	h, err := ValuesHash(entries)
	if err != nil {
		return fmt.Errorf("%s: %w", c.ID, err)
	}
	if h != c.ValuesSHA256 {
		return fmt.Errorf("%s: the values hash to %s, not to the pre-registered %s; only the values the candidate fixed before its grid was drawn land (VAL-6, D12)", c.ID, h, c.ValuesSHA256)
	}
	var errs []error
	cites := map[string][]string{}
	for _, e := range entries {
		var units []string
		for _, s := range e.Sources {
			if id, ok := strings.CutPrefix(s.Cite, FitUnitCite); ok && s.Kind == vocab.SourceMeasuredCase {
				units = append(units, id)
			}
		}
		if !e.Fitted && len(units) == 0 {
			continue
		}
		if e.Method != vocab.MethodMeasured && e.Method != vocab.MethodCalibrated {
			errs = append(errs, fmt.Errorf("%s: entry %s is fitted to the steward's data, so its method is measured or calibrated, not %s (D1, T-V2)", c.ID, e.Name, e.Method))
		}
		if len(units) == 0 {
			errs = append(errs, fmt.Errorf("%s: entry %s is fitted and cites no fit unit (a measured_case source %q<unit_id>) (D1, T-V2)", c.ID, e.Name, FitUnitCite))
		}
		cites[e.Name] = append(cites[e.Name], units...)
	}
	if fit == nil {
		errs = append(errs, fmt.Errorf("%s: no fit list is published, so no cited unit is a fit unit (D1)", c.ID))
	} else if err := CheckCitesOnlyFit(cites, fit); err != nil {
		errs = append(errs, fmt.Errorf("%s: %w", c.ID, err))
	}
	return errors.Join(errs...)
}

// GridsSinceCut counts the candidate grids of chip and engine drawn under seed after the last
// release cut at or before at: what the chip and engine have spent of StewardGridBudget.
// Release grids, other chips' grids and grids of another seed do not count, and nothing here
// reads or moves the partition version.
func GridsSinceCut(st *steward.Stewards, seed, chip, engine string, cuts []steward.Cut, at time.Time) int {
	var last time.Time
	for _, c := range cuts {
		if t, err := time.Parse(time.RFC3339, c.At); err == nil && !t.After(at) && t.After(last) {
			last = t
		}
	}
	n := 0
	for _, g := range seedGrids(st, seed) {
		drawn, err := g.Drawn()
		if g.Type == stewardship.GridCandidate && g.Chip == chip && g.Engine == engine && err == nil && drawn.After(last) {
			n++
		}
	}
	return n
}

// CheckDrawable is the gate job's check before it draws a candidate's grid: the candidate's
// chip has an active steward, its space exists, it has no grid drawn under seed yet, and the
// chip and engine have budget left (D12). The job verifies the grids of seed first (VerifyGrids).
func CheckDrawable(st *steward.Stewards, seed string, c *StewardCandidate, cuts []steward.Cut, at time.Time) error {
	if r, ok := st.Steward(c.Chip); !ok || r.Inactive {
		return fmt.Errorf("%s: chip %s has no active steward; a candidate grid is drawn only while the record is active (D12)", c.ID, c.Chip)
	}
	for _, g := range seedGrids(st, seed) {
		if g.Candidate == c.ID || g.Judges == c.ValuesSHA256 {
			return fmt.Errorf("%s: already judged on grid %s; a candidate is drawn one grid (D12)", c.ID, g.ID())
		}
	}
	if n := GridsSinceCut(st, seed, c.Chip, c.Engine, cuts, at); n >= StewardGridBudget {
		return fmt.Errorf("%s: chip %s and engine %s have drawn %d candidate grids since the last release cut, the budget of %d (D12)", c.ID, c.Chip, c.Engine, n, StewardGridBudget)
	}
	return nil
}

// JudgeCandidate is the gate's verdict on a candidate after its grid's deadline (VAL-6): refused
// unless the values pass CheckCandidateValues; failed on every lane if the grid has a missing
// point; otherwise passed only if the whole-run gate passed every lane. lanes may be nil while
// the whole-run gate has not judged; the verdict then passes nothing.
func JudgeCandidate(c *StewardCandidate, set *coefficient.Set, fit *Published, st *steward.GridStatus, lanes *StewardLanes) (*StewardVerdict, error) {
	g := st.Grid
	if g.Type != stewardship.GridCandidate || g.Candidate != c.ID || g.Judges != c.ValuesSHA256 {
		return nil, fmt.Errorf("%s: grid %s is not this candidate's grid", c.ID, g.ID())
	}
	if !st.Closed {
		return nil, fmt.Errorf("%s: grid %s's deadline has not passed; the gate judges after it (D12)", c.ID, g.ID())
	}
	if err := CheckCandidateValues(c, set, fit); err != nil {
		return nil, err
	}
	v := &StewardVerdict{Kind: KindStewardVerdict, Candidate: c.ID, Grid: g.ID(), ValuesSHA256: c.ValuesSHA256,
		Deadline: st.Deadline.Format(time.RFC3339), Missing: len(st.Missing), Lanes: []LaneOutcome{}}
	if lanes != nil {
		if lanes.Kind != KindStewardLanes || lanes.Candidate != c.ID || len(lanes.Lanes) == 0 {
			return nil, fmt.Errorf("%s: the lanes input is not the whole-run gate's judgment of this candidate", c.ID)
		}
		if lanes.ValuesSHA256 != c.ValuesSHA256 {
			return nil, fmt.Errorf("%s: the lanes scored values hashing to %s, not the pre-registered %s (D12)", c.ID, lanes.ValuesSHA256, c.ValuesSHA256)
		}
		v.Lanes = append(v.Lanes, lanes.Lanes...)
	}
	switch {
	case v.Missing > 0:
		for i := range v.Lanes {
			v.Lanes[i].Passed = false
		}
		v.Reason = fmt.Sprintf("%d of %d drawn configurations have no valid measured attempt at the deadline; a missing point fails the gate on every lane (VAL-6, D12)", v.Missing, len(g.Configurations))
	case lanes == nil:
		v.Reason = "the whole-run gate has not judged the lanes"
	default:
		v.Passed = true
		for _, l := range v.Lanes {
			v.Passed = v.Passed && l.Passed
		}
		v.Reason = "every lane passed"
		if !v.Passed {
			v.Reason = "a lane failed (VAL-6)"
		}
	}
	return v, nil
}

// LoadSteward reads the candidates and verdicts under gates, by id.
func LoadSteward(gates string) (map[string]*StewardCandidate, map[string]*StewardVerdict, error) {
	cands := map[string]*StewardCandidate{}
	verdicts := map[string]*StewardVerdict{}
	var errs []error
	for _, d := range []struct {
		dir  string
		into func(string, string) error
	}{
		{DirSteward, func(p, id string) error {
			var c StewardCandidate
			if err := decodeStrictFile(p, &c); err != nil {
				return err
			}
			if c.ID != id {
				return fmt.Errorf("%s: id %q, but the file name says %q", p, c.ID, id)
			}
			cands[id] = &c
			return c.Validate()
		}},
		{DirStewardVerdicts, func(p, id string) error {
			var v StewardVerdict
			if err := decodeStrictFile(p, &v); err != nil {
				return err
			}
			if v.Kind != KindStewardVerdict || v.Candidate != id {
				return fmt.Errorf("%s: a verdict of kind %s for the candidate its file names", p, KindStewardVerdict)
			}
			verdicts[id] = &v
			return nil
		}},
	} {
		paths, err := filepath.Glob(filepath.Join(gates, d.dir, "*.yaml"))
		if err != nil {
			return nil, nil, err
		}
		sort.Strings(paths)
		for _, p := range paths {
			errs = append(errs, d.into(p, strings.TrimSuffix(filepath.Base(p), ".yaml")))
		}
	}
	return cands, verdicts, errors.Join(errs...)
}

// VerifySteward checks the steward files against each other and the catalog: every verdict is
// for a candidate, and every candidate grid judges a candidate by its pre-registered hash, so
// the values it judges were fixed before it was drawn (D12).
func VerifySteward(gates, catalog string) error {
	cands, verdicts, err := LoadSteward(gates)
	if err != nil {
		return err
	}
	st, err := steward.Load(catalog)
	if err != nil {
		return err
	}
	var errs []error
	for _, id := range sortedKeys(verdicts) {
		if cands[id] == nil {
			errs = append(errs, fmt.Errorf("verdict %s: no candidate %s", id, id))
		} else if verdicts[id].ValuesSHA256 != cands[id].ValuesSHA256 {
			errs = append(errs, fmt.Errorf("verdict %s: judged values %s, not the candidate's", id, verdicts[id].ValuesSHA256))
		}
	}
	for _, g := range st.Grids() {
		if g.Type != stewardship.GridCandidate {
			continue
		}
		c := cands[g.Candidate]
		if c == nil || c.ValuesSHA256 != g.Judges || c.Chip != g.Chip || c.Engine != g.Engine {
			errs = append(errs, fmt.Errorf("grid %s: judges no pre-registered candidate %s of chip %s and engine %s by its hash (D12)", g.ID(), g.Candidate, g.Chip, g.Engine))
		}
	}
	return errors.Join(errs...)
}

// CheckLandingsAgainstBase is the landing check of a pull request (VAL-6, D12): each passing
// verdict it adds lands its candidate, so the registry it merges holds the candidate's values,
// hashing to the pre-registered hash, fitted only from fit units.
func CheckLandingsAgainstBase(baseGates, gates, coefficients string, fit *Published) error {
	cands, verdicts, err := LoadSteward(gates)
	if err != nil {
		return err
	}
	var errs []error
	for _, id := range sortedKeys(verdicts) {
		v := verdicts[id]
		if _, err := os.Stat(filepath.Join(baseGates, DirStewardVerdicts, id+".yaml")); err == nil || !v.Passed {
			continue
		}
		c := cands[id]
		if c == nil {
			errs = append(errs, fmt.Errorf("verdict %s: no candidate %s", id, id))
			continue
		}
		set, err := contracts.LoadCoefficientSet(filepath.Join(coefficients, c.Set+".yaml"))
		if err != nil {
			errs = append(errs, err)
			continue
		}
		errs = append(errs, CheckCandidateValues(c, set, fit))
	}
	return errors.Join(errs...)
}
